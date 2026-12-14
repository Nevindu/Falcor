"""Isolated occupied-period bitset experiment, following production singleton heap.

All C++ outputs and shader mutations stay in the experiment's copied runtime.
The bitset is immutable calibration metadata, rebuilt on layout allocation.
It conservatively describes inverse intervals that contain an authoritative
same-bin stripe; it never replaces the rounded forward-map endpoint check.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from investigate_epi_cost import Investigation, ROOT, DEPLOY, replace, read
from gris_1_tree_equal_time import provenance, write_json
from experiment_epi_geometry_cache import BUILD, NINJA

HEADER = r'''
#include "ReSTIRPathTracing/LightField.h"
#include <algorithm>
#include <cmath>
#include <vector>
namespace Falcor {
// Offsets locate each row's [view][period-word] bitset. Each row's base
// period and word count are recomputed from the same certified interval.
void epiOccupiedPeriods(const LightField& lf, float guard,
    const std::vector<uint32_t>& offsets, const std::vector<uint32_t>& stripes,
    std::vector<uint32_t>& rowWords, std::vector<uint32_t>& masks)
{
    const auto p = lf.getParams();
    const uint32_t width = 3u * p.frameDim.x;
    rowWords.clear(); masks.clear();
    for (uint32_t row = 0; row < p.frameDim.y; ++row)
    {
        volatile float tilted = float(3u * row) * p.tanTilt;
        volatile float b = tilted - p.offset;
        volatile float endPlusB = float(width - 1u) + b;
        const int first = int(std::floor(b / p.lineCount)) - 1;
        const int last = int(std::floor(endPlusB / p.lineCount)) + 1;
        const uint32_t words = (uint32_t(last - first + 1) + 31u) / 32u;
        const uint32_t base = uint32_t(masks.size());
        rowWords.push_back(base);
        masks.resize(masks.size() + size_t(p.viewCount) * words, 0);
        for (uint32_t view = 0; view < p.viewCount; ++view)
        {
            const uint32_t bin = row * p.viewCount + view;
            auto begin = stripes.begin() + offsets[bin], end = stripes.begin() + offsets[bin + 1u];
            for (int period = first; period <= last; ++period)
            {
                // Preserve all FP32 operations of intervalEndpoint. In
                // particular include guard-overlap intervals at phase wraps.
                volatile float v0 = float(view) / float(p.viewCount), v1 = float(view + 1u) / float(p.viewCount);
                volatile float phase0 = float(period) + v0, phase1 = float(period) + v1;
                volatile float prod0 = p.lineCount * phase0, prod1 = p.lineCount * phase1;
                volatile float x0 = prod0 - b, x1 = prod1 - b;
                volatile float lo = x0 - guard, hi = x1 + guard;
                const int left = std::max(0, int(std::ceil(lo))), right = std::min(int(width) - 1, int(std::floor(hi)));
                auto found = std::lower_bound(begin, end, uint32_t(left));
                if (left <= right && found != end && int(*found) <= right)
                {
                    const uint32_t bit = uint32_t(period - first);
                    masks[base + view * words + bit / 32u] |= 1u << (bit % 32u);
                }
            }
        }
    }
    rowWords.push_back(uint32_t(masks.size()));
}
}
'''

FIND = '''    // Experimental calibration occupancy only; not a per-frame candidate cache.
    StructuredBuffer<uint> periodRowWords;
    StructuredBuffer<uint> periodMasks;

    int occupiedPeriod(uint base, int first, int period, int limit, bool left)
    {
        int bit = period - first, lastBit = limit - first;
        int word = bit >> 5, lastWord = lastBit >> 5;
        uint mask = periodMasks[base + uint(word)];
        mask &= left ? (0xffffffffu >> (31u - uint(bit & 31))) : (0xffffffffu << uint(bit & 31));
        for (;;)
        {
            if (mask != 0)
            {
                int found = first + 32 * word + int(left ? firstbithigh(mask) : firstbitlow(mask));
                return (left ? found >= limit : found <= limit) ? found : -2147483647;
            }
            if (word == lastWord) return -2147483647;
            word += left ? -1 : 1;
            mask = periodMasks[base + uint(word)];
        }
    }

'''


def skipping_shader(original):
    s = replace(original, '    float phaseAtStripe(', FIND + '    float phaseAtStripe(')
    old = '''            for (uint step = 0; step < periodSteps; ++step, period += left ? -1 : 1)
            {
                if (period < firstPeriod || period > lastPeriod) break;
                float view;'''
    new = '''            if (period < firstPeriod || period > lastPeriod) continue;
            uint words = (uint(lastPeriod - firstPeriod + 1) + 31u) / 32u;
            uint base = periodRowWords[row] + rawView * words;
            int limit = left ? max(firstPeriod, period - int(periodSteps) + 1) : min(lastPeriod, period + int(periodSteps) - 1);
            for (uint step = 0; step < periodSteps; ++step, period += left ? -1 : 1)
            {
                if (left ? period < limit : period > limit) break;
                period = occupiedPeriod(base, firstPeriod, period, limit, left);
                if (period == -2147483647) break;
                float view;'''
    return replace(s, old, new)


def isolated_build(out):
    dst = out / 'build'
    dst.mkdir(exist_ok=True)
    (dst / 'OccupiedPeriods.h').write_text(HEADER)
    src = ROOT / 'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'
    cpp = replace(src.read_text(), '#include <fstream>', '#include <fstream>\n#include "OccupiedPeriods.h"')
    cpp = replace(cpp, 'if (mpLightField->getOptions().epiLookup == "Indexed")', 'if (true) // Isolated occupied-period experiment')
    cpp = replace(cpp, 'mpLightField->buildEPIRowIndex(offsets, stripes);', '''mpLightField->buildEPIRowIndex(offsets, stripes);
                std::vector<uint32_t> rowWords, masks;
                epiOccupiedPeriods(*mpLightField, mLFEPIInverse.stripeGuard, offsets, stripes, rowWords, masks);
                offsets.swap(rowWords); stripes.swap(masks);''')
    cpp = replace(cpp, 'epi["rowOffsets"] = mpLFEPIOffsets;', 'epi["periodRowWords"] = mpLFEPIOffsets;')
    cpp = replace(cpp, 'epi["stripes"] = mpLFEPIStripes;', 'epi["periodMasks"] = mpLFEPIStripes;')
    (dst / src.name).write_text(cpp)
    commands = subprocess.check_output([str(NINJA), '-f', 'build-Release.ninja', '-t', 'commands', 'bin/Release/plugins/PathTracer.dll'], cwd=BUILD, text=True).splitlines()
    comp = next(c for c in commands if ' -c ' in c and c.endswith('ReSTIRPathTracing\\ReSTIRPathTracingLF.cpp"'))
    lib = next(c for c in commands if 'lib.exe' in c and '/out:Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib ' in c)
    link = commands[-1]
    obj = r'Source\Modules\ReSTIRPathTracing\CMakeFiles\ReSTIRPathTracing.dir\Release\ReSTIRPathTracingLF.cpp.obj'
    libpath = r'Source\Modules\ReSTIRPathTracing\Release\ReSTIRPathTracing.lib'
    comp = replace(comp, str(src), str(dst / src.name))
    comp = replace(comp, '/Fo' + obj, '/Fo"' + str(dst / 'LF.cpp.obj') + '"')
    comp = re.sub(r'/Fd\S+', '/Fd"' + (dst / 'compile.pdb').as_posix() + '"', comp)
    comp = comp.replace(' /showIncludes', '') + ' /I"' + str(src.parent) + '"'
    lib = lib.split(' && ', 1)[1].rsplit('  && cd .', 1)[0]
    lib = replace(lib, libpath, '"' + str(dst / 'ReSTIRPathTracing.lib') + '"')
    lib = replace(lib, obj, '"' + str(dst / 'LF.cpp.obj') + '"')
    link = link.split(' -- ', 1)[1].rsplit('  && cd .', 1)[0]
    link = replace(link, libpath, '"' + str(dst / 'ReSTIRPathTracing.lib') + '"')
    for old, new in ((r'/out:bin\Release\plugins\PathTracer.dll', 'PathTracer.dll'),
                     (r'/implib:Source\RenderPasses\PathTracer\Release\PathTracer.lib', 'PathTracer.lib'),
                     (r'/pdb:bin\Release\plugins\PathTracer.pdb', 'PathTracer.pdb')):
        link = replace(link, old, old.split(':', 1)[0] + ':"' + str(dst / new) + '"')
    link += ' /MANIFEST:EMBED'

    # Recompile only the lookup test object and relink an isolated test executable.
    tsrc = ROOT / 'Source/Tools/FalcorTest/Tests/Rendering/LFEPITests.cpp'
    test = replace(tsrc.read_text(), '#include <limits>', '#include <limits>\n#include "OccupiedPeriods.h"')
    test = replace(test, 'auto offsetBuffer = buffer(offsets), stripeBuffer = buffer(stripes);\n    auto inverse = lf.certifyEPIInverse();', '''auto offsetBuffer = buffer(offsets), stripeBuffer = buffer(stripes);
    auto inverse = lf.certifyEPIInverse();
    std::vector<uint32_t> rowWords, masks;
    epiOccupiedPeriods(lf, inverse.stripeGuard, offsets, stripes, rowWords, masks);
    auto wordBuffer = buffer(rowWords), maskBuffer = buffer(masks);''')
    binding = 'ctx["gEPI"]["rowOffsets"] = offsetBuffer; ctx["gEPI"]["stripes"] = stripeBuffer;'
    assert test.count(binding) == 2
    test = test.replace(binding, binding + '\n    ctx["gEPI"]["periodRowWords"] = wordBuffer; ctx["gEPI"]["periodMasks"] = maskBuffer;')
    (dst / tsrc.name).write_text(test)
    tc = subprocess.check_output([str(NINJA), '-f', 'build-Release.ninja', '-t', 'commands', 'bin/Release/FalcorTest.exe'], cwd=BUILD, text=True).splitlines()
    tcomp = next(c for c in tc if ' -c ' in c and c.endswith('Rendering\\LFEPITests.cpp"'))
    tobj = r'Source\Tools\FalcorTest\CMakeFiles\FalcorTest.dir\Release\Tests\Rendering\LFEPITests.cpp.obj'
    tcomp = replace(tcomp, str(tsrc), str(dst / tsrc.name))
    tcomp = replace(tcomp, '/Fo' + tobj, '/Fo"' + str(dst / 'tests.cpp.obj') + '"')
    tcomp = re.sub(r'/Fd\S+', '/Fd"' + (dst / 'tests.pdb').as_posix() + '"', tcomp).replace(' /showIncludes', '')
    tlink = tc[-1].split(' -- ', 1)[1].rsplit('  && cd .', 1)[0]
    ninja = (BUILD / 'CMakeFiles/impl-Release.ninja').read_text()
    edge = ninja.split('build bin\\Release\\FalcorTest.exe: CXX_EXECUTABLE_LINKER__FalcorTest_Release ', 1)[1].split('\n\n', 1)[0]
    inputs = edge.split(' | ', 1)[0]
    libs = re.search(r'^  LINK_LIBRARIES = (.*)$', edge, re.M).group(1)
    response = replace(inputs, tobj, '"' + str(dst / 'tests.cpp.obj') + '"') + '\n' + libs
    (dst / 'test-link.rsp').write_text(response)
    tlink = replace(tlink, r'@CMakeFiles\FalcorTest.Release.rsp', '@"' + str(dst / 'test-link.rsp') + '"')
    for old, new in ((r'/out:bin\Release\FalcorTest.exe', 'FalcorTest.exe'),
                     (r'/implib:Source\Tools\FalcorTest\Release\FalcorTest.lib', 'FalcorTest.lib'),
                     (r'/pdb:bin\Release\FalcorTest.pdb', 'FalcorTest.pdb')):
        tlink = replace(tlink, old, old.split(':', 1)[0] + ':"' + str(dst / new) + '"')
    tlink += ' /MANIFEST:EMBED'
    script = '@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
    for cmd in (comp, lib, link, tcomp, tlink):
        script += cmd + '\nif errorlevel 1 exit /b %errorlevel%\n'
    (dst / 'build-isolated.bat').write_text(script, newline='\r\n')
    with (dst / 'build.log').open('w') as log:
        p = subprocess.run(['cmd.exe', '/c', str(dst / 'build-isolated.bat')], cwd=BUILD, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    assert p.returncode == 0, dst / 'build.log'
    shutil.copy2(dst / 'PathTracer.dll', out / 'runtime/plugins/PathTracer.dll')
    shutil.copy2(dst / 'FalcorTest.exe', out / 'runtime/FalcorTest.exe')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    rig = Investigation(args.output, resume=args.resume)
    out = rig.out
    shutil.copy2(__file__, out / Path(__file__).name)
    original = rig.original['LFEPISelector.slang'].decode()
    slow = replace(original, 'pools[round].offerUnique(capacity, epoch + 0x9e3779b9u * round, target, group, logScore);',
                   'pools[round].offer(capacity, epoch + 0x9e3779b9u * round, target, group, address, logScore);')
    skipped = skipping_shader(original)
    if not (out / 'build/PathTracer.dll').exists():
        isolated_build(out)
    else:
        shutil.copy2(out / 'build/PathTracer.dll', rig.runtime / 'plugins/PathTracer.dll')
        shutil.copy2(out / 'build/FalcorTest.exe', rig.runtime / 'FalcorTest.exe')
    rig.install('occupied-periods', {'LFEPISelector.slang': skipped})
    with (out / 'lookup-tests.log').open('w') as log:
        p = subprocess.run([str(rig.runtime / 'FalcorTest.exe'), '--test-case', 'LightFieldEPILookup'], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, timeout=300)
    assert p.returncode == 0, out / 'lookup-tests.log'
    print('OCCUPIED_PERIOD_LOOKUP_TESTS_PASSED', flush=True)
    try:
        completed = {r['label'] for r in rig.report['runs']}
        for repeat, order in enumerate((['linear', 'heap', 'skip'], ['skip', 'linear', 'heap'], ['heap', 'skip', 'linear'])):
            for variant in order:
                label = f'{variant}-{repeat + 1}'
                if label in completed:
                    continue
                rig.install(variant, {'LFEPISelector.slang': {'linear':slow, 'heap':original, 'skip':skipped}[variant]})
                shutil.copy2(out / 'build/PathTracer.dll' if variant == 'skip' else DEPLOY / 'plugins/PathTracer.dll',
                             rig.runtime / 'plugins/PathTracer.dll')
                row = rig.run(label, seed_count=8 if repeat == 0 else 1)
                if variant != 'linear' or repeat:
                    for i in range(len(row['seeds'])):
                        name = f'seed-{i:02d}.u32'
                        assert (out / label / name).read_bytes() == (out / 'linear-1' / name).read_bytes(), (label, name, 'IDs')
                    row['selectedIDsBitwiseEqual'] = True
                write_json(out / 'report.json', rig.report)
        rig.report['status'] = 'complete'
    finally:
        rig.restore()
        shutil.copy2(DEPLOY / 'plugins/PathTracer.dll', rig.runtime / 'plugins/PathTracer.dll')
        shutil.copy2(DEPLOY / 'FalcorTest.exe', rig.runtime / 'FalcorTest.exe')
        rig.report.update(sharedProvenanceUnchanged=provenance() == read(out / 'provenance.json'), isolatedRuntimeRestored=True)
        write_json(out / 'report.json', rig.report)
    print('OCCUPIED_PERIOD_EXPERIMENT_COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()

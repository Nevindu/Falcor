"""Controlled shift scheduling/preparation experiments; no matched-PT run.

All variants run from a private frozen runtime. Production is changed only after
native bitwise parity and paired, uninstrumented frame timings have passed.
"""
import argparse
import json
import copy
import os
import shutil
import subprocess
import statistics
from pathlib import Path

import experiment_lf_cached_view as c

ROOT = c.ROOT
BASE = ROOT / 'build/lf-cached-view/20261014'
OUT = ROOT / 'build/lf-shift-sharing/20261014'
SHADERS = c.SHADERS
read, write, sha = c.d.read, c.d.write, c.d.sha
replace = c.replace


def prepare():
    if (OUT / 'manifest.json').exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(OUT).free > 10 * 2**30
    for rel in SHADERS:
        assert sha(BASE / 'runtime/shaders' / rel) == sha(BASE / 'production/shaders' / rel), rel
    for rel in ['Falcor.dll', 'plugins/PathTracer.dll']:
        assert sha(BASE / 'runtime' / rel) == sha(BASE / 'production' / rel), rel
    shutil.copytree(BASE / 'runtime', OUT / 'runtime', ignore=c.d.j.b.IGNORE)
    shutil.copy2(BASE / 'worker.py', OUT / 'worker.py')
    for rel in SHADERS:
        p = OUT / 'original' / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT / 'runtime/shaders' / rel, p)
    for rel in ['ReSTIRPathTracingLF.cpp', 'ReSTIRPathTracing.h']:
        shutil.copy2(ROOT / 'Source/Modules/ReSTIRPathTracing' / rel, OUT / 'original' / rel)
    write(OUT / 'manifest.json', dict(status='investigating', baseline=str(BASE),
        runtimeHashes={str(p.relative_to(OUT / 'runtime')): sha(p) for p in c.d.j.b.files(OUT / 'runtime')},
        configuration='Native Cornell, 4 trees, Point, Hybrid, full sampling, temporal off, 3 rounds, 6 neighbours, uniform EPI 8 bins/3 rows, primary emission separate, DI reused.',
        matchedPTRun=False))


def variant(kind):
    bodies = {rel: (OUT / 'original' / rel).read_text() for rel in SHADERS}
    if kind == 'production':
        return {rel: (OUT / 'production/shaders' / rel).read_text() for rel in SHADERS}
    if kind == 'baseline':
        return bodies
    if kind in ('nostats','direction-nostats'):
        if kind == 'direction-nostats': bodies = variant('direction')
        bodies[SHADERS[0]] = replace(bodies[SHADERS[0]], '''    lfCountWave(gReSTIR.lfStatistics, 32, uint(active && !reverse));
    lfCountWave(gReSTIR.lfStatistics, 36, uint(active && reverse));''',
            '    // Diagnostic only: omit the two unconditional active-shift counters.')
        return bodies
    if kind == 'direction':
        bodies[SHADERS[0]] = replace(bodies[SHADERS[0]], '    uint token = index;', '''    // Two contiguous direction ranges preserve every pair and its output slot.
    // This also handles partial batches without padded candidate accesses.
    uint pairCount = gBatchCount * kLFCandidateSlots;
    uint token = index < pairCount ? index << 1 : ((index - pairCount) << 1) | 1u;''')
        return bodies
    if kind == 'warps':
        bodies[SHADERS[0]] = replace(bodies[SHADERS[0]], '    uint token = index;', '''    // Adjacent warps cover opposite directions for the same 32 pairs.
    // Leave the final partial block interleaved so every tail token exists.
    uint fullIndices = ((gBatchCount * kLFCandidateSlots) & ~31u) << 1;
    uint token = index < fullIndices ?
        (index & ~63u) | ((index & 31u) << 1) | ((index >> 5) & 1u) : index;''')
        return bodies
    if kind in ('split', 'split-shared'):
        if kind == 'split-shared': bodies = variant('shared')
        bodies[SHADERS[0]] = replace(bodies[SHADERS[0]],
            'uint gBatchBase, gBatchCount, gRound, gHistoryCap;',
            'uint gBatchBase, gBatchCount, gRound, gHistoryCap;\nuint gShiftDirection;')
        s = bodies[SHADERS[0]]
        start = s.index('    if (index >= gBatchCount * kLFCandidateSlots * 2u) return;')
        end = s.index('\n#else', start)
        bodies[SHADERS[0]] = s[:start] + '''    if (index >= gBatchCount * kLFCandidateSlots) return;
    uint token = (index << 1) | (gShiftDirection - 1u);''' + s[end:]
        return bodies
    if kind in ('shared', 'shared-warps'):
        bodies = variant('warps' if kind=='shared-warps' else 'direction')
        bodies[SHADERS[0]] = replace(bodies[SHADERS[0]],
            '    PathReservoir shifted = shiftLFPathAt(gLF, gReSTIR, gParams, source, dest, center, source.lfSample.filterZ, false, J, true);',
            '''    // Active forward lanes with the same destination share primary preparation.
    // Reverse shifts and non-32-lane devices retain independent preparation.
    uint primaryLane = 0xffffffffu;
    if (!reverse && WaveGetLaneCount() == 32u)
        primaryLane = firstbitlow(WaveMatch(dest).x);
    PathReservoir shifted = shiftLFPathAt(gLF, gReSTIR, gParams, source, dest, center, source.lfSample.filterZ, false, J, true, primaryLane);''')
        s = bodies[SHADERS[1]]
        s = replace(s, 'bool usePointPrimaryHitCache = false)',
            'bool usePointPrimaryHitCache = false, uint primaryLane = 0xffffffffu)')
        start = s.index('    Ray ray = lf.rayAt(')
        end = s.index('    ReconnectionData rc =', start)
        original = s[start:end]
        original = original.replace('    Ray ray =', '    ray =').replace('    HitInfo hit;\n', '')
        s = s[:start] + '''    Ray ray = Ray(float3(0), float3(0));
    HitInfo hit = {};
    bool sharePrimary = primaryLane != 0xffffffffu;
    if (!sharePrimary || WaveGetLaneIndex() == primaryLane)
    {
''' + original + '''    }
    if (sharePrimary)
    {
        ray.origin = WaveReadLaneAt(ray.origin, primaryLane);
        ray.dir = WaveReadLaneAt(ray.dir, primaryLane);
        ray.tMin = WaveReadLaneAt(ray.tMin, primaryLane);
        ray.tMax = WaveReadLaneAt(ray.tMax, primaryLane);
        hit.data = WaveReadLaneAt(hit.data, primaryLane);
    }
''' + s[end:]
        fields = ['posW', 'V', 'uv', 'frame.T', 'frame.B', 'frame.N', 'faceN', 'tangentW',
                  'curveRadius', 'mtl.packedData', 'materialID', 'IoR',
                  'materialGradOffset', 'geometryGradOffset', 'threadID']
        broadcasts = ''.join(f'            sd.{f} = WaveReadLaneAt(sd.{f}, primaryLane);\n' for f in fields)
        s = replace(s, '''        ShadingData sd = loadShadingData(hit, ray.origin, ray.dir, false);
        footprint = restirpt.computePrimaryRayFootprint(sd.faceN, ray.origin, ray.dir, sd.posW);''', '''        ShadingData sd = {};
        if (!sharePrimary || WaveGetLaneIndex() == primaryLane)
        {
            sd = loadShadingData(hit, ray.origin, ray.dir, false);
            footprint = restirpt.computePrimaryRayFootprint(sd.faceN, ray.origin, ray.dir, sd.posW);
        }
        if (sharePrimary)
        {
''' + broadcasts + '''            sd.frontFacing = WaveReadLaneAt(uint(sd.frontFacing), primaryLane) != 0u;
            footprint = WaveReadLaneAt(footprint, primaryLane);
        }''')
        bodies[SHADERS[1]] = s
        return bodies
    raise ValueError(kind)


c.OUT, c.BASE, c.prepare, c.variant = OUT, BASE, prepare, variant


def launch(kind, case='point', phase='quality', repeat=0):
    folder = OUT / case / phase / f'{kind}-{repeat}'
    if (folder / 'completion.json').exists():
        return folder
    assert not folder.exists(), folder
    assert shutil.disk_usage(OUT).free > 6 * 2**30
    busy = subprocess.run(['powershell', '-NoProfile', '-Command',
        '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
    assert not busy.stdout.strip(), busy.stdout
    for rel in ['Falcor.dll', 'plugins/PathTracer.dll']:
        source = (OUT / 'diagnostic' / rel if kind.startswith('split') else
                  OUT / 'production' / rel if kind=='production' else BASE / 'runtime' / rel)
        shutil.copy2(source, OUT / 'runtime' / rel)
    for rel, body in variant(kind).items():
        (OUT / 'runtime/shaders' / rel).write_text(body, encoding='utf-8')
        p = OUT / 'variants' / kind / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding='utf-8')
        if kind == 'production':
            shutil.copy2(OUT/'production/shaders'/rel, OUT/'runtime/shaders'/rel)
            shutil.copy2(OUT/'production/shaders'/rel, p)
    cfg = copy.deepcopy(read(BASE / 'native/quality/production-0/settings.json'))
    cfg.update(phase=phase, seeds=c.d.SEEDS if case=='native' else c.d.SEEDS[:2])
    lf = cfg['options']['lightFieldOptions']
    lf.update(neighborDiagnosticSamples=8192 if phase=='quality' else 0,
        measureReuseSuccess=phase=='quality', profileReuseStages=phase=='profile')
    if phase=='profile': cfg['seeds'] = []
    if case!='native': cfg['dimensions'] = [144,256]
    if case=='tail': cfg['dimensions'] = [143,255]
    if case=='glass': cfg['scene'] = str(ROOT / 'data/light_field/validation_glass.pyscene')
    if case=='three': lf['epiNeighbors'] = 3
    if case=='one-tree': cfg['options']['samplesPerPixel'] = 1
    if case=='reconnection': cfg['options']['reSTIRPathTracingOptions']['shiftMapping'] = 'Reconnection'
    if case=='rolled': cfg['camera'] = dict(up=[0.2, 1.0, 0.1])
    if case=='nominal': lf['epiGuidance'] = 'Nominal'
    if case=='gaussian': lf['filter'] = 'Gaussian'
    if case=='ssat': lf.update(jointPoolBuilder='SSAT', ssatSampler='PrunedRace', ssatPrunedViewCutoff=2, spatialNeighbors=3, angularNeighbors=3)
    folder.mkdir(parents=True)
    write(folder / 'settings.json', cfg)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_', 'SV_EQUAL_TIME', 'FALCOR_LF_', 'FALCOR_SHIFT_'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(folder), LF_EQUAL_TIME_SETTINGS=str(folder / 'settings.json'),
        FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
    if kind.startswith('split'): env['FALCOR_SHIFT_DIAGNOSTIC']='1'
    print('START', kind, case, phase, repeat, flush=True)
    with (folder / 'process.log').open('w') as log:
        p = subprocess.run([str(OUT / 'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12',
            '--script', str(OUT / 'worker.py')], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
    write(folder / 'exit.json', dict(returncode=p.returncode))
    assert p.returncode==0 and (folder / 'completion.json').exists(), folder
    assert '(Error)' not in (folder / 'process.log').read_text(errors='replace'), folder
    c.d.j.b.subset(read(folder / 'effective-properties.json'), {k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
    print('DONE', folder, flush=True)
    return folder


def build_diagnostic():
    cpp = ROOT / 'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'
    original = cpp.read_bytes()
    assert original == (OUT / 'original/ReSTIRPathTracingLF.cpp').read_bytes()
    body = original.decode('utf-8').replace('\r\n', '\n')
    body = replace(body, '#include <fstream>', '#include <fstream>\n#include <cstdlib>')
    old = '            dispatch(fused ? "LF reverse shifts" : "LF path shifts", mpLFShiftReuse, count * mLFReuseSlots * (fused ? 1u : 2u));'
    body = replace(body, old, '''            if (std::getenv("FALCOR_SHIFT_DIAGNOSTIC") && lfDirectReuse(*mpLightField) && !fused)
            {
                mpLFShiftReuse->getRootVar()["gShiftDirection"] = 1u;
                dispatch("LF forward shifts", mpLFShiftReuse, count * mLFReuseSlots);
                mpLFShiftReuse->getRootVar()["gShiftDirection"] = 2u;
                dispatch("LF reverse shifts", mpLFShiftReuse, count * mLFReuseSlots);
            }
            else
''' + old)
    dst = OUT / 'diagnostic'
    dst.mkdir(exist_ok=True)
    (dst / 'ReSTIRPathTracingLF.cpp').write_text(body, encoding='utf-8')
    deploy = ROOT / 'build/windows-ninja-msvc/bin/Release'
    snapshots = {}
    for rel in ['plugins/PathTracer.dll', 'plugins/PathTracer.pdb', 'PathTracer.pdb']:
        p = deploy / rel
        if p.exists():
            snap = OUT / 'original/deployment' / rel
            snap.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, snap)
            snapshots[rel] = snap
    cmd = OUT / 'build-diagnostic.cmd'
    cmd.write_text('@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
        f'"C:\\packman-repo\\chk\\cmake\\3.24.1+nv3-windows-x86_64\\bin\\cmake.exe" --build "{ROOT / "build/windows-ninja-msvc"}" --config Release --target PathTracer -j 8\n')
    try:
        cpp.write_text(body, encoding='utf-8')
        with (dst / 'build.log').open('w') as log:
            result = subprocess.run(['cmd', '/c', str(cmd)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        assert result.returncode == 0, dst / 'build.log'
        for rel in ['Falcor.dll', 'plugins/PathTracer.dll']:
            p = dst / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(deploy / rel, p)
    finally:
        cpp.write_bytes(original)
        for rel, snap in snapshots.items(): shutil.copy2(snap, deploy / rel)
    write(dst / 'completion.json', dict(complete=True, productionSourceRestored=sha(cpp)==sha(OUT/'original/ReSTIRPathTracingLF.cpp')))


def hardware(kind, mode='triage'):
    import profile_lf_hardware as h
    import analyze_lf_hardware as a
    busy = subprocess.run(['powershell', '-NoProfile', '-Command',
        '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
    assert not busy.stdout.strip(), busy.stdout
    for rel in ['Falcor.dll', 'plugins/PathTracer.dll']:
        shutil.copy2((OUT/'production' if kind=='production' else BASE/'runtime')/rel, OUT/'runtime'/rel)
    for rel, body in variant(kind).items():
        (OUT / 'runtime/shaders' / rel).write_text(body, encoding='utf-8')
        if kind=='production': shutil.copy2(OUT/'production/shaders'/rel,OUT/'runtime/shaders'/rel)
    h.OUT = OUT / 'hardware' / kind
    h.BASE, h.RUNTIME = OUT, OUT / 'runtime'
    h.prepare = lambda: None
    dst = h.OUT / mode
    dst.mkdir(parents=True, exist_ok=True)
    cfg = read(BASE / 'native/profile/production-0/settings.json')
    cfg.update(phase='hardware', hardwareLoopSeconds=150, validationCapture=True)
    write(dst / 'settings.json', cfg)
    assert h.run(mode, 1) == 0
    a.OUT = h.OUT
    if mode == 'triage': a.main(mode)
    archived = BASE / 'native/quality/production-0'
    x = c.d.rgb(archived / read(archived/'samples.json')[0]['image'])
    y = c.d.rgb(dst / read(dst/'validation.json')['image'])
    write(dst/'image-parity.json', dict(bitwise=bool(c.np.array_equal(x.view('u1'), y.view('u1')))))


def integrate():
    assert c.compare('direction', 'native', BASE/'native/quality/production-0')
    t = timings(['baseline','direction'])
    assert len(t['baseline']['processes']) == len(t['direction']['processes']) == 2
    assert all(t['direction'][k] < t['baseline'][k] for k in ['shiftMs','frameMs'])
    cpp = ROOT / 'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'
    shader = ROOT / 'Source/Modules' / SHADERS[0]
    assert sha(cpp) == sha(OUT / 'original/ReSTIRPathTracingLF.cpp')
    assert shader.read_text() == (OUT / 'original' / SHADERS[0]).read_text()
    bodies = variant('direction')
    s = bodies[SHADERS[0]]
    start = s.index('    // Two contiguous direction ranges')
    end = s.index('\n#else', start)
    s = s[:start] + '''#if LF_CACHE_POINT_VIEW
    // Eligible Point/full-sampling shifts use direction-homogeneous warps.
    // Pair IDs and candidate order are unchanged; no extra dispatch or storage.
    // The subtraction form also covers a final partial batch exactly.
    uint pairCount = gBatchCount * kLFCandidateSlots;
    uint token = index < pairCount ? index << 1 : ((index - pairCount) << 1) | 1u;
#else
    uint token = index;
#endif''' + s[end:]
    bodies[SHADERS[0]] = s
    dst = OUT / 'production'
    assert not dst.exists()
    for rel, body in bodies.items():
        p = dst / 'shaders' / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if rel == SHADERS[0]: p.write_text(body,encoding='utf-8')
        else: shutil.copy2(OUT/'original'/rel, p)
    shutil.copy2(cpp, dst / cpp.name)
    shader.write_text(s,encoding='utf-8')
    with (dst/'build.log').open('w') as log:
        p = subprocess.run(['cmd','/c',str(OUT/'build-diagnostic.cmd')],cwd=ROOT,
            stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    assert p.returncode==0, dst/'build.log'
    deploy = ROOT/'build/windows-ninja-msvc/bin/Release'
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:
        p = dst/rel
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(deploy/rel,p)
    for rel in SHADERS:
        assert sha(deploy/'shaders'/rel)==sha(dst/'shaders'/rel), rel
    write(dst/'build-complete.json',dict(complete=True))


def timings(kinds):
    result = {}
    archived = BASE / 'native/quality/production-0'
    reference = c.d.rgb(archived / read(archived/'samples.json')[0]['image'])
    for kind in kinds:
        rows = []
        for folder in sorted((OUT/'native/profile').glob(kind+'-*')):
            if folder.name.rsplit('-', 1)[0] != kind: continue
            if not (folder/'completion.json').exists(): continue
            w, p = read(folder/'wall-times.json'), read(folder/'profile.json')
            assert p['frame_count'] == 32
            gpu = {key:statistics.mean(v['records']) for key,v in p['events'].items() if key.endswith('/gpu_time')}
            actual = c.d.rgb(folder / read(folder/'validation.json')['image'])
            def stage(name): return sum(v for k,v in gpu.items() if k.endswith('/'+name+'/gpu_time'))
            rows.append(dict(process=folder.name, frameMs=statistics.median(w['beforeMs']+w['afterMs']),
                shiftMs=stage('LF path shifts'), forwardMs=stage('LF forward shifts'), reverseMs=stage('LF reverse shifts'),
                gatherMs=stage('LF reservoir gather'), preselectionMs=stage('LF weighted neighbor preselection'),
                imageBitwise=bool(c.np.array_equal(reference.view('u1'),actual.view('u1')))))
        if rows:
            result[kind] = {k:statistics.mean(row[k] for row in rows) for k in
                ['frameMs','shiftMs','forwardMs','reverseMs','gatherMs','preselectionMs']}
            result[kind]['processes'] = rows
    write(OUT/'timings.json', result)
    print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'run', 'compare', 'timings', 'build-diagnostic', 'hardware', 'integrate'])
    p.add_argument('--kind', default='baseline')
    p.add_argument('--case', default='point')
    p.add_argument('--phase', default='quality', choices=['quality', 'profile'])
    p.add_argument('--repeat', type=int, default=0)
    p.add_argument('--baseline')
    args = p.parse_args()
    prepare()
    if args.command == 'run':
        launch(args.kind, args.case, args.phase, args.repeat)
    elif args.command == 'compare':
        assert c.compare(args.kind, args.case, args.baseline)
    elif args.command == 'timings':
        timings(tuple(args.kind.split(',')))
    elif args.command == 'build-diagnostic':
        build_diagnostic()
    elif args.command == 'hardware':
        hardware(args.kind)
    elif args.command == 'integrate':
        integrate()


if __name__ == '__main__':
    main()

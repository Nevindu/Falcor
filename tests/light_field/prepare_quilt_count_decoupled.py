"""Private SSA N/K benchmark build. Restore production source/binary in finally."""
from pathlib import Path
import shutil
import subprocess
import json
from single_view_equal_time import read,write,sha,IGNORE
from benchmark_quilt_pure_epi import runtime_hashes
from benchmark_quilt_ssa8_decoupled_pt import ROOT,BASE,OUT as PREVIOUS,QUAL,SEEDS
import epi_transport_probe as probe

OUT=ROOT/'build/lf-quilt-lambertian-support/20261029/ssa-count-decoupled'
HOST=ROOT/'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'
DEPLOY=ROOT/'build/windows-ninja-msvc/bin/Release'
SHADER=Path('shaders/ReSTIRPathTracing/LFReuse.cs.slang')
ARMS={'SSA-1-1':(1,1),'SSA-2-2':(2,2),'SSA-4-4':(4,4),'SSA-8-8':(8,8),'SSA-8-1':(8,1),'SSA-8-6':(8,6),'SSS':(0,6)}
STRIDE=8191
RECORD_WORDS=148

def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)

def patch_host(s):
    s=once(s,'if (options.neighbors == "QuiltEPIDisk") return 6;',
        'if (options.neighbors == "QuiltEPIDisk") return std::max(6u, options.angularNeighbors); // PRIVATE N/K capacity')
    s=once(s,'neighbors["spatialCount"] = options.spatialNeighbors;',
        'neighbors["spatialCount"] = options.neighbors == "QuiltEPIDisk" ? ((round == 2 && options.quiltViewCount > 1) ? options.angularNeighbors : 6u) : options.spatialNeighbors;')
    marker='''        for (uint32_t base = 0; base < getLightFieldReuseTargetCount(); base += mLFReuseBatch)
        {
            uint32_t count = std::min(mLFReuseBatch, getLightFieldReuseTargetCount() - base);'''
    repl='''        const uint32_t roundSlots = options.neighbors == "QuiltEPIDisk" ? ((round == 2 && options.quiltViewCount > 1) ? options.angularNeighbors : 6u) : mLFReuseSlots;
        const uint32_t roundBatch = options.neighbors == "QuiltEPIDisk" ? std::min(kLFMaxBatchTargets, (kLFReusePairCapacity / std::max(1u, roundSlots) / 64u) * 64u) : mLFReuseBatch;
        for (uint32_t base = 0; base < getLightFieldReuseTargetCount(); base += roundBatch)
        {
            uint32_t count = std::min(roundBatch, getLightFieldReuseTargetCount() - base);'''
    s=once(s,marker,repl)
    s=once(s,'mpLFShiftReuse, count * mLFReuseSlots * (fused ? 1u : 2u)', 'mpLFShiftReuse, count * roundSlots * (fused ? 1u : 2u)')
    s=once(s,'const uint32_t scratchSlots = std::max(1u, std::max(mLFReuseBatch * mLFReuseSlots, temporalSlots));',
        'const uint32_t scratchSlots = mpLightField->getOptions().neighbors == "QuiltEPIDisk" ? kLFReusePairCapacity : std::max(1u, std::max(mLFReuseBatch * mLFReuseSlots, temporalSlots));')
    s=once(s,'const uint32_t forwardSlots = fused ? 1u : std::max(1u, mLFReuseBatch * mLFReuseSlots);',
        'const uint32_t forwardSlots = mpLightField->getOptions().neighbors == "QuiltEPIDisk" ? kLFReusePairCapacity : (fused ? 1u : std::max(1u, mLFReuseBatch * mLFReuseSlots));')
    s=once(s,'if (!useLFAnchorRGBReuse() && mpLightField->getOptions().separatePrimaryEmission)',
        'if (!useLFAnchorRGBReuse() && mpLightField->getOptions().separatePrimaryEmission && mpLightField->getOptions().neighbors != "QuiltEPIDisk") // PRIVATE compact probes: no full reservoir sidecar')
    return s

def patch_shaders(runtime):
    p=runtime/'shaders/ReSTIRPathTracing/LFNeighbors.slang'
    s=p.read_text();s=once(s,'#if LF_QUILT_DISK\n        return 6u;','#if LF_QUILT_DISK\n        return spatialCount; // PRIVATE: host binds the actual round proposal count')
    p.write_text(s,encoding='utf-8')
    p=runtime/'shaders/ReSTIRPathTracing/LFQuiltDisk.slang';s=p.read_text()
    s=once(s,'inout SampleGenerator rng, out uint selected[16])','inout SampleGenerator rng, uint neighborCount, out uint selected[16])')
    s=s.replace('kLFQuiltDiskNeighbors','neighborCount')
    s=once(s,'static const uint neighborCount = 6;','// PRIVATE: neighbor count is explicit per reuse round.')
    s=once(s,'uint ranks[neighborCount];','uint ranks[8];')
    p.write_text(s,encoding='utf-8')
    p=runtime/SHADER;s=p.read_text()
    s=once(s,'static const uint kLFCandidateSlots = LF_REUSE_SLOTS;',
        '#define kLFCandidateSlots (gNeighbors.requestedCount()) // PRIVATE active pair stride')
    s=once(s,'scheduledDisk.select(gLF, id, gNeighbors.depthGuidance(id).x, quiltRng, groups);',
        'scheduledDisk.select(gLF, id, gNeighbors.depthGuidance(id).x, quiltRng, gNeighbors.requestedCount(), groups);')
    s=once(s,'(gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + i',
        '(gRound * gNeighborDiagnosticCount + sample) * LF_REUSE_SLOTS + i')
    p.write_text(s,encoding='utf-8')

def instrument_runtime(pr):
    probe.SLOTS=8;probe.RECORD_WORDS=RECORD_WORDS
    uninstrumented=(OUT/'runtime'/SHADER).read_text().replace('(gRound * gNeighborDiagnosticCount + sample) * LF_REUSE_SLOTS + i',
        '(gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + i')
    s=probe.instrument(uninstrumented,stride=STRIDE)
    s=s.replace('gNeighborDiagnosticCount * kLFCandidateSlots','gNeighborDiagnosticCount * LF_REUSE_SLOTS')
    s=s.replace('slot < 6u;','slot < 8u;')
    s=once(s,'gNeighborDiagnostic[epiProbeBase + 8u] = central.pathFlags.flags;', '''gNeighborDiagnostic[epiProbeBase + 8u] = central.pathFlags.flags;
        gNeighborDiagnostic[epiProbeBase + 15u] = gNeighbors.requestedCount();
        float2 guide = gNeighbors.depthGuidance(id);
        LFQuiltDisk angularProbe = gQuiltDisk;
        angularProbe.pureEPI = true;
        uint2 eligibleWindow = angularProbe.inBoundsViews(gLF, id, guide.x);
        gNeighborDiagnostic[epiProbeBase + 144u] = eligibleWindow.y > 0u ? eligibleWindow.y - 1u : 0u;
        gNeighborDiagnostic[epiProbeBase + 145u] = asuint(guide.x);
        gNeighborDiagnostic[epiProbeBase + 146u] = asuint(guide.y);''')
    (pr/SHADER).write_text(s,encoding='utf-8')

def main():
    if (OUT/'private-build.json').exists():return
    OUT.mkdir(exist_ok=True,parents=True)
    assert shutil.disk_usage(ROOT).free>8*2**30
    backup=OUT/'build-backup';backup.mkdir(exist_ok=True)
    source=HOST.read_bytes()
    if (backup/'ReSTIRPathTracingLF.cpp').exists():assert source==(backup/'ReSTIRPathTracingLF.cpp').read_bytes()
    else:(backup/'ReSTIRPathTracingLF.cpp').write_bytes(source)
    for name in ['PathTracer.dll','PathTracer.pdb']:
        p=DEPLOY/'plugins'/name
        if p.exists() and not (backup/name).exists():shutil.copy2(p,backup/name)
    runtime=OUT/'runtime'
    if not runtime.exists():shutil.copytree(QUAL/'runtime',runtime,ignore=IGNORE);patch_shaders(runtime)
    code=patch_host(source.decode('utf-8').replace('\r\n','\n'))
    (OUT/'private-ReSTIRPathTracingLF.cpp').write_text(code,encoding='utf-8')
    bat=OUT/'build-private.bat'
    bat.write_text('@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvarsx86_amd64.bat" >nul\nif errorlevel 1 exit /b %errorlevel%\n"C:\\packman-repo\\chk\\ninja\\1.10.2+pipeline2996563-windows-x86_64\\ninja.exe" -C build/windows-ninja-msvc -f build-Release.ninja PathTracer\nexit /b %errorlevel%\n')
    attempt=len(list(OUT.glob('build-attempt-*.log')))
    try:
        HOST.write_text(code,encoding='utf-8')
        with (OUT/f'build-attempt-{attempt}.log').open('w') as log:
            p=subprocess.run(['cmd','/c',str(bat)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        assert p.returncode==0, f'Private build failed; see build-attempt-{attempt}.log'
        shutil.copy2(DEPLOY/'plugins/PathTracer.dll',runtime/'plugins/PathTracer.dll')
    finally:
        HOST.write_bytes(source)
        for name in ['PathTracer.dll','PathTracer.pdb']:
            if (backup/name).exists():shutil.copy2(backup/name,DEPLOY/'plugins'/name)
        assert HOST.read_bytes()==source
    # Instrument only a separate runtime, with enough fixed-width storage for 8 neighbors.
    pr=OUT/'probe-runtime';shutil.copytree(runtime,pr,ignore=IGNORE)
    instrument_runtime(pr)
    for n in ['cornell_box.pyscene','calibration.json']:shutil.copy2(PREVIOUS/n,OUT/n)
    write(OUT/'private-build.json',dict(productionSourceSHA256=sha(HOST),privateSourceSHA256=sha(OUT/'private-ReSTIRPathTracingLF.cpp'),
        productionBinaryRestored=sha(DEPLOY/'plugins/PathTracer.dll')==sha(backup/'PathTracer.dll'),
        runtimeHashes={n:runtime_hashes(OUT/n) for n in ['runtime','probe-runtime']},
        hostChanges='Per-round active count/dispatch; max(6,K) allocation; compact probe export. Production source and DLL restored.',
        probe=dict(stride=STRIDE,recordWords=RECORD_WORDS,slots=8)))
    print('PRIVATE_COUNT_BUILD_COMPLETE',flush=True)

if __name__=='__main__':main()

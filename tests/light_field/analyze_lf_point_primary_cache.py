"""Summarize the frozen point-hit-cache experiment without rerendering."""
import difflib
from pathlib import Path
import shutil
import statistics as st
import xml.etree.ElementTree as ET

from benchmark_lf_point_primary_cache import ROOT, OUT, ORIGINAL, read, write, sha, runtime_hashes

PT='/onFrameRender/RenderGraphExe::execute()/PathTracer/'
REUSE=PT+'LF reservoir pipeline/LF spatial angular reuse'
EVENTS={
    'GPU frame interval':'/onFrameRender',
    'Initial path tracing':PT+'tracePass',
    'LF target initialization':PT+'LF reservoir pipeline/LF initialize targets',
    'Total spatial reuse':REUSE,
    'Neighbor selection':REUSE+'/LF neighbor selection',
    'Path shifts':REUSE+'/LF path shifts',
    'Reservoir gather':REUSE+'/LF reservoir gather',
}


def summarize(values):
    return dict(mean=st.mean(values),min=min(values),max=max(values),
                stddev=st.stdev(values) if len(values)>1 else 0,processMeans=values)


def profile(folder):
    p=read(folder/'profile.json')
    assert p['frame_count']==32
    w=read(folder/'wall-times.json')
    result=dict(wallOffMs=st.mean(w['beforeMs']+w['afterMs']),wallOnMs=st.mean(w['profiledMs']))
    for name,path in EVENTS.items():
        event=p['events'].get(path+'/gpu_time')
        if event:
            assert len(event['records'])==32
            result[name]=st.mean(event['records'])
    return result


def main():
    groups={}; runs={}
    for variant in ('off-coarse','on-coarse','off-fine','on-fine'):
        group=[]
        for repeat in (1,2,3):
            name=f'{variant}-{repeat}'
            row=profile(OUT/'profile'/name)
            group.append(row); runs[name]=row
        groups[variant]={key:summarize([r[key] for r in group]) for key in group[0]}
    comparisons=[]
    for label,key,granularity in [('Frame wall time (profiler OFF)','wallOffMs','coarse')]+[
            (k,k,'fine') for k in EVENTS]:
        old=groups['off-'+granularity][key]['mean']; new=groups['on-'+granularity][key]['mean']
        comparisons.append(dict(metric=label,offMs=old,onMs=new,savedMs=old-new,
            reductionPercent=100*(old-new)/old,speedup=old/new,
            pairedSavingsMs=[runs[f'off-{granularity}-{i}'][key]-runs[f'on-{granularity}-{i}'][key] for i in (1,2,3)]))
    native=read(OUT/'native-validation.json')
    regression=read(OUT/'regression-validation.json')
    assert len(native)==3 and all(len(c['images'])==8 for c in native)
    assert len(regression)==8, 'Regression campaign is incomplete'
    assert all(c['allBitwiseEqual'] for c in native+regression)
    unit_cases=[]
    for path in sorted((OUT/'unit-tests').glob('*.xml')):
        tree=ET.parse(path)
        cases=tree.findall('.//testcase')
        assert len(cases)==1 and not tree.findall('.//failure') and not tree.findall('.//error')
        assert not tree.findall('.//skipped')
        unit_cases.append(cases[0].get('name'))
    assert len(unit_cases)==9
    write(OUT/'unit-test-summary.json',dict(passed=9,failed=0,tests=unit_cases))
    original=read(OUT/'manifest.json')
    assert original['runtimeHashes']==runtime_hashes(OUT/'runtime')
    result=dict(groups=groups,runs=runs,comparisons=comparisons,nativeValidation=native,
        regressionValidation=regression,addedCacheBytes=1440*2560*3*16,
        unitTests=dict(passed=9,failed=0,tests=unit_cases),
        originalCapturesBitwiseEqual=True,runtimeUnchanged=True,
        originalHistoricalFrameMs=53.792999940924346,previousProfileShiftMs=27.9404,
        note='Use fresh cache-off/on controls for savings. Historical measurements are contextual only.')
    write(OUT/'results.json',result)
    report(result)
    # Update the turn-only source patch and snapshots, including the option docs.
    changes=[]
    for before in (OUT/'before').rglob('*'):
        if not before.is_file(): continue
        rel=before.relative_to(OUT/'before'); after=OUT/'after'/rel
        after.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,after)
        changes.extend(difflib.unified_diff(before.read_text().splitlines(True),after.read_text().splitlines(True),
                       fromfile='a/'+rel.as_posix(),tofile='b/'+rel.as_posix()))
    (OUT/'implementation.patch').write_text(''.join(changes))
    for script in ('benchmark_lf_point_primary_cache.py','analyze_lf_point_primary_cache.py'):
        shutil.copy2(ROOT/'tests/light_field'/script,OUT/script)
    write(OUT/'delivery-audit.json',dict(runtimeUnchanged=True,profileProcesses=12,gpuFrames=384,
        nativeDistinctSeeds=8,regressionCases=len(regression),
        unitTestsPassed=len(unit_cases),
        hashes={p.name:sha(p) for p in (OUT/'REPORT.md',OUT/'results.json',OUT/'implementation.patch',
            OUT/'benchmark_lf_point_primary_cache.py',OUT/'analyze_lf_point_primary_cache.py')}))
    for row in comparisons:
        print(f"{row['metric']}: {row['offMs']:.4f} -> {row['onMs']:.4f} ms ({row['reductionPercent']:+.2f}% reduction)")


def report(r):
    def link(label,path): return f'[{label}](<{Path(path).as_posix()}>)'
    frame=r['comparisons'][0]; shift=next(v for v in r['comparisons'] if v['metric']=='Path shifts')
    initial=next(v for v in r['comparisons'] if v['metric']=='Initial path tracing')
    lines=[
        '**Point-mode LF primary-hit cache: implementation and native gated-disk profile**', '',
        f"The cache preserves the tested images and reduces path-shift time, but **does not establish a whole-frame speedup on Cornell Box**. Unprofiled frame time changed from **{frame['offMs']:.3f} to {frame['onMs']:.3f} ms**, effectively unchanged within the observed variation. The path-shift GPU stage changed from **{shift['offMs']:.3f} to {shift['onMs']:.3f} ms** ({shift['reductionPercent']:.2f}% reduction). All eight tested native images are bit-for-bit identical with the cache on, with it off, and to the original saved captures.",
        '',
        'Settings: Cornell Box, 1440x2560 native interlaced output, 1 initial RIS tree, 3 reuse rounds, 6 proposal slots, radius 10 panel pixels, single-view disk sampling and geometry gate over LF subpixels, Point filter, Reconnection shift, separate DI retained in final image, repurposing OFF, temporal reuse OFF, explicit decoupled shading OFF. Candidate coverage, random seeds and estimator weights are unchanged.',
        '', '**Implementation**', '',
        '`lightFieldOptions.cachePointPrimaryHits` defaults to true. It is active only for LF ReSTIR with Point filtering, repurposing disabled and temporal reuse disabled. Other cases compile the original tracing path. Setting it false disables the cache, including allocation and initial-hit stores, for an exact controlled comparison.',
        '',
        'Initial path generation stores the full 16-byte HitInfo, including misses, for sample index zero at every target. All point-mode initial trees use the same primary ray, so the cache does not depend on the RIS winner. Spatial reuse loads this immutable per-frame buffer at the destination target. Ray construction is retained to produce the same direction; primary intersection traversal is omitted. Material evaluation, reconnection visibility and any Hybrid prefix replay remain unchanged.',
        '',
        f"The cache applies only to the nominal-target wrapper. Arbitrary-center and previous-camera queries retain tracing. The initial path pass refreshes the cache each frame. It adds {r['addedCacheBytes']:,} bytes ({r['addedCacheBytes']/2**20:.2f} MiB) at native resolution.",
        '', '**Controlled timing results**', '',
        '| Metric | Cache OFF ms | Cache ON ms | Saved ms | Reduction |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in r['comparisons']:
        lines.append(f"| {row['metric']} | {row['offMs']:.3f} | {row['onMs']:.3f} | {row['savedMs']:+.3f} | {row['reductionPercent']:+.2f}% |")
    lines += ['',
        f"The initial trace pass increases from {initial['offMs']:.3f} to {initial['onMs']:.3f} ms (+{-initial['savedMs']:.3f} ms) with cache capture enabled, offsetting most of the {shift['savedMs']:.3f} ms shift-stage saving. This is a measured pass-time tradeoff, not proof that all the increase is DRAM writing: shader compilation/register behavior and memory access also change. Removing a large count of coherent queries against this small scene does not translate into a large frame-time saving. The cache adds 168.75 MiB and can be disabled with the option; its performance benefit in larger scenes has not been measured.",
        '',
        'GPU rows are nested: the frame contains all stages, and total spatial reuse contains selection, shifts and gathering. Do not add all rows. Wall time and GPU intervals use different timing boundaries. The shift stage contains tracing, material/estimator arithmetic and buffer accesses; its time is not pure RT-unit utilization.',
        '',
        'Three independent processes per combination of cache ON/OFF and coarse/fine GPU scopes, in balanced order: 12 processes and 384 captured GPU frames. Each process uses two seconds of preconditioning, 24 warmup + 16 profiler-disabled wall-time samples, 24 warmup + 33 profile frames (32 valid GPU records), then another 24 warmup + 16 profiler-disabled wall-time samples. Headline frame times use coarse-scope configurations with the profiler disabled; shift times use fine scopes with the profiler enabled. Seed assignment, captures and statistics readback are outside timed regions. Means weight each process equally.',
        '',
        '| Variant | Unprofiled wall mean ms | Range of process means | Profiled wall mean ms | GPU frame mean ms |',
        '|---|---:|---:|---:|---:|',
    ]
    for name,g in r['groups'].items():
        w=g['wallOffMs']
        lines.append(f"| {name} | {w['mean']:.3f} | {w['min']:.3f}–{w['max']:.3f} | {g['wallOnMs']['mean']:.3f} | {g['GPU frame interval']['mean']:.3f} |")
    lines += ['',
        'The earlier equal-time benchmark was 53.793 ms; the earlier GPU profile measured a 27.940 ms shift stage. These historical values are context. Savings above use new cache-off/on runs from the same frozen rebuilt runtime, not subtraction across campaigns.',
        '', '**Image and fallback validation**', '',
        'The eight original native seeds are 100000, 204729, 309458, 414187, 518916, 623645, 728374 and 833103. All RGB float32 components match bit for bit across the three-way comparison (original, rebuilt cache OFF, rebuilt cache ON), with maximum absolute difference zero. Therefore error metrics against the same reference are unchanged for these images; a new reference render was unnecessary.',
        '',
        'Additional 144x256 A/B cases validate 32 initial trees; Hybrid shifting; camera movement to an all-miss view and back; Box and Gaussian filters; repurposing; and temporal reuse. An 88x48 quilt A/B checks the other target layout using its supported one-round setting. The repurposing check uses DI inside reservoirs, as separate DI requires singleton targets. Point/multi-tree, Hybrid, quilt and camera cases activate the cache. Filtered, repurposed and temporal cases report cache disabled and zero cache bytes. Every compared image matches bit for bit. Logs, settings, effective properties and statistics are preserved per run. Two initially unsupported test configurations (quilt with three rounds; repurposing with separate DI) were rejected before rendering; their logs are retained in folders with invalid-config descriptions.',
        '',
        'Release PathTracer, Mogwai and FalcorTest built successfully. Nine existing unit tests passed: options, grouping, native addressing, interlaced and quilt cameras, initial trees, single-view disk selection, reuse estimator and filter normalization (two CPU and seven D3D12 tests). The frozen executable/DLL/shader hashes remained unchanged throughout the campaign. This optimization removes redundant spatial primary intersections in the eligible mode; it does not remove reconnection visibility rays or eliminate the rest of the path-shift stage.',
        '',
        'Source: '+link('cached hit read and fallback',ROOT/'Source/Modules/ReSTIRPathTracing/LFShift.slang')+', '+
        link('initial hit capture',ROOT/'Source/RenderPasses/PathTracer/PathTracer.slang')+', '+
        link('option documentation',ROOT/'docs/light_field/CONFIGURATION.md')+'.',
        '',
        'Evidence: '+link('results.json',OUT/'results.json')+', '+link('turn-only implementation.patch',OUT/'implementation.patch')+', '+
        link('reproducible campaign',ROOT/'tests/light_field/benchmark_lf_point_primary_cache.py')+', '+
        link('unit-test results',OUT/'unit-test-summary.json')+'.',
    ]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': main()

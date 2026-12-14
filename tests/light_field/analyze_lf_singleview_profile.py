"""Reduce non-overlapping GPU timestamp regions for the LF/SV gated-disk replay."""
import json
from pathlib import Path
import statistics as st
import numpy as np
import OpenEXR

from profile_lf_singleview_disk import OUT, LF, SV, ROOT, read, write

BASE = '/onFrameRender/RenderGraphExe::execute()/'
PT = BASE + 'PathTracer/'
LFR = PT + 'LF reservoir pipeline/LF spatial angular reuse/'
SVR = PT + 'ReSTIRPathTracing::updateReSTIRPT/spatialResampling/'


def summary(values):
    return dict(mean=st.mean(values), min=min(values), max=max(values),
                stddev=st.stdev(values) if len(values)>1 else 0, values=values)


def image(path):
    with OpenEXR.File(str(path)) as exr:
        return next(iter(exr.channels().values())).pixels[..., :3].copy()


def run(folder):
    profile = read(folder/'profile.json')
    assert profile['frame_count'] == 32
    events = profile['events']
    gpu = {k[:-9]:st.mean(v['records']) for k,v in events.items() if k.endswith('/gpu_time')}
    assert all(len(v['records']) == 32 for v in events.values())
    wall = read(folder/'wall-times.json')
    result = dict(gpuMs=gpu, wallOffMs=summary(wall['beforeMs']+wall['afterMs']),
                  wallOnMs=summary(wall['profiledMs']),
                  wallBeforeMs=st.mean(wall['beforeMs']),wallAfterMs=st.mean(wall['afterMs']))
    result['gpuFrameMs'] = gpu['/onFrameRender']
    result['gpuGraphMs'] = gpu[BASE[:-1]]
    result['cpuFrameMs'] = st.mean(events['/onFrameRender/cpu_time']['records'])
    if folder.name.startswith('lf-fine'):
        categories = {
            'Initial path tracing and setup':gpu[PT+'tracePass'],
            'Neighbor selection and gate':gpu[LFR+'LF neighbor selection'],
            'Shift evaluation and reservoir merge':gpu[LFR+'LF path shifts']+gpu[LFR+'LF reservoir gather'],
            'LF anchor and target initialization':gpu[PT+'LF select anchors']+gpu[PT+'LF reservoir pipeline/LF initialize targets'],
            'Reuse queue/dispatch residual':gpu[LFR[:-1]]-sum(gpu[LFR+k] for k in ('LF neighbor selection','LF path shifts','LF reservoir gather')),
        }
    elif folder.name.startswith('sv'):
        categories = {
            'Initial path tracing and setup':gpu[BASE+'VBufferRT']+gpu[PT+'generatePaths']+gpu[PT+'tracePass'],
            'Neighbor selection and gate':gpu[SVR+'produceRetraceWorkload'],
            'Shift evaluation and reservoir merge':gpu[SVR+'spatialResampling'],
            'LF anchor and target initialization':0.,
            'Reuse queue/dispatch residual':gpu[SVR[:-1]]-gpu[SVR+'produceRetraceWorkload']-gpu[SVR+'spatialResampling'],
        }
    else:
        return result
    categories['Other frame work and gaps'] = gpu['/onFrameRender']-sum(categories.values())
    assert abs(sum(categories.values())-gpu['/onFrameRender']) < 1e-8
    result['categoriesMs'] = categories
    return result


def main():
    runs = {f'{name}-{i}':run(OUT/f'{name}-{i}')
            for name in ('sv','lf-coarse','lf-fine') for i in (1,2,3)}
    aggregates = {}
    for name in ('sv','lf-coarse','lf-fine'):
        selected = [runs[f'{name}-{i}'] for i in (1,2,3)]
        aggregate = {key:summary([r[key] for r in selected])
                     for key in ('gpuFrameMs','gpuGraphMs','cpuFrameMs','wallBeforeMs','wallAfterMs')}
        aggregate['wallOffMs'] = summary([r['wallOffMs']['mean'] for r in selected])
        aggregate['wallOnMs'] = summary([r['wallOnMs']['mean'] for r in selected])
        aggregate['gpuMs'] = {key:summary([r['gpuMs'][key] for r in selected]) for key in selected[0]['gpuMs']}
        if 'categoriesMs' in selected[0]:
            aggregate['categoriesMs'] = {key:summary([r['categoriesMs'][key] for r in selected])
                                         for key in selected[0]['categoriesMs']}
        aggregates[name] = aggregate
    lf,sv,coarse = [aggregates[name] for name in ('lf-fine','sv','lf-coarse')]
    delta = lf['gpuFrameMs']['mean']-sv['gpuFrameMs']['mean']
    rows=[]
    for key in lf['categoriesMs']:
        l=lf['categoriesMs'][key]['mean']; s=sv['categoriesMs'][key]['mean']
        rows.append(dict(category=key,lfMs=l,svMs=s,extraMs=l-s,shareOfExtraPercent=100*(l-s)/delta,
                         extraBeyondThreeTimesSV=l-3*s,ratio=l/s if s else None))
    validation=[]
    for name,reference in [('sv',SV/'validation/reuse-native'),('lf-coarse',LF/'quality/gated-1'),('lf-fine',LF/'quality/gated-1')]:
        folder=OUT/(name+'-1')
        captured=read(folder/'validation.json')
        original=read(reference/'samples.json')[0]
        assert captured['seed']==original['seed']==100000
        a=image(folder/captured['image']); b=image(reference/original['image'])
        equal=np.array_equal(a.view(np.uint32),b.view(np.uint32))
        validation.append(dict(variant=name,reference=str(reference/original['image']),
            capture=str(folder/captured['image']),bitwiseEqual=bool(equal),
            maxAbsDifference=float(np.max(np.abs(a-b))),shape=list(a.shape)))
        assert equal,validation[-1]
    assert read(OUT/'provenance.json')['runtimeUnchanged']
    stats=read(LF/'quality/gated-1/samples.json')[0]['statistics']
    n=1440*2560; nlf=n*3
    diag=read(LF/'diagnostic/gated/samples.json')
    primary_queries=[d['statistics']['reuseForwardShifts']+d['statistics']['reuseReverseShifts'] for d in diag]
    memory=dict(
        note='Allocation sizes and nominal shader-level byte volumes; not measured DRAM traffic or stall time.',
        lfReservoirStrideBytes=stats['reservoirBankBytes']//(4*nlf),svReservoirStrideBytes=80,
        lfReservoirBankBytes=stats['reservoirBankBytes'],svReservoirBankBytes=n*80*2,
        reservoirAllocationRatio=stats['reservoirBankBytes']/(n*80*2),
        lfGeometryCacheBytes=stats['compatibilityHitBytes'],
        lfCandidateScratchBytes=stats['reuseBatchTargets']*6*16,
        lfForwardScratchBytes=stats['forwardResultBytes'],
        lfNeighborIndexBytes=stats['neighborIndexBytes'],
        lfProposalPairsPerFrame=nlf*6*3,
        nominalCandidateRecordWritesBytes=nlf*6*3*16,
        nominalForwardResultWritesBytes=nlf*6*3*20,
        nominalRoundOutputReservoirWritesBytes=nlf*3*96,
        qualification='Nominal full-record stores exclude cache reuse, compiler dead-store elimination, reads, extra updates, geometry and render targets. Do not divide by frame time and call it DRAM bandwidth.')
    result=dict(runs=runs,aggregates=aggregates,stageComparison=rows,imageValidation=validation,
        wallRatio=coarse['wallOffMs']['mean']/sv['wallOffMs']['mean'],
        gpuRatio=lf['gpuFrameMs']['mean']/sv['gpuFrameMs']['mean'],gpuDeltaMs=delta,
        fineVsCoarseGPUPercent=100*(lf['gpuFrameMs']['mean']/coarse['gpuFrameMs']['mean']-1),
        memory=memory,primaryShiftQueries=dict(source=str(LF/'diagnostic/gated/samples.json'),
            seeds=[d['seed'] for d in diag],counts=primary_queries,mean=st.mean(primary_queries),
            note='Existing same-runtime, same-preset success-counter diagnostics; separate from the new 96-frame GPU profiles. One primary query per counted active shift by source inspection.'),
        limitations=['No hardware RT/memory counters available; timings include mixed computation, memory and synchronization.',
            'Single-view shift and merge are fused, so their individual times cannot be obtained from these scopes.',
            'Residuals include unmarked resolve, copies, barriers, application work and GPU queue idle gaps, not pure memory stalls.',
            'These profiles replay frozen configurations; they do not change previous equal-time matching or image-error results.'])
    write(OUT/'results.json',result)
    report(result)
    print(json.dumps(dict(wallRatio=result['wallRatio'],gpuRatio=result['gpuRatio'],
        stages=rows,overhead=result['fineVsCoarseGPUPercent'],validation=validation),indent=2))


def report(result):
    a=result['aggregates']; lf=a['lf-fine']; sv=a['sv']; coarse=a['lf-coarse']
    m=result['memory']
    link=lambda label,path: f'[{label}](<{Path(path).as_posix()}>)'
    lines=[
        '**LF gated disk versus single-view: measured GPU stage profile — 13 October 2026**',
        '',
        'Most of the extra frame time is in the work performed for spatial reuse. Initial path generation accounts for about 11% of the extra GPU interval; shift evaluation plus reservoir merging accounts for about 63%, and neighbor selection about 8%. Ray tracing also occurs inside shift evaluation, so these percentages are stage attribution, not a split of RT-unit time versus memory stalls.',
        '',
        'The measured GPU interval is %.3f ms for LF versus %.3f ms for single-view (%.3fx). The complete reuse stage is %.3f ms versus %.3f ms. The shift-and-merge component alone scales almost exactly 3x (%.4fx). LF maintains 11,059,200 targets; single-view maintains 3,686,400.' % (
            lf['gpuFrameMs']['mean'],sv['gpuFrameMs']['mean'],result['gpuRatio'],
            lf['gpuMs'][LFR[:-1]]['mean'],sv['gpuMs'][SVR[:-1]]['mean'],
            result['stageComparison'][2]['ratio']),
        '', '**Configuration and measurement**', '',
        'Replayed the original frozen runtimes and settings: native Cornell 1440x2560, 1 initial RIS tree, 3 spatial reuse rounds, 6 unpaired disk proposal slots, radius 10 panel pixels, Reconnection shifts, point/center primaries, separate DI retained in the image, temporal reuse and LF repurposing off, explicit decoupled shading off. LF uses the single-view disk sampling and geometry gate over subpixels. No production renderer or shader was edited.',
        '',
        'Nine separate processes: three single-view, three LF with coarse scopes, and three LF with fine reuse scopes, with rotating order. Each process performs two seconds of preconditioning, 24 warmup frames and 16 profiler-disabled timing frames; 24 profiler-enabled warmup frames and 33 captured frames (32 records because Falcor initializes capture lanes on the first); then 24 warmup and 16 more profiler-disabled timing frames. Seeds match between methods. Timings include GPU completion waits; seed assignment, image capture and statistics readback are outside the measured region. Reported averages weight each of the three processes equally.',
        '',
        '| Configuration | Profiler OFF wall time, ms | Range of three process means | GPU interval with profiler ON, ms | Wall time with profiler ON, ms |',
        '|---|---:|---:|---:|---:|',
    ]
    for label,key in [('Single-view','sv'),('LF coarse scopes','lf-coarse'),('LF fine scopes','lf-fine')]:
        row=a[key]
        lines.append(f"| {label} | {row['wallOffMs']['mean']:.3f} | {row['wallOffMs']['min']:.3f}–{row['wallOffMs']['max']:.3f} | {row['gpuFrameMs']['mean']:.3f} | {row['wallOnMs']['mean']:.3f} |")
    lines += ['',
        f"The new profiler-disabled LF/coarse versus single-view wall-time ratio is {result['wallRatio']:.3f}x; the earlier equal-time campaign measured 53.793/15.9664 = 3.369x. The GPU profile ratio is {result['gpuRatio']:.3f}x. These are different measurement windows and timing definitions; no old equal-time matches or error results have been changed. Fine-scope LF GPU time differs from coarse by {result['fineVsCoarseGPUPercent']:+.2f}%; fine-scope profiled wall time is {100*(lf['wallOnMs']['mean']/lf['wallOffMs']['mean']-1):.2f}% higher than its unprofiled wall time. Treat small differences at this scale as run/instrumentation variability.",
        '', '**Non-overlapping GPU stage attribution**', '',
        '| Stage | Single-view ms | LF ms | LF minus SV ms | Share of extra GPU time |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in result['stageComparison']:
        lines.append(f"| {row['category']} | {row['svMs']:.3f} | {row['lfMs']:.3f} | {row['extraMs']:+.3f} | {row['shareOfExtraPercent']:.1f}% |")
    lines += [f"| Total | {sv['gpuFrameMs']['mean']:.3f} | {lf['gpuFrameMs']['mean']:.3f} | {result['gpuDeltaMs']:.3f} | 100% |", '',
        'The LF reuse components are %.3f ms for neighbor selection, %.3f ms for path shifts, and %.3f ms for reservoir gathering, summed over all three rounds and all batches. Single-view combines shift evaluation, reconnection visibility and reservoir merging in one %.3f ms shader; it cannot be split further using the existing scopes.' % (
            lf['gpuMs'][LFR+'LF neighbor selection']['mean'],lf['gpuMs'][LFR+'LF path shifts']['mean'],
            lf['gpuMs'][LFR+'LF reservoir gather']['mean'],sv['gpuMs'][SVR+'spatialResampling']['mean']),
        '',
        'Single-view initial work includes VBufferRT, generatePaths and tracePass. LF tracePass includes primary queries, path tracing, shading, initial RIS and primary geometry cache writes. Neighbor selection includes the geometry gate and its buffer accesses. In pure Reconnection, the single-view spatialRetrace queue is empty; its roughly 0.48 ms is dispatch/queue checking, not its total ray-tracing cost. Reconnection visibility rays are inside the fused spatialResampling pass.',
        '',
        'LF anchor/target initialization takes %.3f ms despite repurposing being disabled. It includes anchor selection, a full reservoir copy in queueAnchorShifts, empty anchor-shift dispatches, and initial luminance-to-channel reservoir conversion/merge. There are no active anchor transport shifts in this configuration. This is additional initialization work, not additional scene-ray traversal.' % result['stageComparison'][3]['lfMs'],
        '',
        'The residual covers unmarked resolve, copies, barriers, application framebuffer work and possible GPU queue idle gaps. Parent GPU intervals can span such gaps. It is not a measured memory-stall bucket. CPU scope times overlap GPU execution and must not be added to the GPU table.',
        '',
        'Relative to a hypothetical exactly 3x single-view GPU interval, LF costs %.3f ms more. By stage, that is +%.3f ms initial path work, +%.3f ms selection, +%.3f ms shift/merge, +%.3f ms LF initialization, %.3f ms queue/dispatch residual, and +%.3f ms other work. This is arithmetic normalization, not a causal simulation of making LF run as three single-view frames.' % (
            lf['gpuFrameMs']['mean']-3*sv['gpuFrameMs']['mean'],
            *[r['extraBeyondThreeTimesSV'] for r in result['stageComparison']]),
        '', '**Extra LF primary-ray queries during reuse**', '',
        'The LF shift adapter calls SceneRayQuery.traceRay for the destination primary hit on every active forward and reverse shift. Single-view loads its primary HitInfo from the VBuffer. The existing LF 24-byte position/normal cache is used by the neighbor gate; it does not supply HitInfo to shiftLFPathAt.',
        '',
        f"The earlier same-runtime, same-preset diagnostics counted {result['primaryShiftQueries']['counts'][0]:,} and {result['primaryShiftQueries']['counts'][1]:,} active forward-plus-reverse shifts at seeds 100000 and 204729. Combined with the source, that implies about **{result['primaryShiftQueries']['mean']/1e6:.2f} million additional destination-primary ray queries per LF frame**, inside the measured 27.94 ms shift stage. This is not the total ray count and is not a fresh ray hardware-counter measurement. It excludes initial path and reconnection visibility rays. The gate accepts about 3.99 of the six proposals on average; identical proposal counts do not imply identical accepted counts between LF and single-view.",
        '', '**Memory footprint and logical traffic**', '',
        '| Resource | Single-view | LF |',
        '|---|---:|---:|',
        '| Reservoir entries | 3,686,400 | 11,059,200 |',
        '| Reservoir record | 80 bytes | 96 bytes |',
        f"| Reservoir bank allocation | 2 banks, {m['svReservoirBankBytes']/2**30:.3f} GiB | 4 banks, {m['lfReservoirBankBytes']/2**30:.3f} GiB |",
        f"| LF position/normal cache | — | {m['lfGeometryCacheBytes']/2**20:.3f} MiB |",
        f"| LF candidate scratch | — | {m['lfCandidateScratchBytes']/2**20:.3f} MiB |",
        f"| LF forward-result scratch | — | {m['lfForwardScratchBytes']/2**20:.3f} MiB |",
        '',
        'LF reservoir allocation is **7.2x** single-view: three times the entries, twice as many banks, and 20% larger records. These are selected resource allocations, not total VRAM consumption. LF stride is confirmed by the runtime bank-byte statistic; single-view stride follows the same shader layout with the 16-byte LFSample member excluded.',
        '',
        'Across 199,065,600 proposal pairs per frame, the source nominally writes 3.185 GB of candidate records and 3.981 GB of forward results. The three output-reservoir rounds add 3.185 GB of nominal full-record stores. These volumes exclude reads, reverse-result updates, initialization and other resources. They are **shader-level full-record accounting, not measured DRAM bytes**: cache residency, compiler store elimination, transaction layout and write combining can change external traffic substantially. The bounded scratch is reused across 64 batches per round.',
        '',
        'The 7.15 ms LF gather stage and 3.82 ms initialization group visibly expose buffer-heavy work, but they also execute estimator arithmetic and incur dispatch/barrier costs. No installed Nsight Graphics/PIX GPU counter profiler was found. Therefore actual DRAM bandwidth, cache misses, memory-stall milliseconds and pure ray traversal milliseconds remain unmeasured. Memory costs overlap several rows of the GPU table; a separate additive “memory traffic ms” figure would be unsupported.',
        '', '**Next optimizations supported by this profile**', '',
        '1. Test a point-sampling fast path that caches the initial packed primary HitInfo for shift reuse. It can remove the repeated primary queries, but its added reads/storage must be benchmarked; the full 27.94 ms shift stage is not the achievable saving.',
        '2. Specialize singleton initialization when repurposing is off. Preserve the required luminance-to-channel reweighting while avoiding the general anchor queue and intermediate reservoir copy. The measured 3.82 ms initialization group is the relevant budget, not a promised saving.',
        '3. After those isolated tests, evaluate combining forward shifts with gathering or otherwise reducing reservoir rereads and scratch traffic. The existing Direct split pays a measured 7.15 ms gather pass; fusion may alter register pressure and occupancy, so it needs output-equivalence and timing validation.',
        '', '**Verification and evidence**', '',
        'All nine processes completed. All 288 captured GPU frames were reduced; no records were dropped. The three validation captures (SV, LF coarse, LF fine) at seed 100000 are bit-for-bit identical to their original native images. Runtime executable, DLL and shader hashes are unchanged. No new image-error/reference campaign was needed.',
        '',
        'Raw results: '+link('results.json',OUT/'results.json')+'. Reproducible runner: '+link('profile_lf_singleview_disk.py',ROOT/'tests/light_field/profile_lf_singleview_disk.py')+'. Reducer: '+link('analyze_lf_singleview_profile.py',ROOT/'tests/light_field/analyze_lf_singleview_profile.py')+'. Each run folder contains effective properties, device information, all timing records and a process log.',
        '',
        'Source evidence: '+link('LF shift primary query',LF/'runtime/shaders/ReSTIRPathTracing/LFShift.slang')+', '+link('LF select/shift/gather shaders',LF/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang')+', '+link('LF initialization',LF/'runtime/shaders/ReSTIRPathTracing/LFInitial.cs.slang')+', '+link('single-view fused spatial reuse',SV/'runtime/shaders/ReSTIRPathTracing/SpatialResampling.cs.slang')+', '+link('single-view queue generation',SV/'runtime/shaders/ReSTIRPathTracing/GenerateRetraceWorkload.cs.slang')+'.',
    ]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()

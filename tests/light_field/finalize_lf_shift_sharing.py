"""Audit the retained ordering change and summarize the isolated shift probes."""
import difflib
import json
import shutil
import statistics as st
from pathlib import Path

import experiment_lf_shift_sharing as t

CASES = ['tail', 'three', 'glass', 'gaussian', 'ssat']
KINDS = ['baseline', 'direction', 'shared', 'warps', 'shared-warps', 'split',
         'split-shared', 'nostats', 'direction-nostats', 'production']


def selected_timing(all_times, kind, repeats):
    rows = [r for r in all_times[kind]['processes'] if int(r['process'].rsplit('-', 1)[1]) in repeats]
    assert len(rows) == len(repeats)
    assert all(r['imageBitwise'] for r in rows)
    return {**{k:st.mean(r[k] for r in rows) for k in
        ['frameMs','shiftMs','forwardMs','reverseMs','gatherMs','preselectionMs']}, 'processes':rows}


def hardware_summary():
    result = {}
    names = {
        'smPercent': 'GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed',
        'dramPercent': 'dram__sectors.avg.pct_of_peak_sustained_elapsed',
        'rtPercent': 'rtcore__cycles_executed.avg.pct_of_peak_sustained_elapsed',
        'occupancyPercent': 'tpc__warps_active_shader_cs_queue_sync_realtime.avg.pct_of_peak_sustained_elapsed',
        'registerFileAllocatedPercent': 'tpc__sm_rf_registers_allocated_shader_cs_queue_sync_realtime.avg.pct_of_peak_sustained_elapsed',
    }
    for kind in ['baseline','production','shared']:
        folder = t.OUT/'hardware'/kind/'triage'
        if not (folder/'hardware-summary.json').exists(): continue
        assert t.read(folder/'image-parity.json')['bitwise']
        data = t.read(folder/'hardware-summary.json')
        row = data['stages']['LF path shifts']
        metrics = row['metrics']
        selected = {k:metrics.get(v) for k,v in names.items()}
        prefix = 'GPUTrace.PCSampler.tpc__warps_issue_stalled_'
        suffix = '.avg.per_cycle_elapsed'
        stalls = {k[len(prefix):-len(suffix)]:v for k,v in metrics.items()
                  if k.startswith(prefix) and k.endswith(suffix)}
        denominator = sum(stalls.values())
        selected['rangeStallSamplePercent'] = {k:100*v/denominator for k,v in stalls.items()} if denominator else {}
        selected.update(rangeCount=row['rangeCount'], profiledDurationMs=row['profiledDurationMs'],
                        capture=str(folder), warnings=data['warnings'])
        result[kind] = selected
    return result


def main():
    assert t.c.compare('production','native',t.BASE/'native/quality/production-0')
    counter_keys=['reuseForwardShifts','reuseReverseShifts','reuseForwardPositive','reuseReversePositive',
                  'reuseDispatchesThisFrame','forwardResultBytes']
    controls=t.read(t.BASE/'native/quality/production-0/samples.json')
    actuals=t.read(t.OUT/'native/quality/production-0/samples.json')
    counter_checks=[]
    for a,b in zip(controls,actuals):
        assert a['seed']==b['seed']
        assert all(a['statistics'][k]==b['statistics'][k] for k in counter_keys)
        counter_checks.append(dict(seed=a['seed'], **{k:b['statistics'][k] for k in counter_keys}))
    t.write(t.OUT/'work-counter-parity.json',counter_checks)
    for case in CASES:
        old = t.OUT/'tail/quality/baseline-0' if case=='tail' else t.BASE/case/'quality/production-0'
        assert t.c.compare('production',case,old)
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:
        shutil.copy2(t.OUT/'production'/rel,t.OUT/'runtime'/rel)
    for rel in t.SHADERS:
        shutil.copy2(t.OUT/'production/shaders'/rel,t.OUT/'runtime/shaders'/rel)
    deploy = t.ROOT/'build/windows-ninja-msvc/bin/Release'
    hashes = {}
    for rel in t.SHADERS:
        source = t.ROOT/('Source/RenderPasses/PathTracer/PathTracer.slang' if rel==t.SHADERS[3] else 'Source/Modules/'+rel)
        digest = t.sha(source)
        assert digest==t.sha(deploy/'shaders'/rel)==t.sha(t.OUT/'runtime/shaders'/rel)==t.sha(t.OUT/'production/shaders'/rel)
        hashes['shaders/'+rel]=digest
    cpp=t.ROOT/'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'
    assert t.sha(cpp)==t.sha(t.OUT/'original/ReSTIRPathTracingLF.cpp')
    hashes[cpp.name]=t.sha(cpp)
    for rel in ['Falcor.dll','plugins/PathTracer.dll']:
        assert t.sha(deploy/rel)==t.sha(t.OUT/'production'/rel)==t.sha(t.OUT/'runtime'/rel)
        hashes[rel]=t.sha(deploy/rel)
    manifest=t.read(t.OUT/'manifest.json')
    allowed={'plugins/PathTracer.dll','shaders/ReSTIRPathTracing/LFReuse.cs.slang'}
    for rel,digest in manifest['runtimeHashes'].items():
        if rel.replace('\\','/') not in allowed: assert t.sha(t.OUT/'runtime'/rel)==digest,rel
    all_times=t.timings(KINDS)
    old=selected_timing(all_times,'baseline',[2,3])
    new=selected_timing(all_times,'production',[0,1])
    assert new['shiftMs']<old['shiftMs'] and new['frameMs']<old['frameMs']
    # Cached-view validation already establishes exact equality to these scored
    # images; production is checked against cached-view again above.
    error_file=Path(t.read(t.BASE/'manifest.json')['baseline'])/'errors.json'
    quality=t.read(error_file)
    errors=quality['results']['production']
    means={k:st.mean(e[k] for e in errors) for k in ['RMSE','relRMSE','MAPE']}
    for row in [old,new]:
        row['timeError']={k:row['frameMs']*st.mean(e[k]**2 for e in errors) for k in means}
    hw=hardware_summary()
    result=dict(baseline=old,production=new,frameReduction=1-new['frameMs']/old['frameMs'],
        shiftReduction=1-new['shiftMs']/old['shiftMs'], errors=means, reference=quality['reference'],epsilon=quality['epsilon'],
        nativeSeeds=8,smallCases=CASES,smallSeedsPerCase=2,sourceAndDeploymentHashes=hashes,
        matchedPTRun=False,additionalCacheAllocationBytes=0,additionalDispatches=0,hardware=hw,
        reusedErrorScores=str(error_file))
    t.write(t.OUT/'results.json',result)
    source=t.ROOT/'Source/Modules'/t.SHADERS[0]
    patch=''.join(difflib.unified_diff((t.OUT/'original'/t.SHADERS[0]).read_text().splitlines(True),source.read_text().splitlines(True),
        fromfile='a/Source/Modules/'+t.SHADERS[0],tofile='b/Source/Modules/'+t.SHADERS[0]))
    (t.OUT/'integration.patch').write_text(patch,encoding='utf-8')
    lines=['','## Shift direction ordering and shared-primary preparation experiments (2026-10-14)','',
        'Retained only direction grouping inside the existing shift dispatch. Forward and reverse shifts now occupy contiguous thread ranges for the eligible cached-Point-view path. Candidate pairs, RNG, transport arithmetic, MIS and output addresses are unchanged. The general scheduling path remains compiled for other configurations. There is no additional cache, scratch allocation or dispatch.','',
        'Workload: native Cornell 1440x2560, four RIS trees, three reuse rounds, six neighbours, uniform EPI eight bins/three rows, Point, Hybrid, full sampling, temporal off, primary emission separate and DI reused. This is a shift-stage experiment, not a matched-PT benchmark.','',
        '### Production validation and timing','',
        'Release build passed. Eight native seeds match the accepted cached-point-view renderer bitwise in images, full final reservoir/emission hashes and sampled neighbour IDs. Two seeds each also pass for 143x255 partial batches, three-neighbour EPI, glass, Gaussian primary filtering and original Gaussian PrunedRace. Every final profiler-off validation image also matches. Source/deployment/runtime hashes are audited below.','',
        'Final fresh-process order: old/production/production/old. Each process contains 32 fenced profiler-off wall-time trials and a separate 32-frame GPU timestamp segment. Frame values average process medians; stage values average timestamp records and need not sum to wall time.','',
        '| Version | Frame ms | Shift GPU ms | Gather GPU ms | Preselection GPU ms |',
        '|---|---:|---:|---:|---:|']
    for name,row in [('Before ordering',old),('Retained production',new)]:
        lines.append(f"| {name} | {row['frameMs']:.3f} | {row['shiftMs']:.3f} | {row['gatherMs']:.3f} | {row['preselectionMs']:.3f} |")
    lines += ['',f"Frame reduction {100*result['frameReduction']:.2f}%; shift reduction {100*result['shiftReduction']:.2f}%. Process medians: old {[r['frameMs'] for r in old['processes']]}; production {[r['frameMs'] for r in new['processes']]}. This is a small optimization, not evidence of an equal-time PT win.",'',
        f"Errors are unchanged: RMSE {means['RMSE']:.8f}, relRMSE {means['relRMSE']:.8f}, MAPE {100*means['MAPE']:.5f}%. Physical LF channels and the existing 16,384-SPP reference remain the scoring basis.",'',
        '| Metric | Before ms * mean(error squared) | After |','|---|---:|---:|']
    for k in means: lines.append(f"| {k} | {old['timeError'][k]:.6f} | {new['timeError'][k]:.6f} |")
    lines += ['','### Screening and diagnostic findings','',
        '| Variant | Processes | Frame ms | Combined shift ms | Forward ms | Reverse ms |',
        '|---|---:|---:|---:|---:|---:|']
    for kind in KINDS[:-1]:
        if kind not in all_times: continue
        row=selected_timing(all_times,kind,[0,1]) if kind in ['baseline','direction','shared'] else all_times[kind]
        lines.append(f"| {kind} | {len(row['processes'])} | {row['frameMs']:.3f} | {row['shiftMs']:.3f} | {row['forwardMs']:.3f} | {row['reverseMs']:.3f} |")
    lines += ['', 'Zero stage entries denote an absent timing scope, not zero-cost shift work.', '',
        'The separate-direction diagnostic dispatches the same shift body twice, with a uniform direction argument, then gathers. Its sum includes the costs of the changed schedule and extra dispatch/barrier; it is not an exact additive decomposition of the production mixed dispatch. Its small quality checks and native validation capture are bitwise identical. Forward work is more expensive even though forward and reverse active counts are nearly equal.','',
        'The shared prototype elected an active forward lane per destination within a 32-lane wave, computed the ray/hit/primary ShadingData/footprint there, and broadcast the fields. Each source retained its own replay, connection, visibility, Jacobian and output. Reverse shifts retained separate preparation. This avoided persistent storage and extra passes, but the sharing implementation did not beat simple ordering. It was rejected. Its two small quality seeds and native profiler-off validation images are bitwise identical; it did not receive the retained variant\'s full eight-seed native reservoir validation.','',
        'An adjacent-warp ordering variant and its shared-preparation version were also screened. The final partial block retained interleaved tokens so no tail candidates were dropped. These are isolated experiments, not production code.','',
        'The two active-shift statistics calls are unconditional in production, even when measureReuseSuccess is false. They are diagnostic counters, not inputs to transport or reservoir weighting. Direction grouping reduces the number of nonzero wave atomic updates. Counter-free probes explicitly omit these calls, so their counters are unavailable. They isolate instrumentation sensitivity, including any consequent compiler changes, rather than measuring a pure additive atomic latency. The retained production continues reporting the existing exact counters.','',
        'Removing the counters made both screened layouts slower, while their native validation images remained bitwise identical. This rejects straightforward counter removal on this build; it does not mean atomics intrinsically improve performance. Grouping still helped in the counter-free probes, so the ordering benefit cannot be assigned solely to fewer atomic updates. Native instruction scheduling/register allocation was not established as the cause of the counter-free regression.','',
        '### Hardware evidence and remaining limitation','']
    if hw:
        lines += ['Fresh CLI GPU Trace captures used the same native workload with Falcor timestamp profiling disabled, debug markers enabled, clocks unaltered, and no readbacks in the steady workload. Hardware timings are not substituted for ordinary benchmark timings.','',
            '| Variant | Occupancy % | Register file allocated % | SM throughput % | DRAM % | RT % |',
            '|---|---:|---:|---:|---:|---:|']
        for kind,h in hw.items():
            lines.append('| '+kind+' | '+' | '.join(f'{h[k]:.2f}' if h[k] is not None else 'unavailable' for k in ['occupancyPercent','registerFileAllocatedPercent','smPercent','dramPercent','rtPercent'])+' |')
        lines += ['','Selected range-attributed warp-state sample fractions (including selected/not-selected states in the denominator):','',
            '| Variant | Math dependency WAIT % | L1/TEX long scoreboard % | RT long scoreboard % | No instruction % | Selected % |',
            '|---|---:|---:|---:|---:|---:|']
        for kind,h in hw.items():
            stalls=h['rangeStallSamplePercent']
            keys=['wait','long_scoreboard_pipe_l1tex','long_scoreboard_pipe_rtcore','no_instruction','selected']
            lines.append('| '+kind+' | '+' | '.join(f'{stalls[k]:.2f}' if k in stalls else 'unavailable' for k in keys)+' |')
        lines += ['', 'Neither tested change substantially increased measured occupancy. Low DRAM and RT throughput alongside memory/dependency stalls is consistent with a latency/occupancy limitation rather than saturation of those units, but these range counters do not identify the responsible source function. The sharing experiment did not recover a large preparation cost; its broadcast/control overhead is a plausible offsetting cost, not a measured per-function attribution.']
        lines += ['', 'Range stall distributions, valid metric coverage and raw captures are retained in the hardware directories. Periodic samples overlap short dispatch/marker boundaries. Register-file allocation is not a physical registers-per-thread count; stall-sample fractions are not wall-time fractions.']
    lines += ['',
        'Function/line attribution and a new physical register/spill count were not obtained through the available CLI exports. NVIDIA documents source/function views and CSV export through the Shader Profiler UI; no new claim about a particular transport function dominating is made. See [NVIDIA Shader Profiler documentation](https://docs.nvidia.com/nsight-graphics/UserGuide/shader-profiler.html).','',
        'Evidence: [results and hashes](../../build/lf-shift-sharing/20261014/results.json), [all timing processes](../../build/lf-shift-sharing/20261014/timings.json), [production patch](../../build/lf-shift-sharing/20261014/integration.patch). Frozen variants, controls, parity JSON, captures and logs are in that artifact directory. Reproduction: `experiment_lf_shift_sharing.py` and `finalize_lf_shift_sharing.py`. A repaired prototype compile error, a repaired diagnostic-source newline warning, and an unchanged-file newline hash assertion are excluded from measurement results. Temporary diagnostic host code was restored before the production build.','']
    doc=t.ROOT/'docs/light_field/FULL_SAMPLING_RESEARCH_STATUS.md'
    marker='\n## Shift direction ordering and shared-primary preparation experiments (2026-10-14)'
    doc.write_text(doc.read_text().split(marker)[0].rstrip()+'\n'+'\n'.join(lines),encoding='utf-8')
    manifest.update(status='complete',sourceAndDeploymentHashes=hashes)
    t.write(t.OUT/'manifest.json',manifest)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()

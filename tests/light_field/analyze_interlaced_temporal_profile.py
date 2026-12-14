"""Summarize inclusive GPU temporal scopes and diagnostic split perturbation."""
import json
from pathlib import Path
import statistics as st
import numpy as np
import benchmark_interlaced_temporal_motion as c
from profile_interlaced_temporal import OUT


def mean_summary(values):
    return dict(mean=float(np.mean(values)),minimum=float(min(values)),maximum=float(max(values)),processValues=values)


def analyze():
    records=[]
    for path in sorted((OUT/'campaign').glob('*/*/*/profile.json')):
        folder=path.parent
        if not (folder/'completion.json').exists():continue
        p=c.b.read(path);cfg=c.b.read(folder/'settings.json');tm=c.b.read(folder/'timing.json')
        gpu={k[:-9]:float(np.mean(v['records'])) for k,v in p['events'].items() if k.endswith('/gpu_time')}
        assert p['frame_count']==32 and all(len(v['records'])==32 for v in p['events'].values())
        def event(suffix):
            values=[v for k,v in gpu.items() if k.endswith(suffix)]
            assert len(values)<=1,(suffix,values)
            return values[0] if values else 0.
        stages={k:event('/'+v) for k,v in {
            'frame':'onFrameRender','trace':'PathTracer/tracePass','initialization':'LF initialize targets',
            'temporal':'LF temporal reuse','spatial':'LF spatial angular reuse',
            'collect':'LF temporal collect history','localization':'LF temporal primary localization',
            'lookup':'LF temporal address lookup','loadQueue':'LF temporal load and queue',
            'shift':'LF temporal path shifts','forward':'LF temporal forward shifts','reverse':'LF temporal reverse shifts',
            'merge':'LF temporal reservoir merge','spatialSelection':'LF spatial angular reuse/LF neighbor selection',
            'spatialShift':'LF spatial angular reuse/LF path shifts','spatialMerge':'LF spatial angular reuse/LF reservoir gather',
            'initialQueue':'LF queue anchor shifts','initialShift':'LF execute anchor shifts','initialMerge':'LF merge initialized targets',
        }.items()}
        stages['other']=stages['frame']-sum(stages[k] for k in ['trace','initialization','temporal','spatial'])
        stages['temporalResidual']=stages['temporal']-sum(stages[k] for k in ['collect','localization','lookup','loadQueue','shift','forward','reverse','merge'])
        checks=c.b.read(folder/'image-parity.json') if (folder/'image-parity.json').exists() else None
        stats=c.b.read(folder/'statistics-after-timing.json')
        records.append(dict(scene=cfg['sceneName'],arm=cfg['arm'],split=cfg['split'],seed=cfg['seeds'][0],
            folder=str(folder),gpuStages=stages,gpuEvents=gpu,
            cleanWallMedian=float(np.median(tm['beforeMs']+tm['afterMs'])),
            cleanWallBefore=float(np.median(tm['beforeMs'])),cleanWallAfter=float(np.median(tm['afterMs'])),
            profiledWallMedian=float(np.median(tm['profiledMs'])),imageParity=checks,
            statistics={k:v for k,v in stats.items() if k in ['temporalForwardShifts','temporalReverseShifts',
                'temporalDomains','reuseForwardShifts','reuseReverseShifts','targets','pointPrimaryHitCacheEnabled',
                'temporalDispatchesThisFrame','reuseDispatchesThisFrame','reservoirStrideBytes','reuseBatchTargets']}))
    groups={}
    for r in records:
        key='/'.join([r['scene'],r['arm'],'split' if r['split'] else 'combined'])
        groups.setdefault(key,[]).append(r)
    summary={}
    for key,rows in groups.items():
        summary[key]=dict(processes=len(rows),gpu={k:mean_summary([r['gpuStages'][k] for r in rows]) for k in rows[0]['gpuStages']},
            cleanWall=mean_summary([r['cleanWallMedian'] for r in rows]),
            profiledWall=mean_summary([r['profiledWallMedian'] for r in rows]))
    result=dict(records=records,summary=summary,complete=len(records)==20)
    c.b.write(OUT/'results.json',result)
    if not result['complete']:
        print('Partial profiles',len(records));return
    assert all(x['differentComponents']==0 for r in records if r['imageParity'] for x in r['imageParity'])
    lines=['# Interlaced temporal-pass profiling','',
        'Falcor 9, native Go 1440 x 2560, Continuous Point, full sampling, one tree, S6/S6/A6. '
        'Common RGB/luminance reservoir targets; physical-channel final shading; primary emission separated, DI reused. '
        'The scenes, per-view baselines, original CoffeeMaker materials, diffuse Cornell materials and camera-right '
        'trajectory are unchanged from ../temporal-direct-integration/REPORT.md. No new PT matches or reference images were rendered.','',
        '## Measurement protocol','',
        '- Two separate processes per scene/configuration, using two saved seeds. The second repeat reverses configuration and scene order.',
        '- Each process measures the same 32 moving frames with the profiler disabled before and after a GPU capture. '
        'Profiler capture covers frames 4-35; invocation 36 drains the delayed GPU query results. No capture or diagnostic readback occurs inside timing.',
        '- GPU columns are means of the two process means over 32 frames each; ranges are the process means, not confidence intervals. '
        'Wall time is the average of each process\'s median over its combined before/after samples. The prior matched-PT budgets remain untouched.',
        '- GPU scopes are inclusive. Parent and child scopes must not be added. The temporal residual includes counter clear, barriers/dispatch gaps and unscoped work.',
        '- The split is diagnostic: it stores localization and lookup results between dispatches, then scans the same work queue separately for each shift direction. '
        'Extra memory traffic, inactive lanes, changed register pressure and dispatches can change cost. Direction timings are not exact marginal costs of the combined kernel.',
        '- For every scene/configuration, frames 4 and 35 from the first seed match the original benchmark images bitwise. This checks both the normal instrumentation and the split.', '',
        '## Original dispatch structure','',
        '| Scene | Mode | Clean wall ms | Profiled GPU frame ms | Initialization ms | Temporal ms | SSA ms |',
        '|---|---|---:|---:|---:|---:|---:|']
    for scene in c.SOURCES:
        for arm in ['off','profile18','sa30']:
            s=summary[f'{scene}/{arm}/combined'];g=s['gpu']
            lines.append(f'| {scene} | {arm} | {s["cleanWall"]["mean"]:.3f} | '+
                ' | '.join(f'{g[k]["mean"]:.3f}' for k in ['frame','initialization','temporal','spatial'])+' |')
    lines+=['','## Temporal components','',
        '| Scene | Lookup | Combined collect ms | Combined forward+reverse ms | Merge ms | Temporal total ms |',
        '|---|---|---:|---:|---:|---:|']
    for scene in c.SOURCES:
        for arm in ['profile18','sa30']:
            g=summary[f'{scene}/{arm}/combined']['gpu']
            lines.append(f'| {scene} | {arm} | '+' | '.join(f'{g[k]["mean"]:.3f}' for k in ['collect','shift','merge','temporal'])+' |')
    lines+=['','The combined collect dispatch performs primary-hit localization, coordinate lookup, history reads, scratch initialization and queue construction.','',
        '| Scene | Lookup | Localization ms | Address lookup ms | Load/queue ms | Forward ms | Reverse ms | Merge ms | Split total ms | Split total change |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for scene in c.SOURCES:
        for arm in ['profile18','sa30']:
            g=summary[f'{scene}/{arm}/split']['gpu'];base=summary[f'{scene}/{arm}/combined']['gpu']
            lines.append(f'| {scene} | {arm} | '+' | '.join(f'{g[k]["mean"]:.3f}' for k in ['localization','lookup','loadQueue','forward','reverse','merge','temporal'])+
                f' | {100*(g["temporal"]["mean"]/base["temporal"]["mean"]-1):+.1f}% |')
    lines+=['','Localization includes the deterministic primary-ray query and reprojection; it does not isolate ray traversal alone. '
        'Load/queue includes reservoir reads and writes plus queue atomics. These are elapsed GPU costs, not hardware bandwidth/cache-counter measurements.','',
        '## Where enabling temporal reuse adds time','',
        'Differences below use the original combined dispatch structure relative to temporal-off SSA. Changes outside the temporal scope include '
        'disabled initialization shortcuts and altered downstream path populations; they must not be attributed entirely to history lookup.','',
        '| Scene | Lookup | GPU frame delta ms | Trace delta | Initialization delta | Temporal cost | SSA delta | Other delta |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for scene in c.SOURCES:
        off=summary[f'{scene}/off/combined']['gpu']
        for arm in ['profile18','sa30']:
            g=summary[f'{scene}/{arm}/combined']['gpu']
            lines.append(f'| {scene} | {arm} | '+' | '.join(f'{g[k]["mean"]-off[k]["mean"]:+.3f}' for k in ['frame','trace','initialization','temporal','spatial','other'])+' |')
    lines+=['','### Downstream SSA detail','',
        '| Scene | Mode | Selection ms | Shifting ms | Merge ms | Active directed SSA shifts at frame 35 (millions) |',
        '|---|---|---:|---:|---:|---:|']
    for scene in c.SOURCES:
        for arm in ['off','profile18','sa30']:
            g=summary[f'{scene}/{arm}/combined']['gpu']
            rr=groups[f'{scene}/{arm}/combined']
            count=st.mean(r['statistics']['reuseForwardShifts']+r['statistics']['reuseReverseShifts'] for r in rr)
            lines.append(f'| {scene} | {arm} | '+' | '.join(f'{g[k]["mean"]:.3f}' for k in ['spatialSelection','spatialShift','spatialMerge'])+f' | {count/1e6:.3f} |')
    lines+=['','The shift counts are endpoint observations from frame 35 for the two seeds, not averages over the 32 timed frames. '
        'They count active directed shift evaluations, not ray queries. Temporal reuse changes the downstream path population, '
        'and these counts increase. Source inspection also confirms that temporal mode disables point-primary caching, '
        'cached point-view calculations, deferred gather payloads and the identity-initialization shortcut. '
        'This experiment does not isolate how much of the SSA increase comes from each disabled shortcut versus changed paths.','',
        '## Findings and next optimization targets','',
        '1. Address lookup is a substantial temporal cost. The split measures it on actual moving-frame queries, '
        'rather than the repeated synthetic/offline query fixture used earlier. These timings must not be substituted for one another.',
        '2. Primary localization is small compared with lookup in these scenes. Its timing includes primary traversal plus reprojection; '
        'removing the ray alone cannot recover the entire localization interval. It is not the first optimization priority.',
        '3. Isolate the current-frame fast paths disabled by the temporal flag. Test identity initialization, deferred SSA gather payloads '
        'and current-frame point caches separately with image/reservoir parity controls. Never apply a current-camera cache to a '
        'previous-camera temporal reverse mapping without validating that distinction.',
        '4. Reduce repeated address scoring/calibration work while preserving the current lookup choices. The measured GPU intervals '
        'identify the expensive stage; hardware instruction/cache counters would be needed to prove its microarchitectural bottleneck.',
        '5. Keep the combined shift kernel for production. The diagnostic split rescans the queue and changes utilization; its '
        'forward/reverse numbers explain direction costs only within that diagnostic schedule.','']
    lines+=['','## Repeatability and profiler perturbation','',
        '| Scene/mode | Clean wall ms | Profiled wall ms | Wall change | GPU temporal ms range |',
        '|---|---:|---:|---:|---:|']
    for key,s in summary.items():
        t=s['gpu']['temporal']
        lines.append(f'| {key} | {s["cleanWall"]["mean"]:.3f} | {s["profiledWall"]["mean"]:.3f} | '
            f'{100*(s["profiledWall"]["mean"]/s["cleanWall"]["mean"]-1):+.1f}% | {t["minimum"]:.3f}-{t["maximum"]:.3f} |')
    lines+=['','## Artifacts and scope','',
        '- results.json retains all per-process means, GPU event names, wall controls and shift counts.',
        '- campaign/ retains all 32-frame captures, settings, image-parity checks and logs.',
        '- manifest.json hashes both private runtimes. Only PathTracer.dll and LFTemporal.cs.slang differ from the parent runtimes.',
        '- Production adds temporal child scopes under the existing profileReuseStages option. The diagnostic split additionally requires '
        'LF_TEMPORAL_PROFILE_SPLIT=1 and is restricted to Point interlaced arithmetic lookup. It is off by default.',
        '- No production optimization or changes to neighbor selection, estimator weights, temporal history policy or rendering settings were made.', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(OUT/'REPORT.md')


if __name__=='__main__':analyze()

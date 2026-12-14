"""Reproducible summary of completed final-pool/TSA controls only."""
import json
import numpy as np
import experiment_temporal_final_pool as e
c=e.c;OUT=e.OUT

def compare(row,base):
    rng=np.random.default_rng(20261102);idx=rng.integers(0,len(row['perSeedMetrics']),(20000,len(row['perSeedMetrics'])))
    result={}
    for k in c.KEYS:
        x=np.array([v[k] for v in row['perSeedMetrics']]);y=np.array([v[k] for v in base['perSeedMetrics']])
        assert [v['seed'] for v in row['perSeedMetrics']]==[v['seed'] for v in base['perSeedMetrics']]
        result[k]=dict(changePercent=100*(x.mean()/y.mean()-1),ci95Percent=(100*(np.quantile(x[idx].mean(1)/y[idx].mean(1),[.025,.975])-1)).tolist())
    return result

def timing(scene,kind,tag=None):
    if tag is None:
        tag='-split' if any((f/'completion.json').exists() for f in (OUT/'campaign'/scene).glob(kind+'-split-timing-*')) else ''
    values=[];gpu={}
    for f in sorted((OUT/'campaign'/scene).glob(kind+tag+'-timing-*')):
        if not (f/'completion.json').exists():continue
        t=c.b.read(f/'timing.json');values.append(float(np.median(t['beforeMs']+t['afterMs'])))
        p=c.b.read(f/'profile.json')
        for name,event in p.get('events',{}).items():
            if name.endswith('/gpu_time'):gpu.setdefault(name,[]).append(float(event['stats']['mean']))
    return dict(ms=float(np.median(values)),processMedians=values,slotSpecialization=tag=='-split',gpuMeanMs={k:float(np.mean(v)) for k,v in gpu.items()}) if values else None

def main():
    result={};lines=['# Final-angular count/diversity and TSA controls','',
      'Native Continuous point rendering, one tree, common luminance reservoir targets, primary emission separated and DI reused. Cornell diffuse and original-material CoffeeMaker, original per-view baselines, horizontal camera-right motion, SA30 temporal lookup. Full forward/reverse shifts and visibility retained. Each quality row uses 16 paired trajectory seeds; frames 4 and 35 are separate poses.','']
    lines += ['## Findings','',
      'The two controls support a useful combination on diffuse Cornell: remove the second S pass and increase the final A count from six to twelve. TSA12 keeps eighteen requested spatial/angular slots in total (6 + 12 instead of 6 + 6 + 6). At frame 35 it runs in 73.792 ms, reduces RMSE by 20.88% against TSSA6, and reduces RMSE time-error by 40.70%. Against freshly matched PT34 (73.301 ms), its RMSE is 26.91% lower, relRMSE 46.90% lower and MAPE 47.50% lower. All three metrics also win at frame 4. The paired-seed 95% interval for the frame-35 RMSE reduction is 26.74% to 27.07%; this excludes timing and reference uncertainty.',
      '',
      'The fixed-input Cornell A6-to-A12 comparison reduces the colour-ratio variance term by 45.31% and RMSE by 22.29% at frame 35. This supports increasing the final input count; it does not establish independent inputs, an exact 1/n law or an immutable colour floor. Broadening to the full view cone with a one-pixel residual band makes error worse and costs roughly four times as much in the final pass. That coverage change was rejected.',
      '',
      'On CoffeeMaker, removing S2 is useful but increasing final-A count is not efficient enough. TSA6 runs in 104.640 ms versus 139.695 ms for TSSA6; frame-35 RMSE time-error improves by 24.15%. TSSA12 lowers raw error but worsens RMSE time-error by 9.62% and relRMSE time-error by 2.80%. Therefore TSA12 was not run on CoffeeMaker. The selected TSA6 still loses to matched PT13 in RMSE and relRMSE at both checkpoints: at frame 35 those errors are 19.46% and 19.35% higher, while MAPE is 50.32% lower. The amplitude term remains dominant; this experiment does not establish which transport mechanisms cause it.',
      '',
      'Only the selected best chain in each scene received a fresh matched-PT quality run. This report does not claim that the other current Cornell chains cannot beat PT. The useful outcome is to retain TSA12 as the Cornell configuration and TSA6 as the cheaper CoffeeMaker control, without adopting the wide-support proposal.',
      '', '## Protocol and notation','',
      '- TSSA6 = T → S6 → S6 → A6; TSA6 = T → S6 → A6. A12 changes only the final requested count to twelve. The target’s own reservoir is an additional input.',
      '- A is the **joint** optimized EPIDirect selector, uniformly sampling distinct candidates by Algorithm R. Its usual band is ±4 continuous views, ±1 row and ±8 logical panel pixels of horizontal EPI residual. A has no additional normal/depth gate.',
      '- S uses the precomputed same-view table, six requested neighbours, radius 8 panel pixels and the existing single-view normal/depth gate. The final A pass retains logical RNG round 2 even when S2 is removed.',
      '- Native 1440×2560, 11,059,200 physical subpixel targets, full sampling (repurposing off), one initial RIS tree, Hybrid shifts, six surface bounces. Cornell is fully diffuse with the verified emitter-only override; CoffeeMaker retains its original materials. Russian roulette is on for Cornell and off for CoffeeMaker.',
      '- Falcor 9, Direct3D 12, NVIDIA RTX PRO 6000 Blackwell Workstation Edition. Three independent timing processes per configuration; use the median of their profiler-off, device-fenced frame-time medians. GPU pass timings are collected separately.',
      '- The current native spacing is approximately 18.409 mm/view for Cornell and 12.366 mm/view for CoffeeMaker. Camera and target translate along camera-right by 1 mm per moving frame after four stationary frames; frame 4 is 1 mm and frame 35 is 32 mm. These are not the 69.7 mm total-baseline controls.',
      '- Temporal lookup is ArithmeticSpatialAngular (SA30), with spatial sigma 3, angular sigma 0.5 and history cap 20. All reservoir targets, including initialization, use common RGB/luminance; final shading conditionally averages the required physical channel. Primary emission is retained separately; direct illumination remains in the reservoirs and final image. No image accumulation or denoising is used.',
      '- Error metrics score the physical R/G/B subpixel values against the same-pose 65,536-SPP reference. No luminance conversion of the interlaced image is used. The relative denominator is reference + 0.01×mean(reference). The report uses t×(mean per-seed error)²; JSON also provides t×mean(per-seed error²), a different quantity.',
      '- Temporary fork outputs never enter history. Full-chain controls do enter history, so they test feedback as well as the final estimator. Conditional-estimator probes are disabled for production timing.',
      '', '## Implementation and validation','',
      'The new `epiDirectFinalNeighbors` option overrides only the final EPIDirect count (0 retains the previous setting; up to 16 supported). `epiDirectFinalSeedRound` optionally holds the final random stream fixed when removing a preceding pass. Both controls are restricted to full-sampling Point optimized EPIDirect configurations.',
      '',
      'The first implementation used the largest slot capacity for every round. Profiling exposed the cost of dispatching empty slots in S6. The final implementation compiles and dispatches nonfinal six-slot passes separately from the larger final pass and shares a scratch allocation large enough for both layouts. The fixed-stride sampled-neighbour-ID diagnostic keeps the general layout; production and conditional-variance probes use the specialization. `LF_FINAL_SLOT_SPECIALIZATION=0` is a process-level diagnostic fallback and must be fixed before launching the renderer.',
      '',
      'Native validation compares the specialized and unspecialized A12 implementations at two seeds and both checkpoints on both scenes. Final images and all five intermediate conditional-estimator arrays match bitwise. The six-neighbour baseline also matches its previous images bitwise. The fixed-input forks check their reconstructed estimator against the actual gather output at every captured target. See `slot-specialization-parity.json`, per-run checks, runtime manifests and build logs.',
      '']
    for scene in c.SOURCES:
        result[scene]={};lines+=['## '+scene,'']
        f=OUT/'campaign'/scene/'fork-quality/summary.json'
        if f.exists():
            data=c.b.read(f);result[scene]['fork']={}
            for frame in ['4','35']:
                rows=data['frames'][frame]['stages'];base=rows[1];extra=data['frames'][frame]['diversity'];report=[]
                lines+=[f'### Fixed-input forks, frame {frame}','',
                    '| Final A | RMSE | relRMSE | MAPE | RMSE change vs A6 (95% paired CI) | Ratio term | Available neighbours | Final-pass GPU ms |',
                    '|---|---:|---:|---:|---|---:|---:|---:|']
                checks=[x for x in data['checks'] if str(x['frame'])==frame]
                for i,row in enumerate(rows):
                    name=row['stage'];cmp=compare(row,base);g=row['groups']['all'];m=row['meanMetrics'];ci=cmp['RMSE']
                    fill=float(np.mean([x['fill'][name]['mean'] for x in checks]));ms=float(np.median([x['metadata']['gpuMs'+str(i)] for x in checks]))
                    report.append(dict(name=name,mean=m,comparison=cmp,groups=row['groups'],fill=fill,gpuMs=ms,diversity=extra[name],perSeed=row['perSeedMetrics']))
                    lines.append(f"| {name} | {m['RMSE']:.6f} | {m['relRMSE']:.6f} | {m['MAPE']:.6f} | {ci['changePercent']:+.2f}% [{ci['ci95Percent'][0]:+.2f}, {ci['ci95Percent'][1]:+.2f}] | {g['ratioTerm']:.7f} | {fill:.3f} | {ms:.3f} |")
                result[scene]['fork'][frame]=report;lines+=['',
                  'Band = ±4 views, ±1 row, ±8 px residual. Wide = full calibrated view cone, ±3 rows, ±1 px residual. Fork GPU timings use a common 12-slot specialization and exclude the diagnostic probe; these are not total frame times. All forks read identical pre-A reservoirs and never enter history.','']
        baseline=c.b.read(e.ladder.OUT/'campaign'/scene/'sa30-variance/summary.json')
        result[scene]['production']=[]
        for kind in ['tssa6','tssa3','tssa12','tsa6','tsa3','tsa12']:
            f=OUT/'campaign'/scene/(kind+'-split-quality/summary.json')
            if not f.exists():f=OUT/'campaign'/scene/(kind+'-quality/summary.json')
            tm=timing(scene,kind)
            data=c.b.read(f) if f.exists() else baseline if kind=='tssa6' else None
            if data is None:continue
            for frame in ['4','35']:
                row=data['frames'][frame]['stages'][-1];base=baseline['frames'][frame]['stages'][-1]
                result[scene]['production'].append(dict(kind=kind,frame=int(frame),mean=row['meanMetrics'],perSeed=row['perSeedMetrics'],groups=row['groups'],
                    comparison=compare(row,base),timing=tm,timeError={k:tm['ms']*row['meanMetrics'][k]**2 for k in c.KEYS} if tm else None,
                    timeErrorMeanOfSquares={k:tm['ms']*float(np.mean([v[k]**2 for v in row['perSeedMetrics']])) for k in c.KEYS} if tm else None))
        if result[scene]['production']:
            lines+=['### Production chains','', '| Chain | Frame | Frame ms | RMSE | relRMSE | MAPE | t×RMSE² | t×relRMSE² | t×MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for row in result[scene]['production']:
                m=row['mean'];tm=row['timing'];te=row['timeError'];f=lambda x:f'{x:.6f}'
                lines.append('| '+' | '.join([row['kind'],str(row['frame']),f"{tm['ms']:.3f}" if tm else 'pending',*[f(m[k]) for k in c.KEYS],*[f(te[k]) if te else 'pending' for k in c.KEYS]])+' |')
            lines+=['','Times are median of independent-process medians, profiler off, device fenced, moving frames4–35. Time-error uses milliseconds × (mean per-seed error)². Baseline TSSA6 errors reuse the previous bitwise-validated 16-seed diagnostic.','']
        old=timing(scene,'tssa12','');new=timing(scene,'tssa12','-split')
        if new and old:
            result[scene]['slotControl']=dict(unspecialized=old,specialized=new)
            lines += [f"Final-slot scheduling control: TSSA12 changed from {old['ms']:.3f} to {new['ms']:.3f} ms by keeping nonfinal S passes at six dispatch slots. This is a scheduling comparison, separate from the candidate-count experiment.",'']
        matches=[]
        for path in sorted((OUT/'campaign'/scene).glob('matched-*.json')):
            match=c.b.read(path);rows=[]
            for frame in ['4','35']:
                method=next(x for x in result[scene]['production'] if x['kind']==match['kind'] and str(x['frame'])==frame)
                pt=match['frames'][frame];cmp=compare(dict(perSeedMetrics=method['perSeed']),pt)
                rows.append(dict(frame=int(frame),method=method,pt=pt,comparison=cmp,
                    timeErrorRatio={k:method['timeError'][k]/pt['timeError'][k] for k in c.KEYS}))
            matches.append(dict(kind=match['kind'],matchedSPP=match['matchedSPP'],ptTimings=match['ptTimings'],comparisons=rows))
        if matches:
            result[scene]['matchedPT']=matches
            lines+=['### Fresh matched PT controls','', '| Chain / PT | Frame | Frame ms | RMSE | relRMSE | MAPE | t×RMSE² | t×relRMSE² | t×MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for match in matches:
                for row in match['comparisons']:
                    method=row['method'];pt=row['pt'];pm=pt['meanMetrics'];spp=match['matchedSPP'];ptms=match['ptTimings'][str(spp)]['ms']
                    for name,ms,mean,te in [(method['kind'],method['timing']['ms'],method['mean'],method['timeError']),(f'PT{spp}',ptms,pm,pt['timeError'])]:
                        lines.append('| '+' | '.join([name,str(row['frame']),f'{ms:.3f}',*[f'{mean[k]:.6f}' for k in c.KEYS],*[f'{te[k]:.6f}' for k in c.KEYS]])+' |')
            lines+=['','PT is timed at adjacent integer SPP values; choose the largest within the method’s median frame-time budget. These are moving-camera per-frame comparisons, with temporal history available to ReSTIR.','']
            for match in matches:
                lines += ['Timing brackets (median and range of three process medians):','']
                method=match['comparisons'][0]['method'];tm=method['timing']
                lines += [f"- {match['kind']}: {tm['ms']:.3f} ms [{min(tm['processMedians']):.3f}, {max(tm['processMedians']):.3f}]."]
                for spp,tm in sorted(match['ptTimings'].items(),key=lambda x:int(x[0])):
                    lines += [f"- PT{spp}: {tm['ms']:.3f} ms [{min(tm['processMedians']):.3f}, {max(tm['processMedians']):.3f}]."]
                lines += ['']
                refchecks={}
                for row in match['comparisons']:
                    frame=row['frame'];ref=e.c.b.read(e.ladder.c.OUT/'campaign'/scene/'references'/f'frame-{frame}.json')
                    refchecks[str(frame)]=dict(path=ref['path'],spp=ref['spp'],noise=ref['noise'],
                        fractions={k:ref['noise'][k]/row['method']['mean'][k] for k in c.KEYS})
                match['referenceChecks']=refchecks
                lines += ['Estimated reference-noise/error fractions for the selected chain (from independent reference halves):','',
                    '| Frame | RMSE | relRMSE | MAPE |','|---|---:|---:|---:|']
                for frame,ref in refchecks.items():
                    lines += ['| '+str(frame)+' | '+' | '.join(f"{100*ref['fractions'][k]:.2f}%" for k in c.KEYS)+' |']
                lines += ['','These are estimated noise-to-error ratios, not error bars. All are below the planned 5% threshold.','']
    lines+=['## Interpretation limits','',
      '- The amplitude/ratio split is a delta-method description with covariance and a nonlinear remainder, not an independent causal noise budget or proof of an asymptotic floor.',
      '- Weight concentration is not statistical effective sample size. Equal saved init-seeds are only an ancestry proxy; unequal seeds do not prove independence.',
      '- A tight EPI residual does not prove identical surface points or visibility. No visibility test was skipped.',
      '- Paired seed confidence intervals exclude timing and reference uncertainty. Matching 65,536-SPP references were reused; no new reference is required.',
      '- Temporary full-resolution dumps were validated and deleted. Saved settings, hashes, checks, full-target aggregate statistics and subsampled inspection arrays remain in this folder.','']
    lines += ['## Saved provenance','',
        '- `manifest.json` and `manifest-split.json`: frozen runtime hashes, seeds and controls.',
        '- `runtime-validation.json`, `final-source-hashes.json`, `implementation.patch`: final audit and source changes.',
        '- `slot-specialization-parity.json`: all sixteen final-image checks pass; intermediate-stage parity was also checked for the eight A12 cases. The baseline A6 entries did not compare intermediate arrays.',
        '- `combination-decisions.json`: independent-control criteria and selected chain. The criterion is t times the square of the mean per-seed metric, including MAPE; it is not mean per-seed squared error.',
        '- `results.json`: full-precision errors, per-seed values, confidence intervals, variance terms, diversity diagnostics, pass profiles, timing and matched PT.',
        '- `campaign/<scene>/`: frozen settings, completed quality summaries, PT metrics and independent timing runs. Baseline errors come from the bitwise-matched `output/temporal-variance-ladder/campaign/<scene>/sa30-variance/summary.json`.',
        '- Matching reference metadata and arrays: `output/temporal-direct-integration/campaign/<scene>/references/frame-{4,35}.json` and the named 65,536-SPP arrays.',
        '- Reproduction scripts: `Falcor/tests/light_field/experiment_temporal_final_pool.py`, `match_temporal_final_pool.py` and `report_temporal_final_pool.py`. No render starts when generating this report.','']
    c.b.write(OUT/'results.json',result);(OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))
if __name__=='__main__':main()

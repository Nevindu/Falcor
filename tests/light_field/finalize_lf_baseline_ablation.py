"""Audit and assemble completed Continuous baseline-ablation evidence."""
import csv
import shutil
import numpy as np
from datetime import datetime, timezone
import benchmark_lf_baseline_ablation as b


def main():
    out=b.OUT;manifest=b.read(out/'manifest.json')
    assert b.read(out/'validation.json')['passed']
    data=b.read(out/'results.json');assert set(data)==set(b.SCALES)
    bootstrap=np.random.default_rng(20261021).integers(0,8,(20000,8))
    for level,d in data.items():
        d['adjacentComparisons']={}
        for arm,m in d['matching'].items():
            a=d['rows'][arm];p=d['rows'][f"pt{m['ptSPP']+1}"]
            metrics={}
            for k in b.METRICS:
                av=np.array([r[k] for r in a['errors']]);pv=np.array([r[k] for r in p['errors']])
                metrics[k]=dict(errorRatio=float(av.mean()/pv.mean()),
                    timeErrorRatio=a['timeMeanSquare'][k]/p['timeMeanSquare'][k],
                    timeErrorRatioSquareOfMean=a['timeSquareMean'][k]/p['timeSquareMean'][k],
                    pairedMSE95=np.quantile((av[bootstrap]**2).mean(1)/(pv[bootstrap]**2).mean(1),[.025,.975]).tolist())
            d['adjacentComparisons'][arm]=dict(ptSPP=m['ptSPP']+1,ptTimeOverReuseTime=p['frameMs']/a['frameMs'],metrics=metrics)
        b.write(out/level/'results.json',d)
    b.write(out/'results.json',data)
    diagnostics=b.read(out/'reuse-diagnostics.json')
    stages=b.read(out/'stage-profiles.json')['summary']
    for rel,h in manifest['runtimeHashes'].items():assert b.sha(out/'runtime'/rel)==h,rel
    for s in b.SCALES:
        assert b.sha(out/f'profiles/{s}.json')==manifest['levels'][s]['sha256']
        for a in ['epi','disk']:
            analysis=b.read(out/f'{s}/diagnostics/{a}-r2/analysis.json')
            assert len(analysis['rows'])==4 and all(r['productionImageBitwise'] for r in analysis['rows'])
            quality=out/s/'quality'/a
            originals={r['seed']:r['image'] for r in b.read(quality/'samples.json')}
            capture=out/f'{s}/diagnostics/{a}-r2'
            for row in b.read(capture/'samples.json'):
                assert np.array_equal(b.rgb(capture/row['image']).view('u4'),
                    b.rgb(quality/originals[row['seed']]).view('u4')),(s,a,row['seed'],'image bytes')
            analysis['productionImageByteParityAudited']=True
            b.write(capture/'analysis.json',analysis)
    helpers=['benchmark_lf_baseline_ablation.py','diagnose_lf_baseline_ablation.py','extend_baseline_references.py',
             'prepare_baseline_profile_runtime.py','plot_lf_baseline_ablation.py','finalize_lf_baseline_ablation.py']
    (out/'tools').mkdir(exist_ok=True)
    for name in helpers:shutil.copy2(b.ROOT/'tests/light_field'/name,out/'tools'/name)
    rows=[]
    for s,d in data.items():
        for name,r in d['rows'].items():
            rows.append(dict(baseline=s,scale=manifest['levels'][s]['scale'],spacingMeters=manifest['levels'][s]['spacing'],
                method=name,spp=int(name[2:]) if name.startswith('pt') else 4,frameMs=r['frameMs'],
                **r['mean'],**{'t_mean_'+k+'_squared':r['timeMeanSquare'][k] for k in b.METRICS},
                **{'t_square_of_mean_'+k:r['timeSquareMean'][k] for k in b.METRICS}))
    with (out/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    epi_ratios=[data[s]['comparisons']['epi']['RMSE']['timeErrorRatio'] for s in b.SCALES]
    disk_ratios=[data[s]['comparisons']['disk']['RMSE']['timeErrorRatio'] for s in b.SCALES]
    full_disk=diagnostics['full']['disk']['rounds'][1]
    zero_disk=diagnostics['near-zero']['disk']['rounds'][1]
    full_epi=diagnostics['full']['epi']['rounds'][1]
    zero_epi=diagnostics['near-zero']['epi']['rounds'][1]
    lines=['# Point-sampling baseline ablation: Continuous LF Cornell','',
        'NVIDIA RTX PRO 6000 Blackwell Workstation Edition, driver 596.71, Direct3D 12 / SM6.8.','',
        'Completed native matched-frame comparison. Four trees, two reuse rounds, six proposal slots; full sampling; '
        'Hybrid; primary emission separated, reflected DI reused; temporal reuse OFF. EPI is uniform, eight bins and three rows, '
        'angular radius four, arithmetic lookup and occupied-period sharing. Disk uses the existing single-view offset sequence '
        'at radius eight panel pixels with the normal/depth gate and no refill.','',
        '## Interpretation','',
        'The large baseline substantially penalizes gated disk; EPI already compensates for much of that geometric difference. '
        'EPI beats its matched PT on RMSE time-error at all four spacings, but shrinking the baseline gives it only a modest, non-monotonic improvement. '
        f"The EPI/PT ratios are {', '.join(f'{v:.4f}' for v in epi_ratios)} from full through near-zero. "
        f"Disk/PT changes much more: {', '.join(f'{v:.4f}' for v in disk_ratios)}. "
        'The near-zero PT18/PT19 timing-boundary sensitivity is reported below.','',
        f"In round two, disk's globally counted accepted slots rise from {full_disk['globalMeanFilled']:.3f} to {zero_disk['globalMeanFilled']:.3f}; "
        f"its sampled median source/target surface distance falls from {1000*full_disk['geometry']['surfaceDistanceMedianMeters']:.2f} mm "
        f"to {1000*zero_disk['geometry']['surfaceDistanceMedianMeters']:.2f} mm. "
        f"EPI keeps six accepted addresses, while its median distance changes from {1000*full_epi['geometry']['surfaceDistanceMedianMeters']:.2f} "
        f"to {1000*zero_epi['geometry']['surfaceDistanceMedianMeters']:.2f} mm. "
        'Accepted addresses are not necessarily active shifts: source reservoirs with zero weight are skipped. '
        'Once active, forward shifts are predominantly positive for both methods. Thus shift-failure counts alone do not explain the quality gap.','',
        f"At full spacing, selection costs {stages['full']['epi']['selectionMs']:.2f} ms for EPI versus {stages['full']['disk']['selectionMs']:.2f} ms for disk; "
        f"shifting costs {stages['full']['epi']['shiftMs']:.2f} versus {stages['full']['disk']['shiftMs']:.2f} ms. "
        'The extra EPI selection cost remains even when the cameras nearly coincide. '
        'Its unchanged eight-view-bin coverage still restricts addresses at near-zero spacing; this is a plausible reason it fails to obtain disk\'s stronger near-zero benefit. '
        'The experiment does not isolate that coverage effect from all other estimator correlations.','',
        'These results support a baseline-related explanation for much of the disk LF gap. They do not show that LF is fundamentally unable to beat PT: '
        'the original full-baseline EPI control already wins here. Reducing baseline changes the target light field; it is a diagnostic ablation, '
        'not a free quality improvement for the original calibration. Near-zero remains LF rather than ordinary single-view RGB, '
        'and this Point result does not establish the outcome for Gaussian filtering.','',
        '## Camera and protocol','',
        '`interlacedViewMode="Continuous"` and `filter="Point"` are explicitly set for EPI, disk and PT. '
        'DiscreteNominal is not enabled. The central camera and 1.2 m convergence plane are unchanged. '
        'Near-zero is full spacing / 65536; it retains all LF targets and the LF estimator, so it is not an ordinary RGB single-view renderer.','',
        '| Level | Spacing per view, m | Continuous-domain baseline, m | Reference SPP | Estimated RMSE noise | Reference 5% gate |',
        '|---|---:|---:|---:|---:|---|']
    for s,d in data.items():
        p=manifest['levels'][s];ref=d['reference']
        lines.append(f"| {s} | {p['spacing']:.12g} | {p['continuousBaseline']:.12g} | {ref['spp']} | {ref['noise']['rmse_subpixel']:.7f} | {d['referencePasses5Percent']} |")
    lines+=['','Each reference averages two independent 16,384-SPP halves A and B. Estimated reference noise uses (A-B)/2, '
        'while the reference is (A+B)/2. The 5% gate requires estimated noise in each of RMSE, relRMSE and MAPE to be at most '
        '5% of the smallest corresponding measured method error at that baseline.','',manifest['timing'],'','Eight paired quality seeds and deterministic replay. A separate matching PT and its adjacent SPP '
        'are shown for each selector. Reference images are baseline-specific; changing the baseline changes the measurement. '
        'Shader compilation, scene loading, image capture and statistics readback are excluded from headline frame timing.','',
        '## Frame timing and error','',
        '| Level | Method | Trees / SPP | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['baseline']} | {r['method']} | {r['spp']} | {r['frameMs']:.3f} | {r['RMSE']:.6f} | {r['relRMSE']:.6f} | {100*r['MAPE']:.3f} | {r['t_mean_RMSE_squared']:.6f} | {r['t_mean_relRMSE_squared']:.6f} | {r['t_mean_MAPE_squared']:.6f} |")
    lines+=['','For each seed, RMSE = sqrt(mean((I−R)²)), relRMSE = sqrt(mean(((I−R)/(R+epsilon))²)), '
        'MAPE = mean(abs(I−R)/(R+epsilon)); epsilon = 0.01 mean(R). All 11,059,200 physical subpixel components are scored; '
        'there is no luminance conversion. Time t is measured frame time in milliseconds. MAPE time-error uses fractions. The headline convention above is t mean(E²). '
        'The full-precision CSV and JSON also contain the presentation convention t (mean E)²; these are not interchangeable.','',
        '## Matched-PT ratios','',
        'Values below one favor reuse. Confidence intervals describe paired seed variation and exclude timing/reference uncertainty.','',
        '| Level | Reuse | Matched PT SPP | RMSE ratio | RMSE time-error ratio | Paired MSE ratio 95% interval | relRMSE time-error ratio | MAPE time-error ratio | Stable PT boundary |',
        '|---|---|---:|---:|---:|---|---:|---:|---|']
    for s,d in data.items():
        for arm in ['epi','disk']:
            c=d['comparisons'][arm];ci=c['RMSE']['pairedMSE95'];m=d['matching'][arm]
            lines.append(f"| {s} | {arm} | {m['ptSPP']} | {c['RMSE']['errorRatio']:.4f} | {c['RMSE']['timeErrorRatio']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {c['relRMSE']['timeErrorRatio']:.4f} | {c['MAPE']['timeErrorRatio']:.4f} | {m['boundaryStable']} |")
    for s,d in data.items():
        for arm,m in d['matching'].items():
            if not m['boundaryStable']:
                adj=d['adjacentComparisons'][arm]
                lines+=['',f"**Boundary sensitivity — {s}, {arm}:** PT{adj['ptSPP']} crosses the reuse time between timing blocks. "
                    f"The strict both-block rule selects PT{m['ptSPP']}. The adjacent PT's combined time is "
                    f"{100*(adj['ptTimeOverReuseTime']-1):+.3f}% relative to reuse, and the reuse/adjacent-PT RMSE "
                    f"time-error ratio is {adj['metrics']['RMSE']['timeErrorRatio']:.4f}. Both comparisons are retained."]
    lines+=['','![Time-error ratios](time-error-vs-baseline.png)','',
        '## Reuse diagnostics','',
        'Four independent seeds. Round-one/two neighbour prefixes match exactly. Every two-round diagnostic image matches '
        'its uninstrumented quality image bitwise (verified as uint32 bit patterns); final reservoir plus retained-emission CPU reconstruction also matches every float32 component exactly. '
        'Geometry statistics use approximately 8,192 regularly sampled targets spanning all three channels. '
        'Visibility counters cover all directed reuse reconnection-segment queries. Zero shifts also arise before visibility tests '
        'and must not all be labelled occlusion.','',
        '| Level | Method | Round | Filled slots (global) | Forward positive % | Reverse positive % | Reconnection occluded % | Median surface distance, mm | Mean origin separation, mm | RMSE (4 seeds) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in b.SCALES:
        for arm in ['epi','disk']:
            for r in diagnostics[s][arm]['rounds']:
                lines.append(f"| {s} | {arm} | {r['round']} | {r['globalMeanFilled']:.3f} | {100*r['forwardPositiveFraction']:.2f} | {100*r['reversePositiveFraction']:.2f} | {100*r['occludedFractionOfSegmentQueries']:.2f} | {1000*r['geometry']['surfaceDistanceMedianMeters']:.3f} | {1000*r['geometry']['originSeparationMeters']:.3f} | {r['errors']['RMSE']:.6f} |")
    lines+=['','![Reuse diagnostics](reuse-diagnostics.png)','',
        'Surface medians are averaged across the four per-seed sampled-pair distributions. '
        'Raw sampled IDs, exact primary-hit positions/normals, view differences and EPI residuals are retained in compact NPZ records. '
        'Per-seed JSON includes distribution quantiles, initial-state errors and final reservoir-weight/contribution tails. '
        'These final weight tails are not per-candidate MIS-weight distributions. Large full-buffer diagnostic readbacks were '
        'summarized and removed; their byte hashes and sizes are retained.','',
        '## GPU stage profiles','',
        'Two reversed-order processes per arm. A private Falcor.dll resolves timestamps directly into readback memory and '
        'subtracts integer ticks before conversion, following the verified October 21 timer audit. '
        'Only these diagnostic profiles use the private timer build. Headline frame times use the untouched frozen runtime. '
        'Native frame scopes include all two-round work; they are not isolated-dispatch timings and need not sum to fenced wall time.','',
        '| Level | Method | Initial trace ms | Selection ms | Shift ms | Merge ms | Profiled GPU frame ms |',
        '|---|---|---:|---:|---:|---:|---:|']
    for s in b.SCALES:
        for a in ['epi','disk']:
            r=stages[s][a]
            lines.append(f"| {s} | {a} | {r['initialMs']:.3f} | {r['selectionMs']:.3f} | {r['shiftMs']:.3f} | {r['mergeMs']:.3f} | {r['gpuFrameMs']:.3f} |")
    lines+=['','## Provenance and limits','',
        'The original full-spacing EPI and PT native control images reproduce bitwise. All four baseline levels passed native '
        'finite-image and deterministic replay checks. Production renderer sources and deployed binaries were not edited by this campaign; '
        'all instrumentation and timer changes live in private campaign copies. The full uninstrumented frozen runtime hash set is unchanged.','',
        'Results are specific to this Cornell asset, Point measurement and fixed selector coverage. Reducing baseline changes visibility '
        'and target images as well as source/target correspondence. Interpret changes relative to the matching PT at each level. '
        'Near-zero does not remove LF channel-wise reservoirs, its target count, or its EPI view-bin restrictions. '
        'This is a matched-frame experiment, not an accumulated-time convergence test. '
        'GPU stage timings do not separately identify memory-traffic and ray-tracing cost within the shift stage.','',
        '- `manifest.json`: camera, settings, seeds and frozen hashes.',
        '- `results.json`, `results.csv`: full precision errors, both time-error conventions and matching/uncertainty.',
        '- `reuse-diagnostics.json`: per-round aggregate reuse statistics; per-capture `analysis.json` has distributions.',
        '- `stage-profiles.json`: stage summaries and per-process means; raw records are in `<level>/profiles/<arm>-<repeat>/profile.json`.',
        '- `references/*/metadata.json`: reference sample counts, independent-half noise and hashes.',
        '- `tools/`, `diagnostic.patch`, `diagnostic-build/geometry-option.patch`, `timer-build/timer.patch`: reproducible implementation.',
        '']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    manifest.update(status='complete',completedUTC=datetime.now(timezone.utc).isoformat(),runtimeUnchanged=True,
        tools={name:b.sha(out/'tools'/name) for name in helpers},remainingFreeBytes=shutil.disk_usage(out).free)
    b.write(out/'manifest.json',manifest)
    b.status('Complete: baseline comparisons, references, reuse diagnostics and verified stage profiles')


if __name__=='__main__':main()

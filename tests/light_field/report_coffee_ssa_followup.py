"""Write the completed CoffeeMaker failure-replay and tree-control report."""
from pathlib import Path
import json
import statistics
import benchmark_coffee_ssa_trees as t

b=t.b
OUT=t.OUT


def main():
    r=b.read(OUT/'results.json');tails=b.read(OUT/'tails.json');co=b.read(OUT/'replay-cohorts.json')
    tc=b.read(OUT/'tails-comparison.json');fail=b.read(OUT.parent/'failure-replay/results.json')
    for arm in ('t1','t4'):
        events=b.read(OUT/arm/'profile/profile.json')['events']
        for suffix,label in [('/tracePass/gpu_time','Initial trace'),('/LF initialize targets/gpu_time','Initialize targets')]:
            values=[statistics.median(v['records']) for k,v in events.items() if k.endswith(suffix)]
            assert len(values)==1
            r['arms'][arm]['gpuStageMedianMs'][label]=values[0]
    b.write(OUT/'results.json',r)
    compare=r['comparisons']['t4 vs pt'+str(r['matching']['matched']['t4'])]
    treegain=r['comparisons']['t4 vs t1']
    lines=['# CoffeeMaker SSA: inverse-failure replay and additional initial trees','',
        f"Four trees improve SSA RMSE time-error by {-treegain['RMSE']['timeErrorChangePercent']:.2f}% over one tree, but still lose to matched PT on RMSE ({compare['RMSE']['errorChangePercent']:+.2f}%) and relRMSE ({compare['relRMSE']['errorChangePercent']:+.2f}%). MAPE improves by {-compare['MAPE']['errorChangePercent']:.2f}% against matched PT. Additional initial sampling is useful, but it does not close the equal-time gap in this configuration.",
        'The eleven recorded inverse failures reproduce but have negligible measured aggregate image impact in the targeted sensitivity test. They remain unresolved transport inconsistencies; this result is not a general correctness certificate.','',
        '## Configuration and validation','',
        'Falcor 9, native 1440×2560 CoffeeMaker with its original glass/metal/plastic materials; camera lkg_go,35° vertical FOV,0.806078 m convergence distance,12.366021 mm adjacent-view spacing. Continuous point sampling; S6→S6→A6; six bounce limits; RR OFF; Hybrid thresholds(0.25,0.01); full sampling; temporal reuse OFF. Primary emission remains separate, reflected DI is reused. All initialization/reuse uses LuminanceRGB targets and the final conditional estimate resolves the required physical channel.',
        'S uses SameViewTable R10 with normal/depth gating and no refill. A uses optimized EPIDirect, uniform band±4 Continuous views,±1row,±8pixel residual, no compatibility gate. Only initial tree count changes. Four independent initial RIS trees merge into each target reservoir before the unchanged reuse chain; this is not four repeated full SSA renders.',
        '',f"Native validation: all {r['validation']['sampledIDs']:,} sampled neighbour IDs match between one and four trees; four-tree conditional physical-channel resolve is bitwise exact. The two-seed rich probe also preserves each image bitwise against its uninstrumented counterpart, and all selected IDs match the one-tree control. Production shaders and original benchmark results were not edited. Timings use the unmodified frozen runtime; diagnostic timings are excluded.",'',
        '## Targeted inverse failures','',
        'All eleven saved admitted-map inverse failures reproduce. Independent audit copies match the ordinary inverse bitwise. Three inverses fail connection visibility, seven fail the inverse reconnection footprint threshold, and one fails the inverse-prefix footprint threshold. Nine maps are donor→target; two are reverse target→donor maps affecting canonical compensation.',
        'The J=106.7188 case contributes only3.0360e-6 in the physical channel after source weight, MIS and normalization, and is not selected. Per-case contributions and IDs are retained in the linked replay report.', '']
    ss=fail['suppressionSensitivity']
    lines += [f"Rejecting these eleven exact map instances changes {ss['changedSubpixels']} physical subpixels. Image-difference RMSE={ss['imageRMSEDifference']:.9g}; maximum difference={ss['maxAbsImageChange']:.9g}. MSE changes from {ss['originalMSE']:.12g} to {ss['suppressedMSE']:.12g}, a {100*ss['netMSEChange']/ss['originalMSE']:+.9f}% change.",
        'This sensitivity test includes downstream reservoir changes and uses the original16,384-SPP reference. It is not an unbiased repair, does not bound unrecorded failures, and does not prove transport correctness. The known cases do not explain the large measured PT gap. Tree-count comparisons below retain the original transport code and use their common extended reference.', '',
        '## Matched-frame results','',
        f"Eight independent image seeds plus deterministic replay; three fresh timing processes per arm/count. Each frame time is the median of three process medians, each using16 device-fenced profiler-off frames after preconditioning and24 warm-up frames. PT matching selects the largest integer SPP fitting each SSA budget. Reference={r['reference']['spp']:,}SPP;5% estimated reference-noise gate passed={r['referencePasses5Percent']}.",'',
        '| Method | Frame ms | RMSE | relRMSE | MAPE | t×RMSE² | t×relRMSE² | t×MAPE² |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,a in r['arms'].items():
        e=a['errors'];label={'t1':'SSA,1 tree','t4':'SSA,4 trees'}.get(name,name.upper())
        lines.append(f"| {label} | {a['frameMs']:.3f} | {e['RMSE']['mean']:.9f} | {e['relRMSE']['mean']:.9f} | {e['MAPE']['mean']:.9f} | {e['RMSE']['timeError']:.9g} | {e['relRMSE']['timeError']:.9g} | {e['MAPE']['timeError']:.9g} |")
    lines+=['','Metrics score full-illumination linear physical R/G/B subpixels without luminance conversion. Relative denominator=reference+0.01×mean(reference). Time-error uses seconds×(mean per-seed error)². The distinct seconds×mean(per-seed error²) is also retained in JSON.','',
        f"One-tree SSA matches PT{r['matching']['matched']['t1']}; four-tree SSA matches PT{r['matching']['matched']['t4']}. The adjacent upper counts are sensitivity controls, not budget-fitting rows. All methods, including the saved one-tree images, are rescored against the same reference used here.",'']
    for name,comp in r['comparisons'].items():
        lines.append('- '+name+': '+'; '.join(f"{k} error {v['errorChangePercent']:+.3f}% (paired95%CI {v['pairedBootstrap95'][0]:+.3f}% to {v['pairedBootstrap95'][1]:+.3f}%), time-error {v['timeErrorChangePercent']:+.3f}%" for k,v in comp.items()))
    lines+=['','Bootstrap intervals use20,000 paired resamples and exclude reference/timing uncertainty. Pairing is by frame-seed labels; changing tree count changes initial sampling streams.','',
        '| SSA mode | Initial trace GPU ms | Selection GPU ms | Shift GPU ms | Gather GPU ms | Process timing medians ms |',
        '|---|---:|---:|---:|---:|---|']
    for name in ('t1','t4'):
        a=r['arms'][name];st=a['gpuStageMedianMs']
        lines.append(f"| {name} | {st['Initial trace']:.3f} | {st['LF neighbor selection']:.3f} | {st['LF path shifts']:.3f} | {st['LF reservoir gather']:.3f} | {', '.join(f'{v:.3f}' for v in a['processMedians'])} |")
    lines+=['','## Error tails','',
        '| Method | Median absolute error | 99.9th percentile absolute error | 99.9th percentile relative error | MSE share of worst1% | MSE share of worst0.1% |',
        '|---|---:|---:|---:|---:|---:|']
    for name,a in tails.items():
        m=a['mean'];lines.append(f"| {name} | {m['medianAbsolute']:.8f} | {m['p999Absolute']:.8f} | {m['p999Relative']:.8f} | {100*m['worst1PercentMSE']:.3f}% | {100*m['worst01PercentMSE']:.3f}% |")
    lines+=['','These are mean per-seed tail statistics. Tail share is a fraction of total squared error, not its absolute magnitude; absolute quantiles and MSE must be considered alongside it.','']
    for k,v in tc.items():lines.append(f"- Four versus one tree,{k}: {v['changePercent']:+.3f}% (paired95%CI {v['bootstrap95']}).")
    full=b.read(OUT/'full-replay-mask/results.json')
    lines+=['','## Full-frame replay-conditioned comparison','',
        'All native physical subpixels over all eight seeds are classified by whether any positive final conditional donor/canonical term requires replay. The private mask export passes bitwise RGB parity for all18 images (eight seeds plus repeat per arm), and its classification exactly matches the rich probe at every sampled target. The full-frame results supersede the small two-seed cohort for assessing representativeness.','',
        '| Floor cohort | Fraction of floor cases | One-tree pooled RMSE | Four-tree pooled RMSE | Change |',
        '|---|---:|---:|---:|---:|']
    for label in ('all','t1 replay','t1 no replay','t4 replay','t4 no replay','both replay','either replay'):
        a=full['summaries']['Floor'][label]
        lines.append(f"| {label} | {100*a['populationFraction']:.3f}% | {a['t1']['RMSE']:.8f} | {a['t4']['RMSE']:.8f} | {a['RMSEChangePercent']:+.3f}% |")
    lines+=['','Each row evaluates both arms on the same pixel/seed population. A mask derived from an arm is still conditioned on that arm\'s random samples; these associations do not isolate the causal variance of replayed terms. The unconditional whole-material comparison is the controlled measurement of the tree-count change.','',
        '| Method | Fraction of floor cases receiving replay contribution | Fraction of floor squared error on those cases |',
        '|---|---:|---:|']
    for arm in ('t1','t4'):
        a=full['summaries']['Floor'][arm+' replay']
        lines.append(f"| {arm} | {100*a['populationFraction']:.3f}% | {100*a[arm]['materialMSEshare']:.3f}% |")
    lines+=['','## Small rich-probe cohort (diagnostic only)','',
        'The following floor cohorts use the same2,244 targets and two seeds. To prevent changing cohort membership from being mistaken for improvement, both tree counts are evaluated on the same one-tree-defined cohort. A positive replay contribution may come from a donor or canonical term. Replay flags are not a full BSDF classification.','',
        '| Fixed floor cohort | Fraction of floor cases | One-tree RMSE | Four-tree RMSE | Change |',
        '|---|---:|---:|---:|---:|']
    for label in ('t1 replay present','t1 replay absent','t1 fullReplay present','replay both','replay either'):
        a=co['materials']['Floor'].get(label)
        if a:
            v=a['RMSE'];lines.append(f"| {label} | {100*a['populationFraction']:.3f}% | {v['t1']:.8f} | {v['t4']:.8f} | {100*(v['t4']/v['t1']-1):+.3f}% |")
    lines+=['','These cohorts diagnose association; they are not an additive causal decomposition of variance. All-material cohorts, including changed membership and shared membership, are in replay-cohorts.json. The native conditional buffer reconstruction passes for both tree counts.','',
        '## Material MSE','',
        '| Primary visible material | One-tree MSE | Four-tree MSE | Four vs one change |',
        '|---|---:|---:|---:|']
    for material,a in tails['t1']['materials'].items():
        z=tails['t4']['materials'][material];pc=100*(z['MSE']/a['MSE']-1) if a['MSE']>0 else 0
        lines.append(f"| {material} | {a['MSE']:.9g} | {z['MSE']:.9g} | {pc:+.3f}% |")
    gap=b.read(OUT/'remaining-gap-materials.json')
    lines+=['','## Remaining matched-PT gap','',
        'With four trees, the floor accounts for89.30% of net excess MSE over matched PT22, glass14.82%, and metal17.85%; improvements on orange plastic offset22.90%. These are full-frame, eight-seed, first-hit material attributions. They describe where errors appear, not which material every path vertex hits.','',
        'The floor is smooth plastic with a specular component. Four trees reduce its MSE by40.21%, but its pooled RMSE remains41.30% above PT22. Positive replay contributions remain associated with81.36% of its squared error, on32.76% of floor pixel/seed cases. Geometry-only first-hit similarity therefore remains an incomplete proxy for the difficult transport in this scene. The association does not prove that replay itself causes the entire gap.',
        'Initial-trace GPU time rises from9.17ms to52.08ms; selection remains about17.5ms and shifting rises from72.47ms to77.43ms. Additional independent initial sampling improves error per unit time, but the remaining error concentration and transport cost prevent an equal-time RMSE/relRMSE win.','',
        '## Sources','',
        '- [Per-case inverse replay and weighted contributions](../failure-replay/REPORT.md)',
        '- [Exact benchmark results, seeds, uncertainty and timing](results.json)',
        '- [Full-image tail and material analysis](tails.json)',
        '- [Fixed and dynamic replay-conditioned cohorts](replay-cohorts.json)',
        '- [Rich probe validation](transport/validation.json)',
        '- [Full-frame replay masks and cohort validation](full-replay-mask/results.json)',
        '- [Remaining material gap versus PT22](remaining-gap-materials.json)',
        '- [Original eight-seed investigation](../REPORT.md)','']
    text='\n'.join(lines)+'\n'
    # Presentation-only spacing; all exact values remain in the JSON evidence.
    for a,z in {'lkg_go,35':'lkg_go, 35', 'FOV,0.806':'FOV, 0.806', 'distance,12.366':'distance, 12.366',
        'thresholds(0.25,0.01)':'thresholds (0.25, 0.01)', 'band±4':'band ±4', 'views,±1row,±8pixel':'views, ±1 row, ±8 pixel',
        'only3.036':'only 3.036', 'original16,384':'original 16,384', 'using16':'using 16', 'and24':'and 24',
        '32,768SPP;5%':'32,768 SPP; 5%', 'SSA,1':'SSA, 1', 'SSA,4':'SSA, 4', 'paired95%CI':'paired 95% CI',
        'use20,000':'use 20,000', 'worst1%':'worst 1%', 'worst0.1%':'worst 0.1%', 'tree,p':'tree, p',
        'tree,mean':'tree, mean', 'tree,worst':'tree, worst', 'same2,244':'same 2,244', 'all18':'all 18',
        'for89.30':'for 89.30','glass14.82':'glass 14.82','metal17.85':'metal 17.85','offset22.90':'offset 22.90',
        'by40.21':'by 40.21','remains41.30':'remains 41.30','with81.36':'with 81.36','on32.76':'on 32.76',
        'from9.17ms to52.08ms':'from 9.17 ms to 52.08 ms','about17.5ms':'about 17.5 ms','from72.47ms to77.43ms':'from 72.47 ms to 77.43 ms'}.items():text=text.replace(a,z)
    (OUT/'REPORT.md').write_text(text,encoding='utf8')
    print(OUT/'REPORT.md')

if __name__=='__main__':main()

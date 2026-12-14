"""Full-image policy comparison and reference-aligned component covariance."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from single_view_equal_time import read,write,sha
import analyze_lf_gaussian_primary as a
import diagnose_lf_gaussian_emission_policy as d

P,O,H=d.P,d.O,d.H


def summarize():
    out=read(O/'results.json');bench=read(P/'results.json')
    on=out['methods']['on'];off=out['methods']['off']
    masks=read(H/'results.json')['masks']
    regions={k:dict(count=masks[k]['count'],fraction=masks[k]['fraction'],
        offOnMseRatio=off['regions'][k]['MSE']['full']/on['regions'][k]['MSE']['full'],
        contributionToGlobalMseChange=masks[k]['fraction']*(off['regions'][k]['MSE']['full']-on['regions'][k]['MSE']['full']))
        for k in ['filter_change_gt1','filter_change_le1']}
    delta=off['regions']['all']['MSE']['full']-on['regions']['all']['MSE']['full']
    assert np.isclose(sum(x['contributionToGlobalMseChange'] for x in regions.values()),delta,rtol=1e-10,atol=1e-12)
    findings=dict(
        offOnFrameRatio=bench['results']['off']['frameMs']/bench['results']['on']['frameMs'],
        offOnMeanErrorRatios={k:off['means']['full'][k]/on['means']['full'][k] for k in ['RMSE','relRMSE','MAPE']},
        offOnVarianceRatios={k:off['regions']['all']['variance'][k]/on['regions']['all']['variance'][k] for k in ['primary','remaining','full']},
        regions=regions,
        maxComponentReferenceNoiseFraction=max(v for arm in out['referenceNoiseFractions'].values() for c in arm.values() for v in c.values()),
        maxTimingProcessSpreadFraction=max(x['spreadFraction'] for x in out['timingVariation'].values()),
        interpretation='OFF modestly improves total RMSE and runtime but still loses matched-PT RMSE. It improves the filter-sensitive region while increasing error elsewhere. Both component variances increase, offset by strong negative covariance; component variances must not be added without their covariance. This is consistent with shared-reservoir competition/correlation, not an isolated attribution to one round.')
    assert findings['maxComponentReferenceNoiseFraction']<.05
    assert findings['maxTimingProcessSpreadFraction']<.05
    out['findings']=findings;write(O/'results.json',out)
    bench['findings']=findings;write(P/'results.json',bench)
    lines=['','Interpretation','',
        f"OFF reduces mean RMSE {100*(1-findings['offOnMeanErrorRatios']['RMSE']):.2f}% and frame time {100*(1-findings['offOnFrameRatio']):.2f}%. Its RMSE time-error is {100*(1-bench['offVsOn']['RMSE']['timeErrorRatio']):.2f}% lower; relRMSE time-error is {100*(1-bench['offVsOn']['relRMSE']['timeErrorRatio']):.2f}% lower; MAPE time-error is {100*(1-bench['offVsOn']['MAPE']['timeErrorRatio']):.2f}% lower. Raw MAPE increases {100*(findings['offOnMeanErrorRatios']['MAPE']-1):.3f}%.", '',
        f"OFF/ON mean-MSE ratio is {bench['offVsOn']['RMSE']['squaredErrorRatio']:.6f}, with seed-only 95% interval {bench['offVsOn']['RMSE']['pairedSeed95']}; all eight seeds improve RMSE. OFF still loses RMSE to matched PT21 and adjacent PT22 on every seed, while winning relRMSE and MAPE. The completed pre/post timing boundaries are stable for both policies.", '',
        f"In the unchanged mask where Gaussian and Point references differ by more than one radiance unit ({regions['filter_change_gt1']['count']} physical components), OFF reduces full MSE by {100*(1-regions['filter_change_gt1']['offOnMseRatio']):.2f}%. Outside that mask, MSE becomes {regions['filter_change_le1']['offOnMseRatio']:.3f} times ON. Their contributions to global MSE change are {regions['filter_change_gt1']['contributionToGlobalMseChange']:.8f} and {regions['filter_change_le1']['contributionToGlobalMseChange']:.8f}, respectively. The mask is defined by references, not selected using these errors; it is not claimed to identify every emitter-boundary pixel.", '',
        f"Across seeds, OFF increases primary-emission variance {findings['offOnVarianceRatios']['primary']:.3f} times and remaining-lighting variance {findings['offOnVarianceRatios']['remaining']:.3f} times. Covariance changes from {on['regions']['all']['variance']['covariance']:.8f} to {off['regions']['all']['variance']['covariance']:.8f}; the doubled negative term cancels much of the component fluctuations. These are weighted-sum components before the final random winner, so this is not solely an artifact of assigning the entire output to that winner's type.", '',
        findings['interpretation'], '',
        f"Maximum component reference-noise fraction (RMSE/relRMSE) is {100*findings['maxComponentReferenceNoiseFraction']:.2f}%; maximum timing-process range/median is {100*findings['maxTimingProcessSpreadFraction']:.2f}%. Both are below 5%.", '',
        'The next targeted experiment should reduce retained-emission variance without forcing emission and reflected paths to compete in the same reservoir, for example stratified primary sampling or a separately budgeted primary-emission estimator. This campaign changes no production defaults and does not establish a Gaussian equal-time RMSE win.']
    report=(P/'REPORT.md').read_text(encoding='utf-8').split('\nInterpretation\n')[0]
    (P/'REPORT.md').write_text(report+'\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copy2(Path(__file__),O/Path(__file__).name)
    m=read(O/'manifest.json');m['analyzerSHA256']=sha(Path(__file__));write(O/'manifest.json',m)
    bm=read(P/'manifest.json');bm['componentManifestSHA256']=sha(O/'manifest.json');write(P/'manifest.json',bm)
    print(json.dumps(findings,indent=2))


def main():
    m=read(O/'manifest.json');assert m['status'] in ['captures-complete','complete']
    bench=read(P/'results.json');bm=read(P/'manifest.json');meta=m['referenceMetadata']
    assert sha(Path(meta['full']))==meta['fullSHA256']==bm['referenceSHA256']
    for c in ['primary','remaining']:
        assert sha(Path(meta['components'][c]['path']))==meta['components'][c]['sha256']
    rf=np.load(meta['full']).reshape(-1).astype('f8')
    rp=np.load(meta['components']['primary']['path']).reshape(-1).astype('f8')
    rr=np.load(meta['components']['remaining']['path']).reshape(-1).astype('f8')
    assert np.array_equal(rp+rr,rf)
    denom=rf+meta['epsilon']
    point=np.load(d.R/'build/lf-singleview-disk/20261013/campaign-v2/reference-16384spp.npy').reshape(-1)
    changed=abs(rf-point)>1
    masks=dict(all=None,filter_change_gt1=changed,filter_change_le1=~changed,bright_reference_gt10=rf>10)
    a.O=O;a.P=P
    methods={}
    for name in m['arms']:
        d.progress('Analyzing weighted emission components: '+name)
        methods[name]=a.analyze_arm(name,(rf,rp,rr,denom),masks,bench['results'])
        methods[name].pop('perfectPrimaryDiagnostic')
    deltas={}
    for lhs,rhs in [('off','on')]+[(arm,'pt'+str(x['ptSpp'])) for arm,x in bench['matching'].items()]:
        am=methods[lhs]['regions']['all']['MSE'];zm=methods[rhs]['regions']['all']['MSE']
        av=methods[lhs]['regions']['all']['variance'];zv=methods[rhs]['regions']['all']['variance']
        deltas[lhs+'_minus_'+rhs]=dict(MSE={k:am[k]-zm[k] for k in ['primary','remaining','twiceErrorCross','full']},
            variance={k:av[k]-zv[k] for k in ['primary','remaining','covariance','full']})
    noise={name:{c:{k:meta['noise'][c][k]/x['means'][c][k] for k in ['RMSE','relRMSE']} for c in ['primary','remaining','full']} for name,x in methods.items()}
    timing={name:dict(processMedianRangeMs=[min(x['processMedians']),max(x['processMedians'])],
                     spreadFraction=(max(x['processMedians'])-min(x['processMedians']))/x['frameMs']) for name,x in bench['results'].items()}
    out=dict(methods=methods,deltas=deltas,reference=meta,referenceNoiseFractions=noise,
        timingVariation=timing,
        definition=m['definition'],
        formulas=dict(error='MSE(F)=MSE(P)+MSE(R)+2 mean((P-P_ref)(R-R_ref)).',
            covariance='Across eight seeds: unbiased sample covariance per physical target, spatially averaged. Var(F)=Var(P)+Var(R)+2Cov(P,R).',
            components='OFF splits the final weighted candidate sum by primary-emission path flags before the last selection, then scales the fraction by actual output. ON uses its retained-primary average. PT uses primary-ray emission. Remaining=full-primary, with floating-point residual retained.',
            relative='All component relRMSE/MAPE use the full reference denominator F_ref+epsilon. Full metrics and timing are from uninstrumented runs.',
            limitations='Eight seeds do not prove unbiasedness. Reference noise is estimated and not subtracted. Component decomposition is conditioned on the final candidate set; classifying only the final winner would add artificial anticorrelation.'))
    write(O/'results.json',out)
    bench['componentResults']=str(O/'results.json')
    bench['componentCovariance']={name:x['regions']['all']['variance'] for name,x in methods.items()}
    bench['componentMSE']={name:x['regions']['all']['MSE'] for name,x in methods.items()}
    bench['timingVariation']=timing
    write(P/'results.json',bench)
    report=(P/'REPORT.md').read_text(encoding='utf-8').split('\nComponent diagnosis\n')[0]
    lines=['','Component diagnosis','',
        'Primary emission is camera-visible light/background. Remaining lighting contains reflected direct and indirect illumination. OFF components are the weighted final candidate contributions, not a partition by only the random final winner. This avoids introducing extra component anticorrelation while leaving the original image unchanged.', '',
        '| Method | Primary RMSE | Remaining RMSE | Full RMSE | Primary relRMSE | Remaining relRMSE |',
        '|---|---:|---:|---:|---:|---:|']
    for name,x in methods.items():
        e=x['means'];lines.append(f"| {name} | {e['primary']['RMSE']:.6f} | {e['remaining']['RMSE']:.6f} | {e['full']['RMSE']:.6f} | {e['primary']['relRMSE']:.6f} | {e['remaining']['relRMSE']:.6f} |")
    lines+=['','| Method | Primary MSE | Remaining MSE | Twice error cross term | Full MSE |','|---|---:|---:|---:|---:|']
    for name,x in methods.items():
        v=x['regions']['all']['MSE'];lines.append(f"| {name} | {v['primary']:.8f} | {v['remaining']:.8f} | {v['twiceErrorCross']:.8f} | {v['full']:.8f} |")
    lines+=['','| Method | Primary variance | Remaining variance | Covariance | Full variance |','|---|---:|---:|---:|---:|']
    for name,x in methods.items():
        v=x['regions']['all']['variance'];lines.append(f"| {name} | {v['primary']:.8f} | {v['remaining']:.8f} | {v['covariance']:.8f} | {v['full']:.8f} |")
    on,off=methods['on']['regions']['all'],methods['off']['regions']['all']
    lines+=['',f"OFF/ON full MSE ratio: {off['MSE']['full']/on['MSE']['full']:.6f}; primary MSE ratio: {off['MSE']['primary']/on['MSE']['primary']:.6f}; remaining MSE ratio: {off['MSE']['remaining']/on['MSE']['remaining']:.6f}.",'',
        *out['formulas'].values(),'',
        'Every instrumented native full-image replay matches its uninstrumented quality images bitwise; repeated component seeds match. Existing ON and overlapping PT components reproduce the preceding diagnostic. A planar-emitter test validates that the OFF weighted-primary export equals full radiance when reflected illumination is absent. Private shader changes are restored and source-runtime hashes remain unchanged.', '',
        'All per-seed component RMSE/relRMSE/MAPE, regional errors, covariance closures and reference noise fractions are in components/results.json. Timing ranges and adjacent-PT comparisons are in results.json. No production renderer changes.']
    (P/'REPORT.md').write_text(report+'\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copy2(Path(__file__),O/Path(__file__).name)
    m.update(status='complete',analyzerSHA256=sha(Path(__file__)),decompositionClosurePassed=True)
    write(O/'manifest.json',m)
    bm.update(status='complete',componentStatus='complete',componentManifestSHA256=sha(O/'manifest.json'))
    write(P/'manifest.json',bm)
    summarize()
    print(json.dumps(dict(full={k:v['means'] for k,v in bench['results'].items()},
        components={k:v['regions']['all'] for k,v in methods.items()},offVsOn=bench['offVsOn']),indent=2))
    d.progress('Gaussian emission policy comparison and covariance complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--summarize-only',action='store_true');args=p.parse_args()
    if args.summarize_only:summarize()
    else:main()

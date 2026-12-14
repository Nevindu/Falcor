"""Component error and variance accounting; no renderer or timing changes."""
import json
import shutil
from pathlib import Path

import numpy as np
from single_view_equal_time import read, write, sha, rgb
import diagnose_lf_gaussian_primary as d

O, P = d.O, d.P


def mean(a, mask):
    return float(a.mean() if mask is None else a[mask].mean())


def metrics(error, denom):
    return dict(RMSE=float(np.sqrt(np.mean(error**2))),
                relRMSE=float(np.sqrt(np.mean((error/denom)**2))),
                MAPE=float(np.mean(abs(error)/denom)))


def reference():
    parent = read(P/'manifest.json')
    assert sha(Path(parent['reference'])) == parent['referenceSHA256']
    full = np.load(parent['reference']).reshape(-1).astype('f8')
    halves_p, halves_f = [], []
    for i in range(2):
        f = O/f'reference/primary-{i}'
        halves_p.append(rgb(f/read(f/'reference.json')['image']).reshape(-1).astype('f8'))
        f = P/f'reference/half-{i}-chunk-0'
        halves_f.append(rgb(f/read(f/'reference.json')['image']).reshape(-1).astype('f8'))
    assert np.array_equal(full, (halves_f[0]+halves_f[1])*.5)
    primary = (halves_p[0]+halves_p[1])*.5
    remainder = full-primary
    shape = (2560,1440,3)
    for name, image in [('primary',primary),('remaining',remainder)]:
        np.save(O/f'reference-{name}-16384spp.npy', image.reshape(shape))
    eps = .01*float(full.mean())
    denom = full+eps
    pn = (halves_p[0]-halves_p[1])*.5
    fn = (halves_f[0]-halves_f[1])*.5
    rn = fn-pn
    noise = dict(primary=metrics(pn,denom), remaining=metrics(rn,denom), full=metrics(fn,denom),
                 twiceCross=float(2*np.mean(pn*rn)))
    assert np.isclose(noise['full']['RMSE']**2,
                      noise['primary']['RMSE']**2+noise['remaining']['RMSE']**2+noise['twiceCross'],rtol=1e-10,atol=1e-12)
    meta=dict(spp=16384, independentHalves=2, samplesPerHalf=8192, epsilon=eps,
              formula='F_ref=(F_A+F_B)/2; P_ref=(P_A+P_B)/2; R_ref=F_ref-P_ref. Split noise=(A-B)/2.',
              noise=noise, minimumRemainingReference=float(remainder.min()),
              full=str(parent['reference']), fullSHA256=parent['referenceSHA256'],
              components={name:dict(path=str(O/f'reference-{name}-16384spp.npy'),
                   sha256=sha(O/f'reference-{name}-16384spp.npy')) for name in ['primary','remaining']})
    write(O/'reference.json',meta)
    return full, primary, remainder, denom, meta


def analyze_arm(arm, refs, masks, parent_results):
    rf, rp, rr, denom = refs
    folder=O/'primary'/arm
    rows=read(folder/'samples.json')
    assert len(rows)==9
    assert np.array_equal(rgb(folder/rows[0]['image']).view('u4'),rgb(folder/rows[-1]['image']).view('u4'))
    full_rows=read(P/'quality'/arm/'samples.json')
    sums_p=np.zeros_like(rf)
    sums_r=np.zeros_like(rf)
    totals={k:dict(P=0.,R=0.,F=0.,cross=0.,relP=0.,relR=0.,relF=0.,relCross=0.,
                   P2=0.,R2=0.,F2=0.,PR=0.) for k in masks}
    per_seed=[]
    min_remaining=0.
    for row, full_row in zip(rows[:-1],full_rows[:-1]):
        assert row['seed']==full_row['seed']
        primary=rgb(folder/row['image']).reshape(-1).astype('f8')
        full=rgb(P/'quality'/arm/full_row['image']).reshape(-1).astype('f8')
        remaining=full-primary
        min_remaining=min(min_remaining,float(remaining.min()))
        assert np.array_equal(primary+remaining,full)
        sums_p+=primary
        sums_r+=remaining
        ep, er, ef=primary-rp, remaining-rr, full-rf
        assert np.allclose(ep+er,ef,rtol=0,atol=3e-14)
        per_seed.append(dict(seed=row['seed'], primary=metrics(ep,denom), remaining=metrics(er,denom), full=metrics(ef,denom)))
        for name,mask in masks.items():
            t=totals[name]
            p=primary if mask is None else primary[mask]
            r=remaining if mask is None else remaining[mask]
            f=full if mask is None else full[mask]
            a=ep if mask is None else ep[mask]
            z=er if mask is None else er[mask]
            e=ef if mask is None else ef[mask]
            den=denom if mask is None else denom[mask]
            for k,x in [('P',a*a),('R',z*z),('F',e*e),('cross',2*a*z),
                        ('relP',(a/den)**2),('relR',(z/den)**2),('relF',(e/den)**2),
                        ('relCross',2*a*z/(den*den)),('P2',p*p),('R2',r*r),('F2',f*f),('PR',p*r)]:
                t[k]+=float(x.mean())
    n=8
    regions={}
    for name,mask in masks.items():
        t=totals[name]
        mp, mr=sums_p/n, sums_r/n
        variance=dict(primary=(t['P2']-n*mean(mp*mp,mask))/(n-1),
                      remaining=(t['R2']-n*mean(mr*mr,mask))/(n-1),
                      full=(t['F2']-n*mean((mp+mr)**2,mask))/(n-1),
                      covariance=(t['PR']-n*mean(mp*mr,mask))/(n-1))
        mse=dict(primary=t['P']/n,remaining=t['R']/n,twiceErrorCross=t['cross']/n,full=t['F']/n)
        rel_mse=dict(primary=t['relP']/n,remaining=t['relR']/n,twiceErrorCross=t['relCross']/n,full=t['relF']/n)
        for v in (mse,rel_mse):
            v['closureResidual']=v['full']-v['primary']-v['remaining']-v['twiceErrorCross']
            assert abs(v['closureResidual'])<1e-10*max(1.,v['full'])
        variance['closureResidual']=variance['full']-variance['primary']-variance['remaining']-2*variance['covariance']
        assert abs(variance['closureResidual'])<1e-9*max(1.,variance['full'])
        regions[name]=dict(MSE=mse,relativeMSE=rel_mse,variance=variance,
                           primaryMSEFraction=mse['primary']/mse['full'],
                           primaryVarianceFraction=variance['primary']/variance['full'])
    means={component:{k:float(np.mean([r[component][k] for r in per_seed]))
                      for k in ['RMSE','relRMSE','MAPE']} for component in ['primary','remaining','full']}
    for k in ['RMSE','relRMSE','MAPE']:
        assert np.isclose(means['full'][k],parent_results[arm]['means'][k],rtol=1e-12,atol=1e-12)
    ms=parent_results[arm]['frameMs']
    return dict(means=means,perSeed=per_seed,regions=regions,minimumRemainingSample=min_remaining,
                archivedFrameMs=ms,
                perfectPrimaryDiagnostic=dict(
                    definition='Replace each frame primary emission by P_ref, retaining its measured remaining lighting. Hypothetical reference substitution, not a rendered or timed optimization.',
                    meanErrors=means['remaining'],
                    timeErrorAtArchivedFrameCost={k:ms*float(np.mean([r['remaining'][k]**2 for r in per_seed])) for k in ['RMSE','relRMSE','MAPE']}))


def main():
    m=read(O/'manifest.json')
    assert m['status'] in ['captures-complete','complete']
    rf,rp,rr,denom,meta=reference()
    old=read(Path(read(P/'manifest.json')['parent'])/'manifest.json')
    point=np.load(old['reference']).reshape(-1)
    changed=abs(rf-point)>1
    masks=dict(all=None,filter_change_gt1=changed,filter_change_le1=~changed,bright_reference_gt10=rf>10)
    parent=read(P/'results.json')['results']
    methods={}
    for arm in ['epi','pt22','pt23']:
        d.progress('Analyzing primary/remainder errors and covariance: '+arm)
        methods[arm]=analyze_arm(arm,(rf,rp,rr,denom),masks,parent)
    gap={}
    for pt in ['pt22','pt23']:
        x=methods['epi']['regions']['all']['MSE']
        z=methods[pt]['regions']['all']['MSE']
        delta={k:x[k]-z[k] for k in ['primary','remaining','twiceErrorCross','full']}
        gap[pt]=dict(deltaMSE=delta,fractionOfExcessMSE={k:delta[k]/delta['full'] for k in ['primary','remaining','twiceErrorCross']})
    e,t=methods['epi'],methods['pt22']
    conclusions=dict(
        primaryFractionOfExcessMSE=gap['pt22']['fractionOfExcessMSE']['primary'],
        primaryVarianceRatio=e['regions']['all']['variance']['primary']/t['regions']['all']['variance']['primary'],
        initialSampleCountRatio=22/4,
        primaryFractionOfEpiMSE=e['regions']['all']['primaryMSEFraction'],
        primaryFractionOfFilterChangeRegionMSE=e['regions']['filter_change_gt1']['primaryMSEFraction'],
        remainingMseRatio=e['regions']['all']['MSE']['remaining']/t['regions']['all']['MSE']['remaining'],
        remainingTimeMseRatio=e['perfectPrimaryDiagnostic']['timeErrorAtArchivedFrameCost']['RMSE']/t['perfectPrimaryDiagnostic']['timeErrorAtArchivedFrameCost']['RMSE'],
        maxComponentReferenceNoiseFraction=max(meta['noise'][c]['RMSE']/v['means'][c]['RMSE']
            for v in methods.values() for c in ['primary','remaining','full']),
        interpretation='Primary-emission sampling variance accounts for almost all of the observed EPI-versus-PT22 MSE gap. Remaining lighting is slightly worse in RMSE but better in full-reference-relative metrics. Improving primary sampling is the next targeted experiment, not a demonstrated equal-time win.')
    out=dict(reference=meta,methods=methods,gap=gap,conclusions=conclusions,
             masks={k:dict(count=rf.size if v is None else int(v.sum()),fraction=1. if v is None else float(v.mean())) for k,v in masks.items()},
             formulas=dict(error='F=P+R; eF=eP+eR; MSE(F)=MSE(P)+MSE(R)+2 mean(eP*eR).',
                           variance='Per-component sample variance over eight seeds (n-1), then spatial mean; Var(F)=Var(P)+Var(R)+2Cov(P,R).',
                           relative='Component relative errors use the full reference denominator F_ref+epsilon, preserving relative-MSE closure.',
                           remainder='Remaining lighting includes direct and indirect reflected illumination, plus final floating-point resolve residual. No nonnegative clamp is applied.',
                           limitation='Finite-seed mean error is not pure bias; reference noise is estimated from split halves, not subtracted. These are untimed diagnostics using archived frame costs.'))
    write(O/'results.json',out)
    lines=['Gaussian LF primary-emission diagnosis — 14 October 2026','',
           'Native Cornell; calibrated 3D Gaussian; EPI four trees/two rounds/six uniform neighbours; Hybrid; full sampling; primary emission retained outside reservoirs; DI reused. PT22 is the prior matched-frame baseline; PT23 is the adjacent count.', '',
           f"Primary emission accounts for {100*conclusions['primaryFractionOfExcessMSE']:.2f}% of EPI's excess MSE over matched PT22. Its across-seed primary variance is {conclusions['primaryVarianceRatio']:.4f} times PT22, closely matching the 22/4 = 5.5 initial-sample ratio. Primary emission contributes {100*conclusions['primaryFractionOfEpiMSE']:.2f}% of EPI's total MSE and {100*conclusions['primaryFractionOfFilterChangeRegionMSE']:.2f}% of the MSE in the previously identified filter-sensitive subset.", '',
           f"The remaining-lighting MSE is {100*(conclusions['remainingMseRatio']-1):.2f}% higher than PT22 ({100*(conclusions['remainingTimeMseRatio']-1):.2f}% higher when multiplied by archived frame cost). Its relRMSE and MAPE are lower. Thus the severe Gaussian RMSE regression is primarily retained-emission noise; eliminating that noise in both methods would still leave a small RMSE deficit for EPI.", '',
           'Mechanism: each jittered primary ray may hit or miss the bright emitter near its boundary. EPI averages this retained contribution over four initial samples, outside reservoir reuse; PT22 averages 22. Reuse therefore cannot reduce this particular four-sample noise. The variance comparison does not depend on a reference image, while the emitter-only aligned-stream test independently validates the export.', '',
           'All 27 full quality captures and both 8192-SPP full reference halves replay bitwise with the diagnostic instrumentation. EPI and PT primary exports agree bitwise in an independent planar-emitter test with aligned primary-filter RNG. Source runtime is unchanged and private shaders are restored. No new timing claim.', '',
           '| Method | Primary RMSE | Remaining-lighting RMSE | Full RMSE |',
           '|---|---:|---:|---:|']
    for arm,x in methods.items():
        a=x['means'];lines.append(f"| {arm} | {a['primary']['RMSE']:.6f} | {a['remaining']['RMSE']:.6f} | {a['full']['RMSE']:.6f} |")
    lines+=['','| Method | Component | relRMSE | MAPE % |', '|---|---|---:|---:|']
    for arm,x in methods.items():
        for component,a in x['means'].items():
            lines.append(f"| {arm} | {component} | {a['relRMSE']:.6f} | {100*a['MAPE']:.6f} |")
    lines+=['','Metrics average the eight per-frame values. Component relative metrics retain the full-reference denominator. The additive decomposition below uses mean squared error over all frames and physical components.','',
            '| Method | Primary MSE | Remaining MSE | Twice error cross term | Full MSE |',
            '|---|---:|---:|---:|---:|']
    for arm,x in methods.items():
        a=x['regions']['all']['MSE'];lines.append(f"| {arm} | {a['primary']:.8f} | {a['remaining']:.8f} | {a['twiceErrorCross']:.8f} | {a['full']:.8f} |")
    lines+=['','| Method | Primary variance | Remaining variance | Twice covariance | Full variance |',
            '|---|---:|---:|---:|---:|']
    for arm,x in methods.items():
        a=x['regions']['all']['variance'];lines.append(f"| {arm} | {a['primary']:.8f} | {a['remaining']:.8f} | {2*a['covariance']:.8f} | {a['full']:.8f} |")
    lines+=['','| Source of EPI minus PT22 excess MSE | Delta MSE | Share of excess |', '|---|---:|---:|']
    for component in ['primary','remaining','twiceErrorCross']:
        lines.append(f"| {component} | {gap['pt22']['deltaMSE'][component]:.8f} | {100*gap['pt22']['fractionOfExcessMSE'][component]:.3f}% |")
    lines+=['',
            'Regional results and per-seed RMSE/relRMSE/MAPE for every component are in results.json. The masks are unchanged from the preceding saved-image diagnosis.','',
            f"Maximum component-reference RMSE noise is {100*conclusions['maxComponentReferenceNoiseFraction']:.2f}% of the corresponding measured component RMSE, below the 5% threshold. Split-noise estimates:", '', '```json',json.dumps(meta['noise'],indent=2),'```','',
            *out['formulas'].values(),'',
            'Replacing primary emission by the reference is an oracle diagnostic only. It does not establish an achievable equal-time algorithm. Full-illumination physical-subpixel scoring is retained; no luminance conversion or excluded-pixel win is claimed.', '',
            'Recommended next experiment: improve the retained primary-emission estimator with stratified Gaussian filter samples or a separate, cheaper primary-visibility sampling budget, while preserving the measurement filter and reflected-lighting estimator. Validate before applying to both EPI and PT and rematching frame time. Do not increase full path-tree count merely to buy more primary-emission samples. No such optimization is implemented by this diagnostic.', '',
            'The first emitter-only PT validation process was rejected at configuration load because its inherited EPI pool builder conflicted with neighbours=None. That failed process is preserved; only this test configuration was corrected. It produced no quality samples. Controller revisions and runtime hashes are in manifest.json.']
    (O/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    shutil.copy2(Path(__file__),O/Path(__file__).name)
    m.update(status='complete',analyzerSHA256=sha(Path(__file__)),decompositionClosurePassed=True)
    write(O/'manifest.json',m)
    print(json.dumps(dict(gap=gap,means={k:v['means'] for k,v in methods.items()}),indent=2))
    d.progress('Primary-emission diagnosis complete')


if __name__=='__main__':
    main()

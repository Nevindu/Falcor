"""Account for repeated-reuse variance using saved rich probes, without rendering."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_quilt_round3 import OUT, DEST, ARMS, PROBE_SEEDS, read_rounds
from single_view_equal_time import read, write, rgb, sha
from analyze_quilt_donor_correlation import rgb_fields, covariance_matrices, PRIMARY

D=DEST/'analysis/round-feedback'
LUMA=np.array([.299,.587,.114])
LABELS={a:'Spatial-only' if a=='spatial_r10' else a.upper().replace('_','-') for a in ARMS}


def decomposition(x):
    # Seven components: canonical at index 0, six weighted neighbors at 1..6.
    c,_=covariance_matrices(x)
    own=float(c[0,0]);nd=float(np.trace(c[1:,1:]));nc=float(c[1:,1:].sum()-nd)
    cross=float(2*c[0,1:].sum());total=float(c.sum())
    assert np.isclose(total,own+nd+nc+cross)
    return dict(ownVariance=own,neighborDiagonalVariance=nd,neighborCrossCovariance=nc,
        ownNeighborCrossCovariance=cross,totalVariance=total,
        diagonalOnlyVariance=own+nd,allCrossCovariance=nc+cross,covariance=c.tolist())


def moments(values,reference):
    error=values-reference[None]
    variance=float(np.var(values,axis=0,ddof=1).mean())
    mse=float(np.mean(error**2));mean_error_squared=float(np.mean(error.mean(axis=0)**2))
    assert np.isclose(mse,variance*(len(values)-1)/len(values)+mean_error_squared)
    return dict(MSE=mse,sampleVariance=variance,meanImageErrorSquared=mean_error_squared,
        estimatedBiasSquaredPlusReferenceNoise=mse-variance,perSeedMSE=np.mean(error**2,axis=tuple(range(1,error.ndim))).tolist())


def main():
    D.mkdir(exist_ok=True)
    archived=np.load(OUT/'analysis/donor-correlation/cohorts.npz')
    targets=archived['targetID'];masks={k:archived[k] for k in archived.files if k!='targetID'}
    reference=rgb(OUT/'reference.exr').reshape(-1,3)[targets].astype('f8')
    source_summary=read(DEST/'analysis/incoming-correlation/summary.json')
    result={};provenance={}
    for arm in ARMS:
        folder=DEST/'probes'/arm;rows=read(folder/'samples.json');assert [r['seed'] for r in rows]==PROBE_SEEDS
        frames=[];provenance[arm]=[]
        for i,row in enumerate(rows):
            p=folder/f'neighbors-{i:02d}.u32';frames.append(read_rounds(p,row['neighbors']))
            provenance[arm].append(dict(seed=row['seed'],path=str(p),sha256=sha(p)))
        rounds=[]
        for ri in range(3):
            h={k:np.stack([f[ri][0][k] for f in frames]) for k in frames[0][ri][0]}
            d={k:np.stack([f[ri][1][k] for f in frames]) for k in frames[0][ri][1]}
            assert np.array_equal(h['targetID'][0],targets)
            own=rgb_fields(h,'central')*h['centralWeight'][...,None]*h['centralMIS'][...,None]/7
            neighbors=rgb_fields(d,'shifted')*(d['sourceWeight']*d['jacobian']*d['correction']*d['forwardMIS'])[...,None]/7
            parts=np.concatenate([own[:,:,None,:],neighbors],axis=2)
            predicted=parts.sum(axis=2)
            actual=rgb_fields(h,'result')*h['resultWeight'][...,None]
            luminance=parts@LUMA;mass=luminance.sum(axis=2)
            probabilities=np.divide(luminance,mass[...,None],out=np.zeros_like(luminance),where=mass[...,None]>0)
            # If component q_i is selected with probability p_i, final RGB is q_i/p_i.
            second=np.divide(parts**2,probabilities[...,None],out=np.zeros_like(parts),where=probabilities[...,None]>0).sum(axis=2)
            choice_variance=second-predicted**2
            assert choice_variance.min()>-1e-10
            choice_variance=np.maximum(choice_variance,0)
            reconstruction=abs(actual@LUMA-predicted@LUMA)
            assert np.all(reconstruction<5e-5*np.maximum(1,abs(actual@LUMA)))
            cohorts={}
            for name,mask in masks.items():
                rgb_decomp=decomposition(parts[:,mask])
                lum_decomp=decomposition((parts[:,mask]@LUMA)[...,None])
                actual_stats=moments(actual[:,mask],reference[mask])
                actual_lum=moments((actual[:,mask]@LUMA)[...,None],(reference[mask]@LUMA)[:,None])
                positive=mass[:,mask]>0
                prior=source_summary['arms'][arm][ri]['cohorts'][name]
                counts=prior['counts']
                cohort=dict(targetCount=int(mask.sum()),actualRGB=actual_stats,actualLuminance=actual_lum,
                    conditionalRGB=moments(predicted[:,mask],reference[mask]),
                    weightedRGBComponents=rgb_decomp,weightedLuminanceComponents=lum_decomp,
                    expectedRGBResamplingVariance=float(choice_variance[:,mask].mean()),
                    predictedTotalRGBVariance=rgb_decomp['totalVariance']+float(choice_variance[:,mask].mean()),
                    ownSelectionShareMeanPositive=float(probabilities[:,mask,0][positive].mean()),
                    positiveShiftFraction=counts['positiveShiftFraction'],activeSourceFraction=counts['activeSourceFraction'],
                    positiveShiftGivenActive=counts['positiveShiftFraction']/counts['activeSourceFraction'],
                    repeatedActiveSeedPairFraction=counts['duplicateActiveSeedPairs']/counts['activePairs'],
                    duplicateSourceIDPairs=counts['duplicateSourceIDPairs'],
                    incomingBeforeMIS=prior['stages']['shift_before_mis']['luminance']['pooledRho'],
                    incomingAfterMIS=prior['stages']['weighted_donor']['luminance']['pooledRho'])
                if ri==0:
                    fresh=rgb_fields(h,'central')*h['centralWeight'][...,None]
                    cohort['initialRGB']=moments(fresh[:,mask],reference[mask])
                cohorts[name]=cohort
            rounds.append(dict(round=ri+1,cohorts=cohorts,maxLuminanceReconstructionError=float(reconstruction.max())))
        result[arm]=rounds
        print('Accounted for all rounds: '+arm,flush=True)
    quality=read(DEST/'analysis/quality.json');old=read(OUT/'analysis/scores.json')
    one8=read(OUT/'epi8-extension/analysis/quality.json')
    quality_regions={}
    for arm in ARMS:
        current=quality['arms'][arm]['regions'];previous=one8['regions'] if arm=='epi_8' else old['arms'][arm]['regions']
        quality_regions[arm]={name:dict(oneRoundMSE=previous[name]['MSE'],threeRoundMSE=r['MSE'],
            threeRoundRelativeToSpatial=100*(r['MSE']/quality['arms']['spatial_r10']['regions'][name]['MSE']-1)) for name,r in current.items()}
    output=dict(arms=result,seeds=PROBE_SEEDS,qualityRegions=quality_regions,inputs=provenance,
        note='Observational variance accounting on fixed sampled targets. Removing covariance algebraically is not a physically realized independent-neighbor renderer or proof of a causal intervention. RGB choice variance is conditional on saved candidates; finite-seed total-variance estimates need not sum exactly to observed RGB sample variance.',
        errorNote='Per-round probe MSE uses 16 seeds and sampled geometric cohorts. Full-quilt comparisons use saved eight-seed quality captures. Estimated bias squared retains finite-reference noise and may be negative.',
        analyzerSHA256=sha(Path(__file__)))
    spatial=result['spatial_r10'][2]['cohorts'][PRIMARY]['weightedLuminanceComponents']
    angular=result['epi_8'][2]['cohorts'][PRIMARY]['weightedLuminanceComponents']
    output['epi8Round3Accounting']=dict(
        totalLuminanceVarianceRatio=angular['totalVariance']/spatial['totalVariance'],
        sumIndividualVarianceChangePercent=100*(angular['diagonalOnlyVariance']/spatial['diagonalOnlyVariance']-1),
        covarianceShareOfAngularLuminanceVariance=angular['allCrossCovariance']/angular['totalVariance'])
    write(D/'analysis.json',output)
    report(output)


def report(data):
    colors=['#52697b','#269f99','#3181bc','#7f63b0','#cf8354']
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for arm,color in zip(ARMS,colors):
        rows=[r['cohorts'][PRIMARY] for r in data['arms'][arm]]
        for ax,key,title in [(axes[0,0],'incomingBeforeMIS','Incoming-neighbor correlation before MIS'),
                (axes[0,1],'positiveShiftGivenActive','Positive shifted contribution / active source')]:
            ax.plot([1,2,3],[r[key] for r in rows],'o-',color=color,label=LABELS[arm]);ax.set(title=title,xlabel='Round',xticks=[1,2,3])
        axes[1,0].plot([1,2,3],[r['actualRGB']['MSE'] for r in rows],'o-',color=color,label=LABELS[arm])
        axes[1,1].plot([1,2,3],[r['repeatedActiveSeedPairFraction']*100 for r in rows],'o-',color=color,label=LABELS[arm])
    axes[0,0].legend();axes[1,0].set(title='Sampled-target RGB MSE (16 seeds, not whole quilt)',xlabel='Round',xticks=[1,2,3])
    axes[1,1].set(title='Pairs with repeated initial-seed ancestry (%)',xlabel='Round',xticks=[1,2,3])
    fig.savefig(D/'feedback.png',dpi=160);plt.close(fig)
    rowhtml=''
    for arm in ARMS:
        rows=[r['cohorts'][PRIMARY] for r in data['arms'][arm]];last=rows[-1]
        rowhtml+=f'<tr><td>{LABELS[arm]}</td><td>'+ ' → '.join(f'{r["incomingBeforeMIS"]:.3f}' for r in rows)+f'</td><td>{last["positiveShiftGivenActive"]:.2%}</td><td>{last["ownSelectionShareMeanPositive"]:.2%}</td><td>{last["repeatedActiveSeedPairFraction"]:.2%}</td></tr>'
    decomp=''
    for arm in ARMS:
        r=data['arms'][arm][2]['cohorts'][PRIMARY]['weightedLuminanceComponents']
        decomp+=f'<tr><td>{LABELS[arm]}</td>'+''.join(f'<td>{r[k]:.6f}</td>' for k in ['ownVariance','neighborDiagonalVariance','neighborCrossCovariance','ownNeighborCrossCovariance','totalVariance'])+'</tr>'
    spatial=data['qualityRegions']['spatial_r10'];qtable=''
    for arm in ARMS:
        q=data['qualityRegions'][arm]
        qtable+=f'<tr><td>{LABELS[arm]}</td>'+''.join(f'<td>{q[k]["threeRoundRelativeToSpatial"]:+.2f}%</td>' for k in ['full','all65_same_plane','all65_some_other_surface'])+'</tr>'
    page=f'''<!doctype html><meta charset="utf-8"><title>Why angular reuse loses its one-round advantage</title>
<style>body{{font:16px/1.6 system-ui;max-width:1250px;margin:32px auto;padding:0 24px;color:#203342}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{padding:9px;border-bottom:1px solid #ccd6dd;text-align:right}}td:first-child,th:first-child{{text-align:left}}img{{max-width:100%}}h2{{margin-top:36px}}.note{{padding:16px;background:#eef3f6}}</style>
<h1>Repeated quilt reuse: why the ranking changes</h1>
<p>Saved Falcor 9 Lambertian Cornell data, six neighbors per round, one fresh tree per pixel, temporal reuse off. EPI-8 beats spatial R=10 by 10.81% in whole-quilt MSE after one round, but has 21.98% higher MSE after three. This investigation reuses all saved probes and quality captures; no rendering or estimator change was performed.</p>
<p><b>The strongest supported mechanism is correlated reservoir feedback.</b> Round 1 combines largely uncorrelated incoming paths. EPI outputs then share noise across views. Later rounds read those correlated outputs as inputs. Randomizing source addresses does not create fresh independent paths: distinct neighbor pixels can inherit the same earlier path. Spatial disk neighborhoods distribute reuse across more surface locations, giving this particular R=10 policy much less incoming correlation.</p>
<p>Even different selected initial seeds do not guarantee independent estimates: reservoir weights can depend on overlapping earlier candidate histories. Distinct addresses and distinct surviving path identities therefore do not remove all statistical dependence. Neither policy traces fresh initial trees between reuse rounds.</p>
<img src="feedback.png" alt="Incoming correlation, positive shifted contributions, sampled MSE and repeated ancestry across three rounds">
<h2>Transport and canonical weighting do not explain the narrow-EPI reversal</h2>
<table><tr><th>Method</th><th>Incoming ρ, rounds 1 → 2 → 3</th><th>R3 positive shift / active source</th><th>R3 own-path selection share</th><th>R3 repeated initial-seed pair fraction</th></tr>{rowhtml}</table>
<p>These values use the same 2,786 fixed targets where all methods have six available geometric neighbors, across 16 seeds. Own-path shares are conditional on positive total selection mass. In rounds 2 and 3, the own term is the target's previous-round reservoir, not a newly traced tree. EPI-8 retains a higher positive shifted-contribution fraction and a lower own-path share than spatial-only. The positive-contribution statistic requires positive Jacobian and shifted luminance among positive-weight sources; it is not the strict transport-validation pass rate. Zero duplicate source-ID pairs occur in this cohort; repeated seeds arise at different source addresses. Seed equality indicates shared initial ancestry, not necessarily identical complete shifted paths, and RNG aliases remain a theoretical caveat.</p>
<h2>Exact luminance variance accounting in round 3</h2>
<p>The final luminance equals the sum of the own-path contribution and six shifted, weighted neighbor contributions, to the recorded FP32 precision. All components below include the existing MIS and 1/7 normalization. Per-target means are removed across seeds before covariance is pooled. Thus the variance identity explicitly exposes how covariance changes the result:</p>
<p><code>Var(own + sum neighbors) = Var(own) + sum Var(neighbor) + sum neighbor cross-covariances + 2 sum Cov(own, neighbor)</code>.</p>
<table><tr><th>Method</th><th>Own variance</th><th>Neighbor diagonal variance</th><th>Neighbor cross-covariance</th><th>Own/neighbor cross-covariance</th><th>Total luminance variance</th></tr>{decomp}</table>
<p>EPI-8's sum of individual weighted-term variances is {-data['epi8Round3Accounting']['sumIndividualVarianceChangePercent']:.1f}% lower than spatial-only's, yet its final luminance variance is {data['epi8Round3Accounting']['totalLuminanceVarianceRatio']:.2f}× larger. Cross-covariance contributes {data['epi8Round3Accounting']['covarianceShareOfAngularLuminanceVariance']:.1%} of EPI-8's total here. The target's own term is also correlated with its neighbors; excluding that term would miss a substantial part of the effect.</p>
<p class="note">This is an exact accounting of the sampled random variables, not a performance prediction for an implementable “independent neighbors” renderer. Algebraically deleting covariance retains the marginal terms but changes their joint distribution. It does not prove what a new sampling policy would achieve. RGB also has conditional color-resampling variance; the JSON includes its analytic estimate and the corresponding seven-component RGB decomposition.</p>
<h2>Wider angular support has a second tradeoff</h2>
<table><tr><th>Method</th><th>Whole-quilt R3 MSE vs spatial</th><th>All 65 projections hit same plane</th><th>All 65 in bounds, some hit another surface</th></tr>{qtable}</table>
<p>The same-plane error subset contains 22,592 fixed geometry samples; the other-surface subset contains 11,376. These are geometric subsets, not a selected subset of successful shifts. The former requires every angular projection to hit the same plane; it does not require the spatial disk to stay on that plane. Wider angular support reduces repeated ancestry and correlation, but increasingly samples views with different first-hit surfaces or more difficult path shifts. EPI-65 beats spatial-only in the same-plane subset while losing on the full quilt. This points to an additional surface-compatibility tradeoff and contradicts a universal claim that angular reuse cannot win after multiple rounds.</p>
<p>The additional strict diagnostic subset where both all 65 projections and the entire R=10 disk hit the same plane also retains substantially higher angular input correlation after MIS. This rules out occlusion or surface disagreement as a necessary cause of the narrow-support correlation buildup; it does not remove all possible estimator or geometric effects.</p>
<h2>Scope and remaining causal question</h2>
<p>Current evidence supports correlated feedback as the main explanation for narrow Pure EPI's diminishing returns. The regional evidence points to surface compatibility as an additional constraint on wide support. These observations do not isolate a numerical percentage of whole-quilt MSE loss caused by either mechanism. A useful practical test would change the reuse graph while retaining transport and weighting: compare angular→spatial→spatial, spatial→angular→spatial, and all-spatial at six neighbors per round. This also changes neighborhood compatibility, so it would not isolate correlation alone. Deliberately independent source banks offer another diagnostic, but extra independent samples must be accounted for in the budget. These are proposed tests, not measurements in this report.</p>
<p>All three-round transport checks passed with unchanged tolerances; one-round build parity and probe HDR parity passed; per-round bank continuity was verified. The output-luminance reconstruction error is below 10⁻⁶ for the recorded probes. These checks provide no evidence of a round-normalization error, but do not constitute a proof of unbiasedness. Full-quilt error uses the original 4096-spp reference and eight seeds; the original paired confidence intervals remain applicable. Sampled per-round plots use sixteen seeds and must not be substituted for whole-quilt round-2 measurements.</p>
<p><a href="analysis.json">Variance components, sampled errors, cohorts and input hashes</a> · <a href="../report.html">Main benchmark report</a> · <a href="../aligned-noise/index.html">Aligned angular-noise images</a></p>'''
    (D/'index.html').write_text(page,encoding='utf-8');(D/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print('Investigation report: '+str(D/'index.html'),flush=True)


if __name__=='__main__':main()

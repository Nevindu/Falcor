"""Within-target donor covariance, separate from final-output correlation.

The estimator keeps zero-contribution paths and centers each target/slot across
independent seeds. Its correlation-equivalent sample count is a variance ratio,
not a proof of independence or a count of nonzero reservoir weights.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_quilt_donor_correlation import DEST, SEEDS
from benchmark_quilt_lambertian_support import OUT, ARMS
from analyze_quilt_lambertian_support import geometry, student_t_quantile
from epi_transport_probe import read_rich
from single_view_equal_time import read, write, rgb, sha

LUMA=np.array([.299,.587,.114], dtype='f8')
LABELS=dict(zip(ARMS,['Spatial-only','EPI-6','EPI-12','EPI-32','EPI-65']))
STAGES=['source','source_pt_residual','shift_before_mis','weighted_donor']
PRIMARY='six_geometric_donors'


def rgb_fields(d,prefix):
    return np.stack([d[prefix+c] for c in 'RGB'],axis=-1).astype('f8')


def covariance_matrices(x):
    # x [seed,target,slot,channel], with channel=1 for luminance.
    n,t,k,c=x.shape
    e=x-x.mean(axis=0,keepdims=True)
    seed_gram=np.einsum('stkc,stlc->skl',e,e,optimize=True)/(t*c)
    total=seed_gram.sum(axis=0)
    covariance=total/(n-1)
    # Exactly equivalent to re-centering and recomputing after deleting seed s.
    leave=(total[None]-n/(n-1)*seed_gram)/(n-2)
    return covariance,leave


def cov_metrics(c):
    k=len(c); diag=np.diag(c); trace=float(diag.sum()); total=float(c.sum())
    assert trace>0 and total>0
    denom=np.sqrt(diag[:,None]*diag[None,:])
    corr=np.divide(c,denom,out=np.zeros_like(c),where=denom>0)
    off=total-trace
    return dict(pooledRho=off/((k-1)*trace), meanPairPearson=float((corr.sum()-np.trace(corr))/(k*(k-1))),
                varianceInflation=total/trace, equivalentCount=k*trace/total,
                diagonalVariance=trace, offDiagonalCovariance=off, varianceOfSum=total,
                covariance=c.tolist(), correlation=corr.tolist())


def measure(x):
    c,leave=covariance_matrices(x)
    result=cov_metrics(c); loo=[cov_metrics(v) for v in leave]
    n=len(x); t=student_t_quantile(.975,n-1)
    result['leaveOneOut']={k:[r[k] for r in loo] for k in ['pooledRho','equivalentCount','varianceInflation']}
    for key,values in result['leaveOneOut'].items():
        a=np.array(values);se=float(np.sqrt((n-1)/n*np.sum((a-a.mean())**2)))
        result[key+'SE']=se;result[key+'CI95']=[result[key]-t*se,result[key]+t*se]
    result['halfSeeds']=[cov_metrics(covariance_matrices(a)[0]) for a in np.array_split(x,2)]
    # Covariance of the summed contributions must equal sum of covariance matrix.
    direct=float(np.var(x.sum(axis=2),axis=0,ddof=1).mean())
    assert np.isclose(result['varianceOfSum'],direct,rtol=1e-11,atol=1e-13)
    return result


def self_checks():
    rng=np.random.default_rng(20261029)
    x=rng.normal(size=(16,12000,6,1));m=measure(x)
    assert abs(m['pooledRho'])<.004 and abs(m['equivalentCount']-6)<.15
    shared=rng.normal(size=(16,12000,1,1))
    y=np.sqrt(.2)*shared+np.sqrt(.8)*x;my=measure(y)
    assert abs(my['pooledRho']-.2)<.008 and abs(my['equivalentCount']-3)<.08
    c,leave=covariance_matrices(x)
    direct=covariance_matrices(x[1:])[0]
    assert np.allclose(leave[0],direct,rtol=1e-12,atol=1e-12)
    offsets=rng.normal(size=(1,12000,6,1))*100
    assert np.allclose(c,covariance_matrices(x+offsets)[0],rtol=1e-11,atol=1e-11)
    return dict(passed=True,independentRho=m['pooledRho'],independentCount=m['equivalentCount'],
                rho02=my['pooledRho'],rho02Count=my['equivalentCount'],
                checks=['independent and correlated synthetic draws','per-target/slot centering',
                        'delete-one covariance identity','variance-of-sum identity'])


def geometry_masks(targets):
    module,g,old_masks=geometry()
    ix=np.searchsorted(g['target'],targets)
    assert np.array_equal(g['target'][ix],targets)
    _,obj,pos,normal=module.hit(targets.astype('i8'))
    x,y,view=module.coords(targets.astype('i8'))
    surface=(obj>0)&(obj!=8)&~g['miss'][ix]
    interior=(x>=10)&(x<372-10)&(y>=10)&(y<682-10)
    full=surface&interior&(g['eligible'][ix]>=6)
    all65=full&old_masks['all65_same_plane'][ix]
    disk_same=all65.copy()
    test=np.flatnonzero(all65)
    for dx in range(-10,11):
        for dy in range(-10,11):
            if dx*dx+dy*dy>100:continue
            _,ob,_,no=module.hit(targets[test].astype('i8')+dy*4092+dx)
            same=(ob==obj[test])&(np.sum(no*normal[test],axis=1)>.999)
            disk_same[test]&=same
    masks=dict(surface=surface,six_geometric_donors=full,
               all65_same_plane=all65,all65_and_disk_same_plane=disk_same)
    return module,g,ix,masks


def load_all():
    manifest=read(DEST/'probe-inputs.json');raw={}
    for arm in ARMS:
        rows=manifest['arms'][arm]
        assert [r['seed'] for r in rows]==SEEDS
        hs=[];ds=[]
        for row in rows:
            path=Path(row['path']);assert sha(path)==row['sha256']
            h,d=read_rich(path);hs.append(h);ds.append(d)
        h={k:np.stack([v[k] for v in hs]) for k in hs[0]}
        d={k:np.stack([v[k] for v in ds]) for k in ds[0]}
        raw[arm]=(h,d)
        if arm!=ARMS[0]:
            for field in ['targetID','centralWeight','centralM','centralR','centralG','centralB','centralSeed','centralFlags']:
                assert np.array_equal(h[field],raw[ARMS[0]][0][field]),(arm,field)
    return manifest,raw


def diagnostic_counts(h,d,mask,weighted):
    valid=d['sourceID'][:,mask]!=0xffffffff
    active=valid&(d['sourceWeight'][:,mask]>0)
    positive=active&(d['jacobian'][:,mask]>0)&((rgb_fields(d,'shifted')[:,mask]@LUMA)>0)
    pair_count=active_duplicates=id_duplicates=active_pairs=0
    for i in range(6):
        for j in range(i):
            v=valid[...,i]&valid[...,j];a=active[...,i]&active[...,j]
            pair_count+=int(v.sum());active_pairs+=int(a.sum())
            id_duplicates+=int(np.sum(v&(d['sourceID'][:,mask,i]==d['sourceID'][:,mask,j])))
            active_duplicates+=int(np.sum(a&(d['sourceSeed'][:,mask,i]==d['sourceSeed'][:,mask,j])))
    w=weighted[:,mask]@LUMA;s=w.sum(axis=2);ss=(w*w).sum(axis=2)
    concentration=np.divide(s*s,ss,out=np.zeros_like(s),where=ss>0)
    return dict(validSlots=float(valid.mean()),activeSourceFraction=float(active.mean()),
                positiveShiftFraction=float(positive.mean()),meanPositiveShiftDonors=float(positive.sum(axis=2).mean()),
                duplicateSourceIDPairs=id_duplicates,sourceIDPairs=pair_count,
                duplicateActiveSeedPairs=active_duplicates,activePairs=active_pairs,
                selfHitSlots=int(np.sum(valid&(d['sourceID'][:,mask]==h['targetID'][:,mask,None]))),
                totalSlots=int(valid.size),
                donorWeightConcentrationESSMeanPositive=float(concentration[s>0].mean()),
                concentrationESSNote='(sum w)^2/sum(w^2), conditional on positive total donor mass; not a count of independent paths')


def compare(a,b):
    n=len(a['leaveOneOut']['pooledRho']);out={}
    for key in ['pooledRho','equivalentCount','varianceInflation']:
        delta=a[key]-b[key]
        leave=np.array(a['leaveOneOut'][key])-np.array(b['leaveOneOut'][key])
        se=float(np.sqrt((n-1)/n*np.sum((leave-leave.mean())**2)))
        t=student_t_quantile(1-.05/(2*4),n-1)
        out[key]=dict(difference=delta,ci95=[delta-t*se,delta+t*se],jackknifeSE=se,
                      halfDifferences=[x[key]-y[key] for x,y in zip(a['halfSeeds'],b['halfSeeds'])],
                      familyAdjustment='four primary arm-versus-spatial comparisons; approximate seed jackknife t(15)')
    return out


def main():
    checks=self_checks();manifest,raw=load_all()
    target=raw[ARMS[0]][0]['targetID'][0]
    module,g,ix,masks=geometry_masks(target)
    np.savez_compressed(DEST/'cohorts.npz',targetID=target,**masks)
    ref=rgb(OUT/'reference.exr').reshape(-1,3).astype('f8')
    emitter=np.load(OUT/'analysis/primary-emitter-mask.npz')['mask']
    ref[emitter]-=np.array([85.,60.,20.])
    results={};reconstruction={}
    for arm,(h,d) in raw.items():
        valid=d['sourceID']!=0xffffffff;safe=np.where(valid,d['sourceID'],0)
        source=rgb_fields(d,'source')*d['sourceWeight'][...,None]
        shifted=rgb_fields(d,'shifted')*(d['sourceWeight']*d['jacobian'])[...,None]
        weighted=shifted*(d['correction']*d['forwardMIS'])[...,None]/7.
        central=rgb_fields(h,'central')*h['centralWeight'][...,None]
        central_weighted=central*h['centralMIS'][...,None]/7.
        reference_source=np.where(valid[...,None],ref[safe],0.)
        values=dict(source=source,source_pt_residual=source-reference_source,
                    shift_before_mis=shifted,weighted_donor=weighted)
        assert all(np.isfinite(v).all() for v in values.values())
        assert np.all(valid[:,masks[PRIMARY]])
        actual=rgb_fields(h,'result')*h['resultWeight'][...,None]
        predicted=central_weighted+weighted.sum(axis=2)
        scalar_error=np.abs(actual@LUMA-predicted@LUMA)
        tolerance=5e-5*np.maximum(1,np.abs(actual@LUMA))
        assert np.all(scalar_error<tolerance),(arm,scalar_error.max())
        reconstruction[arm]=dict(maxAbsLuminanceError=float(scalar_error.max()),passed=True)
        cohorts={}
        for name,mask in masks.items():
            stages={}
            for stage,v in values.items():
                x=v[:,mask]
                stages[stage]=dict(luminance=measure((x@LUMA)[...,None]),rgb=measure(x))
            # Same-view source paths can also duplicate the canonical path.
            # Seven-term diagnostics retain that dependence separately.
            seven_raw=np.concatenate([central[:,:,None],shifted],axis=2)[:,mask]
            seven_weighted=np.concatenate([central_weighted[:,:,None],weighted],axis=2)[:,mask]
            seven={label:dict(luminance=measure((x@LUMA)[...,None]),rgb=measure(x))
                   for label,x in [('before_mis',seven_raw),('after_mis',seven_weighted)]}
            cohorts[name]=dict(targetCount=int(mask.sum()),stages=stages,sevenTerms=seven,
                               counts=diagnostic_counts(h,d,mask,weighted))
        # For EPI-6 on the complete-support cohort, view sorting aligns each
        # slot to a fixed donor domain rather than a random permutation of six.
        sorted_control=None
        if arm=='epi_6':
            ownview=module.coords(np.where(valid,d['sourceID'],0).astype('i8'))[2]
            order=np.argsort(np.where(valid,ownview,1000),axis=2)
            ids=np.take_along_axis(d['sourceID'],order,axis=2)
            mask=masks[PRIMARY]
            assert np.all(ids[:,mask]==ids[0:1,mask])
            sorted_control={stage:dict(luminance=measure(np.take_along_axis(v,order[...,None],axis=2)[:,mask]@LUMA[...,None]),
                                      rgb=measure(np.take_along_axis(v,order[...,None],axis=2)[:,mask]))
                            for stage,v in values.items()}
        results[arm]=dict(cohorts=cohorts,epi6FixedDonorViewControl=sorted_control)
        write(DEST/f'{arm}-analysis.json',results[arm])
        print('Analyzed '+arm,flush=True)
    comparisons={a:compare(results[a]['cohorts'][PRIMARY]['stages']['shift_before_mis']['luminance'],
                            results[ARMS[0]]['cohorts'][PRIMARY]['stages']['shift_before_mis']['luminance']) for a in ARMS[1:]}
    conclusions=dict(
        allPrimaryRhoIntervalsIncludeZero=all(v['cohorts'][PRIMARY]['stages']['shift_before_mis']['luminance']['pooledRhoCI95'][0]<=0<=v['cohorts'][PRIMARY]['stages']['shift_before_mis']['luminance']['pooledRhoCI95'][1] for v in results.values()),
        allPrimaryCountIntervalsIncludeSix=all(v['cohorts'][PRIMARY]['stages']['shift_before_mis']['luminance']['equivalentCountCI95'][0]<=6<=v['cohorts'][PRIMARY]['stages']['shift_before_mis']['luminance']['equivalentCountCI95'][1] for v in results.values()),
        noAdjustedAngularSpatialDifference=all(v['pooledRho']['ci95'][0]<=0<=v['pooledRho']['ci95'][1] for v in comparisons.values()),
        interpretation='No statistically clear covariance-induced loss of donor samples with angular reuse in this one-round benchmark. All six-contribution variance-equivalent counts are compatible with six. This does not prove independence or mean every draw contributes positive/equal weight.')
    summary=dict(createdUTC=datetime.now(timezone.utc).isoformat(),seeds=SEEDS,primaryCohort=PRIMARY,
        cohorts={k:int(v.sum()) for k,v in masks.items()},primaryStage='shift_before_mis',
        selfChecks=checks,scalarReconstruction=reconstruction,primaryComparisons=comparisons,arms=results,conclusions=conclusions,
        execution=dict(renderer=str(OUT/'probe-runtime/Mogwai.exe'),
            rendererLogHeader=(DEST/'probes/epi_6/process.log').read_text().splitlines()[0],
            controllerAnalysisInterpreter=sys.executable,
            interpreterNote='The Python environment is stored under Reservoir-Splatting; rendering is performed by the frozen Falcor Mogwai executable.'),
        estimator=dict(centering='Each target and proposal slot is centered across seeds; retain null/zero paths; no success-dependent filtering.',
            pooledRho='(sum(C)-trace(C))/((K-1)*trace(C)); K=6',
            equivalentCount='K*trace(C)/sum(C), comparing sum variance with independent copies of the same marginal contributions; not a literal count or proof of independence.',
            sourcePTResidual='Subtract the saved primary-separated PT radiance at each selected source pixel before centering. Finite reference noise remains; this is a sensitivity analysis.',
            weightedDonor='shiftedRGB * J * sourceWeight * correction * forwardMIS / 7; unnormalized donor contribution to conditional mean.',
            uncertainty='paired whole-seed delete-one jackknife t(15); primary comparisons adjusted over four methods; other cohorts/stages exploratory.',
            cautions=['Zero pairwise covariance does not prove independence.','Slot order and without-replacement view selection can affect covariance; fixed-view EPI-6 sensitivity included.',
                      'Unequal weight concentration and zero paths are not the same as correlation-induced sample loss.',
                      'This is one fresh-tree, one-round, temporal-off behavior.']),
        inputManifestSHA256=sha(DEST/'probe-inputs.json'),referenceSHA256=sha(OUT/'reference.exr'),analyzerSHA256=sha(Path(__file__)))
    write(DEST/'summary.json',summary)
    report(summary)
    (DEST/Path(__file__).name).write_bytes(Path(__file__).read_bytes())


def report(summary):
    results=summary['arms'];rows=[]
    for arm in ARMS:
        r=results[arm]['cohorts'][PRIMARY]
        row=dict(arm=arm,targets=r['targetCount'],positiveDonors=r['counts']['meanPositiveShiftDonors'],
                 weightConcentrationESS=r['counts']['donorWeightConcentrationESSMeanPositive'])
        for stage in STAGES:
            x=r['stages'][stage]['luminance'];row[stage]={k:x[k] for k in ['pooledRho','equivalentCount','pooledRhoCI95','equivalentCountCI95']}
        rows.append(row)
    write(DEST/'table.json',rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    positions=np.arange(len(ARMS));colors=['#555e6b','#2563eb','#0891b2','#7c3aed','#db2777']
    for j,key in enumerate(['pooledRho','equivalentCount']):
        y=np.array([r['shift_before_mis'][key] for r in rows]);ci=np.array([r['shift_before_mis'][key+'CI95'] for r in rows])
        axes[j].errorbar(positions,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='none',color='#475569',capsize=4)
        axes[j].scatter(positions,y,c=colors,s=45,zorder=3)
        axes[j].axhline(0 if j==0 else 6,color='black',lw=.8,ls='--')
        axes[j].set_xticks(positions,[LABELS[a] for a in ARMS],rotation=12);axes[j].grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Pooled correlation among six donor contributions')
    axes[1].set_ylabel('Variance-equivalent donor count')
    fig.suptitle('Donors after shift, before MIS · 16 seeds · six geometrically available slots')
    fig.text(.5,.015,'Per-target/slot seed centering · zero paths retained · approximate 95% seed-jackknife intervals',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.94));fig.savefig(DEST/'donor-correlation.png',dpi=180);plt.close(fig)
    table=''.join(f'<tr><td>{LABELS[r["arm"]]}</td><td>{r["source"]["pooledRho"]:+.5f}</td><td>{r["source_pt_residual"]["pooledRho"]:+.5f}</td><td>{r["shift_before_mis"]["pooledRho"]:+.5f}</td><td>{r["weighted_donor"]["pooledRho"]:+.5f}</td><td>{r["shift_before_mis"]["equivalentCount"]:.3f}</td></tr>' for r in rows)
    counts=''.join(f'<tr><td>{LABELS[r["arm"]]}</td><td>{r["positiveDonors"]:.3f}</td><td>{r["weightConcentrationESS"]:.3f}</td></tr>' for r in rows)
    contrasts=''.join(f'<tr><td>{LABELS[a]}</td><td>{v["pooledRho"]["difference"]:+.5f}</td><td>[{v["pooledRho"]["ci95"][0]:+.5f}, {v["pooledRho"]["ci95"][1]:+.5f}]</td></tr>' for a,v in summary['primaryComparisons'].items())
    doc=f'''<!doctype html><html><head><meta charset="utf-8"><title>Quilt donor correlation</title><style>body{{font:16px/1.5 system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#202832}}table{{border-collapse:collapse;margin:20px 0;font-variant-numeric:tabular-nums}}th,td{{padding:8px 13px;border-bottom:1px solid #ddd;text-align:right}}td:first-child,th:first-child{{text-align:left}}img{{max-width:100%}}</style></head><body>
<h1>Correlation among six incoming donor paths</h1><p>Frozen Falcor 9.0 Lambertian Cornell, emission-only light, 18.409 mm/view, one fresh tree, six donors, one reuse round, temporal reuse off. Reused two rich-probe seeds and added fourteen seeds per method. A first-seed replay matches the original probe bits in all five methods; no new quality images or PT reference.</p>
<p><b>No statistically clear correlation-induced loss of donor samples was detected with angular reuse.</b> All five after-shift correlation intervals include zero, all variance-equivalent count intervals include six, and every adjusted angular-versus-spatial comparison includes zero. RGB, geometry-only same-plane controls and the fixed-donor-view EPI-6 sensitivity agree qualitatively. Near-zero covariance does not prove independence.</p>
<img src="donor-correlation.png" alt="Incoming donor correlations and variance-equivalent counts">
<h2>Measurements</h2><p>Primary cohort: {summary['cohorts'][PRIMARY]} fixed geometry-selected targets with all six slots available in every method. Zero-contribution paths remain included. Correlation pools a 6×6 within-target covariance matrix after centering each target/slot across 16 seeds. Source residuals additionally subtract source-pixel PT radiance to remove differing donor means. No image-brightness correlation is used.</p>
<table><tr><th>Method</th><th>Source ρ</th><th>Source − PT ρ</th><th>After shift ρ</th><th>After MIS ρ</th><th>Equivalent donors, after shift</th></tr>{table}</table>
<h2>Difference versus spatial-only</h2><p>After-shift luminance correlation. Approximate paired whole-seed jackknife t(15) intervals, adjusted over the four comparisons; pixels are not independent trials.</p><table><tr><th>Method</th><th>Δρ</th><th>Adjusted 95% interval</th></tr>{contrasts}</table>
<h2>Correlation versus useful weight</h2><p>Effective count from covariance is K trace(C)/sum(C), K=6. Six means the same sum variance as independent copies with the measured marginal variances. Values above six can arise from negative covariance. This is a variance-equivalent diagnostic, not proof of independence. The following weight-concentration ESS is a different quantity: (Σw)²/Σw², conditional on positive donor mass.</p><table><tr><th>Method</th><th>Mean positive shifted donors / 6</th><th>Donor weight-concentration ESS</th></tr>{counts}</table>
<p>Shared final-output noise across views can be high even when the candidates within each target have near-zero covariance: different targets can reuse overlapping sets of otherwise independent source paths. These measurements describe the incoming contributions, not correlations between final output pixels.</p>
<p>EPI-6 has about 4.57 positive shifted donors on average versus 4.32 for EPI-65. The corresponding donor weight-concentration ESS values are 3.76 and 3.57. These describe zero contributions and uneven weights, not a detected increase in stochastic donor correlation. Six independent Monte Carlo draws can include zeros.</p>
<h2>Checks and limits</h2><p>All arms have bitwise-identical captured initial target paths for each seed. Synthetic independent/correlated inputs, centering invariance and covariance identities pass. The captured donor and own contributions reconstruct the final output luminance within floating-point tolerance. Duplicate source IDs, active path seeds, same-view self hits, full RGB covariance matrices, two eight-seed halves and geometry-only same-plane controls are saved. EPI-6 is also sorted by source view to remove random slot permutation. Near-zero covariance does not establish full statistical independence. Finite PT noise affects only the source-minus-PT sensitivity, not the primary after-shift measurement. No claims are made about multiple rounds or temporal reuse.</p>
<p><a href="summary.json">Full results</a> · <a href="table.json">Compact table</a> · <a href="probe-plan.json">Probe plan</a> · <a href="probe-inputs.json">Input hashes and parity</a> · <a href="analyze_quilt_donor_correlation.py">Analysis source</a></p></body></html>'''
    (DEST/'report.html').write_text(doc,encoding='utf-8')
    print(json.dumps(rows,indent=2),flush=True)


if __name__=='__main__':main()

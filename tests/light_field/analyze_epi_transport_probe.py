"""Analyze private rich EPI transport probes without changing the estimator.

Covariances subtract each target/slot's mean across seeds before pooling targets.
They therefore do not confuse different pixels' mean brightness with stochastic
donor correlation. Shared target/neighbor-selection/MIS dependencies remain part
of the measured joint distribution; these diagnostics alone do not assign cause.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

import epi_transport_probe as probe
from single_view_equal_time import read, write, rgb, sha

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'build/lf-quilt-epi-investigation/20261028'
PARENT = ROOT / 'build/lf-quilt-inbounds-benchmark/20261028'
LUMA = np.array([.299, .587, .114], dtype='f8')


def moments(values):
    v = np.asarray(values, dtype='f8').reshape(-1)
    finite = v[np.isfinite(v)]
    result = dict(count=int(len(v)), nonfinite=int(len(v)-len(finite)))
    if len(finite):
        result.update(mean=float(finite.mean()), std=float(finite.std()),
                      quantiles={str(p):float(np.percentile(finite,p)) for p in (0,1,10,50,90,99,100)})
    return result


def fields_rgb(data, prefix):
    return np.stack([data[prefix+c] for c in 'RGB'],axis=-1).astype('f8')


def view(ids):
    x,y = ids % 4092, ids // 4092
    return (5-y//682)*11+x//372


def load_arm(folder, seeds):
    rows=read(folder/'samples.json')
    assert len(rows)==seeds, (folder,len(rows),seeds)
    headers=[]; donors=[]
    for i in range(seeds):
        h,d=probe.read_rich(folder/f'neighbors-{i:02d}.u32')
        headers.append(h);donors.append(d)
    h={k:np.stack([a[k] for a in headers]) for k in headers[0]}
    d={k:np.stack([a[k] for a in donors]) for k in donors[0]}
    assert np.all(h['targetID']==h['targetID'][0])
    valid=d['sourceID'] != 0xffffffff
    source=fields_rgb(d,'source')
    shifted=fields_rgb(d,'shifted')
    central=fields_rgb(h,'central')
    out=fields_rgb(h,'result')*h['resultWeight'][...,None]
    target=shifted@LUMA
    assert np.all(target>=0), 'Negative transport target'
    # Production sanitizes a nonfinite merge weight to zero, then selects using
    # the destination integrand's target. Reconstruct in f64 from captured f32.
    sw=target*d['jacobian']*d['sourceWeight']*d['correction']*d['forwardMIS']
    sw=np.where(valid & np.isfinite(sw),sw,0.)
    ct=central@LUMA
    assert np.all(ct>=0), 'Negative central target'
    cw=ct*h['centralWeight']*h['centralMIS']
    cw=np.where(np.isfinite(cw),cw,0.)
    weights=np.concatenate([cw[...,None],sw],axis=2)
    assert np.all(weights>=0), 'Negative merge weight'
    colors=np.concatenate([central[:,:,None,:],shifted],axis=2)
    targets=np.concatenate([ct[...,None],target],axis=2)
    weight_sum=weights.sum(axis=2)
    normalized=np.divide(colors,targets[...,None],out=np.zeros_like(colors),where=targets[...,None]>0)
    components=normalized*weights[...,None]/7.
    mu=components.sum(axis=2)
    probability=np.divide(weights,weight_sum[...,None],out=np.zeros_like(weights),where=weight_sum[...,None]>0)
    outcome=normalized*weight_sum[...,None,None]/7.
    conditional_variance=(probability[...,None]*(outcome-mu[:,:,None,:])**2).sum(axis=2)
    expected_scalar=weight_sum/7.
    relative_scalar_error=np.abs(out@LUMA-expected_scalar)/np.maximum(1e-8,expected_scalar)
    src_est=source*d['sourceWeight'][...,None]
    raw_shift_est=shifted*(d['jacobian']*d['sourceWeight'])[...,None]
    active=valid & (d['sourceWeight']>0)
    positive=active & (d['jacobian']>0) & (target>0)
    weights2=(weights**2).sum(axis=2)
    ess=np.divide(weight_sum**2,weights2,out=np.zeros_like(weight_sum),where=weights2>0)
    own=view(h['targetID'][0].astype('i8'))
    src_view=view(np.where(valid,d['sourceID'],0).astype('i8'))
    distance=np.abs(src_view-own[None,:,None])
    result=dict(header=h,donors=d,valid=valid,active=active,positive=positive,
                output=out,mu=mu,conditionalVariance=conditional_variance,components=components,
                weights=weights,probability=probability,sourceEstimate=src_est,
                rawShiftEstimate=raw_shift_est,ess=ess,viewDistance=distance,
                scalarReconstructionRelativeError=relative_scalar_error,
                seeds=[r['seed'] for r in rows])
    # Optional first-seed HDR supplies retained primary emission, enabling an
    # error decomposition against the existing PT reference. No image is edited.
    if rows and rows[0].get('image') and (folder/rows[0]['image']).exists():
        full=rgb(folder/rows[0]['image']).reshape(-1,3)
        hdr=full[h['targetID'][0]].astype('f8')
        primary=hdr-out[0]
        tolerance=5e-5*np.maximum(1,np.abs(hdr))
        primary=np.where(np.abs(primary)<tolerance,0,primary)
        result['primary']=primary
    return result


def covariance(x):
    """x is seed,target,donor[,RGB]; pooled within-target covariance only."""
    centered=x-x.mean(axis=0,keepdims=True)
    if x.ndim==4:
        matrix=np.einsum('snkc,snlc->kl',centered,centered)/((x.shape[0]-1)*x.shape[1]*x.shape[3])
    else:
        matrix=np.einsum('snk,snl->kl',centered,centered)/((x.shape[0]-1)*x.shape[1])
    diag=np.diag(matrix)
    denom=np.sqrt(diag[:,None]*diag[None,:])
    corr=np.divide(matrix,denom,out=np.zeros_like(matrix),where=denom>0)
    k=len(diag)
    return dict(covariance=matrix.tolist(),correlation=corr.tolist(),
                sumDiagonalVariance=float(diag.sum()),
                summedOffDiagonalCovariance=float(matrix.sum()-diag.sum()),
                varianceOfSum=float(matrix.sum()),
                offDiagonalShareOfSumVariance=float((matrix.sum()-diag.sum())/matrix.sum()) if matrix.sum()>0 else None,
                meanOffDiagonalCorrelation=float((corr.sum()-np.trace(corr))/(k*(k-1))))


def repeated_pair_rate(values,active):
    same=0;total=0
    for i in range(6):
        for j in range(i):
            mask=active[...,i]&active[...,j]
            same+=int(((values[...,i]==values[...,j])&mask).sum())
            total+=int(mask.sum())
    return dict(equal=int(same),pairs=int(total),fraction=same/total if total else 0.)


def analyze_cohort(a,mask,reference=None):
    h,d=a['header'],a['donors']
    valid=a['valid'][:,mask];active=a['active'][:,mask];positive=a['positive'][:,mask]
    out=a['output'][:,mask];mu=a['mu'][:,mask];cond=a['conditionalVariance'][:,mask]
    residual=out-mu
    residual_centered=residual-residual.mean(0,keepdims=True)
    mean_centered=mu-mu.mean(0,keepdims=True)
    denominator=(len(out)-1)*int(mask.sum())*3
    cross=float(np.sum(residual_centered*mean_centered)/denominator)
    result=dict(targets=int(mask.sum()),seeds=len(out),
        inBoundsFraction=float(valid.mean()),activeSourceFraction=float(active.mean()),
        positiveTransportFraction=float(positive.mean()),
        positiveTransportGivenActive=float(positive.sum()/active.sum()),
        nonPositiveTransportGivenActive=float((active&~positive).sum()/active.sum()),
        donorViews=moments(a['viewDistance'][:,mask][valid]),
        jacobianActive=moments(d['jacobian'][:,mask][active]),
        jacobianPositive=moments(d['jacobian'][:,mask][positive]),
        forwardMISActive=moments(d['forwardMIS'][:,mask][active]),
        reverseHatValid=moments(d['reverseHat'][:,mask][valid]),
        centralMIS=moments(h['centralMIS'][:,mask]),
        effectiveSampleSizePositive=moments(a['ess'][:,mask][a['ess'][:,mask]>0]),
        centralSelectionMassPositive=moments(a['probability'][:,mask,0][a['ess'][:,mask]>0]),
        maximumSelectionMassPositive=moments(a['probability'][:,mask].max(2)[a['ess'][:,mask]>0]),
        repeatedSourceIDs=repeated_pair_rate(d['sourceID'][:,mask],active),
        repeatedSourceSeeds=repeated_pair_rate(d['sourceSeed'][:,mask],active),
        scalarReconstructionRelativeError=moments(a['scalarReconstructionRelativeError'][:,mask]),
        varianceDecomposition=dict(
            outputRGBVariance=float(np.var(out,axis=0,ddof=1).mean()),
            conditionalMeanRGBVariance=float(np.var(mu,axis=0,ddof=1).mean()),
            expectedConditionalResamplingRGBVariance=float(cond.mean()),
            predictedTotalRGBVariance=float(np.var(mu,axis=0,ddof=1).mean()+cond.mean()),
            observedResamplingResidualMSE=float(np.mean(residual**2)),
            observedResamplingResidualRGBVariance=float(np.var(residual,axis=0,ddof=1).mean()),
            empiricalMeanResidualCovariance=cross,
            residualMeanRGB=residual.mean(axis=(0,1)).tolist(),
            identityCheck=float(np.var(out,axis=0,ddof=1).mean()-np.var(mu,axis=0,ddof=1).mean()-np.var(residual,axis=0,ddof=1).mean()-2*cross)))
    covariance_input={'sourceContribution':a['sourceEstimate'][:,mask],
                      'transportBeforeMIS':a['rawShiftEstimate'][:,mask],
                      'weightedDonorContribution':a['components'][:,mask,1:],
                      'allWeightedContributions':a['components'][:,mask]}
    result['withinTargetCovariance']={k:dict(rgb=covariance(v),luminance=covariance(v@LUMA)) for k,v in covariance_input.items()}
    dist=a['viewDistance'][:,mask]
    bins=[(0,0),(1,3),(4,7),(8,15),(16,31),(32,65)]
    by_distance={}
    for low,high in bins:
        m=valid&(dist>=low)&(dist<=high)
        ac=active&m
        po=positive&m
        if not m.any():continue
        by_distance[f'{low}-{high}']=dict(slots=int(m.sum()),active=int(ac.sum()),positive=int(po.sum()),
            positiveGivenActive=float(po.sum()/ac.sum()) if ac.any() else None,
            meanForwardMIS=float(d['forwardMIS'][:,mask][ac].mean()) if ac.any() else None,
            jacobian=moments(d['jacobian'][:,mask][po]))
    result['byViewDistance']=by_distance
    if 'donorSamePlane' in a:
        same=a['donorSamePlane'][:,mask]
        distance=a['donorWorldDistance'][:,mask]
        result['actualDonorGeometry']=dict(samePlaneFraction=float(same[valid].mean()),
            worldDistanceMeters=moments(distance[valid]),
            over1cmFraction=float((distance[valid]>.01).mean()),
            over5cmFraction=float((distance[valid]>.05).mean()))
        for label,match in [('samePlane',same),('differentPlane',~same)]:
            ac=active&match
            po=positive&match
            result['actualDonorGeometry'][label]=dict(activeSlots=int(ac.sum()),positiveSlots=int(po.sum()),
                positiveGivenActive=float(po.sum()/ac.sum()) if ac.any() else None,
                forwardMIS=moments(d['forwardMIS'][:,mask][ac]),
                jacobian=moments(d['jacobian'][:,mask][po]))
    if reference is not None:
        ref=reference[mask]
        sample_mu_mse=((mu-ref[None])**2).mean(axis=(1,2))
        sample_out_mse=((out-ref[None])**2).mean(axis=(1,2))
        sample_cond=cond.mean(axis=(1,2))
        result['errorDecomposition']=dict(
            outputMSE=float(sample_out_mse.mean()),conditionalMeanMSE=float(sample_mu_mse.mean()),
            conditionalResamplingVariance=float(sample_cond.mean()),
            expectedMSE=float((sample_mu_mse+sample_cond).mean()),
            estimatedSquaredBias=float(np.mean((mu.mean(0)-ref)**2)-np.var(mu,axis=0,ddof=1).mean()/len(mu)),
            perSeedOutputMSE=sample_out_mse.tolist(),perSeedConditionalMeanMSE=sample_mu_mse.tolist(),
            perSeedConditionalResamplingVariance=sample_cond.tolist(),
            perSeedExpectedMSE=(sample_mu_mse+sample_cond).tolist(),
            biasNote='Finite-seed squared-bias estimate can be negative; reference noise is not subtracted. Not evidence of unbiasedness.')
    return result


def compare(arms,cohort_names):
    output={}
    rng=np.random.default_rng(20261028)
    for numerator,denominator in [('all','spatial'),('near6','spatial'),('near6','all')]:
        if numerator not in arms or denominator not in arms:continue
        rows={}
        for cohort in cohort_names:
            a=arms[numerator][cohort];b=arms[denominator][cohort]
            va=a['varianceDecomposition'];vb=b['varianceDecomposition']
            entry=dict(varianceRatios={k:va[k]/vb[k] if vb[k]!=0 else None for k in
                       ('outputRGBVariance','conditionalMeanRGBVariance','expectedConditionalResamplingRGBVariance','predictedTotalRGBVariance')})
            if 'errorDecomposition' in a and 'errorDecomposition' in b:
                ea,eb=a['errorDecomposition'],b['errorDecomposition']
                x=np.array(ea['perSeedExpectedMSE']);y=np.array(eb['perSeedExpectedMSE'])
                ix=rng.integers(0,len(x),size=(20000,len(x)))
                entry['expectedMSERatio']=float(x.mean()/y.mean())
                entry['pairedCI95']=np.percentile(x[ix].mean(1)/y[ix].mean(1),[2.5,97.5]).tolist()
                entry['expectedMSEDifference']=float(x.mean()-y.mean())
                entry['conditionalMeanMSEDifference']=ea['conditionalMeanMSE']-eb['conditionalMeanMSE']
                entry['resamplingVarianceDifference']=ea['conditionalResamplingVariance']-eb['conditionalResamplingVariance']
                entry['outputMSERatio']=ea['outputMSE']/eb['outputMSE']
            rows[cohort]=entry
        output[numerator+'/'+denominator]=rows
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--seeds',type=int,default=16)
    p.add_argument('--arms',nargs='+',default=['spatial','all','near6'])
    args=p.parse_args()
    geometry=np.load(PARENT/'eligible-views.npz')
    results={};raw={};primary=None;target=None
    for arm in args.arms:
        print('Loading '+arm,flush=True)
        a=load_arm(args.root/'transport-probes'/arm,args.seeds)
        if target is None:
            target=a['header']['targetID'][0]
        else:assert np.array_equal(target,a['header']['targetID'][0])
        if 'primary' in a:
            if primary is None:primary=a['primary']
            else:assert np.allclose(primary,a['primary'],rtol=5e-5,atol=5e-5), 'Primary emission differs across probe arms'
        raw[arm]=a
    indices=np.searchsorted(geometry['target'],target)
    assert np.array_equal(geometry['target'][indices],target)
    eligible=geometry['eligible'][indices]
    cohorts={'all':np.ones(len(target),dtype=bool),'eligible65':eligible==65}
    visibility_path=PARENT/'investigation-existing/eligible65-visibility.npz'
    visibility_info=None
    if visibility_path.exists():
        visibility=np.load(visibility_path)
        same_plane_count=np.full(len(geometry['target']),-1,dtype='i8')
        same_plane_count[visibility['sampleIndex']]=visibility['samePlaneOtherCount']
        local_count=same_plane_count[indices]
        assert np.all(local_count[eligible==65]>=0), 'Visibility classification does not cover all eligible65 probe targets'
        cohorts['eligible65_allSamePlane']=(eligible==65)&(local_count==65)
        cohorts['eligible65_partialSamePlane']=(eligible==65)&(local_count>=0)&(local_count<65)
        visibility_info=dict(source=str(visibility_path),sha256=sha(visibility_path),
            allSamePlaneTargets=int(cohorts['eligible65_allSamePlane'].sum()),
            partialSamePlaneTargets=int(cohorts['eligible65_partialSamePlane'].sum()),
            definition='Actual rounded EPI donor primary rays hit the same object and normal dot product >.999, for all 65 other views versus a subset. CPU Cornell primitives validated against GPU target depths (0 hit/miss discrepancies, max depth error9.35um). This is not continuous-point visibility or a transport gate.')
    geometry_source=PARENT/'investigation-existing/analyze.py'
    if geometry_source.exists():
        spec=importlib.util.spec_from_file_location('_epi_cornell_geometry',geometry_source)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _,target_obj,target_pos,target_norm=module.hit(target.astype('i8'))
        for arm,a in raw.items():
            same=[];distance=[]
            for seed in range(args.seeds):
                safe=np.where(a['valid'][seed],a['donors']['sourceID'][seed],0).astype('i8')
                _,obj,pos,norm=module.hit(safe.reshape(-1))
                obj=obj.reshape(len(target),6);pos=pos.reshape(len(target),6,3);norm=norm.reshape(len(target),6,3)
                same.append((obj==target_obj[:,None])&(np.sum(norm*target_norm[:,None,:],axis=2)>.999))
                distance.append(np.linalg.norm(pos-target_pos[:,None,:],axis=2))
            a['donorSamePlane']=np.stack(same)
            a['donorWorldDistance']=np.stack(distance)
    ref=None
    if primary is not None:
        ref=rgb(PARENT/'reference.exr').reshape(-1,3)[target].astype('f8')-primary
    seed_list=raw[args.arms[0]]['seeds']
    for arm,a in raw.items():
        assert a['seeds']==seed_list
        print('Analyzing '+arm,flush=True)
        results[arm]={name:analyze_cohort(a,mask,ref) for name,mask in cohorts.items()}
    summary=dict(arms=results,comparisons=compare(results,list(cohorts)),
        primaryReferenceAvailable=ref is not None,targetStride=probe.STRIDE,sampledTargets=len(target),
        eligible65Targets=int(cohorts['eligible65'].sum()),seeds=seed_list,
        visibilityClassification=visibility_info,
        analysisSHA256=sha(Path(__file__)),probeGeneratorSHA256=sha(Path(probe.__file__)),
        interpretationLimits=[
            'Covariance is centered separately at each pixel and donor slot across seeds, then pooled; slot order is the sampler order.',
            'Spatial reuse may repeat IDs; Pure EPI does not. Equal seeds are measured, but unequal seeds alone do not prove stochastic independence.',
            'MIS and reverse compensation couple candidate weights through the common central path; weighted covariance is not raw RNG correlation.',
            'Forward success and J distributions quantify transport behavior, not transport correctness.',
            'The conditional-resampling decomposition describes the existing estimator and does not establish unbiasedness.',
            'Distance cohorts are observational; near6 versus all is the controlled distance ablation.'])
    write(args.root/'probe-analysis.json',summary)
    print(json.dumps(summary['comparisons'],indent=2),flush=True)
    print('Saved '+str(args.root/'probe-analysis.json'),flush=True)


if __name__=='__main__':main()

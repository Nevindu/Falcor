"""Read-only renderer analysis of saved 69.696 mm Cornell captures.

Writes only post-analysis artifacts; never launches a renderer or changes shaders.
"""
import json
from pathlib import Path
import shutil
import numpy as np
import OpenEXR
import compare_reverse_epi as replay
import validate_reverse_epi as v

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / 'build/lf-baseline-ablation/20261021-69p696mm'
BASE = CAMPAIGN / '69p696mm'
OUT = CAMPAIGN / 'neighbor-analysis'
INVALID = np.uint32(0xffffffff)


def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x, indent=2, allow_nan=False)+'\n', encoding='utf-8')
def rgb(p):
    with OpenEXR.File(str(p)) as f:
        c=f.channels();a=c.get('RGB', c.get('RGBA'))
        return a.pixels[...,:3].copy() if a is not None else np.stack([c[k].pixels for k in 'RGB'], -1)
def stats(x):
    x=np.asarray(x, dtype='f8');x=x[np.isfinite(x)]
    return dict(count=int(x.size), mean=float(x.mean()) if x.size else None,
        median=float(np.median(x)) if x.size else None,
        p90=float(np.quantile(x,.9)) if x.size else None,
        p95=float(np.quantile(x,.95)) if x.size else None,
        p99=float(np.quantile(x,.99)) if x.size else None,
        max=float(x.max()) if x.size else None)


def selections():
    output={};packets={};plot={}
    target_ids=None
    for arm in ['epi','disk']:
        folder=BASE/f'diagnostics/{arm}-r2'
        z=[dict(np.load(folder/f'compact-{i:02d}.npz')) for i in range(4)]
        ids=z[0]['targetIDs'];n=len(ids)
        if target_ids is None:target_ids=ids
        else:assert np.array_equal(target_ids,ids)
        for a in z:assert np.array_equal(a['targetIDs'],ids)
        targets=np.stack([a['targetGeometry'] for a in z])
        assert np.array_equal(targets, np.broadcast_to(targets[:1],targets.shape))
        selected=np.stack([a['selected'] for a in z])
        sources=np.stack([a['sourceGeometry'] for a in z])
        dv=np.stack([a['viewDelta'] for a in z]).astype('f8')
        # Signed panel-pixel offsets; ensure invalid UINT IDs never underflow.
        sx=(selected.astype('i8')%4320)/3
        sy=selected.astype('i8')//4320
        dx=sx-(ids%4320)[None,None,:,None]/3
        dy=sy-(ids//4320)[None,None,:,None]
        residual=np.stack([a['epiResidual'] for a in z])
        valid=selected!=INVALID
        th=np.linalg.norm(targets[...,3:],axis=-1)>0
        sh=np.linalg.norm(sources[...,3:],axis=-1)>0
        hit=valid&th[:,None,:,None]&sh
        hit_target=valid&th[:,None,:,None]
        normal=np.sum(targets[:,None,:,None,3:]*sources[...,3:],axis=-1)
        dist=np.linalg.norm(targets[:,None,:,None,:3]-sources[...,:3],axis=-1).astype('f8')
        cam=np.array([0,.2800000011920929,1.2000000476837158])
        td=np.linalg.norm(targets[...,:3]-cam,axis=-1)
        sd=np.linalg.norm(sources[...,:3]-cam,axis=-1)
        gate=hit&(normal>=.5)&(abs(sd-td[:,None,:,None])<.1*td[:,None,:,None])
        radius=np.hypot(dx,dy)
        repeated=(selected[:,1,:,:,None]==selected[:,0,:,None,:])&valid[:,1,:,:,None]&valid[:,0,:,None,:]
        shared=np.any(repeated,axis=-1).sum(-1)
        rows=[]
        for ri in range(2):
            masks={'allAccepted':valid[:,ri], 'targetSurface':hit_target[:,ri], 'bothSurfaces':hit[:,ri], 'passesDiskGate':gate[:,ri]}
            rr={'round':ri+1, 'groups':{}}
            for label,mask in masks.items():
                rr['groups'][label]={
                    'absDxPixels':stats(abs(dx[:,ri][mask])), 'absDyPixels':stats(abs(dy[:,ri][mask])),
                    'panelRadiusPixels':stats(radius[:,ri][mask]),
                    'absViewDelta':stats(abs(dv[:,ri][mask])),
                    'absEPIResidualPixels':stats(abs(residual[:,ri][mask])),
                    'fractionResidualOver8':float(np.mean(abs(residual[:,ri][mask])>8)),
                    'fractionOutsidePanelRadius8':float(np.mean(radius[:,ri][mask]>8))}
            hh=hit[:,ri];gg=gate[:,ri];vt=hit_target[:,ri];vv=valid[:,ri]
            rr.update(surfaceDistanceMm=stats(1000*dist[:,ri][hh]),
                fractionBothHitsAmongHitTargets=float(hh.sum()/vt.sum()),
                fractionNormalBelowHalfAmongBothHits=float(np.mean(normal[:,ri][hh]<.5)),
                fractionDistanceOver1cmAmongBothHits=float(np.mean(dist[:,ri][hh]>.01)),
                fractionDistanceOver5cmAmongBothHits=float(np.mean(dist[:,ri][hh]>.05)),
                fractionWouldFailDiskGateAmongHitTargets=float(1-gg.sum()/vt.sum()),
                selectedPerSurfaceTarget=float(vt.sum()/th.sum()),
                wouldRetainAfterDiskGatePerSurfaceTarget=float(gg.sum()/th.sum()),
                sameChannelFraction=float(np.mean((selected[:,ri]%3)[vv]==np.broadcast_to((ids%3)[None,:,None],vv.shape)[vv])),
                sameRowFraction=float(np.mean(dy[:,ri][vv]==0)),
                horizontalRMS=float(np.sqrt(np.mean(dx[:,ri][hh]**2))),
                verticalRMS=float(np.sqrt(np.mean(dy[:,ri][hh]**2))))
            rows.append(rr)
        round2_valid=valid[:,1];round2_hit=hit[:,1]
        covariates={
            'target_hit':th[0],
            'any_gate_fail':np.any(hit_target[:,1]&~gate[:,1],axis=(0,2)),
            'all_selected_pass_gate':th[0]&~np.any(hit_target[:,1]&~gate[:,1],axis=(0,2)),
            'any_residual_over_16':np.any(hit_target[:,1]&(abs(residual[:,1])>16),axis=(0,2)),
            'repeated_any_seed':np.any(shared>0,axis=0),
            'surface_distance_mean':np.sum(np.where(round2_hit,dist[:,1],0),axis=(0,2))/np.maximum(1,round2_hit.sum(axis=(0,2)))}
        output[arm]=dict(rounds=rows,
            sharedIDsAcrossRounds=stats(shared),
            repeatedRoundTwoSlotFraction=float(shared.sum()/round2_valid.sum()),
            targetFractionAnyRepeatedID=float(np.mean(shared>0)),
            geometryUnchangedAcrossSeeds=True)
        packets[arm]=dict(ids=ids,selected=selected,valid=valid,hit=hit,geometry=targets[0],
            covariates=covariates,dx=dx,dy=dy,dv=dv,residual=residual,gate=gate)
        for name,a in [('dx',dx[:,1]),('dy',dy[:,1]),('dv',dv[:,1]),('residual',residual[:,1]),('distance_mm',1000*dist[:,1])]:
            plot[arm+'_'+name]=a[round2_hit].astype('f4')
        print('Selected-pair geometry',arm,flush=True)
    # Compare methods on the same seed/target, excluding invalid IDs.
    a=packets['epi']['selected'];c=packets['disk']['selected']
    overlap=np.sum(np.any((a[:,:,:,:,None]==c[:,:,:,None,:])&(a[:,:,:,:,None]!=INVALID)&(c[:,:,:,None,:]!=INVALID),axis=-1),axis=-1)
    output['crossMethodOverlap']=dict(commonIDsPerRound=stats(overlap),identicalSixFraction=float(np.mean(overlap==6)))
    np.savez_compressed(OUT/'plot-data.npz',**plot)
    return output,packets


def pools(packets):
    cache=OUT/'pool-replay.json'
    if cache.exists():return read(cache)
    folder=BASE/'diagnostics/epi-r2';records=read(folder/'samples.json')
    guides=np.fromfile(folder/'neighbors-00.u32.epi-guide.f32','<f4').reshape(-1,4)
    profile=read(CAMPAIGN/'profiles/69p696mm.json')
    display=v.Display(1440,2560,profile['optics'])
    ids=packets['epi']['ids'];selected=packets['epi']['selected']
    counts=[];cut={str(t):[] for t in [2,4,8,16]};overlap_expected=[];retained=[]
    exact=0;counter=0;offered=np.full((len(ids),48),INVALID,'u4')
    for i,(target,guide) in enumerate(zip(ids,guides)):
        pool=replay.current_pool(display,int(target),guide)
        offered[i,:len(pool)]=pool;counts.append(len(pool));overlap_expected.append(36/len(pool))
        for si,record in enumerate(records):
            expected=replay.uniform_ids(pool,record['seed'],int(target),rounds=2)[:2]
            exact+=int(np.array_equal(expected,selected[si,:,i]));counter+=1
            assert np.array_equal(expected,selected[si,:,i]), ('CPU current pool/RNG replay mismatch',i,si)
        r2=replay.score_ids(display,guide,pool,v.Settings())
        for threshold in cut:cut[threshold].append(int(np.sum(r2<=float(threshold)**2)))
        disk=packets['disk']['selected'][:,:,i]
        mask=disk!=INVALID
        retained.extend(np.isin(disk[mask],pool))
        if i%2048==0:print('CPU exact pool/RNG replay',i,len(ids),flush=True)
    np.save(OUT/'current-pools.npy',offered)
    result=dict(exactTargetSeedReplays=exact,targetSeedReplays=counter,roundsPerReplay=2,
        candidateCounts=stats(counts),expectedSharedBetweenIndependentSixDraws=stats(overlap_expected),
        diskSelectedInsideCurrentEPIPoolFraction=float(np.mean(retained)),
        radialEPICutoffPixels={k:dict(eligibleCandidates=stats(vals),underSixFraction=float(np.mean(np.array(vals)<6))) for k,vals in cut.items()})
    write(cache,result)
    return result


def image_errors(packets):
    cache=OUT/'image-analysis.json'
    if cache.exists():return read(cache)
    ref=np.load(CAMPAIGN/'references/69p696mm/reference.npy')
    ids=packets['epi']['ids'];n=len(ids);eps=.01*ref.mean();rf=ref.reshape(-1)
    sampled={};perchannel={};full={}
    # Sample all eight quality realizations at the same target IDs.
    for arm in ['epi','disk']:
        folder=BASE/'quality'/arm;records=read(folder/'samples.json')[:8]
        errors=[];channels=[];allmeans=[]
        for i,row in enumerate(records):
            im=rgb(folder/row['image']).astype('f8');err=im-ref
            errors.append(err.reshape(-1)[ids])
            channels.append(np.mean(err*err,axis=(0,1)))
            allmeans.append(float(np.mean(err*err)))
        sampled[arm]=np.asarray(errors);perchannel[arm]=np.mean(channels,axis=0).tolist();full[arm]=float(np.mean(allmeans))
        print('Eight-seed image analysis',arm,flush=True)
    th=packets['epi']['covariates']['target_hit']
    masks={'all_sampled':np.ones(n,bool),'surface':th,'miss':~th}
    for label in ['any_gate_fail','all_selected_pass_gate','any_residual_over_16','repeated_any_seed']:
        masks['epi_'+label]=packets['epi']['covariates'][label]
    geom=packets['epi']['geometry'];norm=geom[:,3:]
    for label,axis,sgn in [('back',2,1),('floor',1,1),('ceiling_light',1,-1),('left',0,1),('right',0,-1)]:
        masks[label]=th&(norm[:,axis]*sgn>.9999)
    masks['nonaxis_normals']=th&~np.any(abs(norm)>.9999,axis=1)
    mse={a:np.mean(e*e,axis=0) for a,e in sampled.items()};totalgap=np.sum(mse['epi']-mse['disk'])
    groups={}
    for label,mask in masks.items():
        if not mask.any():continue
        groups[label]=dict(targets=int(mask.sum()),fraction=float(mask.mean()),
            epiRMSE=float(np.sqrt(mse['epi'][mask].mean())),diskRMSE=float(np.sqrt(mse['disk'][mask].mean())),
            epiOverDiskMSERatio=float(mse['epi'][mask].mean()/mse['disk'][mask].mean()) if mse['disk'][mask].mean()>0 else None,
            shareOfSampledMSEGap=float(np.sum(mse['epi'][mask]-mse['disk'][mask])/totalgap),
            epiMSEShare=float(mse['epi'][mask].sum()/mse['epi'].sum()))
    # Across-seed decomposition, using population variance + squared sample mean.
    # Squared sample mean is NOT an unbiased squared-bias estimate with eight seeds.
    moments={}
    for arm,e in sampled.items():
        moments[arm]=dict(sampledMSE=float(np.mean(e*e)),meanAcrossSeedPopulationVariance=float(np.mean(e.var(axis=0))),
            meanSquaredAcrossSeedMeanError=float(np.mean(e.mean(axis=0)**2)))
    result=dict(fullImageMeanSquaredError=full,channelMSE=perchannel,sampledGroups=groups,acrossSeedMoments=moments,
        caveat='Conditional masks are descriptive and overlap; the sample is a regular spatial subset. They do not causally isolate a selector change. The sample-mean term includes finite-seed noise and is not proof of bias.')
    write(cache,result)
    np.savez_compressed(OUT/'sampled-errors.npz',epi=sampled['epi'],disk=sampled['disk'],ids=ids)
    return result


def noise_correlation(packets):
    cache=OUT/'noise-proxy.json'
    if cache.exists():return read(cache)
    results={}
    # Evaluate seed-zero neighbour IDs against four independent image realizations.
    # These are unshifted owning-channel source estimates, not shifted candidate
    # contributions/MIS weights, so this is a diagnostic proxy only.
    for arm in ['epi','disk']:
        ids=packets[arm]['ids'];geom=packets[arm]['geometry'];th=np.linalg.norm(geom[:,3:],axis=-1)>0
        selected=packets[arm]['selected'][0,1];valid=(selected!=INVALID)&th[:,None]
        seeds=[r['seed'] for r in read(BASE/f'diagnostics/{arm}-r1/samples.json')]
        stages={}
        for stage in ['initial','after_round_one']:
            folder=BASE/('diagnostics/epi-r0' if stage=='initial' else f'diagnostics/{arm}-r1')
            records=read(folder/'samples.json');assert [r['seed'] for r in records]==seeds
            values=[];central=[]
            for row in records:
                im=rgb(folder/row['image']).reshape(-1)
                values.append(im[np.where(valid,selected,0)].astype('f8'));central.append(im[ids].astype('f8'))
            x=np.stack(values);xc=x-x.mean(0);central=np.stack(central);cc=central-central.mean(0)
            vars=np.sum(xc*xc,axis=0)/3
            covsum=varsum=0.;pairs=0;same_cov=same_var=0.;same_pairs=0
            for i in range(6):
                for j in range(i+1,6):
                    keep=valid[:,i]&valid[:,j]
                    cov=np.sum(xc[:,:,i]*xc[:,:,j],axis=0)/3
                    denom=np.sqrt(vars[:,i]*vars[:,j])
                    covsum+=cov[keep].sum();varsum+=denom[keep].sum();pairs+=int(keep.sum())
                    same=keep&(selected[:,i]%3==selected[:,j]%3)
                    same_cov+=cov[same].sum();same_var+=denom[same].sum();same_pairs+=int(same.sum())
            stages[stage]=dict(pairCount=pairs,aggregateCovarianceOverGeometricVariance=float(covsum/varsum),
                sameChannelPairCount=same_pairs,sameChannelAggregateCorrelation=float(same_cov/same_var))
        results[arm]=stages
        print('Source-estimate noise proxy',arm,flush=True)
    results['caveat']='Four image realizations; fixed seed-zero round-two source IDs. Unshifted owning-channel scalar estimates; this does not measure ancestry or shifted-candidate/MIS covariance. Aggregate correlation is ratio of summed sample covariances to summed geometric-mean sample variances, not mean individual correlation.'
    write(cache,results)
    return results


def supplemental(packets):
    errors=np.load(OUT/'sampled-errors.npz');hit=packets['epi']['covariates']['target_hit']
    fail=packets['epi']['covariates']['any_gate_fail'];clean=hit&~fail
    groups={}
    for label,mask in [('any_disk_gate_failure',fail),('all_selected_pass_gate',clean)]:
        groups[label]={}
        for split,sl in [('diagnostic_seeds',slice(0,4)),('held_out_seeds',slice(4,8)),('all_eight',slice(0,8))]:
            a=np.mean(errors['epi'][sl,mask]**2,axis=1);b=np.mean(errors['disk'][sl,mask]**2,axis=1)
            idx=np.random.default_rng(81744).integers(0,len(a),(20000,len(a)))
            groups[label][split]=dict(targets=int(mask.sum()),epiMeanMSE=float(a.mean()),diskMeanMSE=float(b.mean()),
                epiOverDiskMSERatio=float(a.mean()/b.mean()),
                pairedSeedMSE95=np.quantile(a[idx].mean(1)/b[idx].mean(1),[.025,.975]).tolist())
    historical={}
    prior=ROOT/'build/lf-baseline-ablation/20261021-continuous'
    for label,base in [('full',prior/'full'),('half',prior/'half'),('quarter',prior/'quarter'),
                       ('69p696mm',BASE),('near-zero',prior/'near-zero')]:
        historical[label]={}
        for arm in ['epi','disk']:
            res=[];dist=[]
            for si in range(4):
                z=np.load(base/f'diagnostics/{arm}-r2/compact-{si:02d}.npz')
                target=z['targetGeometry'];src=z['sourceGeometry'][1];ids=z['selected'][1]
                good=(ids!=INVALID)&(np.linalg.norm(target[:,3:],axis=-1)>0)[:,None]&(np.linalg.norm(src[...,3:],axis=-1)>0)
                res.append(abs(z['epiResidual'][1][good]));dist.append(np.linalg.norm(src[...,:3]-target[:,None,:3],axis=-1)[good]*1000)
            historical[label][arm]=dict(absEPIResidualPixels=stats(np.concatenate(res)),surfaceDistanceMm=stats(np.concatenate(dist)))
    result=dict(conditionalErrorHeldOut=groups,historicalSurfacePairs=historical,
        caveat='Geometry masks use the first four seeds. Held-out error uses the other four quality seeds at the same regularly sampled targets. This is observational, not a rerender with gating.')
    write(OUT/'supplemental.json',result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    geometry,packets=selections();write(OUT/'selection-analysis.json',geometry)
    result=dict(scope='Saved captures only. No renderer runs or renderer changes.',geometry=geometry,
        pool=pools(packets),imageErrors=image_errors(packets),noiseProxy=noise_correlation(packets))
    result['supplemental']=supplemental(packets)
    write(OUT/'results.json',result)
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    print('Saved analysis',OUT,flush=True)


if __name__=='__main__':main()

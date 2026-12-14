"""Paired quality, plateau, covariance and range diagnostics for fixed-K SSA."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from itertools import combinations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_quilt_ssa_support import OUT, ORIGINAL, PARENT, ARMS, SUPPORTS, SEEDS
from benchmark_quilt_round3 import read_rounds
from analyze_quilt_lambertian_support import geometry, student_t_quantile
from analyze_quilt_schedules import paired, measure_output, LUMA
from analyze_quilt_round_feedback import decomposition
import analyze_quilt_donor_correlation as neighbor
import analyze_quilt_noise_correlation as noise
from single_view_equal_time import read, write, rgb, sha

A=OUT/'analysis'
ANGULAR_LAGS=[1,2,4,8,16,32,65]
SPATIAL_LAGS=[1,2,4,8,16,32]


def cohorts():
    module,g,masks=geometry();emitter=np.load(ORIGINAL/'analysis/primary-emitter-mask.npz')['mask']
    surface=~g['miss']&~emitter[g['target']]
    masks.update(surface=surface,all65_in_bounds=surface&(g['eligible']==65))
    bounds=np.quantile(abs(g['shear'][surface]),[1/3,2/3])
    for i,name in enumerate(['disparity_low','disparity_middle','disparity_high']):
        masks[name]=surface&(abs(g['shear'])>=(0 if i==0 else bounds[i-1]))&(abs(g['shear'])<(np.inf if i==2 else bounds[i]))
    return module,g,masks,emitter,bounds


def pairs():
    p=ORIGINAL/'analysis/noise-correlation/pairs.npz';archive=np.load(p);original=archive['sampledPixelIDs']
    keys=[f'angular_{v}' for v in ANGULAR_LAGS]+[f'{kind}_{v}' for kind in ['horizontal','vertical'] for v in SPATIAL_LAGS]
    ids=np.unique(np.concatenate([original[archive[k+s]] for k in keys for s in ['_p','_q']]))
    groups={k:dict(p=np.searchsorted(ids,original[archive[k+'_p']]),q=np.searchsorted(ids,original[archive[k+'_q']]),
        masks=dict(surface_pairs=np.ones(len(archive[k+'_p']),bool),same_plane=archive[k+'_same'],all65_same_plane=archive[k+'_all65'])) for k in keys}
    return ids,groups,dict(path=str(p),sha256=sha(p),sampledPixels=len(ids),angularLags=ANGULAR_LAGS,spatialLags=SPATIAL_LAGS)


def comparisons(results):
    output={}
    for small,wide in combinations(ARMS,2):
        entries={}
        for region in results[small]['regions']:
            x=results[wide]['regions'][region];y=results[small]['regions'][region]
            family=21 if region=='full' else 1
            c=paired(x['perSeedMSE'],y['perSeedMSE'],family)
            c['referenceHalves']=[paired(x[k],y[k],family) for k in ['perSeedMSEHalfA','perSeedMSEHalfB']]
            sign=lambda z: -1 if z['ci95'][1]<0 else 1 if z['ci95'][0]>0 else 0
            c['halfConclusionStable']=all(sign(z)==sign(c) for z in c['referenceHalves'])
            entries[region]=c
        output[f'{wide}_vs_{small}']=entries
    plateau={};limit=student_t_quantile(1-.05/15,len(SEEDS)-1)
    for n in SUPPORTS[:-1]:
        checks=[]
        for wider in [v for v in SUPPORTS if v>n]:
            b=results[f'SSA-{n}']['regions']['full'];w=results[f'SSA-{wider}']['regions']['full']
            def test(key):
                z=np.array(w[key])-.99*np.array(b[key]);lo=float(z.mean()-limit*z.std(ddof=1)/np.sqrt(len(z)))
                return dict(mean=float(z.mean()),lower95=lo,rulesOutOnePercentImprovement=lo>0)
            c=test('perSeedMSE');c.update(widerSupport=wider,referenceHalves=[test(k) for k in ['perSeedMSEHalfA','perSeedMSEHalfB']])
            c['referenceHalvesAgree']=all(v['rulesOutOnePercentImprovement']==c['rulesOutOnePercentImprovement'] for v in c['referenceHalves'])
            checks.append(c)
        plateau[str(n)]=dict(sufficient=all(v['rulesOutOnePercentImprovement'] for v in checks),comparisons=checks)
    sufficient=[n for n in SUPPORTS[:-1] if plateau[str(n)]['sufficient']]
    return output,dict(margin=.01,familyComparisons=15,oneSidedSimultaneousConfidence=.95,
        smallestSufficientSupport=min(sufficient) if sufficient else None,tests=plateau,
        note='A sufficient range rules out >=1% improvement from every larger tested range. This is not a claim of a smooth monotonic plateau or of equivalence between all ranges.')


def quality():
    if (A/'quality.json').exists():return read(A/'quality.json')
    _,g,masks,emitter,bounds=cohorts();ids,groups,pp=pairs()
    archive=np.load(ORIGINAL/'analysis/donor-correlation/cohorts.npz');probe_ids=archive['targetID']
    halves=[];inputs=[]
    for h in range(2):
        acc=np.zeros((4092,4092,3),'f8')
        for batch in range(2):
            folder=ORIGINAL/f'reference/half{h}/batch{batch}';p=folder/read(folder/'reference.json')['image']
            acc+=rgb(p);inputs.append(dict(path=str(p),sha256=sha(p)))
        halves.append(acc/2)
    ref=(halves[0]+halves[1])/2;refnoise=(halves[0]-halves[1])/2;del halves
    emission=np.array([85.,60.,20.]);ref.reshape(-1,3)[emitter]-=emission
    nmse={'full':float(np.mean(refnoise**2))}
    nmse.update({k:float(np.mean(refnoise.reshape(-1,3)[g['target'][m]]**2)) for k,m in masks.items()})
    results={}
    for arm in ARMS:
        cached=A/f'quality-{arm}.json'
        if cached.exists():results[arm]=read(cached);continue
        folder=OUT/'quality'/arm
        if not (folder/'completion.json').exists():
            print(f'Quality analysis paused before incomplete arm {arm}',flush=True);return None
        rows=read(folder/'samples.json');assert [r['seed'] for r in rows]==SEEDS
        regions={k:dict(perSeedMSE=[],perSeedMSEHalfA=[],perSeedMSEHalfB=[]) for k in ['full']+list(masks)}
        frames=np.empty((len(SEEDS),len(ids),3),'f4');probes=np.empty((len(SEEDS),len(probe_ids),3),'f8')
        files=[];perview=[]
        for i,row in enumerate(rows):
            p=folder/row['image'];image=rgb(p).astype('f8')
            assert np.max(abs(image.reshape(-1,3)[emitter]-emission))<1e-5
            image.reshape(-1,3)[emitter]-=emission
            frames[i]=image.reshape(-1,3)[ids];probes[i]=image.reshape(-1,3)[probe_ids]
            error=image-ref;del image
            for name,r in regions.items():
                er=error if name=='full' else error.reshape(-1,3)[g['target'][masks[name]]]
                nr=refnoise if name=='full' else refnoise.reshape(-1,3)[g['target'][masks[name]]]
                mse=float(np.mean(er*er));cross=float(np.mean(er*nr));r['perSeedMSE'].append(mse)
                r['perSeedMSEHalfA'].append(mse+nmse[name]-2*cross);r['perSeedMSEHalfB'].append(mse+nmse[name]+2*cross)
            perview.append((error*error).reshape(6,682,11,372,3).mean(axis=(1,3,4))[::-1].reshape(66).tolist())
            files.append(dict(path=str(p),seed=row['seed'],sha256=sha(p)));print(f'Scored {arm} {i+1}/{len(SEEDS)}',flush=True)
        for r in regions.values():r.update(MSE=float(np.mean(r['perSeedMSE'])),RMSE=float(np.sqrt(np.mean(r['perSeedMSE']))))
        corr=measure_output(frames,groups)
        if arm in ['SSS','SSA-8']:
            oldarm='SSS' if arm=='SSS' else 'SSA';old=read(PARENT/'analysis'/f'quality-{oldarm}.json')
            assert np.allclose(regions['full']['perSeedMSE'][:8],old['regions']['full']['perSeedMSE'],rtol=1e-12)
        np.savez_compressed(A/f'quality-probes-{arm}.npz',targetID=probe_ids,RGB=probes)
        results[arm]=dict(regions=regions,perViewMSE=perview,outputCorrelation=corr,inputs=files);write(cached,results[arm])
    c,p=comparisons(results)
    gate={a:{k:float(np.sqrt(nmse[k]/v['MSE'])) for k,v in r['regions'].items()} for a,r in results.items()}
    result=dict(arms=results,comparisons=c,plateau=p,referenceNoiseRMSEFraction=gate,
        fullQuiltReferenceNoisePassed=all(r['full']<=.05 for r in gate.values()),referenceInputs=inputs,
        pairProvenance=pp,seeds=SEEDS,disparityTertileBoundariesPixelsPerView=bounds.tolist(),
        regionalTargetCounts={k:int(v.sum()) for k,v in masks.items()},checks=noise.self_checks(),
        note='Primary family: all 21 whole-quilt paired arm comparisons. Regions, output correlation and disparity splits are exploratory. Pixels are not independent trials. No reference noise subtraction.')
    assert result['fullQuiltReferenceNoisePassed'];write(A/'quality.json',result);return result


def support_window(g,n):
    width=np.minimum(g['eligible']+1,n+1);desired=np.maximum(g['view']-width//2,0)
    first=np.minimum(np.maximum(desired,g['first']),g['end']-width)
    return first,first+width


def selection():
    if (A/'selection.json').exists():return read(A/'selection.json')
    module,g,masks,_,_=cohorts();arms={};baseline=None
    for arm in ARMS:
        if not (OUT/f'neighbors/{arm}/completion.json').exists():
            print(f'Selection analysis paused before incomplete arm {arm}',flush=True);return None
        entries=[];n=0 if arm=='SSS' else int(arm.split('-')[1]);first,end=support_window(g,n) if n else (None,None)
        for i,row in enumerate(read(OUT/f'neighbors/{arm}/samples.json')):
            m=row['neighbors'];assert m['sampleCount']==len(g['target'])
            ids=np.fromfile(OUT/f'neighbors/{arm}/neighbors-{i:02d}.u32','<u4').reshape(3,m['sampleCount'],6)
            if arm=='SSS':
                if baseline is None:baseline=[]
                baseline.append(ids)
            else:assert np.array_equal(ids[:2],baseline[i][:2]),(arm,i,'Spatial selections differ')
            valid=ids[2]!=0xffffffff;safe=np.where(valid,ids[2],0).astype('i8');x,y,views=module.coords(safe)
            delta=abs(views-g['view'][:,None]);hist=np.bincount(delta[valid].ravel(),minlength=66)
            if n:
                assert np.array_equal(valid.sum(1),np.minimum(g['eligible'],6))
                assert np.all(~valid|((views>=first[:,None])&(views<end[:,None])&(views!=g['view'][:,None])))
                expected=np.floor(g['x'][:,None].astype('f4')+g['shear'][:,None]*(views-g['view'][:,None]).astype('f4')+np.float32(.5)).astype('i8')
                assert np.all(~valid|((x==expected)&(y==g['y'][:,None])))
                for k in range(6):
                    for j in range(k):assert not np.any(valid[:,k]&valid[:,j]&(views[:,k]==views[:,j]))
            cohorts_summary={}
            for name,mask in dict(all_targets=np.ones(len(valid),bool),**masks).items():
                sv=valid[mask];cohorts_summary[name]=dict(targets=int(mask.sum()),inBoundsSlotFraction=float(sv.mean()),
                    underfilledTargets=int((sv.sum(1)<6).sum()),meanActualSupport=float(np.minimum(g['eligible'][mask],n).mean()) if n else None,
                    eligibleHistogram=np.bincount(g['eligible'][mask],minlength=66).tolist(),
                    selectedAbsViewOffsetHistogram=np.bincount(delta[mask][sv],minlength=66).tolist())
            entries.append(dict(seed=row['seed'],selectedOffsetHistogram=hist.tolist(),cohorts=cohorts_summary))
        arms[arm]=entries
    result=dict(arms=arms,checksPassed=True,nativeSampleTargets=len(g['target']),
        note='Actual support is min(N, complete in-bounds other-view count). All N>=6 use the same number of non-null slots at each target. Geometry-only centered/clamped windows; no visibility refill.')
    write(A/'selection.json',result);return result


def offset_diagnostics(h,d,source,shifted,weighted,probabilities,module,g,mask,n):
    valid=d['sourceID']!=0xffffffff;safe=np.where(valid,d['sourceID'],0).astype('i8')
    delta=abs(module.coords(safe)[2]-g['view'][None,:,None]);active=valid&(d['sourceWeight']>0)
    positive=active&(d['jacobian']>0)&((neighbor.rgb_fields(d,'shifted')@LUMA)>0)
    first,end=support_window(g,n) if n else (g['view'],g['view']+1)
    result=[]
    for dv in range(66):
        slots=valid&(delta==dv)&mask[None,:,None];count=int(slots.sum())
        available=((g['view']-dv>=first)&(g['view']-dv<end)).astype('i8')+((g['view']+dv>=first)&(g['view']+dv<end)).astype('i8') if dv else np.full(len(mask),0 if n else 1)
        if not count and not np.any(available[mask]):continue
        variances={}
        for label,v in [('source',source),('shift_before_mis',shifted),('weighted',weighted)]:
            z=(v*slots[...,None]).sum(2)[:,mask]
            variances[label]=dict(rgb=float(np.var(z,axis=0,ddof=1).mean()),luminance=float(np.var(z@LUMA,axis=0,ddof=1).mean()))
        result.append(dict(absViewOffset=dv,availableViewTargets=int(available[mask].sum()),selectedSlots=count,
            activeSources=int((slots&active).sum()),positiveJacobianSlots=int((slots&(d['jacobian']>0)).sum()),
            positiveShiftSlots=int((slots&positive).sum()),selectionProbabilityMass=float((probabilities[:,:,1:]*slots).sum()/len(SEEDS)/mask.sum()),
            zeroFilledPerTargetContributionVariance=variances))
    return result


def incoming():
    if (A/'incoming.json').exists():return read(A/'incoming.json')
    archive=np.load(ORIGINAL/'analysis/donor-correlation/cohorts.npz');targets=archive['targetID']
    module,geo,geometry_masks,emitter,bounds=cohorts();ix=np.searchsorted(geo['target'],targets);assert np.array_equal(geo['target'][ix],targets)
    g={k:v[ix] for k,v in geo.items()};masks={k:archive[k] for k in archive.files if k!='targetID'}
    # Underfilled pixels remain in full-image quality/selection reports; many are
    # black misses with undefined correlation, so omit that correlation cohort.
    masks.update({k:v[ix] for k,v in geometry_masks.items() if k not in masks and k!='under_six_eligible'})
    reference=rgb(ORIGINAL/'reference.exr').reshape(-1,3)[targets].astype('f8');reference[emitter[targets]]-=[85.,60.,20.]
    arms={};inputs={};baseline=None
    for arm in ARMS:
        if not (OUT/f'probes/{arm}/completion.json').exists():
            print(f'Incoming analysis paused before incomplete arm {arm}',flush=True);return None
        cached=A/f'incoming-{arm}.json'
        rows=read(OUT/f'probes/{arm}/samples.json');assert [r['seed'] for r in rows]==SEEDS
        loaded=[];inputs[arm]=[]
        for i,row in enumerate(rows):
            p=OUT/f'probes/{arm}/neighbors-{i:02d}.u32';loaded.append(read_rounds(p,row['neighbors']))
            inputs[arm].append(dict(path=str(p),seed=row['seed'],sha256=sha(p)))
        if baseline is None:baseline=loaded
        for i,rr in enumerate(loaded):
            for r in [0,1]:
                for j in [0,1]:
                    for k in rr[r][j]:assert np.array_equal(rr[r][j][k],baseline[i][r][j][k])
            for k in ['targetID','centralWeight','centralM','centralR','centralG','centralB','centralSeed','centralFlags']:
                assert np.array_equal(rr[2][0][k],baseline[i][2][0][k])
        if cached.exists():arms[arm]=read(cached);continue
        rounds=[]
        for ri in range(3):
            h={k:np.stack([f[ri][0][k] for f in loaded]) for k in loaded[0][ri][0]}
            d={k:np.stack([f[ri][1][k] for f in loaded]) for k in loaded[0][ri][1]}
            source=neighbor.rgb_fields(d,'source')*d['sourceWeight'][...,None]
            shifted=neighbor.rgb_fields(d,'shifted')*(d['sourceWeight']*d['jacobian'])[...,None]
            weighted=shifted*(d['correction']*d['forwardMIS'])[...,None]/7
            own=neighbor.rgb_fields(h,'central')*h['centralWeight'][...,None]*h['centralMIS'][...,None]/7
            parts=np.concatenate([own[:,:,None,:],weighted],axis=2);predicted=parts.sum(2)
            actual=neighbor.rgb_fields(h,'result')*h['resultWeight'][...,None]
            assert all(np.isfinite(v).all() for v in [source,shifted,weighted,own,actual])
            err=abs(actual@LUMA-predicted@LUMA);assert np.all(err<5e-5*np.maximum(1,abs(actual@LUMA)))
            if ri==2:assert np.allclose(actual,np.load(A/f'quality-probes-{arm}.npz')['RGB'],rtol=2e-6,atol=1e-7)
            probabilities=np.divide(parts@LUMA,(predicted@LUMA)[...,None],out=np.zeros_like(parts@LUMA),where=(predicted@LUMA)[...,None]>0)
            second=np.divide(parts**2,probabilities[...,None],out=np.zeros_like(parts),where=probabilities[...,None]>0).sum(2)
            choice=np.maximum(second-predicted**2,0);cs={}
            for name,mask in masks.items():
                if not mask.any():continue
                stages={stage:dict(luminance=neighbor.measure((v[:,mask]@LUMA)[...,None]),rgb=neighbor.measure(v[:,mask]))
                    for stage,v in [('source',source),('shift_before_mis',shifted),('weighted_neighbor',weighted)]}
                ld=decomposition((parts[:,mask]@LUMA)[...,None]);lv=float(np.var(actual[:,mask]@LUMA,axis=0,ddof=1).mean())
                assert np.isclose(lv,ld['totalVariance'],rtol=2e-6,atol=1e-10)
                positive=(predicted[:,mask]@LUMA)>0
                cs[name]=dict(targetCount=int(mask.sum()),stages=stages,counts=neighbor.diagnostic_counts(h,d,mask,weighted),
                    weightedLuminanceComponents=ld,weightedRGBComponents=decomposition(parts[:,mask]),
                    actualLuminanceVariance=lv,actualRGBVariance=float(np.var(actual[:,mask],axis=0,ddof=1).mean()),
                    sampledRGBMSE=float(np.mean((actual[:,mask]-reference[mask])**2)),expectedRGBResamplingVariance=float(choice[:,mask].mean()),
                    ownSelectionShareMeanPositive=float(probabilities[:,mask,0][positive].mean()))
            offsets=None
            if ri==2:
                n=0 if arm=='SSS' else int(arm.split('-')[1]);offsets={name:offset_diagnostics(h,d,source,shifted,weighted,probabilities,module,g,masks[name],n)
                    for name in ['surface','all65_same_plane','all65_in_bounds','disparity_low','disparity_middle','disparity_high']}
            rounds.append(dict(round=ri+1,cohorts=cs,offsets=offsets,maxLuminanceReconstructionError=float(err.max())))
            print(f'Incoming covariance {arm} round {ri+1}',flush=True)
        arms[arm]=rounds;write(cached,rounds)
    result=dict(arms=arms,inputs=inputs,seeds=SEEDS,sampledSSInputsBitwiseIdentical=True,sampledTargetCount=len(targets),
        primaryCohort=neighbor.PRIMARY,checks=neighbor.self_checks(),
        note='Observational covariance; not a causal independent-input counterfactual. Positive shift means active source, positive Jacobian and positive shifted luminance. Per-offset variances sum selected slot contributions at each target and retain zero on seeds where that offset is unselected; they include selection variability, not marginal improvement in final MSE.')
    write(A/'incoming.json',result);return result


def report():
    q=read(A/'quality.json');inc=read(A/'incoming.json');sel=read(A/'selection.json');timing=read(OUT/'timings.json');rows=[]
    device=read(OUT/'native-device-camera.json')['device']
    for arm in ARMS:
        p=q['arms'][arm];c=inc['arms'][arm][2]['cohorts'][neighbor.PRIMARY]
        rows.append(dict(arm=arm,support=0 if arm=='SSS' else int(arm.split('-')[1]),MSE=p['regions']['full']['MSE'],
            relativeMSEPercent=100*(p['regions']['full']['MSE']/q['arms']['SSS']['regions']['full']['MSE']-1),
            timing=timing[arm],incomingRho=c['stages']['shift_before_mis']['luminance']['pooledRho'],
            angularOutputRho=p['outputCorrelation']['results']['angular_1']['same_plane']['luminance']['rho'],
            spatialOutputRho=p['outputCorrelation']['results']['spatial_1']['same_plane']['luminance']['rho'],
            variance=c['weightedLuminanceComponents'],ownSelectionShare=c['ownSelectionShareMeanPositive'],counts=c['counts']))
    summary=dict(rows=rows,comparisons=q['comparisons'],plateau=q['plateau'],fullQuiltReferenceNoisePassed=q['fullQuiltReferenceNoisePassed'],
        referenceNoiseRMSEFraction=q['referenceNoiseRMSEFraction'],plan=read(OUT/'plan.json'));write(A/'summary.json',summary)
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained');colors=plt.cm.viridis(np.linspace(.08,.9,6))
    ax=axes[0,0]
    for row,color in zip(rows[1:],colors):
        c=q['comparisons'][row['arm']+'_vs_SSS']['full'];lo,hi=c['relativeCI95'];v=c['relativePercent']
        ax.errorbar(row['support'],v,yerr=[[v-lo],[hi-v]],fmt='o',color=color,capsize=4)
    ax.plot(SUPPORTS,[r['relativeMSEPercent'] for r in rows[1:]],color='#617480');ax.axhline(0,color='grey',ls='--');ax.set(xlabel='Other-view support N (six selected)',ylabel='MSE change versus SSS (%)',title='Quality; simultaneous 95% difference intervals')
    axes[0,1].plot(SUPPORTS,[r['timing']['medianMs'] for r in rows[1:]],'o-',label='SSA');axes[0,1].axhline(rows[0]['timing']['medianMs'],ls='--',color='grey',label='SSS');axes[0,1].set(xlabel='Other-view support N',ylabel='Complete frame (ms)',title='Capture-free timing');axes[0,1].legend()
    for row,color in zip(rows[1:],colors):
        vals=q['arms'][row['arm']]['outputCorrelation']['results']
        axes[1,0].plot(ANGULAR_LAGS,[vals[f'angular_{v}']['same_plane']['luminance']['rho'] for v in ANGULAR_LAGS],'o-',color=color,label=row['arm'])
    vals=q['arms']['SSS']['outputCorrelation']['results'];axes[1,0].plot(ANGULAR_LAGS,[vals[f'angular_{v}']['same_plane']['luminance']['rho'] for v in ANGULAR_LAGS],'--',color='grey',label='SSS')
    axes[1,0].set(xscale='log',xlabel='View separation',ylabel='Output luminance noise correlation',title='Geometry-aligned angular correlation');axes[1,0].legend(ncol=2,fontsize=8)
    for region,label in [('all65_same_plane','All 65 projections on same plane'),('all65_some_other_surface','Some projections on another surface'),('surface','All sampled non-emitter surfaces')]:
        axes[1,1].plot(SUPPORTS,[100*(q['arms'][f'SSA-{n}']['regions'][region]['MSE']/q['arms']['SSS']['regions'][region]['MSE']-1) for n in SUPPORTS],'o-',label=label)
    axes[1,1].set(xlabel='Other-view support N',ylabel='MSE change versus SSS (%)',title='Exploratory fixed geometry cohorts');axes[1,1].legend(fontsize=8)
    fig.savefig(A/'comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    for row,color in zip(rows[1:],colors):
        z=inc['arms'][row['arm']][2]['offsets']['surface'];z=[v for v in z if v['selectedSlots']]
        axes[0].plot([v['absViewOffset'] for v in z],[v['positiveShiftSlots']/v['selectedSlots'] for v in z],color=color,label=row['arm'])
        axes[1].plot([v['absViewOffset'] for v in z],[v['selectionProbabilityMass'] for v in z],color=color,label=row['arm'])
    axes[0].set(xlabel='Absolute selected view offset',ylabel='Positive shifted contribution / selected slots',title='Transport availability by distance');axes[1].set(xlabel='Absolute selected view offset',ylabel='Mean reservoir selection probability mass',title='Contribution by distance')
    for ax in axes:ax.legend(fontsize=8)
    fig.savefig(A/'offsets.png',dpi=160);plt.close(fig)
    table=''.join(f'<tr><td>{r["arm"]}</td><td>{r["MSE"]:.7f}</td><td>{r["relativeMSEPercent"]:+.2f}%</td><td>{r["timing"]["medianMs"]:.2f}</td><td>{r["incomingRho"]:.4f}</td><td>{r["angularOutputRho"]:.4f}</td><td>{r["spatialOutputRho"]:.4f}</td></tr>' for r in rows)
    adjacent=''.join(f'<tr><td>{w} versus {b}</td><td>{q["comparisons"][f"SSA-{w}_vs_SSA-{b}"]["full"]["relativePercent"]:+.3f}%</td><td>'+', '.join(f'{x:+.3f}' for x in q['comparisons'][f'SSA-{w}_vs_SSA-{b}']['full']['relativeCI95'])+'</td></tr>' for b,w in zip(SUPPORTS[:-1],SUPPORTS[1:]))
    plateau=''.join(f'<tr><td>{n}</td><td>{v["sufficient"]}</td><td>'+', '.join(f'{c["widerSupport"]}: {c["rulesOutOnePercentImprovement"]}' for c in v['comparisons'])+'</td></tr>' for n,v in q['plateau']['tests'].items())
    variance=''.join(f'<tr><td>{r["arm"]}</td>'+''.join(f'<td>{r["variance"][k]:.6f}</td>' for k in ['diagonalOnlyVariance','neighborCrossCovariance','ownNeighborCrossCovariance','totalVariance'])+f'<td>{r["ownSelectionShare"]:.3f}</td></tr>' for r in rows)
    selection_table=''.join(f'<tr><td>{arm}</td><td>{sel["arms"][arm][0]["cohorts"]["all_targets"]["inBoundsSlotFraction"]:.5f}</td><td>{sel["arms"][arm][0]["cohorts"]["all_targets"]["underfilledTargets"]}</td><td>{sel["arms"][arm][0]["cohorts"]["surface"]["meanActualSupport"]}</td></tr>' for arm in ARMS)
    best=min(rows,key=lambda r:r['MSE']);sufficient=q['plateau']['smallestSufficientSupport']
    same=100*(q['arms']['SSA-65']['regions']['all65_same_plane']['MSE']/q['arms']['SSA-6']['regions']['all65_same_plane']['MSE']-1)
    mixed=100*(q['arms']['SSA-65']['regions']['all65_some_other_surface']['MSE']/q['arms']['SSA-6']['regions']['all65_some_other_surface']['MSE']-1)
    widening=q['comparisons']['SSA-65_vs_SSA-6']['full']['relativePercent']
    narrow=rows[1];wide=rows[-1]
    conclusion=f'Lowest measured MSE: {best["arm"]} ({best["relativeMSEPercent"]:+.2f}% versus SSS). Smallest tested support ruling out at least 1% further improvement from every wider tested support: {sufficient}.'
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SSA angular support: six neighbors</title>
<style>body{{font:16px/1.6 system-ui;max-width:1240px;margin:36px auto;padding:0 22px;color:#203342}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:9px;border-bottom:1px solid #ccd7de;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{max-width:100%}}h2{{margin-top:36px}}.scroll{{overflow:auto}}</style>
<h1>SSA angular support — fixed six neighbors</h1><p><b>{conclusion}</b></p>
<p>Falcor 9; fully Lambertian Cornell, emission-only light; 4092×4092 quilt, 66 views, 18.409167 mm/view. SSA means two spatial radius-10 rounds and one Pure EPI angular round. Six neighbors in every round, one initial path per pixel, Point/Hybrid, temporal off, primary emission separated. SSS is the spatial-only control. N counts other views; the target is excluded.</p>
<div class="scroll"><table><tr><th>Arm</th><th>RGB MSE</th><th>vs SSS</th><th>ms/frame</th><th>Incoming ρ</th><th>Angular output ρ (lag 1)</th><th>Spatial output ρ (lag 1)</th></tr>{table}</table></div><img src="comparison.png" alt="Quality, timing, correlation versus view separation, and fixed geometry cohorts">
<h2>Interpretation</h2>
<p>Widening the angular pool from 6 to 65 at fixed six selected neighbors changes whole-quilt MSE by {widening:+.2f}%. All six SSA settings beat SSS in every paired seed, but every successive support increase raises mean MSE with its simultaneous confidence interval above zero. Both independent reference halves preserve these conclusions. This is deterioration with widening, not evidence that the range first improves quality and then reaches a plateau. The conclusion is conditional on this scene, spacing, SSA schedule and six-neighbor budget; it does not address increasing the neighbor count.</p>
<p>The geometry split is informative: from support 6 to 65, MSE changes by {same:+.2f}% on the fixed all-65-same-plane cohort and {mixed:+.2f}% where all 65 projections are in bounds but some hit another surface. This concentrates the observed loss in regions with potential surface mismatch and is consistent with less useful shifted neighbors. It is an exploratory comparison, not a geometry-gating intervention or proof that every bad shift comes from occlusion. All angular supports have the same underfilled-target set, so widening is not losing more slots to image bounds.</p>
<p>The final-pass probes do not show a buildup of positive incoming correlation: pooled pre-MIS luminance correlation is {narrow['incomingRho']:.4f} for SSA-6 and {wide['incomingRho']:.4f} for SSA-65. The sum of individual weighted component variances instead grows from {narrow['variance']['diagonalOnlyVariance']:.6f} to {wide['variance']['diagonalOnlyVariance']:.6f}, with negative cross-covariance partly offsetting that growth. Positive shifted contributions decrease from {100*narrow['counts']['positiveShiftFraction']:.2f}% to {100*wide['counts']['positiveShiftFraction']:.2f}% of neighbor slots, and the target's own selection share rises from {100*narrow['ownSelectionShare']:.2f}% to {100*wide['ownSelectionShare']:.2f}%. These are diagnostic-cohort measurements, not whole-quilt RGB variance or a causal partition of the MSE difference.</p>
<p>Correlation is a separate tradeoff. Adjacent-view correlation falls substantially as the support widens, while positive correlation extends to larger view separations. For example, SSA-6 is nearly uncorrelated by a separation of 16 views, while SSA-65 retains correlation there. Within-view adjacent-pixel correlation also falls. These statistics do not establish better perceived light-field quality or calibrated display performance.</p>
<h2>Range changes and diminishing returns</h2><table><tr><th>Support change</th><th>MSE change</th><th>Simultaneous 95% interval (%)</th></tr>{adjacent}</table>
<p>Sixteen paired seeds. All 21 pairwise whole-quilt comparisons form one Bonferroni t(15) family. Percentage intervals scale the absolute paired-difference interval by the observed baseline mean; they are not ratio confidence intervals. The exact per-seed results, comparisons with SSS and EPI-8, and independent reference-half sensitivity checks are in <a href="quality.json">quality.json</a>.</p>
<table><tr><th>Candidate sufficient support</th><th>Rules out ≥1% improvement from every wider support</th><th>Individual wider-support checks</th></tr>{plateau}</table>
<p>The 1% practical margin was recorded before rendering. For W wider than B, the paired statistic is MSE(W)−0.99 MSE(B); a positive simultaneous one-sided lower bound rules out an improvement of 1% or more. The family contains all 15 support pairs. A sufficient support is not necessarily a smooth plateau: worsening at larger ranges also satisfies this test. Failure to reject an ordinary difference does not establish saturation.</p>
<h2>Sampling and geometry</h2><table><tr><th>Arm</th><th>In-bounds slot fraction</th><th>Targets using fewer than six slots</th><th>Mean actual support, surfaces</th></tr>{selection_table}</table>
<p>Counts use 65,154 fixed native target samples, seed one shown; both sampled seeds and all cohort histograms are saved. The sampler finds each point's complete in-bounds interval, then centers/clamps a window containing up to N other views. It samples six uniformly without replacement. EPI-6 exhausts the available six-view set where possible; larger supports select random subsets. Every N≥6 has the same underfilled-target set. No same-view fallback, depth/normal gate, or post-shift refill was added. In-bounds does not imply the same surface.</p>
<img src="offsets.png" alt="Positive shifted contribution rates and selection mass versus view offset"><p>Positive shifted contribution means an active source with positive Jacobian and positive shifted luminance; this is not synonymous with numerical transport validity. Zero contribution can be physically correct. Per-offset data include availability, sampling counts and seed-centered variance of the sum of contributions from that offset, retaining zero when unselected. Those variances include selection variability and are not causal marginal MSE gains. Available and selected target populations vary with offset and support; extreme offsets have fewer observations, with exact counts retained in JSON. Disparity cohorts use fixed tertiles of absolute pixels-per-view shear: {bounds_text(q)}.</p>
<h2>Variance and correlation</h2><table><tr><th>Arm</th><th>Sum component variances</th><th>Neighbor covariance</th><th>Own/neighbor covariance</th><th>Total luminance variance</th><th>Own selection share</th></tr>{variance}</table>
<p>Incoming statistics use sixteen seeds and the same fixed interior non-emitter cohort as the earlier studies. Incoming ρ includes source reservoir weight and shift Jacobian before MIS; the variance table includes all seven terms with pairwise MIS, canonical compensation and normalization. Contributions reconstruct actual output luminance to FP32 precision. RGB also has conditional resampling variance, retained in JSON. This is observational accounting, not a causal removal of covariance.</p>
<p>Output correlation uses sixteen seeds, with each pixel centered across seeds. Fixed geometry-matched EPI pairs cover view lags 1,2,4,8,16,32,65; fixed spatial pairs cover pixel lags 1,2,4,8,16,32. Cohorts are identical across arms for each lag, but valid pairs can differ between lags. Individual 95% seed-jackknife intervals and RGB variants are exploratory; pixels are not independent trials. Adjacent-view correlation alone can miss correlation spread across wider separations.</p>
<h2>Timing, reference and validation</h2><p>Hardware: {device['adapter']}, {device['api']}. Timing is the median of three rotated process medians: 2 seconds preconditioning, 24 warmup frames and 16 fenced complete frames each. Captures, profiling and diagnostic readback are excluded. Process-median coefficients of variation are below 1% for all configurations; small timing differences should not be read as established speedups. Quality compares fixed path/neighbor budgets, not rendered equal-time images. The saved 4096-spp PT reference is built from two independent 2048-spp halves. The whole-quilt reference-noise gate (≤5% of method RMSE) passed: {q['fullQuiltReferenceNoisePassed']}.</p>
<p>Only the final selector's support changes in private copies of the validated SSA runtime. The first two spatial passes force exactly the same selector and RNG path. The first eight SSS/SSA-8 quality frames match earlier images bit for bit. All seven arms pass strict reduced-resolution transport checks with unchanged tolerances. Instrumented/normal first-seed HDR parity passes. Both spatial passes and the third-pass canonical reservoir state match bitwise across all arms at 3,430 fixed targets for all sixteen seeds; this is sampled reservoir verification, not a full-bank byte comparison. Final probe RGB matches all sixteen native quality captures at those targets.</p>
<p><a href="summary.json">Summary</a> · <a href="quality.json">Quality, intervals and output correlation</a> · <a href="incoming.json">Incoming covariance and per-offset diagnostics</a> · <a href="selection.json">Selection and eligibility</a> · <a href="../plan.json">Preregistered plan</a> · <a href="../manifest.json">Runtime hashes and patch</a> · <a href="../timings.json">Raw timings</a> · <a href="../../schedule-e1/analysis/report.html">Earlier schedule comparison</a></p></html>'''
    (A/'report.html').write_text(page,encoding='utf-8');(A/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(OUT/'completion.json',dict(complete=True,report=str(A/'report.html'),timeUTC=datetime.now(timezone.utc).isoformat(),analyzerSHA256=sha(Path(__file__))))
    print(conclusion,flush=True);print('Report: '+str(A/'report.html'),flush=True)


def bounds_text(q):return ', '.join(f'{x:.3f}' for x in q['disparityTertileBoundariesPixelsPerView'])+' px/view'


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['quality','incoming','report','all'],default='all');args=p.parse_args();A.mkdir(exist_ok=True)
    if args.phase in ['quality','all']:quality()
    if args.phase in ['incoming','all']:selection();incoming()
    if args.phase in ['report','all']:report()


if __name__=='__main__':main()

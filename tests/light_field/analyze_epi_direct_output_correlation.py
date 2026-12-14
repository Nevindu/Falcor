"""Offline final-image noise correlation; fixed geometry pairs, eight saved seeds."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=next(p/'Falcor' for p in Path(__file__).resolve().parents if (p/'Falcor/tests/light_field').is_dir())
sys.path.insert(0,str(ROOT/'tests/light_field'))
import benchmark_lf_baseline_ablation as b
from analyze_diffuse_gate_coverage import calibrated_view
BASE=ROOT.parent/'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing'
OUT=BASE/'output-correlation'
PROFILE=b.read(BASE/'calibration.json')
CAM=b.read(BASE/'manifest.json')['camera']
W=4320;H=2560;N=W*H
F=H*CAM['focalLength']/CAM['frameHeight']


def distribution(x):
    x=np.asarray(x,dtype='f8');x=x[np.isfinite(x)]
    if not len(x):return dict(count=0)
    return dict(count=len(x),mean=float(x.mean()),min=float(x.min()),median=float(np.median(x)),
                p95=float(np.quantile(x,.95)),max=float(x.max()))


def rays(ids):
    ids=np.asarray(ids,dtype='i8');v=calibrated_view(ids,PROFILE).astype('f8')
    offset=v*PROFILE['camera']['viewSpacing']
    o=np.broadcast_to(np.array(CAM['position']),ids.shape+(3,)).copy();o[:,0]+=offset
    d=np.stack([((ids%W+.5)/3-720)/F-offset/1.2,-(ids//W+.5-1280)/F,-np.ones(len(ids))],1)
    return o,d


def geometry_function():
    # Reuse only the already-audited analytical Cornell intersection routine.
    path=ROOT/'build/lf-quilt-inbounds-benchmark/20261028/investigation-existing/analyze.py'
    tree=ast.parse(path.read_text());node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='hit')
    env=dict(np=np,rays=rays)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return env['hit'],dict(path=str(path),sha256=b.sha(path))


def moments(a,z):
    a=np.asarray(a,dtype='f8');z=np.asarray(z,dtype='f8')
    a=a-a.mean(0);z=z-z.mean(0)
    return np.stack([a@a.T,z@z.T,a@z.T])


def estimate(m,count,indices=None):
    if indices is not None:m=m[:,indices][:,:,indices]
    n=m.shape[-1]
    v=(np.trace(m,axis1=1,axis2=2)-m.sum((1,2))/n)/((n-1)*count)
    if v[0]<=0 or v[1]<=0:return None
    return dict(rho=float(v[2]/np.sqrt(v[0]*v[1])),varianceA=float(v[0]),varianceB=float(v[1]),covariance=float(v[2]))


def summarize(a,z):
    if a.shape[1]<3:return dict(pairCount=a.shape[1],rho=None)
    m=moments(a,z);n=len(a);result=estimate(m,a.shape[1])
    if result is None:return dict(pairCount=a.shape[1],rho=None)
    leave=[estimate(m,a.shape[1],np.delete(np.arange(n),i)) for i in range(n)]
    rho=np.array([r['rho'] for r in leave]);se=np.sqrt((n-1)/n*np.sum((rho-rho.mean())**2))
    # Student-t(7), two-sided 95%; eight seeds, not independent pair samples.
    result.update(pairCount=a.shape[1],rhoJackknifeSE=float(se),rhoCI95=[float(result['rho']-2.364624251*se),float(result['rho']+2.364624251*se)],
                  leaveOneSeedOutRho=rho.tolist(),fourSeedHalves=[estimate(m,a.shape[1],np.arange(4)),estimate(m,a.shape[1],np.arange(4,8))])
    return result


def self_check():
    rng=np.random.default_rng(291);a=rng.normal(size=(8,20000));z=.6*a+.8*rng.normal(size=a.shape)
    rho=summarize(a,z)['rho'];assert abs(rho-.6)<.02
    assert abs(summarize(a,a)['rho']-1)<1e-12
    pattern=rng.normal(size=20000)*100
    assert abs(summarize(a+pattern,z-3*pattern)['rho']-rho)<1e-12
    m=moments(a,z);idx=np.arange(7)
    assert np.isclose(estimate(m,len(pattern),idx)['rho'],estimate(moments(a[idx],z[idx]),len(pattern))['rho'])
    return dict(passed=True,syntheticRho06=rho,staticStructureRemoved=True,deleteOneRecentered=True)


def main():
    OUT.mkdir(exist_ok=True)
    check=self_check();hit,source=geometry_function()
    records=dict(np.load(BASE/'records.npz'))
    targets=records['target_targetID'][0,0].astype('i8')
    tp=np.stack([records['target_'+c][0,0] for c in ['px','py','pz']],1)
    tn=np.stack([records['target_'+c][0,0] for c in ['nx','ny','nz']],1)
    gpu_hit=np.linalg.norm(tn,axis=1)>.5
    shear=records['target_shear'][0,0].astype('f8')
    tv=records['target_view'][0,0].astype('f8')
    with np.errstate(divide='ignore',invalid='ignore'):
        _,obj,pos,normal=hit(targets)
    assert np.all((obj!=0)==gpu_hit)
    error=np.linalg.norm(pos[gpu_hit]-tp[gpu_hit],axis=1)
    assert error.max()<1e-4
    # Validate reconstructed endpoints against *all* recorded GPU donor hits.
    si=records['donor_sourceID'];valid=si!=0xffffffff
    uid,idx=np.unique(si[valid],return_inverse=True)
    with np.errstate(divide='ignore',invalid='ignore'):
        _,uo,up,un=hit(uid)
    gp=np.stack([records['donor_'+c] for c in ['px','py','pz']],-1)[valid]
    gn=np.stack([records['donor_'+c] for c in ['nx','ny','nz']],-1)[valid]
    gh=np.linalg.norm(gn,axis=1)>.5
    assert np.all((uo[idx]!=0)==gh)
    donor_error=np.linalg.norm(up[idx][gh]-gp[gh],axis=1)
    assert donor_error.max()<1e-4
    surface=(obj!=0)&(obj!=8)
    groups=[]
    def add(name,p,q,details):
        p=np.asarray(p,dtype='i8');q=np.asarray(q,dtype='i8')
        # Remove exact undirected duplicate pairs within a group.
        canonical=np.sort(np.stack([p,q],1),axis=1)
        _,keep=np.unique(canonical,axis=0,return_index=True);p=p[keep];q=q[keep]
        assert np.all(p!=q)
        with np.errstate(divide='ignore',invalid='ignore'):
            _,po,pp,pn=hit(p);_,qo,qp,qn=hit(q)
        surf=(po!=0)&(po!=8)&(qo!=0)&(qo!=8)
        same=surf&(po==qo)&(np.sum(pn*qn,1)>.999)
        dist=np.full(len(p),np.nan)
        dist[surf]=np.linalg.norm(qp[surf]-pp[surf],axis=1)
        dv=calibrated_view(q,PROFILE).astype('f8')-calibrated_view(p,PROFILE)
        groups.append(dict(name=name,p=p,q=q,surface=surf,same=same,sameChannel=p%3==q%3,distance=dist,dv=dv,details=details))
    # Panel correlations are not constant-view correlations on an interlaced display.
    for kind,lags in [('horizontal_subpixel',[1,3,6,12,24,48,96]),('vertical_row',[1,2,4,8,16,32])]:
        for lag in lags:
            parts=[]
            for sign in [-1,1]:
                x=targets%W+(sign*lag if kind=='horizontal_subpixel' else 0)
                y=targets//W+(sign*lag if kind=='vertical_row' else 0)
                mask=surface&(x>=0)&(x<W)&(y>=0)&(y<H)
                parts.append((targets[mask],y[mask]*W+x[mask]))
            add(f'{kind}_{lag}',np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts]),
                dict(kind=kind,lag=lag,meaning='Fixed panel offset; calibrated view generally changes.'))
    # Fixed, image-independent EPI pairs. The interlaced lattice has no exact
    # arbitrary-view pixel: require actual dv within 0.25 of each requested lag.
    angular={lag:[[],[]] for lag in [1,2,4,8,16,32]}
    stripes=np.arange(W)
    for t in np.flatnonzero(surface):
        y0=targets[t]//W;x0=(targets[t]%W)/3
        ys=np.arange(max(0,y0-1),min(H,y0+2))
        q=(ys[:,None]*W+stripes[None,:]).ravel()
        dv=calibrated_view(q,PROFILE).astype('f8')-tv[t]
        dy=q//W-y0;res=(q%W)/3-x0-shear[t]*dv
        for lag in angular:
            for sign in [-1,1]:
                valid=(abs(dv-sign*lag)<=.25)&(abs(res)<=8)&(q!=targets[t])
                cand=np.flatnonzero(valid)
                if not len(cand):continue
                # Closest residual/row point among actual, calibrated subpixels.
                order=np.lexsort((q[cand],abs(dv[cand]-sign*lag),res[cand]**2+dy[cand]**2))
                angular[lag][0].append(targets[t]);angular[lag][1].append(q[cand[order[0]]])
    for lag,(p,q) in angular.items():
        add(f'epi_view_lag_{lag}',p,q,dict(kind='EPI-aligned',requestedViewLag=lag,viewTolerance=.25,residualLimitPixels=8,rowRadius=1,
            rule='Minimum residual^2+rowOffset^2; tie by view error then address. Geometry only, independent of selection RNG and rendered intensities.'))
    # Additional correlation specifically along the renderer's selected edges.
    donor_valid=si!=0xffffffff
    allp=np.broadcast_to(records['target_targetID'][...,None],si.shape)[donor_valid]
    add('selected_neighbor_union',allp,si[donor_valid],dict(kind='Selected-neighbor edges',
        meaning='Union across all captured seeds/rounds, held fixed for measurement. Selection-conditioned diagnostic, not an independent EPI probe.'))
    ids=np.unique(np.concatenate([g[k] for g in groups for k in ['p','q']]))
    images=np.empty((8,len(ids)),dtype='f4');files=[];refpearson=[]
    refmeta=b.read(BASE/'reference/metadata.json');assert b.sha(refmeta['path'])==refmeta['sha256']
    ref=np.load(refmeta['path']).reshape(-1).astype('f8');rc=ref-ref.mean();rv=rc@rc
    for i,row in enumerate(b.read(BASE/'id-control/samples.json')):
        path=BASE/'id-control'/row['image'];flat=b.rgb(path).reshape(-1)
        images[i]=flat[ids];x=flat.astype('f8');x-=x.mean()
        refpearson.append(dict(seed=row['seed'],pearson=float((x@rc)/np.sqrt((x@x)*rv))))
        files.append(dict(seed=row['seed'],path=str(path),sha256=b.sha(path)))
        print(f'Read saved image {i+1}/8',flush=True)
    arrays=dict(ids=ids,values=images);results={}
    for g in groups:
        pi=np.searchsorted(ids,g['p']);qi=np.searchsorted(ids,g['q'])
        arrays[g['name']+'_p']=pi;arrays[g['name']+'_q']=qi
        arrays[g['name']+'_same']=g['same'];arrays[g['name']+'_surface']=g['surface']
        result=dict(definition=g['details'],cohorts={})
        for name,mask in [('surface_pairs',g['surface']),('same_surface',g['same']),
                          ('same_surface_same_channel',g['same']&g['sameChannel']),
                          ('same_surface_different_channel',g['same']&~g['sameChannel']),
                          ('different_surface',g['surface']&~g['same'])]:
            a=images[:,pi[mask]];z=images[:,qi[mask]]
            result['cohorts'][name]=dict(**summarize(a,z),distanceMM=distribution(g['distance'][mask]*1000),
                actualAbsViewGap=distribution(abs(g['dv'][mask])),sameChannelFraction=float(g['sameChannel'][mask].mean()) if mask.any() else None)
        results[g['name']]=result
    np.savez_compressed(OUT/'pairs-and-values.npz',**arrays)
    out=dict(settings=b.read(BASE/'manifest.json')['settings'],seeds=[f['seed'] for f in files],files=files,
        formula='e_i(p)=I_i(p)-mean_over_seeds(I(p)); rho=sum_{i,pairs} e_i(p)e_i(q)/sqrt(sum e_i(p)^2 sum e_i(q)^2). Pooled noise correlation, not mean per-pair Pearson.',
        interpretation='Per-physical-subpixel scalar values, no luminance. Each endpoint centered separately across seeds; static scene structure and fixed reference error cancel. Reference is unnecessary for this noise estimator.',
        uncertainty='Exploratory delete-one-whole-seed jackknife with recentering and t(7) 95% intervals; eight seeds only. Pairs are not independent trials; no multiple-comparison adjustment.',
        validation=dict(statistics=check,geometrySource=source,targetRayReconstructionErrorMeters=distribution(error),
                        donorReconstructionErrorMeters=distribution(donor_error),hitMissDisagreements=0),
        targetCohort=dict(sampledTargets=len(targets),nonEmitterSurfaceTargets=int(surface.sum())),
        groups=results,referenceImagePearson=dict(perSeed=refpearson,mean=float(np.mean([x['pearson'] for x in refpearson]))),
        limitations=['No independent PT/reuse-control image ensemble; cannot attribute measured noise correlation solely to reuse.',
            'EPI pairs use approximate view lag +/-0.25 and may differ across lags. They are not quilt pixels and not necessarily selected donors.',
            'Same-channel subsets are reported separately to expose cross-channel pooling effects.',
            'Panel offsets change view and cannot be described as within-view spatial correlation.',
            'Selected-neighbor union is selection-conditioned; independent fixed geometry EPI pairs are the primary angular diagnostic.'])
    b.write(OUT/'results.json',out)
    lines=['# Final-image noise correlation: optimized EPIDirect','',out['settings'],'',
        'Offline analysis of the eight saved final images. No rendering. Every physical RGB subpixel is a separate scalar measurement; no luminance conversion.','',
        out['formula'],'',out['interpretation'],'',
        '| Pair definition | Same-surface pairs | Noise correlation rho | Exploratory 95% interval | Actual median view gap | Median hit distance (mm) |',
        '|---|---:|---:|---|---:|---:|']
    for name,r in results.items():
        s=r['cohorts']['same_surface']
        if s['rho'] is None:continue
        lo,hi=s['rhoCI95'];lines.append(f"| {name} | {s['pairCount']} | {s['rho']:.5f} | [{lo:.5f}, {hi:.5f}] | {s['actualAbsViewGap']['median']:.3f} | {s['distanceMM']['median']:.3f} |")
    lines+=['','EPI angular lag means a fixed geometry-only match: actual view delta within +/-0.25 views, residual <=8 pixels, rows +/-1; choose minimum residual²+rowOffset². Endpoint misses, emitters and cross-surface pairs are excluded from the table. The JSON also reports all surface pairs, different surfaces and same-channel-only subsets.','',
        f"Raw image/reference Pearson averaged across seeds: {out['referenceImagePearson']['mean']:.8f}. This is dominated by scene structure/bright emitters and is not the noise correlation above.",'',
        out['uncertainty'],'']+['- '+s for s in out['limitations']]
    lines+=['','## Selected-neighbor channel breakdown','',
            'These are correlations between final-output measurements at the target and recorded donor locations, not correlations of donor reservoir contributions before merging. The pair union is fixed across all eight images.','',
            '| Endpoint channels | Same-surface pairs | Noise rho | Exploratory 95% interval |',
            '|---|---:|---:|---|']
    for name in ['same_surface','same_surface_same_channel','same_surface_different_channel']:
        s=results['selected_neighbor_union']['cohorts'][name];lo,hi=s['rhoCI95']
        lines.append(f"| {name} | {s['pairCount']} | {s['rho']:.5f} | [{lo:.5f}, {hi:.5f}] |")
    lines+=['','Same-colour pairs have appreciably stronger correlation than the pooled result. EPI lag-1 and lag-2 probes have no same-colour pairs under this lattice/band definition; their values must not be treated as the same-channel quilt correlation.','',
            'Positive local noise correlation is observed. Most larger-lag EPI intervals overlap zero; this is insufficient evidence of a precise long-range trend. Without a matched independent PT or no-reuse ensemble, these observations do not quantify how much correlation reuse adds or its effect on RMSE.']
    lines+=['','Pair reconstruction was independently validated against the recorded GPU target and donor positions and hit/miss states. No disagreement in hit/miss; errors below 0.1 mm. Geometry classification is used for analysis only.','',
            '`pairs-and-values.npz` preserves exact endpoint IDs (via the ids lookup), per-seed values and masks; results.json includes covariance, variances, leave-one-out checks, seed-halves, source hashes and raw reference Pearson.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    os.environ['MPLCONFIGDIR']=str(OUT/'matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for kind,ax,label in [('epi_view_lag_',axes[0],'Approximate view separation'),('horizontal_subpixel_',axes[1],'Horizontal panel subpixel separation')]:
        names=[k for k in results if k.startswith(kind)]
        x=np.array([int(k[len(kind):]) for k in names]);s=[results[k]['cohorts']['same_surface'] for k in names]
        y=np.array([v['rho'] for v in s]);err=np.array([[v['rho']-v['rhoCI95'][0],v['rhoCI95'][1]-v['rho']] for v in s]).T
        ax.errorbar(x,y,yerr=err,marker='o',capsize=3);ax.set_xscale('log',base=2);ax.axhline(0,color='gray',lw=1)
        ax.set_xlabel(label);ax.set_ylabel('Final-output noise correlation');ax.grid(alpha=.2)
    fig.suptitle('Optimized EPIDirect: 8 seeds, same-surface pairs; exploratory seed-jackknife intervals')
    fig.savefig(OUT/'correlation.png',dpi=160)
    print('COMPLETE '+str(OUT/'REPORT.md'))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if Path(__file__).resolve()!=OUT/'analyze.py':shutil.copy2(__file__,OUT/'analyze.py')
    main()

"""Analyze private shift-category records and link them to captured output variance."""
import argparse
from pathlib import Path
import numpy as np
from single_view_equal_time import read,write,rgb,sha
from diagnose_textured_ssa_categories import RUNS,ROOT,STRIDE,N,SEEDS
W=np.array([.2126,.7152,.0722]);CATS=['own','regular','light','full replay']
DIAG=Path('D:/Falcor9-Benchmarks/textured-glossy-ssa-error-diagnosis/20261109T044926193571Z/results.json')

def covparts(c,weights):
    # [seed,target,category,RGB] -> covariance allocations; all pixels weighted by stratum size/full quilt.
    out={}
    for name,x in [('RGB',c),('Y',(c@W)[...,None])]:
        d=x-x.mean(0);cov=np.einsum('stic,stjc,t->ij',d,d,weights)/(len(x)-1)/x.shape[-1]
        out[name]=dict(covariance=cov.tolist(),allocation=cov.sum(1).tolist(),totalVariance=float(cov.sum()),standaloneVariance=np.diag(cov).tolist())
    return out
def metrics(x,ref,weights,eps,epsy):
    d=x-ref;ey=d@W;out={}
    for k,q in [('RGB',d),('Y',ey[...,None]),('RGBrel',d/(ref+eps)),('Yrel',(ey/(ref@W+epsy))[...,None])]:
        per=np.einsum('stc,stc,t->s',q,q,weights)/q.shape[-1];var=np.einsum('tc,t->',q.var(0,ddof=1),weights)/q.shape[-1]
        out[k]=dict(MSE=float(per.mean()),variance=float(var),perSeed=per.tolist())
    return out
def category(flags):
    rc=(flags>>8)&255;pl=flags&255
    return np.where(rc==255,2,np.where(rc==pl+1,1,0))
def rates(active,typ,j,positive,valid,weights):
    out={};w=np.broadcast_to(weights[None,:,None],active.shape)
    def summ(m):return float((w*m).sum())
    included=np.broadcast_to(weights[None,:,None]>0,active.shape)
    den=summ(active);allslots=summ(np.ones_like(active));out['activeCount']=int((active&included).sum());out['allSlotCount']=int(included.sum())
    out.update(activeFraction=den/allslots,invalidSlotFraction=summ(~valid)/allslots,inactiveInputFraction=summ(valid&~active)/allslots)
    for cat,name in enumerate(CATS[1:]):
        a=active&(typ==cat);total=summ(a);bad=a&~positive
        out[name]=dict(activeCount=int((a&included).sum()),attemptShare=total/den if den else 0,successFraction=summ(a&positive)/total if total else None,
            JZeroFraction=summ(a&(j<=0))/total if total else None,positiveJZeroRadianceFraction=summ(a&(j>0)&~positive)/total if total else None,
            failureShareOfAllActive=summ(bad)/den if den else 0,
            perSeedAttemptShare=[float((w[i]*a[i]).sum()/(w[i]*active[i]).sum()) for i in range(len(a))])
    out['successFraction']=summ(active&positive)/den;out['JZeroFraction']=summ(active&(j<=0))/den
    out['positiveJZeroRadianceFraction']=summ(active&(j>0)&~positive)/den
    return out

def main(out):
    aout=out/'analysis';old=read(DIAG);summary={};arrays={}
    for scene,run in RUNS.items():
        print('Analyzing '+scene,flush=True);z=np.load(aout/f'{scene}-records.npz');ids=z['targetIDs'];size=np.minimum(STRIDE,N-np.arange(len(ids))*STRIDE);weights=size/N
        h={k[2:]:z[k] for k in z.files if k.startswith('h_')};d={k[2:]:z[k] for k in z.files if k.startswith('d_')}
        assert np.array_equal(z['seeds'],SEEDS)
        ref=np.zeros((len(ids),3),'f8');level=read(run/'reference-level.json');total=0
        for fs in level['halves']:
            for f in fs:
                f=Path(f);r=read(f/'reference.json');im=rgb(f/r['image']);ref+=im.reshape(-1,3)[ids]*np.float64(r['spp']);total+=r['spp']
        ref/=total;emitter=np.load(ROOT/'build/lf-quilt-lambertian-support/20261028/analysis/primary-emitter-mask.npz')['mask'].reshape(-1)[ids]
        ref[emitter]=0;activeTargets=(ref@W>1e-7)&~emitter
        maskw=weights*activeTargets;stats=old[scene];eps=stats['epsilonRGB'];epsy=stats['epsilonY']
        central=np.stack([h['centralR'],h['centralG'],h['centralB']],-1).astype('f8')
        source=np.stack([d['sourceR'],d['sourceG'],d['sourceB']],-1).astype('f8')
        shifted=np.stack([d['shiftedR'],d['shiftedG'],d['shiftedB']],-1).astype('f8')
        output=np.stack([h['resultR'],h['resultG'],h['resultB']],-1).astype('f8')*h['resultWeight'][...,None]
        own=central*h['centralWeight'][...,None]*h['centralMIS'][...,None]/7
        factor=d['jacobian'].astype('f8')*d['sourceWeight']*d['correction']*d['forwardMIS']/7
        contrib=shifted*factor[...,None]
        typ=category(d['sourceFlags']);assert np.array_equal(typ[d['sourceID']!=0xffffffff],d['branch'][d['sourceID']!=0xffffffff])
        components=np.stack([own]+[(contrib*(typ==i)[...,None]).sum(-2) for i in range(3)],-2)
        conditional=components.sum(-2)
        valid=d['sourceID']!=0xffffffff;active=valid&(d['sourceWeight']>0);positive=(d['jacobian']>0)&(shifted.sum(-1)>0)
        ra=valid&(h['centralWeight'][...,None]>0);rt=np.broadcast_to(category(h['centralFlags'])[...,None],ra.shape);rp=d['reverseHat']>0
        r=dict(seeds=16,sampledTargets=len(ids),sceneTargets=int(activeTargets.sum()),categoryNames=CATS,sourceRun=str(run),rounds=[])
        for rnd in range(3):
            s=dict(round=rnd+1,label=['S1','S2','A3'][rnd])
            s['forward']=rates(active[:,rnd],typ[:,rnd],d['jacobian'][:,rnd],positive[:,rnd],valid[:,rnd],maskw)
            s['reverse']=rates(ra[:,rnd],rt[:,rnd],d['reverseJ'][:,rnd],rp[:,rnd],valid[:,rnd],maskw)
            s['conditionalShading']=metrics(conditional[:,rnd],ref,maskw,eps,epsy)
            s['selectedReservoir']=metrics(output[:,rnd],ref,maskw,eps,epsy)
            s['varianceDecomposition']=covparts(components[:,rnd],maskw)
            s['weightDiagnostics']={}
            for i,name in enumerate(CATS[1:]):
                use=active[:,rnd]&(typ[:,rnd]==i)&activeTargets[None,:,None];lum=contrib[:,rnd]@W
                v=lum[use];J=d['jacobian'][:,rnd][use];nonzero=v[v>0]
                s['weightDiagnostics'][name]=dict(contributionYQuantiles=np.quantile(nonzero,[.5,.9,.99,.999,1]).tolist() if len(nonzero) else [],jacobianQuantiles=np.quantile(J,[0,.5,.9,.99,1]).tolist() if len(J) else [],sumLuminance=float((lum*(typ[:,rnd]==i)*maskw[None,:,None]).sum()/16))
            r['rounds'].append(s)
        r['initial']=metrics(central[:,0]*h['centralWeight'][:,0,:,None],ref,maskw,eps,epsy)
        final=conditional[:,-1];r['finalBrightnessDecomposition']={}
        edges=np.array(stats['edges']);yb=ref@W
        for name,lo,hi in [('darkest25',edges[0],edges[1]),('mid25-75',edges[1],edges[3]),('bright75-99',edges[3],edges[6]),('top1',edges[6],np.inf)]:
            ww=maskw*((yb>=lo)&(yb<hi));r['finalBrightnessDecomposition'][name]=covparts(components[:,-1],ww)
        original=read(run/'analysis/full-scores.json')['arms'];pt=next(k for k in original if k!='SSA');ptimages=[];ssa=[]
        for row in original[pt]['perSeed']:ptimages.append(rgb(row['source']['path']).reshape(-1,3)[ids])
        for row in original['SSA']['perSeed']:ssa.append(rgb(row['source']['path']).reshape(-1,3)[ids])
        ptimages=np.array(ptimages);ssa=np.array(ssa);ptimages[:,emitter]=0;ssa[:,emitter]=0
        assert np.allclose(final[:,activeTargets],ssa[:,activeTargets],rtol=2e-5,atol=2e-6),'Output reconstruction parity'
        r['matchedPT']=dict(name=pt,metrics=metrics(ptimages,ref,maskw,eps,epsy));r['savedSSA']=metrics(ssa,ref,maskw,eps,epsy)
        r['fullQuiltComparison']=read(run/'analysis/summary.json')['comparisons']
        r['finalComponentMeanRGB']=np.einsum('stkc,t->kc',components[:,-1],maskw).tolist();r['finalComponentMeanRGB']=(np.array(r['finalComponentMeanRGB'])/16).tolist()
        summary[scene]=r;arrays[scene]=dict(components=components,ref=ref,weights=maskw,pt=ptimages,ids=ids)
        np.savez_compressed(aout/f'{scene}-decomposition.npz',**arrays[scene])
        write(aout/'category-summary.json',summary)
    write(aout/'analysis-provenance.json',dict(scriptSHA256=sha(Path(__file__)),diagnosticInputs={s:sha(aout/f'{s}-records.npz') for s in RUNS},referenceSource=str(DIAG),definition='Weighted by6200-ID stratum population/full-quilt N; exclude primary emitter and zero reference only; all samples use16 seeds; unbiased sample variance; covariance allocation sums exactly to total variance. Branch classification independent of outcome. Rates are sampled estimates, not exhaustive counts.'))
    print('Category analysis complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)

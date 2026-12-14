"""Exact full-quilt covariance accounting of final SSA path-category contributions."""
import argparse,time
from pathlib import Path
import numpy as np
from single_view_equal_time import read,write,rgb,sha
from diagnose_textured_ssa_categories import RUNS,ROOT,SEEDS
from capture_textured_ssa_components import COUNTER_FIELDS
from capture_ssa_final_counts import FIELDS
W=np.array([.2126,.7152,.0722]);N=4092**2
PRIOR=Path('D:/Falcor9-Benchmarks/textured-glossy-ssa-error-diagnosis/20261109T044926193571Z/results.json')
NAMES=['regular','light','full replay']

def main(out):
    prior=read(PRIOR);summ={};mask=np.load(ROOT/'build/lf-quilt-lambertian-support/20261028/analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)
    for scene,run in RUNS.items():
        print('Full decomposition '+scene,flush=True)
        data=[read(out/'full'/f'category{k}'/scene/'samples.json') for k in range(3)]
        scores=read(run/'analysis/full-scores.json')['arms']['SSA']['perSeed'];rows=[];counts=np.zeros((16,3,3,4),dtype='u8')
        for i,seed in enumerate(SEEDS):
            assert all(x[i]['seed']==seed for x in data)
            original=read(out/scene/('smoke' if i==0 else 'rest')/'samples.json')[0 if i==0 else i-1]['statistics']
            for cat in range(3):counts[i,cat,:2]=np.array([data[cat][i]['statistics'][k] for k in COUNTER_FIELDS[:8]]).reshape(2,4)
        ref=np.zeros((4092,4092,3),'f8');level=read(run/'reference-level.json');total=0
        for folders in level['halves']:
            for f in folders:
                f=Path(f);m=read(f/'reference.json');ref+=rgb(f/m['image']).astype('f8')*m['spp'];total+=m['spp']
        ref/=total;ref[mask]=0;y=ref@W;edges=prior[scene]['edges'];bins=np.searchsorted(edges[1:-1],y,side='right');bins[(y<=1e-7)|mask]=7
        def group(v):return np.bincount(bins.ravel(),weights=v.ravel(),minlength=8)/N
        sumC=np.zeros((3,4092,4092,3),'f8');sumF=np.zeros_like(ref);sC2=np.zeros((3,2,8));sCF=np.zeros_like(sC2);sF2=np.zeros((2,8))
        componentMean=np.zeros((3,3));parity=[];perSeed=[];peaks=[dict(Y=0.0) for _ in range(3)]
        for i,seed in enumerate(SEEDS):
            print(scene+' seed '+str(i+1)+'/16',flush=True)
            comps=[]
            for cat in range(3):
                folder=out/'full'/f'category{cat}'/scene;p=folder/data[cat][i]['image'];im=rgb(p).astype('f8');im[mask]=0;comps.append(im)
            f=rgb(scores[i]['source']['path']).astype('f8');f[mask]=0;recon=sum(comps);err=np.abs(recon-f)
            assert np.allclose(recon,f,rtol=2e-5,atol=2e-6),('Full component sum mismatch',scene,seed,err.max())
            parity.append(dict(seed=seed,maxAbsoluteDifference=float(err.max()),passed=True));sumF+=f;fy=f@W
            sF2[0]+=group(np.mean(f*f,2));sF2[1]+=group(fy*fy)
            perSeed.append(dict(seed=seed,RGBMSE=float(np.mean((f-ref)**2)),YMSE=float(np.mean(((f-ref)@W)**2))))
            for cat,c in enumerate(comps):
                sumC[cat]+=c;cy=c@W;componentMean[cat]+=c.mean((0,1))/16
                peak=float(cy.max())
                if peak>peaks[cat]['Y']:
                    index=int(cy.argmax());py,px=divmod(index,4092);peaks[cat]=dict(Y=peak,seed=seed,targetID=index,quiltXY=[px,py],view=int((5-py//682)*11+px//372),RGB=c[py,px].tolist())
                sC2[cat,0]+=group((c*c).mean(2));sC2[cat,1]+=group(cy*cy)
                sCF[cat,0]+=group((c*f).mean(2));sCF[cat,1]+=group(cy*fy)
            if i==0:
                # Representative raw linear component crops retained for scientific visualization.
                sy=slice((5-32//11)*682,(6-32//11)*682);sx=slice(32%11*372,(32%11+1)*372)
                np.savez_compressed(out/'analysis'/f'{scene}-component-view32.npz',ref=ref[sy,sx],total=f[sy,sx],**{n:c[sy,sx] for n,c in zip(NAMES,comps)})
        deadline=time.monotonic()+1800
        while not (out/'analysis/exact-wave-counts.json').exists() or scene not in read(out/'analysis/exact-wave-counts.json'):
            assert time.monotonic()<deadline,'Timed out waiting for verified exact counters'
            time.sleep(2)
        counts=np.array(read(out/'analysis/exact-wave-counts.json')[scene],dtype='u8')
        for i in range(16):
            original=read(out/scene/('smoke' if i==0 else 'rest')/'samples.json')[0 if i==0 else i-1]['statistics']
            assert np.array_equal(counts[i].sum((0,1)),[original[k] for k in ['reuseForwardShifts','reuseForwardPositive','reuseReverseShifts','reuseReversePositive']]),'Exact counter partition failed'
        var=np.zeros((2,8));alloc=np.zeros((3,2,8));stand=np.zeros_like(alloc)
        var[0]=(sF2[0]-group((sumF*sumF).mean(2))/16)/15;var[1]=(sF2[1]-group((sumF@W)**2)/16)/15
        for cat in range(3):
            alloc[cat,0]=(sCF[cat,0]-group((sumC[cat]*sumF).mean(2))/16)/15
            alloc[cat,1]=(sCF[cat,1]-group((sumC[cat]@W)*(sumF@W))/16)/15
            stand[cat,0]=(sC2[cat,0]-group((sumC[cat]**2).mean(2))/16)/15
            stand[cat,1]=(sC2[cat,1]-group((sumC[cat]@W)**2)/16)/15
        assert np.allclose(alloc.sum(0),var,rtol=2e-5,atol=1e-8),'Covariance allocation partition failed'
        r=dict(categoryNames=NAMES,counterAxes=['seed','category','round','forwardAttempt,forwardPositive,reverseAttempt,reversePositive'],exactCounts=counts.tolist(),parity=parity,variance=var.sum(1).tolist(),allocation=alloc.sum(2).tolist(),standaloneVariance=stand.sum(2).tolist(),varianceByBrightness=var.tolist(),allocationByBrightness=alloc.tolist(),componentMeanRGB=componentMean.tolist(),peaks=peaks,perSeed=perSeed)
        for k,name in enumerate(['RGB','Y']):assert np.isclose(r['variance'][k],prior[scene]['arms']['SSA']['metrics'][name]['variance'],rtol=1e-8)
        summ[scene]=r;write(out/'analysis/full-category-summary.json',summ)
        del sumC,sumF,ref,comps,recon,err,f,c,im
    write(out/'analysis/full-analysis-provenance.json',dict(scriptSHA256=sha(Path(__file__)),originalErrorAnalysis=str(PRIOR),definition='All16744464 pixels,16seeds; emission zeroed,full-quilt denominator; final-color contributions include own path classified by its stored shift type; covariance allocation Cov(C_category,F) sums to Var(F), includes cross-category covariance and is NOT causal effect of disabling a branch. Exact per-round category counters partition original complete-quilt shift counters.'))
    print('Full category decomposition complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out.resolve())

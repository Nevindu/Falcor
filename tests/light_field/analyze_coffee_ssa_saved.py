"""Offline CoffeeMaker SSA saved-image variance, error tails and reference sensitivity."""
from pathlib import Path
import numpy as np
import benchmark_coffee_ssa_rgb as c

b=c.b
OUT=c.ROOT.parent/'output/coffeemaker-ssa-investigation'
OUT.mkdir(parents=True,exist_ok=True)
r=b.read(c.OUT/'results.json');meta=r['reference'];ref=np.load(meta['path']).astype('f8')
den=ref+.01*ref.mean();halves=[]
for half in (0,1):
    inputs=[x for x in meta['inputs'] if x['half']==half];total=sum(x['spp'] for x in inputs)
    halves.append(sum(b.rgb(x['path']).astype('f8')*(x['spp']/total) for x in inputs))
noise=(halves[0]-halves[1])/2
quantiles=[.5,.75,.9,.95,.99,.999,.9999,1.]
maps={};result={'source':str(c.OUT),'metricDefinition':r['metrics'],'quantileLevels':quantiles,'arms':{}}
brightness_edges=np.quantile(ref,[0,.25,.5,.75,.9,.99,1.])
result['referenceValueEdges']=brightness_edges.tolist()
for name in ('ssa','pt15','pt16'):
    print('Scoring',name,flush=True)
    folder=c.OUT/name/'quality';rows=b.read(folder/'samples.json')[:8];mean=np.zeros_like(ref);m2=np.zeros_like(ref)
    mse=np.zeros_like(ref);l1=np.zeros_like(ref);positive=np.zeros_like(ref);tails=[];half_scores=[[],[]]
    for i,row in enumerate(rows):
        im=b.rgb(folder/row['image']).astype('f8');d=im-mean;mean+=d/(i+1);m2+=d*(im-mean)
        e=im-ref;se=e**2;mse+=se/len(rows);l1+=abs(e)/len(rows);positive+=np.where(e>0,se,0)/len(rows)
        ae=abs(e);re=ae/den
        flat=se.ravel();order=np.sort(flat);cut={str(p):float(order[-max(1,int(len(flat)*p)):].sum()/order.sum()) for p in (.0001,.001,.01,.05,.1)}
        relorder=np.sort((re**2).ravel());relcut={str(p):float(relorder[-max(1,int(len(flat)*p)):].sum()/relorder.sum()) for p in (.0001,.001,.01,.05,.1)}
        tails.append(dict(absErrorQuantiles=np.quantile(ae,quantiles).tolist(),relativeAbsErrorQuantiles=np.quantile(re,quantiles).tolist(),mseShareTopFraction=cut,relativeMseShareTopFraction=relcut,
            overestimateMseFraction=float(se[e>0].sum()/se.sum()),meanRGB=im.mean((0,1)).tolist(),maxRGB=im.max((0,1)).tolist()))
        for h,hr in enumerate(halves):
            he=im-hr;hd=hr+.01*hr.mean();half_scores[h].append(dict(RMSE=float(np.sqrt(np.mean(he**2))),relRMSE=float(np.sqrt(np.mean((he/hd)**2))),MAPE=float(np.mean(abs(he)/hd))))
    var=m2/(len(rows)-1);meanerr=(mean-ref)**2
    assert np.allclose(mse,meanerr+(len(rows)-1)/len(rows)*var,rtol=1e-8,atol=1e-14)
    entry=dict(meanMSE=float(mse.mean()),withinSeedVariance=float(var.mean()),meanImageMSE=float(meanerr.mean()),
        estimatedSquaredBias=float(meanerr.mean()-var.mean()/len(rows)-(noise**2).mean()),
        biasCaveat='Eight seeds only. Estimate subtracts variance/N and independent-half reference-noise estimate; may be negative. Does not prove bias or convergence.',
        meanRGB=mean.mean((0,1)).tolist(),referenceMeanRGB=ref.mean((0,1)).tolist(),
        channelMSE=mse.mean((0,1)).tolist(),channelVariance=var.mean((0,1)).tolist(),channelMeanImageMSE=meanerr.mean((0,1)).tolist(),
        tailsPerSeed=tails,meanAbsErrorQuantiles=np.mean([x['absErrorQuantiles'] for x in tails],0).tolist(),
        meanRelativeAbsErrorQuantiles=np.mean([x['relativeAbsErrorQuantiles'] for x in tails],0).tolist(),
        meanMseShareTopFraction={str(p):float(np.mean([x['mseShareTopFraction'][str(p)] for x in tails])) for p in (.0001,.001,.01,.05,.1)},
        meanRelativeMseShareTopFraction={str(p):float(np.mean([x['relativeMseShareTopFraction'][str(p)] for x in tails])) for p in (.0001,.001,.01,.05,.1)},
        overestimateMseFraction=float(positive.sum()/mse.sum()),
        referenceHalfMeanErrors=[{k:float(np.mean([x[k] for x in hs])) for k in c.s.KEYS} for hs in half_scores])
    entry['referenceBrightnessBins']=[]
    for j,(lo,hi) in enumerate(zip(brightness_edges[:-1],brightness_edges[1:])):
        mask=(ref>=lo)&((ref<hi) if j<5 else (ref<=hi))
        if not mask.any():continue
        entry['referenceBrightnessBins'].append(dict(low=float(lo),high=float(hi),fraction=float(mask.mean()),MSE=float(mse[mask].mean()),MSEshare=float(mse[mask].sum()/mse.sum()),relMSE=float((mse/den**2)[mask].mean()),MAPE=float((l1/den)[mask].mean())))
    result['arms'][name]=entry
    maps[name+'_mean']=mean.astype('f4');maps[name+'_variance']=var.astype('f4');maps[name+'_mse']=mse.astype('f4');maps[name+'_abs']=l1.astype('f4')
    print(name,{k:entry[k] for k in ('meanMSE','withinSeedVariance','meanImageMSE','estimatedSquaredBias','overestimateMseFraction')},flush=True)
np.savez_compressed(OUT/'error-maps.npz',reference=ref.astype('f4'),**maps)
result['referenceHalfSSAChanges']={n:[{k:100*(result['arms']['ssa']['referenceHalfMeanErrors'][h][k]/result['arms'][n]['referenceHalfMeanErrors'][h][k]-1) for k in c.s.KEYS} for h in (0,1)] for n in ('pt15','pt16')}
b.write(OUT/'saved-image-analysis.json',result)
print('SAVED',OUT,flush=True)

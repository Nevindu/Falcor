"""Partition the saved quilt ablation error using a reference-defined emitter mask."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read, write, rgb

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'build/lf-quilt-view-ablation/20261022'
OUT=ROOT/'build/lf-quilt-view-investigation/regions'
OUT.mkdir(parents=True,exist_ok=True)
reference=rgb(SOURCE/'reference.exr').astype('f8')
# Cornell's only emitter has radiance (85,60,20); reflected surfaces lie far below
# this threshold. Record the observed gap and visualize the mask before using it.
maximum=reference.max(axis=2)
emitter=maximum>20
background=maximum==0
surface=~emitter & ~background
regions={'all':np.ones(maximum.shape,dtype=bool),'emitter':emitter,
         'non_emitter':~emitter,'lit_surfaces':surface,'background':background}
metadata={k:dict(pixels=int(mask.sum()),fraction=float(mask.mean())) for k,mask in regions.items()}
metadata['maskDefinition']='reference max(R,G,B)>20; background=max(R,G,B)==0'
metadata['rangeGap']=dict(maxNonEmitter=float(maximum[~emitter].max()),minEmitter=float(maximum[emitter].min()))
write(OUT/'masks.json',metadata)
fig,axes=plt.subplots(1,2,figsize=(7,6),layout='constrained')
v=32;y=(5-v//11)*682;x=(v%11)*372
crop=reference[y:y+682,x:x+372]
axes[0].imshow((crop/(1+crop))**(1/2.2));axes[0].set_title('Reference, view 32')
axes[1].imshow(emitter[y:y+682,x:x+372],cmap='gray',vmin=0,vmax=1);axes[1].set_title('Bright emitter mask')
for ax in axes:ax.axis('off')
fig.savefig(OUT/'emitter-mask.png',dpi=150);plt.close(fig)
epsilon=read(SOURCE/'reference.json')['epsilon']
results={}
for arm in ['quilt8','quilt32','quilt66','pt7']:
    rows=[];sum_image=np.zeros_like(reference);sum_sq=np.zeros_like(reference)
    folder=SOURCE/'quality'/arm
    for sample in read(folder/'samples.json'):
        a=rgb(folder/sample['image']).astype('f8')
        sum_image+=a;sum_sq+=a*a
        err=a-reference;sq=np.mean(err*err,axis=2)
        relsq=np.mean((err/(reference+epsilon))**2,axis=2)
        rows.append(dict(seed=sample['seed'],regions={k:dict(
            mse=float(sq[mask].mean()),rmse=float(np.sqrt(sq[mask].mean())),
            relmse=float(relsq[mask].mean()),relrmse=float(np.sqrt(relsq[mask].mean())),
            totalSSEShare=float(sq[mask].sum()/sq.sum()),
            meanRGBError=err[mask].mean(axis=0).tolist()) for k,mask in regions.items()}))
    n=len(rows);mean=sum_image/n
    variance=np.maximum(0,(sum_sq-sum_image*mean)/(n-1))
    mean_err_sq=np.mean((mean-reference)**2,axis=2)
    var=np.mean(variance,axis=2)
    summary={k:dict(meanMSE=float(np.mean([r['regions'][k]['mse'] for r in rows])),
             meanRMSE=float(np.mean([r['regions'][k]['rmse'] for r in rows])),
             meanRelRMSE=float(np.mean([r['regions'][k]['relrmse'] for r in rows])),
             meanSSEShare=float(np.mean([r['regions'][k]['totalSSEShare'] for r in rows])),
             temporalVariance=float(var[mask].mean()),
             sampleMeanMSE=float(mean_err_sq[mask].mean()),
             estimatedBiasSquaredPlusReferenceNoise=float((mean_err_sq[mask]-var[mask]/n).mean()),
             meanRGBError=(mean-reference)[mask].mean(axis=0).tolist()) for k,mask in regions.items()}
    results[arm]=dict(samples=rows,summary=summary)
    write(OUT/'results.json',dict(masks=metadata,methods=results))
    print(arm,json.dumps(summary),flush=True)
    del a,err,sq,relsq,sum_image,sum_sq,mean,variance,var,mean_err_sq
rng=np.random.default_rng(20261023);indices=rng.integers(0,8,size=(20000,8))
pairs={}
for a,b in [('quilt32','quilt8'),('quilt66','quilt8'),('quilt8','pt7'),('quilt32','pt7'),('quilt66','pt7')]:
    pairs[a+'/'+b]={}
    for region in regions:
        ea=np.array([r['regions'][region]['mse'] for r in results[a]['samples']])
        eb=np.array([r['regions'][region]['mse'] for r in results[b]['samples']])
        if eb.mean()==0:continue
        ratios=ea[indices].mean(axis=1)/eb[indices].mean(axis=1)
        pairs[a+'/'+b][region]=dict(mseRatio=float(ea.mean()/eb.mean()),ci95=np.percentile(ratios,[2.5,97.5]).tolist())
write(OUT/'paired-regions.json',pairs)
print('REGION_ANALYSIS_COMPLETE',flush=True)

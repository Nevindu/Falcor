"""Measure endpoint-direction diagnostic against the existing glossy reference."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read,write,rgb,sha
import analyze_quilt_glossy_ssa as old
from diagnose_quilt_glossy_transport import OUT

def main(variant):
    out=OUT/'analysis';out.mkdir(exist_ok=True)
    ref,noise,inputs=old.reference(read(old.OUT/'reference-level.json'))
    mask=np.load(old.core.BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)
    ref[mask]=0;noise[mask]=0
    folder=OUT/variant/'full'
    rows=[];w=np.array([.2126,.7152,.0722])
    for row in read(folder/'samples.json'):
        im=rgb(folder/row['image']);assert np.isfinite(im).all() and im.min()>=0
        assert np.max(abs(im[mask]-[85,60,20]))<1e-5
        im[mask]=0
        er=im.astype('f8')-ref
        r=dict(seed=row['seed'],source=dict(path=str(folder/row['image']),sha256=sha(folder/row['image'])),
               newRGBMSE=float(np.mean(er**2)),newYMSE=float(np.mean((er@w)**2)))
        prior=read(old.A/f'captures/SSA/{row["seed"]}.json')
        r.update(oldRGBMSE=prior['metrics']['RGB']['mse'],oldYMSE=prior['metrics']['Rec709']['mse'])
        r['RGBMSEChangePercent']=100*(r['newRGBMSE']/r['oldRGBMSE']-1)
        r['YMSEChangePercent']=100*(r['newYMSE']/r['oldYMSE']-1)
        if not rows:
            original=rgb(Path(prior['source']['path']));original[mask]=0
            delta=im.astype('f8')-original
            r['imageDifference']=dict(RGBRMSE=float(np.sqrt(np.mean(delta**2))),YRMSE=float(np.sqrt(np.mean((delta@w)**2))),
                signedMeanRGB=np.mean(delta,axis=(0,1)).tolist(),absoluteMeanRGB=np.mean(abs(delta),axis=(0,1)).tolist(),
                maxAbsoluteRGB=float(np.max(abs(delta))),fractionPixelsChanged=float(np.any(delta!=0,axis=-1).mean()))
            x=32%11*372;y=(5-32//11)*682;region=np.s_[y:y+682,x:x+372]
            fig,axs=plt.subplots(1,4,figsize=(13,6),layout='constrained')
            for ax,img,label in zip(axs[:3],[ref,original,im],['Reference 16384 spp','Original SSA','Matching endpoint direction']):
                z=img[region].copy();z[mask[region]]=[85,60,20];z=np.maximum(z,0);ax.imshow((z/(1+z))**(1/2.2));ax.set_title(label);ax.axis('off')
            d=np.sqrt(np.mean(delta[region]**2,axis=-1));img=axs[3].imshow(d,cmap='magma',vmin=0,vmax=.01)
            axs[3].set_title('Change: linear RGB RMSE\ncolor scale clipped at 0.01');axs[3].axis('off');fig.colorbar(img,ax=axs[3],shrink=.5)
            fig.savefig(out/(variant+'-view32.png'),dpi=150);plt.close(fig)
        rows.append(r)
    summary={k:float(np.mean([r[k] for r in rows])) for k in ['newRGBMSE','newYMSE','oldRGBMSE','oldYMSE']}
    for metric in ['RGB','Y']:summary[metric+'MSEChangePercent']=100*(summary['new'+metric+'MSE']/summary['old'+metric+'MSE']-1)
    result=dict(variant=variant,seeds=len(rows),rows=rows,means=summary,referenceSPP=16384,referenceInputs=inputs,
        limitations='Three paired seeds, isolated diagnostic change; no new timing and not a replacement benchmark. Rare hybrid-threshold failures remain.',primaryEmissionExcluded=True)
    write(out/(variant+'-impact.json'),result);print(summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['nee-match-sampler','nee-match-visibility'],default='nee-match-sampler',nargs='?')
    main(p.parse_args().variant)

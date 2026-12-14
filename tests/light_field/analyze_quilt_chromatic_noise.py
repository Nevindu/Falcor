"""Read-only HDR audit of chromatic speckles in the motion benchmark."""
from pathlib import Path
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read,write,rgb,sha

ROOT=Path(__file__).resolve().parents[2]
CAMPAIGN=ROOT/'build/lf-quilt-lambertian-support/20261028/tssa8-motion-1tree'
OUT=CAMPAIGN/'analysis/red-speckle-investigation/noise-analysis'
ARM_NAMES=['TSSA-8','TSSS','PT']
W=np.array([.299,.587,.114]);W709=np.array([.2126,.7152,.0722])
REGIONS={'full':(slice(None),slice(None)), 'view33':(slice(1364,2046),slice(0,372)),
 'back_wall_patch':(slice(1564,1644),slice(120,240))}

def reduced(e,ref,noise,active):
    dot=np.sum(e*ref,axis=-1);norm2=np.sum(ref*ref,axis=-1)
    along=np.divide(dot*dot,norm2,out=np.zeros_like(dot),where=norm2>1e-20)
    total=np.sum(e*e,axis=-1)
    y=e@W;y709=e@W709
    im=e+ref;ys=im@W;yr=ref@W
    frac=np.divide(im,im.sum(-1)[...,None],out=np.zeros_like(im),where=im.sum(-1)[...,None]>1e-10)
    rf=np.divide(ref,ref.sum(-1)[...,None],out=np.zeros_like(ref),where=ref.sum(-1)[...,None]>1e-10)
    gate=active&(ys>=.1*yr)
    return dict(MSE=float(total.mean()/3),shaderYMSE=float(np.mean(y*y)),rec709YMSE=float(np.mean(y709*y709)),
      chromaticMSE=float(np.maximum(total-along,0).mean()/3),intensityDirectionMSE=float(along.mean()/3),
      signedMeanError=e.mean((0,1)).tolist(), meanRGB=im.mean((0,1)).tolist(),
      redChromaticOutlierRate=float(np.count_nonzero(gate&(frac[...,0]-rf[...,0]>.15))/np.count_nonzero(active)),
      greenChromaticOutlierRate=float(np.count_nonzero(gate&(frac[...,1]-rf[...,1]>.15))/np.count_nonzero(active)),
      darkSampleRate=float(np.count_nonzero(active&(ys<.1*yr))/np.count_nonzero(active)),
      referenceNoiseMSE=float(np.mean(noise*noise)))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    meta=read(CAMPAIGN/'analysis/scores.json')
    ref=np.load(CAMPAIGN/'reference/pose-061/mean.npy').astype('f8')
    noise=np.load(CAMPAIGN/'reference/pose-061/noise.npy',mmap_mode='r')
    emitter=np.load(CAMPAIGN/'reference/pose-061/emitter.npy');ref[emitter]=0
    active=(ref@W)>.01
    output=dict(frame=90,poseMM=61,patch=dict(view=33,x=[120,240],y=[200,280],atlasY=[1564,1644]),
      definitions=dict(shaderY=W.tolist(),rec709Y=W709.tolist(),
        chromaticMSE='Squared RGB error orthogonal to each pixel reference RGB vector, divided by 3; intensityDirectionMSE is the complementary parallel component.',
        colorOutlier='On non-emitter reference shader Y>.01: sample R or G RGB-sum chromaticity exceeds reference chromaticity by .15, with sample shader Y >= .1*reference Y. Denominator includes all active region pixels.',
        biasEstimate='Mean squared across-seed mean error minus unbiased per-pixel seed variance/N minus independent-half reference noise MSE. Can be negative from estimation noise; not clipped.',
        covariance='Mean per-pixel covariance across independent trajectory seeds; spatially different expected colors do not contribute.'),arms={})
    patch_arrays={};means_patch={}
    for arm in ARM_NAMES:
        rows=[r for r in meta if r['arm']==arm and r['frame']==90];assert len(rows)==16
        sums=np.zeros_like(ref);squares=np.zeros_like(ref)
        cross={name:np.zeros((3,3)) for name in REGIONS};per={name:[] for name in REGIONS};patch=[]
        input_records=[]
        for index,row in enumerate(rows):
            p=Path(row['path']);assert sha(p)==row['sha256']
            image=rgb(p).astype('f8');image[emitter]=0
            error=image-ref;sums+=error;squares+=error*error
            for name,sl in REGIONS.items():
                er=error[sl];rr=ref[sl];nn=noise[sl];aa=active[sl]
                per[name].append(reduced(er,rr,nn,aa))
                # Aggregate cross-products row-wise to bound temporary memory.
                for c in range(3):
                    for d in range(c,3):
                        v=np.sum(er[...,c]*er[...,d]);cross[name][c,d]+=v
                        if c!=d:cross[name][d,c]+=v
            patch.append(image[REGIONS['back_wall_patch']].astype('f4'))
            assert np.isclose(per['full'][-1]['MSE'],row['MSE'],rtol=2e-10,atol=1e-12)
            input_records.append(dict(path=str(p),sha256=row['sha256'],seed=row['seed']))
            print(arm,index+1,'/16',flush=True)
            del image,error
        n=len(rows);mean_error=sums/n;variance=(squares-sums*sums/n)/(n-1)
        result={}
        for name,sl in REGIONS.items():
            me=mean_error[sl];va=variance[sl];count=me.shape[0]*me.shape[1]
            mean_outer=np.array([[np.sum(me[...,c]*me[...,d]) for d in range(3)] for c in range(3)])
            covariance=(cross[name]-n*mean_outer)/((n-1)*count)
            diag=np.diag(covariance);corr=covariance/np.sqrt(diag[:,None]*diag[None,:])
            nmse=float(np.mean(noise[sl]**2));mse=np.mean([p['MSE'] for p in per[name]])
            bias2=float(np.mean(me*me)-np.mean(va)/n-nmse)
            average={k:float(np.mean([p[k] for p in per[name]])) for k in ['MSE','shaderYMSE','rec709YMSE','chromaticMSE','intensityDirectionMSE','redChromaticOutlierRate','greenChromaticOutlierRate','darkSampleRate']}
            result[name]=dict(**average,chromaticErrorFraction=average['chromaticMSE']/mse,
                perPixelSeedVarianceRGB=float(np.mean(va)),seedMeanMSE=float(np.mean(me*me)),
                biasSquaredEstimateCorrected=bias2,biasSquaredFractionOfSignalMSE=bias2/(mse-nmse),
                meanErrorRGB=me.mean((0,1)).tolist(),referenceMeanRGB=ref[sl].mean((0,1)).tolist(),
                channelErrorMSE=np.mean(squares[sl]/n,axis=(0,1)).tolist(),
                perPixelSeedCovarianceRGB=covariance.tolist(),perPixelSeedCorrelationRGB=corr.tolist(),
                perPixelSeedVarianceShaderY=float(W@covariance@W),perPixelSeedVarianceRec709Y=float(W709@covariance@W709),
                referenceNoiseMSE=nmse,activePixels=int(np.count_nonzero(active[sl])),perSeed=per[name])
        output['arms'][arm]=dict(regions=result,inputs=input_records)
        patch_arrays[arm]=np.stack(patch);means_patch[arm]=ref[REGIONS['back_wall_patch']]+mean_error[REGIONS['back_wall_patch']]
        np.savez_compressed(OUT/(arm+'-patches.npz'),images=patch_arrays[arm],reference=ref[REGIONS['back_wall_patch']],noise=noise[REGIONS['back_wall_patch']])
        write(OUT/'metrics.json',output)
        del sums,squares,mean_error,variance
    # Nearest pixel display exposes single-pixel color speckles without resampling blur.
    fig,axes=plt.subplots(2,4,figsize=(13,5.6),layout='constrained')
    refpatch=ref[REGIONS['back_wall_patch']]
    for j,arm in enumerate(['Reference']+ARM_NAMES):
        for i in range(2):
            im=refpatch if arm=='Reference' else patch_arrays[arm][0] if i==0 else means_patch[arm]
            axes[i,j].imshow((np.maximum(im,0)/(1+np.maximum(im,0)))**(1/2.2),interpolation='nearest');axes[i,j].axis('off')
            axes[i,j].set_title(arm+(' / seed 1' if i==0 and arm!='Reference' else ' / mean of 16' if arm!='Reference' else ''))
    fig.suptitle('Same neutral back-wall patch, view 33 / frame 90; common display mapping')
    fig.savefig(OUT/'neutral-patch.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for arm,color in zip(ARM_NAMES,['#008c95','#dd893b','#4b64b5']):
        samples=patch_arrays[arm].reshape(-1,3);r=refpatch.reshape(-1,3)
        ref_fraction=(r/r.sum(1,keepdims=True));fraction=np.divide(samples,samples.sum(1,keepdims=True),out=np.zeros_like(samples),where=samples.sum(1,keepdims=True)>1e-10)
        yr=samples@W;normal=yr/np.tile(r@W,16)
        delta=fraction[:,0]-np.tile(ref_fraction[:,0],16)
        axes[0].hist(delta,bins=150,range=(-.5,.6),density=True,histtype='step',label=arm,color=color)
        axes[1].hist(normal,bins=150,range=(0,2),density=True,histtype='step',label=arm,color=color)
    axes[0].set(xlabel='Red chromaticity minus reference',ylabel='Density',title='Chromatic fluctuations');axes[1].set(xlabel='Shader luminance / reference luminance',ylabel='Density',title='Brightness fluctuations')
    for ax in axes:ax.legend();ax.set_yscale('log');ax.grid(alpha=.2)
    fig.savefig(OUT/'patch-distributions.png',dpi=160);plt.close(fig)
    (OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print('DONE',OUT,flush=True)

if __name__=='__main__':main()

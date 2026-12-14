"""Apply the frozen chromatic audit to completed causal-control captures."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_quilt_chromatic_noise import CAMPAIGN,OUT,REGIONS,W,W709,reduced
from single_view_equal_time import read,write,rgb,sha

DEST=OUT/'controls'

def one(variant):
    source=CAMPAIGN/'analysis/red-speckle-investigation/controls/quality'/variant
    assert (source/'completion.json').exists(),source
    runs=read(source/'trajectories.json');assert len(runs)==8
    path=DEST/(variant+'.json')
    if path.exists():return read(path)
    ref=np.load(CAMPAIGN/'reference/pose-061/mean.npy').astype('f8')
    noise=np.load(CAMPAIGN/'reference/pose-061/noise.npy',mmap_mode='r')
    emitter=np.load(CAMPAIGN/'reference/pose-061/emitter.npy');ref[emitter]=0
    active=ref@W>.01;sums=np.zeros_like(ref);squares=np.zeros_like(ref)
    cross={k:np.zeros((3,3)) for k in REGIONS};per={k:[] for k in REGIONS};patch=[];inputs=[]
    for index,run in enumerate(runs):
        assert len(run['frames'])==1
        row=run['frames'][0];assert row['frame']==90 and row['poseMM']==61
        p=source/row['image'];im=rgb(p).astype('f8');im[emitter]=0
        err=im-ref;sums+=err;squares+=err*err
        for name,sl in REGIONS.items():
            e=err[sl];per[name].append(reduced(e,ref[sl],noise[sl],active[sl]))
            for c in range(3):
                for d in range(c,3):
                    v=np.sum(e[...,c]*e[...,d]);cross[name][c,d]+=v
                    if c!=d:cross[name][d,c]+=v
        patch.append(im[REGIONS['back_wall_patch']].astype('f4'))
        inputs.append(dict(path=str(p),sha256=sha(p),seed=run['seed']))
        print(variant,index+1,'/8',flush=True)
        del im,err
    n=len(runs);mean=sums/n;variance=(squares-sums*sums/n)/(n-1);regions={}
    for name,sl in REGIONS.items():
        me=mean[sl];va=variance[sl];count=me.shape[0]*me.shape[1]
        mo=np.array([[np.sum(me[...,c]*me[...,d]) for d in range(3)] for c in range(3)])
        cov=(cross[name]-n*mo)/((n-1)*count);diag=np.diag(cov);corr=cov/np.sqrt(diag[:,None]*diag[None,:])
        nmse=float(np.mean(noise[sl]**2));mse=np.mean([x['MSE'] for x in per[name]])
        avg={k:float(np.mean([x[k] for x in per[name]])) for k in ['MSE','shaderYMSE','rec709YMSE','chromaticMSE','intensityDirectionMSE','redChromaticOutlierRate','greenChromaticOutlierRate','darkSampleRate']}
        regions[name]=dict(**avg,chromaticErrorFraction=avg['chromaticMSE']/mse,
            biasSquaredEstimateCorrected=float(np.mean(me*me)-np.mean(va)/n-nmse),
            perPixelSeedVarianceRGB=float(np.mean(va)),seedMeanMSE=float(np.mean(me*me)),
            meanErrorRGB=me.mean((0,1)).tolist(),referenceMeanRGB=ref[sl].mean((0,1)).tolist(),
            perPixelSeedCovarianceRGB=cov.tolist(),perPixelSeedCorrelationRGB=corr.tolist(),
            perPixelSeedVarianceShaderY=float(W@cov@W),referenceNoiseMSE=nmse,perSeed=per[name])
    result=dict(variant=variant,seeds=[r['seed'] for r in runs],regions=regions,inputs=inputs,
        definitionSource=str(OUT/'metrics.json'),scriptSHA256=sha(Path(__file__)))
    write(path,result);np.savez_compressed(DEST/(variant+'-patches.npz'),images=np.stack(patch),reference=ref[REGIONS['back_wall_patch']],noise=noise[REGIONS['back_wall_patch']])
    (DEST/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return result

def plot():
    files=[p for p in DEST.glob('*-patches.npz')];labels=[p.stem.removesuffix('-patches') for p in files]
    if not files:return
    arrays=[np.load(p) for p in files];base=np.load(OUT/'TSSA-8-patches.npz')
    panels=[('Reference',base['reference']),('TSSA-8',base['images'][0])]+[(n,a['images'][0]) for n,a in zip(labels,arrays)]
    fig,axes=plt.subplots(1,len(panels),figsize=(3.3*len(panels),2.8),layout='constrained')
    for ax,(label,im) in zip(axes,panels):
        ax.imshow((np.maximum(im,0)/(1+np.maximum(im,0)))**(1/2.2),interpolation='nearest');ax.set_title(label);ax.axis('off')
    fig.suptitle('First paired seed, same back-wall patch; common display mapping')
    fig.savefig(DEST/'patch-comparison.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('variant',nargs='*');args=parser.parse_args();DEST.mkdir(parents=True,exist_ok=True)
    for variant in args.variant:one(variant)
    plot()

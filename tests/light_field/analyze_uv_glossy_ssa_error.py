"""Offline UV-grid Cornell error, seed variance and tail diagnosis. No renderer calls.

Tail masks are ranked separately per method/image and are descriptive, not an
equal-pixel comparison or an estimator modification. Saved artifacts are small
JSON summaries and plots; all native HDRs remain in the source benchmarks.
"""
import argparse, math, shutil
from pathlib import Path
import numpy as np
from single_view_equal_time import rgb,read,write,sha
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
W=np.array([.2126,.7152,.0722])
RUNS={
 'diffuse':Path('D:/Falcor9-Benchmarks/cornell-uv-diffuse-ssa8-matched-pt/20261109T172420866661Z'),
 'glossy':Path('D:/Falcor9-Benchmarks/cornell-uv-glossy-ssa8-matched-pt/20261109T180552028621Z')}
TAIL_FRACTIONS=(.0001,.001,.01)

def tails(metric_map,active):
    """Top pixel-error shares, with the full image error sum as denominator."""
    values=metric_map[active]
    total=float(metric_map.sum())
    result={}
    for fraction in TAIL_FRACTIONS:
        count=max(1,math.ceil(values.size*fraction))
        selected=np.partition(values,values.size-count)[-count:]
        mass=float(selected.sum())
        result[str(fraction)]=dict(pixelCount=count,errorSum=mass,
                                  fullMSEContribution=mass/metric_map.size,
                                  shareOfFullError=mass/total if total else 0,
                                  minimumSelectedSquaredError=float(selected.min()))
    return result

def main(out):
    assert out.drive.upper()=='D:', 'New analysis output must be on D:'
    out.mkdir(exist_ok=True,parents=True);results={}
    shutil.copy2(__file__,out/Path(__file__).name)
    mask=np.load(ROOT/'build/lf-quilt-lambertian-support/20261028/analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)
    for scene,run in RUNS.items():
        print(scene+' reference',flush=True)
        level=read(run/'reference-level.json');halves=[]
        for folders in level['halves']:
            h=np.zeros((4092,4092,3),'f8');count=0
            for f in folders:
                f=Path(f);m=read(f/'reference.json');h+=rgb(f/m['image'])*np.float64(m['spp']);count+=m['spp']
            halves.append(h/count)
        ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2;del halves
        ref[mask]=0;noise[mask]=0;y=ref@W
        active=(y>1e-7)&~mask;edges=np.quantile(y[active],[0,.25,.5,.75,.9,.95,.99,1])
        bins=np.searchsorted(edges[1:-1],y,side='right');bins[~active]=7
        names=['bottom25','25-50','50-75','75-90','90-95','95-99','top1','background/emission']
        counts=np.bincount(bins.ravel(),minlength=8);eps=.01*ref.mean();epsy=.01*y.mean()
        source=read(run/'analysis/full-scores.json');summary=read(run/'analysis/summary.json')
        arms=[summary['rows'][0]['arm'],summary['rows'][1]['arm']]
        result=dict(run=str(run),referenceSPP=level['spp'],edges=edges.tolist(),binNames=names,counts=counts.tolist(),activePixels=int(active.sum()),epsilonRGB=eps,epsilonY=epsy,arms={},summary=summary)
        maps={}
        for arm in arms:
            print(scene+' '+arm,flush=True)
            n=len(source['arms'][arm]['perSeed']);assert n==16
            accum=np.zeros_like(ref);err2=np.zeros_like(ref);ysq=np.zeros_like(y);seeds=[];relative=np.zeros_like(ref);yrelative=np.zeros_like(y)
            tailrows=[]
            for row in source['arms'][arm]['perSeed']:
                p=Path(row['source']['path']);assert sha(p)==row['source']['sha256']
                im=rgb(p);im[mask]=0;e=im.astype('f8')-ref;ey=e@W
                accum+=e;err2+=e*e;ysq+=ey*ey;relative+=(e/(ref+eps))**2;yrelative+=(ey/(y+epsy))**2
                per={}
                for metric,m in [('RGB',np.mean(e*e,axis=2)),('Y',ey*ey),('RGBrel',np.mean((e/(ref+eps))**2,axis=2)),('Yrel',(ey/(y+epsy))**2)]:
                    per[metric]=(np.bincount(bins.ravel(),weights=m.ravel(),minlength=8)/ref.shape[0]**2).tolist()
                # Independent ranks per method and seed: descriptive concentration,
                # not common-mask or winsorized quality scores.
                tm={k:tails(m,active) for k,m in [('RGB',np.mean(e*e,axis=2)),('Y',ey*ey)]}
                image_y=im@W;image_y[~active]=0
                flat=image_y.ravel();ids=np.argpartition(flat,flat.size-8)[-8:]
                ids=ids[np.argsort(flat[ids])[::-1]]
                tailrows.append(dict(seed=row['seed'],metrics=tm,
                                     largestLuminancePixels=[dict(pixelID=int(i),x=int(i%4092),y=int(i//4092),Y=float(flat[i]),referenceY=float(y.ravel()[i])) for i in ids]))
                seeds.append(per)
                print(f'{scene} {arm} seed {row["seed"]} scored',flush=True)
            accum/=n;err2/=n;ysq/=n;relative/=n;yrelative/=n
            mse=err2.mean(2);yrmean=accum@W
            var=(err2-accum*accum)*n/(n-1);yvar=(ysq-yrmean*yrmean)*n/(n-1)
            # Correct finite-seed squared mean error for sampling variance. This is noisy, not a bias proof.
            biassq=accum*accum-var/n;ybias=yrmean*yrmean-yvar/n
            d={}
            for metric,m,v,b,noise2 in [('RGB',mse,var.mean(2),biassq.mean(2),(noise*noise).mean(2)),('Y',ysq,yvar,ybias,(noise@W)**2),('RGBrel',relative.mean(2),(var/(ref+eps)**2).mean(2),(biassq/(ref+eps)**2).mean(2),((noise/(ref+eps))**2).mean(2)),('Yrel',yrelative,yvar/(y+epsy)**2,ybias/(y+epsy)**2,((noise@W)/(y+epsy))**2)]:
                bs=np.bincount(bins.ravel(),weights=m.ravel(),minlength=8)/y.size
                d[metric]=dict(MSE=float(m.mean()),variance=float(v.mean()),finiteSeedCorrectedSquaredBiasPlusReference=float(b.mean()),referenceNoiseMSE=float(noise2.mean()),binContributions=bs.tolist(),binConditionalMSE=(bs*y.size/np.maximum(counts,1)).tolist())
            # Verify rescoring matches completed benchmark.
            for k,k0 in [('RGB','RGB'),('Y','Rec709'),('RGBrel','RGBRelative'),('Yrel','Rec709Relative')]:
                assert np.isclose(d[k]['MSE'],source['arms'][arm]['means'][k0],rtol=1e-10)
            tail_summary={}
            for metric in ['RGB','Y']:
                tail_summary[metric]={}
                for fraction in TAIL_FRACTIONS:
                    entries=[r['metrics'][metric][str(fraction)] for r in tailrows]
                    contribution=float(np.mean([r['fullMSEContribution'] for r in entries]))
                    tail_summary[metric][str(fraction)]=dict(
                        meanFullMSEContribution=contribution,
                        shareOfPooledError=contribution/d[metric]['MSE'],
                        meanPerSeedShare=float(np.mean([r['shareOfFullError'] for r in entries])),
                        minPerSeedShare=float(min(r['shareOfFullError'] for r in entries)),
                        maxPerSeedShare=float(max(r['shareOfFullError'] for r in entries)))
            result['arms'][arm]=dict(metrics=d,perSeedBins=seeds,meanSignedRGB=accum.mean((0,1)).tolist(),meanSignedY=float(yrmean.mean()),tails=tail_summary,perSeedTails=tailrows)
            maps[arm]=dict(mse=mse.astype('f4'),ymse=ysq.astype('f4'),mean=(ref+accum).astype('f4'),rel=relative.mean(2).astype('f4'))
            del accum,err2,ysq,relative,yrelative,var,yvar,biassq,ybias,e,im
        a,b=arms
        result['viewComparisons']=[]
        for v in range(66):
            sy=slice((5-v//11)*682,(6-v//11)*682);sx=slice(v%11*372,(v%11+1)*372)
            result['viewComparisons'].append(dict(view=v,RGBRatio=float(maps[a]['mse'][sy,sx].mean()/maps[b]['mse'][sy,sx].mean()),YRatio=float(maps[a]['ymse'][sy,sx].mean()/maps[b]['ymse'][sy,sx].mean())))
        # Shared view32 illustration, including mean squared error (16 independent seeds).
        v=32;sy=slice((5-v//11)*682,(6-v//11)*682);sx=slice(v%11*372,(v%11+1)*372)
        fig,axs=plt.subplots(2,3,figsize=(10,11))
        for ax,im,title in zip(axs[0],[ref,maps[a]['mean'],maps[b]['mean']],['Reference',a+' seed mean',b+' seed mean']):
            im=im[sy,sx].copy();im[mask[sy,sx]]=[85,60,20];ax.imshow((im/(1+im))**(1/2.2));ax.set_title(title);ax.axis('off')
        axs[1,0].imshow(y[sy,sx]>=edges[-3],cmap='gray');axs[1,0].set_title('Brightest 5% (whole quilt)')
        for ax,k,title in zip(axs[1,1:],['mse','rel'],['RGB MSE: log2(SSA/PT)','RGB relative MSE: log2(SSA/PT)']):
            ratio=np.log2(np.maximum(maps[a][k][sy,sx],1e-12)/np.maximum(maps[b][k][sy,sx],1e-12));z=ax.imshow(ratio,cmap='coolwarm',vmin=-2,vmax=2);ax.set_title(title);fig.colorbar(z,ax=ax,fraction=.045)
        for ax in axs[1]:ax.axis('off')
        fig.suptitle(scene+' UV-grid Cornell; red = SSA worse, blue = SSA better');fig.tight_layout();fig.savefig(out/f'{scene}-diagnosis.png',dpi=150);plt.close(fig)
        results[scene]=result;write(out/'results.json',results)
        del ref,noise,y,maps,source,h
    write(out/'provenance.json',dict(scriptSHA256=sha(Path(__file__)),inputs={s:dict(summarySHA256=sha(p/'analysis/summary.json'),scoresSHA256=sha(p/'analysis/full-scores.json'),referenceSHA256=sha(p/'reference-provenance.json')) for s,p in RUNS.items()},method='Existing 16 seed HDRs; exact original metrics; reference-luminance strata exclude black/emission; all contribution denominators remain full quilt. Unbiased seed variance, finite-seed corrected squared-mean-error estimate (may be negative; includes reference noise). No new renders.',tailMethod='Top .01%, .1%, 1% per-image pixel squared errors ranked among active reference pixels, separately for RGB-mean-square and Rec709-square. Shares use full-quilt total error. Independently selected masks differ across arms; descriptive concentration only, not an equal-location quality comparison.'))
    write(out/'completion.json',dict(complete=True,offlineOnly=True,scenes=list(results),seedsPerArm=16))
    print('Completed offline analysis',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)

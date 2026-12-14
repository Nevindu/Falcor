"""Streaming full-quilt scores, compact probes, paired N/K comparison report."""
import argparse,json,sys,traceback,math,os,html
from pathlib import Path
from itertools import combinations
import numpy as np
from single_view_equal_time import read,write,sha,rgb
from prepare_quilt_count_decoupled import OUT,PREVIOUS,BASE,QUAL,ARMS,SEEDS,STRIDE,RECORD_WORDS
from analyze_quilt_ssa8_matched_pt import reference
from analyze_quilt_schedules import paired

A=OUT/'analysis'; CACHE=A/'cache'; W=4092
WEIGHTS={'Rec709':np.array([.2126,.7152,.0722]),'reservoirTarget':np.array([.299,.587,.114])}

def safe_unlink(path,root):
    p=Path(path).resolve();r=Path(root).resolve()
    assert p.is_relative_to(r) and p!=r,(p,r)
    p.unlink()

def prepare():
    CACHE.mkdir(parents=True,exist_ok=True)
    # Exact fixed-seed reuse across halves invalidates the independent-half noise estimate.
    half_seeds=[]
    for folders in read(OUT/'reference-level.json')['halves']:
        seeds=[]
        for folder in folders:seeds.extend(read(Path(folder)/'settings.json')['seeds'])
        assert len(seeds)==len(set(seeds)),'Repeated seed within reference half'
        half_seeds.append(set(seeds))
    assert not half_seeds[0]&half_seeds[1],'Repeated seed across reference halves'
    assert not (half_seeds[0]|half_seeds[1])&set(SEEDS),'Reference seed overlaps quality seed'
    if not (A/'pairs.npz').exists():
        src=BASE/'analysis/noise-correlation/pairs.npz';z=np.load(src);old=z['sampledPixelIDs']
        keys=[f'angular_{l}' for l in [1,2,4,8]]+[f'{kind}_{l}' for kind in ['horizontal','vertical'] for l in [1,4,10]]
        raw={};rng=np.random.default_rng(20261029)
        for key in keys:
            eligible=np.flatnonzero(z[key+'_same'])
            chosen=np.sort(rng.choice(eligible,min(8192,len(eligible)),replace=False))
            raw[key]=(old[z[key+'_p'][chosen]],old[z[key+'_q'][chosen]])
        probeIDs=np.arange(0,W*W,STRIDE,dtype='u4')
        ids=np.unique(np.concatenate([probeIDs]+[a for pair in raw.values() for a in pair]))
        data={'ids':ids,'probeIDs':probeIDs,'probeIx':np.searchsorted(ids,probeIDs)}
        for key,(p,q) in raw.items():data[key+'_p']=np.searchsorted(ids,p);data[key+'_q']=np.searchsorted(ids,q)
        np.savez_compressed(A/'pairs.npz',**data)
        write(A/'pairs.json',dict(source=str(src),sourceSHA256=sha(src),keys=keys,pairsPerLag={k:len(v[0]) for k,v in raw.items()},
            uniquePixels=len(ids),cohort='Existing same-plane pairs; geometry-only deterministic subset. Different lags have different pairs, fixed across arms.'))
    fingerprint=sha(OUT/'reference-level.json')
    if (CACHE/'reference.json').exists() and read(CACHE/'reference.json')['fingerprint']==fingerprint and all((CACHE/n).exists() for n in ['reference.npy','noise.npy']):return
    ref,noise,inputs=reference(read(OUT/'reference-level.json'))
    expected={r['path']:r['sha256'] for r in read(PREVIOUS/'analysis/scores.json')['referenceInputs']}
    for r in inputs:
        if r['path'] in expected:assert r['sha256']==expected[r['path']]
    mask=np.load(BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(W,W)
    assert np.max(abs(ref[mask]-[85,60,20]))<1e-5
    ref[mask]=0;noise[mask]=0
    np.save(CACHE/'reference.npy',ref);np.save(CACHE/'noise.npy',noise)
    write(CACHE/'reference.json',dict(fingerprint=fingerprint,spp=read(OUT/'reference-level.json')['spp'],inputs=inputs))

class Scorer:
    def __init__(self):
        self.ref=np.load(CACHE/'reference.npy',mmap_mode='r');self.noise=np.load(CACHE/'noise.npy',mmap_mode='r')
        self.mask=np.load(BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(W,W)
        self.pairs=np.load(A/'pairs.npz');self.reference=read(CACHE/'reference.json')
    def validate_emission(self,emission,message):
        assert np.array_equal(emission.min(0),emission.max(0)) and np.max(abs(emission-[85,60,20]))<1e-5
    def score(self,message):
        arm=message['arm'];seed=message['seed'];p=Path(message['image']);assert arm in ARMS and seed in SEEDS
        dest=A/'captures'/arm/f'{seed}.json'
        if dest.exists():
            cached=read(dest)
            if cached['referenceFingerprint']==self.reference['fingerprint']:
                assert cached['source']['sha256']==sha(p)
                return dict(ok=True,metrics=str(dest),cached=True)
        digest=sha(p)
        if dest.exists():
            previous=read(dest)
            assert previous['source']['sha256']==digest,(arm,seed,'Re-rendered HDR differs from original capture')
            write(A/'prior-reference-scores'/previous['referenceFingerprint']/arm/f'{seed}.json',previous)
        image=rgb(p,[W,W]);emission=image[self.mask]
        self.validate_emission(emission,message)
        saved=A/'samples'/arm/f'{seed}.npz';saved.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(saved,RGB=image.reshape(-1,3)[self.pairs['ids']])
        measures={n:np.zeros(3,'f8') for n in ['RGB',*WEIGHTS]}
        perview=np.empty(66)
        for start in range(0,W,64):
            x=image[start:start+64].astype('f8');x[self.mask[start:start+64]]=0
            er=x-self.ref[start:start+64];noise=self.noise[start:start+64]
            measures['RGB'] += [np.sum(er*er),np.sum(noise*noise),np.sum(er*noise)]
            for name,w in WEIGHTS.items():
                e=er@w;n=noise@w
                measures[name]+=[np.sum(e*e),np.sum(n*n),np.sum(e*n)]
        for v in range(66):
            y=(5-v//11)*682;x=v%11*372
            tile=image[y:y+682,x:x+372].astype('f8');tile[self.mask[y:y+682,x:x+372]]=0
            perview[v]=np.mean((tile-self.ref[y:y+682,x:x+372])**2)
        result={}
        for name,values in measures.items():
            mse,noise,cross=values/(W*W*(3 if name=='RGB' else 1))
            result[name]=dict(mse=float(mse),noise=float(noise),cross=float(cross),halfA=float(mse+noise-2*cross),halfB=float(mse+noise+2*cross))
        record=dict(seed=seed,arm=arm,source=dict(path=str(p),sha256=digest,bytes=p.stat().st_size),metrics=result,perViewRGBMSE=perview.tolist(),
            compactSamples=dict(path=str(saved),sha256=sha(saved)),referenceFingerprint=self.reference['fingerprint'],
            retained=message.get('retain',True),primaryEmission=[85,60,20])
        dest.parent.mkdir(parents=True,exist_ok=True)
        write(dest,record)
        # Commit metrics and compact arrays before removing only this new scratch HDR.
        assert read(dest)['source']['sha256']==digest and saved.exists()
        if message.get('allowDelete') and not message['retain']:
            assert p.resolve().is_relative_to((OUT/'quality').resolve())
            safe_unlink(p,OUT/'quality')
        return dict(ok=True,metrics=str(dest),rgbMSE=result['RGB']['mse'])

def server():
    s=Scorer()
    for line in sys.stdin:
        try:reply=s.score(json.loads(line))
        except Exception as e:
            traceback.print_exc(file=sys.stderr);print(json.dumps(dict(ok=False,error=str(e))),flush=True);raise
        print(json.dumps(reply),flush=True)

def reuse():
    s=Scorer();old=read(PREVIOUS/'quality-sources.json')['decoupled']
    for r in old:
        assert sha(Path(r['path']))==r['sha256']
        s.score(dict(arm='SSA-8-6',seed=r['seed'],image=r['path'],retain=True,allowDelete=False))
    print('Reused 16 archived decoupled 8/6 captures',flush=True)

def rescore_pilots():
    s=Scorer()
    for arm in ARMS:
        if arm=='SSA-8-6':continue
        old=read(A/f'captures/{arm}/{SEEDS[0]}.json')
        write(A/'prior-reference-scores'/old['referenceFingerprint']/arm/f'{SEEDS[0]}.json',old)
        s.score(dict(arm=arm,seed=SEEDS[0],image=old['source']['path'],retain=True,allowDelete=False))

def quality_summary():
    arms={};floor={}
    for arm in ARMS:
        rows=[read(A/f'captures/{arm}/{s}.json') for s in SEEDS]
        assert all(r['referenceFingerprint']==sha(OUT/'reference-level.json') for r in rows)
        metrics={}
        for name in ['RGB',*WEIGHTS]:
            values=[r['metrics'][name]['mse'] for r in rows];m=float(np.mean(values));nf=rows[0]['metrics'][name]['noise']
            metrics[name]=dict(MSE=m,RMSE=float(np.sqrt(m)),perSeedMSE=values,halfA=[r['metrics'][name]['halfA'] for r in rows],
                halfB=[r['metrics'][name]['halfB'] for r in rows],referenceNoiseMSE=nf,referenceNoiseRMSEFraction=float(np.sqrt(nf/m)))
        arms[arm]=dict(metrics=metrics,inputs=[r['source'] for r in rows]);floor[arm]=metrics['RGB']['referenceNoiseRMSEFraction']
    comparisons={}
    for left,right in combinations(ARMS,2):
        c={}
        for name in ['RGB','Rec709']:
            a=arms[left]['metrics'][name];b=arms[right]['metrics'][name];r=paired(a['perSeedMSE'],b['perSeedMSE'],21)
            r['referenceHalves']=[paired(a[h],b[h],21) for h in ['halfA','halfB']]
            sign=lambda x:-1 if x['ci95'][1]<0 else 1 if x['ci95'][0]>0 else 0
            r['referenceHalvesAgree']=all(sign(v)==sign(r) for v in r['referenceHalves']);c[name]=r
        comparisons[left+'_vs_'+right]=c
    output=dict(arms=arms,comparisons=comparisons,referenceSPP=read(OUT/'reference-level.json')['spp'],referenceNoiseFractions=floor,referenceNoisePassed=all(v<=.05 for v in floor.values()))
    write(A/'quality.json',output)
    assert output['referenceNoisePassed'],('Reference refinement required',floor)
    for arm,r in arms.items():print(arm,'RGB MSE',r['metrics']['RGB']['MSE'],flush=True)

def compact_probes(arm):
    folder=OUT/'probes'/arm;rows=read(folder/'samples.json');out=[]
    for i,row in enumerate(rows):
        src=folder/f'neighbors-{i:02d}.u32';dest=src.with_suffix('.npz')
        meta=row['neighbors'];cap=meta['sampleCount']*meta['slots'];count=(meta['targetCount']+STRIDE-1)//STRIDE
        assert cap>=count*RECORD_WORDS
        rounds=int(meta['rounds'])
        if not dest.exists():
            raw=np.fromfile(src,dtype='<u4');assert raw.size==cap*rounds
            records=np.stack([raw[j*cap:j*cap+count*RECORD_WORDS].reshape(count,RECORD_WORDS) for j in range(rounds)])
            assert np.all(records[:,:,0]==0x45504950)
            assert np.all(records[:,:,1]==np.arange(count,dtype='u4')*STRIDE)
            np.savez_compressed(dest,records=records)
            write(dest.with_suffix('.json'),dict(rawSHA256=sha(src),rawBytes=src.stat().st_size,compactSHA256=sha(dest),seed=row['seed']))
            assert np.array_equal(np.load(dest)['records'],records)
        if src.exists():safe_unlink(src,folder)
        out.append(dict(path=str(dest),sha256=sha(dest),seed=row['seed']))
    write(folder/'compact-probes.json',out)

def output_correlation(arm):
    from analyze_quilt_noise_correlation import moment_matrices,with_uncertainty
    pairs=np.load(A/'pairs.npz');meta=read(A/'pairs.json')
    frames=np.stack([np.load(A/f'samples/{arm}/{s}.npz')['RGB'] for s in SEEDS]).astype('f8')
    result={}
    for key in meta['keys']:
        p=pairs[key+'_p'];q=pairs[key+'_q'];result[key]={}
        for metric,w in [('RGB',None),('Rec709',WEIGHTS['Rec709'])]:
            x=frames[:,p];y=frames[:,q]
            if w is not None:x=x@w;y=y@w
            x=x.reshape(16,-1);y=y.reshape(16,-1)
            result[key][metric]=with_uncertainty(moment_matrices(x,y),x.shape[1])
    return result

def neighbor_analysis():
    from analyze_quilt_donor_correlation import measure
    result={};baseline=None;mask=np.load(BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(-1)
    pair=np.load(A/'pairs.npz');probeIx=pair['probeIx'];geometry=None
    for arm,(n,k) in ARMS.items():
        listed=read(OUT/f'probes/{arm}/compact-probes.json')
        assert [r['seed'] for r in listed]==SEEDS
        records=[]
        for row in listed:
            p=Path(row['path']);assert sha(p)==row['sha256'];records.append(np.load(p)['records'])
        a=np.stack(records);assert a.shape==(16,3,len(pair['probeIDs']),RECORD_WORDS)
        if baseline is None:baseline=a[:,:2].copy();inputSS=a[:,2,:,:9].copy()
        else:
            assert np.array_equal(a[:,:2],baseline),(arm,'First two spatial rounds changed')
            assert np.array_equal(a[:,2,:,:9],inputSS),(arm,'SS input changed')
        for r in [1,2]:
            for old,new in [(10,2),(11,4),(12,5),(13,6),(14,3)]:assert np.array_equal(a[:,r-1,:,old],a[:,r,:,new]),(arm,'Round bank continuity')
        ids=a[0,2,:,1].astype('i8');last=a[:,2];h=last[:,:,:16];d=last[:,:,16:144].reshape(16,len(ids),8,16)
        f=d.view('<f4').astype('f8');hf=h.view('<f4').astype('f8');active=k if n else 6
        assert np.all(h[:,:,15]==active)
        valid=d[:,:,0:active,0]!=0xffffffff
        requested=last[0,:,144];shear=last[0,:,145].view('<f4');miss=last[0,:,146].view('<f4')
        assert np.all(last[:,:,144:147]==last[:1,:,144:147]),'Geometry changed with seed'
        x=ids%W%372;y=ids//W%682
        surface=(miss==0)&~mask[ids]
        interior=surface&(x>=10)&(x<362)&(y>=10)&(y<672)&(requested>=8)
        if geometry is None:geometry=interior.copy()
        else:assert np.array_equal(interior,geometry)
        # Donor records preserve missing slots as zero terms, not filtered successes.
        source=f[:,:,:active,4:7]*f[:,:,:active,3:4]
        shifted=f[:,:,:active,8:11]*f[:,:,:active,7:8]*f[:,:,:active,3:4]
        weighted=shifted*f[:,:,:active,12:13]*f[:,:,:active,13:14]/(active+1)
        own=hf[:,:,4:7]*hf[:,:,2:3]*hf[:,:,9:10]/(active+1)
        reconstructed=weighted.sum(2)+own
        frames=np.stack([np.load(A/f'samples/{arm}/{s}.npz')['RGB'][probeIx] for s in SEEDS]).astype('f8')
        oracleDiff=abs(reconstructed[:,surface]-frames[:,surface])
        assert np.allclose(reconstructed[:,surface],frames[:,surface],rtol=6e-5,atol=2e-5),(arm,'Decoupled RGB oracle',oracleDiff.max())
        sourceView=(5-((d[:,:,:active,0].astype('i8')//W)//682))*11+(d[:,:,:active,0].astype('i8')%W)//372
        ownView=(5-(ids//W)//682)*11+(ids%W)//372
        dv=sourceView-ownView[None,:,None]
        if n:
            assert np.all(dv[valid]!=0)
            for s in range(16):
                for t in range(len(ids)):
                    chosen=sourceView[s,t,valid[s,t]];assert len(chosen)==len(np.unique(chosen))
            expected=np.minimum(requested,active)
            assert np.all(valid.sum(2)==expected[None]),(arm,'Unexpected underfilled view set')
        positive=valid&(f[:,:,:active,7]>0)&(np.sum(f[:,:,:active,8:11]*WEIGHTS['reservoirTarget'],axis=-1)>0)
        offsets={str(v):dict(selected=int(np.sum(valid[:,surface]& (dv[:,surface]==v))),positive=int(np.sum(positive[:,surface]&(dv[:,surface]==v)))) for v in np.unique(dv[:,surface][valid[:,surface]])}
        corr={}
        for name,values in [('source',source),('shiftBeforeMIS',shifted),('weighted',weighted)]:
            corr[name]={}
            for metric,w in [('RGB',None),('Rec709',WEIGHTS['Rec709']),('reservoirTarget',WEIGHTS['reservoirTarget'])]:
                selected=values[:,interior]
                if w is not None:selected=(selected@w)[...,None]
                corr[name][metric]=measure(selected) if active>1 else dict(pooledRho=None,equivalentCount=None,note='Pair correlation is undefined for one neighbor.')
        ownLum=own[:,interior]@WEIGHTS['reservoirTarget'];sumLum=reconstructed[:,interior]@WEIGHTS['reservoirTarget']
        ownShare=float(np.mean((ownLum/sumLum)[sumLum>0])) if np.all(sumLum>0) else float(np.mean(np.divide(ownLum,sumLum,out=np.zeros_like(ownLum),where=sumLum>0)[sumLum>0]))
        result[arm]=dict(neighborCount=active,correlation=corr,geometryCohortTargets=int(interior.sum()),surfaceTargets=int(surface.sum()),
            inBoundsFraction=float(valid[:,surface].mean()),positiveShiftFraction=float(positive[:,surface].mean()),
            fewerNeighborsTargetFraction=float(np.mean(valid[:,surface].sum(2)<active)),
            fewerNeighborsHistogram={str(i):int(np.sum(valid[:,surface].sum(2)==i)) for i in range(active+1)},
            eligibleHistogram={str(i):int(np.sum(requested[surface]==i)) for i in np.unique(requested[surface])},
            offsets=offsets,meanOwnSelectionShareOnPositiveTargets=ownShare,maxRGBOracleDifference=float(oracleDiff.max()),firstTwoRoundsBitwiseIdentical=True,SSInputBitwiseIdentical=True)
        write(A/'neighbor-analysis-partial.json',result)
        print('Neighbor/covariance audit passed',arm,flush=True)
    write(A/'neighbor-analysis.json',result)
    return result

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from analyze_quilt_lambertian_support import student_t_quantile
    prepare();quality_summary();quality=read(A/'quality.json');timing=read(OUT/'timings.json')
    neighbors=read(A/'neighbor-analysis.json') if (A/'neighbor-analysis.json').exists() else neighbor_analysis()
    output={}
    for arm in ARMS:
        p=A/f'output-correlation-{arm}.json'
        if not p.exists():write(p,output_correlation(arm))
        output[arm]=read(p)
        print('Output correlation complete',arm,flush=True)
    rows=[]
    for arm,(n,k) in ARMS.items():
        m=quality['arms'][arm]['metrics'];t=timing[arm]['medianMs']
        rows.append(dict(arm=arm,N=n,K=k,timeMs=t,RGBMSE=m['RGB']['MSE'],RGBRMSE=m['RGB']['RMSE'],
            luminanceMSE=m['Rec709']['MSE'],timeMSE=t*m['RGB']['MSE'],
            incomingCorrelation=neighbors[arm]['correlation']['shiftBeforeMIS']['Rec709']['pooledRho'],
            angularOutputCorrelation=output[arm]['angular_1']['Rec709']['rho'],
            horizontalOutputCorrelation=output[arm]['horizontal_1']['Rec709']['rho']))
    # Fixed-support K6->K8 practical margin; separate from testing equality.
    b=np.array(quality['arms']['SSA-8-6']['metrics']['RGB']['perSeedMSE'])
    w=np.array(quality['arms']['SSA-8-8']['metrics']['RGB']['perSeedMSE'])
    z=w-.99*b;t=student_t_quantile(.95,15);lo=float(z.mean()-t*z.std(ddof=1)/4);hi=float(z.mean()+t*z.std(ddof=1)/4)
    margin=dict(relativeMargin=.01,lower95=lo,upper95=hi,rulesOutOnePercentGain=lo>0,establishesAtLeastOnePercentGain=hi<0,
        note='Predeclared directional K6->K8 contrast at N8. Lower/upper are one-sided95% bounds, not a two-sided95% interval.')
    comparisons={}
    for left,right in [('SSA-8-1','SSA-1-1'),('SSA-8-6','SSA-8-1'),('SSA-8-8','SSA-8-6'),('SSA-2-2','SSA-1-1'),('SSA-4-4','SSA-2-2'),('SSA-8-8','SSA-4-4')]+[(a,'SSS') for a in ARMS if a!='SSS']:
        comparisons[left+'_vs_'+right]={}
        for metric in ['RGB','Rec709']:
            l=quality['arms'][left]['metrics'][metric];r=quality['arms'][right]['metrics'][metric]
            c=paired(l['perSeedMSE'],r['perSeedMSE'],21)
            c['referenceHalves']=[paired(l[h],r[h],21) for h in ['halfA','halfB']]
            c['timeMSEPercent']=100*(timing[left]['medianMs']*l['MSE']/(timing[right]['medianMs']*r['MSE'])-1)
            comparisons[left+'_vs_'+right][metric]=c
    summary=dict(rows=rows,comparisons=comparisons,referenceSPP=quality['referenceSPP'],marginalK8=margin,
        bestRGB=min(rows,key=lambda x:x['RGBMSE'])['arm'],bestTimeMSE=min(rows,key=lambda x:x['timeMSE'])['arm'])
    write(A/'summary.json',summary)
    ordered=['SSS','SSA-1-1','SSA-2-2','SSA-4-4','SSA-8-1','SSA-8-6','SSA-8-8']
    index={r['arm']:r for r in rows};colors=['#8c969f','#b67339','#cc8e45','#d9b15c','#5d9b91','#377ea2','#215b43']
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for ax,field,title in zip(axes,['RGBMSE','luminanceMSE','timeMSE'],['Linear RGB MSE','Rec.709 luminance MSE','Frame ms × RGB MSE']):
        ax.bar(range(7),[index[a][field] for a in ordered],color=colors)
        ax.set(xticks=range(7),xticklabels=[a.replace('SSA-','').replace('-','/') for a in ordered],title=title)
        ax.set_xlabel('Angular support / neighbors (SSS: spatial control)')
    fig.savefig(A/'comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.7),layout='constrained')
    for arm,c in zip(ordered,colors):
        r=index[arm];ax.scatter(r['timeMs'],r['RGBMSE'],color=c);ax.annotate(arm,(r['timeMs'],r['RGBMSE']),xytext=(4,5),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Measured complete-frame time (ms)',ylabel='Linear RGB MSE',title='Single-frame quality versus cost');ax.grid(alpha=.2)
    fig.savefig(A/'frontier.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for arm,c in zip(ordered,colors):
        for ax,kind,lags in [(axes[0],'angular',[1,2,4,8]),(axes[1],'horizontal',[1,4,10])]:
            ax.plot(lags,[output[arm][f'{kind}_{l}']['Rec709']['rho'] for l in lags],'.-',label=arm,color=c)
    axes[0].set(title='Aligned angular output noise',xlabel='View separation',ylabel='Rec.709 correlation')
    axes[1].set(title='Within-view output noise',xlabel='Horizontal pixel separation',ylabel='Rec.709 correlation');axes[1].legend(fontsize=8)
    fig.savefig(A/'correlation.png',dpi=150);plt.close(fig)
    # Every image uses the same view, seed and display curve.
    view=32;y=(5-view//11)*682;x=view%11*372
    ref=np.load(CACHE/'reference.npy',mmap_mode='r')[y:y+682,x:x+372].copy()
    mask=np.load(BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(W,W)[y:y+682,x:x+372]
    ref[mask]=[85,60,20]
    tiles={'reference':ref}
    for arm in ordered:
        p=Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path'])
        tiles[arm]=rgb(p)[y:y+682,x:x+372]
    fig,axes=plt.subplots(2,4,figsize=(12,11),layout='constrained')
    for ax,(arm,tile) in zip(axes.flat,tiles.items()):
        display=(np.maximum(tile,0)/(1+np.maximum(tile,0)))**(1/2.2)
        ax.imshow(display);ax.set_title(f'Reference {quality["referenceSPP"]:,} spp' if arm=='reference' else arm);ax.axis('off')
        Image.fromarray(np.rint(display*255).astype('u1')).save(A/f'view32-{arm}.png')
    fig.savefig(A/'view32-comparison.png',dpi=145);plt.close(fig)
    def link(p,label):return f'<a href="{html.escape(Path(os.path.relpath(p,A)).as_posix())}">{html.escape(label)}</a>'
    def num(x):return 'N/A' if x is None else f'{x:.4f}'
    table=''.join(f'<tr><td>{a}</td><td>{index[a]["timeMs"]:.3f}</td><td>{index[a]["RGBMSE"]:.8f}</td><td>{index[a]["luminanceMSE"]:.8f}</td><td>{index[a]["timeMSE"]:.6f}</td><td>{num(index[a]["incomingCorrelation"])}</td><td>{num(index[a]["angularOutputCorrelation"])}</td><td>{num(index[a]["horizontalOutputCorrelation"])}</td></tr>' for a in ordered)
    contrasts=''
    for name,c in comparisons.items():
        q=c['RGB'];contrasts+=f'<tr><td>{name.replace("_vs_"," versus ")}</td><td>{q["relativePercent"]:+.2f}%</td><td>[{q["relativeCI95"][0]:+.2f}%, {q["relativeCI95"][1]:+.2f}%]</td><td>{q["seedsLower"]}/16</td><td>{q["timeMSEPercent"]:+.2f}%</td></tr>'
    diag=''.join(f'<tr><td>{a}</td><td>{100*neighbors[a]["inBoundsFraction"]:.3f}%</td><td>{100*neighbors[a]["positiveShiftFraction"]:.3f}%</td><td>{100*neighbors[a]["fewerNeighborsTargetFraction"]:.3f}%</td></tr>' for a in ordered)
    floor=''.join(f'<tr><td>{a}</td><td>{100*quality["arms"][a]["metrics"]["RGB"]["referenceNoiseRMSEFraction"]:.2f}%</td><td>{100*quality["arms"][a]["metrics"]["Rec709"]["referenceNoiseRMSEFraction"]:.2f}%</td></tr>' for a in ordered)
    interval=margin['establishesAtLeastOnePercentGain']
    conclusion='establishes an RGB MSE improvement exceeding 1%' if interval else 'rules out an RGB MSE improvement of 1% or more' if margin['rulesOutOnePercentGain'] else 'does not resolve whether the RGB MSE gain reaches 1%'
    capturelinks=''.join('<li>'+a+': '+link(Path(read(A/f'captures/{a}/{SEEDS[0]}.json')['source']['path']),'first-seed full-quilt HDR')+' · '+link(A/f'view32-{a}.png','view32 PNG')+'</li>' for a in ordered)
    correction_note=''
    if (OUT/'reference-correction-complete.json').exists():
        correction_note='<p>Reference audit: four newly added batches had repeated seeds across the two halves. They were excluded and replaced with disjoint-seed batches. The final halves and quality seeds have no overlaps. All90 regenerated quality HDRs matched their original file hashes before rescoring; original captures and timing measurements were unchanged. '+link(OUT/'reference-correction.json','Correction audit')+'</p>'
    body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Decoupled SSA: angular support and neighbor count</title>
<style>body{{font:16px/1.6 system-ui;max-width:1300px;margin:32px auto;padding:0 24px;background:#f7f9fb;color:#203244}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:8px;border-bottom:1px solid #ccd6de;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#e5edf3}}img{{max-width:100%;height:auto}}.scroll{{overflow:auto}}.note{{background:#e2f0e8;padding:15px}}a{{color:#165d99}}</style>
<h1>Decoupled SSA: angular support × neighbor count</h1><p class="note">Lowest measured RGB MSE: <b>{summary['bestRGB']}</b>. Lowest measured time×RGB MSE: <b>{summary['bestTimeMSE']}</b>. Results apply to this scene, camera array and single-frame setup.</p>
<p>Falcor9 · fully Lambertian Cornell, emission-only light · 4092×4092 quilt,66views · 18.409167mm per view · one tree · three rounds S→S→A · temporal, accumulation and denoising off · decoupled shading on. Both S rounds retain six neighbors and radius10. N/K labels count <b>N other views and K requested angular neighbors</b>. SSS uses six spatial neighbors in all rounds.</p>
<h2>Quality and timing</h2><div class="scroll"><table><tr><th>Configuration</th><th>Frame ms</th><th>RGB MSE</th><th>Rec.709 MSE</th><th>ms×RGB MSE</th><th>Incoming ρ</th><th>Angular output ρ,lag1</th><th>Horizontal output ρ,lag1</th></tr>{table}</table></div><img src="comparison.png" alt="Error and time-error product for all seven configurations"><img src="frontier.png" alt="Measured error versus complete-frame cost">
<p>Sixteen matched seeds are scored individually in linear HDR; no seed averaging before error evaluation. Primary emission is removed with the existing fixed mask. Full-quilt denominator includes black and emitter pixels. Each timing is the median of three process medians, with2s preconditioning,24warmup and16fenced frames. Capture, probes, profiling and readback are disabled during timing; all timing CVs are at most5%. Time×MSE is an efficiency proxy, not a rendered equal-time experiment.</p>
<h2>What each comparison establishes</h2><p><b>1/1 versus8/1</b> changes support at fixed one-neighbor count. <b>8/1→8/6→8/8</b> changes neighbor count at fixed support. <b>1/1→2/2→4/4→8/8</b> changes both support and count, so its gains cannot be attributed to widening alone. Different K values also change cost and the correctly normalized MIS/own-path mixture.</p><div class="scroll"><table><tr><th>Comparison (first minus second)</th><th>RGB MSE change</th><th>Adjusted95% interval</th><th>Seeds improved</th><th>Time×MSE change</th></tr>{contrasts}</table></div>
<p>All21 pairwise comparisons among seven configurations form one Bonferroni t(15) family per metric. RGB is primary; Rec.709 is secondary. Percentage bounds scale paired absolute-difference intervals by the observed control mean, not ratio confidence intervals. Independent reference-half sensitivity and all per-seed values are retained in the JSON. The predeclared practical-margin test for8/6→8/8 <b>{conclusion}</b>; it does not predict behavior beyond K8.</p>
<h2>Sampling, bounds and validation</h2><p>The sampler finds the complete in-bounds interval and centers/clamps an N+1-view window containing the target; it excludes the target and selects K distinct views uniformly without replacement. N=K exhausts the available support; path generation and earlier S rounds remain randomized. N1 follows the existing window convention: previous adjacent view when available, otherwise next. No same-view fallback, visibility gate or success-dependent refill is used.</p><table><tr><th>Configuration</th><th>In-bounds slots</th><th>Positive shifted contribution</th><th>Targets using fewer than K</th></tr>{diag}</table>
<p>Counts use the same deterministic sampled non-emitter surface targets across16seeds. Positive shifted contribution is not the same as a numerical transport check; zero can be physically correct. Per-view offset histograms, eligible counts and underfilled-count histograms are saved. Requested-K normalization and canonical compensation remain in force for missing geometric slots.</p>
<p>The private build updates host dispatch, active pair strides, selection, MIS and decoupled normalization together. Allocations retain the fixed pair budget. Strict reduced-resolution transport checks pass without relaxed tolerances. Native8/6 output reproduces the archived frame bitwise. Probe HDRs match uninstrumented quality images bitwise. Every sampled target's first two spatial rounds and SS input are bitwise identical across configurations. Weighted RGB terms reconstruct final non-emitter output within FP32 tolerance; the maximum absolute difference is {max(v['maxRGBOracleDifference'] for v in neighbors.values()):.3g}. The normal source and renderer binary were restored after the private build; interlaced rendering was not modified.</p>
<h2>Correlation</h2><img src="correlation.png" alt="Aligned angular and horizontal output noise correlation"><p>Incoming correlation measures shifted, source-weighted neighbors before MIS on a fixed interior surface cohort with at least8eligible other views. It is centered per target and slot across16seeds, retains zero contributions, and is not a literal independence test. K1 has no pair of neighbors: correlation is N/A. Source, shifted and weighted stages, RGB/Rec.709/Y601 variants and seed-jackknife intervals are saved.</p>
<p>Output correlation uses a geometry-only subset of the existing same-plane EPI and within-view pair sets. Each location is centered across seeds, removing static scene structure. Each lag uses fixed pairs across all arms; pairs can differ between lags. Full vertical results and exploratory seed-jackknife intervals are in the JSON.</p>
<h2>Representative images</h2><img src="view32-comparison.png" alt="Reference and all seven methods at view32"><p>View32,seed{SEEDS[0]}; common Reinhard and gamma1/2.2 display mapping. No denoising. Quality uses the entire linear-HDR quilt.</p><ul>{capturelinks}</ul>
<h2>Reference, reuse and compact retention</h2><p>Reference: <b>{quality['referenceSPP']:,}spp</b>, retaining the original independent16,384-spp batches. The pilot decision and any added independent batches are recorded. All16 old decoupled8/6 images are reused after native parity; all timings are fresh. No new matched-PT arms were run.</p><table><tr><th>Configuration</th><th>Reference noise / RGB RMSE</th><th>Reference noise / luminance RMSE</th></tr>{floor}</table><p>The primary RGB reference-noise gate≤5% passes for every arm. Luminance fractions are reported separately. No reference-noise subtraction is applied. Individual-seed metrics, per-view errors, compact pixel samples and compact reservoir probes are retained. After successful scoring, new nonrepresentative HDRs are removed; arbitrary later pixel-level analysis would require rerendering. Existing benchmark files were preserved.</p>
{correction_note}<p>{link(OUT/'plan.json','Recorded plan')} · {link(A/'summary.json','Summary and selected contrasts')} · {link(A/'quality.json','All paired quality comparisons')} · {link(OUT/'timings.json','Timing samples')} · {link(A/'neighbor-analysis.json','Neighbor diagnostics')} · {link(OUT/'validation.json','Validation')} · {link(OUT/'private-build.json','Private build provenance')}</p></html>'''
    (A/'report.html').write_text(body,encoding='utf-8')
    write(A/'report-metadata.json',dict(analyzerSHA256=sha(Path(__file__)),reportSHA256=sha(A/'report.html')))
    print('REPORT_READY',A/'report.html',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for flag in ['prepare','server','reuse','rescore-pilots','quality-summary','report']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--compact-probes',choices=list(ARMS));args=p.parse_args()
    if args.prepare:prepare()
    elif args.server:server()
    elif args.reuse:reuse()
    elif args.rescore_pilots:rescore_pilots()
    elif args.quality_summary:quality_summary()
    elif args.compact_probes:compact_probes(args.compact_probes)
    else:report()

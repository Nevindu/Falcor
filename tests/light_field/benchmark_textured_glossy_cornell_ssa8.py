"""Frozen textured glossy Cornell SSA8 vs time-matched PT; all output on D:."""
import argparse,copy,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read,write,sha,rgb,IGNORE
from analyze_quilt_schedules import paired

ROOT=b.ROOT;WORK=ROOT.parent
PRIOR=Path('D:/Falcor9-Benchmarks/cornell-textured-reference-views/20261108T214730801201Z')
TEMPLATE=ROOT/'build/lf-quilt-lambertian-support/20261029/schedule-decoupled/timing/SSA/0/settings.json'
SEEDS=[27182819+104729*i for i in range(16)]
W=np.array([.2126,.7152,.0722]);KEYS=['RGB','Rec709','RGBRelative','Rec709Relative']
OUT=None

class Experiment:
    def __init__(self):
        self.out=OUT
        if not (OUT/'manifest.json').exists():
            assert OUT.drive.upper()=='D:' and OUT.exists() and shutil.disk_usage(OUT).free>20*2**30
            expected=read(PRIOR/'manifest.json')['runtimeHashes'];assert runtime_hashes(PRIOR/'runtime')==expected
            shutil.copytree(PRIOR/'runtime',OUT/'runtime',ignore=IGNORE)
            shutil.copytree(PRIOR/'scenes',OUT/'scenes')
            for n in ['worker.py','calibration.json']:shutil.copy2(PRIOR/n,OUT/n)
            (OUT/'analysis').mkdir();(OUT/'scratch').mkdir()
            shader=(OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang').read_text()
            assert 'uint angularRoundMask = gQuiltDisk.viewCount - 1u;' in shader and 'scheduledDisk.pureEPI ? 9u : 1u' in shader
            plan=dict(scene='Textured glossy Cornell; StandardMaterial GGX plus Disney diffuse, roughness0.20,metallic0,IOR1.5; emission-only light',dimensions=[4092,4092],views=66,spacingMeters=.018409167,trees=1,schedule='SSA',rounds=3,spatialRadius=10,neighborsEachRound=6,angularOtherViewSupport=8,selection='Falcor disk for S, distinct in-bounds pure EPI for A',decoupledShading=True,temporal=False,denoising=False,imageAccumulation=False,bounces=6,RR=True,NEE=True,MIS=True,DIIncluded=True,shift='Hybrid',seeds=SEEDS,primaryEmission='Fixed geometry emitter mask zeroed; full-quilt denominator',metrics='Full-quilt RGB and Rec709 MSE/RMSE; relMSE=mean(((I-R)/(R+.01*mean(R)))^2). Aggregate mean per-seed MSE, then sqrt. Time products use mean MSE. Four Bonferroni paired t contrasts vs matched PT; upper bracket exploratory.',reference='Reused4096spp native reference after PT64 parity; independent equal halves, refine to max65536spp if any pilot noiseRMSE/errorRMSE>4.5%; final gate5%. No noise subtraction.',timing='Three rotated processes per arm before/after quality;2s precondition,24warmup,16fenced full frames, median of process medians; captures/profiling/readbacks off. Largest integer PT within budget and adjacent upper count.',retention='All native quality HDRs and per-seed absolute/relative scores retained for future rescoring.',runtime='Frozen texture-preview runtime, inherited schedule selector; no production edits')
            write(OUT/'plan.json',plan)
            paths=list((OUT/'scenes').rglob('*'))+[OUT/'worker.py',OUT/'calibration.json',OUT/'plan.json']
            write(OUT/'manifest.json',dict(runtimeHashes=expected,inputs={str(p.relative_to(OUT)):sha(p) for p in paths if p.is_file()},parentManifestSHA256=sha(PRIOR/'manifest.json'),controllerSHA256=sha(Path(__file__)),helperSHA256=sha(Path(b.__file__))))
            shutil.copy2(__file__,OUT/Path(__file__).name)
        self.manifest=read(OUT/'manifest.json');b.DEPLOY=OUT/'runtime'
        os.environ.update(TEMP=str(OUT/'scratch'),TMP=str(OUT/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    def progress(self,msg):print(msg,flush=True);write(OUT/'progress.json',dict(message=msg))
    def check_runtime(self):
        assert runtime_hashes(OUT/'runtime')==self.manifest['runtimeHashes']
        for n,h in self.manifest['inputs'].items():assert sha(OUT/n)==h,n
    def cfg(self,arm,phase,n=1,seeds=None,small=False,decoupled=True):
        c=copy.deepcopy(read(TEMPLATE));pt=arm!='SSA';c.pop('schedule',None)
        c.update(arm=arm,method='pt' if pt else 'reuse',phase=phase,materialKind='glossy',scene=str(OUT/'scenes/cornell_glossy_textured.pyscene'),seeds=SEEDS if seeds is None else seeds,dimensions=[352,192] if small else [4092,4092])
        o=c['options'];o.update(samplesPerPixel=n,useReSTIRPT=not pt)
        o['reSTIRPathTracingOptions'].update(useDecoupledShading=decoupled and not pt,useTemporalResampling=False)
        lf=o['lightFieldOptions'];lf.update(calibrationProfile=str(OUT/'calibration.json'),validateTransport=phase=='validation' and not pt)
        if pt:lf.update(neighbors='None',rounds=1,quiltViewCount=0)
        return c
    def launch(self,label,c):return b.Campaign.launch(self,label,c)
    def measure(self,label,arm,n):
        f=self.launch(label,self.cfg(arm,'timing',n,[]));return b.summarize([read(f/'timing.json')['samplesMs']])
    def rotate(self,label,n):
        arms=[('SSA',1),('pt',n),('upper',n+1)];runs={a:[] for a,_ in arms}
        for i in range(3):
            for a,k in arms[i:]+arms[:i]:
                f=self.launch(f'timing/{label}/{a}/{i}',self.cfg('SSA' if a=='SSA' else f'PT-{k}','timing',k,[]));runs[a].append(read(f/'timing.json')['samplesMs'])
        t={a:b.summarize(v) for a,v in runs.items()};assert all(v['processMedianCV']<=.05 for v in t.values())
        return t

def validate(e):
    if (OUT/'validation.json').exists():return
    f=e.launch('validation/SSA',e.cfg('SSA','validation',seeds=[713,714],small=True))
    g=e.launch('validation/coupled',e.cfg('SSA','validation',seeds=[713,714],small=True,decoupled=False))
    fails=[];scalar=[]
    for x,y in zip(read(f/'samples.json'),read(g/'samples.json')):
        s=x['statistics'];fails.append({k:s[k] for k in b.FAILURES if s[k]})
        assert s['reuseInverseTests']>0 and s['temporalDomains']==0 and s['reuseCandidateSlots']==6
        a=rgb(f/x['image']).astype('f8')@[.299,.587,.114];z=rgb(g/y['image']).astype('f8')@[.299,.587,.114]
        scalar.append(bool(np.allclose(a,z,rtol=5e-5,atol=2e-5)))
    assert all(scalar),'Decoupled scalar conservation failed'
    f=e.launch('parity/PT64',e.cfg('PT-64','quality',64,[410000007]))
    old=PRIOR/'glossy/quality';oldp=old/read(old/'samples.json')[0]['image'];newp=f/read(f/'samples.json')[0]['image']
    assert np.array_equal(rgb(oldp),rgb(newp)),'Reference runtime parity failed'
    write(OUT/'validation.json',dict(strictTransportPassed=not any(fails),failures=fails,scalarConservation=scalar,nativePT64Bitwise=True,provisional=any(fails),tolerancesUnchanged=True))

def refs(e,refine=False):
    p=OUT/'reference-level.json'
    if not p.exists():
        f=e.launch('reference/half1/batch0',e.cfg('PT-64','reference',64,[2500000000+7919*i for i in range(64)]))
        write(p,dict(spp=8192,halves=[[str(PRIOR/'glossy/reference')],[str(f)]]))
    elif refine:
        level=read(p);assert level['spp']<65536;count=len(level['halves'][0])
        for h in range(2):
            for j in range(count,2*count):
                seeds=[2000000000+500000000*h+1000000*j+7919*i for i in range(64)]
                f=e.launch(f'reference/half{h}/batch{j}',e.cfg('PT-64','reference',64,seeds));level['halves'][h].append(str(f))
        level['spp']*=2;write(p,level)
    level=read(p);halves=[];sets=[];inputs=[]
    for folders in level['halves']:
        acc=np.zeros((4092,4092,3),'f8');total=0;seeds=[]
        for folder in folders:
            folder=Path(folder);m=read(folder/'reference.json');p=folder/m['image'];acc+=rgb(p).astype('f8')*m['spp'];total+=m['spp'];seeds+=read(folder/'settings.json')['seeds'];inputs.append(dict(path=str(p),sha256=sha(p),spp=m['spp']))
        assert total*2==level['spp'] and len(seeds)==len(set(seeds));sets.append(set(seeds));halves.append(acc/total)
    assert not sets[0]&sets[1] and not (sets[0]|sets[1])&set(SEEDS)
    ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2
    mask=np.load(ROOT/'build/lf-quilt-lambertian-support/20261028/analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)
    assert np.max(abs(ref[mask]-[85,60,20]))<1e-5;ref[mask]=0;noise[mask]=0
    write(OUT/'reference-provenance.json',dict(spp=level['spp'],inputs=inputs,seedSetsDisjoint=True))
    return ref,noise,mask

def score(image,ref,mask):
    image=image.copy();image[mask]=0;eps=.01*ref.mean();epsy=.01*(ref@W).mean();s=np.zeros(4)
    for start in range(0,4092,64):
        r=ref[start:start+64];d=image[start:start+64].astype('f8')-r;y=d@W
        s+=[np.sum(d*d),np.sum(y*y),np.sum((d/(r+eps))**2),np.sum((y/(r@W+epsy))**2)]
    return dict(zip(KEYS,(s/np.array([ref.size,4092**2,ref.size,4092**2])).tolist()))

def quality(e,n,ref,noise,mask,pilot=False):
    results={};noiseScore=score(ref+noise,ref,mask)
    fingerprint=sha(OUT/'reference-provenance.json')
    for arm,k in [('SSA',1),(f'PT-{n}',n),(f'PT-{n+1}',n+1)]:
        records=[]
        for stage,seeds in [('pilot',SEEDS[:1])]+([] if pilot else [('quality',SEEDS[1:])]):
            f=e.launch(f'{stage}/{arm}',e.cfg(arm,'quality',k,seeds))
            for r in read(f/'samples.json'):
                p=f/r['image'];dest=OUT/f'analysis/scores/{arm}/{r["seed"]}.json'
                if dest.exists() and read(dest)['referenceFingerprint']==fingerprint:row=read(dest)
                else:
                    im=rgb(p);assert np.max(abs(im[mask]-[85,60,20]))<.002
                    row=dict(seed=r['seed'],metrics=score(im,ref,mask),source=dict(path=str(p),sha256=sha(p)),referenceFingerprint=fingerprint);write(dest,row)
                records.append(row)
        results[arm]=dict(perSeed=records,means={key:float(np.mean([r['metrics'][key] for r in records])) for key in KEYS})
    gate={a:{k:float(np.sqrt(noiseScore[k]/r['means'][k])) for k in KEYS} for a,r in results.items()}
    write(OUT/f'analysis/{"pilot" if pilot else "full"}-scores.json',dict(arms=results,referenceNoiseMSE=noiseScore,noiseRMSEFractions=gate))
    return results,gate

def report(results,t,n,gate):
    rows=[]
    for a,key in [('SSA','SSA'),(f'PT-{n}','pt'),(f'PT-{n+1}','upper')]:
        mse=results[a]['means'];ms=t[key]['medianMs'];rows.append(dict(arm=a,ms=ms,MSE=mse,RMSE={k:np.sqrt(v) for k,v in mse.items()},timeMSE={k:ms*v for k,v in mse.items()}))
    comparisons={k:paired([r['metrics'][k] for r in results['SSA']['perSeed']],[r['metrics'][k] for r in results[f'PT-{n}']['perSeed']],contrasts=4) for k in KEYS}
    val=read(OUT/'validation.json');summary=dict(rows=rows,comparisons=comparisons,noiseRMSEFractions=gate,validation=val,referenceSPP=read(OUT/'reference-level.json')['spp'],utilizationPercent=100*t['pt']['medianMs']/t['SSA']['medianMs'])
    write(OUT/'analysis/summary.json',summary)
    doc='<html><meta charset="utf-8"><title>Textured glossy Cornell SSA8 vs PT</title><style>body{font:17px system-ui;max-width:1250px;margin:30px auto}td,th{padding:10px;text-align:right;border-bottom:1px solid #ccc}img{max-width:100%}</style><h1>Textured glossy Cornell: SSA-8 vs matched PT</h1>'
    doc+='<p>4092×4092 Go quilt,66 views,18.409167mm spacing. One tree,SSA,6 neighbors per round,R10,8 other-view angular support. Decoupled shading on; temporal reuse, denoising and image accumulation off. Glossy dielectric reflectors: roughness0.20,metallic0,IOR1.5; emission-only light.16 paired seeds,primary emission excluded.</p>'
    doc+=f'<p>Reference {summary["referenceSPP"]} spp; independently seeded halves. PT{n} uses {summary["utilizationPercent"]:.2f}% of the budget; PT{n+1} is above budget. Times: median of3 rotated process medians,24warmup/16fenced frames,2s preconditioning,readbacks off. All error columns use sqrt(mean per-seed MSE). relRMSE=sqrt(mean(((I-R)/(R+.01*mean(R)))²)). RGB is component-wise; luminance is Rec709. No reference-noise subtraction.</p>'
    doc+='<p>'+('PROVISIONAL: strict transport validation failed; see validation.json.' if val['provisional'] else 'Reduced-resolution strict transport, decoupled scalar conservation and native PT reference-parity checks passed.')+'</p>'
    for absolute,relative in [('RGB','RGBRelative'),('Rec709','Rec709Relative')]:
        doc+=f'<h2>{absolute}</h2><table><tr><th>Method</th><th>ms</th><th>RMSE</th><th>relRMSE</th><th>ms×MSE</th><th>ms×relMSE</th></tr>'
        for r in rows:doc+=f'<tr><td>{r["arm"]}</td><td>{r["ms"]:.3f}</td><td>{r["RMSE"][absolute]:.6f}</td><td>{r["RMSE"][relative]:.6f}</td><td>{r["timeMSE"][absolute]:.6f}</td><td>{r["timeMSE"][relative]:.6f}</td></tr>'
        doc+='</table>'
    import html
    doc+='<h2>Paired comparisons</h2><pre>'+html.escape(__import__('json').dumps(comparisons,indent=2))+'</pre><p>Four joint Bonferroni95% intervals; percentage bounds scale absolute-difference intervals by baseline mean, not ratio intervals. PT upper bracket is exploratory. Full per-seed scores and reference-noise fractions are retained.</p><img src="view32.png"><p>View32,first seed;common Reinhard+gamma1/2.2 display.</p><p><a href="summary.json">Summary</a> · <a href="../plan.json">Protocol</a> · <a href="../validation.json">Validation</a> · <a href="../manifest.json">Provenance</a> · <a href="../matching.json">Timing</a> · <a href="full-scores.json">Per-seed errors</a></p>'
    (OUT/'analysis/report.html').write_text(doc,encoding='utf-8')

def run(e):
    validate(e)
    if not (OUT/'pre-matching.json').exists():
        target=e.measure('timing/pilot/SSA','SSA',1)['medianMs'];n=27;tested={}
        def pt(k):
            if k not in tested:tested[k]=e.measure(f'timing/pilot/PT-{k}',f'PT-{k}',k)['medianMs']
            return tested[k]
        for _ in range(40):
            if pt(n)>target:n-=1
            elif pt(n+1)<=target:n+=1
            else:break
            assert 1<=n<128
        for i in range(6):
            t=e.rotate(f'pre-{i}',n);write(OUT/f'pre-attempt-{i}.json',dict(spp=n,timing=t))
            if t['pt']['medianMs']<=t['SSA']['medianMs']<t['upper']['medianMs']:break
            n+=-1 if t['pt']['medianMs']>t['SSA']['medianMs'] else 1
        else:raise RuntimeError('Timing bracket unstable')
        write(OUT/'pre-matching.json',dict(spp=n,timing=t))
    pre=read(OUT/'pre-matching.json');n=pre['spp']
    ref,noise,mask=refs(e)
    for attempt in range(5):
        _,gate=quality(e,n,ref,noise,mask,True)
        while max(v for a in gate.values() for v in a.values())>.045 and read(OUT/'reference-level.json')['spp']<65536:
            e.progress('Refining reference for absolute and relative errors');del ref,noise;ref,noise,mask=refs(e,True);_,gate=quality(e,n,ref,noise,mask,True)
        results,gate=quality(e,n,ref,noise,mask)
        assert max(v for a in gate.values() for v in a.values())<=.05,'Final reference noise gate failed'
        t=e.rotate(f'post-{attempt}',n);write(OUT/f'post-attempt-{attempt}.json',dict(spp=n,timing=t))
        drift=abs(t['SSA']['medianMs']/pre['timing']['SSA']['medianMs']-1);assert drift<=.05,'Timing drift exceeds5%'
        if t['pt']['medianMs']<=t['SSA']['medianMs']<t['upper']['medianMs']:break
        n+=-1 if t['pt']['medianMs']>t['SSA']['medianMs'] else 1
    else:raise RuntimeError('Post timing bracket unstable')
    write(OUT/'matching.json',dict(spp=n,nextSpp=n+1,timing=t,drift=drift))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    view=32;ys=slice((5-view//11)*682,(6-view//11)*682);xs=slice(view%11*372,(view%11+1)*372)
    displayref=ref[ys,xs].copy();displayref[mask[ys,xs]]=[85,60,20]
    images=[displayref]+[rgb(r['perSeed'][0]['source']['path'])[ys,xs] for r in results.values()]
    fig,axes=plt.subplots(1,len(images),figsize=(12,6))
    for ax,x,name in zip(axes,images,['Reference']+list(results)):ax.imshow((x/(1+x))**(1/2.2));ax.set_title(name);ax.axis('off')
    fig.tight_layout();fig.savefig(OUT/'analysis/view32.png',dpi=150);plt.close(fig)
    report(results,t,n,gate);e.check_runtime()
    write(OUT/'completion.json',dict(complete=True,provisional=read(OUT/'validation.json')['provisional'],seeds=16,report=str(OUT/'analysis/report.html')))
    subprocess.run([sys.executable,str(WORK/'benchmarks/manage.py'),'refresh'],cwd=WORK,check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args();OUT=Path(args.out).resolve();run(Experiment())


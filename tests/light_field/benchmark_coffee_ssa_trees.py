"""One versus four initial RIS trees, fixed CoffeeMaker SSA coverage and fresh PT matching."""
import argparse
import copy
from pathlib import Path
import shutil
import numpy as np
import benchmark_coffee_ssa_rgb as c

b=c.b
BASE=c.OUT
OUT=c.ROOT.parent/'output/coffeemaker-ssa-investigation/tree-control'
RUNTIME=BASE/'runtime'
KEYS=c.s.KEYS


def cfg(arm,phase='quality',diagnostic=False):
    if arm.startswith('pt'):q=c.config(int(arm[2:]),phase,diagnostic)
    else:
        q=c.config('ssa',phase,diagnostic);q['options']['samplesPerPixel']=int(arm[1:])
    return q


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    parent=b.read(BASE/'manifest.json');assert b.hashes(RUNTIME)==parent['runtimeHashes']
    if (OUT/'manifest.json').exists():return
    shutil.copy2(BASE/'worker.py',OUT/'worker.py');shutil.copy2(__file__,OUT/'controller.py')
    b.write(OUT/'manifest.json',dict(camera=parent['camera'],runtime=str(RUNTIME),runtimeHashes=parent['runtimeHashes'],
        sceneInputs=parent['sceneInputs'],seeds=c.SEEDS,controllerSHA256=b.sha(__file__),workerSHA256=b.sha(OUT/'worker.py'),
        settings='Unchanged CoffeeMaker SSA except samplesPerPixel=1 or4 initial independent RIS trees, merged before the same three reuse rounds. Continuous Point, S6 S6 A6, common LuminanceRGB conditional shading, six bounces, RR OFF, original materials. Original frozen runtime, no defect repairs.',
        timing='Fresh three-process profiler-off timings for both tree counts and PT; largest integer PT count <= each budget; adjacent upper PT count also scored.',
        reference='Reuse original matching16384SPP; append independent chunks only if noise gate requires it.',
        correctnessLimitation='Eleven sampled admitted-map inverse failures are under separate investigation; no new transport change in this control.'))


def run(arm,phase='quality',i=None,diagnostic=False):
    q=cfg(arm,phase,diagnostic)
    # Exact saved quality can be reused because the frozen renderer is identical.
    saved=BASE/('ssa' if arm=='t1' else arm)/('diagnostic' if diagnostic else phase)
    if phase=='quality' and (saved/'completion.json').exists():
        assert b.read(saved/'settings.json')==q
        return saved
    return b.launch(arm+'/'+('diagnostic' if diagnostic else phase)+('' if i is None else f'-{i}'),q,runtime=RUNTIME)


def validate():
    dest=OUT/'validation.json'
    if dest.exists():assert b.read(dest)['passed'];return
    f=run('t4',diagnostic=True);r=b.read(f/'samples.json')[0]
    baseline=b.read(BASE/'ssa/diagnostic/samples.json')[0]
    ids=np.fromfile(r['neighbors']['path'],dtype='<u4');old=np.fromfile(baseline['neighbors']['path'],dtype='<u4')
    assert np.array_equal(ids,old), 'Tree count changed selected neighbour coverage'
    image=b.rgb(f/r['image']);path=r['neighbors']['path']
    conditional=np.fromfile(path+'.conditional-channel.f32',dtype='<f4').reshape(2560,1440,3)
    emission=np.fromfile(path+'.primary-emission.f32',dtype='<f4').reshape(2560,1440,3,4)
    retained=np.stack([emission[...,ch,ch] for ch in range(3)],-1)
    assert np.array_equal((conditional+retained).view('u4'),image.view('u4'))
    b.write(dest,dict(passed=True,selectedIDsIdenticalToOneTree=True,conditionalPhysicalResolveBitwise=True,
        samplesPerPixel=b.read(f/'effective-properties.json')['samplesPerPixel'],sampledIDs=int(ids.size)))


def timing(arm):
    values=[float(np.median(b.read(run(arm,'timing',i)/'timing.json')['samplesMs'])) for i in range(3)]
    return dict(ms=float(np.median(values)),processMedians=values)


def match():
    p=OUT/'matching.json'
    if p.exists():return b.read(p)
    for i in range(3):
        for arm in (('t1','t4') if i%2==0 else ('t4','t1')):run(arm,'timing',i)
    reuse={a:timing(a) for a in ('t1','t4')};pt={15:timing('pt15')};matched={}
    for arm in reuse:
        n=max(1,round(15*reuse[arm]['ms']/pt[15]['ms']))
        for _ in range(50):
            for k in (n,n+1):
                if k not in pt:pt[k]=timing('pt'+str(k))
            if pt[n]['ms']<=reuse[arm]['ms']<pt[n+1]['ms']:break
            n+=1 if pt[n+1]['ms']<=reuse[arm]['ms'] else -1
            assert 1<=n<=128
        else:raise RuntimeError('Unstable PT timing bracket')
        matched[arm]=n
    result=dict(reuse=reuse,pt=pt,matched=matched)
    b.write(p,result);return result


def reference(total):
    p=OUT/'reference.json'
    if p.exists() and b.read(p)['spp']>=total:return b.read(p)
    old=b.read(BASE/'reference.json')
    if total<=old['spp']:
        assert b.sha(old['path'])==old['sha256'];b.write(p,old);return old
    halves=[];inputs=[]
    for h in (0,1):
        acc=None
        for chunk in range(total//16384):
            existing=[x for x in old['inputs'] if x['half']==h and x['chunk']==chunk]
            if existing:
                info=existing[0];assert b.sha(info['path'])==info['sha256'];path=Path(info['path'])
            else:
                q=cfg('pt64','reference');q['seeds']=[900000000+h*200000000+chunk*2000000+i*10007 for i in range(128)]
                f=b.launch(f'reference/half-{h}-chunk-{chunk}',q,runtime=RUNTIME);path=f/b.read(f/'reference.json')['image']
                info=dict(path=str(path),sha256=b.sha(path),half=h,chunk=chunk,spp=8192)
            im=b.rgb(path).astype('f8');acc=im if acc is None else acc+im;inputs.append(info)
        halves.append(acc/(total//16384))
    ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2;den=ref+.01*ref.mean()
    path=OUT/f'reference-{total}.npy';np.save(path,ref)
    meta=dict(path=str(path),sha256=b.sha(path),spp=total,inputs=inputs,epsilon=float(.01*ref.mean()),
        noise=dict(RMSE=float(np.sqrt(np.mean(noise**2))),relRMSE=float(np.sqrt(np.mean((noise/den)**2))),MAPE=float(np.mean(abs(noise)/den))))
    b.write(p,meta);return meta


def analyze():
    m=b.read(OUT/'matching.json');meta=b.read(OUT/'reference.json');assert b.sha(meta['path'])==meta['sha256'];ref=np.load(meta['path'])
    idx=np.random.default_rng(20261102).integers(0,8,(20000,8));arms={}
    names=['t1','t4']+['pt'+str(n) for n in sorted({v+d for v in m['matched'].values() for d in (0,1)})]
    for name in names:
        f=run(name);rows=c.s.score(f,ref);tm=m['reuse'][name] if name[0]=='t' else m['pt'][name[2:]]
        errors={}
        for k in KEYS:
            v=np.array([r[k] for r in rows]);mean=float(v.mean())
            errors[k]=dict(mean=mean,bootstrap95=np.quantile(v[idx].mean(1),[.025,.975]).tolist(),
                timeError=tm['ms']/1000*mean**2,timeMeanSquaredError=tm['ms']/1000*float(np.mean(v*v)))
        arms[name]=dict(folder=str(f),frameMs=tm['ms'],processMedians=tm['processMedians'],perSeed=rows,errors=errors,
            referenceNoiseFractions={k:meta['noise'][k]/min(r[k] for r in rows) for k in KEYS})
        if name[0]=='t':
            pf=OUT/name/'profile/profile.json';profile=b.read(pf);st={}
            for k in ('LF neighbor selection','LF path shifts','LF reservoir gather'):
                values=np.array([v['records'] for n,v in profile['events'].items() if n.endswith('/'+k+'/gpu_time')]);assert values.size
                st[k]=float(np.median(values.sum(0)))
            arms[name]['gpuStageMedianMs']=st
    comps={}
    for a,z in [('t4','t1')]+[(a,'pt'+str(n+d)) for a,n in m['matched'].items() for d in (0,1)]:
        row={}
        for k in KEYS:
            x=np.array([r[k] for r in arms[a]['perSeed']]);y=np.array([r[k] for r in arms[z]['perSeed']])
            row[k]=dict(errorChangePercent=100*(float(x.mean()/y.mean())-1),
                pairedBootstrap95=np.quantile(100*(x[idx].mean(1)/y[idx].mean(1)-1),[.025,.975]).tolist(),
                timeErrorChangePercent=100*(arms[a]['errors'][k]['timeError']/arms[z]['errors'][k]['timeError']-1))
        comps[a+' vs '+z]=row
    result=dict(arms=arms,comparisons=comps,matching=m,reference=meta,
        referencePasses5Percent=max(v for a in arms.values() for v in a['referenceNoiseFractions'].values())<=.05,
        validation=b.read(OUT/'validation.json'),timeConvention='seconds * (mean per-seed error)^2',
        uncertainty='20000 paired seed bootstrap resamples; excludes timing/reference uncertainty',
        settings='Original CoffeeMaker transport, including unresolved rare inverse-map inconsistencies; no shader fix. Fixed SSA six neighbours, gate and coverage unchanged.')
    b.write(OUT/'results.json',result)
    print({n:dict(ms=a['frameMs'],errors={k:a['errors'][k]['mean'] for k in KEYS}) for n,a in arms.items()},flush=True)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true');ap.add_argument('--prepare',action='store_true');ap.add_argument('--analyze',action='store_true');a=ap.parse_args();b.OUT=OUT
    if a.analyze:analyze();return
    if not(a.run or a.prepare):ap.error('Explicit --run or --prepare required')
    prepare()
    if not a.run:return
    validate();run('t4');m=match()
    for n in sorted({v+d for v in m['matched'].values() for d in (0,1)}):run('pt'+str(n))
    for arm in ('t1','t4'):run(arm,'profile')
    total=16384
    while True:
        reference(total);r=analyze()
        if r['referencePasses5Percent'] or total>=131072:break
        total*=2
    assert b.hashes(RUNTIME)==b.read(OUT/'manifest.json')['runtimeHashes']
    b.status('Completed tree-count matched PT control',referenceSPP=total,referencePass=r['referencePasses5Percent'])

if __name__=='__main__':main()

"""Fixed-input final-A forks, then independent TSA controls. Native point motion.

Temporary full-resolution dumps are consumed before acknowledging the worker.
No fork output enters history. Clean production timing is a separate phase.
"""
import argparse, gc, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np
import benchmark_interlaced_temporal_motion as c
import diagnose_temporal_variance_ladder as ladder
import profile_interlaced_temporal as profile

OUT=c.OUT.parent/'temporal-final-pool-tsa'
N=1440*2560*3
SEEDS=ladder.SEEDS
VARIANTS=['band3','band6','band12','wide6','wide12']
RUNTIME_PREFIX='runtime-'
TAG=''
WORKER=r'''
runs=[]
fork=cfg['experiment']=='fork'
for seed in cfg['seeds']:
    pose(0);renderer.reset()
    for frame in range(36):
        if fork:renderer.captureLightFieldFinalFork(frame in [4,35])
        else:renderer.captureLightFieldVariance(frame in [4,35])
        dt=estimate(frame_seed(seed,frame),offset(frame))
        if frame not in [4,35]:continue
        label=f'seed-{seed}-frame-{frame}';path=out/(label+'.bin')
        info=dict(renderer.writeLightFieldFinalFork(str(path)) if fork else renderer.writeLightFieldVariance(str(path)))
        row=dict(seed=seed,frame=frame,path=str(path),metadata=info,elapsedMs=dt)
        if cfg.get('parity'):row['image']=capture(label)
        save(label+'.ready.json',row)
        deadline=time.monotonic()+1200
        while not (out/(label+'.ack')).exists():
            if time.monotonic()>deadline:raise RuntimeError('Consumer timeout')
            time.sleep(.1)
        runs.append(row);save('trajectories.json',runs)
save('completion.json',dict(complete=True));exit()
'''

def prepare():
    OUT.mkdir(exist_ok=True);(OUT/'campaign').mkdir(exist_ok=True)
    for dst in [OUT,OUT/'campaign']:
        shutil.copy2(c.OUT/'campaign/coffee-camera-right-validated.json',dst/'coffee-camera-right-validated.json')
    prefix=(c.ROOT/'tests/light_field/render_interlaced_temporal_motion.py').read_text().split('\nif reference:\n    pose(',1)[0]
    (OUT/'worker.py').write_text(prefix+WORKER)
    (OUT/'profile-worker.py').write_text(prefix+profile.TAIL)
    if (OUT/'manifest.json').exists():return
    hashes={}
    for scene in c.SOURCES:
        dst=OUT/('runtime-'+scene)
        shutil.copytree(ladder.FAST/('runtime-final-'+scene),dst,ignore=c.b.IGNORE)
        shutil.copy2(c.b.DEPLOY/'plugins/PathTracer.dll',dst/'plugins/PathTracer.dll')
        for name in ['LFEPIDirect.slang','LFNeighbors.slang','LFReuse.cs.slang','LFVarianceProbe.cs.slang','LFFinalPoolProbe.cs.slang']:
            shutil.copy2(c.ROOT/'Source/Modules/ReSTIRPathTracing'/name,dst/'shaders/ReSTIRPathTracing'/name)
        hashes[scene]=c.b.hashes(dst)
    c.b.write(OUT/'manifest.json',dict(runtimeHashes=hashes,seeds=SEEDS,checkpoints=[4,35],variants=VARIANTS,
        settings='Native Continuous Point; original diffuse Cornell and original-material CoffeeMaker; 1 tree; common luminance target; primary emission separated, DI reused; current native per-view baseline; camera-right 1 mm/frame; SA30 temporal lookup, history cap20.',
        fork='Each checkpoint executes five final-A variants from identical pre-A inputs. All real forward/reverse shifts and visibility remain. Only baseline S6/S6/A6 enters output/history. Original band V4,Rx8,Ry1; wide band full view cone,Rx1,Ry3; uniform distinct sampling.',
        tsa='T/S6/A6 versus T/S6/S6/A6. Final A uses logical RNG round2 in both. Removed S2 is zero in ladder stage3.',
        timing='Fork GPU timings include select/shift/merge, exclude read-only probe; all forks compile12 slots. Clean production timing reported separately, never inferred by subtracting fork timings.',
        uncertainty='16 paired trajectory seeds. Sampled init-seed equality is an ancestry proxy; weight concentration is not statistical effective sample size. No independence or 1/n variance law assumed.',
        metric='Physical-subpixel full-light RMSE/relRMSE/MAPE with eps=.01mean(reference); t*(mean seed error)^2, ms. References reused65536SPP at same poses.'))

def config(scene,kind):
    cfg=c.config(scene,'sa30','quality');cfg.update(experiment=kind,seeds=SEEDS)
    lf=cfg['options']['lightFieldOptions']
    if kind.startswith('tsa'):
        lf.update(rounds=2,epiDirectSpatialRounds=1,epiDirectFinalSeedRound=2)
    if kind.endswith('12'):lf['epiDirectFinalNeighbors']=12
    if kind.endswith('3'):lf['epiDirectFinalNeighbors']=3
    return cfg

def remove_owned(path):
    path=Path(path).resolve();assert path.is_relative_to(OUT.resolve()) and path.is_file();path.unlink()

def consume(scene,kind,row,parity):
    path=Path(row['path']);meta=row['metadata'];assert meta['targetCount']==N
    e=np.fromfile(str(path)+'.emission.f32','<f4');actual=np.fromfile(str(path)+'.conditional.f32','<f4')
    raw=np.fromfile(path,'<f4').reshape(5,N,4 if kind=='fork' else 2)
    assert np.isfinite(raw).all() and (raw>=0).all()
    ac=raw[:,:,:2].copy() if kind=='fork' else raw
    check=dict(seed=row['seed'],frame=row['frame'],metadata=meta)
    if parity:check['stageSHA256']=[hashlib.sha256(x.tobytes()).hexdigest() for x in ac]
    if kind=='fork':
        assert all(meta['probeMismatches'+str(v)]==0 for v in range(5)),meta
        samples=np.fromfile(str(path)+'.samples.f32','<f4').reshape(5,meta['sampleCount'],13,4)
        check['fill']={v:dict(mean=float(raw[i,:,2].mean(dtype='f8')),fullFraction=float(np.mean(raw[i,:,2]==[3,6,12,6,12][i])),
            concentration=float(raw[i,:,3].mean(dtype='f8'))) for i,v in enumerate(VARIANTS)}
        check['baselineDifferentComponents']=int(np.count_nonzero(ac[1,:,1].view('u4')!=actual.view('u4')))
        assert check['baselineDifferentComponents']==0,check
        remove_owned(str(path)+'.samples.f32')
    else:
        samples=None
        assert np.array_equal(ac[4,:,1].view('u4'),actual.view('u4')),'Conditional probe mismatch'
    if parity:
        image=c.b.rgb(path.parent/row['image']).reshape(-1)
        assert np.array_equal(image.view('u4'),(actual+e).astype('f4').view('u4'))
        if kind=='fork':
            old=c.OUT/'campaign'/scene/'sa30/quality'
            run=next(x for x in c.b.read(old/'trajectories.json') if x['seed']==row['seed'])
            saved=next(x for x in run['frames'] if x['frame']==row['frame'])
            base=c.b.rgb(old/saved['image']).reshape(-1)
            check['previousImageDifferences']=int(np.count_nonzero(base.view('u4')!=image.view('u4')))
            assert check['previousImageDifferences']==0,check
    for suffix in ['', '.emission.f32','.conditional.f32']:remove_owned(str(path)+suffix)
    c.b.write(path.with_suffix('.check.json'),check);path.with_suffix('.ack').write_text('consumed')
    return ac,e,samples,check

def sample_analysis(items):
    x=np.stack(items);w=x[:,:,:,:,0].astype('f8');r=x[:,:,:,:,1].astype('f8')
    total=w.sum(-1,keepdims=True);p=np.divide(w,total,out=np.zeros_like(w),where=total>0);z=p*r
    diagonal=z.var(0,ddof=1).sum(-1);vr=z.sum(-1).var(0,ddof=1)
    seeds=x[:,:,:,:,2].view('u4');active=w>0
    duplicate=np.zeros(active.shape[:-1],bool)
    for i in range(13):
        for j in range(i):duplicate|=(active[:,:,:,i]&active[:,:,:,j]&(seeds[:,:,:,i]==seeds[:,:,:,j]))
    return {v:dict(sampledTargets=x.shape[2],ratioVariance=float(vr[i].mean()),sumSlotVariances=float(diagonal[i].mean()),
        crossSlotCovariance=float((vr[i]-diagonal[i]).mean()),sharedInitSeedFraction=float(duplicate[:,i].mean()),
        positiveInputs=float(active[:,i].sum(-1).mean())) for i,v in enumerate(VARIANTS)}

def run(scene,kind,parity=False):
    folder=OUT/'campaign'/scene/(kind+TAG+('-parity' if parity else '-quality'))
    if (folder/'summary.json').exists():return
    assert not folder.exists(),f'Inspect incomplete run: {folder}'
    folder.mkdir(parents=True);cfg=config(scene,kind);cfg.update(parity=parity,seeds=SEEDS[:2] if parity else SEEDS)
    c.b.write(folder/'settings.json',cfg)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_'))}
    env.update(LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),LF_EQUAL_TIME_OUTPUT=str(folder),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    env['LF_FINAL_A_FORK' if kind=='fork' else 'LF_TEMPORAL_VARIANCE_DIAGNOSTICS']='1'
    arrays={4:[],35:[]};samples={4:[],35:[]};emission={};checks=[];seen=set();start=time.monotonic()
    with (folder/'process.log').open('w') as log:
        child=subprocess.Popen([str(OUT/(RUNTIME_PREFIX+scene)/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                for ready in sorted(folder.glob('*.ready.json')):
                    if ready in seen:continue
                    try:row=c.b.read(ready)
                    except json.JSONDecodeError:continue
                    ac,e,s,check=consume(scene,kind,row,parity);frame=row['frame']
                    if frame in emission:assert np.array_equal(emission[frame],e)
                    else:emission[frame]=e
                    if not parity:
                        arrays[frame].append(ac)
                        if s is not None:samples[frame].append(s)
                    checks.append(check);seen.add(ready)
                    c.b.write(OUT/'progress.json',dict(scene=scene,kind=kind,parity=parity,checkpoints=len(seen),total=2*len(cfg['seeds'])))
                    print('CHECKPOINT',scene,kind,parity,len(seen),flush=True)
                assert time.monotonic()-start<10800
                time.sleep(.2)
        except BaseException:
            child.terminate();child.wait(timeout=60);raise
    assert child.returncode==0 and (folder/'completion.json').exists(),(folder,child.returncode)
    assert len(seen)==2*len(cfg['seeds'])
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace')
    summary=dict(scene=scene,kind=kind,parity=parity,checks=checks,seconds=time.monotonic()-start,frames={})
    if not parity:
        ladder.STAGES=VARIANTS if kind=='fork' else ['fresh','T','S1','absent-S2' if kind.startswith('tsa') else 'S2','A']
        for frame in [4,35]:
            stages=[4] if kind in ['tssa12','tsa12'] else [0,1,2,4] if kind.startswith('tsa') else None
            summary['frames'][str(frame)]=ladder.analyze(scene,kind,frame,arrays[frame],emission[frame],folder,stages=stages)
            if samples[frame]:summary['frames'][str(frame)]['diversity']=sample_analysis(samples[frame])
            arrays[frame].clear();samples[frame].clear();gc.collect()
    c.b.write(folder/'summary.json',summary)

def timing(scene,kind,repeat):
    folder=OUT/'campaign'/scene/f'{kind}{TAG}-timing-{repeat}'
    if (folder/'completion.json').exists():return
    assert not folder.exists(),folder
    folder.mkdir(parents=True);cfg=config(scene,kind)
    cfg.update(phase='profile',split=False,validateImages=False,seeds=[SEEDS[repeat]])
    cfg['options']['lightFieldOptions']['profileReuseStages']=True
    c.b.write(folder/'settings.json',cfg)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_'))}
    env.update(LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),LF_EQUAL_TIME_OUTPUT=str(folder),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    with (folder/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/(RUNTIME_PREFIX+scene)/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'profile-worker.py')],cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),folder
    print('TIMED',scene,kind,repeat,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','parity','quality','timing'],required=True);p.add_argument('--scene',choices=list(c.SOURCES));p.add_argument('--kind',default='fork');a=p.parse_args()
    prepare()
    for scene in ([a.scene] if a.scene else c.SOURCES):
        if a.phase in ['parity','quality']:run(scene,a.kind,a.phase=='parity')
        elif a.phase=='timing':
            for repeat in range(3):timing(scene,a.kind,repeat)
    print('DONE',a.phase,a.kind,flush=True)

if __name__=='__main__':main()

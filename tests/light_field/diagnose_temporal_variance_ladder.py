"""Native, read-only SSA/TSSA variance ladder. Streams checkpoint dumps; no PT renders.

Run --prepare, --parity, then --run. Full-target arrays live in RAM one arm at a
time. Retained systematic samples are for inspection, not the reported means.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import benchmark_interlaced_temporal_motion as c

OUT=c.OUT.parent/'temporal-variance-ladder'
FAST=OUT.parent/'temporal-point-fast-paths'
STAGES=['fresh','T','S1','S2','A']
SEEDS=[27182819+104729*i for i in range(16)]
TARGETS=1440*2560*3

WORKER=r'''
runs=[]
for ri,seed in enumerate(cfg['seeds']):
    pose(0);renderer.reset()
    for frame in range(36):
        renderer.captureLightFieldVariance(frame in [4,35])
        dt=estimate(frame_seed(seed,frame),offset(frame))
        if frame not in [4,35]:continue
        label=f'seed-{seed}-frame-{frame}'
        path=out/(label+'.bin')
        info=dict(renderer.writeLightFieldVariance(str(path)))
        row=dict(seed=seed,frame=frame,path=str(path),metadata=info,elapsedMs=dt)
        if cfg.get('parity',False):row['image']=capture(label)
        save(label+'.ready.json',row)
        deadline=time.monotonic()+900
        while not (out/(label+'.ack')).exists():
            if time.monotonic()>deadline:raise RuntimeError('Diagnostic consumer timed out')
            time.sleep(.1)
        runs.append(row);save('trajectories.json',runs)
renderer.captureLightFieldVariance(False)
save('completion.json',dict(complete=True));exit()
'''

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    shutil.copy2(c.OUT/'campaign/coffee-camera-right-validated.json',OUT/'coffee-camera-right-validated.json')
    path=OUT/'manifest.json'
    if path.exists():
        m=c.b.read(path)
        for scene in c.SOURCES:assert c.b.hashes(OUT/('runtime-'+scene))==m['runtimeHashes'][scene]
        return
    prefix=(c.ROOT/'tests/light_field/render_interlaced_temporal_motion.py').read_text().split('\nif reference:\n    pose(')[0]
    (OUT/'worker.py').write_text(prefix+WORKER)
    hashes={}
    for scene in c.SOURCES:
        dst=OUT/('runtime-'+scene)
        shutil.copytree(FAST/('runtime-final-'+scene),dst,ignore=c.b.IGNORE)
        shutil.copy2(c.b.DEPLOY/'plugins/PathTracer.dll',dst/'plugins/PathTracer.dll')
        shutil.copy2(c.ROOT/'Source/Modules/ReSTIRPathTracing/LFVarianceProbe.cs.slang',dst/'shaders/ReSTIRPathTracing/LFVarianceProbe.cs.slang')
        hashes[scene]=c.b.hashes(dst)
    (OUT/'campaign').mkdir(exist_ok=True)
    shutil.copy2(c.OUT/'campaign/coffee-camera-right-validated.json',OUT/'campaign/coffee-camera-right-validated.json')
    c.b.write(path,dict(runtimeHashes=hashes,seeds=SEEDS,checkpoints=[4,35],stages=STAGES,
        settings='Native Continuous Point, full sampling, 1 tree S6/S6/A6, common luminance target, separated primary emission, DI reused; original temporal campaign scenes/camera-right motion/baselines. Current validated point fast paths. Read-only auxiliary passes at checkpoint frames only.',
        normalization='Fresh normalized reservoir; T sum of two actual MIS merge weights without slot divisor; S/A sum of actual MIS/categorical/Jacobian weights divided by available-neighbor count+1.',
        variance='At each fixed physical target across independent trajectory seeds. rho=C/A when A>0, otherwise rho=0. Sample variances and covariance use n-1. Delta coefficients use sample means. Exact nonlinear remainder=Var(C)-delta sum.',
        memory='Full native arrays in RAM, temporary GPU dumps consumed and unlinked before continuing. Retain 1/64-pixel systematic raw sample only; all reported aggregates use all targets.',
        uncertainty='Paired trajectory bootstrap for stage error comparisons. Variance decomposition is descriptive with 16 trajectories; pixels are not independent replicates.',
        workerSHA256=c.b.sha(OUT/'worker.py')))

def consume(scene,arm,row,parity):
    path=Path(row['path']);n=row['metadata']['targetCount'];assert n==TARGETS
    data=np.fromfile(path,'<f4').reshape(5,n,2)
    emission=np.fromfile(str(path)+'.emission.f32','<f4')
    actual=np.fromfile(str(path)+'.conditional.f32','<f4')
    assert np.isfinite(data).all() and np.isfinite(emission).all()
    assert (data>=0).all()
    delta=data[-1,:,1]-actual
    check=dict(scene=scene,arm=arm,seed=row['seed'],frame=row['frame'],
        freshSHA256=hashlib.sha256(data[0].tobytes()).hexdigest(),
        emissionSHA256=hashlib.sha256(emission.tobytes()).hexdigest(),
        probeDifferentComponents=int(np.count_nonzero(data[-1,:,1].view('u4')!=actual.view('u4'))),
        probeMaxAbsDifference=float(np.max(abs(delta))))
    assert np.array_equal(data[-1,:,1].view('u4'),actual.view('u4')),check
    assert not np.any((data[:,:,0]==0)&(data[:,:,1]!=0)), 'Nonzero C at zero A'
    if arm=='off':assert np.array_equal(data[0],data[1])
    if parity:
        image=c.b.rgb(path.parent/row['image']).reshape(-1)
        resolved=(actual+emission).astype('f4')
        check['resolveDifferentComponents']=int(np.count_nonzero(image.view('u4')!=resolved.view('u4')))
        assert np.array_equal(image.view('u4'),resolved.view('u4')),check
        oldfolder=c.OUT/'campaign'/scene/arm/'quality'
        run=next(x for x in c.b.read(oldfolder/'trajectories.json') if x['seed']==row['seed'])
        old=next(x for x in run['frames'] if x['frame']==row['frame'])
        baseline=c.b.rgb(oldfolder/old['image']).reshape(-1)
        check['baselineDifferentComponents']=int(np.count_nonzero(image.view('u4')!=baseline.view('u4')))
        assert np.array_equal(image.view('u4'),baseline.view('u4')),check
    for suffix in ['', '.emission.f32','.conditional.f32']:
        owned=Path(str(path)+suffix).resolve()
        assert owned.is_relative_to(OUT.resolve()) and owned.is_file()
        owned.unlink()
    path.with_suffix('.ack').write_text('validated and consumed')
    c.b.write(path.with_suffix('.check.json'),check)
    return data,emission,check

def launch(scene,arm,parity=False):
    folder=OUT/'campaign'/scene/(arm+('-parity' if parity else '-variance'))
    if (folder/'summary.json').exists():return c.b.read(folder/'summary.json')
    assert not folder.exists(),f'Inspect incomplete diagnostic run: {folder}'
    folder.mkdir(parents=True)
    cfg=c.config(scene,arm,'quality');cfg.update(seeds=SEEDS[:2] if parity else SEEDS,parity=parity)
    c.b.write(folder/'settings.json',cfg)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_'))}
    env.update(LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),LF_EQUAL_TIME_OUTPUT=str(folder),
        LF_TEMPORAL_VARIANCE_DIAGNOSTICS='1',FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    arrays={4:[],35:[]};emissions={};checks=[];seen=set();start=time.monotonic()
    with (folder/'process.log').open('w') as log:
        child=subprocess.Popen([str(OUT/('runtime-'+scene)/'Mogwai.exe'),'--headless','--device-type','d3d12',
            '--script',str(OUT/'worker.py')],cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                for ready in sorted(folder.glob('*.ready.json')):
                    if ready in seen:continue
                    try:row=c.b.read(ready)
                    except json.JSONDecodeError:continue
                    data,e,check=consume(scene,arm,row,parity)
                    frame=row['frame']
                    if frame in emissions:assert np.array_equal(emissions[frame],e),'Point emission changed across seeds'
                    else:emissions[frame]=e
                    if not parity:arrays[frame].append(data)
                    checks.append(check);seen.add(ready)
                    c.b.write(OUT/'progress.json',dict(scene=scene,arm=arm,parity=parity,checkpoints=len(seen),total=2*len(cfg['seeds'])))
                    print('CHECKPOINT',scene,arm,parity,len(seen),flush=True)
                assert time.monotonic()-start<10800,'Diagnostic run exceeded three hours'
                time.sleep(.2)
        except BaseException:
            child.terminate();child.wait(timeout=60);raise
    assert child.returncode==0 and (folder/'completion.json').exists(),(folder,child.returncode)
    assert len(seen)==2*len(cfg['seeds'])
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace')
    summary=dict(scene=scene,arm=arm,parity=parity,checks=checks,seconds=time.monotonic()-start)
    if not parity:
        summary['frames']={}
        for frame in [4,35]:
            summary['frames'][str(frame)]=analyze(scene,arm,frame,arrays[frame],emissions[frame],folder)
            arrays[frame].clear();gc.collect()
    c.b.write(folder/'summary.json',summary)
    return summary

def analyze(scene,arm,frame,arrays,emission,folder,stages=None):
    n=len(arrays);assert n==16
    refpath=c.OUT/'campaign'/scene/'references'/f'frame-{frame}-65536.npy'
    reference=np.load(refpath).reshape(-1).astype('f8');eps=.01*reference.mean()
    # Preserve all three physical channels of one in 64 panel pixels for inspection.
    sample=np.arange(0,TARGETS//3,64)*3
    ids=(sample[:,None]+np.arange(3)).reshape(-1)
    np.savez(folder/f'frame-{frame}-inspection.npz',ids=ids,seeds=SEEDS,
        AC=np.stack([x[:,ids] for x in arrays]),emission=emission[ids],reference=reference[ids])
    rows=[]
    for stage in (range(5) if stages is None else stages):
        sums=np.zeros((6,14),'f8');counts=np.zeros(6,'i8');metric=np.zeros((n,3),'f8')
        gram=np.zeros((n,n),'f8');relativeGram=np.zeros((n,n),'f8')
        means_err=np.zeros(3,'f8');allpositive=0;mixed=0;allzero=0;zerodraws=0;maxClosure=0.
        for lo in range(0,TARGETS,196608):
            hi=min(TARGETS,lo+196608)
            x=np.stack([z[stage,lo:hi] for z in arrays]).astype('f8')
            A=x[:,:,0];C=x[:,:,1];R=np.divide(C,A,out=np.zeros_like(C),where=A>0)
            a=A.mean(0);r=R.mean(0);cc=C.mean(0)
            X=A-a;Z=R-r
            va=np.sum(X*X,axis=0)/(n-1);vr=np.sum(Z*Z,axis=0)/(n-1)
            cov=np.sum(X*Z,axis=0)/(n-1);vc=np.var(C,axis=0,ddof=1)
            norm=r*r*va;color=a*a*vr;cross=2*a*r*cov;remainder=vc-norm-color-cross
            Q=X*Z;Q-=Q.mean(0);L=r*X+a*Z
            productVar=np.sum(Q*Q,axis=0)/(n-1)
            productCross=2*np.sum(L*Q,axis=0)/(n-1)
            scale=vc+np.abs(norm)+np.abs(color)+np.abs(cross)+1.e-12
            closure=np.abs(remainder-productVar-productCross)/scale
            maxClosure=max(maxClosure,float(closure.max()))
            assert np.all(closure<1.e-8),'Product variance identity failed'
            positive=(A>0).sum(0);allpositive+=int(np.count_nonzero(positive==n));mixed+=int(np.count_nonzero((positive>0)&(positive<n)))
            allzero+=int(np.count_nonzero(positive==0));zerodraws+=int(np.count_nonzero(A==0))
            den=reference[lo:hi]+eps
            gram+=C@C.T
            relative=C/den
            relativeGram+=relative@relative.T
            fields=np.stack([vc,norm,color,cross,remainder,va,vr,cov,a,r,vc/(den*den),np.abs(remainder),productVar,productCross])
            masks=[np.ones(hi-lo,bool)]+[(np.arange(lo,hi)%3)==ch for ch in range(3)]+[positive==n,(positive>0)&(positive<n)]
            for j,mask in enumerate(masks):sums[j]+=fields[:,mask].sum(1);counts[j]+=mask.sum()
            err=C+emission[lo:hi]-reference[lo:hi]
            metric[:,0]+=(err*err).sum(1);metric[:,1]+=((err/den)**2).sum(1);metric[:,2]+=(np.abs(err)/den).sum(1)
            me=cc+emission[lo:hi]-reference[lo:hi]
            means_err+=np.array([(me*me).sum(),((me/den)**2).sum(),(abs(me)/den).sum()])
        metric/=TARGETS;metric[:,:2]=np.sqrt(metric[:,:2]);means_err/=TARGETS;means_err[:2]=np.sqrt(means_err[:2])
        names=['varianceC','amplitudeTerm','ratioTerm','covarianceTerm','nonlinearRemainder','varianceA','varianceRho','covarianceARho','meanA','meanRho','relativeVarianceC','meanAbsNonlinearRemainder','productVariance','linearProductCovariance']
        group={name:dict(targetCount=int(counts[i]),**dict(zip(names,(sums[i]/max(1,counts[i])).tolist()))) for i,name in enumerate(['all','R','G','B','positiveAtEverySeed','mixedSupport'])}
        rows.append(dict(stage=STAGES[stage],groups=group,perSeedMetrics=[dict(seed=seed,**dict(zip(c.KEYS,values.tolist()))) for seed,values in zip(SEEDS,metric)],
            gramC=(gram/TARGETS).tolist(),gramRelativeC=(relativeGram/TARGETS).tolist(),
            meanMetrics=dict(zip(c.KEYS,metric.mean(0).tolist())),ensembleMeanMetrics=dict(zip(c.KEYS,means_err.tolist())),
            maxScaledProductIdentityError=maxClosure,
            zeroHandling=dict(convention='rho=0 at A=0; no seeds omitted',allPositiveTargets=allpositive,mixedSupportTargets=mixed,allZeroTargets=allzero,zeroDrawFraction=zerodraws/(n*TARGETS))))
        print('ANALYZED',scene,arm,frame,STAGES[stage],rows[-1]['meanMetrics'],flush=True)
    return dict(reference=str(refpath),referenceSHA256=c.b.sha(refpath),epsilon=eps,seedCount=n,targetCount=TARGETS,stages=rows,emissionSeedIndependent=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--parity',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--scene');p.add_argument('--arm');a=p.parse_args()
    prepare()
    for scene in ([a.scene] if a.scene else c.SOURCES):
        for arm in ([a.arm] if a.arm else ['off','profile18','sa30']):
            if a.parity:launch(scene,arm,True)
            if a.run:
                assert (OUT/'campaign'/scene/(arm+'-parity')/'summary.json').exists(),'Parity must pass first'
                launch(scene,arm)
    c.b.write(OUT/'progress.json',dict(complete=True,phase='run' if a.run else 'parity' if a.parity else 'prepare'))

if __name__=='__main__':main()

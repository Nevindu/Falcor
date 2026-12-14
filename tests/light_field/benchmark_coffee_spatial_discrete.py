"""Authorized point-camera control: CoffeeMaker Continuous versus DiscreteNominal.

One tree, one S3 pass, no temporal reuse. PT1 controls and separate references.
All new files are written to an explicitly registered D: benchmark directory.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import benchmark_interlaced_ts3_equal_time as ts

b=ts.b
ROOT=b.ROOT
OLD=Path('D:/Falcor9-Benchmarks/coffee-interlaced-ts3-equal-time/20261103T182552929455Z')
MODES=['Continuous','DiscreteNominal']
SEEDS=[(27182819+104729*i+15485863*35)%2**32 for i in range(16)]
KEYS=['RMSE','relRMSE','MAPE']
OUT=None

TAIL=r'''
pose(cfg['poseMM']);device.wait()
def draw(seed):
    renderer.fixedSeed=seed
    start=time.perf_counter();m.renderFrame();device.wait()
    return 1000*(time.perf_counter()-start)
started=time.perf_counter();i=0
while time.perf_counter()-started<2 or i<16:
    draw(700000+7919*i);i+=1
if reference:
    accumulator.reset();times=[]
    for i,seed in enumerate(cfg['seeds']):
        times.append(draw(seed))
        save('progress.json',dict(completed=i+1,total=len(cfg['seeds'])))
    save('reference.json',dict(image=capture('reference'),spp=len(times)*cfg['options']['samplesPerPixel'],
        frames=len(times),poseMM=cfg['poseMM'],cameraPosition=xyz(camera.position),renderMs=sum(times)))
elif cfg['phase']=='timing':
    renderer.reset();samples=[]
    for i in range(40):samples.append(draw(810000000+104729*i+cfg['timingSeed']))
    save('timing.json',dict(samplesMs=samples[8:],profilerEnabled=False,captureEnabled=False,statisticsReadback=False))
else:
    samples=[]
    for i,seed in enumerate(cfg['seeds']):
        renderer.reset();dt=draw(seed)
        row=dict(seed=seed,elapsedMs=dt,image=capture(f'sample-{i:02d}'))
        if cfg['phase']=='diagnostics':
            row['statistics']=renderer.readLightFieldStatistics()
            if cfg['options']['lightFieldOptions']['neighborDiagnosticSamples']:
                row['neighbors']=renderer.writeLightFieldNeighborSelections(str(out/f'neighbors-{i}.u32'))
        samples.append(row);save('samples.json',samples)
        save('progress.json',dict(completed=i+1,total=len(cfg['seeds'])))
save('final-camera.json',dict(position=xyz(camera.position),target=xyz(camera.target),right=xyz(right)))
save('completion.json',dict(complete=True));print('SPATIAL_DISCRETE_DONE',flush=True);exit()
'''

def config(mode,arm,phase,spp=1,seeds=None):
    c=b.read(OLD/'campaign/coffee'/('ts31-quality' if arm=='s3' else 'pt6-quality')/'settings.json')
    c.update(phase=phase,arm=arm,mode=mode,poseMM=32.,seeds=SEEDS if seeds is None else seeds,timingSeed=0)
    o=c['options'];o['samplesPerPixel']=spp;o['useReSTIRPT']=arm=='s3'
    o['reSTIRPathTracingOptions']['useTemporalResampling']=False
    lf=o['lightFieldOptions'];lf.update(calibrationProfile=str(OUT/'calibration.json'),interlacedViewMode=mode,
        temporalLookup='Exhaustive',measureReuseSuccess=phase=='diagnostics',neighborDiagnosticSamples=8192 if phase=='diagnostics' and arm=='s3' else 0)
    return c

def prepare():
    assert OUT.drive.lower()=='d:' and (OUT/'benchmark-registration.json').exists()
    if (OUT/'manifest.json').exists():audit();return
    assert shutil.disk_usage(OUT).free>25*2**30
    old=b.read(OLD/'manifest.json');assert b.hashes(OLD/'runtime')==old['runtimeHashes']
    shutil.copytree(OLD/'runtime',OUT/'runtime',ignore=b.IGNORE)
    shutil.copy2(OLD/'calibration.json',OUT/'calibration.json')
    worker=(OLD/'worker.py').read_text()
    begin=worker.index("if cfg['sceneName']=='coffee' and cfg['phase']!='validation':")
    end=worker.index('\ndef save(',begin)
    worker=worker[:begin]+worker[end:]
    worker=worker.split('\nif reference:\n    pose(',1)[0]+TAIL
    (OUT/'worker.py').write_text(worker)
    shutil.copy2(__file__,OUT/Path(__file__).name)
    ref=b.read(ROOT.parent/'output/temporal-direct-integration/campaign/coffee/references/frame-35.json')
    b.write(OUT/'continuous-reference.json',dict(**ref,sha256=b.sha(ref['path'])))
    b.write(OUT/'manifest.json',dict(createdUTC=datetime.now(timezone.utc).isoformat(),frozenRuntimeSource=str(OLD),
        runtimeHashes=b.hashes(OUT/'runtime'),sceneInputs=old['sceneInputs'],workerSHA256=b.sha(OUT/'worker.py'),
        calibrationSHA256=b.sha(OUT/'calibration.json'),sourceReference=str(OLD/'references.json'),
        protocol='CoffeeMaker original materials, native1440x2560, Point, full sampling, common LuminanceRGB target; 1 RIS tree, ONE S round with THREE requested neighbours; temporal OFF, angular OFF; normal/depth gate; Hybrid(.2,.01), six bounces, RR OFF; primary emission separate, DI reused, RTXDI OFF. Only interlacedViewMode differs between the two ReSTIR arms.',
        pose='Fixed camera-right translation32mm: same pose as frame35 of the prior T-S3 benchmark. No history or image accumulation in quality arms.',
        spatialCoverage='Existing nominal-bin SameViewTableR10, ellipse rx38.710 ry37.537 panel pixels; spatialRadius option ignored.',
        quality='16 paired independent seeds plus repeated seed per arm; ordinary PT1 controls for per-fresh-sample variance reduction, not matched-time PT.',
        timing='Three separate profiler-off device-fenced process medians,32 measured frames after >=16 warmup frames/2seconds.',
        reference='Continuous saved65536SPP pending replay. Discrete independent halves initially4096SPP each, double if estimated noise/error exceeds5%.',
        metrics='Physical RGB-subpixel full-illumination RMSE,relRMSE,MAPE; epsilon=.01mean(reference). Time-error=ms*(mean per-seed error)^2; mean-of-squares also saved.',
        seeds=SEEDS,initialFreeBytes=shutil.disk_usage(OUT).free))
    b.write(OUT/'planned-settings.json',{m:config(m,'s3','quality') for m in MODES})
    print('PREPARED',OUT,flush=True)

def audit():
    m=b.read(OUT/'manifest.json');assert b.hashes(OUT/'runtime')==m['runtimeHashes']
    assert b.sha(OUT/'worker.py')==m['workerSHA256'] and b.sha(OUT/'calibration.json')==m['calibrationSHA256']
    for p,h in m['sceneInputs'].items():assert b.sha(p)==h,p
    r=b.read(OUT/'continuous-reference.json');assert b.sha(r['path'])==r['sha256']

def launch(label,c):
    f=OUT/'runs'/label
    if (f/'completion.json').exists():
        assert b.read(f/'settings.json')==c
        ts.check_properties(b.read(f/'effective-properties.json'),c['options']);return f
    assert not f.exists(),f'Inspect incomplete job: {f}'
    assert shutil.disk_usage(OUT).free>12*2**30
    b.idle();f.mkdir(parents=True);b.write(f/'settings.json',c)
    b.write(OUT/'progress.json',dict(active=label,timeUTC=datetime.now(timezone.utc).isoformat()))
    print('RUN',label,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
    env.update(LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),LF_EQUAL_TIME_OUTPUT=str(f),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    start=time.perf_counter()
    with (f/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
    b.write(f/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
    assert p.returncode==0 and (f/'completion.json').exists(),str(f/'process.log')
    assert '(Error)' not in (f/'process.log').read_text(errors='replace'),str(f/'process.log')
    ts.check_properties(b.read(f/'effective-properties.json'),c['options'])
    print('DONE',label,flush=True);return f

def validate():
    if (OUT/'validation.json').exists():assert b.read(OUT/'validation.json')['passed'];return
    a=config(MODES[0],'s3','quality');z=config(MODES[1],'s3','quality')
    for c in [a,z]:c.pop('mode');c['options']['lightFieldOptions'].pop('interlacedViewMode')
    assert a==z
    f=launch('saved-PT6-replay',config('Continuous','pt','validation',6,SEEDS[:1]))
    original=b.read(OLD/'campaign/coffee/pt6-quality/trajectories.json')[0]['frames'][-1]
    oldim=b.rgb(OLD/'campaign/coffee/pt6-quality'/original['image'])
    newim=b.rgb(f/b.read(f/'samples.json')[0]['image'])
    assert np.array_equal(oldim.view('u4'),newim.view('u4')),'Reference compatibility replay failed'
    checks=[]
    for mode in MODES:
        f=launch(mode+'/validation',config(mode,'s3','validation',seeds=SEEDS[:2]+SEEDS[:1]))
        rows=b.read(f/'samples.json');ims=[b.rgb(f/r['image']) for r in rows]
        assert np.array_equal(ims[0].view('u4'),ims[2].view('u4'))
        assert not np.array_equal(ims[0].view('u4'),ims[1].view('u4'))
        assert all(im.shape==(2560,1440,3) for im in ims)
        checks.append(dict(mode=mode,replayBitwise=True,freshSeedChangesImage=True))
    b.write(OUT/'validation.json',dict(passed=True,referencePTReplayBitwise=True,onlyModeDiffers=True,checks=checks))
    print('VALIDATED',flush=True)

def timing(mode,arm):
    med=[]
    for i in range(3):
        c=config(mode,arm,'timing');c['timingSeed']=i*1000003
        f=launch(f'{mode}/{arm}-timing-{i}',c);med.append(float(np.median(b.read(f/'timing.json')['samplesMs'])))
    return dict(ms=float(np.median(med)),processMedians=med)

def errors(im,ref):
    e=im-ref;den=ref+.01*ref.mean()
    return dict(RMSE=float(np.sqrt(np.mean(e*e))),relRMSE=float(np.sqrt(np.mean((e/den)**2))),MAPE=float(np.mean(abs(e)/den)))

def discrete_reference(total):
    dest=OUT/'references'/str(total)
    if (dest/'metadata.json').exists():return b.read(dest/'metadata.json')
    halves=[];sources=[]
    for half in range(2):
        seeds=[50000000+half*100000000+1000003*i for i in range(total//2//128)]
        c=config('DiscreteNominal','pt','reference',128,seeds)
        f=launch(f'DiscreteNominal/reference-{total}-half-{half}',c)
        r=b.read(f/'reference.json');p=f/r['image'];halves.append(b.rgb(p).astype('f8'))
        sources.append(dict(path=str(p),sha256=b.sha(p),spp=r['spp']))
    ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2
    dest.mkdir(parents=True);np.save(dest/'reference.npy',ref)
    den=ref+.01*ref.mean()
    meta=dict(path=str(dest/'reference.npy'),sha256=b.sha(dest/'reference.npy'),spp=total,inputs=sources,
        noise=dict(RMSE=float(np.sqrt(np.mean(noise*noise))),relRMSE=float(np.sqrt(np.mean((noise/den)**2))),MAPE=float(np.mean(abs(noise)/den))))
    b.write(dest/'metadata.json',meta);return meta

def score(mode,arm,refmeta,tm):
    f=OUT/'runs'/mode/(arm+'-quality');rows=b.read(f/'samples.json');ref=np.load(refmeta['path']).astype('f8')
    assert [r['seed'] for r in rows]==SEEDS+SEEDS[:1]
    assert np.array_equal(b.rgb(f/rows[0]['image']).view('u4'),b.rgb(f/rows[-1]['image']).view('u4'))
    vals=[];mean=np.zeros_like(ref);m2=np.zeros_like(ref)
    for i,r in enumerate(rows[:-1]):
        im=b.rgb(f/r['image']).astype('f8');assert im.shape==ref.shape
        vals.append(dict(seed=r['seed'],image=str(f/r['image']),sha256=b.sha(f/r['image']),**errors(im,ref)))
        delta=im-mean;mean+=delta/(i+1);m2+=delta*(im-mean)
    metrics={k:float(np.mean([v[k] for v in vals])) for k in KEYS}
    var=float(np.mean(m2/(len(vals)-1)));mse=float(np.mean([v['RMSE']**2 for v in vals]))
    return dict(timing=tm,mean=metrics,perSeed=vals,meanMSE=mse,sampleVariance=var,
        meanImageMSE=float(np.mean((mean-ref)**2)),timeError={k:tm['ms']*metrics[k]**2 for k in KEYS},
        timeMeanOfSquares={k:tm['ms']*float(np.mean([v[k]**2 for v in vals])) for k in KEYS},
        referenceNoiseFractions={k:refmeta['noise'][k]/min(v[k] for v in vals) for k in KEYS})

def diagnostics(mode):
    f=launch(mode+'/diagnostics',config(mode,'s3','diagnostics',seeds=SEEDS[:1]));row=b.read(f/'samples.json')[0]
    q=OUT/'runs'/mode/'s3-quality';orig=b.read(q/'samples.json')[0]
    assert np.array_equal(b.rgb(f/row['image']).view('u4'),b.rgb(q/orig['image']).view('u4')),'Diagnostic changes image'
    s=row['statistics'];assert s['temporalDomains']==0 and s['conditionalPhysicalChannelShading']
    n=row['neighbors'];ids=np.fromfile(n['path'],dtype='<u4').reshape(n['rounds'],n['sampleCount'],n['slots'])[0]
    target=np.arange(n['sampleCount'],dtype='u4')*n['sampleStride'];valid=ids!=2**32-1
    def view(address):
        k=(address%4320).astype('f4');y=(address//4320).astype('f4')
        tilt=np.float32(.150359);pitch=np.float32(18.449);off=np.float32(5.4876)
        tilted=(3*y.astype('f8')*float(tilt)).astype('f4')
        sm=(k.astype('f8')+tilted.astype('f8')).astype('f4')
        num=(sm.astype('f8')-float(off)).astype('f4');raw=(num.astype('f8')/float(pitch)).astype('f4')
        phase=(raw-np.floor(raw)).astype('f4');scaled=(66*phase.astype('f8')).astype('f4')
        return -(np.floor(scaled)-32.5) if mode=='DiscreteNominal' else -(scaled-33)
    delta=abs(view(np.where(valid,ids,target[:,None]))-view(target)[:,None])[valid]
    if mode=='DiscreteNominal':assert np.all(delta==0)
    out=dict(parityBitwise=True,sampledTargets=int(len(target)),meanAccepted=float(valid.sum(1).mean()),
        fullThreeFraction=float(np.mean(valid.sum(1)==3)),meanAbsViewDifference=float(delta.mean()),maxAbsViewDifference=float(delta.max()),
        activeForward=s['reuseForwardShifts'],positiveForward=s['reuseForwardPositive'],
        positiveForwardFraction=s['reuseForwardPositive']/s['reuseForwardShifts'],statistics=s)
    if 'compatibilityTargetLayout' in n:
        t=np.fromfile(n['path']+'.compat-target.f32',dtype='<f4').reshape(-1,6)
        src=np.fromfile(n['path']+'.compat-source.f32',dtype='<f4').reshape(ids.shape+(6,))
        good=valid&(np.linalg.norm(t[:,3:],axis=1)[:,None]>0)&(np.linalg.norm(src[:,:,3:],axis=2)>0)
        dist=np.linalg.norm(src[:,:,:3]-t[:,None,:3],axis=2)[good]
        out['worldHitDistance']=dict(mean=float(dist.mean()),median=float(np.median(dist)),p95=float(np.quantile(dist,.95)))
    return out

def analyze(timings,discrete):
    refs={'Continuous':b.read(OUT/'continuous-reference.json'),'DiscreteNominal':discrete};arms={}
    for mode in MODES:
        arms[mode]={arm:score(mode,arm,refs[mode],timings[mode][arm]) for arm in ['s3','pt1']}
    rng=np.random.default_rng(20261103);idx=rng.integers(0,16,(20000,16))
    comparisons={}
    for arm in ['s3','pt1']:
        comparisons[arm]={}
        for k in KEYS:
            a=np.array([r[k] for r in arms['Continuous'][arm]['perSeed']]);z=np.array([r[k] for r in arms['DiscreteNominal'][arm]['perSeed']])
            comparisons[arm][k]=dict(changePercent=100*(z.mean()/a.mean()-1),paired95Percent=np.quantile(100*(z[idx].mean(1)/a[idx].mean(1)-1),[.025,.975]).tolist())
    reduction={mode:dict(MSEPercent=100*(1-arms[mode]['s3']['meanMSE']/arms[mode]['pt1']['meanMSE']),
        variancePercent=100*(1-arms[mode]['s3']['sampleVariance']/arms[mode]['pt1']['sampleVariance'])) for mode in MODES}
    gate=max(v for mode in arms.values() for a in mode.values() for v in a['referenceNoiseFractions'].values())
    return dict(arms=arms,references=refs,comparisons=comparisons,reuseReduction=reduction,maximumReferenceNoiseFraction=gate,referencePasses5Percent=gate<=.05)

def report(r):
    delta=r['comparisons']['s3']['RMSE']
    conclusion=f"DiscreteNominal changes S3 RMSE by {delta['changePercent']:+.3f}% (paired seed95% interval {delta['paired95Percent']}). "
    if abs(delta['changePercent'])<1 and delta['paired95Percent'][0]<=0<=delta['paired95Percent'][1]:
        conclusion+='No meaningful overall RMSE improvement is established. Eliminating same-bin camera-origin differences did not materially improve this one-tree, one-S3-pass control. This weakens that mismatch as the dominant explanation here; it does not test temporal reuse or multiple rounds.'
    lines=['# CoffeeMaker spatial-only: Continuous versus DiscreteNominal','',conclusion,'',b.read(OUT/'manifest.json')['protocol'],'',
        'Fixed frame35 pose (32mm camera-right).16 independent paired seeds. PT1 is an equal-fresh-sample control, not matched-time PT. Each mode is scored against its own reference; this changes the rendered ray set.','',
        '| Mode | Method | Frame ms | RMSE | relRMSE | MAPE | t×RMSE² | t×relRMSE² | t×MAPE² |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for mode in MODES:
        for arm,a in r['arms'][mode].items():
            lines.append('| '+' | '.join([mode,arm,f"{a['timing']['ms']:.3f}",*[f"{a['mean'][k]:.8f}" for k in KEYS],*[f"{a['timeError'][k]:.8f}" for k in KEYS]])+' |')
    lines+=['','Time-error=milliseconds×(mean per-seed error)². Physical RGB subpixel scores, full illumination, epsilon=.01mean(reference); no luminance conversion.','',
        '| Quantity | Continuous | DiscreteNominal |','|---|---:|---:|']
    for label,key in [('S3 MSE reduction versus own PT1','MSEPercent'),('S3 variance reduction versus own PT1','variancePercent')]:
        lines.append(f"| {label} | {r['reuseReduction']['Continuous'][key]:.3f}% | {r['reuseReduction']['DiscreteNominal'][key]:.3f}% |")
    for mode,d in r['diagnostics'].items():
        lines+=['',f"{mode}: accepted {d['meanAccepted']:.4f}/3 sampled neighbours; mean |Δview|={d['meanAbsViewDifference']:.6f}; positive forward shifts={100*d['positiveForwardFraction']:.3f}%; image parity=True."]
    lines+=['','## Paired changes: DiscreteNominal versus Continuous','','| Method | Metric | Change | Paired95% interval |','|---|---|---:|---|']
    for arm,c in r['comparisons'].items():
        for k,v in c.items():lines.append(f"| {arm} | {k} | {v['changePercent']:+.3f}% | [{v['paired95Percent'][0]:+.3f}%, {v['paired95Percent'][1]:+.3f}%] |")
    lines+=['','Bootstrap intervals use20,000 paired seed resamples, excluding reference/timing uncertainty. Camera quantization changes primary hits and gate outcomes; the experiment does not isolate angular compatibility alone. The two finite references have different SPP, so differences of hundredths of a percent should not be interpreted as a demonstrated winner.',
        '',f"Maximum reference noise/error fraction={100*r['maximumReferenceNoiseFraction']:.3f}%; passes5%={r['referencePasses5Percent']}.",
        '',f"References: Continuous{r['references']['Continuous']['spp']}SPP; DiscreteNominal{r['references']['DiscreteNominal']['spp']}SPP. Saved Continuous PT6 frame35 reproduced bitwise.",
        '', 'Same-view table uses rx38.710/ry37.537 panel pixels, not the single-view20px disk. Existing renderer implementation, common RGB/luminance reuse and conditional physical-channel shading; no shader changes. The nominal view is quantized while point sampling applies no jitter.',
        '', 'Frozen runtime, scene/calibration hashes, independent reference halves, all quality images, timing records, diagnostics and replay checks are retained in this D: campaign.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def run():
    prepare();validate();timings={m:{} for m in MODES}
    for m in MODES:
        for a in ['s3','pt1']:
            timings[m][a]=timing(m,a)
            launch(f'{m}/{a}-quality',config(m,a,'quality',seeds=SEEDS+SEEDS[:1]))
    b.write(OUT/'timing.json',timings)
    diag={m:diagnostics(m) for m in MODES};b.write(OUT/'diagnostics.json',diag)
    for total in [8192,16384,32768,65536]:
        ref=discrete_reference(total);r=analyze(timings,ref)
        b.write(OUT/f'analysis-{total}.json',r)
        if r['referencePasses5Percent']:break
    assert r['referencePasses5Percent'],'Reference requires further refinement'
    r['diagnostics']=diag;b.write(OUT/'results.json',r);report(r);audit()
    b.write(OUT/'completion.json',dict(complete=True));b.write(OUT/'progress.json',dict(complete=True))
    print('COMPLETE',OUT,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=['prepare','validate','run'],required=True)
    args=p.parse_args();OUT=args.output.resolve();assert OUT.drive.lower()=='d:'
    if args.phase=='prepare':prepare()
    elif args.phase=='validate':prepare();validate()
    else:run()

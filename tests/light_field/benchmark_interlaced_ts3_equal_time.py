"""Opt-in native CoffeeMaker interlaced T -> S3 versus fresh matched-frame PT.

All new artifacts use an explicitly allocated D: directory. Existing references
are read-only inputs. No renderer source edits; freeze the deployed Falcor runtime.
"""
import argparse
import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import benchmark_interlaced_temporal_motion as prior
import profile_interlaced_temporal as profile

b=prior.b
ROOT=b.ROOT
WORKSPACE=ROOT.parent
SEEDS=[27182819+104729*i for i in range(16)]
FRAMES=[4,35]
KEYS=['RMSE','relRMSE','MAPE']
OLD_PT=WORKSPACE/'output/temporal-final-pool-tsa/campaign/coffee/pt13-quality'
OUT=None


def config(method,phase,spp=1,seeds=None):
    c=prior.config('coffee','sa30' if method=='ts3' else 'pt',phase,spp=spp)
    c.update(method=method,arm=method,phase=phase,frames=36,checkpoints=FRAMES,
        seeds=SEEDS if seeds is None else seeds,testVerticalReset=False)
    o=c['options'];r=o['reSTIRPathTracingOptions'];lf=o['lightFieldOptions']
    o.update(useRTXDI=False,useNEE=True,useMIS=True,misHeuristic='Balance',useBSDFSampling=True,
        sampleGenerator=0,primaryLodMode='Mip0',colorFormat='RGBA32F',adjustShadingNormals=False)
    r.update(useDecoupledShading=False,sampleDI=True,useTemporalResampling=method=='ts3')
    r['shiftMappingSettings'].update(specularRoughnessThreshold=.2,nearFieldDistanceThreshold=.01)
    lf.update(calibrationProfile=str(OUT/'calibration.json'),validateTransport=False,measureReuseSuccess=False,
        neighborDiagnosticSamples=0,profileReuseStages=False,cacheJointNeighbors=False,
        epiDirectSpatialRounds=0,epiDirectFinalNeighbors=0,epiDirectFinalSeedRound=-1,
        epiDirectCellEnumeration=False,epiDirectEnumeration=False,epiDirectIntervalRanks=False,
        jointPoolBuilder='Analytic',jointNeighborSelection='RankedPool',rounds=1,
        spatialNeighbors=3,angularNeighbors=0,interlacedReuseTarget='LuminanceRGB',initialRISTarget='Luminance')
    if method=='ts3':
        lf.update(neighbors='RandomScreenDisk',randomDiskSampling='SameViewTableR10',
            randomDiskGeometry='SingleView',randomDiskGuiding='None',separatePrimaryEmission=True)
    else:
        lf.update(neighbors='None',randomDiskSampling='Distinct',randomDiskGeometry='None',separatePrimaryEmission=False)
    return c


def prepare():
    assert OUT.drive.lower()=='d:' and (OUT/'benchmark-registration.json').exists()
    if (OUT/'manifest.json').exists():
        audit_inputs();return
    assert shutil.disk_usage(OUT).free>12*2**30
    source=prior.SOURCES['coffee'];saved=b.read(source)
    shutil.copy2(saved['options']['lightFieldOptions']['calibrationProfile'],OUT/'calibration.json')
    shutil.copytree(b.DEPLOY,OUT/'runtime',ignore=b.IGNORE)
    assert 'PRIVATE STRICT LAMBERTIAN' not in (OUT/'runtime/shaders/Rendering/Materials/StandardMaterialInstance.slang').read_text()
    for name in ['PathTracer.slang','HybridShiftTraceRays.slang','LFSameViewTable.slang','LFSameViewR10.slangh']:
        assert b.sha(ROOT/'Source/Modules/ReSTIRPathTracing'/name)==b.sha(OUT/'runtime/shaders/ReSTIRPathTracing'/name),name
    worker=(ROOT/'tests/light_field/render_interlaced_temporal_motion.py').read_text()
    old="if cfg['phase']=='validation':\n            estimate(frame_seed(seed,cfg['frames'])"
    assert worker.count(old)==1
    worker=worker.replace(old,"if cfg.get('testVerticalReset', False):\n            estimate(frame_seed(seed,cfg['frames'])")
    (OUT/'worker.py').write_text(worker)
    prefix=worker.split('\nif reference:\n    pose(',1)[0]
    (OUT/'profile-worker.py').write_text(prefix+profile.TAIL)
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    scene=Path(saved['scene']);assets=[p for p in scene.parent.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    assets += [scene.parent.parent/'load_scene.py']
    refs={}
    for frame in FRAMES:
        p=prior.OUT/'campaign/coffee/references'/f'frame-{frame}.json';meta=b.read(p)
        assert meta['spp']==65536 and Path(meta['path']).is_file()
        a=np.load(meta['path'],mmap_mode='r');assert a.shape==(2560,1440,3) and np.isfinite(a).all()
        refs[str(frame)]={**meta,'metadataSource':str(p),'sha256':b.sha(meta['path'])}
    b.write(OUT/'references.json',refs)
    for args,name in [(['git','diff','--binary','--no-ext-diff','--ignore-submodules=all'],'source-working-diff.patch'),
                      (['git','status','--short','--ignore-submodules=all'],'source-status.txt')]:
        with (OUT/name).open('w') as f:
            subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    b.write(OUT/'manifest.json',dict(createdUTC=datetime.now(timezone.utc).isoformat(),gitHEAD=commit,
        sourceSettings=str(source),sourceSettingsSHA256=b.sha(source),runtimeHashes=b.hashes(OUT/'runtime'),
        sceneInputs={str(p):b.sha(p) for p in assets},calibrationSHA256=b.sha(OUT/'calibration.json'),
        workerSHA256=b.sha(OUT/'worker.py'),profileWorkerSHA256=b.sha(OUT/'profile-worker.py'),
        protocol='Falcor9 original CoffeeMaker; native 1440x2560 interlaced Continuous Point, 11,059,200 physical targets; full sampling; one RIS tree; T history20 SA30 followed by ONE same-view S pass requesting THREE neighbours. Common LuminanceRGB targets and conditional physical-channel shading; single-view useDecoupledShading=false; RTXDI OFF; primary emission separated, reflected DI reused. Hybrid(.2,.01), six bounce limits, RR off.',
        spatialCoverage='Existing SameViewTableR10: nominal-bin proposals, six angular sectors; three consecutive sectors from a randomized starting sector; ellipse rx=38.710, ry=37.537 logical panel pixels; normal/depth gate. The spatialRadius property is ignored by this table, and this is not the single-view 20px disk.',
        motion='Camera-right translation 1mm/frame after stationary frames0..3; frame4=1mm, frame35=32mm; static geometry/lights.',
        baseline='Existing CoffeeMaker 12.3660208999mm/view, 0.8161573793934m N-times-spacing baseline; convergence0.806078027657m.',
        quality='16 paired trajectories, full illumination, physical subpixel errors, no image accumulation or denoising. PT uses fresh samples each frame and no reuse.',
        timing='Three separate profiler-off device-fenced process medians, frames4..35 after preconditioning. Largest integer PT SPP within median budget; also score adjacent higher SPP.',
        metrics='RMSE=sqrt(mean(e^2)); relRMSE=sqrt(mean((e/(R+.01mean(R)))^2)); MAPE=mean(abs(e)/(R+.01mean(R))). Time-error uses ms*(mean per-seed error)^2; separate mean-of-squares also recorded.',
        seeds=SEEDS,checkpoints=FRAMES,reference='Saved same-pose65536SPP interlaced references, subject to current-vs-saved PT replay and scene/camera/input validation.',
        initialFreeBytes=shutil.disk_usage(OUT).free))
    b.write(OUT/'planned-settings.json',config('ts3','quality'))
    print('PREPARED',str(OUT),flush=True)


def audit_inputs():
    m=b.read(OUT/'manifest.json')
    assert b.hashes(OUT/'runtime')==m['runtimeHashes'],'Frozen runtime changed'
    assert b.sha(OUT/'calibration.json')==m['calibrationSHA256']
    assert b.sha(OUT/'worker.py')==m['workerSHA256']
    for p,h in m['sceneInputs'].items():assert b.sha(p)==h,p
    for r in b.read(OUT/'references.json').values():assert b.sha(r['path'])==r['sha256']


def check_properties(actual,expected,path=''):
    for k,v in expected.items():
        if k=='fixedSeed':continue
        a=actual[k]
        if isinstance(v,dict):check_properties(a,v,path+k+'.')
        elif isinstance(v,float):assert a==v or a==float(np.float32(v)),(path+k,a,v)
        else:assert a==v,(path+k,a,v)


def launch(label,c,worker='worker.py'):
    folder=OUT/'campaign/coffee'/label
    if (folder/'completion.json').exists():
        assert b.read(folder/'settings.json')==c
        check_properties(b.read(folder/'effective-properties.json'),c['options'])
        return folder
    assert not folder.exists(),f'Inspect incomplete job before resuming: {folder}'
    assert shutil.disk_usage(OUT).free>8*2**30
    folder.mkdir(parents=True);b.write(folder/'settings.json',c)
    b.write(OUT/'progress.json',dict(active=label,timeUTC=datetime.now(timezone.utc).isoformat()))
    print('RUN',label,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
    env.update(LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),LF_EQUAL_TIME_OUTPUT=str(folder),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    start=time.perf_counter()
    with (folder/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/worker)],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
    b.write(folder/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
    assert p.returncode==0 and (folder/'completion.json').exists(),folder/'process.log'
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),folder
    check_properties(b.read(folder/'effective-properties.json'),c['options'])
    for run in b.read(folder/'trajectories.json') if (folder/'trajectories.json').exists() else []:
        for row in run['frames']:
            if 'image' in row:
                image=b.rgb(folder/row['image']);assert image.shape==(2560,1440,3)
    print('DONE',label,flush=True)
    return folder


def validate():
    if (OUT/'validation.json').exists():assert b.read(OUT/'validation.json')['passed'];return
    # Replay an existing ordinary-PT trajectory with exactly its saved rendering options.
    pt=b.read(OLD_PT/'settings.json');pt.update(phase='validation',seeds=SEEDS[:1],testVerticalReset=False)
    p=launch('saved-pt13-replay',pt)
    old=b.read(OLD_PT/'trajectories.json')[0]['frames'];new=b.read(p/'trajectories.json')[0]['frames']
    ptchecks=[]
    for a,z in zip(old,new):
        x=b.rgb(OLD_PT/a['image']);y=b.rgb(p/z['image'])
        diff=int(np.count_nonzero(x.view('u4')!=y.view('u4')));assert diff==0,('Saved PT differs',a['frame'],diff)
        ptchecks.append(dict(frame=a['frame'],differentRGBComponents=diff,source=str(OLD_PT/a['image'])))
    c=config('ts3','validation',seeds=SEEDS[:2]+SEEDS[:1]);c['checkpoints']=[0,4,35]
    f=launch('ts3-native-validation',c);runs=b.read(f/'trajectories.json');checks=[]
    for a,z in zip(runs[0]['frames'],runs[2]['frames']):
        x=b.rgb(f/a['image']);y=b.rgb(f/z['image'])
        diff=int(np.count_nonzero(x.view('u4')!=y.view('u4')));assert diff==0,('Reset/replay mismatch',a['frame'])
        checks.append(dict(frame=a['frame'],differentRGBComponents=diff))
    for run in runs:
        for row in run['frames']:
            s=row['statistics'];assert s['targets']==11059200 and s['reuseTargets']==11059200
            assert s['reuseTargetFunction']=='LuminanceRGB' and s['conditionalPhysicalChannelShading']
            if row['frame']==0: assert s['temporalDomains']==0
            else: assert s['temporalDomains']>0 and s['temporalForwardShifts']>0
    current=b.read(f/'configuration.json');reference=b.read(prior.OUT/'campaign/coffee/references/frame-4-half-0/configuration.json')
    assert current['camera']==reference['camera'] and current['cameraRight']==reference['cameraRight']
    assert b.sha(OUT/'calibration.json')==b.sha(b.read(OLD_PT/'settings.json')['options']['lightFieldOptions']['calibrationProfile'])
    b.write(OUT/'validation.json',dict(passed=True,PTReplay=ptchecks,repeatSeed=checks,
        primaryTargets=11059200,temporalRetainedDuringHorizontalMotion=True,conditionalPhysicalChannelShading=True,
        cameraMatchesReference=True,calibrationMatchesReference=True,settings=config('ts3','quality')['options']))
    b.write(OUT/'coffee-camera-right-validated.json',dict(passed=True,source='validation.json',motion='normalized camera right'))
    print('NATIVE_VALIDATION_PASSED',flush=True)


def timing(method,spp=1):
    med=[]
    for i in range(3):
        c=config(method,'timing',spp,[810000000+104729*i])
        f=launch(f'{method}{spp}-timing-{i}',c)
        med.append(float(np.median(b.read(f/'timing.json')['samplesMs'])))
    return dict(ms=float(np.median(med)),processMedians=med)


def match():
    if (OUT/'matching.json').exists():return b.read(OUT/'matching.json')
    ts=timing('ts3');pts={}
    def get(n):
        assert 1<=n<=256
        if str(n) not in pts:pts[str(n)]=timing('pt',n);b.write(OUT/'timing-progress.json',dict(ts3=ts,pt=pts))
        return pts[str(n)]['ms']
    anchor=8;rate=get(anchor);n=max(1,min(255,int(anchor*ts['ms']/rate)))
    for _ in range(30):
        low,high=get(n),get(n+1)
        if low<=ts['ms']<high:break
        n+=1 if high<=ts['ms'] else -1
        assert n>=1,'PT1 already exceeds budget'
    else:raise RuntimeError('Unstable timing bracket')
    m=dict(ts3=ts,pt=pts,lowerSPP=n,upperSPP=n+1,closestSPP=min([n,n+1],key=lambda k:abs(pts[str(k)]['ms']-ts['ms'])))
    b.write(OUT/'matching.json',m);print('MATCHED',json_text(m),flush=True);return m


def json_text(value):
    import json
    return json.dumps(value)


def score(folder,frame,meta,tm):
    ref=np.load(meta['path']).astype('f8');den=ref+.01*ref.mean();values=[]
    for run in b.read(folder/'trajectories.json'):
        row=next(r for r in run['frames'] if r['frame']==frame);path=folder/row['image'];e=b.rgb(path).astype('f8')-ref
        values.append(dict(seed=run['seed'],image=str(path),sha256=b.sha(path),RMSE=float(np.sqrt(np.mean(e*e))),
            relRMSE=float(np.sqrt(np.mean((e/den)**2))),MAPE=float(np.mean(abs(e)/den))))
    assert [r['seed'] for r in values]==SEEDS
    mean={k:float(np.mean([r[k] for r in values])) for k in KEYS}
    return dict(timing=tm,mean=mean,perSeed=values,std={k:float(np.std([r[k] for r in values],ddof=1)) for k in KEYS},
        timeError={k:tm['ms']*mean[k]**2 for k in KEYS},
        timeMeanOfSquares={k:tm['ms']*float(np.mean([r[k]**2 for r in values])) for k in KEYS},
        referenceNoiseFractions={k:meta['noise'][k]/mean[k] for k in KEYS})


def analyze(m):
    result=dict(matching=m,frames={},protocol=b.read(OUT/'manifest.json')['protocol'])
    rng=np.random.default_rng(20261103);indices=rng.integers(0,len(SEEDS),(20000,len(SEEDS)))
    for frame,meta in b.read(OUT/'references.json').items():
        arms={'ts3':score(OUT/'campaign/coffee/ts31-quality',int(frame),meta,m['ts3'])}
        for spp in [m['lowerSPP'],m['upperSPP']]:
            arms[f'pt{spp}']=score(OUT/f'campaign/coffee/pt{spp}-quality',int(frame),meta,m['pt'][str(spp)])
        comparison={}
        for name,p in arms.items():
            if name=='ts3':continue
            comparison[name]={}
            for k in KEYS:
                a=np.array([x[k] for x in arms['ts3']['perSeed']]);z=np.array([x[k] for x in p['perSeed']])
                ratio=a[indices].mean(1)/z[indices].mean(1)
                comparison[name][k]=dict(changePercent=100*(arms['ts3']['mean'][k]/p['mean'][k]-1),
                    paired95Percent=np.quantile(100*(ratio-1),[.025,.975]).tolist(),
                    timeErrorRatio=arms['ts3']['timeError'][k]/p['timeError'][k])
        result['frames'][frame]=dict(reference=meta,arms=arms,comparisons=comparison)
    result['referencePasses5Percent']=max(v for f in result['frames'].values() for a in f['arms'].values() for v in a['referenceNoiseFractions'].values())<=.05
    assert result['referencePasses5Percent'],'Reference noise too high; refine before claiming equal-time result'
    b.write(OUT/'results.json',result)
    return result


def report(result):
    m=result['matching'];manifest=b.read(OUT/'manifest.json')
    lines=['# CoffeeMaker interlaced T-S3 versus matched PT','',manifest['protocol'],'',
        '**T-S3 means one temporal reuse pass followed by one spatial reuse pass requesting three neighbours, not three spatial rounds.** The target reservoir is an additional spatial input.','',
        'The single-view decoupled-shading option is OFF and is unsupported for interlaced rendering. Common LuminanceRGB reuse performs the existing conditional physical-channel final shading automatically. RTXDI is OFF for both methods; direct illumination is retained in the full image and reused by ReSTIR PT.','',
        manifest['spatialCoverage'],'',manifest['motion'],'',manifest['baseline'],'',
        '## Timing and full-image errors','',
        f"Primary equal-time control: PT{m['lowerSPP']} (largest integer SPP within the budget); PT{m['upperSPP']} is the adjacent higher-time control. Closest integer timing: PT{m['closestSPP']}.",'',
        '| Frame | Method | Frame ms | RMSE | relRMSE | MAPE | t×RMSE² | t×relRMSE² | t×MAPE² |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for frame,f in result['frames'].items():
        for name,a in f['arms'].items():
            label='Interlaced T-S3' if name=='ts3' else 'PT '+name[2:]+' SPP'
            lines.append('| '+' | '.join([frame,label,f"{a['timing']['ms']:.3f}",*[f"{a['mean'][k]:.6f}" for k in KEYS],*[f"{a['timeError'][k]:.6f}" for k in KEYS]])+' |')
    lines+=['','Time-error uses milliseconds × squared mean per-seed error. `timeMeanOfSquares` in results.json is the distinct mean-of-squared-errors convention. Metrics use physical R/G/B subpixels; no luminance conversion.','',
        '## Differences and uncertainty','','| Frame | Control | Metric | Error change | Paired 95% CI | Time-error change |','|---|---|---|---:|---|---:|']
    for frame,f in result['frames'].items():
        for name,comp in f['comparisons'].items():
            for k,r in comp.items():
                lines.append(f"| {frame} | {name} | {k} | {r['changePercent']:+.2f}% | [{r['paired95Percent'][0]:+.2f}%, {r['paired95Percent'][1]:+.2f}%] | {100*(r['timeErrorRatio']-1):+.2f}% |")
    lines+=['','Intervals resample 16 paired trajectories (20,000 bootstrap draws). They exclude reference and timing uncertainty. Frames4 and35 are separate poses and are not independent seeds.','',
        '## Validation and limits','',
        '- Native temporal reset/repeated-seed checks passed. Temporal history survives horizontal motion; 11,059,200 targets use LuminanceRGB and conditional physical-channel shading.',
        '- Saved PT13 images at both checkpoints reproduce bitwise in the current frozen runtime. Scene inputs, calibrated baseline and camera pose are recorded and checked. The existing same-pose 65,536-SPP references are reused without rendering new references.',
        f"- Reference noise/error fractions are all below 5%: {result['referencePasses5Percent']}.",
        '- Timings are from three separate profiler-off processes per configuration, device-fenced after preconditioning. PT does not accumulate previous frames. ReSTIR has temporal history, matching a real-time per-frame comparison rather than an independent offline image budget.',
        '- This uses the existing interlaced same-view table, not the single-view radius-20 disk. Hybrid thresholds0.2/0.01 match the latest single-view control; the older interlaced SSA/TSA presets used0.25/0.01. It is not a selector-identical comparison to single view.',
        '- Frozen runtime, scene/calibration hashes, effective properties, all native captures, per-seed metrics, raw timing lists, working-tree snapshot and run registration are retained on D:.']
    for name,tm in [('T-S3',m['ts3'])]+[(f'PT{k}',v) for k,v in m['pt'].items()]:
        lines.append(f"- {name} process medians (ms): {tm['processMedians']}.")
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run():
    prepare();b.idle();validate();m=match()
    for method,spp in [('ts3',1),('pt',m['lowerSPP']),('pt',m['upperSPP'])]:
        launch(f'{method}{spp}-quality',config(method,'quality',spp))
    # Production quality must retain the exact validated estimator.
    a=OUT/'campaign/coffee/ts31-quality';z=OUT/'campaign/coffee/ts3-native-validation'
    qa=b.read(a/'trajectories.json')[0]['frames'];va=b.read(z/'trajectories.json')[0]['frames']
    for q in qa:
        v=next(r for r in va if r['frame']==q['frame'])
        assert np.array_equal(b.rgb(a/q['image']).view('u4'),b.rgb(z/v['image']).view('u4'))
    r=analyze(m);report(r);audit_inputs()
    b.write(OUT/'completion.json',dict(complete=True,referencePasses5Percent=r['referencePasses5Percent']))
    b.write(OUT/'progress.json',dict(complete=True,report=str(OUT/'REPORT.md')))
    print('BENCHMARK_COMPLETE',str(OUT),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['prepare','validate','run','analyze'],required=True);args=p.parse_args();OUT=args.output.resolve()
    assert OUT.drive.lower()=='d:'
    if args.phase=='prepare':prepare()
    elif args.phase=='validate':prepare();b.idle();validate()
    elif args.phase=='run':run()
    else:report(analyze(b.read(OUT/'matching.json')))

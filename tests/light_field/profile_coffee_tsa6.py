"""Authorized isolated T/S6/A6 and combined TSA6 profiling; D: artifacts only."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import profile_coffee_registers as prior

ROOT=prior.ROOT
BASE=Path('D:/Falcor9-Benchmarks/coffee-register-spill-profile/20261103T214454606507Z')
ARMS=['t','s6','a6','tsa6']
SEEDS=prior.SEEDS[:2]
read,write,sha=prior.read,prior.write,prior.sha

TAIL=r'''
def reset_history():
    pose(0);renderer.reset()

def trajectory(seed,profile=False,images=False,stats=False,trigger=False):
    reset_history();times=[];captures=[];counts=[]
    for frame in range(60 if trigger else (37 if profile else 36)):
        if trigger and frame==35:start_hardware_trace()
        if profile and frame==4:m.profiler.start_capture(33)
        times.append(estimate(frame_seed(seed,frame),offset(frame)))
        if frame in [4,35]:
            if images:captures.append(dict(seed=seed,frame=frame,image=capture(f'seed-{seed}-frame-{frame}')))
            if stats:counts.append(dict(seed=seed,frame=frame,statistics=renderer.readLightFieldStatistics()))
    if profile:
        p=m.profiler.end_capture();assert p['frame_count']==32,p['frame_count'];save('profile.json',p)
    return times,captures,counts

start=time.perf_counter();i=0
while time.perf_counter()-start<2 or i<24:
    estimate(700000+7919*i,1+i%24);i+=1
if cfg['phase'] in ['validation','diagnostic']:
    rows=[];counts=[]
    for seed in cfg['seeds']:
        _,caps,cs=trajectory(seed,images=True,stats=cfg['phase']=='diagnostic');rows+=caps;counts+=cs
        save('validation.json',rows);save('counts.json',counts)
elif cfg['phase']=='profile':
    before,_,_=trajectory(cfg['seeds'][0])
    m.profiler.enabled=True
    for i in range(12):estimate(800000+7919*i,1+i%12)
    profiled,_,_=trajectory(cfg['seeds'][0],profile=True)
    m.profiler.enabled=False
    after,_,_=trajectory(cfg['seeds'][0])
    save('timing.json',dict(beforeMs=before[4:],afterMs=after[4:],profiledMs=profiled[4:36],
        note='32 fenced moving frames before/after distinct 32-frame GPU timestamp run. No capture/readback in timed windows.'))
    if cfg['validateImages']:
        _,caps,_=trajectory(cfg['seeds'][0],images=True);save('validation.json',caps)
elif cfg['phase']=='hardware':
    _,caps,_=trajectory(cfg['seeds'][0],images=True);save('validation.json',caps)
    save('ready.json',dict(profilerEnabled=m.profiler.enabled,ready=True,triggerFrame=35))
    trajectory(cfg['seeds'][0],trigger=True)
save('completion.json',dict(complete=True));print('TSA6_PROFILE_DONE',cfg['arm'],cfg['phase'],flush=True);exit()
'''

def config(out,arm):
    c=read(BASE/'lf-settings.json');c.update(arm=arm,seeds=SEEDS,phase='validation',validateImages=True)
    r=c['options']['reSTIRPathTracingOptions'];f=c['options']['lightFieldOptions']
    r['useTemporalResampling']=arm in ['t','tsa6']
    f.update(calibrationProfile=str(out/'calibration.json'),spatialNeighbors=6,angularNeighbors=0,
        rounds=1,epiNeighbors=6,epiDirectSpatialRounds=0,epiDirectFinalNeighbors=0,
        epiDirectCellEnumeration=False,epiDirectEnumeration=False,epiDirectIntervalRanks=False,
        neighborDiagnosticSamples=0,measureReuseSuccess=False,profileReuseStages=False,
        epiGeometryGate=False,cacheJointNeighbors=False)
    if arm=='t':
        f.update(neighbors='None',spatialNeighbors=0,randomDiskSampling='Distinct',randomDiskGeometry='None')
    if arm in ['a6','tsa6']:
        f.update(neighbors='JointSpatioAngular',jointPoolBuilder='EPIDirect',jointNeighborSelection='Weighted',
            epiDirectCellEnumeration=True,epiScoreMode='Uniform')
        if arm=='a6':f.update(randomDiskSampling='Distinct',randomDiskGeometry='None')
        else:f.update(rounds=2,epiDirectSpatialRounds=1)
    return c

def prepare(out):
    assert out.drive.upper()=='D:' and (out/'benchmark-registration.json').exists()
    if (out/'manifest.json').exists():return
    assert shutil.disk_usage(out).free>20*2**30
    runtime=out/'runtime'
    shutil.copytree(BASE/'runtime',runtime,ignore=shutil.ignore_patterns('*.pdb','*.log','*.nv-gpudmp','__pycache__','ShaderCache'))
    (out/'scratch').mkdir(exist_ok=True);shutil.copy2(BASE/'calibration.json',out/'calibration.json')
    prefix=(BASE/'worker-lf.py').read_text().split('\ndef reset_history():',1)[0]
    sdk=prior.SDK_TRIGGER.replace('frame=8','frame=35')
    worker=prefix+'\n'+sdk+'\n'+TAIL;compile(worker,'worker.py','exec');(out/'worker.py').write_text(worker)
    for arm in ARMS:write(out/f'{arm}-settings.json',config(out,arm))
    files=[p for p in runtime.rglob('*') if p.is_file() and p.suffix.lower() in ['.exe','.dll','.slang','.slangh']]
    write(out/'manifest.json',dict(sourceRuntime=str(BASE/'runtime'),runtimeHashes={str(p.relative_to(runtime)):sha(p) for p in files},
        seeds=SEEDS,arms=ARMS,scene='CoffeeMaker original materials',dimensions=[1440,2560],
        protocol='Continuous Point, full sampling, one tree, Hybrid,6bounces,RRoff,DI reused,primary emission separated,RTXDI off,common luminance/RGB targets. Horizontal1mm/frame after4 stationary frames.',
        spatial='SameViewTableR10,6requested,SingleView normal/depth gate,rejections unfilled',
        angular='EPIDirect cell enumeration,uniform actual selection,6requested,no gate,viewRadius4,residualRadius8,rowRadius1',
        timing='Three rotated processes per arm.32fenced moving frames before/after separate32GPUtimestamp frames; seed0 held fixed. Diagnostic counters and Nsight separate. Nsight SDK atframe35 uninterrupted trajectory.',
        caveats=['T-only has no final conditional neighbor average; whole-frame outputs not quality-equivalent.',
                 'Standalone and combined passes have different reservoir inputs; do not add standalone timings as prediction.',
                 'Local-memory traffic and register counts alone do not identify compiler spilling.'],
        scope='Performance diagnosis, no matched PT or reference rendering',storage='D: new outputs only'))
    shutil.copy2(__file__,out/Path(__file__).name)
    (out/'source-status.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
    print('PREPARED',out,flush=True)

def launch(out,arm,phase,repeat=0,debug=False,split=False,markers=False):
    prepare(out)
    label=f'{arm}-{phase}'+('-debug' if debug else '')+('-split' if split else '')+('-markers' if markers else '')+f'-{repeat}'
    dst=out/label
    if (dst/'completion.json').exists() and (dst/'exit.json').exists():return dst
    assert not dst.exists(),f'Inspect incomplete folder: {dst}'
    dst.mkdir();c=read(out/f'{arm}-settings.json');c.update(phase=phase,validateImages=repeat==0)
    if phase in ['profile','hardware']:c['seeds']=SEEDS[:1]
    f=c['options']['lightFieldOptions'];f['profileReuseStages']=phase in ['profile','hardware']
    f['measureReuseSuccess']=phase=='diagnostic'
    # Global counters are sufficient for active directed shifts. No large reservoir/guide dumps.
    write(dst/'settings.json',c)
    runtime=out/('runtime-markers' if markers else 'runtime')
    assert (runtime/'Mogwai.exe').exists(),runtime
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_TS_','FALCOR_'))}
    overrides=dict(LF_EQUAL_TIME_OUTPUT=str(dst),LF_EQUAL_TIME_SETTINGS=str(dst/'settings.json'),
        LF_TEMPORAL_PROFILE_SPLIT='1' if split else '0',FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',
        TMP=str(out/'scratch'),TEMP=str(out/'scratch'))
    env.update(overrides)
    app=['--headless','--device-type','d3d12','--script',str(out/'worker.py')]
    if debug:app.append('--debug-shaders')
    cmd=[str(runtime/'Mogwai.exe'),*app]
    if phase=='hardware':
        (dst/'capture').mkdir()
        cmd=[str(prior.NGFX),'--activity','GPU Trace Profiler','--platform','Windows',
            '--exe',str(runtime/'Mogwai.exe'),'--dir',str(ROOT),'--env',';'.join(k+'='+v for k,v in overrides.items())+';',
            '--args',subprocess.list2cmdline(app),'--output-dir',str(dst/'capture'),'--start-with-ngfx-sdk',
            '--max-duration-ms','300','--allocated-timestamps','1000000','--allocated-event-buffer-memory-kb','200000',
            '--allocated-hes-buffer-memory-kb','10000','--pm-bandwidth-limit','500','--architecture','Blackwell GB20x',
            '--metric-set-name','Top-Level Triage','--set-gpu-clocks','unaltered','--collect-screenshot','0',
            '--auto-export','--verbose','--real-time-shader-profiler','--pc-samples-per-pm-interval-per-sm','65536']
    write(dst/'launch.json',dict(command=cmd,environmentOverrides=overrides,cwd=str(ROOT),runtimeDLLsha256=sha(runtime/'plugins/PathTracer.dll')))
    write(out/'progress.json',dict(active=label));print('RUN',label,flush=True);begin=time.perf_counter()
    with (dst/'stdout.log').open('w') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);write(dst/'process.json',dict(pid=p.pid));code=p.wait(timeout=600)
    write(dst/'exit.json',dict(code=code,seconds=time.perf_counter()-begin))
    if phase=='hardware' and code==0:
        assert list((dst/'capture').glob('*.ngfx-gputrace')) and (dst/'sdk-trigger.json').exists()
        assert (dst/'capture/BASE_UNLOCKED/GPUTRACE_REGIMES.xls').exists()
        write(dst/'completion.json',dict(complete=True,scope='Hardware capture/export; profiler terminated worker; not ordinary timing'))
    assert code==0 and (dst/'completion.json').exists(),dst
    assert '(Error)' not in (dst/'stdout.log').read_text(errors='replace'),dst
    print('DONE',label,flush=True);return dst

def parity(out,folder):
    import numpy as np
    import diagnose_lf_joint_gap as d
    dst=out/folder;cfg=read(dst/'settings.json');ref=out/f"{cfg['arm']}-validation-0"
    old=read(ref/'validation.json');checks=[]
    for row in read(dst/'validation.json'):
        match=next(x for x in old if x['seed']==row['seed'] and x['frame']==row['frame'])
        a=d.rgb(dst/row['image']);b=d.rgb(ref/match['image'])
        checks.append(dict(seed=row['seed'],frame=row['frame'],differentComponents=int(np.count_nonzero(a.view('u4')!=b.view('u4'))),maxAbs=float(np.max(abs(a-b)))))
    result=dict(reference=str(ref),passed=all(x['differentComponents']==0 for x in checks),checks=checks)
    write(dst/'parity.json',result);assert result['passed'],result;print('PARITY PASS',folder,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','parity']);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS,default='t');p.add_argument('--phase',choices=['validation','profile','diagnostic','hardware'],default='profile')
    p.add_argument('--repeat',type=int,default=0);p.add_argument('--debug',action='store_true');p.add_argument('--split',action='store_true');p.add_argument('--markers',action='store_true');p.add_argument('--folder');a=p.parse_args()
    if a.action=='prepare':prepare(a.out)
    elif a.action=='parity':parity(a.out,a.folder)
    else:launch(a.out,a.arm,a.phase,a.repeat,a.debug,a.split,a.markers)

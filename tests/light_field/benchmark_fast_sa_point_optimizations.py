"""Native same-runtime ablations; baseline estimator, seeds and motion fixed."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import numpy as np
import benchmark_fast_sa_breakdown as b

PRIOR=b.PRIOR
BREAKDOWN=Path('E:/Falcor9-Benchmarks/cornell-fast-sa-temporal-breakdown/20261208T203032066307Z')
VARIANTS=('none','identity','defer','view','primary','reuse','all')
MASKS=dict(none=0,identity=1,defer=2,view=4,primary=8,reuse=7,all=15)
WORKER=Path(__file__).with_name('render_fast_sa_point_optimizations.py')
read,write,sha=b.read,b.write,b.sha

def prepare(out):
    b.PRIOR=BREAKDOWN;b.WORKER=WORKER;b.prepare(out)
    shutil.copy2(__file__,out/Path(__file__).name)
    m=read(out/'manifest.json');m.update(qualityReference=str(PRIOR/'jobs/quality/spatial-angular'),
        qualityReferenceManifestSHA256=sha(PRIOR/'manifest.json'),controls=MASKS,
        rendererChanges='None for forced-control ablations; same frozen host/shaders as the prior stage breakdown')
    write(out/'manifest.json',m)
    write(out/'protocol.json',dict(scene='Prior diffuse Cornell, 1440x2560, 66 DiscreteNominal Point views, OwningChannel, Hybrid, six bounces, TS3A3, general XYZ/yaw/pitch/roll motion',
        variable='Only LF_TEMPORAL_POINT_FAST_PATHS process control changes. Temporal resampling remains enabled. Other LF environment overrides are cleared.',
        timing='Three separately warmed processes per variant, alternating/reversed order; 40 moving frames per process after 16 stationary frames and >=2s preconditioning. Profiler/capture/statistics disabled. Median of process medians.',
        profiling='One separate profile process per variant. 44 raw records bracket motion; select [2:42] after verifying static/moving/static signature for each production collect scope.',
        validation='Every isolated/combined variant compares five float32 RGB images against frozen baseline seed0. Successful combined controls compare all eight prior seeds (40 checkpoint images) before default promotion. Bitwise parity is evidence for this tested setup, not a proof for every scene.',
        storage='User-approved E: continuation; previous artifacts preserved'))

def config(out,variant,phase,seeds=None):
    c=copy.deepcopy(read(out/'config.json'));c.update(variant=variant,phase=phase,seeds=seeds or [27182819])
    c['options']['reSTIRPathTracingOptions']['useTemporalResampling']=True
    c['options']['lightFieldOptions']['profileReuseStages']=phase=='profile'
    return c

def launch(out,label,c,runtime='runtime'):
    job=out/'jobs'/label
    if (job/'completion.json').exists():
        assert read(job/'settings.json')==c and read(job/'process-result.json')['code']==0;return job
    assert not job.exists(),job
    before=b.idle();job.mkdir(parents=True);write(job/'settings.json',c);(job/'gpu-before.txt').write_text(before)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_','SV_'))}
    env.update(FALCOR_DEVMODE='0',LF_POINT_RUN=str(out),LF_POINT_JOB=str(job),
        LF_TEMPORAL_PROFILE_SPLIT='0',TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    if c['variant']!='auto':env['LF_TEMPORAL_POINT_FAST_PATHS']=c['variant']
    cmd=[str(out/runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
    write(job/'launch.json',dict(command=cmd,cwd=str(out),environmentOverrides={k:v for k,v in env.items() if k.startswith(('LF_','FALCOR_')) or k in ('TEMP','TMP','PYTHONDONTWRITEBYTECODE')}))
    write(out/'progress.json',dict(active=label,complete=False));print('RUNNING',label,flush=True)
    start=time.perf_counter();utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    with (job/'process.log').open('w') as log:
        p=subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1500,creationflags=subprocess.CREATE_NO_WINDOW)
    write(job/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start,startedUTC=utc,finishedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    assert p.returncode==0 and read(job/'completion.json')['complete'],job
    assert '(Error)' not in (job/'process.log').read_text(errors='replace'),job
    print('FINISHED',label,round(time.perf_counter()-start,2),flush=True);return job

def parity(job):
    prior=read(PRIOR/'jobs/quality/spatial-angular/trajectories.json');checks=[]
    for trajectory in read(job/'trajectories.json'):
        ref=next(x for x in prior if x['seed']==trajectory['seed'])
        for row in trajectory['frames']:
            path=job/row['image'];assert sha(path)==row['sha256']
            old=next(x for x in ref['frames'] if x['frame']==row['frame'])
            refpath=PRIOR/'jobs/quality/spatial-angular'/old['image'];assert sha(refpath)==old['sha256']
            a=np.load(path);z=np.load(refpath);diff=a.astype('f8')-z
            checks.append(dict(seed=trajectory['seed'],frame=row['frame'],unequalChannels=int(np.count_nonzero(a.view('u4')!=z.view('u4'))),
                RMSE=float(np.sqrt(np.mean(diff*diff))),maxAbs=float(np.max(np.abs(diff)))))
    write(job/'image-parity.json',checks)
    print('PARITY',job.name,len(checks),'images;',sum(x['unequalChannels'] for x in checks),'unequal channels',flush=True)
    return all(x['unequalChannels']==0 for x in checks)

def run(out,phase,variants):
    assert sha(out/'worker.py')==read(out/'manifest.json')['workerSHA256']
    if phase=='profile':
        for variant in variants:parity(launch(out,'profile/'+variant,config(out,variant,'profile')))
    elif phase=='timing':
        for ri in range(3):
            for variant in (variants if ri%2==0 else variants[::-1]):launch(out,f'timing-{ri}/'+variant,config(out,variant,'timing'))
    elif phase=='validation':
        seeds=[x['seed'] for x in read(PRIOR/'jobs/quality/spatial-angular/trajectories.json')]
        for variant in variants:
            assert parity(launch(out,'validation/'+variant,config(out,variant,'validation',seeds))),variant
    elif phase=='default':
        seeds=[x['seed'] for x in read(PRIOR/'jobs/quality/spatial-angular/trajectories.json')]
        assert parity(launch(out,'default/validation',config(out,'auto','validation',seeds),'runtime-default'))
        for ri in range(3):launch(out,f'default/timing-{ri}',config(out,'auto','timing'),'runtime-default')
        assert parity(launch(out,'default/profile',config(out,'auto','profile'),'runtime-default'))
    write(out/(phase+'-complete.json'),dict(complete=True,variants=variants))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','profile','timing','validation','default']);p.add_argument('--out',type=Path,required=True);p.add_argument('--variants',nargs='+',default=list(VARIANTS));a=p.parse_args()
    if a.action=='prepare':prepare(a.out.resolve())
    else:run(a.out.resolve(),a.action,a.variants)

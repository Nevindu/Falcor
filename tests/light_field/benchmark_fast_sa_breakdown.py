"""Matched temporal off/on timing plus combined/split GPU stage profiling."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

PRIOR=Path('E:/Falcor9-Benchmarks/cornell-temporal-profile-ts3a3-general/20261208T194611285186Z')
OLD=Path('D:/Falcor9-Benchmarks/cornell-nominal-s3a3-quick-timing/20261207T211645853318Z')
WORKER=Path(__file__).with_name('render_fast_sa_breakdown.py')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def prepare(out):
    assert (out/'benchmark-registration.json').exists() and out.drive.lower()=='e:'
    assert not (out/'manifest.json').exists()
    assert shutil.disk_usage(out).free>8*2**30
    prior=read(PRIOR/'manifest.json')
    for name in ('runtime','scratch','shader-cache','jobs','numpy310'): (out/name).mkdir()
    for name,h in prior['runtimeHashes'].items():
        src=PRIOR/'runtime'/name;assert sha(src)==h,name
        dst=out/'runtime'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert sha(dst)==h
    for name,h in prior['numpyHashes'].items():
        src=Path(prior['numpyPath'])/name;assert sha(src)==h
        dst=out/'numpy310'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    for name in ('cornell_box.pyscene','calibration.json'):
        shutil.copy2(PRIOR/name,out/name)
    shutil.copy2(PRIOR/'manifest.json',out/'prior-manifest.json')
    shutil.copy2(WORKER,out/'worker.py');shutil.copy2(__file__,out/Path(__file__).name)
    c=read(PRIOR/'config.json');c['scene']=str(out/'cornell_box.pyscene')
    c['options']['lightFieldOptions'].update(calibrationProfile=str(out/'calibration.json'),
        temporalLookup='ReducedLattice',temporalLatticeMetric='SpatialAngular')
    write(out/'config.json',c)
    write(out/'manifest.json',dict(runtime=str(out/'runtime'),runtimeHashes=prior['runtimeHashes'],
        sourceManifest=str(PRIOR/'manifest.json'),sourceManifestSHA256=sha(PRIOR/'manifest.json'),
        sourceHashes=prior['sourceHashes'],numpyPath=str(out/'numpy310'),numpyHashes=prior['numpyHashes'],
        workerSHA256=sha(out/'worker.py'),configSHA256=sha(out/'config.json'),sceneSHA256=sha(out/'cornell_box.pyscene'),
        calibrationSHA256=sha(out/'calibration.json'),
        binaryAndShaderParity=True,rendererChanges='None; exact frozen binaries and shaders from the preceding comparison',
        priorReport=str(PRIOR/'REPORT.md'),historicalReport=str(OLD/'REPORT.md'),
        storageAuthorization='Continuation of the user-approved E: Cornell benchmark investigation; D: remains nearly full'))
    write(out/'protocol.json',dict(scene='Same fully diffuse Cornell, native 1440x2560 DiscreteNominal Point, 66 views at 18.409167 mm/view',
        estimator='OwningChannel, full sampling, six bounces, Hybrid, history cap20; S3 SameViewRect then A3 nominal rank tiles',
        matchedComparison='Only useTemporalResampling toggles off/on; same 64 poses and seeds as preceding Fast SpatialAngular comparison',
        timing='Three separate processes per arm, alternating order; >=2s/8-frame preconditioning then 16 stationary warmup and 40 moving frames. Profiler OFF; median of process medians of device-fenced renderFrame wall time. Capture/statistics/pose/seed/IO excluded.',
        profiling='Use profile-aligned: separate profiler-ON off/on/split processes; capture before frame16 through after60. Align 44 raw GPU records to the 40 moving frames using both motion boundaries. Preserve raw arrays; do not assume source-level timestamp latency.',
        split='Existing LF_TEMPORAL_PROFILE_SPLIT=1 instrumentation separates primary localization, address lookup, load/queue, forward shifts, reverse shifts, merge. Adds dispatches and queue scans; report overhead separately. Verify five images bitwise against combined and prior unprofiled frames.',
        historicalBridge='One supplementary current-binary RGB/luminance temporal-off static-camera timing process; same scene/calibration and S3A3. This is not the matched temporal delta.',
        aggregation='Headline wall times separate from GPU profile statistics. Mean per-event GPU times permit hierarchy residuals; do not double-count parents/children. Split measurements are diagnostic, not an exact decomposition of the production kernel.'))
    print('PREPARED',out,flush=True)

def idle():
    proc=subprocess.check_output(['powershell','-NoProfile','-Command',
        "@(Get-Process Mogwai,FalcorTest,LightFieldStudio -ErrorAction SilentlyContinue).Id"],text=True)
    assert not proc.strip(),'Another renderer is active; leave it alone'
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True)
    assert all(float(line.split(',')[-3])<=10 for line in raw.strip().splitlines()),raw
    return raw

def settings(out,arm,phase):
    c=copy.deepcopy(read(out/'config.json'));c.update(arm=arm,phase=phase,temporal=arm in ('on','split'),split=arm=='split',target='OwningChannel')
    c['options']['reSTIRPathTracingOptions']['useTemporalResampling']=c['temporal']
    c['options']['lightFieldOptions']['profileReuseStages']=phase=='profile'
    if arm=='rgb-static':
        c['poses']=[copy.deepcopy(c['poses'][0]) for _ in range(64)];c['target']='LuminanceRGB'
        c['options']['lightFieldOptions'].update(interlacedReuseTarget='LuminanceRGB',temporalCameraMotion='Horizontal',temporalLookup='Exhaustive')
        # ReducedLattice is restricted to OwningChannel even when T is disabled.
    return c

def launch(out,label,c):
    job=out/'jobs'/label
    if (job/'completion.json').exists():
        assert read(job/'settings.json')==c and read(job/'process-result.json')['code']==0;return
    assert not job.exists(),'Inspect incomplete job: '+str(job)
    before=idle();job.mkdir(parents=True);write(job/'settings.json',c);(job/'gpu-before.txt').write_text(before)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_','SV_'))}
    env.update(FALCOR_DEVMODE='0',LF_BREAKDOWN_RUN=str(out),LF_BREAKDOWN_JOB=str(job),
        TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1',
        LF_TEMPORAL_PROFILE_SPLIT='1' if c['split'] else '0')
    command=[str(out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
    write(job/'launch.json',dict(command=command,cwd=str(out),environmentOverrides={k:env[k] for k in ('FALCOR_DEVMODE','LF_BREAKDOWN_RUN','LF_BREAKDOWN_JOB','TEMP','TMP','LF_TEMPORAL_PROFILE_SPLIT')}))
    write(out/'progress.json',dict(active=label,complete=False));print('RUNNING',label,flush=True)
    start=time.perf_counter();started=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    with (job/'process.log').open('w') as log:
        proc=subprocess.run(command,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200,creationflags=subprocess.CREATE_NO_WINDOW)
    write(job/'process-result.json',dict(code=proc.returncode,seconds=time.perf_counter()-start,startedUTC=started,
        finishedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    assert proc.returncode==0 and (job/'completion.json').exists(),job
    assert '(Error)' not in (job/'process.log').read_text(errors='replace'),job
    print('FINISHED',label,round(time.perf_counter()-start,2),flush=True)

def run(out,phase):
    assert sha(out/'worker.py')==read(out/'manifest.json')['workerSHA256']
    if phase=='timing':
        for repeat in range(3):
            for arm in (('off','on') if repeat%2==0 else ('on','off')):
                launch(out,f'timing-{repeat}/{arm}',settings(out,arm,'timing'))
    elif phase in ('profile','profile-aligned'):
        for arm in ('off','on','split'):
            c=settings(out,arm,'profile')
            if phase=='profile-aligned':c.update(profileStart=16,profileEnd=60)
            launch(out,phase+'/'+arm,c)
    else:launch(out,'bridge/rgb-static',settings(out,'rgb-static','timing'))
    write(out/(phase+'-complete.json'),dict(complete=True,phase=phase))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','timing','profile','profile-aligned','bridge']);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();out=a.out.resolve()
    if a.action=='prepare':prepare(out)
    else:run(out,a.action)

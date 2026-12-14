"""Matched Point reservoir layout parity and quick native Cornell TS3A3 timings."""
import copy
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import benchmark_temporal_profile_ts3a3 as base

read,write,sha=base.read,base.write,base.sha
out=Path(sys.argv[1])
prior=Path('D:/Falcor9-Benchmarks/cornell-memory-optimizations-raygen-fix/20261209T022150618630Z')
assert (out/'benchmark-registration.json').exists() and not (out/'manifest.json').exists()
old=read(prior/'manifest.json');runtime=out/'runtime';runtime.mkdir()
for name in old['runtimeHashes']:
    src=base.BUILD/name;dst=runtime/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
material='shaders/Rendering/Materials/StandardMaterialInstance.slang'
shutil.copy2(prior/'runtime'/material,runtime/material)
for name in ('cornell_box.pyscene','calibration.json'):shutil.copy2(prior/name,out/name)
for name in ('jobs','scratch','shader-cache','sources'):(out/name).mkdir()
c=read(prior/'config.json');c['scene']=str(out/'cornell_box.pyscene')
c['options']['lightFieldOptions']['calibrationProfile']=str(out/'calibration.json')
write(out/'config.json',c)
worker=Path(__file__).with_name('render_fast_sa_view_cache.py').read_text()
worker=worker.replace("    save('cache-state.json',cache_state)\n    assert", "    save('cache-state.json',cache_state)\n    assert cache_state['reservoirStrideBytes']==(84 if lf['compactPointReservoirs'] else 96),cache_state\n    assert cache_state['compactGeometryGateEnabled'] and cache_state['proceduralSingletonGroups']\n    assert cache_state['selectedNeighborCaptureBytes']==(1440*2560*3*7*4 if lf['captureSelectedNeighbors'] else 0)\n    assert",1)
worker=worker.replace("                st=renderer.readLightFieldStatistics()\n                assert st['temporalDispatchesThisFrame']", "                save(f'neighbors-{fi:03d}.json',renderer.writeLightFieldNeighborSelections(str(job/f'neighbors-{fi:03d}.bin')))\n                st=renderer.readLightFieldStatistics()\n                assert st['temporalDispatchesThisFrame']",1)
worker=worker.replace("    save('completion.json',", "    rgb=np.ascontiguousarray(graph.get_output('PathTracer.color').to_numpy()[...,:3],dtype=np.float32)\n    assert np.isfinite(rgb).all() and np.max(rgb)>0\n    np.save(job/'final-image.npy',rgb)\n    save('completion.json',",1)
(out/'worker.py').write_text(worker)
shutil.copy2(__file__,out/Path(__file__).name)
sources={}
for folder in ('Source/Modules/ReSTIRPathTracing','Source/RenderPasses/PathTracer'):
    shutil.copytree(base.REPO/folder,out/'sources'/folder,ignore=base.IGNORE)
    for p in (out/'sources'/folder).rglob('*'):
        if p.is_file():sources[p.relative_to(out/'sources').as_posix()]=sha(p)
write(out/'manifest.json',dict(runtime=str(runtime),numpyPath=old['numpyPath'],sourceHashes=sources,
    runtimeHashes={p.relative_to(runtime).as_posix():sha(p) for p in runtime.rglob('*') if p.is_file()},
    workerSHA256=sha(out/'worker.py'),configSHA256=sha(out/'config.json'),sceneSHA256=sha(out/'cornell_box.pyscene'),calibrationSHA256=sha(out/'calibration.json'),
    baseline=str(prior),baselineResults=read(prior/'results.json'),baselineManifestSHA256=sha(prior/'manifest.json'),
    protocol='Same original64-frame general-motion Cornell TS3A3 trajectory, seed27182819. Validation off/on at frames24,36,48,55,63: full T/S/A neighbor IDs and float32 RGB. One uninstrumented off timing process and two on processes: >=2s preconditioning then median of moving frames16..55; CPU wall renderFrame+device.wait; profiler/capture/statistics disabled within timed interval.'))
print('PREPARED',out,flush=True)

def launch(label,compact,validation):
    gpu=base.idle();job=out/'jobs'/label;job.mkdir();cfg=copy.deepcopy(c)
    cfg.update(variant='compact' if compact else 'legacy',phase='validation' if validation else 'timing',seeds=[27182819])
    cfg['options']['lightFieldOptions'].update(compactPointReservoirs=compact,captureSelectedNeighbors=validation)
    write(job/'settings.json',cfg);(job/'gpu-before.txt').write_text(gpu)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
    env.update(LF_POINT_RUN=str(out),LF_POINT_JOB=str(job),FALCOR_DEVMODE='0',TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1',LF_TEMPORAL_PROFILE_SPLIT='0')
    cmd=[str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
    write(job/'launch.json',dict(command=cmd,environmentOverrides={k:v for k,v in env.items() if k.startswith(('LF_','FALCOR_')) or k in ('TEMP','TMP','PYTHONDONTWRITEBYTECODE')}))
    print('RUNNING',label,flush=True);start=time.perf_counter()
    with (job/'process.log').open('w') as log:
        p=subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200,creationflags=subprocess.CREATE_NO_WINDOW)
    write(job/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
    assert p.returncode==0 and read(job/'completion.json')['complete'],job
    assert '(Error)' not in (job/'process.log').read_text(errors='replace'),job
    print('FINISHED',label,flush=True);return job

def equal_files(a,b):
    assert a.stat().st_size==b.stat().st_size,(a,b)
    with a.open('rb') as fa,b.open('rb') as fb:
        while True:
            x=fa.read(4*1024*1024);y=fb.read(4*1024*1024)
            assert x==y,(a,b)
            if not x:break
    return dict(bytes=a.stat().st_size,sha256=sha(a),identical=True)

off=launch('validation-off',False,True)
on=launch('validation-on',True,True)
parity=[]
for fi in (24,36,48,55,63):
    row=dict(frame=fi,neighbors=equal_files(off/f'neighbors-{fi:03d}.bin',on/f'neighbors-{fi:03d}.bin'),
             rgb=equal_files(off/f'seed-00-frame-{fi:03d}.npy',on/f'seed-00-frame-{fi:03d}.npy'),
             emission=equal_files(off/f'neighbors-{fi:03d}.bin.primary-emission.f32',on/f'neighbors-{fi:03d}.bin.primary-emission.f32'))
    parity.append(row)
historical=equal_files(off/'final-image.npy',prior/'jobs/timing-1/final-image.npy')
write(out/'parity.json',dict(complete=True,checkpoints=parity,historicalFinalImage=historical,totalNeighborIds=5*7*1440*2560*3))
print('PARITY_PASSED',flush=True)
timings=[]
for label,compact in [('timing-on-1',True),('timing-off',False),('timing-on-2',True)]:
    job=launch(label,compact,False)
    equal_files(job/'final-image.npy',off/'final-image.npy')
    samples=read(job/'timing.json')['samplesMs'];assert len(samples)==40
    timings.append(dict(label=label,compact=compact,medianMs=statistics.median(samples)))
    write(out/'timing-progress.json',timings);print('TIMING',timings[-1],flush=True)
current=statistics.median(x['medianMs'] for x in timings if x['compact'])
baseline=read(prior/'results.json')['medianMs'];contemporary=next(x['medianMs'] for x in timings if not x['compact'])
write(out/'results.json',dict(complete=True,timings=timings,medianMs=current,previousMedianMs=baseline,
    savedMs=baseline-current,percentLower=100*(1-current/baseline),contemporaryOffMs=contemporary,
    contemporarySavedMs=contemporary-current,reservoirStrideBefore=96,reservoirStrideAfter=84,
    mainBankSavedBytes=4*1440*2560*3*12,parityPassed=True))
write(out/'completion.json',dict(complete=True,validationProcesses=2,timingProcesses=3,parityPassed=True))
print(json.dumps(read(out/'results.json')),flush=True)

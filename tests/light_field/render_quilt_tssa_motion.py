"""Mogwai worker; all quality/reference readbacks are outside frame timing."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import time
from falcor import *

out=Path(os.environ['LF_EQUAL_TIME_OUTPUT']).resolve()
cfg=json.loads(Path(os.environ['LF_EQUAL_TIME_SETTINGS']).read_text())
def save(name,value):(out/name).write_text(json.dumps(value,indent=2,default=str))
reference=cfg['phase']=='reference'
graph=RenderGraph('QuiltTSSAMotion')
renderer=createPass('PathTracer',cfg['options']);graph.addPass(renderer,'PathTracer');output='PathTracer.color'
if reference:
    accumulator=createPass('AccumulatePass',dict(enabled=True,precisionMode='Double',autoReset=False,maxFrameCount=0))
    graph.addPass(accumulator,'Accumulate');graph.addEdge(output,'Accumulate.input');output='Accumulate.output'
graph.markOutput(output);m.addGraph(graph)
os.environ['LF_VERIFIED_EMISSION_ONLY']='1';m.loadScene(cfg['scene'])
audit=[]
for i in range(m.scene.stats['materialCount']):
    material=m.scene.get_material(i);name=material.name;kind=str(material.type)
    assert ('Standard' if name=='Light' else 'PBRTDiffuse') in kind
    assert material.emissive==(name=='Light')
    if name=='Light':assert [material.emissiveColor.x,material.emissiveColor.y,material.emissiveColor.z]==[17,12,4] and material.emissiveFactor==5
    audit.append(dict(name=name,type=kind,emissive=material.emissive))
save('material-audit.json',audit)
m.resizeFrameBuffer(*cfg['dimensions']);m.clock.pause();m.ui=False;m.profiler.enabled=False
camera=m.scene.camera
def xyz(v):return [v.x,v.y,v.z]
camera_state={k:xyz(getattr(camera,k)) for k in ['position','target','up']}
camera_state.update({k:getattr(camera,k) for k in ['aspectRatio','focalLength','frameHeight','focalDistance','apertureRadius']})
initial_position=float3(*xyz(camera.position));initial_target=float3(*xyz(camera.target))
save('configuration.json',dict(options=cfg['options'],dimensions=cfg['dimensions'],camera=camera_state,scene=cfg['scene'],accumulation='Double' if reference else 'None',profilerEnabled=False))
def pose(mm):
    camera.position=initial_position+float3(mm*.001,0,0);camera.target=initial_target+float3(mm*.001,0,0)
def offset(frame):return min(90,max(0,frame-29))
def frame_seed(seed,frame):return (seed+15485863*frame)%4294967296
for i in range(3):renderer.fixedSeed=900000+i;m.renderFrame()
device=graph.get_output(output).device;device.wait()
save('device.json',dict(adapter=device.info.adapter_name,api=device.info.api_name));save('effective-properties.json',dict(renderer.properties));save('scene-stats.json',dict(m.scene.stats))
m.frameCapture.outputDir=str(out)
def estimate(seed,mm):
    begin=time.perf_counter();pose(mm);renderer.fixedSeed=seed;m.renderFrame();device.wait();return 1000*(time.perf_counter()-begin)
def capture(label):
    m.frameCapture.baseFilename=label;m.frameCapture.capture();device.wait()
    create=ctypes.windll.kernel32.CreateFileW
    create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE];create.restype=wintypes.HANDLE
    close=ctypes.windll.kernel32.CloseHandle;close.argtypes=[wintypes.HANDLE]
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        paths=list(out.glob(label+'.'+output+'.*.exr'))
        if len(paths)==1 and paths[0].stat().st_size>0:
            handle=create(str(paths[0]),0x80000000,0,None,3,0,None)
            if handle!=ctypes.c_void_p(-1).value:close(handle);return paths[0].name
        time.sleep(.02)
    raise RuntimeError('Capture writer timeout: '+label)

if reference:
    pose(cfg['poseMM']);estimate(880000001,cfg['poseMM']);accumulator.reset();times=[]
    for j,seed in enumerate(cfg['seeds']):
        times.append(estimate(seed,cfg['poseMM']))
        if (j+1)%16==0:save('progress.json',dict(frames=j+1,total=len(cfg['seeds'])))
    save('reference.json',dict(image=capture('reference'),frames=len(times),spp=len(times)*cfg['options']['samplesPerPixel'],poseMM=cfg['poseMM'],renderMs=sum(times),cameraPosition=xyz(camera.position)))
else:
    started=time.perf_counter();i=0
    while time.perf_counter()-started<2 or i<24:
        estimate(700000+7919*i,1+i%24);i+=1
    scorer=None;scorelog=None
    if cfg['phase']=='quality' and cfg.get('streamScore'):
        scorelog=(out/'scorer.log').open('w')
        scorer=subprocess.Popen([cfg['analysisPython'],cfg['scorer'],'--phase','serve'],cwd=str(Path(cfg['campaign']).parents[3]),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=scorelog,text=True)
    runs=[]
    seeds=[cfg.get('timingSeed',810000000)] if cfg['phase']=='timing' else cfg['seeds']
    for run_index,seed in enumerate(seeds):
        pose(0);renderer.reset();times=[];rows=[]
        frames=[0,29,30,31,45,119,120,149] if cfg['phase']=='validation' else list(range(150))
        for frame in frames:
            mm=offset(frame);elapsed=estimate(frame_seed(seed,frame),mm);times.append(elapsed)
            if cfg['phase']=='timing':continue
            if frame not in cfg['checkpoints'] and cfg['phase']!='validation':continue
            row=dict(seed=seed,frame=frame,frameSeed=frame_seed(seed,frame),poseMM=mm,elapsedMs=elapsed,cameraPosition=xyz(camera.position))
            if cfg['phase'] in ['validation','diagnostics']:
                row['statistics']=renderer.readLightFieldStatistics()
                if cfg['phase']=='diagnostics' and frame in [30,31,119]:row['motion']=renderer.writeLightFieldMotionVectors(str(out/f'motion-{frame:03d}.f32'))
            if cfg['phase'] in ['quality','validation']:
                row['image']=capture(f'run-{run_index:02d}-frame-{frame:03d}')
                if scorer:
                    request=dict(path=str(out/row['image']),arm=cfg['arm'],seed=seed,frame=frame,poseMM=mm,spp=cfg['options']['samplesPerPixel'])
                    scorer.stdin.write(json.dumps(request)+'\n');scorer.stdin.flush();response=scorer.stdout.readline()
                    if not response:raise RuntimeError('CPU scorer terminated; inspect scorer.log')
                    result=json.loads(response);assert result.get('ok'),result;row['score']=result['score']
                    retain=cfg.get('retainAll',False) or frame in cfg['primaryCheckpoints'];row['retained']=retain
                    if not retain:
                        scratch=(out/row['image']).resolve();assert scratch.parent==out and scratch.suffix=='.exr'
                        scratch.unlink()
            rows.append(row)
            save('trajectory-current.json',dict(seed=seed,completedFrame=frame,frames=rows))
        runs.append(dict(seed=seed,frames=rows,perFrameMs=times));save('trajectories.json',runs)
        print('MOTION_RUN_DONE',cfg['arm'],seed,flush=True)
    if scorer:
        scorer.stdin.close();assert scorer.wait(timeout=60)==0;scorelog.close()
    if cfg['phase']=='timing':save('timing.json',dict(samplesMs=times,frames=150,captureEnabled=False,statisticsReadback=False,profilerEnabled=False))
save('completion.json',dict(complete=True));print('QUILT_MOTION_DONE',cfg['arm'],cfg['phase'],flush=True);exit()

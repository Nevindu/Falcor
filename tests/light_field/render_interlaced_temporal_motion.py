"""Point interlaced horizontal-motion worker. Launch through the campaign script."""
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import time
from falcor import *

out=Path(os.environ['LF_EQUAL_TIME_OUTPUT']).resolve()
cfg=json.loads(Path(os.environ['LF_EQUAL_TIME_SETTINGS']).read_text())
if cfg['sceneName']=='coffee' and cfg['phase']!='validation':
    assert (out.parents[2]/'coffee-camera-right-validated.json').exists(), 'Camera-right CoffeeMaker validation must precede benchmarks'
def save(name,value): (out/name).write_text(json.dumps(value,indent=2,default=str))
reference=cfg['phase']=='reference'
graph=RenderGraph('InterlacedTemporalMotion')
renderer=createPass('PathTracer',cfg['options']);graph.addPass(renderer,'PathTracer');output='PathTracer.color'
if reference:
    accumulator=createPass('AccumulatePass',dict(enabled=True,precisionMode='Double',autoReset=False,maxFrameCount=0))
    graph.addPass(accumulator,'Accumulate');graph.addEdge(output,'Accumulate.input');output='Accumulate.output'
graph.markOutput(output);m.addGraph(graph)
if cfg['sceneName']=='cornell':os.environ['LF_VERIFIED_EMISSION_ONLY']='1'
else:os.environ['SSAT_SCENE_CAMERA']='lkg_go'
m.loadScene(cfg['scene'])
audit=[]
for i in range(m.scene.stats['materialCount']):
    mat=m.scene.get_material(i)
    if cfg['sceneName']=='cornell':assert ('Standard' if mat.name=='Light' else 'PBRTDiffuse') in str(mat.type)
    else:assert 'Standard' in str(mat.type)
    audit.append(dict(name=mat.name,type=str(mat.type),emissive=mat.emissive))
save('material-audit.json',audit)
m.resizeFrameBuffer(*cfg['dimensions']);m.clock.pause();m.ui=False;m.profiler.enabled=False
camera=m.scene.camera
def xyz(v):return [v.x,v.y,v.z]
initial_position=float3(*xyz(camera.position));initial_target=float3(*xyz(camera.target))
forward=[b-a for a,b in zip(xyz(initial_position),xyz(initial_target))];up=xyz(camera.up)
r=[forward[1]*up[2]-forward[2]*up[1],forward[2]*up[0]-forward[0]*up[2],forward[0]*up[1]-forward[1]*up[0]]
norm=math.sqrt(sum(x*x for x in r));right=float3(*(x/norm for x in r))
state={k:xyz(getattr(camera,k)) for k in ['position','target','up']}
state.update({k:getattr(camera,k) for k in ['aspectRatio','focalLength','frameHeight','focalDistance','apertureRadius']})
save('configuration.json',dict(options=cfg['options'],dimensions=cfg['dimensions'],camera=state,cameraRight=xyz(right),scene=cfg['scene'],accumulation='Double' if reference else 'None'))
def pose(mm,vertical=0):
    d=right*(mm*.001)+float3(0,vertical*.001,0);camera.position=initial_position+d;camera.target=initial_target+d
def offset(frame):return max(0,frame-3)
def frame_seed(seed,frame):return (seed+15485863*frame)%4294967296
for i in range(3):renderer.fixedSeed=900000+i;m.renderFrame()
device=graph.get_output(output).device;device.wait()
save('device.json',dict(adapter=device.info.adapter_name,api=device.info.api_name))
save('effective-properties.json',dict(renderer.properties))
m.frameCapture.outputDir=str(out)
def estimate(seed,mm,vertical=0):
    begin=time.perf_counter();pose(mm,vertical);renderer.fixedSeed=seed;m.renderFrame();device.wait()
    return 1000*(time.perf_counter()-begin)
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
        if (j+1)%8==0:save('progress.json',dict(frames=j+1,total=len(cfg['seeds'])))
    save('reference.json',dict(image=capture('reference'),frames=len(times),spp=len(times)*cfg['options']['samplesPerPixel'],poseMM=cfg['poseMM'],cameraPosition=xyz(camera.position),renderMs=sum(times)))
else:
    started=time.perf_counter();i=0
    while time.perf_counter()-started<2 or i<16:
        estimate(700000+7919*i,1+i%16);i+=1
    runs=[]
    for ri,seed in enumerate(cfg['seeds']):
        pose(0);renderer.reset();times=[];rows=[]
        for frame in range(cfg['frames']):
            mm=offset(frame);dt=estimate(frame_seed(seed,frame),mm);times.append(dt)
            if frame not in cfg['checkpoints']:continue
            row=dict(seed=seed,frame=frame,poseMM=mm,cameraPosition=xyz(camera.position),elapsedMs=dt)
            if cfg['phase'] in ['validation','diagnostics']:row['statistics']=renderer.readLightFieldStatistics()
            if cfg['phase'] in ['validation','quality']:row['image']=capture(f'run-{ri:02d}-frame-{frame:03d}')
            rows.append(row)
            save('progress.json',dict(run=ri,frame=frame))
        # Explicit unsupported-motion reset control, outside quality/timing frames.
        if cfg['phase']=='validation':
            estimate(frame_seed(seed,cfg['frames']),offset(cfg['frames']-1),1)
            rows.append(dict(frame='vertical-reset',statistics=renderer.readLightFieldStatistics()))
        runs.append(dict(seed=seed,frames=rows,perFrameMs=times));save('trajectories.json',runs)
    if cfg['phase']=='timing':save('timing.json',dict(samplesMs=times[4:],profilerEnabled=False,captureEnabled=False,statisticsReadback=False))
save('completion.json',dict(complete=True));print('INTERLACED_TEMPORAL_DONE',cfg['sceneName'],cfg['arm'],cfg['phase'],flush=True);exit()

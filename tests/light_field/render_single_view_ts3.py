"""Single-view moving-camera TS3 worker; launched by benchmark_single_view_ts3.py."""
import ctypes
from ctypes import wintypes
import json, math, os, time
from pathlib import Path
from falcor import *

out=Path(os.environ['SV_TS_OUTPUT'])
cfg=json.loads(Path(os.environ['SV_TS_SETTINGS']).read_text())
def save(name,value):
    p=out/name;t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(value,indent=2,default=str));t.replace(p)
reference=cfg['phase']=='reference'
g=RenderGraph('SingleViewTS3')
pt=createPass('PathTracer',cfg['options'])
v=createPass('VBufferRT',dict(samplePattern='Center',sampleCount=1,useAlphaTest=True))
g.addPass(pt,'PathTracer');g.addPass(v,'VBufferRT')
for name in ['vbuffer','viewW','mvec']:g.addEdge('VBufferRT.'+name,'PathTracer.'+name)
output='PathTracer.color'
if reference:
    acc=createPass('AccumulatePass',dict(enabled=True,precisionMode='Double',autoReset=False,maxFrameCount=0))
    g.addPass(acc,'Accumulate');g.addEdge(output,'Accumulate.input');output='Accumulate.output'
g.markOutput(output);m.addGraph(g);m.loadScene(cfg['scene']);m.resizeFrameBuffer(*cfg['dimensions'])
m.clock.pause();m.ui=False;m.profiler.enabled=False
camera=m.scene.camera
for k,val in cfg['camera'].items():setattr(camera,k,float3(*val) if isinstance(val,list) else val)
def xyz(v):return [v.x,v.y,v.z]
p0=float3(*xyz(camera.position));t0=float3(*xyz(camera.target))
f=[b-a for a,b in zip(xyz(p0),xyz(t0))];u=xyz(camera.up)
r=[f[1]*u[2]-f[2]*u[1],f[2]*u[0]-f[0]*u[2],f[0]*u[1]-f[1]*u[0]]
norm=math.sqrt(sum(x*x for x in r));right=float3(*(x/norm for x in r))
def pose(mm):
    delta=right*(.001*mm);camera.position=p0+delta;camera.target=t0+delta
def raw(seed,mm):
    pose(mm);pt.fixedSeed=seed;m.renderFrame()
for i in range(8):raw(900000+i,0)
device=g.get_output(output).device;device.wait()
save('device.json',dict(adapter=device.info.adapter_name,api=device.info.api_name))
save('effective-properties.json',dict(pt.properties));save('vbuffer-properties.json',dict(v.properties))
save('configuration.json',dict(camera={k:xyz(getattr(camera,k)) if isinstance(val,list) else getattr(camera,k) for k,val in cfg['camera'].items()},cameraRight=xyz(right),scene=cfg['scene'],dimensions=cfg['dimensions'],accumulation='Double' if reference else 'None'))
save('materials.json',[dict(name=m.scene.get_material(i).name,type=str(m.scene.get_material(i).type)) for i in range(m.scene.stats['materialCount'])])
m.frameCapture.outputDir=str(out)
def estimate(seed,mm):
    pose(mm);pt.fixedSeed=seed;t=time.perf_counter();m.renderFrame();device.wait();return 1000*(time.perf_counter()-t)
def capture(label):
    m.frameCapture.baseFilename=label;m.frameCapture.capture();device.wait()
    create=ctypes.windll.kernel32.CreateFileW
    create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE];create.restype=wintypes.HANDLE
    close=ctypes.windll.kernel32.CloseHandle;close.argtypes=[wintypes.HANDLE]
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        files=list(out.glob(label+'.'+output+'.*.exr'))
        if len(files)==1 and files[0].stat().st_size:
            h=create(str(files[0]),0x80000000,0,None,3,0,None)
            if h!=ctypes.c_void_p(-1).value:close(h);return files[0].name
        time.sleep(.02)
    raise RuntimeError('Capture timeout '+label)

if reference:
    estimate(880000001,cfg['poseMM']);acc.reset();times=[]
    for i,seed in enumerate(cfg['seeds']):
        times.append(estimate(seed,cfg['poseMM']))
        if (i+1)%8==0:save('progress.json',dict(frame=i+1,total=len(cfg['seeds'])))
    save('reference.json',dict(image=capture('reference'),spp=len(times)*cfg['options']['samplesPerPixel'],renderMs=sum(times),poseMM=cfg['poseMM']))
else:
    trajectories=[]
    if cfg['phase']=='timing':
        started=time.monotonic();i=0
        while time.monotonic()-started<2 or i<24:
            estimate(700000+i*7919,1+i%16);i+=1
        save('preconditioning.json',dict(frames=i,seconds=time.monotonic()-started))
    if cfg['phase']=='profile':m.profiler.enabled=True
    # RTXDI uses its own frame-index RNG. Keep that index advancing between
    # trajectories, while explicitly clearing both histories. A PathTracer
    # reset alone would leave the single-view and RTXDI reservoirs populated.
    for index,seed in enumerate(cfg['seeds']):
        di=cfg['options']['RTXDIOptions']
        pt.set_properties(dict(RTXDIOptions=dict(di,mode='NoResampling')))
        pt.set_properties(dict(useReSTIRPT=cfg['options']['useReSTIRPT'],RTXDIOptions=di))
        pose(0);pt.reset();times=[];rows=[]
        for frame in range(cfg['frames']):
            if cfg['phase']=='profile' and frame==4:m.profiler.start_capture(33)
            ms=estimate((seed+15485863*frame)%4294967296,max(0,frame-3));times.append(ms)
            if frame in cfg['checkpoints']:
                row=dict(seed=seed,trajectory=index,frame=frame,poseMM=max(0,frame-3),cameraPosition=xyz(camera.position),elapsedMs=ms)
                if cfg['phase'] in ['quality','validation']:row['image']=capture(f'run-{index:02d}-frame-{frame:03d}')
                rows.append(row)
            save('progress.json',dict(trajectory=index,frame=frame))
        trajectories.append(dict(seed=seed,frames=rows,perFrameMs=times));save('trajectories.json',trajectories)
    if cfg['phase']=='timing':save('timing.json',dict(samplesMs=times[4:],profilerEnabled=False,deviceFenced=True,captureEnabled=False))
    if cfg['phase']=='profile':
        device.wait();profile=m.profiler.end_capture();save('profile.json',profile)
        assert profile['frame_count']==32,profile['frame_count']
save('completion.json',dict(complete=True));print('SINGLE_VIEW_TS3_DONE',cfg['method'],cfg['phase'],flush=True);exit()

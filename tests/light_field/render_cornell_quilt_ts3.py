"""D:-allocated Cornell quilt TS3A3/TS3 worker. No files outside configured run."""
import ctypes,json,os,time,subprocess
from ctypes import wintypes
from pathlib import Path
from falcor import *
out=Path(os.environ['LF_EQUAL_TIME_OUTPUT']).resolve();cfg=json.loads(Path(os.environ['LF_EQUAL_TIME_SETTINGS']).read_text())
def save(n,v):(out/n).write_text(json.dumps(v,indent=2,default=str))
reference=cfg['phase']=='reference'
g=RenderGraph('CoffeeQuiltTSA3');p=createPass('PathTracer',cfg['options']);g.addPass(p,'PT');output='PT.color'
if reference:
 acc=createPass('AccumulatePass',dict(enabled=True,precisionMode='Double',autoReset=False,maxFrameCount=0));g.addPass(acc,'Accum');g.addEdge(output,'Accum.input');output='Accum.output'
g.markOutput(output);m.addGraph(g);os.environ['LF_VERIFIED_EMISSION_ONLY']='1';m.loadScene(cfg['scene'])
audit=[]
for i in range(m.scene.stats['materialCount']):
 mat=m.scene.get_material(i);name=mat.name;kind=str(mat.type)
 assert ('Standard' if name=='Light' else 'PBRTDiffuse') in kind
 assert mat.emissive==(name=='Light')
 if name=='Light':assert [mat.emissiveColor.x,mat.emissiveColor.y,mat.emissiveColor.z]==[17,12,4] and mat.emissiveFactor==5
 audit.append(dict(name=name,type=kind,emissive=mat.emissive))
save('material-audit.json',audit)
m.resizeFrameBuffer(*cfg['dimensions']);m.clock.pause();m.ui=False;m.profiler.enabled=False
cam=m.scene.camera
def xyz(v):return [v.x,v.y,v.z]
state={k:xyz(getattr(cam,k)) for k in ['position','target','up']};state.update({k:getattr(cam,k) for k in ['aspectRatio','focalLength','frameHeight','focalDistance','apertureRadius']})
# Copy pybind vectors; avoid aliasing the camera state.
pos=float3(*state['position']);target=float3(*state['target'])
f=[target.x-pos.x,target.y-pos.y,target.z-pos.z];u=state['up'];right=[f[1]*u[2]-f[2]*u[1],f[2]*u[0]-f[0]*u[2],f[0]*u[1]-f[1]*u[0]];length=sum(x*x for x in right)**.5;right=[1.,0.,0.] # Exact original Cornell motion protocol: world X.
def pose(mm):
 delta=float3(*[x*mm*.001 for x in right]);cam.position=pos+delta;cam.target=target+delta
def offset(frame):return min(90,max(0,frame-29))
def seed_at(seed,frame):return (seed+15485863*frame)%4294967296
save('configuration.json',dict(options=cfg['options'],dimensions=cfg['dimensions'],camera=state,right=right,scene=cfg['scene'],profilerEnabled=False))
for i in range(3):p.fixedSeed=900000+i;m.renderFrame()
dev=g.get_output(output).device;dev.wait();save('effective-properties.json',dict(p.properties));save('device.json',dict(adapter=dev.info.adapter_name,api=dev.info.api_name));m.frameCapture.outputDir=str(out)
def estimate(seed,mm):
 start=time.perf_counter();pose(mm);p.fixedSeed=seed;m.renderFrame();dev.wait();return 1000*(time.perf_counter()-start)
def capture(label):
 m.frameCapture.baseFilename=label;m.frameCapture.capture();dev.wait()
 create=ctypes.windll.kernel32.CreateFileW;create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE];create.restype=wintypes.HANDLE
 close=ctypes.windll.kernel32.CloseHandle;close.argtypes=[wintypes.HANDLE]
 deadline=time.monotonic()+120
 while time.monotonic()<deadline:
  paths=list(out.glob(label+'.'+output+'.*.exr'))
  if len(paths)==1 and paths[0].stat().st_size:
   handle=create(str(paths[0]),0x80000000,0,None,3,0,None)
   if handle!=ctypes.c_void_p(-1).value:close(handle);return paths[0].name
  time.sleep(.03)
 raise RuntimeError('Capture timeout')
if cfg['phase'] in ['reference','emission']:
 mm=cfg['poseMM'];estimate(880000001,mm)
 if reference:acc.reset()
 for j,seed in enumerate(cfg['seeds']):
  estimate(seed,mm)
  if (j+1)%16==0:save('progress.json',dict(frames=j+1,total=len(cfg['seeds'])))
 save('reference.json',dict(image=capture('reference'),spp=len(cfg['seeds'])*cfg['options']['samplesPerPixel'],poseMM=mm,camera=xyz(cam.position)))
else:
 for i in range(24):estimate(700000+i*7919,1+i%24)
 scorer=None
 if cfg.get('streamScore'):
  scorelog=(out/'scorer.log').open('w');scorer=subprocess.Popen([cfg['python'],cfg['controller'],'--out',cfg['campaign'],'--phase','serve'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=scorelog,text=True)
 runs=[]
 for index,seed in enumerate(cfg['seeds']):
  pose(0);p.reset();rows=[];times=[]
  frames=list(range(150)) if cfg['phase']!='validation' else [0,1,29,30,31,45,119,120,149]
  for frame in frames:
   elapsed=estimate(seed_at(seed,frame),offset(frame));times.append(elapsed)
   if cfg['phase']=='timing':continue
   if frame not in cfg['checkpoints'] and cfg['phase']!='validation':continue
   row=dict(seed=seed,frame=frame,poseMM=offset(frame),elapsedMs=elapsed,camera=xyz(cam.position))
   if cfg['phase'] in ['validation','diagnostics'] and cfg['arm'] in ['TS3A3','TS3']:row['statistics']=p.readLightFieldStatistics()
   if cfg['phase']=='diagnostics' and frame in [29,45,90,119,149]:
    path=out/f'neighbors-{frame:03d}.u32';row['neighbors']=p.writeLightFieldNeighborSelections(str(path))
    # These are newly generated scratch sidecars, not existing evidence.
    for suffix in ['.reservoirs.bin','.primary-emission.f32']:
     f=Path(str(path)+suffix).resolve();assert f.parent==out
     if f.exists():f.unlink()
   if cfg['phase'] in ['quality','validation']:
    row['image']=capture(f'run-{index:02d}-frame-{frame:03d}')
    if scorer:
     request=dict(path=str(out/row['image']),arm=cfg['arm'],seed=seed,frame=frame,poseMM=offset(frame));scorer.stdin.write(json.dumps(request)+'\n');scorer.stdin.flush();reply=json.loads(scorer.stdout.readline());assert reply['ok'],reply;row['score']=reply['score']
     row['retained']=seed==cfg['firstSeed'] or frame in cfg['primary']
     if not row['retained']:
      f=(out/row['image']).resolve();assert f.parent==out and f.suffix=='.exr';f.unlink()
   rows.append(row);save('trajectory-current.json',dict(seed=seed,completedFrame=frame,frames=rows))
  runs.append(dict(seed=seed,frames=rows,perFrameMs=times));save('trajectories.json',runs)
 if scorer:scorer.stdin.close();assert scorer.wait()==0;scorelog.close()
 if cfg['phase']=='timing':save('timing.json',dict(samplesMs=times,captureEnabled=False,statisticsReadback=False,profilerEnabled=False))
save('completion.json',dict(complete=True));print('COFFEE_QUILT_DONE',cfg['phase'],flush=True);exit()

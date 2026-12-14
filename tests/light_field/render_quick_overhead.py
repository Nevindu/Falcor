import os,json,time
from pathlib import Path
from falcor import *
J=Path(os.environ['QUICK_JOB']);c=json.loads((J/'settings.json').read_text())
def save(n,x):(J/n).write_text(json.dumps(x,indent=2,default=str))
g=RenderGraph('QuickOverhead');pt=createPass('PathTracer',c['options']);g.addPass(pt,'PathTracer')
sv=c['arm'].startswith('SV')
if sv:
 v=createPass('VBufferRT',dict(samplePattern='Center',sampleCount=1,useAlphaTest=True));g.addPass(v,'VBufferRT')
 for k in ['vbuffer','viewW','mvec']:g.addEdge('VBufferRT.'+k,'PathTracer.'+k)
g.markOutput('PathTracer.color');m.addGraph(g);os.environ['LF_VERIFIED_EMISSION_ONLY']='1';m.loadScene(c['scene']);m.resizeFrameBuffer(*c['dimensions']);m.clock.pause();m.ui=False;m.profiler.enabled=False
cam=m.scene.camera
for k,v in c['camera'].items():setattr(cam,k,float3(*v) if isinstance(v,list) else v)
def pose(p):
 for k in ['position','target','up']:setattr(cam,k,float3(*p[k]))
for i in range(3):m.renderFrame()
d=g.get_output('PathTracer.color').device;d.wait()
assert abs(cam.aspectRatio-.5625)<1e-7
save('effective-properties.json',dict(pt.properties));save('device.json',dict(adapter=d.info.adapter_name));save('camera.json',c['camera'])
def frame(p,seed):
 pose(p);pt.fixedSeed=int(seed)&0xffffffff;t=time.perf_counter();m.renderFrame();d.wait();return (time.perf_counter()-t)*1000
def sequence(condition,profile):
 poses=c['poses'] if condition=='moving' else [c['poses'][0]]*64
 t=time.perf_counter();i=0
 while time.perf_counter()-t<2 or i<8:frame(poses[0],1700000+7919*i);i+=1
 m.profiler.enabled=profile
 if not sv and bool(pt.properties['lightFieldOptions']['profileReuseStages']) != profile:pt.set_properties(dict(lightFieldOptions=dict(c['options']['lightFieldOptions'],profileReuseStages=profile)))
 # Prime event lanes before history reset. Capture all frames with one drain frame.
 if profile:frame(poses[0],780000)
 pose(poses[0]);pt.reset();times=[]
 if sv:pt.set_properties(dict(useReSTIRPT=True))
 # Capture starts after history warmup.
 for fi,p in enumerate(poses):
  if profile and fi==16:m.profiler.start_capture(41)
  times.append(frame(p,c['seed']+15485863*fi))
  if profile and fi==56:
   data=m.profiler.end_capture();save(condition+'-profile.json',data);assert data['frame_count']==40,data['frame_count']
   m.profiler.enabled=False
 if profile:
  pass
  # Saved after drain frame 56.
  m.profiler.enabled=False
 save(condition+('-profile-wall.json' if profile else '-timing.json'),dict(ms=times,measuredFrames=list(range(16,56)),profile=profile))
if not c.get('profileOnly',False):
 for cond in (['moving','static'] if c['repeat']==1 else ['static','moving']):sequence(cond,False)
if c['repeat']==0:
 for cond in ['static','moving']:sequence(cond,True)
save('completion.json',dict(complete=True));exit()




"""Profiler and matching wall-clock worker; no estimator or renderer modifications."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from falcor import *

root=Path(os.environ['LF_BREAKDOWN_RUN']);job=Path(os.environ['LF_BREAKDOWN_JOB'])
cfg=json.loads((job/'settings.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
sys.path.insert(0,manifest['numpyPath'])
import numpy as np

def save(name,value): (job/name).write_text(json.dumps(value,indent=2,default=str))

try:
    graph=RenderGraph('FastSpatialAngularBreakdown')
    renderer=createPass('PathTracer',cfg['options']);graph.addPass(renderer,'PathTracer');graph.markOutput('PathTracer.color');m.addGraph(graph)
    os.environ['LF_VERIFIED_EMISSION_ONLY']='1';m.loadScene(cfg['scene']);m.resizeFrameBuffer(*cfg['dimensions'])
    m.clock.pause();m.ui=False;m.profiler.enabled=False
    camera=m.scene.camera
    materials=[]
    for i in range(m.scene.stats['materialCount']):
        mat=m.scene.get_material(i)
        assert ('Standard' if mat.name=='Light' else 'PBRTDiffuse') in str(mat.type)
        materials.append(dict(name=mat.name,type=str(mat.type),emissive=mat.emissive))
    save('material-audit.json',materials)
    def pose(p):
        for key in ('position','target','up'):setattr(camera,key,float3(*p[key]))
    def state():
        result={k:[getattr(camera,k).x,getattr(camera,k).y,getattr(camera,k).z] for k in ('position','target','up')}
        result.update({k:getattr(camera,k) for k in ('aspectRatio','focalLength','frameHeight','focalDistance','apertureRadius')})
        return result
    pose(cfg['poses'][0]);save('camera.json',state())
    for i in range(3):renderer.fixedSeed=900000+i;m.renderFrame()
    device=graph.get_output('PathTracer.color').device;device.wait()
    props=dict(renderer.properties);save('effective-properties.json',props)
    lf=props['lightFieldOptions']
    assert lf['rounds']==2 and lf['epiDirectSpatialRounds']==1 and lf['epiNeighbors']==lf['spatialNeighbors']==3
    assert lf['interlacedViewMode']=='DiscreteNominal' and lf['filter']=='Point' and not lf['repurposing']
    assert lf['temporalLookup']==('ReducedLattice' if cfg['target']=='OwningChannel' else 'Exhaustive')
    assert lf['temporalLatticeMetric']=='SpatialAngular'
    assert props['reSTIRPathTracingOptions']['useTemporalResampling']==cfg['temporal']
    assert lf['interlacedReuseTarget']==cfg['target']
    save('device.json',dict(adapter=device.info.adapter_name,api='D3D12'))

    def frame(fi,seed):
        pose(cfg['poses'][fi]);renderer.fixedSeed=int(seed)&0xffffffff
        start=time.perf_counter();m.renderFrame();device.wait();return (time.perf_counter()-start)*1000
    start=time.perf_counter();i=0
    while time.perf_counter()-start<2 or i<8:
        frame(i%64,1700000+7919*i);i+=1
    pose(cfg['poses'][0]);renderer.reset()
    profiling=cfg['phase']=='profile'
    capture_start=cfg.get('profileStart',16);capture_end=cfg.get('profileEnd',56)
    if profiling:m.profiler.enabled=True
    times=[];captures=[];checks=[]
    for fi in range(64):
        # Capture both motion boundaries. The frozen runtime has additional GPU
        # readback latency beyond the source-level one-frame assumption; align
        # records from the observed static/moving/static lookup signature.
        if profiling and fi==capture_start:m.profiler.start_capture(capture_end-capture_start+1)
        times.append(frame(fi,27182819+15485863*fi))
        if profiling and fi==capture_end:
            profile=m.profiler.end_capture();assert profile['frame_count']==capture_end-capture_start
            save('profile.json',profile);m.profiler.enabled=False
        if profiling and fi in (24,36,48,55,63):
            st=renderer.readLightFieldStatistics()
            assert (st['temporalDispatchesThisFrame']>0)==cfg['temporal']
            assert st['reuseCandidateSlots']==3
            checks.append(dict(frame=fi,camera=state(),statistics=st))
            if cfg['temporal']:
                im=np.ascontiguousarray(graph.get_output('PathTracer.color').to_numpy()[...,:3],dtype=np.float32)
                assert im.shape==(2560,1440,3) and np.isfinite(im).all()
                p=job/f'frame-{fi}.npy';np.save(p,im)
                captures.append(dict(frame=fi,image=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        save('progress.json',dict(frame=fi,frames=64))
    save('timing.json',dict(samplesMs=times[16:56],perFrameMs=times,frameIndices=list(range(16,56)),
        profilerEnabled=profiling,profilingSplit=cfg.get('split',False),
        metric='CPU wall renderFrame + device.wait; excludes pose/seed assignment, captures, statistics and disk IO',
        preconditioningSeconds=2,stationaryWarmupFrames=16))
    if profiling:
        save('captures.json',captures);save('diagnostics.json',checks)
        save('profile-protocol.json',dict(captureStartBeforeFrame=capture_start,captureEndAfterFrame=capture_end,
            rawRecords=capture_end-capture_start,requestedMovingFrames=list(range(16,56)),
            alignment='Determine GPU timestamp latency from static/moving/static boundaries in the split address-lookup event; retain raw records and trim all profiles consistently'))
    save('completion.json',dict(complete=True,phase=cfg['phase'],arm=cfg['arm'],
        completedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print('BREAKDOWN_COMPLETE',cfg['phase'],cfg['arm'],flush=True)
except Exception as exc:
    save('failure.json',dict(error=repr(exc)));raise
exit()

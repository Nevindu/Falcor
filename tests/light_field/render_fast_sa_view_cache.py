"""Frozen Cornell cache A/B worker with a separate private GPU neighbor oracle."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from falcor import *

root=Path(os.environ['LF_POINT_RUN']);job=Path(os.environ['LF_POINT_JOB'])
cfg=json.loads((job/'settings.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
sys.path.insert(0,manifest['numpyPath'])
import numpy as np
def save(name,obj):(job/name).write_text(json.dumps(obj,indent=2,default=str))

try:
    graph=RenderGraph('FastSpatialAngularViewCache')
    renderer=createPass('PathTracer',cfg['options']);graph.addPass(renderer,'PathTracer');graph.markOutput('PathTracer.color');m.addGraph(graph)
    os.environ['LF_VERIFIED_EMISSION_ONLY']='1';m.loadScene(cfg['scene']);m.resizeFrameBuffer(*cfg['dimensions'])
    m.clock.pause();m.ui=False;m.profiler.enabled=False;camera=m.scene.camera
    materials=[]
    for i in range(m.scene.stats['materialCount']):
        mat=m.scene.get_material(i)
        assert ('Standard' if mat.name=='Light' else 'PBRTDiffuse') in str(mat.type)
        assert mat.emissive==(mat.name=='Light')
        materials.append(dict(name=mat.name,type=str(mat.type),emissive=mat.emissive))
    save('material-audit.json',materials)
    def pose(p):
        for k in ('position','target','up'):setattr(camera,k,float3(*p[k]))
    pose(cfg['poses'][0])
    for i in range(3):renderer.fixedSeed=900000+i;m.renderFrame()
    device=graph.get_output('PathTracer.color').device;device.wait()
    save('device.json',dict(adapter=device.info.adapter_name,api='D3D12'))
    props=dict(renderer.properties);save('effective-properties.json',props);lf=props['lightFieldOptions']
    assert lf['rounds']==2 and lf['epiDirectSpatialRounds']==1 and lf['epiNeighbors']==lf['spatialNeighbors']==3
    assert lf['interlacedViewMode']=='DiscreteNominal' and lf['interlacedReuseTarget']=='OwningChannel'
    assert lf['filter']=='Point' and not lf['repurposing'] and lf['temporalCameraMotion']=='General'
    assert lf['temporalLookup']=='ReducedLattice' and lf['temporalLatticeMetric']=='SpatialAngular'
    assert props['reSTIRPathTracingOptions']['useTemporalResampling']
    def frame(fi,seed):
        pose(cfg['poses'][fi]);renderer.fixedSeed=int(seed)&0xffffffff
        start=time.perf_counter();m.renderFrame();device.wait();return (time.perf_counter()-start)*1000
    start=time.perf_counter();i=0
    while time.perf_counter()-start<2 or i<8:frame(i%64,1700000+7919*i);i+=1
    profiling=cfg['phase']=='profile';capture=cfg['phase'] in ('profile','validation')
    if profiling:assert len(cfg['seeds'])==1;m.profiler.enabled=True
    cache_state=renderer.readLightFieldStatistics()
    save('cache-state.json',cache_state)
    assert cache_state['temporalViewCacheEnabled']==cfg['options']['lightFieldOptions']['cacheTemporalViews'],cache_state
    assert cache_state['temporalViewCacheValid']==cache_state['temporalViewCacheEnabled'],cache_state
    assert cache_state['temporalViewCacheBytes']==(1440*2560*3*4 if cache_state['temporalViewCacheEnabled'] else 0),cache_state
    save('cache-state.json',cache_state)
    trajectories=[];diagnostics=[];oracle_records=[]
    for si,seed in enumerate(cfg['seeds']):
        pose(cfg['poses'][0]);renderer.reset();times=[];images=[]
        for fi in range(64):
            if profiling and fi==16:m.profiler.start_capture(45)
            times.append(frame(fi,seed+15485863*fi))
            if cfg.get('oracle',False):
                st=renderer.readLightFieldStatistics()
                row=dict(seed=seed,frame=fi,**{k:st[k] for k in ('cacheOracleTargets','cacheOracleQueries','cacheOracleIdMismatches','cacheOracleScoreMismatches','cacheOracleViewMismatches')})
                assert row['cacheOracleTargets']==(1440*2560*3 if fi>0 else 0),row
                if fi>0:assert row['cacheOracleQueries']>0,row
                assert not any(row[k] for k in ('cacheOracleIdMismatches','cacheOracleScoreMismatches','cacheOracleViewMismatches')),row
                oracle_records.append(row);save('neighbor-oracle.json',oracle_records)

            if profiling and fi==60:
                profile=m.profiler.end_capture();assert profile['frame_count']==44
                save('profile.json',profile);m.profiler.enabled=False
            if capture and fi in (24,36,48,55,63):
                st=renderer.readLightFieldStatistics()
                assert st['temporalDispatchesThisFrame']>0 and st['firstSpatialRoundUsesTemporalSources']
                assert st['reuseCandidateSlots']==3
                diagnostics.append(dict(seed=seed,frame=fi,statistics=st))
                rgb=np.ascontiguousarray(graph.get_output('PathTracer.color').to_numpy()[...,:3],dtype=np.float32)
                assert rgb.shape==(2560,1440,3) and np.isfinite(rgb).all()
                p=job/f'seed-{si:02d}-frame-{fi:03d}.npy';np.save(p,rgb)
                images.append(dict(frame=fi,image=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            save('progress.json',dict(seed=si,seeds=len(cfg['seeds']),frame=fi))
        trajectories.append(dict(seed=seed,perFrameMs=times,frames=images))
        save('trajectories.json',trajectories)
    save('diagnostics.json',diagnostics)
    save('timing.json',dict(samplesMs=trajectories[0]['perFrameMs'][16:56],frameIndices=list(range(16,56)),
        profilerEnabled=profiling,captureEnabled=capture,metric='CPU wall renderFrame + device.wait; pose/seed/IO/readback excluded'))
    save('completion.json',dict(complete=True,phase=cfg['phase'],variant=cfg['variant'],seeds=cfg['seeds']))
    print('VIEW_CACHE_COMPLETE',cfg['phase'],cfg['variant'],flush=True)
except Exception as exc:save('failure.json',dict(error=repr(exc)));raise
exit()

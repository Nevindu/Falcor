"""Mogwai worker. Invoked only by an explicitly executed sweep phase."""
import os
import sys
import time
import json
import hashlib
from pathlib import Path

out = Path(os.environ['LF_BAND_SWEEP_OUT']).resolve()
manifest = json.loads((out/'manifest.json').read_text())
sys.path.insert(0, str(out))
sys.path.insert(0, manifest['numpyPath'])
import numpy as np
import nominal_band_sweep as sweep
from falcor import *

batch = sweep.read(os.environ['LF_BAND_SWEEP_BATCH'])
assert batch['manifestID'] == sweep.identity(manifest)
config = sweep.read(out/'config.json'); plan = sweep.read(out/'plan.json')
sweep.check_config(config)
store = sweep.Store(out/'results.sqlite',batch['manifestID'])
jobs = [j for j in batch['jobs'] if store.get(j['id']) is None]
assert jobs, 'No pending jobs'
assert len({sweep.Band(**j['band']).variant for j in jobs}) == 1
reference = np.load(manifest['reference']['path'], mmap_mode='r')
assert reference.shape == (2560,1440,3)

diagnostic = batch['phase'] in ('validate','diagnostic')
first = sweep.Band(**jobs[0]['band'])
options = sweep.options_for(config,first)
if diagnostic:
    options['lightFieldOptions']['neighborDiagnosticSamples'] = 4096
graph = RenderGraph('NominalBandSweep')
renderer = createPass('PathTracer',options)
graph.addPass(renderer,'PathTracer');graph.markOutput('PathTracer.color');m.addGraph(graph)
os.environ['LF_VERIFIED_EMISSION_ONLY']='1'
m.loadScene(config['scene']);m.resizeFrameBuffer(*config['dimensions'])
m.clock.pause();m.ui=False;m.profiler.enabled=False
camera=m.scene.camera
camera_state={k:[getattr(camera,k).x,getattr(camera,k).y,getattr(camera,k).z] for k in ('position','target','up')}
camera_state.update({k:getattr(camera,k) for k in ('aspectRatio','focalLength','frameHeight','focalDistance','apertureRadius')})
assert camera_state == manifest['camera'], ('Camera changed',camera_state)
materials=[]
for index in range(m.scene.stats['materialCount']):
    mat=m.scene.get_material(index)
    assert ('Standard' if mat.name=='Light' else 'PBRTDiffuse') in str(mat.type)
    assert mat.emissive == (mat.name=='Light')
    materials.append(dict(name=mat.name,type=str(mat.type),emissive=mat.emissive))
assert sum('Standard' in x['type'] for x in materials)==1
for i in range(3):
    renderer.fixedSeed=900000+i;m.renderFrame()
device=graph.get_output('PathTracer.color').device;device.wait()


def frame(seed):
    renderer.fixedSeed=int(seed)
    start=time.perf_counter()
    m.renderFrame();device.wait()
    return 1000*(time.perf_counter()-start)


def image():
    a=np.asarray(graph.get_output('PathTracer.color').to_numpy())
    assert a.shape[:2]==(2560,1440) and a.shape[2]>=3 and a.dtype==np.float32
    return a


def selected():
    meta=renderer.readLightFieldNeighborSelections()
    ids=np.asarray(meta['selectedIDs'],dtype='<u4').reshape(meta['rounds'],meta['sampleCount'],meta['slots'])
    counts=np.count_nonzero(ids!=0xffffffff,axis=2)
    summaries=[dict(meanAccepted=float(x.mean()),fractionFull=float(np.mean(x==meta['slots'])),
                    fractionEmpty=float(np.mean(x==0))) for x in counts]
    return dict(sha256=hashlib.sha256(ids.tobytes()).hexdigest(),rounds=summaries,
        sampleCount=meta['sampleCount'],sampleStride=meta['sampleStride'],slots=meta['slots'])


def check_effective(band):
    lf=dict(renderer.properties)['lightFieldOptions']
    assert lf['epiDirectViewRadius']==band.views and lf['epiRowRadius']==band.rows
    assert np.float32(lf['epiDirectResidualRadius'])==np.float32(band.residual)
    assert lf['epiDirectNominalRowMaskTile']==band.mask
    assert not dict(renderer.properties)['reSTIRPathTracingOptions']['useTemporalResampling']


def precondition():
    start=time.perf_counter();i=0
    while time.perf_counter()-start<plan['preconditioningSeconds']:
        frame(1700000+7919*i);i+=1


try:
    for job in jobs:
        sweep.check_space(out,**sweep.space_args(plan))
        band=sweep.Band(**job['band']);phase=job['phase']
        # Force a real change before parity validation, even for the first item in a batch.
        if phase=='validate':
            alternate=(0,0,1.) if band.variant.endswith('small') or band.mask else (8,2,1.)
            renderer.setNominalEPIBand(*alternate);frame(713)
        renderer.setNominalEPIBand(band.views,band.rows,band.residual)
        check_effective(band)
        row=dict(job,manifestID=batch['manifestID'],processID=os.getpid(),
            adapter=device.info.adapter_name,profilerEnabled=False,method='SSA, no accumulation')
        if phase=='validate':
            frame(job['seed']);hot=sweep.score(image(),reference);hot_ids=selected()
            fresh=sweep.options_for(config,band)['lightFieldOptions'];fresh['neighborDiagnosticSamples']=4096
            renderer.set_properties(dict(lightFieldOptions=fresh))
            for i in range(3):frame(900000+i)
            frame(job['seed']);cold=sweep.score(image(),reference);cold_ids=selected()
            assert hot['rgbSHA256']==cold['rgbSHA256'], ('Hot/fresh images differ',band.id)
            assert hot_ids==cold_ids, ('Hot/fresh sampled IDs differ',band.id)
            # This also checks direct readback orientation/channels against saved EXR data.
            control=manifest.get('readbackControls',{}).get(band.id)
            if control:
                assert hot['rgbSHA256']==control['rgbSHA256'], ('Saved-image/readback mismatch',band.id)
                for k in sweep.METRICS: assert abs(hot[k]-control['metrics'][k])<1e-11
            # Return to uninstrumented quality. Instrumentation must not change the image.
            clean=sweep.options_for(config,band)['lightFieldOptions']
            renderer.set_properties(dict(lightFieldOptions=clean))
            for i in range(3):frame(900000+i)
            frame(job['seed']);plain=sweep.score(image(),reference)
            assert plain['rgbSHA256']==hot['rgbSHA256'], 'Diagnostics changed image'
            # Restore sampled diagnostics for the next validation job.
            renderer.set_properties(dict(lightFieldOptions=fresh))
            for i in range(3):frame(900000+i)
            row.update(passed=True,metrics=hot,selected=hot_ids,savedImageChecked=bool(control),
                hotFreshImageBitwise=True,hotFreshSampledIDsBitwise=True,diagnosticParity=True)
        elif phase.endswith('-quality') or phase in ('diagnostic','capture'):
            # Discard the first frame following an option change before scoring.
            frame(900001);frame(job['seed'])
            start=time.perf_counter();row['metrics']=sweep.score(image(),reference)
            row['readbackAndScoreMs']=1000*(time.perf_counter()-start)
            if phase=='diagnostic':row['selected']=selected()
            if phase in ('diagnostic','capture'):
                original=store.get(f"confirm-quality|{band.id}|{job['seed']}")
                if not original:raise RuntimeError('Confirm this band/seed before diagnostics or image retention')
                assert original['metrics']['rgbSHA256']==row['metrics']['rgbSHA256'], 'Diagnostic/capture image changed'
            if phase=='capture':
                folder=out/'images';folder.mkdir(exist_ok=True)
                path=folder/f"{band.id}-s{job['seed']}.npy"
                tmp=path.with_suffix('.npy.tmp')
                sweep.check_space(out,minimum_free=plan['freeReserveBytes']+48*2**20,
                    maximum_run=plan['allocationLimitBytes']-48*2**20)
                with tmp.open('wb') as f:np.save(f,np.ascontiguousarray(image()[...,:3],dtype='<f4'))
                tmp.replace(path)
                row['image']=str(path.relative_to(out));row['fileSHA256']=sweep.digest(path)
        elif phase.endswith('-timing'):
            assert not diagnostic and not m.profiler.enabled
            precondition()
            for i in range(job['warmup']):frame(700000+1000003*i)
            row['samplesMs']=[frame(700000+1000003*(i+job['warmup'])) for i in range(job['trials'])]
            row.update(warmup=job['warmup'],trials=job['trials'],readbackTimed=False,
                setupTimed=False,fenced=True,seedAssignmentTimed=False)
        elif phase=='profile':
            # Profile instrumentation is a distinct pass configuration and separate from wall timing.
            prof=sweep.options_for(config,band)['lightFieldOptions'];prof['profileReuseStages']=True
            renderer.set_properties(dict(lightFieldOptions=prof))
            for i in range(3):frame(900000+i)
            precondition();m.profiler.enabled=True
            for i in range(24):frame(1700000+7919*i)
            m.profiler.start_capture(33)
            for i in range(33):frame(700000+1000003*i)
            row['profile']=m.profiler.end_capture();row['profilerEnabled']=True;m.profiler.enabled=False
        else:raise ValueError(phase)
        row['finishedUTC']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        store.put(job['id'],row)
        sweep.write(out/'progress.json',dict(lastCompleted=job['id'],processID=os.getpid(),utc=row['finishedUTC']))
        print('COMPLETED',job['id'],flush=True)
    store.close()
except Exception as exc:
    sweep.write(out/'worker-failure.json',dict(error=repr(exc),job=job['id'] if 'job' in globals() else None))
    raise
exit()

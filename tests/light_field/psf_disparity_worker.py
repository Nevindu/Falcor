"""Frozen Falcor worker. Launched only by the sweep's explicit render command."""
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from falcor import *

job = Path(os.environ['LF_PSF_SWEEP_JOB']).resolve()
attempt = Path(os.environ['LF_PSF_SWEEP_ATTEMPT']).resolve()
run_root = Path(os.environ['LF_PSF_SWEEP_ROOT']).resolve()
registration = json.loads((run_root/'benchmark-registration.json').read_text())
if (Path(registration['path']).resolve() != run_root or registration['project'] != 'falcor9'
        or not job.is_relative_to(run_root/'jobs') or attempt.parent != job):
    raise RuntimeError('PSF jobs and captures must remain in the explicitly allocated run')
cfg = json.loads((job/'plan.json').read_text())


def save(name, value):
    (attempt/name).write_text(json.dumps(value,indent=2,default=str),encoding='utf8')


def subset(actual, expected, prefix=''):
    for key, value in expected.items():
        got = actual.get(key)
        if isinstance(value, dict):
            subset(got or {},value,prefix+key+'.')
        elif isinstance(value, (float, list)):
            if got is None or not np.allclose(got,value,rtol=1e-6,atol=1e-7):
                raise RuntimeError(f'Unexpected effective property {prefix+key}: {got} != {value}')
        elif got != value:
            raise RuntimeError(f'Unexpected effective property {prefix+key}: {got} != {value}')


graph = RenderGraph('PSFDisparitySweep')
graph.addPass(createPass('PathTracer',cfg['options']),'PathTracer')
graph.addPass(createPass('AccumulatePass',dict(enabled=True,precisionMode='Double',
    autoReset=False,maxFrameCount=0)),'Accumulate')
graph.addEdge('PathTracer.color','Accumulate.input')
graph.markOutput('Accumulate.output')
m.addGraph(graph)
m.resizeFrameBuffer(*cfg['dimensions'])
m.loadScene(cfg['scene'])
m.clock.pause()
m.ui = False
m.profiler.enabled = False
renderer, accumulator = graph.getPass('PathTracer'), graph.getPass('Accumulate')
camera = m.scene.camera
if camera.apertureRadius != 0 or m.scene.stats['materialCount'] != 1:
    raise RuntimeError('Unexpected source scene or camera aperture')
material = m.scene.get_material(0)
if material.name != 'PSFEmitter' or not material.emissive:
    raise RuntimeError('The camera-visible emitter is missing')
effective = dict(renderer.properties)
subset(effective,cfg['options'])
save('effective-properties.json',effective)
save('configuration.json',dict(scene=cfg['scene'],sceneStats=dict(m.scene.stats),
    sourceSettings=cfg['sourceSettings'],camera={k:getattr(camera,k) for k in
    ['focalLength','frameHeight','aspectRatio','focalDistance','apertureRadius']},
    accumulation='Double',primaryEmissionIncluded=True))
renderer.fixedSeed = cfg['warmupSeed']
m.renderFrame()
texture = graph.get_output('Accumulate.output')
device = texture.device
device.wait()
if [texture.width,texture.height] != cfg['dimensions']:
    raise RuntimeError('Unexpected output dimensions')
save('device.json',dict(adapter=device.info.adapter_name,api=device.info.api_name))
accumulator.reset()
times = []
for i, seed in enumerate(cfg['seeds']):
    renderer.fixedSeed = seed
    start = time.perf_counter()
    m.renderFrame()
    device.wait()
    times.append((time.perf_counter()-start)*1000)
    if (i+1)%8 == 0 or i+1 == len(cfg['seeds']):
        save('progress.json',dict(completedFrames=i+1,totalFrames=len(cfg['seeds']),
             completedSPP=(i+1)*cfg['sppPerFrame']))
        print(f'PSF_FRAMES {i+1}/{len(cfg["seeds"])}',flush=True)
# Readback and compression are outside the timed render loop. The canonical
# artifact preserves linear FP32 values without needing an external EXR codec.
rgb = np.ascontiguousarray(graph.get_output('Accumulate.output').to_numpy()[...,:3],dtype=np.float32)
if rgb.shape != (cfg['dimensions'][1],cfg['dimensions'][0],3) or not np.isfinite(rgb).all():
    raise RuntimeError('Invalid framebuffer readback')
if not np.all((rgb == 0) | (rgb == 1)):
    raise RuntimeError('Point-filtered unit-emission scene is expected to be binary')
np.savez_compressed(attempt/'linear.npz',rgb=rgb)
with np.load(attempt/'linear.npz',allow_pickle=False) as saved:
    if not np.array_equal(saved['rgb'],rgb):
        raise RuntimeError('Linear capture did not round-trip')
save('worker-completion.json',dict(complete=True,image='linear.npz',
    imageSHA256=hashlib.sha256((attempt/'linear.npz').read_bytes()).hexdigest(),
    jobPlanSHA256=hashlib.sha256((job/'plan.json').read_bytes()).hexdigest(),
    spp=cfg['sppPerFrame']*len(cfg['seeds']),frames=len(cfg['seeds']),seeds=cfg['seeds'],
    frameMs=times,renderSeconds=sum(times)/1000,
    timing='Fenced frames; excludes setup, warmup, compilation, readback, compression and report generation.',
    sourceDiameterMeters=cfg['sourceSettings']['emitterDiameterMeters'],
    qualification='Finite emitter at the recorded per-case diameter, with Point primary sampling; no optical display model.'))
print('PSF_SWEEP_WORKER_COMPLETE',flush=True)
exit()

"""Frozen Mogwai worker for the authorized Cornell general-motion comparison."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from falcor import *

root = Path(os.environ['LF_PROFILE_CAMPAIGN'])
job = Path(os.environ['LF_PROFILE_JOB'])
cfg = json.loads((job / 'settings.json').read_text())
manifest = json.loads((root / 'manifest.json').read_text())
sys.path.insert(0, manifest['numpyPath'])
import numpy as np


def save(name, value):
    (job / name).write_text(json.dumps(value, indent=2, default=str))


try:
    reference = cfg['phase'] == 'reference'
    graph = RenderGraph('CornellTemporalProfileTS3A3')
    renderer = createPass('PathTracer', cfg['options'])
    graph.addPass(renderer, 'PathTracer')
    output = 'PathTracer.color'
    if reference:
        acc = createPass('AccumulatePass', dict(enabled=True, precisionMode='Double', autoReset=False, maxFrameCount=0))
        graph.addPass(acc, 'Accumulate')
        graph.addEdge(output, 'Accumulate.input')
        output = 'Accumulate.output'
    graph.markOutput(output)
    m.addGraph(graph)
    os.environ['LF_VERIFIED_EMISSION_ONLY'] = '1'
    m.loadScene(cfg['scene'])
    m.resizeFrameBuffer(*cfg['dimensions'])
    m.clock.pause()
    m.ui = False
    m.profiler.enabled = False
    camera = m.scene.camera
    materials = []
    for i in range(m.scene.stats['materialCount']):
        mat = m.scene.get_material(i)
        assert ('Standard' if mat.name == 'Light' else 'PBRTDiffuse') in str(mat.type)
        assert mat.emissive == (mat.name == 'Light')
        materials.append(dict(name=mat.name, type=str(mat.type), emissive=mat.emissive))
    save('material-audit.json', materials)

    def pose(p):
        for name in ('position', 'target', 'up'):
            setattr(camera, name, float3(*p[name]))

    def camera_state():
        s = {k: [getattr(camera,k).x, getattr(camera,k).y, getattr(camera,k).z] for k in ('position','target','up')}
        s.update({k: getattr(camera,k) for k in ('aspectRatio','focalLength','frameHeight','focalDistance','apertureRadius')})
        return s

    pose(cfg['poses'][0])
    save('initial-camera.json', camera_state())
    for i in range(3):
        renderer.fixedSeed = 900000 + i
        m.renderFrame()
    device = graph.get_output(output).device
    device.wait()
    save('device.json', dict(adapter=device.info.adapter_name, api='Direct3D 12'))
    properties = dict(renderer.properties)
    save('effective-properties.json', properties)
    lf = properties['lightFieldOptions']
    assert lf['interlacedViewMode'] == 'DiscreteNominal' and lf['filter'] == 'Point' and not lf['repurposing']
    assert lf['interlacedReuseTarget'] == 'OwningChannel'
    assert lf['temporalCameraMotion'] == 'General'
    if not reference:
        assert properties['samplesPerPixel'] == 1 and properties['useReSTIRPT']
        assert lf['rounds'] == 2 and lf['epiDirectSpatialRounds'] == 1
        assert lf['epiNeighbors'] == lf['spatialNeighbors'] == 3
        assert properties['reSTIRPathTracingOptions']['useTemporalResampling']
        assert properties['reSTIRPathTracingOptions']['shiftMapping'] == 'Hybrid'
        st = renderer.readLightFieldStatistics()
        assert st['reuseCandidateSlots'] == 3 and st['reuseTargetFunction'] == 'OwningChannel'
        save('initial-statistics.json', st)

    def frame(seed, p):
        pose(p)
        renderer.fixedSeed = int(seed) & 0xffffffff
        start = time.perf_counter()
        m.renderFrame()
        device.wait()
        return (time.perf_counter() - start) * 1000

    def capture(name):
        rgb = np.ascontiguousarray(graph.get_output(output).to_numpy()[..., :3], dtype=np.float32)
        assert rgb.shape == (cfg['dimensions'][1], cfg['dimensions'][0], 3)
        assert np.isfinite(rgb).all() and float(rgb.max()) > 0
        path = job / (name + '.npy')
        np.save(path, rgb)
        return dict(image=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    mean=float(rgb.mean()), maximum=float(rgb.max()), allFinite=True)

    if reference:
        p = cfg['poses'][cfg['referenceFrame']]
        frame(880000001, p)
        acc.reset()
        timings = []
        for i, seed in enumerate(cfg['seeds']):
            timings.append(frame(seed, p))
            save('progress.json', dict(frame=i+1, total=len(cfg['seeds'])))
        save('reference.json', dict(**capture('reference'), frames=len(timings),
             spp=len(timings)*cfg['options']['samplesPerPixel'], pose=p, camera=camera_state(), renderMs=sum(timings)))
    else:
        start = time.perf_counter()
        i = 0
        while time.perf_counter() - start < 2 or i < 8:
            frame(1700000 + 7919*i, cfg['poses'][i % len(cfg['poses'])])
            i += 1
        trajectories = []
        profile = cfg['phase'] == 'profile'
        if profile:
            m.profiler.enabled = True
            m.profiler.start_capture(len(cfg['poses']) + 1)
            frame(780000, cfg['poses'][0])
        for ri, seed in enumerate(cfg['seeds']):
            pose(cfg['poses'][0])
            renderer.reset()
            times, rows = [], []
            for fi, p in enumerate(cfg['poses']):
                times.append(frame(seed + 15485863*fi, p))
                if fi in cfg['checkpoints']:
                    row = dict(frame=fi, camera=camera_state())
                    if cfg['phase'] in ('validation', 'diagnostics'):
                        st = renderer.readLightFieldStatistics()
                        assert st['reuseCandidateSlots'] == 3
                        if fi == 0:
                            assert st['temporalDispatchesThisFrame'] == 0
                        else:
                            assert st['temporalDispatchesThisFrame'] > 0 and st['temporalDomains'] > 0, ('History reset', fi, st)
                            assert st['firstSpatialRoundUsesTemporalSources'], st
                        row['statistics'] = st
                    if cfg['phase'] in ('validation', 'quality'):
                        row.update(capture(f'seed-{ri:02d}-frame-{fi:03d}'))
                    rows.append(row)
                save('progress.json', dict(seed=ri, seeds=len(cfg['seeds']), frame=fi, frames=len(cfg['poses'])))
            trajectories.append(dict(seed=seed, perFrameMs=times, frames=rows))
            save('trajectories.json', trajectories)
        if profile:
            save('profile.json', m.profiler.end_capture())
            m.profiler.enabled = False
        if cfg['phase'] == 'timing':
            save('timing.json', dict(samplesMs=[trajectories[0]['perFrameMs'][i] for i in cfg['timingFrames']],
                 frameIndices=cfg['timingFrames'], profilerEnabled=False, captureEnabled=False,
                 statisticsReadback=False, timedScope='renderFrame() + device.wait(); pose/seed assignment and IO excluded'))
    save('completion.json', dict(complete=True, phase=cfg['phase'], arm=cfg['arm'],
         completedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print('CORNELL_TEMPORAL_TS3A3_COMPLETE', cfg['phase'], cfg['arm'], flush=True)
except Exception as exc:
    save('failure.json', dict(error=repr(exc)))
    raise
exit()

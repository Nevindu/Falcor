"""Mogwai worker for the explicitly authorized timing-only S3 -> A3 run."""
import hashlib
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from falcor import *

out = Path(os.environ['LF_S3A3_RUN'])
folder = Path(os.environ['LF_S3A3_JOB'])
cfg = json.loads((folder / 'settings.json').read_text())
manifest = json.loads((out / 'manifest.json').read_text())
sys.path.insert(0, manifest['numpyPath'])
import numpy as np


def save(name, value):
    (folder / name).write_text(json.dumps(value, indent=2), encoding='utf-8')


def png(path, rgb):
    # Display preview of the same interlaced frame: Reinhard, then gamma 2.2.
    positive = np.maximum(rgb, 0)
    pixels = np.ascontiguousarray(np.clip((positive / (1 + positive)) ** (1 / 2.2) * 255 + .5, 0, 255), dtype=np.uint8)
    height, width, _ = pixels.shape
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    rows = b''.join(b'\x00' + row.tobytes() for row in pixels)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))


try:
    graph = RenderGraph('CornellNominalS3A3')
    renderer = createPass('PathTracer', cfg['options'])
    graph.addPass(renderer, 'PathTracer')
    graph.markOutput('PathTracer.color')
    m.addGraph(graph)
    os.environ['LF_VERIFIED_EMISSION_ONLY'] = '1'
    m.loadScene(cfg['scene'])
    m.resizeFrameBuffer(*cfg['dimensions'])
    m.clock.pause()
    m.ui = False
    m.profiler.enabled = False
    camera = m.scene.camera
    camera_state = {k: [getattr(camera, k).x, getattr(camera, k).y, getattr(camera, k).z] for k in ('position', 'target', 'up')}
    camera_state.update({k: getattr(camera, k) for k in ('aspectRatio', 'focalLength', 'frameHeight', 'focalDistance', 'apertureRadius')})
    assert camera_state == manifest['camera'], camera_state
    materials = []
    for index in range(m.scene.stats['materialCount']):
        mat = m.scene.get_material(index)
        assert ('Standard' if mat.name == 'Light' else 'PBRTDiffuse') in str(mat.type)
        assert mat.emissive == (mat.name == 'Light')
        materials.append(dict(name=mat.name, type=str(mat.type), emissive=mat.emissive))
    save('material-audit.json', materials)
    for i in range(3):
        renderer.fixedSeed = 900000 + i
        m.renderFrame()
    device = graph.get_output('PathTracer.color').device
    device.wait()
    properties = dict(renderer.properties)
    lf = properties['lightFieldOptions']
    assert properties['samplesPerPixel'] == 1 and properties['useReSTIRPT']
    assert lf['rounds'] == 2 and lf['epiDirectSpatialRounds'] == 1 and lf['epiNeighbors'] == 3
    assert lf['epiDirectFinalNeighbors'] == 0 and lf['epiDirectNominal'] and lf['epiDirectNominalRankTiles']
    assert lf['epiDirectViewRadius'] == 4 and lf['epiRowRadius'] == 1 and lf['epiDirectResidualRadius'] == 8
    assert lf['epiDirectNominalRowMaskTile'] == 0 and lf['randomDiskSampling'] == 'SameViewRect'
    assert lf['sameViewRectRadiusN'] == 116 and lf['sameViewRectRadiusY'] == 37
    assert lf['epiGeometryGate'] and lf['randomDiskGeometry'] == 'SingleView'
    assert lf['interlacedViewMode'] == 'DiscreteNominal' and lf['filter'] == 'Point' and not lf['repurposing']
    assert not properties['reSTIRPathTracingOptions']['useTemporalResampling']
    assert properties['reSTIRPathTracingOptions']['shiftMapping'] == 'Hybrid'
    statistics = renderer.readLightFieldStatistics()
    assert statistics['reuseCandidateSlots'] == 3 and statistics['epiDirectSpatialRounds'] == 1
    assert statistics['conditionalPhysicalChannelShading'] and statistics['reuseTargetFunction'] == 'LuminanceRGB'
    save('configuration.json', dict(options=cfg['options'], scene=cfg['scene'], dimensions=cfg['dimensions'], camera=camera_state))
    save('effective-properties.json', properties)
    save('statistics.json', statistics)
    save('device.json', dict(adapter=device.info.adapter_name, api='Direct3D 12'))

    def frame(seed):
        renderer.fixedSeed = int(seed)
        start = time.perf_counter()
        m.renderFrame()
        device.wait()
        return (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    i = 0
    while time.perf_counter() - start < 2:
        frame(1700000 + 7919 * i)
        i += 1
    for i in range(24):
        frame(700000 + 1000003 * i)
    seeds = [700000 + 1000003 * (24 + i) for i in range(16)]
    if cfg['phase'] == 'timing':
        assert not m.profiler.enabled and not lf['profileReuseStages']
        samples = [frame(seed) for seed in seeds]
        save('timing.json', dict(samplesMs=samples, seeds=seeds, warmupFrames=24, preconditioningSeconds=2,
            profilerEnabled=False, waitForDevice=True, seedAssignmentTimed=False, captureTimed=False,
            initializationTimed=False, metric='CPU wall milliseconds around renderFrame plus device.wait'))
        if cfg.get('capture'):
            capture_seed = 27182819
            frame(capture_seed)
            rgb = np.ascontiguousarray(graph.get_output('PathTracer.color').to_numpy()[..., :3], dtype=np.float32)
            assert rgb.shape == (2560, 1440, 3) and np.isfinite(rgb).all()
            assert float(rgb.max()) > 0
            images = out / 'images'
            images.mkdir(exist_ok=True)
            label = 'cornell-s3a3-seed-27182819'
            m.frameCapture.outputDir = str(images)
            m.frameCapture.baseFilename = label
            m.frameCapture.capture()
            device.wait()
            png(images / (label + '.png'), rgb)
            save('capture.json', dict(seed=capture_seed, output='PathTracer.color', dimensions=[1440, 2560],
                rgbSHA256=hashlib.sha256(rgb.tobytes()).hexdigest(), allFinite=True,
                png=str(images / (label + '.png')), exrPattern=label + '*.exr',
                preview='Reinhard RGB/(1+RGB), then gamma 1/2.2; native interlaced channels, no reconstruction',
                accumulation=False, errorMetricsComputed=False))
    else:
        assert cfg['phase'] == 'profile' and lf['profileReuseStages']
        m.profiler.enabled = True
        for i in range(24):
            frame(1700000 + 7919 * i)
        m.profiler.start_capture(33)
        for i in range(33):
            frame(seeds[(i - 1) % 16])
        save('profile.json', m.profiler.end_capture())
        m.profiler.enabled = False
    save('completion.json', dict(complete=True, phase=cfg['phase'], errorMetricsComputed=False,
        completedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print('COMPLETED', cfg['phase'], flush=True)
except Exception as exc:
    save('failure.json', dict(error=repr(exc)))
    raise
exit()

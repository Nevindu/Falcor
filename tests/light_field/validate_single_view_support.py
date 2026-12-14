"""Mogwai regression worker for single-view sample limits and neighbour resources.

This is a correctness smoke test, not the equal-time campaign. It measures no
timings and builds no high-SPP reference. Set SINGLE_VIEW_SUPPORT_OUTPUT; set
SINGLE_VIEW_SUPPORT_NATIVE=1 for the two native allocation/dispatch checks.
Compare the captured RGB files with check_single_view_support.py afterwards.
"""
import copy
import json
import os
from pathlib import Path
from falcor import *

root = Path.cwd()
out = Path(os.environ['SINGLE_VIEW_SUPPORT_OUTPUT']).resolve()
out.mkdir(parents=True, exist_ok=True)
native = os.environ.get('SINGLE_VIEW_SUPPORT_NATIVE') == '1'
plan = json.loads((root / 'docs/light_field/SINGLE_VIEW_RESTIR_EQUAL_TIME_PLAN.json').read_text())
options = copy.deepcopy(plan['commonPathTracerOptions'])
restir = copy.deepcopy(plan['reSTIRPathTracingOptions'])
options.update(samplesPerPixel=1, useReSTIRPT=False, fixedSeed=123456,
               reSTIRPathTracingOptions=restir)
graph = RenderGraph('SingleViewSupportValidation')
renderer = createPass('PathTracer', options)
graph.addPass(renderer, 'PathTracer')
graph.addPass(createPass('VBufferRT', plan['vbufferOptions']), 'VBufferRT')
for name in ('vbuffer', 'viewW', 'mvec'):
    graph.addEdge('VBufferRT.' + name, 'PathTracer.' + name)
graph.markOutput('PathTracer.color')
m.addGraph(graph)
m.loadScene(str(root / plan['scene']))
m.resizeFrameBuffer(*(plan['dimensions'] if native else [65, 33]))
m.scene.camera.apertureRadius = 0
m.clock.pause()
m.ui = False
m.profiler.enabled = False
m.frameCapture.outputDir = str(out)
records = []


def capture(label, seed=123456):
    renderer.fixedSeed = seed
    m.renderFrame()
    graph.get_output('PathTracer.color').device.wait()
    m.frameCapture.baseFilename = label
    m.frameCapture.capture()
    graph.get_output('PathTracer.color').device.wait()
    effective = dict(renderer.properties)
    records.append(dict(label=label, seed=seed, properties=effective))
    (out / 'records.json').write_text(json.dumps(records, indent=2, default=str))
    print('SINGLE_VIEW_SUPPORT_CAPTURE', label, flush=True)
    return effective


def configure(spp, reuse):
    renderer.set_properties(dict(samplesPerPixel=spp, useReSTIRPT=reuse,
                                 reSTIRPathTracingOptions=restir))
    assert dict(renderer.properties)['samplesPerPixel'] == spp


if native:
    configure(128, False)
    capture('native-pt128')
    configure(32, True)
    capture('native-restir32-unpaired6')
else:
    for spp in (1, 16, 17, 32, 64, 128):
        configure(spp, False)
        capture(f'pt{spp}-color')
        # A guide output forces the existing buffered sample/resolve path. Its
        # radiance at the same seed is an independent implementation oracle.
        graph.markOutput('PathTracer.albedo')
        capture(f'pt{spp}-buffered')
        graph.unmarkOutput('PathTracer.albedo')
        if spp in (17, 128):
            renderer.fixedSeed = 654321
            m.renderFrame()
            capture(f'pt{spp}-repeat')

    # Both serial schedulers must produce the same radiance as their buffered
    # path. SER is exercised when supported by the adapter.
    for mode, ser, label in (('Default', False, 'default'), ('MinimalPayload', True, 'ser')):
        configure(32, False)
        renderer.set_properties({'tracePassMode': mode, 'useSER': ser})
        capture(f'{label}-pt32-color')
        graph.markOutput('PathTracer.albedo')
        capture(f'{label}-pt32-buffered')
        graph.unmarkOutput('PathTracer.albedo')
    renderer.set_properties({'tracePassMode': 'MinimalPayload', 'useSER': False})

    for spp in (1, 16, 17, 32):
        configure(spp, True)
        p = capture(f'restir{spp}-unpaired6')
        assert p['reSTIRPathTracingOptions']['spatialIterations'] == 3
        assert not p['reSTIRPathTracingOptions']['useTemporalResampling']

    # Exercise live set_properties without resetting the ReSTIR module through
    # useReSTIRPT/lightFieldOptions. Tables and scratch buffers must follow it.
    for paired, count in ((True, 3), (True, 5), (False, 16), (False, 6), (True, 3), (False, 6)):
        updated = dict(restir, usePairedNeighbors=paired, spatialNeighborCount=count)
        renderer.set_properties({'reSTIRPathTracingOptions': updated})
        capture(f'live-{len(records)}-{"paired" if paired else "unpaired"}{count}')

    bad = dict(restir, usePairedNeighbors=True, spatialNeighborCount=6)
    try:
        renderer.set_properties({'reSTIRPathTracingOptions': bad})
    except Exception as error:
        assert 'spatialNeighborCount' in str(error), str(error)
        (out / 'rejected-paired6.txt').write_text(str(error))
    else:
        raise AssertionError('Paired six must reject before pattern loading')
    renderer.set_properties({'reSTIRPathTracingOptions': restir})
    renderer.fixedSeed = 987654
    m.renderFrame()
    capture('restir32-after-rejected-option')

    # Fixed sample limits remain enforced; invalid requests cannot overrun IDs.
    for reuse, requested, expected in ((True, 33, 32), (False, 129, 128), (False, 0, 1)):
        renderer.set_properties({'useReSTIRPT': reuse, 'samplesPerPixel': requested})
        assert dict(renderer.properties)['samplesPerPixel'] == expected

(out / 'completion.json').write_text(json.dumps(dict(complete=True, native=native,
    dimensions=plan['dimensions'] if native else [65, 33], captures=len(records),
    timingsMeasured=False, referenceGenerated=False), indent=2))
print('SINGLE_VIEW_SUPPORT_DONE', flush=True)
exit()

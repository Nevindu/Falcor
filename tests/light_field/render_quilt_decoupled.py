"""Small correctness captures only; no timing, quality sweep or PT reference."""
import copy
import json
import os
from pathlib import Path
from falcor import *

cfg = json.loads(Path(os.environ['LF_DECOUPLED_CONFIG']).read_text())
out = Path(cfg['output']); out.mkdir(parents=True, exist_ok=True)
options = cfg['options']
renderer = createPass('PathTracer', options)
renderer.useFixedSeed = True
graph = RenderGraph('QuiltDecoupledValidation')
graph.addPass(renderer, 'PathTracer'); graph.markOutput('PathTracer.color'); m.addGraph(graph)
os.environ['LF_SCENE_KIND'] = cfg.get('sceneKind', 'transport')
os.environ['LF_QUILT_MOTION_SCENE'] = 'occlusion'
m.loadScene(cfg['scene']); m.resizeFrameBuffer(*cfg['dimensions']); m.clock.pause(); m.ui = False
m.profiler.enabled = False
if cfg.get('dynamic'):
    m.scene.animated = True; m.scene.loopAnimations = False

def vec(v): return float3(v.x, v.y, v.z)
start = vec(m.scene.camera.position); target = vec(m.scene.camera.target)

# Exercise property-default semantics without introducing renderer side effects.
if cfg.get('checkDefaults'):
    assert renderer.properties['reSTIRPathTracingOptions']['useDecoupledShading'] is True
    renderer.set_properties({'fixedSeed': 713})
    assert renderer.properties['reSTIRPathTracingOptions']['useDecoupledShading'] is True
    r = dict(options['reSTIRPathTracingOptions']); r['useDecoupledShading'] = False
    renderer.set_properties({'reSTIRPathTracingOptions': r})
    assert renderer.properties['reSTIRPathTracingOptions']['useDecoupledShading'] is False
    r.pop('useDecoupledShading')
    renderer.set_properties({'reSTIRPathTracingOptions': r})
    assert renderer.properties['reSTIRPathTracingOptions']['useDecoupledShading'] is False
    r['useDecoupledShading'] = True
    renderer.set_properties({'reSTIRPathTracingOptions': r})
    ordinary = copy.deepcopy(options)
    ordinary['reSTIRPathTracingOptions'].pop('useDecoupledShading', None)
    ordinary['lightFieldOptions'].update(representation='Disabled', neighbors='None', quiltPureEPI=False,
        neighborDiagnosticSamples=0, separatePrimaryEmission=False)
    assert createPass('PathTracer', ordinary).properties['reSTIRPathTracingOptions']['useDecoupledShading'] is False
    invalid = copy.deepcopy(options)
    invalid['lightFieldOptions'].update(representation='DirectInterlaced', neighbors='SpatialOnly', quiltPureEPI=False,
        neighborDiagnosticSamples=0)
    invalid['reSTIRPathTracingOptions']['useDecoupledShading'] = True
    rejected = False
    try: createPass('PathTracer', invalid)
    except RuntimeError: rejected = True
    assert rejected, 'Interlaced decoupled shading must remain unsupported'

rows = []
for frame in range(cfg.get('frames', 3)):
    if cfg.get('toggle'):
        r = dict(options['reSTIRPathTracingOptions']); r['useDecoupledShading'] = frame != 1
        renderer.set_properties({'reSTIRPathTracingOptions': r})
    m.clock.time = frame*.1 if cfg.get('dynamic') else 0.
    if cfg.get('cameraMotion'):
        d = float3(frame*.001, 0, 0)
        m.scene.camera.position = start+d; m.scene.camera.target = target+d
    if cfg.get('resize') and frame == 2: m.resizeFrameBuffer(176, 96)
    renderer.fixedSeed = 713+frame*15485863
    m.renderFrame(); graph.get_output('PathTracer.color').device.wait()
    m.frameCapture.outputDir = str(out); m.frameCapture.baseFilename = f'frame-{frame}'
    m.frameCapture.capture()
    row = dict(frame=frame, statistics=renderer.readLightFieldStatistics())
    if options['lightFieldOptions'].get('neighborDiagnosticSamples', 0):
        row['neighbors'] = renderer.writeLightFieldNeighborSelections(str(out/f'neighbors-{frame}.u32'))
    if cfg.get('checkDefaults') and frame == 0:
        # Toggle both ways after real shader compilation, then reset so the next
        # frame has the same history-reset contract as the paired control.
        r = dict(options['reSTIRPathTracingOptions']); r['useDecoupledShading'] = False
        renderer.set_properties({'reSTIRPathTracingOptions': r})
        r['useDecoupledShading'] = True
        renderer.set_properties({'reSTIRPathTracingOptions': r})
    rows.append(row)
    (out/'frames.json').write_text(json.dumps(rows, indent=2))
(out/'effective-properties.json').write_text(json.dumps(renderer.properties, indent=2, default=str))
(out/'complete.json').write_text(json.dumps(dict(complete=True)))
print('QUILT_DECOUPLED_VALIDATION_COMPLETE', flush=True)
exit()

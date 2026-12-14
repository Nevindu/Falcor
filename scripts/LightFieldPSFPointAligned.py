"""Load the dark point-source scene as a pixel-aligned, Point-filtered Go quilt.

This is an interactive graph, not a benchmark or an automatic capture job.
"""
import json
from pathlib import Path
from falcor import *

assets = Path(__file__).resolve().parents[1] / 'data/light_field/psf_point_aligned'
settings = json.loads((assets / 'settings.json').read_text())

def render_graph_LightFieldPSFPointAligned():
    graph = RenderGraph('LightFieldPSFPointAligned')
    graph.addPass(createPass('PathTracer', {
        'samplesPerPixel': 1,
        'tracePassMode': 'MinimalPayload',
        'useReSTIRPT': False,
        'useRTXDI': False,
        'useNEE': False,
        'maxSurfaceBounces': 1,
        'maxDiffuseBounces': 1,
        'maxSpecularBounces': 1,
        'maxTransmissionBounces': 0,
        'colorFormat': 'RGBA32F',
        'lightFieldOptions': {
            'representation': 'Quilt',
            'calibrationProfile': str(assets / 'calibration.json'),
            'convergenceDistance': settings['convergenceDistanceMeters'],
            'quiltGrid': settings['quiltGrid'],
            'quiltAspectRatio': 0.0,
            'filter': 'Point',
            'quiltFilter': 'Pixel2D',
            'primarySampling': 'Independent',
            'repurposing': False,
            'separatePrimaryEmission': False,
            'neighbors': 'QuiltEPIDisk',
            'rounds': 1,
        },
    }), 'PathTracer')
    graph.addPass(createPass('AccumulatePass', {
        'enabled': True, 'precisionMode': 'Double',
        'autoReset': True, 'maxFrameCount': 4096,
    }), 'Accumulate')
    graph.addEdge('PathTracer.color', 'Accumulate.input')
    graph.markOutput('Accumulate.output')
    return graph

LightFieldPSFPointAligned = render_graph_LightFieldPSFPointAligned()
if 'm' in globals():
    m.addGraph(LightFieldPSFPointAligned)
    m.resizeFrameBuffer(*settings['quiltDimensions'])
    m.loadScene(str(assets / 'point_source.pyscene'))
    m.clock.pause()

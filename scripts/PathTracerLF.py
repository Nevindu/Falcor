"""Matched conventional LF PT. Camera/filter options are shared with LF ReSTIR."""
from falcor import *


def render_graph_lf(representation="DirectInterlaced", filter="Point", use_restir=False):
    graph = RenderGraph("PathTracerLF")
    graph.addPass(createPass("PathTracer", {
        "samplesPerPixel": 1,
        "tracePassMode": "MinimalPayload",
        "useReSTIRPT": use_restir,
        "useSER": False,
        "maxSurfaceBounces": 6,
        "maxDiffuseBounces": 6,
        "maxSpecularBounces": 6,
        "maxTransmissionBounces": 6,
        "useRussianRoulette": True,
        "emissiveSampler": "Power",
        "reSTIRPathTracingOptions": {
            "shiftMapping": "Hybrid",
            "retraceScheduleType": "Compact",
            "sampleDI": True,
            "useAreaReservoirs": False,
            "maxHistoryLength": 20,
            "useTemporalResampling": True,
            "temporalUpdateForDynamicScene": representation == "Quilt" and filter == "Point",
        },
        "lightFieldOptions": {
            "representation": representation,
            "filter": filter,
            "calibrationProfile": "light_field/looking_glass_go.json",
            "repurposing": use_restir and representation == "DirectInterlaced",
            "neighbors": "QuiltEPIDisk" if use_restir and representation == "Quilt" else "SpatialOnly",
            "spatialNeighbors": 3,
            "rounds": 1,
        },
    }), "PathTracer")
    graph.addPass(createPass("AccumulatePass", {"enabled": True, "precisionMode": "Single"}), "AccumulatePass")
    graph.addEdge("PathTracer.color", "AccumulatePass.input")
    graph.markOutput("AccumulatePass.output")
    return graph


if "m" in globals():
    g = render_graph_lf()
    m.addGraph(g)
    m.resizeFrameBuffer(1440, 2560)

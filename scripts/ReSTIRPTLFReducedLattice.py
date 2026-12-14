"""Discrete Go cameras, one refined Profile temporal donor, general camera poses.

Static scenes and fixed camera intrinsics. Use temporalCameraMotion="Horizontal"
to isolate lookup changes; use temporalLookup="Exhaustive" as the profile-metric
reference. SpatialAngular uses ExhaustiveSpatialAngular as its reference.
Set temporalProfileRefinement=False to reproduce the original 12-candidate search.
"""
from PathTracerLF import render_graph_lf

g = render_graph_lf(filter="Point", use_restir=True)
g.getPass("PathTracer").set_properties({
    "lightFieldOptions": {
        "representation": "DirectInterlaced",
        "filter": "Point",
        "interlacedViewMode": "DiscreteNominal",
        "interlacedSpatialMode": "Native",
        "calibrationProfile": "light_field/looking_glass_go.json",
        "repurposing": False,
        "interlacedReuseTarget": "OwningChannel",
        "temporalLookup": "ReducedLattice",
        "temporalLatticeMetric": "Profile",
        "temporalProfileRefinement": True,
        "temporalCameraMotion": "General",
    },
    "reSTIRPathTracingOptions": {
        "useTemporalResampling": True,
        "temporalUpdateForDynamicScene": False,
    },
})
try:
    m.addGraph(g)
    m.resizeFrameBuffer(1440, 2560)
except NameError:
    pass

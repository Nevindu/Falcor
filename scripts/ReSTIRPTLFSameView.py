"""Go nominal-same-view spatial reuse: R10 tile ellipse, six sectors, three rounds.

Continuous preserves fractional camera views within each nominal bin. Change
interlacedViewMode to DiscreteNominal to use exactly the same nominal camera.
"""
from PathTracerLF import render_graph_lf

g = render_graph_lf(filter="Point", use_restir=True)
g.getPass("PathTracer").set_properties({
    "samplesPerPixel": 1,
    "maxSurfaceBounces": 3,
    "maxDiffuseBounces": 3,
    "maxSpecularBounces": 3,
    "maxTransmissionBounces": 3,
    "reSTIRPathTracingOptions": {
        "shiftMapping": "Hybrid",
        "sampleDI": True,
        "useTemporalResampling": False,
        "useAreaReservoirs": False,
        "useDecoupledShading": False,
    },
    "lightFieldOptions": {
        "representation": "DirectInterlaced",
        "filter": "Point",
        "interlacedViewMode": "Continuous",
        "calibrationProfile": "light_field/looking_glass_go.json",
        "repurposing": False,
        "separatePrimaryEmission": True,
        "neighbors": "RandomScreenDisk",
        "randomDiskSampling": "SameViewTableR10",
        "randomDiskGeometry": "SingleView",  # Optional normal/depth rejection; None disables it.
        "randomDiskGuiding": "None",
        "spatialNeighbors": 6,
        "angularNeighbors": 0,
        "rounds": 3,
        "jointPoolBuilder": "Analytic",
        "jointNeighborSelection": "RankedPool",
        "reuseSchedule": "Direct",
        # spatialRadius is unused by this fixed R10 table.
    },
})
try:
    m.addGraph(g)
    m.resizeFrameBuffer(1440, 2560)
except NameError:
    pass

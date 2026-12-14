"""Point-mode joint EPI-band proposals: four RIS trees, two rounds, six neighbours."""
from PathTracerLF import render_graph_lf

g = render_graph_lf(filter="Point", use_restir=True)
g.getPass("PathTracer").set_properties({
    "samplesPerPixel": 4,
    "maxSurfaceBounces": 3,
    "maxDiffuseBounces": 3,
    "maxSpecularBounces": 3,
    "maxTransmissionBounces": 3,
    "reSTIRPathTracingOptions": {
        "shiftMapping": "Hybrid",
        "sampleDI": True,
        "useTemporalResampling": False,
        "useAreaReservoirs": False,
    },
    "lightFieldOptions": {
        "representation": "DirectInterlaced",
        "filter": "Point",
        "calibrationProfile": "light_field/looking_glass_go.json",
        "repurposing": False,
        "separatePrimaryEmission": True,
        "neighbors": "JointSpatioAngular",
        "jointPoolBuilder": "EPIDirect",
        "jointNeighborSelection": "Weighted",  # Existing joint-reuse routing; no race is used.
        "reuseSchedule": "Direct",
        "epiGuided": True,
        "epiGuidance": "PrimaryHit",
        "epiNeighbors": 6,
        "epiRowRadius": 1,
        "epiDirectViewRadius": 4.0,
        "epiDirectResidualRadius": 8.0,  # Logical-panel pixels, not subpixel columns.
        "epiDirectMaxTries": 4,
        "epiDirectStratifiedTries": 2,
        "rounds": 2,  # One to three rounds are supported.
    },
})
try:
    m.addGraph(g)
    m.resizeFrameBuffer(1440, 2560)
except NameError:
    pass

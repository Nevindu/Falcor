"""Three rounds of joint spatio-angular EPI reuse, starting from fresh canonical sources."""
from PathTracerLF import render_graph_lf

g = render_graph_lf(filter="Gaussian", use_restir=True)
g.getPass("PathTracer").set_properties({"lightFieldOptions": {
    "representation": "DirectInterlaced",
    "calibrationProfile": "light_field/looking_glass_go.json",
    "filter": "Gaussian",
    "repurposing": False,  # One primary measurement per physical target.
    "neighbors": "JointSpatioAngular",
    "jointPoolBuilder": "EPI",
    "jointNeighborSelection": "Weighted",
    "epiNeighbors": 6,
    "spatialNeighbors": 0,  # Ignored by the joint EPI selector.
    "angularNeighbors": 0,
    "angularRadius": 4,
    "epiSourceViewBudget": 8,
    "epiRowRadius": 1,
    "epiSigmaX": 1.0,
    "epiSigmaY": 1.0,
    "epiScoreMode": "Gaussian",
    "epiLookup": "Arithmetic",
    "epiGuidance": "Auto",
    "epiSharedCandidates": True,
    "rounds": 3,
}})
try:
    m.addGraph(g)
    m.resizeFrameBuffer(1440, 2560)
except NameError:
    pass

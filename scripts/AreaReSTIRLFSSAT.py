"""SSAT-style finite-query weighted LF reuse, repurposing OFF."""
from PathTracerLF import render_graph_lf

g = render_graph_lf(filter="Gaussian", use_restir=True)
g.getPass("PathTracer").set_properties({"lightFieldOptions": {
    "representation": "DirectInterlaced",
    "calibrationProfile": "light_field/looking_glass_go.json",
    "filter": "Gaussian",
    "repurposing": False,
    "neighbors": "JointSpatioAngular",
    "jointPoolBuilder": "SSAT",
    "jointNeighborSelection": "Weighted",
    "ssatGatherRadius": 1,
    "ssatSpatialSigma": 3.0,
    "ssatAngularSigma": 0.5,
    "spatialNeighbors": 3,
    "angularNeighbors": 3,
    "rounds": 1,
    "reuseSchedule": "Direct",
}})
try:
    m.addGraph(g)
    m.resizeFrameBuffer(1440, 2560)
except NameError:
    pass

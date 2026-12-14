"""Joint EPI reuse with discrete nominal cameras and unchanged 3D Gaussian jitter."""
from AreaReSTIRLFEPI import g

renderer = g.getPass("PathTracer")
options = dict(renderer.properties["lightFieldOptions"])
options["interlacedViewMode"] = "DiscreteNominal"
renderer.set_properties({"lightFieldOptions": options})

try:
    m.addGraph(g)
    m.resizeFrameBuffer(1440, 2560)
except NameError:
    pass

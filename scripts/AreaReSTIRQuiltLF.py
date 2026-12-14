from PathTracerLF import render_graph_lf
g = render_graph_lf(representation="Quilt", filter="Gaussian", use_restir=True)
try:
    m.addGraph(g)
    m.resizeFrameBuffer(4092, 4092)
except NameError:
    pass

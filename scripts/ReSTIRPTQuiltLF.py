from PathTracerLF import render_graph_lf
g = render_graph_lf(representation="Quilt", use_restir=True)
try:
    m.addGraph(g)
    m.resizeFrameBuffer(4092, 4092)
except NameError:
    pass

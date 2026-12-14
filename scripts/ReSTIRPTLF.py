from PathTracerLF import render_graph_lf
g = render_graph_lf(use_restir=True)
try:
    m.addGraph(g)
    m.resizeFrameBuffer(1440, 2560)
except NameError:
    pass

# Point-filtered, pixel-aligned PSF source

Load `Falcor/scripts/LightFieldPSFPointAligned.py` in Mogwai. It selects native PT,
Point filtering, a 4092x4092 quilt (66 views), primary emission included, and double
accumulation. It does not run a benchmark or automatically save captures.

The scene is identical to `../psf_point` except for emitter XY placement:

- X = 0.000038891999843 m (**+0.038892 mm**).
- Y = 0.000754084625052 m (**+0.754085 mm**, upward).
- Z = -1.5 m, still 0.3 m behind the convergence plane.
- Diameter stays 1.5 mm; emission stays linear RGB (1, 1, 1).
- Baseline stays 18.409167 mm/view; convergence stays 1.2 m.

The source center projects exactly to quilt-local pixel **(184, 340) in view 32**.
This moves it away from the previous position between rows 340 and 341. All views
project to row 340. Horizontal disparity remains **3.051575113 px/view**.

`creation-checks.json` records independent CPU ray-sphere checks: the original
placement gives zero hits, while this variant predicts **66/66 visible views**
and **68 total white pixel hits**. The weakest closest-ray margin inside the
ideal sphere is **24.542 micrometers**.
These are analytical checks, not a saved Falcor capture.

`mesh-checks.json` also records CPU ray/triangle checks against a reconstruction
of Falcor's 64x32-segment sphere mesh. They confirm the same 66 visible views and
68 lit pixels, including the exact hit coordinates. This is CPU validation,
not a bit-exact GPU traversal test or a renderer capture.

The quilt camera order stays unreversed (view 0 at bottom-left). For consistency
with recent display tests, apply reversed view selection in the subsequent quilt
interlacer. Do not reverse both the rendered camera ordering and the conversion.
The existing bilinear interlacer will still spread lit quilt pixels; Point
filtering here controls primary rendering only.

Changing emitter depth, size, calibration or camera parameters can change the
Point-sample coverage. For a new benchmark allocate its captures/runtime on D:.
The original scene and all previous captures remain unchanged.

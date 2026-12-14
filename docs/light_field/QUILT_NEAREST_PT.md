# Direct PT using nearest-quilt rays

`lightFieldOptions.interlacedSpatialMode="QuiltNearest"` makes native interlaced
PT trace the primary ray represented by the nearest source-quilt pixel. The
default remains `"Native"`.

```python
useReSTIRPT = False
lightFieldOptions = {
    "representation": "DirectInterlaced",
    "interlacedViewMode": "DiscreteNominal",
    "interlacedSpatialMode": "QuiltNearest",
    "interlacedQuiltDimensions": [4092, 4092],
    "quiltGrid": [11, 6],
    "quiltAspectRatio": 0.0,
    "filter": "Point",
    "repurposing": False,
    # calibrationProfile supplies the same optics, baseline and convergence
    # as the source quilt, with reverseViews=true for reversed conversion.
}
```

For panel pixel `(x,y)` and component `c`, the existing calibrated phase selects
the discrete view. Reversal maps view `v` to `viewCount-1-v`. The spatial lookup
uses the common RGB pixel center, not the native component center:

```
s = clamp((float32(panelPixel) + .5) * tileDim / panelDim - .5, 0, tileDim - 1)
quiltPixel = floor(s + .5)
```

Each multiply, divide and subtraction follows the converter's FP32 rounding.
The primary ray goes through `quiltPixel + .5` in the selected quilt camera.
The source camera preserves the scene camera's vertical field of view and is
rebuilt at the source atlas aspect before applying the existing quilt view
aspect calculation. This avoids aspect-dependent normalization roundoff for
rotated cameras. `quiltAspectRatio=0` uses the source tile width/height.

The interlaced output still has one traced channel per target; no input quilt
texture is read by the renderer. Source quilts with normal stored view order
are assumed, as in `convert_psf_quilt_interlaced.py`. The calibration reversal
describes the conversion's selected camera order.

This mode requires Point filtering, DiscreteNominal cameras and native PT.
ReSTIR is rejected because its inverse mappings describe the native panel
lattice. Existing quilt, continuous-camera and native interlaced modes retain
their sampling rules.

Matching primary rays makes the deterministic emission-only point scene an
exact RGB comparison. General scenes can still have different finite-spp
noise: transport random numbers remain keyed to the interlaced target ID, not
the source quilt pixel ID. This option does not promise identical stochastic
path sequences or emulate bilinear quilt reconstruction.

Validation: `LightFieldQuiltNearestOptions`, `LightFieldQuiltNearestCamera`, and
`LightFieldQuiltNearestRays` cover configuration, source camera snapshots and
bitwise primary-ray comparisons. `render_psf_quilt_nearest_match.py` rerenders
the aligned point at 4096 spp and compares linear RGB to the saved reversed
nearest conversion. New campaign output is allocated and catalogued on D:.

# Dark point-source scene for display response measurements

`point_source.pyscene` contains one white emissive sphere in empty black space.
An analytic point light alone is not a camera-visible dot. The sphere is a finite
approximation to a point source, with a configurable diameter and depth.

Open `scripts/LightFieldPSF.py` in Mogwai to load the matching quilt graph and scene.
It outputs linear HDR RGB, with native PT, no ReSTIR, no tone mapper, no denoiser,
no bloom, and no simulated camera depth of field. It does not save captures.
Keep future captures and benchmark outputs in a newly allocated D: run.

## Defaults

| Parameter | Value |
|---|---|
| Camera | Origin, looking along negative Z; 35 mm lens, 24 mm frame height |
| Convergence / zero-disparity plane | Camera-space depth 1.2 m (world Z = -1.2 m) |
| Source center | (0, 0, -1.5) m: 30 cm behind convergence |
| Source diameter | 1.5 mm, about 0.995 quilt pixels at the central viewpoint |
| Emission | Linear RGB (1, 1, 1), white against zero-radiance black |
| Quilt | 4092 x 4092, 11 x 6 tiles, 66 views; 372 x 682 per view |
| Adjacent-view spacing | 18.409167 mm |

Edit `settings.json` and reload the scene/graph. `depthOffsetMeters > 0` places the
source behind convergence, `< 0` in front, and `0` on the zero-disparity plane.
`emitterXYMeters` moves the source laterally. `emissionLinearRGB` also allows
separate red, green, and blue stimuli. Reducing the diameter makes the source
more point-like but also lowers its integrated signal at fixed radiance.

The included calibration derives from the repository's Go profile with only the
virtual view spacing changed. Its optical constants are defaults, not a measured
calibration for a particular physical device. Use the actual device calibration
for a physical measurement. This virtual depth is not a physical distance in front
of or behind the display without a display/world-scale mapping.

## Expected disparity

For default tile aspect, `f_px = tileHeight * focalLength / frameHeight`.
For a source at camera depth Z, zero-disparity depth Z0, view index v and spacing b:

```
x_v = (tileWidth - 1)/2 + f_px * [X/Z + (v - 32.5)*b*(1/Z0 - 1/Z)]
y_v = (tileHeight - 1)/2 - f_px * Y/Z
```

Coordinates are zero-based pixel centers within each view. Increasing view index
moves the default source rightward by about 3.052 pixels per view, about 198.35
pixels between views 0 and 65. Its center stays inside all 66 views. The same
source at Z0 has zero disparity; a source in front reverses the slope. These are
analytic projections, not render-validated measurements.

## Measurement use

The graph uses a 2D pixel box filter, with no angular filter, and accumulates up
to 4096 one-sample frames. Subpixel coverage is stochastic until converged.
Point filtering can miss a tiny source in some views; Gaussian or angular
filtering would introduce additional spread. Keep primary emission in the image:
the Cornell benchmark's emission-removal metric policy would remove this signal.

The captured spot is the response to a finite rendered source, including pixel
integration, quilt/interlacing, display optics, and the measurement camera. It is
an approximate point-response stimulus, not an isolated optical PSF measurement.
Keep exposure/display gain fixed and avoid saturation; normalize measured total
energy when comparing spot shapes. A depth sweep through zero disparity is a
useful subsequent experiment. No renderer run is included in creating these assets.

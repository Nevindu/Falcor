# Point-response disparity sweep

## Direct fixed-size comparison (2026-12-09)

`direct_fixed_pixel.json` selects the rendered direct-interlaced route for
the same 15 disparities, per-case sphere sizes/positions, radiance, nominal
cameras, seeds, Point sampling and historical runtime as the completed run
`D:/Falcor9-Benchmarks/psf-quilt-fixed-pixel/20261209T191227911210Z`.
The nominal 1.2432291666666668 quilt-view-pixel diameter corresponds to
4.666666666666667 native vertical panel pixels at 2560 rows. Geometry is
unchanged; no adjustment to force identical discrete footprints is made.
The historical direct reference is checked first and excluded from the
15-case size comparison. New output and scratch use a fresh allocated D: run.

Compare horizontal and vertical extents as the max-minus-min coordinates
of activated RGB subpixel centers in native panel pixels, including parallax.
Horizontal coordinates are x+(channel+0.5)/3 and vertical coordinates y+0.5.
Use the existing quilt captures as the comparison input without rerendering.
The routes retain their native aspect conventions: 372/682 quilt tiles and
1440/2560 direct panel. Thus direct horizontal projection scales by 2560/682,
whereas nearest quilt-to-panel horizontal resampling scales by 1440/372.
The latter is 1.03125 times the former. Report this geometric difference
alongside sampling differences; this is not a matched-ray equivalence test.

## Fixed nominal pixel diameter campaign (2026-12-09)

`quilt_fixed_pixel.json` retains the 15 disparities through +/-5.5, quilt
layout, cameras, central projection, unit radiance, Point filter, seeds and
4096 spp of the extended quilt campaign. The user selected the exact previous
zero-disparity nominal diameter: 1.2432291666666668 quilt-view pixels.
For sweep cases set D(Z) = targetPixels * Z / (682 * 35 / 24), so D/Z is
constant. Physical diameter ranges from 1.1025605 to 2.3454709 mm.
This fixes the nominal projected diameter; it does not force identical
off-axis silhouettes or a fixed number of activated sample centers.
The historical 1.5 m, 1.5 mm reference remains unchanged and is explicitly a
separate regression control, excluded from fixed-size sweep conclusions.
The zero-disparity capture should also match the previous extended run.
This fresh campaign uses D: because C: was down to approximately 7 GiB free.
The compact shared-runtime/dependency strategy is unchanged. Existing runs
and their frozen definitions remain preserved.

## Authorized extended quilt campaign (2026-12-09)

`quilt_extended.json` defines a rendered-only, quilt-nearest campaign: the
original eleven disparities plus -5.5, -5, +5 and +5.5 quilt pixels/view,
with the historical Z=1.5 m reference first (16 jobs total). All projected
source bounds remain inside every view. The source, camera construction,
Point sampling, 64 x 64 spp, seeds and nearest interlacer are unchanged.
The 4092 x 4092 quilt contains 11 x 6 views, each 372 x 682 pixels; its stored
view order is normal and view reversal is applied only during interlacing.

The user requested C: for this campaign. Allocate with explicit root
`c-falcor-user`; the default benchmark destination remains D:. This campaign
references the previous verified runtime and pinned NumPy userbase on D:
without copying or modifying them. Their hashes are recorded and checked.
New captures, logs, shader cache and scratch stay in the allocated C: run.
Keep those external dependencies available for reproduction.

Save only final accumulated linear FP32 arrays (losslessly compressed NPZ),
quilt/panel PNGs, sample tables and validation evidence. No per-frame captures
are needed. Panel extents are outermost activated sample-center spans in
native panel pixels, including parallax; quilt residuals remain tile pixels.
The earlier sections below describe the default two-branch campaign.

Prepared for the 2026-12-08 request to support **both** analytic point assignment
and Falcor rendering of the existing emissive source. Preparation is separate
from launching the benchmark. The implementation does not model lenticular
propagation, a physical observation angle, camera pupil, or retinal PSF.

## Questions and limits

1. Where does a scene point appear in the direct interlaced RGB panel at each
   disparity? Which nominal views survive sampling?
2. How does that change when the mathematical point is replaced with the
   existing finite 1.5 mm emissive sphere?
3. Optionally, how does nearest quilt interlacing differ from native direct
   sampling at the same scene point?

These are separate measurement branches. The analytic branch assigns a unit
nearest sample, whereas the renderer tests primary-ray intersections with a
finite mesh at unit radiance. Their amplitudes and widths are not estimates of
the same source distribution. Differences must not be described as estimator
error, crosstalk, or measured optical PSF. A selected-view histogram is angular
coverage in nominal view units; converting it to physical degrees would require
an additional calibrated optical model.

## Fixed experiment

The default configuration is
`data/light_field/psf_disparity_sweep/config.json`.

| Item | Definition |
|---|---|
| Panel | 1440 x 2560, horizontal RGB, top-left origin |
| Cameras | 66 off-axis cameras; 18.409167 mm adjacent spacing |
| Convergence | 1.2 m camera-space depth |
| Intrinsics | 35 mm focal length, 24 mm frame height, pinhole |
| Direct mode | Reversed `DiscreteNominal`, native RGB component centers |
| Analytic source | Zero diameter; nearest unit assignment within each channel lattice |
| Rendered source | Existing 64 x 32 sphere mesh, 1.5 mm diameter, linear RGB (1,1,1) |
| Render filter | Point; no stochastic pixel or angular footprint |
| Rendering | Native PT; no ReSTIR, RTXDI, NEE, temporal reuse, denoising, bloom or tone mapping |
| Accumulation | 64 frames x 64 spp = 4096 spp, double precision; one excluded warmup |
| Stored output | Linear FP32 RGB NPZ, display PNG, sparse sample CSV, metrics JSON |
| Quilt option | 4092 x 4092, 11 x 6 tiles of 372 x 682; nearest conversion |
| Runtime | One private copy of the verified historical aligned-PSF runtime |

Point sampling of this isolated constant emitter is deterministic: 4096 spp
preserves the historical protocol, but does not cure missed coverage. This is
not a Monte Carlo convergence benchmark. A Box/Gaussian footprint or a different
source-size policy would be a separately named experiment.

Stored quilt cameras stay in normal order. Only the interlacer reverses them.
For direct rendering, the profile is reversed and the view mode is discrete.
Quilt rendering has its existing tile aspect 372/682; native direct uses panel
aspect 1440/2560. This is not a matched-ray equivalence comparison. The earlier
QuiltNearest experiment remains the evidence for matched-ray equivalence.

The optical constants are existing Go defaults, not measured per-device values.
Camera-space meters are not physical depth relative to a real display without
a world/display scale mapping.

## Disparity and position

Disparity is specified in **quilt pixels per adjacent nominal view**, even when
only the direct branch is enabled. This preserves the preceding proposal and
existing projection convention. It is a unit choice, not a requirement to
render a quilt. Native direct disparity is larger by 2560/682 = 3.753665689.

For camera-space depth Z, convergence Z0, adjacent spacing b, and focal length
f in the selected image's pixels:

```
d = f*b*(1/Z0 - 1/Z)
Z = 1 / (1/Z0 - d/(f*b))
x(v) = W/2 + f*X/Z + d*(v - 32.5)
y(v) = H/2 - f*Y/Z
```

Pixel centers use image-edge coordinates, with common RGB centers at i+.5.
The reference is the saved aligned point at depth 1.5 m. For each new depth,
set X = X_reference * Z/1.5 and Y = Y_reference * Z/1.5. This keeps X/Z and Y/Z,
and therefore the central-camera projection, fixed. Leaving world X/Y fixed
would add a position change to the depth sweep.

| Disparity (quilt px/view) | Depth (m) |
|---:|---:|
| -4 | 0.950751323 |
| -2 | 1.060933057 |
| -1 | 1.126189618 |
| -0.5 | 1.161923801 |
| -0.25 | 1.180654991 |
| 0 | 1.200000000 |
| 0.25 | 1.219989505 |
| 0.5 | 1.240656258 |
| 1 | 1.284164011 |
| 2 | 1.381024478 |
| 4 | 1.626368187 |

The additional `reference` case is Z=1.5 m, d approximately 3.051575113. It is a
regression control, not another row silently averaged into the sweep. There
are 12 cases, 24 jobs with direct-only output, or 48 jobs with quilt comparison.

The first version uses the existing aligned X/Y phase only. Its conclusions
are local to that placement. Fractional-phase and display-position sweeps are
future distinct factors; do not claim spatially invariant display response.

## Exact assignment and measurements

Direct analytic assignment for each view v and channel c:

```
x = floor(projectedX(v) - (c+.5)/3 + .5)
y = floor(projectedY(v))
keep only if calibratedReversedView(x,y,c) == v
```

Do not search farther for an address selecting the desired view. Ties go to the
larger index. A channel's nearest-sample cell is one panel pixel wide, not a
physical one-third-pixel stripe integration. Calibrated phase uses the existing
staged FP32 arithmetic; geometric projections use FP64.

Optional analytic quilt assignment selects one common RGB pixel per view,
then applies nearest panel-to-quilt lookup. It is evaluated sparsely without
allocating an atlas. The rendered quilt branch does render the source atlas;
its output is converted with the same nearest lookup and view selection.

For each positive output component, retain x, y, RGB channel, value, selected
camera, physical subpixel center, source ray coordinates, ideal projection, and
horizontal/vertical residual. Every branch/route has separate summaries:

- Lit subpixels/pixels and per-channel counts.
- Per-view/channel stored-value sums and missing-view fraction.
- Weighted centroid residual, RMS residual about zero, and horizontal standard
  deviation about the residual centroid. These have different meanings.
- Raw total values and unnormalized counts; no exposure normalization between
  analytic, finite-source or quilt/native results.

Direct residuals are measured in native panel pixels. Quilt residuals use the
selected source pixel in quilt tile pixels. Their numerical widths must not be
pooled. Intended disparity is removed before measuring spread. Empty responses
are valid observations: counts are zero and centroid/width are null, not NaN or
an artificial zero width. FWHM is omitted because sparse multi-peak signals do
not have a reliable single FWHM.

Each result includes three plots: panel x versus selected view, per-view RGB
coverage, and residual x versus selected view. The native-resolution panel PNG
is already interlaced; do not interlace it again for physical presentation.

## Preparation and execution

Use Python with NumPy, Pillow and Matplotlib. This machine has these in
`C:/ProgramData/anaconda3/python.exe`. The worker uses Falcor's bundled Python.
No OpenEXR installation is necessary: the worker reads back the accumulated
texture and saves exact linear FP32 data in `linear.npz`, outside the timed loop.
The array key is `rgb`; load with `numpy.load(path, allow_pickle=False)['rgb']`.

From the workspace root in PowerShell:

```powershell
$psfPython = 'C:/ProgramData/anaconda3/python.exe'
$psfController = 'Falcor/tests/light_field/psf_disparity_sweep.py'
& $psfPython -B $psfController plan
& $psfPython -B Falcor/tests/light_field/test_psf_disparity_sweep.py
& $psfPython -B benchmarks/manage.py allocate psf-disparity-sweep --project falcor9
# Set this to the exact NEW_BENCHMARK_DIRECTORY returned by allocate:
$psfRun = 'D:/Falcor9-Benchmarks/psf-disparity-sweep/<allocated-timestamp>'
& $psfPython -B $psfController prepare --out $psfRun
# Add --with-quilt to prepare only if the optional quilt comparison is desired.
```

`plan` prints settings and case geometry without writes. `prepare` freezes the
protocol, configuration, scene, controller, worker, historical references and
one private verified runtime on D:. It also creates a report showing all jobs
pending. It never launches a renderer or starts the analytic sweep.
It also reproduces the historical analytic direct control under `validation/`
to check capture/report generation; this is labeled a CPU regression, and no
campaign job is marked complete by it.

The following are **later execution commands**, not preparation:

```powershell
& $psfPython -B "$psfRun/code/psf_disparity_sweep.py" analytic --out $psfRun --case reference
& $psfPython -B "$psfRun/code/psf_disparity_sweep.py" analytic --out $psfRun
# Obtain user authorization to launch Falcor before these two commands:
& $psfPython -B "$psfRun/code/psf_disparity_sweep.py" render --out $psfRun --case reference --execute
& $psfPython -B "$psfRun/code/psf_disparity_sweep.py" render --out $psfRun --execute
& $psfPython -B "$psfRun/code/psf_disparity_sweep.py" status --out $psfRun
```

Full branch execution puts the regression case first and stops on failure.
Selecting a non-reference case requires that branch's regression to have passed.
`--execute` prevents accidental renderer launch; it is not a substitute for user
authorization. No rendering was authorized by the design/preparation request.

Each job writes to a new numbered attempt directory. A verified completed job
is skipped on repeat execution. Failed attempts remain intact. Editing a
prepared input is rejected; allocate a new run for revised settings. A complete
campaign requires all frozen expected jobs, valid capture hashes, job-plan
hashes, and analysis artifacts. One worker marker is insufficient.

## Evidence, storage and validation

All new runtime files, caches, captures and large scratch output are on D:.
Preparation and execution refresh the catalog before and after activity. Old
input paths are preserved. The controller verifies the historical runtime's
binary/shader hashes before and after copying; it records the parent manifest
and source provenance, without attributing today's workspace edits to old
binaries. Expected effective renderer properties, seeds, camera/source settings,
timing definitions, and per-job capture hashes are retained.

If a historical runtime has a `DLL_ARCHIVE.json` marker, preparation verifies
the archive manifest and ZIP hashes, resolves only the missing DLLs belonging
to that runtime, and restores them into the **new private copy**. Each restored
file must match its historical runtime hash and archive size. It never restores
in place, executes a marker's command, substitutes a different binary version,
or changes the old run. The restored private runtime is then checked against
the original complete runtime manifest and given full-file hashes of its own.

The plan reserves an 8 GiB campaign budget plus 4 GiB of free-space reserve and
the runtime copy during preparation, and requires at least 8 GiB free at job
boundaries. These are conservative guards, not measured future usage. There is
no C: fallback, automatic cleanup, or additional runtime copy for each depth.

CPU acceptance checks:

- Reproduce the entire historical analytic masks: 6 direct lit subpixels and
  48 quilt-nearest subpixels, including exact SHA-256 masks.
- Independent full-panel gather agrees with sparse assignment.
- Projection agrees with camera-to-point/convergence-plane construction.
- Depth/disparity inverse and fixed central projection hold on both lattices.
- View reversal, edge lookup, empty-response metrics, invalid configurations,
  explicit renderer gate, and corrupt-output/resume handling are tested.

Later rendered acceptance checks:

- Effective options and sample schedule match the frozen job; scene has one
  emissive material and no camera aperture.
- Readback dimensions, finite binary radiance and NPZ round-trip are correct.
- The reference case reproduces the historical direct PNG exactly (31 lit
  subpixels). With quilt comparison, the converted reference also matches the
  saved nearest-converted image (51 lit subpixels). These PNGs are binary 0/255,
  so their decoded values are exact references despite their preview format.
- All new depth cases retain their own evidence, even if the source is missed.

This design has no GPU-validation claim until the reference worker is actually
launched with user authorization. The reference PNGs, CPU masks, and renderer
outputs are different evidence types and remain labeled as such.

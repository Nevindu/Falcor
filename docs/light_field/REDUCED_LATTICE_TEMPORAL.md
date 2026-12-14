# Discrete-camera temporal lookup and general camera motion

This opt-in Point mode selects one previous-frame reservoir using a bounded
reduced-lattice search. It uses the existing uniformly spaced `DiscreteNominal`
cameras and retains the current ReSTIR path shifts, Jacobians, visibility and
BSDF evaluation, pairwise MIS, and history cap. It is an adaptation inspired by
SSAT's continuous relaxation and lattice search, not an implementation of SSAT's
temporal reconstruction or its Gauss–Newton solver.

## Enable

Load `scripts/ReSTIRPTLFReducedLattice.py`. The preset enables general camera
poses on the Go calibration. Existing presets and default behavior are unchanged.
For an existing graph, preserve its other settings and update these fields:

```python
pt = g.getPass("PathTracer")
lf = dict(pt.properties["lightFieldOptions"])
lf.update(representation="DirectInterlaced", filter="Point",
          interlacedViewMode="DiscreteNominal", interlacedSpatialMode="Native",
          repurposing=False, interlacedReuseTarget="OwningChannel",
          temporalLookup="ReducedLattice", temporalLatticeMetric="Profile",
          temporalCameraMotion="General")
restir = dict(pt.properties["reSTIRPathTracingOptions"])
restir.update(useTemporalResampling=True, temporalUpdateForDynamicScene=False)
pt.set_properties({"lightFieldOptions": lf, "reSTIRPathTracingOptions": restir})
```

| Setting | Meaning |
| --- | --- |
| `temporalLookup="ReducedLattice"` | A 12-candidate seed, optional discrete Profile refinement, then one historical reservoir load. |
| `temporalLatticeMetric="Profile"` | Existing profile whitening score, `lengthSquared(L^-1 * delta)`. Default for controlled comparison. |
| `temporalProfileRefinement=True` | Default: refine Profile candidates using quantization bounds, with at most 96 total scoring calls. Set False to reproduce the original 12-candidate approximation. SpatialAngular is unaffected. |
| `temporalLatticeMetric="SpatialAngular"` | Squared distance after scaling physical horizontal subpixels by `3*temporalSpatialSigma`, rows by `temporalSpatialSigma`, and view units by `temporalAngularSigma`. |
| `temporalLatticeMetric="SSATSpatialAngular"` | SSAT RGB manifold distance: horizontal encoded stripes and vertical rows both divided by `temporalSpatialSigma`, views by `temporalAngularSigma`. Set sigma values to 6 and 1 to match the frozen SSAT Quality distance. Keeps the fast <=12-candidate search and one donor; does not implement SSAT interpolation/reliability weights or four-tap reconstruction. |
| `temporalCameraMotion="Horizontal"` | Existing horizontal-only camera policy; use first to isolate the lookup change. This remains the global default. |
| `temporalCameraMotion="General"` | Translation along all axes and yaw, pitch, and roll, for static geometry and fixed intrinsics. |

For an exhaustive reference, use `temporalLookup="Exhaustive"` with Profile,
or `temporalLookup="ExhaustiveSpatialAngular"` with SpatialAngular. The
`temporalLatticeMetric` option affects ReducedLattice only. Keep the camera
policy, scene, metric, sigmas, and all other settings matched between comparisons.
The existing global lookup default remains `Exhaustive`.

### Sequential TS3A3 integration

Nominal EPIDirect rank tiles support a three-slot spatial prefix with
`rounds=2`, `epiDirectSpatialRounds=1`, and both `epiNeighbors=3` and
`spatialNeighbors=3`. Retain `angularNeighbors=0`: the final EPIDirect round
uses the three `epiNeighbors` slots. SameViewRect defines S3 and the nominal
EPI band defines A3. General-motion lookup remains full-sampling Point
DiscreteNominal with either OwningChannel or LuminanceRGB targets. LuminanceRGB
uses `reuseSchedule="Direct"` and `initialRISTarget="Luminance"` as usual.

After temporal reuse dispatches, the first spatial round reads temporally
updated reservoirs for both its central target and its donors. The earlier
OwningChannel path still read immutable fresh donors, although its central
target had passed through T; that was not the requested sequential TS3A3
dataflow. The common-RGB path already selected the temporal donor bank.
`firstSpatialRoundUsesTemporalSources` exposes this condition in diagnostic
statistics. The first frame after a reset still uses fresh initialization.

The renderer also accepts nominal EPIDirect spatial reuse with discrete
temporal lookup for either reuse target; the older continuous/common-RGB path
is unchanged. Matching three-slot prefixes are restricted to nominal rank tiles;
the existing six-slot modes retain their prior behavior.

## Address generation

The continuous camera coordinate is a centered view number `v`. Its physical
aperture displacement is `viewSpacing*v`; no change of camera units is needed.
For OwningChannel, integer coordinates `n=(x,y)` represent a logical panel
pixel and row, with physical subpixel coordinate `3*x+c`. For LuminanceRGB,
`x` directly represents any physical stripe, with coordinate `x` and no fixed
channel offset. Write these as `stride*x+carrier`, where `(stride,carrier)` is
`(3,c)` or `(1,0)`, respectively.

Within phase period `m`, the continuous relaxation passes through the centers of
the discrete view bins:

```
phase = (stride*x + carrier + 3*tanTilt*y - offset) / lineCount
v_relaxed = sign*viewCount*(phase - m - 0.5)
sign = reverseViews ? -1 : +1
```

Actual camera rays and final scores still use the existing quantized camera
centers. A one-view calibration has `v_relaxed=0`.

When options/calibration change, the CPU computes the two-dimensional quadratic
metric, affine projection coefficients, a Gauss-reduced integer basis and its
inverse, plus Profile refinement constants. The shared data occupies 96 bytes. This does not allocate a per-pixel
lookup table or perform reduction inside each GPU lookup.

For each query the shader:

1. Returns the exact target immediately for an identical calibrated center.
2. Finds the closest phase period and its two neighbors.
3. Computes a relaxed optimum for each branch, projects to its phase strip,
   and clamps to the finite search window.
4. Checks the four surrounding integer corners in the reduced basis, discards
   out-of-window candidates and duplicates, and scores actual discrete centers.
5. For Profile with refinement enabled, checks the additional candidates admitted
   by the quantization bounds described below.
6. Selects the lowest score, using lower target ID to break ties. Invalid or
   empty queries contribute no historical donor; the current fresh sample remains.

The physical window retains the existing search extent: horizontal half-width
`max(4, 2*lineCount/3)` logical pixels and vertical half-width 8 rows, clipped to
the image. At the Go pitch this is approximately 12.30 pixels horizontally.
Selection never reads historical weights, radiance, or shift success. Only the
winning reservoir is subsequently loaded.

The original seed is a **bounded approximation**, not an exact closest-lattice or exhaustive
discrete search. Quantized views, phase seams, and finite-image clipping can
change the winner. There is no hidden exhaustive fallback. The candidate budget
does not include the unchanged primary localization ray or forward/reverse
path-shift work.

### Quantization-bounded Profile refinement

The smooth relaxation can misrank discrete cameras, particularly with Profile's
interlacing shear. The refinement starts with the seed's best score and bounds
the angular residual of every candidate within a phase period. Quantization
adds at most half a view, enlarged for the explicit floating-point calibration
rounding. Residual variation from a filter that does not exactly match the
interlacing slope is also included.

If `r` is the relaxed normalized angular residual and `e` bounds its possible
variation, `max(0, abs(r)-e)^2` lower-bounds that period's angular score. Subtract
this from the current best score to obtain a spatial ellipse. Only integer
addresses inside that ellipse, the expanded phase strip, and the original
finite window need actual discrete scoring. Rows and columns outside these
bounds are never calibrated. The score, tie break and selected reservoir are
unchanged in meaning; this changes only candidate generation.

The refinement stops at 96 total scoring calls (including the seed and any
repeated addresses). It retains the seed for windows larger than 4,096 addresses
or spanning more than 16 phase periods, or if the seed is invalid. These guards
mean it remains bounded and is not an exact-search guarantee for every possible
calibration/input. Ordinary Go queries stayed well below the cap in validation.
An identical camera center still returns immediately after one score.

## General camera motion

The unchanged-camera path returns the current target center directly. Otherwise
the current nominal ray supplies a deterministic primary hit or background
direction, independently of the current and historical reservoir samples.

For a surface hit, intersect the ideal ray line through that world point with
the previous camera's aperture plane. Project that intercept onto the previous
horizontal aperture segment and clamp to its endpoints. Re-aim from this legal
origin at the same surface point, and analytically invert the previous camera
model to obtain the lookup query. For a miss, retain the nominal aperture view
and the world-space direction. No iterative camera solve is used.

The previous query origin may lie between discrete cameras: it is a continuous
proposal location used to select a real discrete target. Under general motion,
projection onto a one-dimensional aperture cannot preserve every ideal ray.
It is therefore not a guarantee of surface visibility or exact ray equivalence;
the existing path shifts and visibility checks remain responsible for transport.

Both the host history-reset policy and temporal-dispatch gate accept the new
motion policy. Nonfinite or degenerate cameras, changed intrinsics, scene or
lighting edits, option changes, and geometry changes invalidate history. General
mode also conservatively resets on `SceneGraphChanged`. Individual behind-camera,
nearly parallel, nonfinite, or off-image projections reject history for that target.

## Scope and validation

This lookup requires native DirectInterlaced, Point, DiscreteNominal, and full
sampling (`repurposing=False`). Both OwningChannel and LuminanceRGB reuse targets
are accepted. The initial OwningChannel-only guards were removed on 2026-12-09;
the existing common-RGB temporal merge is used without changes to shader math.
LuminanceRGB now automatically builds the ReducedLattice basis over every
physical stripe (R, G and B). OwningChannel retains its same-channel logical-pixel
basis. Candidate eligibility follows the reuse target; no additional option is
needed. Both variants keep the same physical-coordinate distance metric, at most
12 seed candidates, and one selected historical reservoir. Profile refinement
uses the corresponding candidate lattice and retains its 96-score cap.
`temporalLatticeAllChannels` in the runtime statistics exposes the effective choice.
The earlier frozen temporal benchmarks retain the former same-channel behavior;
they must not be presented as results of this all-channel implementation.
Filtered reconstruction, Continuous cameras, repurposing,
and moving geometry are outside this mode. Quilt behavior is unchanged.
Non-Go valid calibrations can precompute a basis; the GPU comparison fixture
currently uses Go, so arbitrary calibrations have less coverage.

Focused tests are `LFTemporalLatticeTests.cpp` and `LFTemporalMotionTests.cpp`:

- CPU validation covers option rejection/serialization, metric changes, both
  view orders, positive/negative/zero tilt, basis reduction and inverse, a
  half-integer reduction tie, and camera-pose versus intrinsics policy.
- D3D12 compute tests compare donor scores against the appropriate same-channel
  or all-channel exhaustive oracle, check in-window addresses, cross-channel
  exact/near matches, receiver-channel independence, cardinal identity, finite guards, and the
  seed/refinement candidate bounds. They separately compare projection with an independent
  off-axis camera-space oracle for x/y/z translation, yaw/pitch/roll, combined
  poses, hits/misses, several depths and aperture endpoints.
- A compile-only test builds the production localization, lookup, collect,
  forward/reverse shift and gather variants, including split profiling. It
  does not dispatch scene rendering.

The deterministic Go query fixture uses seed 1977, 2,057 valid queries including
edges and view/phase seams, plus three nonfinite/extreme cases. Both view orders
and angular sigmas 0.5 and 2 are checked. Spatial sigma is 3 logical pixels.
Initial D3D12 results:

| Metric | Same donor as exhaustive | Empty valid queries |
| --- | --- | --- |
| Profile, original seed (`temporalProfileRefinement=False`) | 1,296–1,304 / 2,057 (about 63%) | 0 |
| Profile, refined | 2,057 / 2,057 (100% in both view orders) | 0 |
| SpatialAngular | 1,955–2,006 / 2,057 (about 95–98%) | 0 |

These numbers describe address agreement for synthetic queries, not rendering
quality or temporal acceptance. The two metrics define different
objectives, so their scores are not directly comparable. These synthetic tests
alone did not establish rendering quality or whole-frame performance. The
Cornell measurement below adds one scene/trajectory comparison; general
convergence, other scenes/calibrations and Vulkan remain unvalidated.

The refinement also matched all 196,608 fresh GPU queries across six cases:
native Go in both view orders, a 31x29 image, a 3840x2160 image, negative tilt,
and a 48-view zero-tilt calibration with a different pitch/offset. These include
image edges and phase/view-bin seams. Native Go averaged 15.8 scoring calls
(maximum 42); the largest maximum across the six cases was 55. The original
2,057-query fixture averaged 15.7 calls, maximum 34 across both view orders.

An isolated D3D12 lookup microbenchmark on the NVIDIA RTX PRO 6000 Blackwell
Workstation Edition measured the following medians per 1,048,576 queries:

| Synthetic query workload | Seed only | Refined Profile | Exhaustive Profile |
| --- | ---: | ---: | ---: |
| Independent screen/view coordinates | 0.32 ms | 1.35 ms | 10.50 ms |
| Perturbed existing target centers | 0.32 ms | 0.64 ms | 10.49 ms |

The refined timed kernels matched all exhaustive outputs in both workloads
(65,536 unique queries repeated 16 times per dispatch). This is about 7.8x and
16.4x faster than exhaustive address search, while slower than the original
approximate seed. It excludes localization rays, reservoir reads, path shifts,
and rendering; no whole-frame or image-quality conclusion follows.

Evidence, frozen runtime, hashes, settings, raw timings, fixtures and outputs:
`D:\Falcor9-Benchmarks\discrete-profile-refinement\20261208T184757007396Z\trial-20261208T185430451Z`.
Reproduce with `tests/light_field/run_temporal_profile_refinement.ps1` against a
fresh D: allocation, then `tests/light_field/report_temporal_profile_refinement.py`.
This trial's frozen runtime shaders are archived in `runtime-shaders.zip` after
per-file SHA-256 verification to reduce exFAT allocation overhead; restore them
as recorded in `runtime-shaders-archive.json` before rerunning that executable.
The current runner checks allocation-unit-aware free space before copying a new runtime.

### Cornell TS3A3 general-motion rendering (2026-12-08)

The explicitly authorized comparison used the established fully diffuse Cornell,
emission-only ceiling light, native 1440x2560 Point DiscreteNominal cameras,
66 views at 18.409167 mm/view, full sampling and OwningChannel reservoirs.
T feeds S3 (SameViewRect +/-116 subpixel addresses, +/-37 rows), then A3
(nominal rank tiles +/-4 views, +/-1 row, +/-8 logical pixels). One initial
tree per physical subpixel, Hybrid shifts, six bounces, history cap 20;
normal/depth gating, no refill, separate primary emission, DI reused, RTXDI off.

The 64-frame sequence has 16 stationary frames, 40 moving frames, and an
eight-frame hold. Motion combines xyz translation (30,20,-25 mm) and
yaw/pitch/roll (1.2,-0.8,1.5 degrees). Eight paired seed trajectories and four
moving checkpoints use independent 4096-SPP references (two 2048-SPP halves).
The hold checkpoint shares the final moving pose/reference. Timing is the
median of three process medians over the 40 moving frames, profiler off,
CPU wall time around renderFrame plus device.wait, with capture/readback,
camera/seed assignment, initialization and disk IO excluded.

| Lookup | Total frame ms | Moving RGB RMSE | Moving relative RMSE | Hold relative RMSE |
| --- | ---: | ---: | ---: | ---: |
| Refined Profile | 45.8308 | 0.168918 | 0.399358 | 0.185824 |
| Exhaustive Profile | 154.2730 | 0.168918 | 0.399358 | 0.185824 |
| Fast SpatialAngular | 41.8090 | 0.117167 | 0.207693 | 0.182629 |

Relative RMSE uses the linear per-channel denominator R + 0.01 mean(R);
aggregation averages squared errors across seeds/checkpoints before taking
the root. All 40 paired quality images and eight validation images were
bitwise identical between refined and exhaustive Profile. Refined Profile
reduced full-frame time by 70.3% (3.37x faster). Fast SpatialAngular was a
further 8.8% lower in frame time, with 30.6% lower RGB RMSE and 48.0% lower relative RMSE
while moving. Its paired relative-RMSE ratio against Profile was 0.5201,
95% paired bootstrap interval [0.5124,0.5276]. This is evidence for this
scene/trajectory, not a guarantee about other scenes or glossy transport.
SpatialAngular here is the existing <=12-candidate method with sigma_s=3
logical pixels and sigma_v=0.5 views, not exhaustive SpatialAngular.

All three methods retained history at every moving diagnostic checkpoint;
the first spatial round used temporal donors. The matching three-slot prefix,
nominal EPIDirect temporal guard and first-spatial-round donor-bank fixes were
applied equally to all arms. Reference-noise estimates were below 0.45% of
moving RGB MSE and below 1.26% of moving relative MSE. A competing renderer
started about 51 seconds after all timing completed; unfinished quality work
waited for its controller. No quality-run timings enter the table.

User-approved E: evidence (D: was nearly full):
`E:\Falcor9-Benchmarks\cornell-temporal-profile-ts3a3-general\20261208T194611285186Z`.
See REPORT.md/results.json, comparison.png, frame-comparison.png, the frozen
runtime/source hashes, per-job settings and completion evidence. Reproduction
controllers are `tests/light_field/benchmark_temporal_profile_ts3a3.py`,
`render_temporal_profile_ts3a3.py`, `report_temporal_profile_ts3a3.py`, and
`plot_temporal_profile_ts3a3.py`. New rendering still requires authorization.

The refinement revision built both Release targets and passed 11 selected tests:
the original lattice comparison, new stress comparison and timed-kernel check,
three CPU option/basis/camera checks, production shader compilation, two general
projection checks, and discrete/generic temporal-domain regressions. The compile
test still covers 18 production variants. These results supersede the original
seed's agreement figures when refinement is enabled.

Build targets are `FalcorTest` and `PathTracer` (Release). On this workstation,
the installed MSVC PDB manager mismatch required process-local `_CL_=/Z7` and
`_LINK_=/DEBUG:NONE`; no project or system compiler configuration was changed.
On 2026-12-08 both targets built, and all 13 selected checks passed (four CPU,
nine D3D12). These include seven new tests plus the existing discrete options,
discrete temporal domains, generic temporal domains, interlaced/quilt camera,
and fast calibration regressions. The production compile test covers 18 shader
variants. XML reports and stdout are in `tmp/LightFieldTemporal*.xml` / `.log`,
`tmp/LightFieldDiscreteNominal*.xml` / `.log`, and
`tmp/LightFieldCamera*.xml` / `.log`.

When rerunning, CPU tests require no `--device-type` filter. GPU test display
names include a device suffix, so use the plain test-name prefix with
`--test-case`, not an end-anchored expression. Verify nonzero test counts in
the XML report; the test runner returns success even if no tests match.

New benchmark runs must follow the workspace `AGENTS.md` storage rules and
require renderer authorization separately.

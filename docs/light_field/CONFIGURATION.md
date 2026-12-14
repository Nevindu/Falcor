# Light-field PathTracer configuration

Load one of the following Mogwai scripts, then load a scene. Each script sets the
native framebuffer dimensions. The output is linear HDR, with an accumulation
pass for inspection; interlaced RGB components represent separate physical targets.

| Representation | Conventional point PT | Conventional area PT | ReSTIR point | AreaReSTIR |
| --- | --- | --- | --- | --- |
| 1440 × 2560 interlaced | `PathTracerLF.py` | `PathTracerAreaLF.py` | `ReSTIRPTLF.py` | `AreaReSTIRLF.py` |
| 4092 × 4092 quilt | `PathTracerQuiltLF.py` | `PathTracerQuiltAreaLF.py` | `ReSTIRPTQuiltLF.py` | `AreaReSTIRQuiltLF.py` |

Scripts are in `scripts/`. They use the profile in
`data/light_field/looking_glass_go.json`. The profile retains the original schema,
horizontal RGB ordering, phase arithmetic, reversed views, and convergence convention.
Quilt view zero occupies the bottom-left tile. Quilt dimensions must divide evenly
by its grid; smaller test atlases such as 88 × 48 are supported.

### Discrete interlaced temporal lookup

`ReSTIRPTLFReducedLattice.py` enables Point DiscreteNominal cameras, a bounded
reduced-lattice temporal lookup with discrete Profile refinement, and general camera translation and
rotation for static scenes with fixed intrinsics. It uses full sampling and
OwningChannel reuse. Existing presets retain their defaults. See
[configuration, algorithm, and validation limits](REDUCED_LATTICE_TEMPORAL.md).

### Point quilt temporal reuse

`ReSTIRPTQuiltLF.py` enables per-view `RG32Float` motion vectors and rigid
triangle-mesh animation through `temporalUpdateForDynamicScene=True`. Vectors
are generated during primary tracing and temporal lookup stays within the same
view. Forward and reverse temporal mappings refresh transport using Falcor's
previous-scene machinery. Deformation, material/light edits, and unsupported
geometry changes reset history. Interlaced and filtered-quilt behavior is unchanged.
See [motion conventions, supported changes, and validation](QUILT_DYNAMIC_TEMPORAL.md).

### Quilt EPI disk reuse

The two quilt ReSTIR presets use `neighbors="QuiltEPIDisk"`. Each target draws
**six total proposals** from spatial disks centered on its nominal depth-guided
EPI correspondences. `spatialRadius` is the disk radius in per-view tile pixels
(default 30). `quiltViewCount=0` selects all calibrated views (66 for Go); an
explicit count from 1 through 66 selects a contiguous window around the target
view. The window shifts at either endpoint to retain the requested count, and
includes the target view. An even count has one extra lower-index view before
endpoint adjustment. A count of one gives same-view disk reuse.

```python
pt = g.getPass("PathTracer")
lf = dict(pt.properties["lightFieldOptions"])
lf.update(neighbors="QuiltEPIDisk", spatialRadius=8.0, quiltViewCount=66,
          epiGuided=True, angularRefill=False, repurposing=False, rounds=1)
pt.set_properties({"lightFieldOptions": lf})
```

The sampler uses Falcor's existing 8,192-entry unit-disk offset texture and a
random starting index. Six randomized angular strata cover the view window;
their cyclic assignment to disk samples is randomized independently. At 66 views,
each proposal selects one view from an 11-view stratum. All six proposals have
uniform marginal view distributions; there is no reserved same-view quota.
The EPI center is rounded to the nearest tile pixel (`floor(center + 0.5)`), then
the disk offset uses Falcor's truncation toward zero. View reversal is applied to
the disparity displacement. The measurement filter and path-shift estimator are
unchanged, including Box/Gaussian samples and temporal history.

Out-of-tile samples remain invalid, without clamping or retry. Duplicate and
self proposals remain six fixed slots. Forward/reverse shifts, pairwise MIS,
and the central contribution retain the existing quilt normalization. Selection
never inspects reservoir weights, radiance or shift success. `spatialNeighbors`,
`angularNeighbors` and `angularRadius` do not control this mode. Keep the default
`jointPoolBuilder="Analytic"` and `jointNeighborSelection="RankedPool"`; the disk
sampler performs direct addressing and does not build either a ranked pool or
a spatial search index. Quilt still requires one round and repurposing OFF.

Radius and view count are also exposed in the **Quilt EPI disk reuse** UI group.
Changing either through the UI or properties resets history. Interlaced modes
and presets retain their existing selectors and defaults.

With `quiltPureEPI=true`, the selector instead draws up to six distinct other
views uniformly from **all in-bounds EPI projections across the calibrated array**.
The set is computed per pixel from its nominal depth guidance. `quiltViewCount`
and `spatialRadius` are ignored in this mode and hidden in the UI. Fewer than six
eligible views leave empty slots with the existing canonical compensation;
there is no spatial fallback or visibility filtering during selection. See
[Pure EPI details and historical benchmark](QUILT_PURE_EPI_BENCHMARK.md).

Focused checks: `FalcorTest --device-type d3d12 --test-case LightFieldQuiltDisk`
and `python tests/light_field/validate_quilt_disk.py --output <fresh-directory>`.
Run the same GPU tests with `--device-type vulkan`; run the CPU option test
without a device filter (`--test-case LightFieldQuiltDiskOptions`). The render
driver exercises Point, Box, both Gaussian filter modes, temporal motion, option
resets, and Direct/Compact/Fused scheduling. Constant-emitter cases check known
unit green radiance and strict transport counters. Cornell cases check rendering
and selected-neighbor support, with strict transport validation disabled.

The initial strict 352 × 192 Cornell/Point probe on 2026-10-22 failed the existing
FP32 transport checks: 2/3/0 initial identity failures over three frames and
20/19/0 reuse inverse failures. A matching **reuse-disabled control** reproduced
the 2/3/0 initial identity failures. Tolerances and production transport were not
changed. These records are retained under `build/lf-quilt-epi-disk/validation/`
and `build/lf-quilt-epi-disk/transport-control/`; they do not constitute strict
Cornell convergence acceptance. See also [FP32_PERFORMANCE.md](FP32_PERFORMANCE.md).

The follow-up investigation localized all 39 inverse failures to those same five
initially failing paths: returning to the source reproduced its failed identity
integrand exactly. All five connect the Cornell back wall to a side wall near a
corner, with segments only 6.53e-5 to 1.96e-4 world units long. Three have nonzero
integrand discrepancies (up to 0.174%) despite identity Jacobians of one; the
fresh and reconstructed ray origins match exactly, but the sampled directions
and directions reconstructed from stored FP32 endpoints differ. Two return zero
because the **actual visibility query hits the intended destination triangle**:
the hit distances are 0.9986913 and 0.9987457 times the reconstructed segment
length, inside the existing 0.999 cutoff. These are short-segment reconnection
problems, not glass paths or a quilt candidate-addressing failure.

Same-view-only disk reuse still produces 5 initial and 34 inverse failures.
FP64 geometry-factor or GGX intermediates retain the original 5/39 failures;
FP64 position reconstruction, alone or with both other changes, leaves 3/26.
Position storage remains FP32, so increasing intermediate precision alone does
not resolve the forced-Reconnection case. Robust endpoint visibility and
consistent short-segment direction reconstruction remain possible improvements
for that mode; no tolerance relaxation, identity-copy shortcut, or production
transport change was made here.

**Mode distinction:** those probes explicitly selected `shiftMapping="Reconnection"`.
The quilt presets already use `Hybrid`, which applies roughness and bidirectional
footprint criteria when selecting a reconnection vertex, and replays the earlier
segments. The ReSTIR PT paper (Section 7.5) and course notes (Section 6.6) explicitly
defer short reconnections through random replay, with matching eligibility tests
on the source and shifted paths. Falcor uses the newer footprint-based form.
Repeating the same three-frame Cornell/Point, six-neighbor, all-66-view test with
Hybrid passed all 127,991 initial identity checks and 1,154,446 reuse inverse checks,
with zero transport failures. See `d3d12/hybrid/` in the investigation directory.
Thus this case does not establish a missing short-segment policy in the default
quilt renderer. Hybrid's forced NEE light connections have a separate exception,
so it also does not establish universal numerical robustness for every short ray.

References: [ReSTIR PT paper, Section 7.5](https://cwyman.org/papers/sig22_foundationsOfReSTIR.pdf),
[course notes, Section 6.6, equations 6.6-6.11](https://intro-to-restir.cwyman.org/presentations/2023ReSTIR_Course_Notes.pdf#page=37),
and [NVIDIA's current reconnection-criteria documentation](https://github.com/NVIDIA-RTX/RTXDI/blob/main/Doc/RestirPT.md#reconnection-criteria-and-the-footprint-threshold).

The investigation added separate `reuseInverseDiagnostics` readback (up to 32
spatial/angular failures per frame), preserving the initial diagnostic bank.
Temporal failures share its counter but currently leave empty diagnostic records.
The recorded baseline HDR remained bitwise identical after this instrumentation.
The three interlaced regression captures also retained bitwise-identical HDR
and identical per-frame statistics; see `verification.json` in the investigation.
All temporary precision and endpoint probes were restored byte-for-byte.
Reproducible readback analysis, probe scripts, shader snapshots, and results are
under `build/lf-quilt-transport-investigation/`; see its `analysis.json` and
`restoration.json`. These focused D3D12 results explain the recorded failures,
without establishing strict transport or convergence acceptance elsewhere.

The focused implementation checks passed on 2026-10-22: nine CPU option tests,
the quilt addressing/sampling tests and existing reuse-estimator oracle on both
D3D12 and Vulkan, and all eight quilt render cases. Three interlaced captures
(combined reuse, moving-camera Point, and Gaussian emitter) matched the saved
pre-change HDR pixels and every per-frame statistic exactly. Results are under
`build/lf-quilt-epi-disk/validation-v2/`; unit reports are in its parent directory.

## Properties

### Optional discrete nominal cameras

Set `interlacedViewMode="DiscreteNominal"` with `representation="DirectInterlaced"`
to place nominal cameras at `j - (viewCount - 1)/2`, using the calibrated bin and
view reversal. The Go profile supplies 66 views. `Continuous` remains the default.
The existing Point/Box/Gaussian sampler, correlated filter transform, density,
and truncation are unchanged. Only Point rays are restricted to these camera
positions; filtered rays retain continuous angular offsets, including at the
end views. There is no new angular rounding, clamping, or normalization.

Joint EPI uses discrete nominal source cameras. PrimaryHit guidance retains the
actual target filter displacement: its angular prediction is
`j_source - j_target - targetAngularJitter`. Nominal guidance uses integer view
differences. Both arithmetic and indexed lookup implement the same coordinates.
Replay and auxiliary temporal queries retain continuous filter coordinates.
Changing the option through `set_properties()` resets programs, LF reservoirs,
and geometry caches through the existing LF option-change path.

Use `scripts/AreaReSTIRLFDiscreteNominal.py` for the Gaussian joint-EPI preset.
The older `Analytic` joint selector uses its exact `Indexed` fallback in this
mode. `SSAT` supports `Race`; `PrunedRace`, `Envelope`, and `EPIDirect` retain
continuous-only inverse bounds and reject this mode explicitly.

### Property reference

The opt-in `jointPoolBuilder="EPI"` adds bounded EPI bracket lookup and distinct
weighted joint spatio-angular groups for `JointSpatioAngular` with
`jointNeighborSelection="Weighted"`. Its single `epiNeighbors` budget replaces
the separate spatial/angular counts in each round; the EPI preset uses three rounds. See
[configuration, estimator contract, comparison and validation](ANALYTIC_EPI_WEIGHTED.md)
and `scripts/AreaReSTIRLFEPI.py`. The default configuration is unchanged.

See [occupied-period skipping and uniform sampling](UNIFORM_SELECTOR_OPTIMIZATIONS.md)
for the EPI traversal optimization, production uniform PrunedRace controls and
the controlled native benchmark.

`PathTracer.lightFieldOptions` is a property dictionary. LF is disabled by default.
Use `graph.getPass("PathTracer").set_properties()` to change properties. Updating LF options invalidates
history. `useReSTIRPT=false` traces every LF target with the same camera and filter,
without grouping, repurposing, or reservoir reuse.

| LF option | Default | Meaning |
| --- | --- | --- |
| `representation` | `Disabled` | `DirectInterlaced` or `Quilt` enables LF. |
| `interlacedViewMode` | `Continuous` | `DiscreteNominal` fixes DirectInterlaced nominal cameras to calibrated bin centers; filter jitter remains continuous. |
| `calibrationProfile` | empty | Optional profile path; presets supply the bundled profile. |
| `filter` | `Point` | `Point`, `Box`, or normalized truncated `Gaussian`. |
| `cachePointPrimaryHits` | `true` | Cache the initial full-precision primary hit (including misses) for spatial shifts. Active for `Point`, temporal reuse OFF, and ReSTIR enabled, with repurposing OFF or either anchor RGB mode. Refreshed every frame and shared across reuse rounds. `AnchorRGBCopy` caches anchors only; `AnchorRGBShift` also caches non-anchor hits during destination DI for final expansion. Uses 16 bytes per cached target (168.75 MiB for every native subpixel). Set false for exact cache-off comparison. Other configurations retain primary tracing. |
| `boundary` | `LegacyClamp` | Interlaced image-coordinate clamping; `Extend` allows rays beyond the panel edge. These are different measurements. |
| `quiltFilter` | `DisplaySpatioAngular` | Coupled display filter, or the independent `Pixel2D` control. |
| `quiltGrid` | `(11, 6)` | Must contain exactly the calibrated number of views. |
| `quiltAspectRatio` | `0` | Zero derives aspect from one tile, otherwise uses the supplied positive aspect. |
| `quiltGaussianSigma` | `0.288675134595` | Standard deviation in pixels for the Pixel2D Gaussian. |
| `quiltViewCount` | `0` | QuiltEPIDisk disk mode: centered view-window size including the target view. Zero means all calibrated views; one means same-view disk reuse. Ignored when quiltPureEPI is true. |
| `quiltPureEPI` | `false` | QuiltEPIDisk: sample up to six distinct other views from all in-bounds EPI projections, without a disk offset or fixed view window. |
| `convergenceDistance` | `0` | Zero uses the profile; otherwise a positive distance in scene units. |
| `repurposing` | `true` | Random-anchor categorical ShiftedWarp; must be false for quilt. |
| `repurposingMode` | `Shift` | `Shift` retains existing per-subpixel estimators. Experimental `AnchorRGBCopy` traces and reuses one full RGB reservoir per group, then copies the anchor's final RGB components to group members. Requires repurposing ON, compact tracing, Point interlaced, luminance initial RIS, Direct SingleView disk, Analytic/RankedPool, ReSTIR and temporal OFF. Geometry gating may be SingleView or None. Separate DI is computed at the anchors and copied with the final indirect estimate. This reconstructs missing measurements and is biased relative to full-resolution LF. |
| `repurposingMode="AnchorRGBShift"` | opt-in | Uses the same compact RGB anchor reuse as `AnchorRGBCopy`, then shifts the final selected paths to group members once after all reuse rounds. Final weights include Jacobians, categorical anchor probabilities and MIS compensation for failed shifts. Only scalar indirect output is expanded; non-anchor reservoirs never enter reuse. Requires the same restrictions as `AnchorRGBCopy`, plus `sampleDI=false`. Separate DI, including primary emission and first-BSDF light hits with the original MIS weights, is evaluated at each physical target. Non-anchor DI traces stop after the first scatter and do not populate reservoirs. |
| `compactAnchorTracing` | `true` | With interlaced repurposing ON, launch fresh path tracing once per anchor group. Set false to use the full-panel dispatch for timing comparison. It has no effect with repurposing OFF or quilt. |
| `repurposeGratingUnits` | `2` | Group partition width, from 1 through 16 grating units. |
| `anchorWeights` | `(1, 1, 1)` | Positive RGB anchor masses, normalized separately within each group. |
| `neighbors` | `SpatialOnly` | `None`, `SpatialOnly`, `AngularOnly`, `CombinedSpatioAngular`, interlaced `JointSpatioAngular` or `RandomScreenDisk`, or quilt-only `QuiltEPIDisk` (default in quilt ReSTIR presets). QuiltEPIDisk draws six fixed EPI disk proposals using spatialRadius/quiltViewCount. Interlaced RandomScreenDisk samples distinct physical subpixels; set angularNeighbors=0 and use spatialNeighbors/spatialRadius. It is uniform by default and supports compatibility guiding. With repurposing ON it reuses the initialized physical-target reservoirs. See [RANDOM_SCREEN_DISK.md](RANDOM_SCREEN_DISK.md). |
| `randomDiskGuiding` / `randomDiskCandidates` / `randomDiskEarlyStop` | `None` / `32` / `true` | `PositionNormal` scores up to K distinct random disk candidates using nominal-hit compatibility, then selects distinct neighbors with exponential-key weighted sampling. Requires `neighbors="RandomScreenDisk"`; K is 1–32 and at least `spatialNeighbors`. Early stop ends sampling after more than M candidates score above 0.5. See [GUIDED_RANDOM_SCREEN_DISK.md](GUIDED_RANDOM_SCREEN_DISK.md). |
| `spatialNeighbors` / `angularNeighbors` | `3` / `3` | Up to eight candidates of each kind. Joint uses their sum, capped at eight, except EPI, which ignores both and uses epiNeighbors. |
| `spatialRadius` / `angularRadius` | `30` / `2` | Positive pixel radius / view radius from 1 through 32. |
| `epiNeighbors` | `6` | EPI-only total joint budget, 0–8; no separate spatial/angular quotas. |
| `epiSourceViewBudget` / `epiRowRadius` | `8` / `1` | EPI-only queried bins (1–64, includes owning bin) and row radius (0–8). |
| `epiSigmaX` / `epiSigmaY` | `1` / `1` | Positive finite EPI residual widths in panel pixels. |
| `epiScoreMode` / `epiDistanceCutoff` | `Gaussian` / `0` | EPI Gaussian or Uniform diagnostic; optional normalized-distance cutoff, zero disables it. |
| `epiOccupiedPeriods` | `true` | Arithmetic EPI skips empty inverse periods using immutable row/bin occupancy bits. The endpoint forward-map check and original period limit remain authoritative. False retains the arithmetic traversal oracle; Indexed remains available. Metadata rebuilds with the calibrated layout, not each frame. |
| `uniformNeighborFastPath` | `true` | Pure uniform singleton EPI and uniform PrunedRace use independent random priorities without logarithms. False retains exponential/log-space race keys for comparison. Gaussian and compatibility weights keep their weighted races. Finite-precision ties can change individual samples; each round still samples independently without replacement. |
| `epiCompatibilityAlpha` | `0` | With EPI + Uniform and repurposing OFF, blend `(1-alpha)+alpha*h(position,normal)`. Zero preserves uniform selection and disables extra geometry work. See [EPI_COMPATIBILITY.md](EPI_COMPATIBILITY.md). |
| `epiCompatibilitySolidAngle` / `epiCompatibilityNormalPower` | `0.05` / `8` | Positive finite solid angle in steradians and nonnegative finite normal exponent for EPI compatibility. Uses cached nominal geometry refreshed each frame. |
| `epiGuided` | `true` | Depth-derived EPI guidance for angular and joint selection. |
| `angularRefill` | `false` | Optional geometry-only refill of unavailable angular candidates. |
| `rounds` | `1` | One through eight interlaced rounds; quilt requires one. EPI supports this range and its preset uses three. |
| `temporalGather` | `Fast` | Area overlapping-domain gathering; `Nearest`/`Clamped` select one domain. Point always chooses one deterministic domain. |
| `temporalCandidates` | `8` | Interlaced mixture cap, from 1 through 16. Quilt Fast uses its four same-view bilinear domains. |
| `validateTransport` | `false` | Expensive GPU identity, inverse, repeated-shift, and connection-support checks. Read counters with `readLightFieldStatistics()`. |
| `cacheJointNeighbors` | `true` | EPI primary guidance is captured per frame; `epiSharedCandidates` controls sharing candidate construction/scoring across rounds. Other modes persist geometry guidance and ranked joint pools until invalidated. Weighted mode resamples choices each seed/round. Compatibility-guided modes refresh nominal-hit geometry each frame regardless of this option. |
| `jointPoolBuilder` | `Analytic` | `Analytic` and `Indexed` enumerate the existing EPI neighborhood. `SSAT` uses 63 continuous query points and local physical-subpixel gathers, requires Weighted and repurposing OFF, and uses no index. See [SSAT_QUERY_NEIGHBORS.md](SSAT_QUERY_NEIGHBORS.md). EPI uses bounded row/bin bracketing and one joint weighted draw; see [ANALYTIC_EPI_WEIGHTED.md](ANALYTIC_EPI_WEIGHTED.md). |
| `ssatGatherRadius` | `1` | SSAT-only physical-pixel radius per query, 0–7; default gives a 3×3 gather. |
| `ssatSpatialSigma` / `ssatAngularSigma` | `3` / `0.5` | SSAT-only Gaussian kernel scales in physical pixels / continuous view units, each 0.01–32. The query stencil itself is fixed at 3×3 spatial offsets and seven view offsets, with unit spacing. |
| `ssatScoreMode` | `Gaussian` | Uniform assigns weight one to each distinct candidate in the guarded query union. Requires SSAT + PrunedRace, radius-one gathers, no repurposing and no compatibility weighting. Gaussian defaults and support are unchanged. Sigmas do not weight Uniform candidates. |
| `ssatUniformSpatialStep` / `ssatUniformAngularCutoff` | `3` / `2` | Uniform-only support: X/Y offsets {-step,0,+step}, with step 1 or 3; guarded per-query angular cutoff 2 or 6 view units. Seven angular offsets {-3,...,+3} remain fixed. Defaults reproduce the archived full-X/Y uniform benchmark. |
| `ssatCompatibility` | `None` | `PositionNormal` multiplies PrunedRace's joint SSAT race weight by a nominal-hit world-position and face-normal compatibility score. Requires `ssatSampler="PrunedRace"`. See [SSAT_COMPATIBILITY_PRUNED.md](SSAT_COMPATIBILITY_PRUNED.md). |
| `ssatCompatibilitySolidAngle` / `ssatCompatibilityNormalPower` | `0.05` / `8` | Paper-based position scale and normal exponent shared by SSAT and guided RandomScreenDisk; both finite, with positive solid angle and nonnegative normal power. |
| `jointNeighborSelection` | `RankedPool` | `RankedPool` selects a uniform subset of the best 25. `Weighted` streams geometry-weighted distinct choices from eligible candidates, with up to eight retained choices (EPI uses a log-space race). With repurposing OFF, weighted modes share construction/scoring across rounds; EPI controls this via `epiSharedCandidates`. Each round keeps independent keys and selected IDs. Weighted requires DirectInterlaced + JointSpatioAngular. See [WEIGHTED_NEIGHBORS.md](WEIGHTED_NEIGHBORS.md). |
| `profileReuseStages` | `false` | Add per-dispatch GPU timers for selection (including queue construction when used), path shifts, and gather. Leave off for headline timings. |
| `measureReuseSuccess` | `false` | Diagnostic counters for forward/reverse shifts with positive Jacobian and positive shifted target. Disable during timing. |
| `reuseSchedule` | `Direct` | Same-frame LF execution. Direct addresses committed candidates without a reuse queue; Compact queues 4-byte pair/direction tokens. Both store 20-byte forward results. `Fused` queues reverse shifts and merges forward shifts locally. Optional `Auto` selects Direct for interlaced repurposing-OFF and Compact otherwise. Estimator and temporal policy are unchanged. |
| `sameViewPairing` | `Off` | For `SameViewRect`, keep the original proposals with `Off`. Use `Reference` to generate virtual-grid reciprocal proposals and evaluate both directions independently. Use `Shared` to reuse the same directed shifts between endpoints of those proposals. Applies to every same-view spatial round, including the spatial prefix configured with `epiDirectSpatialRounds`. See [implementation notes](RECIPROCAL_SAME_VIEW_PLAN.md). |
| `angularPairing` | `Off` | For a single gated nominal EPIDirect A6 pass after reciprocal spatial reuse, `Opportunistic` shares shifts with the existing selector. `CoordinatedReference` uses pair priorities and independent shifts. `CoordinatedShared`, `CoordinatedPrecomputed` and `CoordinatedCompacted` share through inline matching, separate matching or local compaction. `CoordinatedPacked`, `CoordinatedFused` and `CoordinatedBatch` successively add compressed matching, fused selection and indirect dispatch. See [angular pairing](RECIPROCAL_SAME_VIEW_PLAN.md#angular-pairing). |
| `sameViewPattern` | `Classic` | With reciprocal pairing, `Classic` uses five-row bands. `Dense` balances per-view occupancy and alternates short and wide reciprocal matchings. Both keep the physical radius limit and directional geometry tests. Changing this option changes the sample distribution. |
| `colorOnlyFinalGather` | `false` | Keep the full LuminanceRGB conditional color sum and skip sampling and storing the final angular reservoir. Requires temporal reuse off. See [reservoir lifetimes](RECIPROCAL_SAME_VIEW_PLAN.md#reservoir-lifetimes). |
| `fusePointInitialization` | `false` | With temporal reuse off, normalize singleton centers on demand in the first grid round and omit one reservoir bank. Can be combined with `colorOnlyFinalGather`. |
| `sameViewGather` | `Pull` | With `Shared`, `Pull` reads the paired forward result at gather time. `Scatter` writes the reverse MIS scalar into the paired slot during shifting. `Reference` always evaluates both directions independently. Keep `Pull` and `Classic` when pairing is `Off`. |
| `stochasticReverseSamples` | `0` | Exact reverse MIS by default. Set to `1` or `2` to sample up to that many reverse terms in **each** spatial and angular round. Requires DirectInterlaced Point, no repurposing, Direct execution, JointSpatioAngular with EPIDirect, and transport validation off. Incompatible with final-fork and variance diagnostics. Temporal reuse is unaffected. |
| `stochasticReverseRound` | `0` | Applies the reverse sample budget in every LF reuse round. With a nonzero budget, set a one-based round number to apply it just in that round. Other rounds evaluate all reverse terms. Reciprocal spatial pairing allows a budget only on an explicit EPIDirect round after the spatial prefix with `angularPairing="Off"`. Use round 3 for SSA6. |

For stochastic reverse MIS, all K post-gate donor slots retain their forward shifts, confidence and original pairwise weights. Sample m = min(K, budget) slots uniformly without replacement using a separate stream. Multiply the sum of their completed reverse compensation terms by K/m, leaving the central base term and K+1 divisor unchanged. A failed forward proposal remains a slot. With no donors the input passes through. The expected weighted contribution of the merge is preserved conditional on its input, but its variance and reservoir winners can change.


The existing `reSTIRPathTracingOptions` remains authoritative for `shiftMapping`,
`useTemporalResampling`, and `maxHistoryLength`. Ordinary screen-space spatial
options do not select LF neighbors. Presets use Hybrid, Compact scheduling,
TinyUniform sampling, one sample per target, equal bounce limits of six, and a
history cap of twenty. Point presets use nominal rays; area presets use the
calibrated Gaussian. Both retain spatial, angular, and temporal controls.

## Initial path trees and reuse rounds

The top-level `samplesPerPixel` accepts 1 through 32 with LF ReSTIR (default 1)
and 1 through 128 with conventional LF PT. With ReSTIR enabled this is the number of fresh path trees traced per canonical
anchor, before any repurposing or reuse. With repurposing OFF every physical
subpixel is its own anchor. With repurposing ON only the selected anchor of each
group traces these trees. Quilt traces them independently per full-RGB pixel.

For example, apply this to an existing interlaced LF ReSTIR graph:

```python
renderer = g.getPass("PathTracer")
renderer.set_properties({"samplesPerPixel": 32})
lf = dict(renderer.properties["lightFieldOptions"])
lf["rounds"] = 3
renderer.set_properties({"lightFieldOptions": lf})
```

All initial trees stream into one shared-RGB canonical reservoir. Its normalized
weight includes division by the initial tree count, including empty trees; the
selected path retains its own filter coordinates and replay seed. Reuse still
receives one canonical proposal with unit confidence. The three reuse rounds
run after generation, without tracing another 32 trees each round. Existing
neighbor, temporal and repurposing controls remain independent. For a GRIS-style
offline run, disable temporal reuse and average independently seeded iterations.

Trees execute serially within each target lane, so the tree count does not
multiply reservoir or scratch-buffer allocation. `freshPaths` reports actual
trees: `groups * samplesPerPixel`. Changing `samplesPerPixel` resets history.
With `useReSTIRPT=false`, the same control averages up to 128 conventional LF PT
samples directly in one frame. Ordinary non-LF rendering retains its existing
16-sample limit.

## Supported boundary

LF uses the MinimalPayload tracer, TinyUniform transport sampling, Mip0 primary
texture lookup, and internally generated LF primary hits. No external central
camera V-buffer is required. Only raw HDR color is exposed for LF; denoiser outputs
and external variable sample-count textures are rejected.

LF ReSTIR requires a fixed sample count, full-precision reservoirs,
Compact retrace scheduling, and Reconnection or Hybrid shifts. Thin-lens area
reservoirs, RTXDI, decoupled shading, dynamic suffix refresh, and specular/disocclusion
screen-space motion correspondence are rejected. Use the LF display filter to choose
point versus area measurement. Thin-lens DoF and motion blur are outside this port.

`reSTIRPathTracingOptions.sampleDI=false` now separates direct lighting from LF
path reservoirs while retaining it in the final image. This requires
`lightFieldOptions.repurposing=false`: each target traces its own fresh direct
estimate. The direct estimate is averaged over initial trees and added once after
all reuse rounds; only indirect paths enter the reservoirs. The default remains
`sampleDI=true`. This option is independent of decoupled shading, which remains
unsupported for LF. See [SEPARATE_DIRECT_LIGHTING.md](SEPARATE_DIRECT_LIGHTING.md).

History is recursive and resets after scene transport changes, LF configuration or
dimensions change, explicit `PathTracer.reset()`, and camera motion outside the
supported horizontal-parallax model. This is not general 6-DoF temporal localization.
Failed shifts remain zero proposals; transport validation never retries them or
substitutes copied radiance.

`reuseSchedule` changes only same-frame LF execution. Initial repurposing and
temporal shifts continue using compact queues. It is independent of the required
`reSTIRPathTracingOptions.retraceScheduleType=Compact`. Fused reduces intermediate
storage but did not beat Direct with current FP32 kernels. See
[REUSE_EXECUTION_PERFORMANCE.md](REUSE_EXECUTION_PERFORMANCE.md).

## Validation

Use `FalcorTest --device-type vulkan --test-case LightField` for GPU mathematical
oracles; CPU tests are selected with `LightFieldGroup` and `LightFieldOptions`.

From the repository root, using Python with numpy, OpenEXR, and Pillow:

```text
python tests/light_field/run_validation.py transport
python tests/light_field/run_validation.py convergence --runs 8
python tests/light_field/run_validation.py native
python tests/light_field/run_regression.py
```

`--case REGEX` selects transport/native cases. Logs, per-frame counters, raw EXRs,
and SHA-256 deployed-shader provenance are retained in `build/lf-validation/`.
Convergence runs reset history and accumulation and use disjoint seed ranges.
The joint/three-round/unequal-anchor comparison uses at least 32 independent runs
of 512 frames because its pilot distribution had substantial variance; other
comparisons default to eight runs of 128 frames. The statistical threshold stays
the same. `--runs` and `--frames` increase these sample budgets.
Uncertainty is measured across independent run means, including the finite PT
reference, not across correlated frames. Native checks are correctness and memory
checks, not comparative performance benchmarks. The non-LF regression runner must
run alone because it temporarily substitutes deployed HEAD shaders and restores them
in `finally`; repository source and the older reference checkout remain untouched.

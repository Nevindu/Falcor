# Offline equal-time benchmark: 1-tree cached Indexed RankedPool versus path tracing

## Scope

This is an offline **single-iteration** comparison on the static native Cornell
light field. The reuse arm traces one fresh complete path tree per physical
subpixel, reduces it into one initial reservoir, then performs three direct
chained joint spatio-angular reuse rounds. `jointPoolBuilder="Indexed"` searches
eligible groups and `jointNeighborSelection="RankedPool"` draws from the
geometry-ranked pool of up to 25 groups. In this joint mode,
`spatialNeighbors=3` and `angularNeighbors=3` sum to six requested slots per
round; there is no three-spatial/three-angular quota. `cacheJointNeighbors=true`
persists geometry guidance and ranked group IDs across static frames. Each
seed and round still draws a new subset; path outcomes and reservoirs are not
cached. Repurposing and temporal reuse are OFF. The sampling filter is
Gaussian and the panel boundary is LegacyClamp.

The comparison arm is conventional LF path tracing of the same scene, camera,
calibration, filter, boundary, bounce limits, direct-light policy, and resolution.
It has no reservoir reuse. Its sample count is selected from measured wall time,
not set to one by assumption. Each PT estimate is one graph frame with its
selected SPP resolved by Falcor's conventional LF PT path. Accumulation is OFF.

## Fixed inputs

- Falcor checkout: this repository; D3D12 Release Mogwai and PathTracer plugin.
- Scene: `test_scenes/cornell_box.pyscene`; static camera recorded from the
  matched saved native configuration.
- Output: 1440 × 2560 DirectInterlaced, three physical subpixels per pixel.
- Base options, camera, calibration, and reference: the saved 2026-09-28
  `PrunedRace-3round` settings and 4096-spp PT reference. Override reuse to
  one initial tree, Indexed + RankedPool, cache ON, six joint requests,
  spatial radius 8 panel pixels and angular radius 4 views, and three direct
  rounds. Require the saved
  reference SHA-256, local scorer regression, scene/camera parity, and source/deployed
  shader parity before accepting a run. The reference is finite; preserve its
  half-versus-full noise estimate without subtracting it from scores.
- Seeds: 100000, 204729, 309458, 414187, 518916, 623645, 728374, 833103.

## Timing and PT selection

Use separate headless processes for timing and quality. Disable the profiler,
diagnostic atomics, capture, readback, and denoising during timing. After 24
warm-up frames, time 16 frames in each of three fresh processes. A trial is
one 1-tree ReSTIR frame or one conventional PT frame at the tested SPP.
Time `renderFrame()` plus `device.wait()` for each frame. Report each process median
and the median of those medians. Do not include process startup, compilation,
scene loading, scoring, or EXR writing.
The static camera and warmup frames populate the geometry cache before timed
frames. This measures steady-state cached reuse, including fresh subset draws
and reservoir work on every frame.

Measure PT at 1 SPP and use the ratio of reuse time to PT 1-SPP time as an
initial SPP guess. This ratio is only a search hint because frame overhead and
the cost of added samples need not scale together. Measure the guessed SPP;
if it fits, use the measured marginal cost between PT candidates to predict
the next candidate, falling back to doubling when timing noise makes that
slope unusable. Once a PT candidate exceeds the reuse budget, use integer
binary search over the bracket. Select the largest single-frame SPP whose
robust median does not exceed the reuse target and verify that the next SPP
exceeds it. The conventional LF PT cap is 128 SPP; fail and extend the cap if
PT@128 still fits. ReSTIR uses one initial tree. Persist every measured
candidate, the PT setting
and its first over-budget neighbor, both arm timings, SPP, and time ratio. This is
an *under-budget matched-time* comparison: report unused milliseconds and
utilization instead of calling the discrete match exact equal time. Reject the
calibration if the reuse budget, selected PT SPP, or next PT SPP exceeds 5% CV
of its process medians. Exploratory PT timings, including 1 SPP, are search
hints; retain their CV in the report without applying this acceptance gate.

## Quality and metrics

In a separate process, render one raw 1-tree reuse output and one matched PT
estimate for each of the eight seeds. No temporal history or cross-seed
accumulation is allowed. Verify effective settings, all eight seed records,
11,059,200 targets and 11,059,200 fresh trees per reuse output, zero
repurposing shifts and temporal domains, a populated retained ranked cache
with no rebuild on quality frames, six reuse slots, and complete PT captures. Retain raw
linear EXRs and hashes. One fixed seed produces one PT frame per realization.

Score each estimate separately against the identical 4096-spp reference with
`interlaced-physical-subpixel-v2`. The three primary metrics are physical
subpixel MAPE, RMSE, and relRMSE. For each of the three, report the arithmetic
mean over eight per-seed scores, sample standard deviation, standard error,
and paired reuse-minus-PT mean difference. MAPE and relRMSE are ratios.
Do not score tone-mapped images or score an across-seed average image.

For linear physical-subpixel estimate `I_i`, reference `R_i`, and all
`N = 3 × width × height` lanes, use one fixed
`epsilon = max(0.01 × mean(R), 1e-20)`:

```text
MAPE    = mean_i(abs(I_i - R_i) / (R_i + epsilon))
RMSE    = sqrt(mean_i((I_i - R_i)^2))
relRMSE = sqrt(mean_i(((I_i - R_i) / (R_i + epsilon))^2))
```

## Provenance and acceptance

Write each campaign to a new directory under
`D:\Falcor9-Benchmarks\indexed_ranked_cached_1tree_equal_time`.
Freeze the protocol, harness, worker, settings, calibration, a copy of the PT
reference and its hash, deployed binary and shader hashes, Git HEAD/status/diff, GPU identity,
full timing trials, effective properties, EXRs, per-seed metrics, and summary.
Never overwrite a completed run or silently merge a partial run. A failed run
keeps its artifacts with `status=partial`; only a fully audited run is accepted.
The native renderer and reference must use the same scene, camera, calibration,
resolution, and material/lighting options. Timing and quality require clean
process exits.

## Commands

From the Falcor checkout:

```powershell
python tests/light_field/gris_1_tree_indexed_ranked_equal_time.py check
python tests/light_field/gris_1_tree_indexed_ranked_equal_time.py run
```

Use a Python environment with NumPy and OpenEXR. `--output-root` can select
another D: directory. `check` performs static readiness checks only. `run` is
the explicit native campaign.

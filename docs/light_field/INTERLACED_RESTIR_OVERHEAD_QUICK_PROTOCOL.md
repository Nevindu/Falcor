# Quick interlaced ReSTIR PT timing comparison

Design date: 2026-12-09. Status: **designed; no renderer launched**.

User decisions: compare interlaced TSSA6 and TSA3 using the same current nominal-view configuration; test both static and moving cameras; measure timing and pipeline stages without a quality/reference campaign. Use 2880x3840 for the equal-target single-view control and ordinary T -> S3 for both single-view controls.

## Question and interpretation

Measure the complete-frame cost of the two LF presets relative to ordinary single-view ReSTIR PT, both at Go panel resolution and at equal target count. Attribute measured GPU time to the existing pipeline scopes.

This is a **preset performance comparison**, not a pure implementation-overhead isolation: LF TSSA6 and TSA3 perform more reuse passes than single-view TS3, and LF channel targets differ from RGB targets. Equal target count does not imply equal accepted shifts, path lengths, memory traffic, or image quality. Do not call these equal-quality comparisons or infer optimization savings from the ratios.

## Four configurations

| ID | Renderer | Framebuffer | Targets per frame | Reuse schedule |
|---|---|---|---:|---|
| SV-native | Conventional single view | 1440x2560 | 3,686,400 RGB targets | T -> S3 |
| SV-equal-targets | Conventional single view | 2880x3840 | 11,059,200 RGB targets | T -> S3 |
| LF-TSSA6 | Direct interlaced LF | 1440x2560 | 11,059,200 physical-channel targets | T -> S6 -> S6 -> A6 |
| LF-TSA3 | Direct interlaced LF | 1440x2560 | 11,059,200 physical-channel targets | T -> S3 -> A3 |

One fresh initial tree per target; one retained reservoir per target in the estimator. Physical storage banks remain implementation-specific. T is additional to the listed S/A rounds. The number following S/A is a proposal count, not a guaranteed number of accepted neighbors. Targets' own reservoirs are additional merge inputs.

The larger single-view image contains independent pixels/reservoirs: it is neither three spp merged per native pixel nor three separately rendered native images. Retain both single-view rows; do not replace the large-image measurement with three times the native timing.

The current source limits each framebuffer dimension to 4096 (`Params.slang`), so 4320x2560 is unavailable without renderer changes. The approved 2880x3840 raster has exactly the same target count and fits that limit. Its different raster shape is part of the control.

The initially considered six-neighbor single-view control is excluded from this quick protocol. With Hybrid shifts and uncompressed records, its reconnection buffer needs at least `11,059,200 * 2 * 6 * 36 = 4,777,574,400` bytes, exceeding the current 4 GiB per-buffer limit. Paired single-view sampling also supports at most five neighbors. Do not silently change shift mapping, compression, sample count, or split the image to bypass these limits.

## Common scene, camera, and transport

Use the established fully diffuse Cornell scene and verified emission-only light shader from:

`D:/Falcor9-Benchmarks/cornell-memory-optimizations-raygen-fix/20261209T022150618630Z`

Its `config.json`, `manifest.json`, `cornell_box.pyscene`, `calibration.json`, and `jobs/timing-1/effective-properties.json` provide configuration evidence. They are inputs, not timing results to reuse. Freeze one current validated Release runtime for all four arms; preserve the verified material override and record the deployed executable/DLL/shader hashes and source provenance. Do not mix archived binaries or silently substitute stock Cornell materials. Preserve existing inputs in place.

- Headless D3D12; same GPU and driver; one renderer process at a time.
- Point/pinhole sampling; one fresh tree; six surface/diffuse/specular/transmission bounce limits; RR, BSDF sampling, NEE and MIS enabled; Balance MIS; Power emissive sampler; sample generator 0.
- Hybrid shifts with the same complete serialized shift settings in both paths; direct illumination included in path reuse; RTXDI off; decoupled shading off; area reservoirs off; SER off.
- Temporal reuse enabled throughout; history confidence cap 20. This cap does not mean 20 independent accumulated frames. Static geometry and lighting; no dynamic-scene update mode.
- Raw linear RGBA32F output. No denoiser, tone mapper, image accumulation, screenshots, or image export in benchmark sequences.
- Same base camera pose and intrinsics: position approximately `(0, .28, 1.2)`, target `(0, .28, 0)`, up `(0, 1, 0)`, 35 mm focal length, 24 mm frame height, aperture zero. Copy exact values from the source manifest.
- **Set and verify camera aspect 0.5625 after framebuffer resize in every arm.** The larger raster must not change the camera frustum. Its samples are anisotropic in camera space. Retain the scene's same near/far planes and verify the realized projection/ray corners when preparing the worker.

Single view uses `VBufferRT(samplePattern=Center, sampleCount=1)` with its vbuffer, viewW and mvec outputs connected to PathTracer. Time the complete graph, including VBufferRT. Use the existing single-view selector defaults explicitly: one spatial iteration, three paired neighbors, radius 30 raster pixels, pairing standard-deviation level 5, Compact retracing, and reservoir compression off. The radius is in each framebuffer's raster coordinates; its normalized footprint differs between the two sizes. Do not describe the two sizes as matching spatial support in camera space.

LF uses only PathTracer's native interlaced graph. Both LF arms share:

- `DirectInterlaced`, `DiscreteNominal`, `interlacedSpatialMode=Native`, Point, full sampling, repurposing off, OwningChannel reuse target, Luminance initial RIS target, separate primary emission.
- The source calibration: 66 nominal cameras, reverse views enabled, 18.409167 mm view spacing, convergence distance 1.2 m. Copy and hash its file rather than using the unrelated default calibration.
- SameViewRect spatial support: +/-116 physical horizontal addresses, +/-37 panel rows; existing normal/depth gate, no refill.
- EPIDirect nominal rank-tile angular selection: +/-4 views, +/-1 row, residual radius 8 logical pixels; normal/depth gate on; row-mask tile off; Direct schedule; no final-count or final-RNG overrides.
- ReducedLattice temporal lookup, SpatialAngular metric, spatial sigma 3 logical pixels, angular sigma 0.5, one temporal candidate, General camera-motion support, cached temporal views, compact geometry gate, cached Point primary hits. Compact Point reservoirs remain off, matching the delivered default.

Only these LF schedule fields differ:

| Field | TSSA6 | TSA3 |
|---|---:|---:|
| `rounds` | 3 | 2 |
| `epiDirectSpatialRounds` | 2 | 1 |
| `epiNeighbors` | 6 | 3 |
| `spatialNeighbors` | 6 | 3 |

Use effective properties to verify that the final settings are realized, including the first spatial round reading temporal results. No tuning after seeing timings.

## Static and moving sequences

Use the same 64-frame sequence length, independent history resets, and measured frame indices for both conditions. These are **per-frame prescribed camera poses**, not wall-clock-driven animation: faster methods must not experience different camera motion.

- **Static:** all 64 poses equal the source's initial pose.
- **Moving:** copy the source config's exact 64 poses. Frames 0-15 hold the initial pose; 16-55 perform the established xyz translation plus yaw/pitch/roll; 56-63 hold the final pose. Final translation is `(0.030, 0.020, -0.025)` m; final yaw/pitch/roll is `(1.2, -0.8, 1.5)` degrees. Use the saved poses, avoiding rotation-order ambiguity.
- Measure **frames 16-55 inclusive**, 40 frames per sequence. Keep startup/history-fill and final-hold timings as raw data but exclude them from the main metric.
- Reset renderer history before each sequence, including profile replays. Do not reset between sequence frames. Reset camera previous-pose state consistently; verify that history remains active during motion.
- Repeat seeds: `27182819`, `27287548`, `27392277`. Frame seed: `(repeatSeed + 15485863 * frameIndex) mod 2^32`. Identical labels pair sequences; they do not imply identical random paths across renderers.

## Quick execution and measurement

Three fresh processes per configuration, **12 processes total**. Each process runs both camera conditions. Before each sequence, precondition the GPU for at least two seconds and eight frames, then reset history and start the specified sequence. Compilation, initial allocation and persistent table construction are outside the measured window; per-frame cache updates remain included.

Run configurations in these predetermined orders:

1. SV-native, LF-TSSA6, SV-equal-targets, LF-TSA3.
2. LF-TSA3, SV-equal-targets, LF-TSSA6, SV-native.
3. SV-equal-targets, LF-TSA3, SV-native, LF-TSSA6.

Repeat 1 runs moving before static; repeats 0 and 2 run static before moving. Use the corresponding repeat seed in every arm. Wait for existing renderers/GPU work to finish; do not terminate another workload.

**Primary timing:** profiler and LF detailed profiling off; all optional diagnostic counters, transport validation, selected-neighbor capture and readbacks off. Fence the device before the sequence. Time `renderFrame()` followed by `device.wait()` with a monotonic CPU clock. Assign pose/seed before starting the timer; retain samples in memory and write after the sequence. This measures complete fenced frame latency, not asynchronous throughput.

Per condition/arm, report the median of each process's 40 samples, then the median and min/max of those three process medians. Save all individual frame times. If process-median CV exceeds 5%, repeat the affected comparison once; retain both attempts and flag remaining instability. Do not claim a statistically resolved difference from three quick repeats with overlapping variation.

**GPU breakdown:** after the profiler-off sequences in repeat 0, replay both conditions once with the same seed and poses and fresh history. Enable GPU timestamp profiling and LF `profileReuseStages`; leave shader-splitting diagnostics such as `LF_TEMPORAL_PROFILE_SPLIT` off. Profile the same measured frame indices. Prime profiler lanes and account for Falcor's one-frame query latency; record the actual frame-to-profile-record mapping and require all 40 selected records. Profile initialization/drain frames are outside the selected records.

This adds eight profiled sequences, without eight extra scene-loading processes. Total planned sequence work is 2,048 frames, plus preconditioning and profiler initialization/drain. Actual elapsed time depends on first-time compilation and the measured GPU costs; do not promise a fixed duration before preparation.

## Pipeline-stage reporting

Use current existing timestamp scopes; do not split shaders or alter scheduling to obtain finer timings. Report mean GPU milliseconds per frame over each 40-frame capture. One capture per condition/arm is a descriptive breakdown, not a repeated-process confidence interval.

| Stage | Single view | LF |
|---|---|---|
| Primary visibility and initial paths | VBufferRT + generatePaths + tracePass | tracePass (includes primary/path work) |
| LF target setup | Not applicable | LF select anchors + LF initialize targets |
| Temporal preparation | Reuse motion-vector work inside temporal scope | LF temporal view cache build, when executed |
| Temporal selection / work queue | GenerateRetraceWorkload | LF temporal collect history |
| Temporal replay / shifts | temporalRetrace | LF temporal path shifts |
| Temporal merge / shading | Inner temporalResampling pass; retains fused work | LF temporal reservoir merge |
| Spatial/angular selection | produceRetraceWorkload | LF neighbor selection, separately per LF reuse round |
| Spatial/angular replay / shifts | spatialRetrace, plus fused work below | LF path shifts, separately per round |
| Spatial/angular merge / shading | Inner spatialResampling pass, including fused shifts | LF reservoir gather, separately per round |
| Resolve and remaining work | resolveReSTIRPTPass / resolvePass where present, plus residual | Current LF output resolve is unscoped; include in residual |

For LF label rounds as S1/S2/A for TSSA6 and S/A for TSA3. Preserve both inclusive temporal/reuse totals and their child-stage tables. Single-view fused passes cannot honestly be split into independent shift and merge costs using the existing scopes. LF collect likewise combines localization, lookup, history loads and queue construction.

For an additive summary use disjoint stages and compute `other = GPU frame total - sum(disjoint stages)`. Never sum parent scopes with children. Include barriers, history copies, unscoped output resolve and gaps in the residual; do not label the entire residual as resolve. Use full event paths to distinguish parent and child scopes with the same name. Aggregate all batched dispatches in each named round. Missing/inactive scopes are N/A or zero with an explanation, never fabricated measurements.

Record profiler-on fenced wall time alongside the profiler-off repeat-0 time to show instrumentation impact. GPU stage sums belong to the profiled GPU total; do not force them to equal the profiler-off CPU-wall total or subtract GPU stage deltas from that CPU-wall difference.

## Deliverables and interpretation

One summary table: four methods, dimensions, target counts, schedules, static milliseconds and moving milliseconds, each with three-process spread. For each LF method and each condition report:

`extra_ms = LF_ms - SV_ms`

`ratio = LF_ms / SV_ms`

`overhead_percent = 100 * (ratio - 1)`

Compute these separately against SV-native and SV-equal-targets. Also show the measured SV-equal-targets/SV-native scaling ratio. Static and moving results remain separate. Stage tables contain milliseconds and percentage of the **profiled GPU frame**, with a distinct residual; retain raw event captures and per-frame timing CSV/JSON. A stacked stage chart is optional presentation of those saved values, not additional renderer work.

No high-spp reference, PT matching, quality metric, accepted-shift instrumentation, image archive, or hardware-counter campaign is part of this quick run. Perform only necessary preparation checks: exact scene/material/calibration/runtime identity, effective options, framebuffer and camera projection, history operation, allocation success and profiler record alignment. Any allocation/projection/history failure stops the affected arm; do not reduce its workload or silently substitute a different experiment.

At execution time allocate a fresh D: run with `python benchmarks/manage.py allocate interlaced-restir-overhead-quick --project falcor9`, using an installed Python interpreter. Route new runtime, shader cache, scratch, settings and output to that run; no C: fallback. Copy this protocol into it, record configuration overrides, seeds, source/binary/input hashes, GPU/driver, timing definitions, per-job completion evidence and failures. Refresh the catalog before and after the campaign and require all 12 timing jobs and eight profile sequences before claiming complete coverage.

This document records the design only. Renderer execution still requires user authorization under the workspace AGENTS.md.

## Local implementation references

- `tests/light_field/render_single_view_equal_time.py`: conventional graph and camera restoration after resize.
- `tests/light_field/render_fast_sa_view_cache.py`: nominal LF graph, history reset, fixed pose/seed replay and existing profile capture behavior. Its image export/readbacks must be removed from the timing/profile sequences for this protocol.
- `tests/light_field/profile_lf_sv_current.py`: previous same-runtime LF/SV comparison structure; old absolute output paths and settings are not reusable as new output defaults.
- `Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp`: temporal and per-round GPU scopes.
- `Source/Modules/ReSTIRPathTracing/ReSTIRPathTracing.cpp`: single-view scopes and queue allocation.
- `Source/Modules/ReSTIRPathTracing/PathReservoir.slang`: reconnection record fields.
- `Source/RenderPasses/PathTracer/Params.slang`: 4096 dimension limit.
- `Source/Falcor/Core/API/Buffer.cpp`: 4 GiB buffer limit.

# Quick Cornell interlaced equal-time PT benchmark

Designed December 9, 2026. Design only: no renderer launched and no campaign allocated. The user selected the existing 128-frame camera-motion sequence and corrected all-channel ReducedLattice SpatialAngular (spatial sigma 3 logical pixels, angular sigma 0.5 views), then requested the quickest useful benchmark.

## Five comparisons

| Scene | ReSTIR arm | Reuse sequence | PT quality control |
|---|---|---|---|
| Diffuse Cornell | TSSA6 | T -> S6 -> S6 -> A6 | Independently time-matched PT spp |
| Diffuse Cornell | TSA3 | T -> S3 -> A3 | Independently time-matched PT spp |
| Glossy textured Cornell | SSA6 | S6 -> S6 -> A6; temporal off | Independently time-matched PT spp |
| Glossy textured Cornell | TSSA6 | T -> S6 -> S6 -> A6 | Independently time-matched PT spp |
| Glossy textured Cornell | TSA3 | T -> S3 -> A3 | Independently time-matched PT spp |

Each ReSTIR arm defines its own frame-time budget. PT has no reservoir reuse, temporal accumulation, or denoising. PT spp means actual independent samples per physical channel target in that frame. Match camera poses and simulated frame indices across methods; faster methods do not advance the camera or history more often. If two arms in one scene select the same PT spp, share that PT quality control.

## Fixed configuration

- Native Go 1440 x 2560, 66 DiscreteNominal views, Point primary sampling, full sampling and no repurposing. Preserve the saved Cornell calibration, 18.409167 mm view spacing, camera and convergence distance.
- Use the established diffuse scene and the current `cornell_glossy_textured.pyscene` assets from the December 9 temporal campaign. Preserve all seven textured opaque dielectric surfaces (roughness 0.20, metallic 0, IOR 1.5) and the verified emission-only light. Do not substitute the older UV-grid quilt scene.
- One initial tree per physical target for ReSTIR; six surface/diffuse/specular/transmission bounce limits, Hybrid shifts, Russian roulette, NEE/MIS and reflected DI enabled, primary emission separate, RTXDI off. Preserve the accepted material shaders and coupled shading (`useDecoupledShading=false`) for every arm and PT reference.
- SameViewRect S support: +/-116 horizontal physical-subpixel addresses and +/-37 rows. A: uniform nominal EPIDirect rank tiles, +/-4 views, +/-1 row, +/-8 logical-pixel residual. Preserve existing geometry gates and no-refill policy, including `epiGeometryGate=true`; no new neighbor tuning or selector variants.
- Common `interlacedReuseTarget=LuminanceRGB`, `initialRISTarget=Luminance`, `reuseSchedule=Direct` for all ReSTIR arms. Temporal arms use `temporalLookup=ReducedLattice`, `temporalLatticeMetric=SpatialAngular`, `temporalCameraMotion=General`, sigmas 3 and 0.5, one history donor and history cap 20. The corrected lattice admits all physical color channels. Preserve the established temporal-view cache.
- TSSA6/SSA6: three rounds, two S rounds, six requested neighbors per S/A round. TSA3: two rounds, one S round, three requested neighbors per S/A round. Nominal A uses `epiNeighbors`; retain `angularNeighbors=0`.
- Freeze one verified build for all comparisons. Record exact effective settings and source/binary/shader/scene/calibration hashes. Output is the raw linear interlaced image, with no extra accumulation or clamp.

## Small quality workload

Replay the existing float32 128-frame poses without regenerating or retuning them: frames 0..31 build history at the starting pose, 32..95 move, and 96..127 hold. The endpoint combines translation (30, 20, -25 mm) and yaw/pitch/roll (1.2, -0.8, 1.5 degrees). SSA6 and PT follow the identical poses with history disabled.

Use just four independent trajectory seeds: 27182819, 27287548, 27392277, 27497006. Preserve the existing per-frame seed schedule. Score only moving frames **39, 71 and 95**: early, middle and final motion. There is no recovery study, static-only arm, full video, or neighbor/lookup ablation in this quick benchmark.

Reuse existing temporal quality captures for these four seeds and three checkpoints only if their image-producing build, effective settings, assets, poses and seed schedule match the frozen benchmark exactly. A changed implementation requires fresh captures for the affected arms. Freshly render glossy SSA6 and every distinct matched PT control. Timings are always measured anew.

At most ten distinct quality configurations (five ReSTIR plus five PT), four trajectories each: **40 x 128 = 5,120 frames**, excluding warmup/timing, with **120 retained HDR images**, about 5 GiB of raw image payload. If all four existing temporal-arm captures match, only **24 trajectories** need new quality rendering; equal PT spp can reduce this further.

## Time matching

1. Warm kernels/hardware before timing, then explicitly reset algorithmic history and restart frame 0. Time the normal complete render call plus GPU completion fence. Disable profiling, captures, statistics readback and file I/O during measurement. Include all frame-level ReSTIR setup/reuse/resolve work; compilation and one-time initialization are separate.
2. Measure all five ReSTIR arms freshly. Use **two independently started timing processes**, rotating method order, with the same full trajectory and **frames 32..95** as the timing window. Record all per-frame times. The budget is the average of the two process mean times over those 64 frames, so it represents average moving-frame cost.
3. Time PT spp candidates to locate the boundary for each scene/arm budget. Cheap one-process probes may guide the search; confirm the chosen integer `n` and adjacent `n+1` with the same two-process protocol. Choose the largest confirmed integer `n` satisfying `t_PT(n) <= t_ReSTIR < t_PT(n+1)`. Select spp using timing alone, before examining PT quality.
4. Capture quality only for **PT(n)**. PT(n+1) is a timing-only upper bracket. Report the actual time ratio/utilization; do not interpolate images or errors to pretend exact equality. If utilization is below 95%, describe the result as a bracketed budget comparison and display the gap prominently.
5. Use one short start/end timing sentinel per scene to detect drift. If the repeats or sentinel disagree by more than 5%, or the integer bracket is unstable, repeat only the affected timing group once. If still unstable, report the match as inconclusive rather than expand the campaign automatically.

This is average moving-frame budget matching, not a guarantee of equal latency at every individual pose. Report per-process means and moving-frame p95 alongside the matched mean. PT gets no cross-frame history; temporal ReSTIR's startup and retained history are part of the declared algorithm. Record total startup/history-building cost separately from the moving-frame budget.

## References, checks and scoring

Reuse the existing independently sampled Falcor plain-PT references and their two halves at frames 39, 71 and 95 after checking exact scene, transport, physical rays and camera compatibility. Different reuse-only settings do not change the reference integrand; material, light, camera or transport changes do. Reference sampling streams must remain independent of quality streams. No new high-spp campaign is planned if these references qualify.

Use the saved half-reference uncertainty estimate, `mean((halfA-halfB)^2)/4`, and recompute its fraction of the smallest observed method MSE. If reference noise exceeds 1% or the two halves reverse a close ranking, qualify that result as unresolved; any expensive reference extension is a separate follow-up. Do not subtract estimated noise from headline method errors.

Keep checks lightweight: hashes/effective properties, actual PT spp, matching applied poses, finite nonblank output, no temporal work for SSA6/PT, active all-channel temporal work for TSSA6/TSA3, and temporal donors in the first spatial pass. Use existing validation evidence when it matches the frozen implementation; statistics checks belong in quality or a short untimed replay. Preserve existing transport qualifications. New validation failures prevent a definitive ranking for that scene; do not mask pixels or change tolerances to obtain a pass. No full transport-diagnostic or cross-backend validation campaign is included.

Primary metric is **linear HDR RMSE over all physical RGB channel targets**, including primary emission. Pool per-frame MSE over the three checkpoints and four seeds, then take the square root; never score an averaged image. Also report relRMSE and MAPE using `epsilon=0.01*mean(reference)` for each pose, plus tonemapped RMSE using the fixed `sRGB(1-exp(-L))` transform at exposure 1. Interlaced components represent different rays, so no co-located luminance claim is made.

Keep the per-seed and per-checkpoint results. Four trajectories provide a quick screen, not precise tail statistics or a strong significance claim. Report the four per-seed ReSTIR/PT ratios and their spread; flag seed-dependent or small differences. No extra seeds, trimmed-error rankings, ROI sweep or bootstrap campaign are required. A few matching full-frame previews suffice.

## Deliverable and execution boundary

Produce one five-row table: scene, ReSTIR arm, measured ms, matched PT spp/ms, budget utilization, both HDR RMSEs, RMSE ratio, relRMSE/MAPE, and qualifications. Attach compact per-seed/checkpoint CSV/JSON and capture links. Keep scenes and temporal modes separate; TSSA6 and TSA3 have different budgets and cannot be ranked directly as if equal-cost to each other.

Implementation and rendering have not been requested by this design task. When execution is authorized, refresh the catalog and allocate a fresh `cornell-nominal-quick-equal-time-pt` run with `benchmarks/manage.py allocate ... --project falcor9`, using a working Python interpreter. Route all new output, frozen runtime, scratch and captures to the allocated D: directory. Reuse old inputs read-only, keep their hashes/paths, and do not rewrite old controllers. Recheck D: space for the actual runtime and selected captures; no C: fallback. Refresh afterward and audit every expected job, rather than treating one worker's completion as completion of all five comparisons.

## Existing evidence and reusable inputs

- [Current nominal rank-tile algorithm](EPIDIRECT_NOMINAL_RANK_TILES.md) and [ReducedLattice implementation](REDUCED_LATTICE_TEMPORAL.md).
- [Corrected all-channel temporal quality campaign](D:/Falcor9-Benchmarks/temporal-all-channel-cornell-quality/20261209T165041018656Z/RESULTS.md): candidate captures/settings; its old assumed timings must not be reused.
- `D:/Falcor9-Benchmarks/temporal-tssa6-tsa3-ssat-three-scenes/20261209T025628157319Z`: exact Cornell scene assets, calibration, float32 poses, independent PT references and reference-noise evidence.
- [Original nominal CSR equal-time protocol](D:/Falcor9-Benchmarks/cornell-diffuse-ssa-nominal-csr/20261112T014951474342Z/REPORT.md): matching precedent only; its timing, spatial selector and PT spp do not define the new benchmark.

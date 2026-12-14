# TSSA(6), TSA(3), and temporal SSAT: three-scene comparison

Design requested 2026-12-08. Status: **design updated with user selections; no rendering authorized or launched by this document**. The user selected camera motion only, Fast SpatialAngular lookup for both ReSTIR arms, and the established LightFieldStudio Quality HDR comparison settings with temporal reconstruction enabled. The user clarified that the second scene is **glossy textured Cornell**, using the existing matched glossy preset. Frame counts and trajectory details below remain proposed protocol details, not measured results.

## Question and comparison arms

At the same native light-field output, scene, camera sequence, and fresh-sample budget, how do the three complete methods compare in error, texture/detail retention, temporal stability, and full-frame cost?

| Arm | Dataflow | Temporal state |
|---|---|---|
| ReSTIR PT LF TSSA(6) | Fresh initialization -> T -> S6 -> S6 -> A6 -> output | ReSTIR path reservoirs; history cap 20 proposed |
| ReSTIR PT LF TSA(3) | Fresh initialization -> T -> S3 -> A3 -> output | Same lookup, cap, targets, and shift policy as TSSA |
| SSAT with temporal reconstruction | Existing LightFieldStudio Quality HDR pipeline, including its temporal stage | Native SSAT history, validity, rejection, and stationary behavior retained |

The numbers denote neighbors per S/A pass, not SPP or temporal history length. SSAT here means the LightFieldStudio implementation used in recent comparisons, not Falcor's SSAT-inspired neighbor selector or the older Reservoir-Splatting SSATLightFieldPass adaptation. Label it **LightFieldStudio Quality HDR SSAT, temporal ON** in tables.

For ReSTIR, first-round spatial donors and the central sample must both come from the temporal result. Later S/A passes consume the preceding pass. Verify the current `firstSpatialRoundUsesTemporalSources` diagnostic and actual frozen source. The first frame after reset correctly uses fresh initialization.

Do not force the two methods to have numerically equal history caps: a reservoir cap and SSAT's radiance/statistical history are different controls. Freeze and report each. SSAT's age-32 main-history limit is not a global bound on its stationary history.

## Scene definitions and readiness

1. **Diffuse Cornell:** established fully Lambertian Cornell Go, emission-only ceiling light, original geometry, camera, and radiometry.
2. **Glossy textured Cornell:** the existing matched `cornell-go-glossy` / textured-glossy Falcor scene pair. Preserve geometry, UVs, all seven textures, camera, emission-only light, and the validated opaque dielectric materials (roughness 0.20 rounded to Falcor half storage, IOR 1.5). Use the glossy light-only emission override; do not apply the diffuse-only override or convert surfaces to Lambertian. Retain the documented backend texture-filtering residual when interpreting small differences. Reuse a saved static textured-glossy reference only after exact pose, settings, and hash checks; generate independent references for the scored moving poses.
3. **CoffeeMaker:** the existing matched CoffeeMaker pair, including its authored glass/glossy materials and shared normal repair. Do not make CoffeeMaker diffuse. Preserve its own camera, convergence, and baseline rather than applying Cornell's world-space camera setup.

CoffeeMaker's existing comparison is provisional because of a localized glass-rim backend radiance mismatch and rare ReSTIR identity/inverse failures. Recheck with the frozen current builds. If unresolved, publish its full-frame result with that qualification and diagnostic regional results; do not silently mask the discrepancy out of the headline score or attribute it to temporal reuse.

## Selected methods and proposed shared settings

- Native Go 1440 x 2560, 66 uniformly spaced DiscreteNominal cameras, Point primary sampling, the same calibrated physical subpixel rays in both backends. Match pitch, slant, offset, view order, per-scene view spacing/convergence, and camera intrinsics.
- One fresh path per physical subpixel per frame: 3 x 1440 x 2560 = 11,059,200 primary targets. Full sampling, no repurposing. This is equal fresh-path work, not equal total rays or equal runtime. Record actual primary, secondary, and shadow work where supported.
- Falcor six secondary bounces / Vision seven shaded vertices with the validated terminal-emission convention. Match roulette, NEE/MIS, light and environment settings, texture decode/LOD, material response, and emission behavior; RTXDI off. Audit effective properties rather than relying on preset names.
- ReSTIR: Hybrid shifts, OwningChannel target, unchanged initial RIS policy, same geometry gates and support for both arms. TSSA: `rounds=3`, `epiDirectSpatialRounds=2`, `spatialNeighbors=epiNeighbors=6`. TSA: `rounds=2`, `epiDirectSpatialRounds=1`, `spatialNeighbors=epiNeighbors=3`. Nominal EPIDirect A uses `epiNeighbors`; retain `angularNeighbors=0`.
- Retain the established S SameViewRect and A nominal rank-tile support: S +/-116 horizontal physical-subpixel addresses and +/-37 rows; A +/-4 views, +/-1 row, +/-8 logical pixels, with no refill. Freeze the exact effective configuration from the accepted source protocol.
- **User-selected temporal lookup: Fast SpatialAngular** for both ReSTIR arms: `temporalLookup=ReducedLattice`, `temporalLatticeMetric=SpatialAngular`, `temporalCameraMotion=General`, `temporalSpatialSigma=3.0` logical pixels, `temporalAngularSigma=0.5` views, and `temporalCandidates=1`. This is the bounded <=12-candidate lookup, not ExhaustiveSpatialAngular. Profile refinement does not apply to this metric. Freeze the same current implementation and cache policy for both arms; record source/binary hashes and any parity-validated optimization switches. No Profile arm or per-scene lookup selection is included.
- **User-selected SSAT settings:** Quality, linear HDR, fixed radiance ceiling disabled, energy compensation 1.0, temporal reconstruction enabled (`--no-history` absent). Retain the same adaptive outlier/history filters and internal precision as the established comparison. These are an explicitly modified HDR baseline, not untouched interactive defaults.
- No additional output accumulation, post-denoising, exposure fitting, or image registration. Score each method's final frame, including its own internal history/reconstruction. Retain raw/pre-temporal diagnostics separately.

## Camera-motion-only sequence

Run **eight independently initialized motion trajectories per scene and method**, with disjoint documented sampling streams. Pair ReSTIR variants within a replicate; use disjoint Vision sampling-index ranges for SSAT. Matching replicate labels do not imply identical random paths across engines. There is no separate stationary-camera experiment.

Compile kernels and precondition hardware first. Reset all algorithmic histories afterward, then start frame 0. Never let hardware warmup silently supply method history. Do not reset history for ordinary camera motion or between measured checkpoints.

### Motion and recovery: 128 frames

Proposed layout: 32 history-building frames at the initial pose (0..31), 64 moving frames (32..95), and 32 recovery frames at the final pose (96..127). The stationary intervals belong to this motion sequence; they are not separate static-quality arms. Static geometry and lighting, fixed intrinsics. Both engines consume the exact same serialized position/target/up samples for each scene, with applied float32 poses recorded.

For Cornell, use the established combined translation/rotation endpoint (30, 20, -25 mm and yaw/pitch/roll 1.2, -0.8, 1.5 degrees), sampled over the moving interval. For CoffeeMaker, propose scaling translation by its camera-to-convergence distance relative to Cornell's 1.2 m while retaining the same rotations. Freeze these trajectories before scoring; confirm the CoffeeMaker path after an unscored framing check. Do not tune it to favor either method. The textured Cornell uses the same path as diffuse Cornell.

Quality checkpoints: frames 31, 39, 55, 71, 87, 95, 96, 99, 103, 111, and 127. Capture the preceding frame for moving checkpoints 39/55/71/87/95 to measure adjacent-frame error differences. Hold frames share the final-pose reference. Save a representative full sequence for visual inspection if storage permits, separately from clean timing.

Use moving frames for the primary comparison, and report post-motion recovery separately. The initial hold is history preparation and a diagnostic checkpoint, not a stationary-quality result. This tests camera motion through static scenes; it does not establish support for moving geometry, animated lights, camera cuts, or changing intrinsics. Fixed-length holds do not establish asymptotic convergence; SSAT stationary paths can retain information longer than its main age cap.

The proposed core matrix is 3 scenes x 3 methods x 8 replicates = **72 motion trajectories**, each 128 frames: 9,216 total frames, including 4,608 moving frames. This excludes references, validation, and clean timing repeats. The removed stationary-only experiment and the unselected Profile lookup are outside the main matrix.

## References and validity gates

Before headline scoring:

1. Freeze source/binary/shader/scene/texture/calibration hashes and record dirty-tree patches. Use a single accepted Falcor build for both schedules. Do not transplant old temporal-off quality or timing results into the new table.
2. Check matching physical primary origins/directions, discrete view assignments, hit/depth/normal/material guides, albedo decode, and camera pose at representative starting/moving/ending poses. Include texture edges, silhouettes, and CoffeeMaker glass.
3. Compare independent high-SPP raw PT estimates from both backends at representative poses. Report backend mismatch separately from Monte Carlo noise and reconstruction error. Previously validated files can be reused only after exact configuration/hash checks.
4. Verify reset behavior, active temporal work after frame 0, first spatial pass temporal donors, actual S/A neighbor counts, and expected SSAT history use. A history-enabled flag alone is insufficient. Detect unexpected history resets throughout motion.
5. Validate finite, nonblank canonical linear output, sample counts, capture orientation and physical-channel packing. Keep transport-failure diagnostics outside timing. Failed gates stop definitive ranking for that scene; preserve failure evidence.

Use independently sampled plain-PT references, with no reuse or denoising, at every distinct scored camera pose. Begin with two independent 2048-SPP halves (4096 SPP combined); double both if reference uncertainty remains material. Estimate combined-reference noise from the half difference and require it to contribute less than 1% of the smallest measured MSE in each primary scoring domain, including predeclared difficult ROIs, before a fine ranking. Also check ranking sensitivity to the two halves. If compute/storage prevents this, report uncertainty and limit the conclusion rather than calling the reference converged. Reuse the established 16384-SPP static diffuse reference only if the frozen configuration still matches.

Do not use a static reference for a moving pose, interchange diffuse and glossy textured Cornell references, or use the old CoffeeMaker reference without its noise/backend checks.

## Metrics and aggregation

Primary image metric: linear HDR RMSE over **all physical RGB subpixels**. Although stored as RGB, the three components have different LF rays; do not treat their luminance as a co-located color measurement. Also report stabilized physical-subpixel relative RMSE and MAPE, with `epsilon = 0.01 * mean(reference)` over all physical components of that pose and no per-method epsilon changes. Record exact masks and formulas.

For scalar physical-subpixel values I and R, use `RMSE=sqrt(mean((I-R)^2))`, `relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2))`, and `MAPE=mean(abs(I-R)/(R+epsilon))`. State whether MAPE is a fraction or percent; use fractions in machine-readable results. These definitions supersede neither older per-channel nor luminance-domain metrics; do not pool them with differently defined saved scores.

For each scene/phase, average squared errors over the declared frames and independent trajectories before taking the RMSE root. Do not average images first. Give 95% confidence intervals from independent trajectory summaries; bootstrap trajectories as units, not correlated frames or pixels. Paired resampling applies to matched ReSTIR replicates; SSAT uncertainty must reflect its independent streams. Report each scene separately.

Supplementary results:

- Fixed common display transform `sRGB(1-exp(-L))`, exposure 1, for preview and display-domain RMSE/PSNR (peak 1). No reference clamp or fitted exposure.
- Predeclared texture, visibility-edge, shadow, and CoffeeMaker glass/highlight crops with matching error maps. On the glossy textured Cornell, include edge/texture contrast error and view-dependent highlight crops against the reference so blur or reflection lag is visible even if aggregate RMSE improves. Avoid output-dependent crop selection.
- Reference-compensated temporal difference error at adjacent checkpoints: RMS of `(I_t-I_(t-1))-(R_t-R_(t-1))` at the same physical display addresses. This removes reference scene change without introducing a cross-view screen-space warp. Report it as temporal error variation, not a pure flicker measure; include reference-noise sensitivity.
- Post-motion recovery error versus frames since motion stopped; visible trails, texture retention, and disocclusion crops. Natural frame differences alone are not a flicker score.
- Signed mean radiance error and high-error quantiles to expose energy shifts and rare tails hidden by the aggregate.

## Timing and claims

Run three independent profiler-off timing processes per scene/method in rotated method order, with no competing renderer: 27 timing processes total. Precondition, reset histories, and replay the same motion sequence. Measure synchronous complete render-call wall time with a GPU/device fence in both backends. Exclude compilation, scene loading, pose/seed assignment, captures/readback, logging, presentation, and disk I/O from that interval. Include all tracing, reuse/reconstruction, and required composition work.

Report moving-frame time as the headline: per-frame samples, median and p95 over frames 32..95, and the median of process medians with process ranges. Recovery and history-building costs are separate diagnostics. Collect stage breakdowns separately; label Falcor GPU timestamps and SSAT fenced host stage timers distinctly and do not compare them as identical GPU timing scopes. Record hardware, driver, clocks/power state, and tracked memory.

The main table is **quality and cost at equal fresh-path input and equal history age/trajectory**. It is not automatically an equal-time experiment. Report error versus measured cost and cumulative startup cost. Time x MSE may be descriptive but is not proof of equal-time superiority for a biased reconstruction method.

If a strict equal-time follow-up is requested, design it separately after measuring costs. At every animation timestamp it must present both methods the same pose and simulated history duration, with real sample/work settings that meet the chosen budget. Increasing true per-frame SSAT input SPP, accumulating multiple reconstructions, and allowing extra temporal updates are different experiments. Never substitute one for another silently.

## Optional causal controls

The requested three arms compare complete temporal methods. To isolate how much temporal processing contributes, propose a separately approved secondary matrix: SSA(6), SA(3), and SSAT with all history disabled, on the same current builds and scenes. Compare each temporal arm to its own control. An eight-seed PT1 raw baseline is useful for context but is not necessary to define the requested three-arm comparison. Do not expand the main matrix without agreement.

## Storage, execution, and deliverables

Design-only work does not allocate a run or launch a renderer. After scope is agreed and execution authorized, refresh the benchmark catalog and allocate a fresh D: run with `python benchmarks/manage.py allocate temporal-tssa6-tsa3-ssat-three-scenes --project falcor9`. Use a real installed Python interpreter if the WindowsApps alias is unavailable.

Place frozen runtimes, new scenes/references, captures, caches, user data, and scratch output inside that allocation. Estimate space before preparing it: one native float32 RGB frame is 44,236,800 bytes (about 42.2 MiB), and hundreds of checkpoints plus independent reference halves and runtimes are substantial. Check D: availability and allocation overhead. Never silently redirect to C: or reuse a prior E: exception; old evidence stays at its recorded location. Existing E: entries were unavailable/stale in the consulted catalog, so availability must be rechecked before depending on them.

### Capacity check, 2026-12-08 18:48 PST

Live D: free space was **145.74 GiB** (156,483,715,072 bytes). It decreased during this read-only check, so this is a snapshot, not reserved capacity. D: is exFAT with 512-KiB allocation units. One float32 RGB checkpoint occupies approximately 42.5 MiB on disk including allocation rounding.

| Component | Estimated D: footprint |
|---|---:|
| 16 checkpoints x 72 trajectories = 1,152 final images | 47.8 GiB |
| 33 distinct scene/pose references, two independent halves plus combined result | 4.1 GiB |
| One shared frozen runtime per backend, excluding debug/build files and caches | About 2.9 GiB, based on current file-size enumeration |
| Additional scene/dependency/source bundles, validation captures, reference extensions, caches, reports, and temporary working space | Allow 15-35 GiB |
| **Core campaign peak planning budget** | **About 70-90 GiB** |

This budget assumes one lossless float32 representation per quality checkpoint, accumulated reference outputs rather than individual reference samples, shared frozen runtimes across jobs, and a bounded set of diagnostic captures. It does not rely on compression savings or on deleting old evidence. Saving one full 128-frame HDR sequence per scene/method would add about 47.8 GiB; saving every frame of all 72 trajectories would consume 382.5 GiB in final images alone. The core checkpoint protocol fits the measured free space; optional full sequences and duplicate capture formats require a separate peak-space check.

Windows also reported D: `HealthStatus=Warning`, `OperationalStatus=Full Repair Needed`. Capacity sufficiency does not resolve that filesystem status. No repair, cleanup, allocation, or rendering was performed during this check; investigate the reported condition before committing an expensive campaign to this volume.

Follow-up authorized by the user: elevated **report-only `chkdsk D:`** completed on 2026-12-08 at 18:52 PST in approximately 84 seconds, exit code 0. It reported that file/folder verification completed, the filesystem had no problems, and no further action was required. No repair switches or dismount were used. A subsequent `Get-Volume` query still returned `Warning / Full Repair Needed`, so the status discrepancy remains unresolved; the clean filesystem check is not a full physical SSD test. Evidence: [CHKDSK log](../../../tmp/drive-d-check-20261209T025122583Z/chkdsk.log) and [completion metadata](../../../tmp/drive-d-check-20261209T025122583Z/completion.json).

Require all expected scene/arm/seed/phase jobs and their matching settings/hashes/completion evidence; one worker marker is not campaign completion. Refresh the catalog after the campaign. Deliver per-scene moving-camera quality/time tables, motion/recovery curves, uncertainty, matched crops/sequences, reference/backend qualifications, and a machine-readable manifest with exact metric definitions and completion audit.

## Local evidence used for this design

- [Storage and catalog rules](../../../benchmarks/README.md), [index](../../../benchmarks/INDEX.md), and machine-readable catalog.
- [Discrete temporal lookup, dataflow fix, and prior motion protocol](REDUCED_LATTICE_TEMPORAL.md).
- [Current temporal-source binding](../../Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp) and [temporal preset](../../scripts/ReSTIRPTLFReducedLattice.py).
- [Existing S6-S6-A6/S3-A3 comparison controller](../../../benchmarks/ssat_unit_energy_s3a3.py).
- [SSAT HDR, clamp, energy, transport, and capture conventions](../../../LightFieldStudio/docs/GETTING_STARTED.md).
- [SSAT recurrent signal ownership](../../../LightFieldStudio/docs/ARCHITECTURE.md), [baseline audit](../../../LightFieldStudio/docs/SSAT_BASELINE_AUDIT_2026-12-07.md), and [private common-pose replay harness](../../../LightFieldStudio/tools/profile_cornell_motion.py).
- [Textured glossy asset definition and limitations](../../../LightFieldStudio/assets/falcor_go_textured_glossy/README.md).
- [CoffeeMaker pair and unresolved qualifications](../../../LightFieldStudio/docs/COFFEEMAKER_GO_COMPARISON.md).

No claim here depends on inspecting currently unavailable E: artifacts or on a new render. Catalog labels describe recorded evidence, not newly certified campaign completion.

## Preparation implementation, 2026-12-08

The user authorized implementing the preparation above and explicitly authorized reconstructing CoffeeMaker from the saved source and generator because E: is unavailable. The allocation is `D:\Falcor9-Benchmarks\temporal-tssa6-tsa3-ssat-three-scenes\20261209T025628157319Z`. No renderer was launched during preparation.

The runner is [benchmarks/temporal_ssat/campaign.py](../../../benchmarks/temporal_ssat/campaign.py); its [operating instructions](../../../benchmarks/temporal_ssat/README.md) describe validation, reference, quality, timing, and audit phases. The frozen schedule has 210 jobs: 18 geometry checks, nine temporal validation trajectories, 66 Falcor reference halves, 18 Vision backend reference halves, 72 quality trajectories, and 27 clean timing processes. The same serialized float32 pose arrays drive both backends. Hardware warmup is 128 frames, followed by a history reset before frame 0.

CoffeeMaker was regenerated with its original materials, all three emitters at radiance 2, paired mesh conversion, and the saved missing-normal repair. CPU checks verify all 23 mesh pairs numerically; byte equivalence to the unavailable E: archive is not claimed. The private SSAT benchmark executable was compiled successfully while retaining the recorded reconstruction libraries/kernels. Runtime shader compilation, rendered camera/guide agreement, actual history use, framing, backend radiometry, reference convergence, and the existing CoffeeMaker qualifications remain GPU validation requirements before definitive results. Quality and timing launches require the completed prerequisite evidence and its review.

# Native interlaced LF cost comparison

This is the pre-implementation investigation. The subsequent user-requested [FP32 implementation](FP32_PERFORMANCE.md) retains the geometry/GGX changes and removes redundant Reconnection preparation, while explicitly accepting the documented FP32 precision limitation. References below to restored diagnostic shaders or the current baseline describe this investigation's endpoint.

Investigation: 2026-09-27 UTC. The current D3D12 renderer takes **160.795 ms with profiling disabled**, versus the historical Reservoir-Splatting **66.625 ms**. Repeated FP64 surface reconstruction, connection geometry and GGX evaluation are major measured costs. Queue construction, separate gather, selection, and fresh-path generation also cost more. This investigation does not establish that the Enhanced estimator inherently needs this overhead.

The combined geometry-plus-GGX FP32 diagnostic reaches **75.831 ms with stage profiling still enabled**, down from 164.375 ms with those same timers. It retains exact calibration arithmetic, the estimator, three rounds, and the same final attempted shift counts. This substantially narrows the measured gap, but it is **not a correctness-accepted implementation**: it includes the geometry precision change that previously failed recursive glass.

Only native interlaced Cornell diagnostic runs were made. Production shaders were restored after every probe sequence. The older checkout was read-only; its renderer was not relaunched. No quilt, convergence, or general regression suite was run.

## Workload and evidence

Both workloads use 1440 x 2560 DirectInterlaced Gaussian LF, the 18.409167 mm reverse calibration, LegacyClamp, repurposing OFF, temporal OFF, Reconnection, three equal bounce limits, and three rounds of six joint neighbors from a 25-member pool with 8-pixel/4-view support. There are 11,059,200 fresh target paths per frame. The GPU and driver match: RTX PRO 6000 Blackwell Workstation, 596.71. Scene-file SHA256 and the recorded position/target/up/focal-length/frame-height match. Both wall measurements synchronize the GPU.

Historical evidence:

- [66.625 ms run](../../../Reservoir-Splatting/results/area_restir_lf_joint_vs_pt_equal_time/joint_vs_pt_cornell_20260921_01/timing/j6/repeat_2/run.json): 24 warmup, 16 measured frames; profiler disabled. Campaign repeat medians are 66.537, 66.625, 66.640 ms.
- [Matching detailed profile](../../../Reservoir-Splatting/results/joint_reuse_optimization_profile_20260921_02/steady/profile.json): four warmup, eight recorded GPU samples. All **37 common provenance entries match** the 66.625 ms run, including renderer sources, the three recorded binaries, scene and calibration. Each run has two additional, different benchmark-wrapper/document entries. [Hash comparison](../../build/lf-deep-profile/20260927T044008Z/historical-profile-match.json).
- Some files in today's older checkout have changed since that run. `LFJointNeighbors.slang`, `LFLoadShadingData.slang` and `LFStaticParams.slang` still match; `LFPathTracer.slang`, `LFShiftMapping.slang`, the main RT shader and C++ driver do not. Historical timings are attributed to their saved provenance, not silently to today's checkout. [Live-source comparison](../../build/lf-deep-profile/20260927T044008Z/historical-live-source-match.json).

Current evidence:

- [Baseline, FP32 geometry, redundant preparation and fusion probes](../../build/lf-deep-profile/20260927T044008Z/report.json).
- [Position/factor separation, calibration and endpoint BSDF probes](../../build/lf-deep-profile/20260927T044556Z/report.json).
- [GGX precision probe](../../build/lf-deep-profile/20260927T045011Z/report.json).
- [Combined geometry/GGX probe](../../build/lf-deep-profile/20260927T045250Z/report.json).
- The runner is [run_deep_profile.py](../../tests/light_field/run_deep_profile.py). Each case saves configuration, source/deployed/binary hashes, changed shader bytes, GPU snapshots, raw HDR, counters, frame samples and process completion. Six warmup frames follow initial compilation; five synchronized frames are measured. These are short diagnostic iterations, not a repeated benchmark campaign.
- GPU samples are steady-state aggregates from the delayed profiler. They are not assigned to individual seed numbers. Wall timing excludes shader compilation, cache construction and warmup. The retained HDR is the final single frame, without accumulation or denoising.

The settings are matched at workload level, not sample-for-sample across engines. The current tracer uses TinyUniform, Power emissive sampling and Falcor 9 material/transport kernels. The older source uses Uniform and uniform emissive sampling. The scene has one emissive quad, but sampler implementations and RNG sequences still differ. Actual successful shifts, traced segments and quality are not assumed identical across engines. The saved old run does not provide matching detailed shift counters.

## Where GPU time goes

All entries below are GPU milliseconds from steady-state profiles; the older reverse and forward/gather stages are summed over three rounds. Its first selection lives outside the inclusive reuse scope, so it is explicitly included in the total selection/reuse comparison.

| Work | Older renderer | Current D3D12 | FP32 geometry probe | FP32 geometry + GGX probe |
|---|---:|---:|---:|---:|
| Fresh canonical paths | 3.30 | 9.57 | 6.18 | 4.00 |
| Initialize target reservoirs | 3.13 | 3.66 | 3.66 | 3.66 |
| Select neighbors, all rounds | 5.49 | 8.10 | 8.07 | 8.08 |
| Build shift queues | No separate stage | 9.03 | 9.04 | 9.05 |
| Reverse + forward transport + gather | 51.93 | 125.32 | 59.43 | 42.82 |
| All selection/reuse, inclusive | 57.41 | 142.98 | 77.09 | 60.49 |
| Entire frame | 66.95 | 161.56 | 91.63 | 72.75 |

The current 125.32 ms comprises **116.07 ms shifts + 9.25 ms gather**. The older 51.93 ms comprises **20.85 ms reverse + 31.07 ms forward/gather**. These are different kernel boundaries; the old forward timing already includes gathering.

With FP32 geometry, current shifts alone fall to **50.21 ms**, approximately the older renderer's combined shift-and-gather cost. Its extra queue and gather stages remain near 9 ms each. Including the selection difference, this explains much of the remaining approximately 20 ms reuse gap after the precision probe. Fresh-path generation retains another approximately 2.9 ms gap in that probe.

Adding FP32 GGX reduces shifts further to **33.54 ms** and total selection/reuse to **60.49 ms**, versus the older 57.41 ms. Thus the queue/gather architecture is a real cost, but the precision changes dominate the present gap. After both changes, current shift-plus-gather is actually faster than the old combined stages in these profiles; their different work boundaries and random paths preclude a claim of transport-kernel superiority.

## Controlled probes

Every row changes one feature from the instrumented 164.375 ms baseline. Savings overlap and must not be added. Except for the calibration probe, the final frame has identical attempted forward/reverse counts: 155,354,341 and 155,451,083. These are shift attempts, not a count of successful visibility rays.

| Probe | Mean wall ms | Difference from baseline | Final raw HDR |
|---|---:|---:|---|
| Baseline with stage profiling | 164.375 | — | Reference |
| All profiling disabled | 160.795 | -3.580 | Exact |
| FP32 surface interpolation/transform only | 112.490 | -51.886 | Changed |
| FP32 geometry-factor helpers only | 142.562 | -21.814 | Changed |
| Both geometry changes | 94.507 | -69.869 | Changed |
| FP32 tangent-component GGX intermediates only | 132.974 | -31.402 | Changed |
| FP32 geometry and GGX together | 75.831 | -88.545 | Changed; not accepted |
| Skip preliminary primary shading/footprint preparation for Reconnection | 145.762 | -18.614 | Exact |
| Existing forward/gather Fused schedule | 176.363 | +11.988 | Exact |
| FP32 calibration phase/view | 158.425 | -5.950 | Changed measurement/candidates |
| Avoid unused emissive-endpoint BSDF evaluation in Reconnection | 163.829 | -0.547 | Exact |

“Exact” means component-for-component equality of the retained Cornell frame against the same-seed baseline, not general transport acceptance. The endpoint BSDF probe changes shift GPU time by only about 0.10 ms; it is not a major demonstrated opportunity.

Full FP32 geometry is not accepted. Earlier focused recursive-glass testing failed the existing identity/Jacobian gate; see [prior precision findings](FORWARD_REUSE_PERFORMANCE.md). No tolerance was relaxed here. Position-only and factor-only changes also alter this Cornell image and have not passed their own transport gates. The factor-only capture's maximum difference is small (3.05e-5), but that does not establish glass correctness. FP32 calibration changes the measurement and candidate pool, with a maximum final component difference of 139.53; its timing is diagnostic only.

## Concrete implementation differences

**Repeated surface reconstruction.** [LoadShadingDataDynamic.slang](../../Source/Modules/ReSTIRPathTracing/LoadShadingDataDynamic.slang) obtains vertex data and replaces its position using `lfTrianglePosition()`. [LFGeometry.slang](../../Source/Modules/ReSTIRPathTracing/LFGeometry.slang) performs barycentric interpolation and an object-to-world matrix transform with double intermediates. This executes throughout fresh tracing and shifts. The older hash-matched `LFLoadShadingData.slang` uses the ordinary float vertex reconstruction. The 51.9 ms position-only probe identifies this as the largest isolated precision cost.

**Redundant primary work in the adapter.** [LFShift.slang](../../Source/Modules/ReSTIRPathTracing/LFShift.slang) prepares primary shading and footprint before [Shift.slang](../../Source/Modules/ReSTIRPathTracing/Shift.slang) prepares the same destination hit again. The former is needed for Hybrid replay/footprint decisions; it is unnecessary for the tested pure Reconnection path. Skipping it saved 18.6 ms with exact Cornell HDR. A production specialization must preserve Hybrid and camera-visible cases. The older live source also has some repeated shading preparation; duplication is not unique to this port, but the port repeats costly FP64 position reconstruction along that path.

**GGX precision is also expensive.** The LF vector form in [IsotropicGGX.slang](../../Source/Falcor/Rendering/Materials/IsotropicGGX.slang) uses double intermediates for the tangent-component denominator and division. Changing only their precision, while retaining the stable tangent-component formula, saves 31.4 ms wall and 28.3 ms in shifts. The Cornell scene's StandardMaterials have roughness 0.5; this calculation still matters despite the scene's predominantly diffuse appearance. The maximum retained HDR difference is 5.54e-4. This probe has not established the sharp-glossy identity/inverse gate, so it remains a candidate, not an accepted optimization.

**Different work organization.** The older renderer has one selection, one reverse-MIS and one forward/gather launch per round: nine launches across three rounds. It loops over selected neighbors per target and merges forward results locally. The current [reuse scheduler](../../Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp) divides 11,059,200 targets into 64 batches of up to 174,720. Four passes per batch over three rounds mean **768 reuse dispatches**, plus scratch resets/barriers. It already submits without CPU blocking once per round; repeated blocking submissions are no longer the explanation for this residual gap.

**Intermediate traffic.** [LFReuse.cs.slang](../../Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang) writes and rereads 16-byte work items, writes 20-byte forward results, and rereads source reservoirs during gather. At the observed attempt counts, queue payload write/read alone represents approximately **9.95 GB of logical accesses per frame**; active forward results represent at least another **6.21 GB**. These are code-derived logical byte counts, not measured DRAM traffic: caching, coalescing, empty slots and other fields matter. The old forward/gather design avoids that forward-result handoff. Simply enabling today's Fused option does not reproduce the older implementation: it retains batching, reverse queues, current transport and compute launch organization, and measured slower.

**Selection remains more general.** Current selection reloads/compacts up to 25 cached IDs and resolves group members, anchor weights and categorical correction. Repurposing OFF makes those groups singletons, so some work can specialize away. The older matching selector uses a cached valid count and writes selected group IDs into a narrow buffer. Its 5.49 ms versus 8.10 ms is a measured gap; an exact saving for a new singleton specialization has not been measured.

**Capacity is distinct from traffic.** Current reservoirs are 96 bytes each; old state is 20-byte reservoir plus 80-byte sample sidecar. The old representation is not smaller per complete path. Its split layout can avoid loading sidecar fields during weight-only work. Current allocation retains four full reservoir banks (4.247 GB), including a 1.062 GB history bank even with temporal disabled. The old saved memory report uses three reservoir/sidecar banks (3.318 GB). Removing unused history would reduce capacity, but an untouched allocation is not automatically a frame-time saving. Current reuse scratch plus queue remains bounded at about 68 MiB.

**Estimator and compiler differences remain.** Falcor 9 preserves the mixed-measure integrand, material component handling, replay alignment and roulette accounting. The older renderer uses its connection-density formulation. Those mathematical differences do not justify copying old weights into the new engine. Current LF compute programs request precise floating-point compilation; the old saved memory metadata records `precise_rt=false`. Current reuse launches compute; older reuse launches ray-generation programs. Both live implementations use inline `SceneRayQuery` for primary/visibility work—this is not simply “old hardware ray tracing versus new software rays.” Compiler version, register pressure, occupancy and material-code differences need disassembly or hardware counters before assigning them a cost.

## Next implementation priorities

1. Specialize the Reconnection adapter to avoid unused primary preparation, retaining Hybrid behavior. Run the focused Reconnection identity/inverse cases and Cornell output comparison; no broad campaign is needed for this step.
2. Validate FP32 intermediates in the stable tangent-component GGX formula with the focused sharp-glossy identity/inverse gates. Separately, reduce repeated accurate position reconstruction: evaluate caching immutable reconnection endpoint geometry, passing already prepared shading data, and a consistent robust FP32 reconstruction with selective precision where required. Keep the recursive-glass identity gate unchanged. The measured 52 ms position and 31 ms GGX costs make these more urgent than small endpoint-BSDF edits.
3. Prototype the older per-target reverse accumulation and forward/gather organization with current transport and estimator semantics, initially specialized to repurposing-OFF Reconnection. Preserve immutable per-round sources, empty proposals, committed candidate selection, and bounded scratch. Measure it against Compact; today's Fused result rules out claiming fusion alone solves the problem.
4. Specialize singleton selection, retain valid pool counts, and consider caching exact calibrated target coordinates instead of recomputing the compensated quotient for each shift. Preserve phase boundaries and the sampling distribution.
5. After those changes, use hardware shader/occupancy counters and compare the remaining fresh-path cost. Do not attribute the unresolved gap to Enhanced, the graphics API, or register spilling without evidence.

All four diagnostic sequences restored their original shader bytes and reaped their renderer processes. [Final verification](../../build/lf-deep-profile/final-verification.json) checks source, deployment and binary provenance against the baseline. The current accepted renderer remains at the baseline performance. No diagnostic arithmetic shortcut from this investigation has been promoted to production, and reaching 66 ms remains unproven.

# LF scheduling optimization

Measured 2026-09-27 UTC, Release/Vulkan, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, driver 596.71. This follows the [persistent joint-cache optimization](JOINT_CACHE_PERFORMANCE.md). The older Reservoir-Splatting checkout remains read-only.

## Native Cornell results

All headline runs render 1440 x 2560, repurposing OFF, Gaussian interlaced LF, six joint neighbors over three rounds, and one fresh path per physical channel target (11,059,200 fresh paths/frame). Wall timing includes `renderFrame()` and `Device.wait()` after warmup; raw captures have no accumulation or denoising. Each new run uses exactly the previous run's settings, seeds, warmup, and measured-frame count.

| Workload | Before this change | After | Speedup | After FPS |
|---|---:|---:|---:|---:|
| Matched older controls: Reconnection, 3 bounces, temporal OFF, 18.409167 mm reverse profile, 8 px / 4 view support | 921.398 ms | **289.860 ms** | **3.18x** | **3.45** |
| Original workload: Hybrid, 6 bounces, temporal ON, 5 mm profile, 30 px / 2 view support | 1,181.953 ms | **344.133 ms** | **3.43x** | **2.91** |

The matched run uses 24 warmup and 16 measured frames: median 290.301 ms, range 287.992–291.384 ms, standard deviation 1.153 ms. The original workload uses 4 warmup and 8 measured frames: median 344.203 ms, range 342.304–345.071 ms, standard deviation 0.838 ms.

**Both native HDR captures and all previously reported transport/reuse counters are bit-identical to their respective pre-optimization runs.** These gains preserve the sampled estimator. The matched run still takes about 4.35x the historical 66.625 ms result. That historical result used D3D12 and different renderer/transport code; this is not a claim of parity or a controlled backend comparison.

Initial frames remain expensive and are excluded from steady-state timing: 36.972 s for matched controls and 24.806 s for the original workload. They include allocation, compilation, and cold candidate-cache construction, not just rendering.

## Implementation

- A fixed budget of 1,048,576 candidate/shift pairs determines batch size from the requested neighbor count, capped at 262,144 targets. Six neighbors use 174,720 targets per full batch. Native J6x3 now runs **768 reuse dispatches instead of 16,200**.
- LF stages submit asynchronously. The **63 blocking submissions inside native joint reuse are removed**. GPU resource barriers and queue order preserve dependencies and scratch reuse. Synchronizing frame timing/readback still waits explicitly.
- Immutable scene, resource, and round bindings are established once per stage/round. Only batch offsets/counts change inside the loop.
- Shader variants process only the requested slots: six for this benchmark, rather than sixteen. Invalid/empty proposals within those slots still participate according to the existing estimator, including quilt's fixed-slot normalization.
- Fresh-path, initial-shift, temporal, and reuse event counters use wave-aggregated atomics. Reuse/temporal shift-attempt counts are recorded when work is queued, before divergent transport. Each queued work item is executed once. Failure/identity diagnostics retain their existing checks and tolerance.
- Temporal batching uses up to 262,144 targets, reducing the original native workload's temporal dispatches from 4,050 to **129**. Its coarse GPU temporal interval falls from 158.896 ms to **22.065 ms**.

The tradeoff is a larger bounded scratch budget: at most **112 MiB** for candidates/shifted reservoirs plus **32 MiB + 4 bytes** for the compact queue. Native J6 allocates 117,411,840 and 33,546,244 bytes respectively. Previously these were 14 MiB and 4 MiB + 4 bytes. The 1,194,393,600-byte persistent joint cache and 4,246,732,800-byte reservoir banks are unchanged. Scratch capacity is independent of native panel/quilt target count.

No transport equations, estimator weights, RNG streams, precision fixes, convergence criteria, or correctness tolerances changed.

## Separate stage profile

These are separate instrumented runs, each with two warmup and three measured frames. Per-dispatch profiler overhead is higher in the old scheduler, so these are diagnostic GPU intervals, not additive components of the headline wall timings.

| Joint reuse GPU interval | Before | After |
|---|---:|---:|
| Neighbor selection | 49.345 ms | 8.723 ms |
| Queue generation | 98.645 ms | 22.814 ms |
| Path shifts | 351.676 ms | 217.309 ms |
| Gather | 54.668 ms | 18.826 ms |
| Inclusive joint reuse | 990.913 ms | 268.943 ms |
| Inclusive interval minus those children | 436.579 ms | approximately 1.27 ms |

The new instrumented wall mean is 296.523 ms, versus 289.860 ms without per-dispatch timers. Almost all joint-reuse time is now accounted for inside the four GPU stages. Path shifting is the largest remaining cost. These measurements do not isolate FP64, individual transport checks, or backend/compiler differences.

## Validation and limits

- The complete cache-equivalence suite passes: **45 cached/uncached HDR pairs** with transport diagnostics enabled. Additionally, **all 90 captures and their event counters match the pre-optimization renderer exactly**, covering Hybrid/Reconnection, Point/Gaussian, repurposing ON/OFF, unequal anchor weights, motion, and resets.
- **Seven scheduling-boundary cases pass exact before/after HDR and all per-frame event counters:** Hybrid and Reconnection J6 partial batches, 16-neighbor combined reuse, zero neighbors with temporal reuse spanning a batch boundary, 16-neighbor quilt reuse, recursive glass over twelve frames, and unequal-anchor repurposing. Scratch/queue bounds are checked.
- **All three native benchmark captures** (both headline workloads and the stage profile) match their respective earlier HDR and event counters exactly, with finite/nonnegative/nonblank output and successful process cleanup.
- **31 transport cases passed** at the unchanged tolerances, including recursive glass and closed-glass Reconnection in Point/Gaussian modes. The broader 40-case run was deliberately stopped after these completed cases to honor the user's request to finish promptly; the remaining reset cases and an additional four-case native acceptance sweep were not rerun.
- **All six non-LF PT/ReSTIR PT/AreaReSTIR regression images match HEAD exactly**, and **all ten LF unit tests pass** (seven Vulkan shader tests and three CPU tests). Deployed shaders were restored and all three native runs' 72 source, 63 deployed-shader, and three binary hashes were verified against the final renderer.

The larger 321 x 193 Cornell/Hybrid/Gaussian diagnostic probe uncovered **pre-existing transport failures before any renderer changes**. Across its three frames, initial identity failures are [1, 0, 2], repeated-identity failures [0, 0, 2], and reuse-inverse failures [7, 0, 2]. One grazing connection records identity Jacobian 1.001628637 instead of 1. These failures are retained, the original assertion/tolerance is unchanged, and the expanded probe is not accepted. Scheduling equivalence uses exact old/new outputs separately from transport acceptance; it does not turn these existing failures into passes.

The earlier convergence campaign was not repeated for this scheduling-only change. Exact before/after comparisons establish preservation for the tested realizations, not universal transport correctness.

## Evidence

- [Matched native run](../../build/lf-benchmarks/20260927T030547Z-go-cornell-joint3-legacy-cached/summary.json), [raw HDR](../../build/lf-benchmarks/20260927T030547Z-go-cornell-joint3-legacy-cached/native-raw.PathTracer.color.0.exr), [preview](../../build/lf-benchmarks/20260927T030547Z-go-cornell-joint3-legacy-cached/native-preview.png)
- [Original temporal-enabled workload](../../build/lf-benchmarks/20260927T030641Z-go-cornell-joint3-original-cached/summary.json)
- [Stage profile](../../build/lf-benchmarks/20260927T030715Z-go-cornell-joint3-legacy-stages-cached/summary.json)
- [45 cache comparisons](../../build/lf-validation/joint-cache-20260927T025018Z/report.json), [90 before/after comparisons](../../build/lf-validation/joint-cache-20260927T025018Z/before-after-report.json)
- [Scheduling baseline](../../build/lf-validation/scheduling-20260927T024603Z/report.json), [optimized comparisons](../../build/lf-validation/scheduling-20260927T030147Z/report.json)
- [31 completed transport cases](../../build/lf-validation/scheduling-transport-20260927T030147Z/report.json), [six non-LF regression comparisons](../../build/lf-validation/regression-20260927T032244Z/report.json), [final verification](../../build/lf-scheduling-final-verification.json)
- [Pre-existing expanded transport failure](../../build/lf-validation/scheduling-20260927T024133Z/joint-Hybrid-tail/frame-statistics.json)

Every benchmark directory retains the invoked scripts, settings, camera, calibration, source/deployed-shader/binary hashes, frame times, profiler records, and process result. `run_benchmark.py --reference DIRECTORY` enforces matching workload controls and exact HDR/event-counter equality; `run_scheduling.py --reference DIRECTORY` checks the boundary cases against a captured baseline. `run_validation.py --output NEW_DIRECTORY` preserves prior acceptance evidence.

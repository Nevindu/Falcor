# FP32 rays and forward-reuse optimization

Superseded precision policy: [FP32_PERFORMANCE.md](FP32_PERFORMANCE.md) records the user-requested return to FP32 transport, preservation of calibrated phase arithmetic, removal of redundant Reconnection preparation, and expected glass precision failures. The retained-FP64 policy below describes the previous version.

Subsequent [DirectX 12 bring-up](DIRECTX12.md) runs this native interlaced workload at 164.59 ms after fixing backend compatibility issues. The results below remain the earlier Vulkan measurements.

The later [implementation cost comparison](IMPLEMENTATION_COST_COMPARISON.md) measures 160.80 ms with profiling disabled and isolates the remaining FP64 geometry, duplicate preparation, selection, queue and gather costs against a historical profile matching the 66.625 ms renderer provenance.

Implemented 2026-09-27. Measurements use the same native 1440 x 2560 Cornell workload as the focused shift probes: Gaussian interlaced LF, repurposing OFF, temporal OFF, Reconnection, three equal bounce limits, six joint neighbors over three rounds, and 11,059,200 fresh paths per frame. RTX PRO 6000 Blackwell, Vulkan. Each timing run uses two warmup frames and three measured frames with per-stage instrumentation; this is a short iteration, not a benchmark campaign.

## Result

| Version | Instrumented mean wall time | Shift GPU time |
|---|---:|---:|
| Previous scheduler, original precision | 294.82 ms | 217.38 ms |
| Final Compact: FP32 rays, early rejection, 20-byte results | **187.46 ms** | **120.06 ms** |
| Optional forward-shift/gather fusion | 187.09 ms | 63.15 ms reverse + 85.83 ms forward/gather |

The default is **Compact**. Forward-only fusion is effectively tied in this small sample, so it is available as an explicit `lightFieldOptions.reuseSchedule="Fused"` option, not promoted as a speed improvement. The final compact median is 187.229 ms, range 187.069–188.082 ms. The historical Reservoir-Splatting 66.625 ms remains faster; no backend comparison or parity claim is made.

The first experiment fused both forward and reverse transport into one target kernel. It regressed to 662.16 ms and was rejected. The retained variant commits candidates and queues reverse work in the selection pass, traces reverse shifts separately, then evaluates and immediately merges each forward proposal. It reduces native reuse dispatches from 768 to 576 without storing per-candidate forward reservoirs. These measurements establish the regression but do not by themselves identify register spilling/occupancy as its hardware cause.

## Retained changes

- LF camera-ray arithmetic uses shared FP32 dot/normalization helpers with explicit operation order. Fresh tracing, shifts, and matched conventional LF PT use the same ray model. Calibration phase arithmetic is unchanged.
- Surface interpolation/transformation and connection geometry retain their previous double intermediates. Full FP32 geometry failed the recursive-glass identity gate (including Jacobians 0.9986866 and 1.002317 for expected 1); this version was rejected. The tolerance remains `1e-5 + 1e-3 * abs(expected)` with the existing Jacobian test.
- LF shifts reject zero/invalid throughput before further connection work and reject invalid final integrands/Jacobians before tracing visibility. Empty proposals and reverse compensation remain in the estimator; there are no retries or copied-radiance fallbacks.
- Compact forward results store only the integrand, mapping Jacobian, and updated connection Jacobian: **20 bytes instead of 96**. Immutable source fields reconstruct the selected path in gather. Temporal scratch remains full-reservoir storage.
- Reuse validation code is specialized by `validateTransport` at shader compilation; enabling it retains the same checks. Ordinary event counters remain enabled and wave-aggregated.

Native compact scratch is 37,739,616 bytes (about 36 MiB), down from 117,411,840 bytes (about 112 MiB), with the same approximately 32 MiB queue. The fused schedule uses about 16 MiB scratch plus a 16 MiB reverse queue. Its unused forward-buffer placeholder is 20 bytes. Reservoir banks and the persistent joint cache are unchanged. With temporal enabled, combined candidate/result/temporal scratch is bounded at 84 MiB, separately from the queue.

## Validation scope

The FP32 camera shader test and the twelve-frame mixed-precision recursive-glass probe passed. Focused final checks compare Compact/Fused with identical seeds for unequal-anchor joint reuse, 16-slot quilt reuse, and recursive glass, including per-frame transport diagnostics and event counts. Point/Gaussian pure-Reconnection glass probes are checked separately. Results are retained in the evidence below; this iteration deliberately does not rerun the full convergence, native-quilt, reset, or non-LF regression campaigns.

Shader fusion can change FP32 rounding. The native compact/fused captures have identical event counts, with a maximum observed component difference of 4.58e-5. Cross-schedule comparisons use the existing absolute-plus-relative transport tolerance rather than claiming bit identity. A full FP32 geometry change is not accepted by these comparisons.

## Evidence

- [Previous short baseline](../../build/lf-shift-probes/20260927T033021Z/report.json)
- [Final Compact native run](../../build/lf-benchmarks/20260927T035925Z-go-cornell-joint3-legacy-stages-cached-compact/summary.json)
- [Forward-only Fused native run](../../build/lf-benchmarks/20260927T035617Z-go-cornell-joint3-legacy-stages-cached-fused/summary.json)
- [Rejected combined-fusion run](../../build/lf-benchmarks/20260927T035336Z-go-cornell-joint3-legacy-stages-cached-fused/summary.json)
- [Rejected full-FP32 geometry diagnostics](../../build/lf-validation/fp32-targeted-v2/recursive-glass/frame-statistics.json)
- [Mixed-precision glass diagnostics](../../build/lf-validation/fp32-ray-only-v3/recursive-glass/frame-statistics.json)
- [Final Compact/Fused checks](../../build/lf-validation/reuse-compare-20260927T035957Z/report.json)
- [Final verification](../../build/lf-forward-final-verification.json)

The native runs retain full configuration, source/deployed/binary hashes, timing samples, raw HDR, and process results. The Fused timing was recorded before changing the option's default back to Compact; that run explicitly selected Fused. The final comparison checks both schedules on the final build. The older checkout remains read-only.

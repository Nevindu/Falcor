# LF FP32 performance policy — 2026-09-27

The subsequent queue/selection optimization and current execution default are
recorded in [REUSE_EXECUTION_PERFORMANCE.md](REUSE_EXECUTION_PERFORMANCE.md).
The timings below are the FP32 baseline before that optimization.

At the user's explicit request, LF transport uses FP32 again, including triangle interpolation/world transforms, connection geometry factors, punctual-light distance falloff and the tangent-component GGX distribution. The numerically stable GGX formula is retained. Interlaced calibration phase/view arithmetic, including the D3D12 compensated quotient, is unchanged and retains its double intermediates.

Pure Reconnection skips the preliminary primary shading/footprint preparation in `LFShift.slang`; `shiftPath()` performs the required destination shading preparation once. Hybrid retains primary footprint calculation and prefix replay. Shared FP32 geometry helpers preserve the same formulation in fresh tracing and shifts. No estimator weights, neighbor selection, proposal accounting or reuse rounds were changed.

**Known and explicitly accepted precision tradeoff:** some grazing recursive-glass paths are expected to fail the existing identity/inverse tolerances with FP32. The earlier 12-frame FP32 test recorded 2 initial identity failures in 10,072 checks and 16 reuse inverse failures in 633,266 checks. Identity Jacobians included 0.9986866 and 1.002317 instead of 1. This is a precision limitation, not a blanket exemption for unrelated failures or nonfinite output.

Validation shaders, counters, Python assertions and tolerances are unchanged. A run with these failures remains a failed strict transport test, even though the user has chosen the FP32 performance tradeoff. Historical all-pass acceptance results apply to their recorded versions and must not be presented as full acceptance of this version.

The performance investigation and individual precision probes are recorded in [IMPLEMENTATION_COST_COMPARISON.md](IMPLEMENTATION_COST_COMPARISON.md). The older Reservoir-Splatting checkout remains read-only.

## Focused results

Native D3D12 Cornell, 1440 x 2560, Gaussian interlaced, repurposing OFF, temporal OFF, Reconnection, J6 over three rounds, three equal bounce limits, 18 mm reverse profile, Compact schedule. Six warmup frames after initial compilation, five synchronized measured frames:

| Measurement | Mean | Median | Range |
|---|---:|---:|---:|
| Profiling disabled | **66.068 ms** | 66.111 ms | 65.654–66.513 ms |
| Stage profiling enabled | 68.316 ms | 68.383 ms | 67.469–69.069 ms |

This short run is approximately at the historical Reservoir-Splatting 66.625 ms level; it is not a repeated benchmark campaign or a quality-equivalence claim. The previous instrumented production baseline was 164.375 ms. Fresh paths remain 11,059,200 per frame; source lifetimes, three rounds and estimator normalization are unchanged.

- [Uninstrumented native results](../../build/lf-deep-profile/20260927T120519Z/report.json).
- [Instrumented native results](../../build/lf-benchmarks/20260927T120222Z-go-cornell-joint3-legacy-stages-cached-compact-d3d12/summary.json). Shift GPU time is 26.217 ms; selection 8.084 ms, queue 9.098 ms, gather 9.369 ms.
- [Exact native HDR comparison](../../build/lf-benchmarks/20260927T120222Z-go-cornell-joint3-legacy-stages-cached-compact-d3d12/prior-fp32-comparison.json) against the previous geometry/GGX FP32 probe, at the same final-frame seed. Removing redundant preparation and using shared FP32 helpers preserves that capture exactly.
- [Calibration test](../../build/lf-fp32-camera.log): one `LightFieldCameraInterlaced` D3D12 test passed. The calibration source hash is unchanged from the earlier mixed-precision baseline.
- [Reconnection generation and recursive glass](../../build/lf-validation/fp32-production-20260927/): both passed on D3D12. Recursive glass runs 12 frames, with 10,072 initial identity checks and 631,998 reuse inverse checks; zero failures in this run.
- [Closed-glass Reconnection Gaussian](../../build/lf-validation/fp32-reconnection-20260927/): passed, including the unchanged unsupported-delta-domain checks.

These passing D3D12 cases do not erase the earlier Vulkan FP32 failures or establish full transport/convergence acceptance. The expected-failure note above remains applicable. No quilt, full convergence, broad regression or benchmark campaign was run. [Final verification](../../build/lf-fp32-production-verification.json) records deployed provenance and process cleanup.

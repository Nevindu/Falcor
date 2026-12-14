# Focused shift-cost diagnosis

Performance iteration policy: test one hypothesis at a time with short matched measurements and only the correctness checks affected by a retained change. Do not rerun the full acceptance suite, convergence campaign, or every benchmark after each iteration.

2026-09-27, same RTX PRO 6000 Blackwell/Vulkan deployment and native 1440 x 2560 Cornell workload: Gaussian interlaced, repurposing OFF, Reconnection, three bounces, temporal OFF, six joint neighbors over three rounds. Each probe uses two warmup frames and three measured frames with separate stage timers. These are diagnostic timings, not a new accepted speed result.

| Isolated change from baseline | Frame mean | Shift GPU mean | Exact baseline HDR |
|---|---:|---:|---|
| None | 294.82 ms | 217.38 ms | Yes |
| FP32 only in `LightField.rayAt()` | 199.65 ms | 124.60 ms | No |
| FP32 only in `LFGeometry.slang` surface interpolation/transform and geometry factor | 220.16 ms | 145.76 ms | No |
| Compile out the disabled reuse validation branch | 293.86 ms | 216.72 ms | Yes |

The ray probe saves approximately 93 ms inside shifting; the geometry probe saves approximately 72 ms. **These are separate experiments and their savings must not be added.** Fresh-path counts, dispatches, and scratch capacity are unchanged. The baseline has 155,477,282 forward and 155,565,966 reverse attempts; ray FP32 differs by only +91/-66, and geometry FP32 by -2/0. The timing reductions are not explained by dropping substantial transport work.

Precision overhead was not isolated in the preceding scheduling measurements. These probes show that broad binary64 ray construction and surface reconstruction added during the LF port are major contributors on this GPU. The older renderer's LF ray construction uses ordinary float arithmetic. This does not establish the entire remaining backend/transport difference or imply that removing precision is a correct optimization.

Both FP32 probes change HDR output and have not passed identity/glass transport gates. **Neither approximation is retained.** The production shaders were restored byte-for-byte in `finally`; all four renderer processes exited and were reaped. Compiling out disabled validation has negligible frame benefit, so it is not the next optimization target.

The next targeted implementation should reduce repeated binary64 work: hoist camera-constant calculations out of each shift, avoid loading/reconstructing the same primary surface twice, and then consider a consistent lower-cost ray/position reconstruction shared by fresh tracing and shifts. Retain the existing tolerance. Validate each retained math change with the relevant ray/identity and glass cases plus one short native comparison; reserve broader validation for a consolidated change.

Evidence: [raw probe report](../../build/lf-shift-probes/20260927T033021Z/report.json), [restoration hashes](../../build/lf-shift-probes/20260927T033021Z/restoration.json). Each case retains its exact experimental deployed shaders, source/deployed/binary hashes, settings, profiler samples, raw HDR, and process result. Run selected probes explicitly with `tests/light_field/run_shift_probe.py baseline ray-fp32`; the tool requires exclusive use of the shader deployment and restores it on completion or failure.

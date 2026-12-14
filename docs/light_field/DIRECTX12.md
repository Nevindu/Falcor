# DirectX 12 bring-up and native interlaced timing

2026-09-27 UTC. Windows Developer Mode is enabled. The existing Windows Release configuration includes both D3D12 and Vulkan; `Mogwai --device-type d3d12` now creates the RTX PRO 6000 Blackwell device successfully.

## Required compatibility fixes

- Replace LF double `dot()` calls with scalar FP64 multiply/add on D3D12. The original calls compiled to invalid `dx.op.dot3.f64` instructions. Vulkan retains its existing dot implementation.
- Explicitly pad LF camera snapshots and filter parameters to match D3D12 constant-buffer rows. The former tightly packed host snapshots provided incorrect camera values on D3D12, resulting in blank output and zero reusable paths. Host layout assertions and the interlaced camera shader check cover the corrected layout.
- Correct the calibrated quotient's division residual in FP64 on D3D12 before rounding to FP32. Without this, tested view coordinates matched approximate reciprocal multiplication rather than the CPU calibration arithmetic. The exact phase comparison passes with the correction; tolerances are unchanged.
- Add `--device-type` to the benchmark and validation drivers. Validation provenance now records the actual graphics API instead of a hardcoded Vulkan label. Split the camera test into interlaced and quilt cases so this iteration runs only the relevant interlaced case.

## Native result

1440 x 2560 DirectInterlaced, Gaussian, repurposing OFF, temporal OFF, Reconnection, three equal bounce limits, six joint neighbors over three rounds, Compact scheduling. The configuration matches the previous 187.46 ms Vulkan run. Each frame traces 11,059,200 fresh paths; S/A reuse is active. Two warmup frames and three measured frames follow initial shader compilation.

| Backend | Mean synchronized frame time | Measured range | FPS from mean |
|---|---:|---:|---:|
| Earlier Vulkan run | 187.46 ms | 187.07–188.08 ms | 5.33 |
| DirectX 12 | **164.59 ms** | **163.57–165.16 ms** | **6.08** |

Frame time is 12.2% lower than the earlier Vulkan result (1.14x throughput). This remains 2.47x the historical Reservoir-Splatting 66.625 ms. The comparison uses the existing Vulkan measurement, not a new alternating-backend benchmark campaign.

The first D3D12 frame took 40.3 seconds to compile shaders and initialize resources; it is excluded from steady-state timing. The failed attempt before fixing the camera layout produced a misleading 32.7 ms warmup with zero reuse shifts and was rejected.

The D3D12 GPU profiler capture includes an earlier warmup frame. **Use the synchronized wall timings above; do not interpret the aggregate GPU-frame mean or this capture's stage averages as an aligned backend comparison.** Correcting profiler capture latency is separate follow-up work.

## Focused validation

- Interlaced camera: passes on D3D12 and Vulkan, including exact calibrated views, reversal, rolled-camera snapshots, and ray round trips.
- D3D12 Reconnection/Gaussian generation: passes.
- D3D12 twelve-frame recursive glass with Hybrid shifting and temporal reuse: passes.
- D3D12 Reconnection/Gaussian closed glass: passes.
- All three render probes retain their original transport tolerances and report zero transport failures. This is focused bring-up validation, not full D3D12 acceptance or convergence validation.
- Native raw HDR is finite, nonnegative, and nonblank. The final frame records 155,291,758 forward and 155,379,312 reverse reuse shifts. Scratch remains 37,739,616 bytes plus a 33,546,244-byte queue; the dispatch count is 768.
- Final native provenance verifies 73 source, 64 deployed-shader, and three binary hashes. Render/test processes exited. The older checkout remains read-only.

## Evidence and reproduction

- [Native summary](../../build/lf-benchmarks/20260927T042929Z-go-cornell-joint3-legacy-stages-cached-compact-d3d12/summary.json)
- [Raw native HDR](../../build/lf-benchmarks/20260927T042929Z-go-cornell-joint3-legacy-stages-cached-compact-d3d12/)
- [Verification summary](../../build/lf-d3d12-verification.json)
- [Focused render checks](../../build/lf-validation/d3d12-layout-20260927/)
- [D3D12 camera check](../../build/lf-d3d12-camera-v3.log)
- [Vulkan camera check](../../build/lf-vulkan-camera-layout.log)

```text
cmake --build build/windows-ninja-msvc --config Release --target Mogwai PathTracer FalcorTest -j8
python tests/light_field/run_benchmark.py --device-type d3d12 --workload legacy --profile-stages --schedule Compact --warmup 2 --frames 3
```

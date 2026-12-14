# Persistent joint cache and native timing

Measured 2026-09-27 UTC on an NVIDIA RTX PRO 6000 Blackwell Workstation Edition, driver 596.71, Vulkan, Release build. This is the uncommitted LF implementation on `restir_lightfields`, based on `759aad033ff610fb0d82c74f7e0a508d0096d5f2`. Each benchmark retains source, deployed-shader, and binary SHA-256 hashes, configuration, camera, calibration, frame timings, profiler records, raw HDR, and process status.

## Result

Persistent joint guidance and candidate caching reduced the original native Cornell workload from **29,901.874 ms to 1,181.953 ms per frame (25.3x)** with its settings unchanged. With controls matched to the older J6-default benchmark, the current renderer takes **921.398 ms (1.085 FPS)**. It remains substantially slower than the older reported 66.625 ms; this change does not establish performance parity.

All runs render 1440 x 2560, Gaussian DirectInterlaced, repurposing OFF, six joint neighbors over three rounds, and one fresh path per physical channel target per frame: **11,059,200 fresh paths**. Reuse rounds do not trace additional independent fresh samples. Captures are raw single frames, without accumulation or denoising.

| Run | Mean wall ms | Median ms | Range ms | Warmup / measured frames |
|---|---:|---:|---:|---:|
| Original workload, before caching | 29,901.874 | 29,898.136 | 29,891.258–29,929.219 | 4 / 8 |
| Original workload, cached | 1,181.953 | 1,176.022 | 1,169.655–1,206.231 | 4 / 8 |
| Older benchmark controls, cached | 921.398 | 921.363 | 913.805–930.458 | 24 / 16 |

Timing encloses `renderFrame()` and `Device.wait()`. Initial frames are excluded, and coarse profiler scopes are enabled consistently. Detailed per-dispatch stage timers are disabled for the table above.

The original workload uses Hybrid shifting, six equal bounce limits, temporal reuse, the 5 mm Go profile, and joint support of 30 pixels / 2 views. The matched run uses Reconnection, three equal bounce limits, temporal OFF, the exact older 18.409167 mm reverse profile, and support of 8 pixels / 4 views. Both use compact retrace scheduling and preserve Falcor 9's transport and estimator.

The matched run uses the historical run's camera and calibration; the calibration and Cornell scene script hashes match its recorded provenance. The older **66.625 ms** is the median-based result retained in the [reference report](../../../Reservoir-Splatting/results/area_restir_lf_joint_vs_pt_equal_time/joint_vs_pt_cornell_20260921_01/REPORT.md), not a new measurement of that checkout. These are matched controls across different renderer implementations, not proof of identical execution, backend, or samples. The reference checkout was kept read-only.

## What changed

`cacheJointNeighbors` defaults to true. Joint reuse stores nominal depth guidance and a sorted pool of 25 group IDs per target across static frames and rounds. Each frame and round still draws a new subset from the existing neighbor RNG. The cache never stores random anchors, selected subsets, path-shift outcomes, or radiance.

Camera origin/U/V/W, dimensions, scene/transport changes, explicit history resets, recompilation, and LF option changes invalidate the cache. Non-unit anchor weights use separate fresh-source and later-round pools, preserving the existing weighting and floating-point arithmetic. Unit weights share one pool.

At native Go resolution the cache adds **1,194,393,600 bytes (1.19 GB)** with one pool variant, or 2,300,313,600 bytes with two. This is persistent guidance/group-ID storage. Path-shift scratch remains **14 MiB**, and the compact queue remains **4 MiB plus its counter**. Reservoir banks remain 4,246,732,800 bytes in these runs. Statistics confirm one cache build and no further rebuilds during every measured static sequence.

These are steady-state gains. Initial frames still took **31.53 s** for the original cached workload and **41.75 s** for the matched run, including shader compilation, allocation, and cold cache construction. Those totals are not isolated cache-build timings. Native moving-camera cache rebuild cost has not been benchmarked separately.

## Selection and shifting profile

A separate matched run enables `profileReuseStages`, which defaults to false. It measured 1,077.082 ms wall time over three frames after two warmups; the additional per-dispatch timers have material overhead. Do not substitute its stage times into the 921.398 ms headline measurement.

| Instrumented joint-reuse stage | Mean GPU interval ms |
|---|---:|
| Selection from cached pools | 49.345 |
| Compact shift queue generation | 98.645 |
| Forward/reverse path shifts | 351.676 |
| Reservoir gathering | 54.668 |
| Sum of these child scopes | 554.334 |
| Inclusive joint-reuse scope | 990.913 |

The inclusive interval exceeds its children by 436.579 ms. Counter clears, barriers, submission gaps, synchronization, and other unscoped work lie in this interval; this is not a measurement of CPU time alone. The implementation still schedules 1,350 batches per round, four kernels per batch: **16,200 dispatches and 63 blocking submissions** across three rounds. The matched run's final frame reports 155,544,609 forward and 155,630,536 reverse shift attempts.

Caching removed repeated full candidate search as the dominant recurring cost. Path shifts are now the largest separately measured kernel stage; dispatch/submission overhead also needs attention before approaching the historical timing. No precision, estimator, tolerance, or batching changes were made to obtain these results.

## Validation

- **45 cached/uncached raw HDR pairs are bit-identical**, spanning Hybrid/Reconnection, Point/Gaussian, repurposing ON/OFF, and static/moving cameras. Repurposing ON uses unequal anchor weights and exercises both cache variants. Tests also exercise vertical/rolled/projection changes, material updates, explicit reset, dimensions, calibration, convergence, radius, anchor weights, filter, boundary, and grouping changes. Transport diagnostics pass with the existing tolerance.
- **10 FalcorTest cases pass:** seven Vulkan GPU cases and three CPU cases. The new GPU neighbor-draw test checks repeatability, RNG alignment, unique valid selections, fresh round-dependent subsets, and selection frequencies.
- **Six non-LF regression images are identical to HEAD (MSE 0):** ordinary PT, ReSTIR PT, and AreaReSTIR, each on two existing scenes.
- All three native runs have finite, nonnegative, nonblank 1440 x 2560 raw HDR, the expected fresh-path/reuse counts, bounded scratch storage, successful exits, and reaped renderer processes. All 71 recorded source hashes, 62 deployed shader hashes, and three binary hashes per run still match after regression shader restoration.

The cache-equivalence suite uses small GPU renders to compare exact realizations. The earlier full transport/convergence acceptance campaign was not repeated; its evidence remains in [ACCEPTANCE.md](ACCEPTANCE.md). These native measurements cover static Cornell interlaced rendering, not native quilt performance or general moving scenes.

## Evidence and reproduction

- [Original uncached timing](../../build/lf-benchmarks/20260927T011600Z-go-cornell-repurpose-off-joint3/summary.json)
- [Original cached timing](../../build/lf-benchmarks/20260927T021627Z-go-cornell-joint3-original-cached/summary.json)
- [Matched cached timing](../../build/lf-benchmarks/20260927T021744Z-go-cornell-joint3-legacy-cached/summary.json), [native preview](../../build/lf-benchmarks/20260927T021744Z-go-cornell-joint3-legacy-cached/native-preview.png), [raw HDR](../../build/lf-benchmarks/20260927T021744Z-go-cornell-joint3-legacy-cached/native-raw.PathTracer.color.0.exr)
- [Separate stage profile](../../build/lf-benchmarks/20260927T021928Z-go-cornell-joint3-legacy-stages-cached/summary.json)
- [Cache equivalence report](../../build/lf-validation/joint-cache-20260927T020447Z/report.json)
- [Non-LF regression report](../../build/lf-validation/regression-20260927T022059Z/report.json)
- Final unit logs: [GPU](../../build/lf-joint-cache-final-gpu.log), [options](../../build/lf-joint-cache-final-options.log), [grouping/index](../../build/lf-joint-cache-final-groups.log).

From the Falcor root, with the Release renderer built and Python dependencies installed:

```powershell
python tests/light_field/run_joint_cache.py
python tests/light_field/run_benchmark.py --workload original --warmup 4 --frames 8
python tests/light_field/run_benchmark.py --workload legacy --warmup 24 --frames 16
python tests/light_field/run_benchmark.py --workload legacy --profile-stages --warmup 2 --frames 3
python tests/light_field/run_regression.py
build/windows-ninja-msvc/bin/Release/FalcorTest.exe --device-type vulkan --test-case LightField
build/windows-ninja-msvc/bin/Release/FalcorTest.exe --test-case LightFieldOptions
build/windows-ninja-msvc/bin/Release/FalcorTest.exe --test-case LightFieldGroup
```

Each render harness creates a unique output directory. `--uncached` is available for diagnostic timing; it deliberately repeats the expensive search.

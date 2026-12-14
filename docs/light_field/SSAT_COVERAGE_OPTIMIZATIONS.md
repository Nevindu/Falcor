# Wider SSAT kernels and moving windows: exact-selection optimizations

Three implementation changes were tested independently against the saved fixed-nine-row and moving-five-row selectors. Successful independent changes were then combined. Query locations, gather radius, kernel arithmetic, eligibility, race seeds and selected neighbours remain unchanged for each respective selector.

[Timing plot](<D:/Falcor9-Benchmarks/ssat_coverage_optimizations/20261001T083945Z/optimization-timings.png>) · [Complete results](<D:/Falcor9-Benchmarks/ssat_coverage_optimizations/20261001T083945Z/results.json>)

## Results

Whole-frame time is the median of three fresh-process medians, each measured over 16 frames after 24 warmups. Preselection is a separate three-frame GPU mean with stage profiling enabled and all neighbour capture/reuse diagnostic counters disabled. It is not substituted for the unprofiled whole-frame measurement.

### Fixed nine-row coverage

| Variant | Frame ms | Change vs control | Preselection GPU ms | Process medians, ms |
|---|---:|---:|---:|---|
| Control | 117.781 | +0.00% | 64.589 | 118.197, 117.735, 117.781 |
| Precomputed ownership | 119.441 | +1.41% | 65.776 | 119.441, 118.930, 119.517 |
| Skip duplicate scan | 110.515 | -6.17% | 57.218 | 110.565, 110.515, 110.438 |

Fastest measured variant: **Skip duplicate scan**, 6.17% lower frame time than this run's control.

### Moving five-row windows

| Variant | Frame ms | Change vs control | Preselection GPU ms | Process medians, ms |
|---|---:|---:|---:|---|
| Control | 130.385 | +0.00% | 77.527 | 130.933, 130.379, 130.385 |
| Fixed band pools | 113.245 | -13.15% | 60.362 | 113.243, 113.305, 113.245 |
| Precomputed ownership | 132.515 | +1.63% | 79.635 | 132.930, 132.437, 132.515 |
| Skip duplicate scan | 121.002 | -7.20% | 67.923 | 121.313, 120.917, 121.002 |
| Combined | 107.652 | -17.44% | 54.574 | 107.652, 107.777, 107.395 |

Fastest measured variant: **Combined**, 17.44% lower frame time than this run's control.

## What changed

1. **Fixed band pools (moving mode):** store pools by upper/middle/lower band, assign the original round seeds to those pools once, and map completed pools back to their original rounds. Per-row eligibility is then independent of each target's randomized window order. The specialization applies to three rounds; other round counts retain the prior path.

2. **Precomputed ownership:** before enumerating rows, build seven packed maps. Each map stores the earliest valid family owning each of five pixel columns, with three bits per column; all three physical subpixels in a column share its owner. Reuse those maps on each row instead of repeatedly intersecting a candidate interval with every earlier query footprint. Row-dependent angular intervals are still evaluated normally. Candidate enumeration order and first-visit ownership are preserved. This is scoped to the existing horizontal-shear PrunedRace path.

3. **Unique insertion:** add a selection-heap insertion method without the redundant retained-ID duplicate scan, used only by the already-deduplicated PrunedRace traversal. The generic insertion path and exhaustive reference retain duplicate checks. Heap comparisons and ID tie breaking are unchanged.

Independent changes qualify for combination when their median frame time improves by more than 1% and all three process medians are below all three control medians. This is a practical screening rule, not a statistical significance claim. Combined changes are measured and validated again; combining improvements is not assumed to be additive.

| Mode | Changes qualifying for combination |
|---|---|
| fixed9 | Skip duplicate scan |
| moving5 | Fixed band pools, Skip duplicate scan |

## Selection and image validation

All 8 variants, including rerun controls and any combinations, passed the exhaustive-enumeration GPU comparison. The fixture tests 1/3/8 rounds, 1/6/16 slots, native/small/1×1 dimensions, both view orders, multiple shears and spatial sigmas, weight-bound safety and ordered selected-ID equality.

For every variant, all eight native HDR images were compared pixel for pixel with the respective saved selector. All sampled neighbour-ID buffers and target-guidance buffers also match bit for bit. Each native capture contains 8,186 sampled targets × 3 rounds × 6 slots; across eight seeds that is 1,178,784 ordered slots per variant. This is a sampled ID audit, complemented by full-resolution HDR equality and exhaustive enumeration at the GPU fixture's test targets.

No new quality estimate is needed because the HDR pixels are identical. The preserved previous eight-seed means are:

| Selector | MAPE | RMSE | Relative RMSE | Distinct neighbours over three rounds |
|---|---:|---:|---:|---:|
| fixed9 | 0.172214 | 0.581940 | 0.351969 | 12.222 |
| moving5 | 0.172161 | 0.576451 | 0.335970 | 13.604 |

## Scope and reproduction

GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition; API: Direct3D 12.

Cornell at 1440×2560, DirectInterlaced, one initial tree, six neighbours per round and three rounds. Temporal reuse, repurposing and compatibility guiding are off. The scene, camera, calibration and quality/timing seeds are fixed. Fresh controls were rerun in this campaign; timing comparisons use these controls rather than historical timings.

The first timing process follows the eight image/ID captures; instrumented profiling occurs afterward with neighbour diagnostics explicitly disabled. The second timing pass uses reversed variant order and the third an interleaved order. All timing runs use the same warmup and measured seeds. No concurrent Mogwai or FalcorTest process is allowed at launch.

Only the isolated runtime was modified, then restored. Shared renderer sources and selector defaults remain unchanged. Results establish performance only for this scene, configuration and GPU; they do not establish an equal-time quality comparison against other rendering methods.

Run directory: `D:\Falcor9-Benchmarks\ssat_coverage_optimizations\20261001T083945Z`.

- `manifest.json`, `results.json`, `verification.json`: state, measured results and validation summary.
- `LFNeighbors-*.slang`, `LFSSAT-*.slang`: the exact tested variants.
- `oracle-*.log`: GPU correctness tests.
- Variant folders: eight HDR images, selected-ID/guidance buffers, properties, clean timings and stage profiles.
- `timing-1-*`, `timing-2-*`: independent clean timing repetitions.
- `tools/`: frozen runners and analysis scripts.

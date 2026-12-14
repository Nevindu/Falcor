# Five-row coverage at spatial sigma 6, angular sigma 2, view cutoff 2

Both modes were run on native Cornell (1440 × 2560), using eight paired seeds, one initial tree, six neighbours per round and three rounds. Temporal reuse, repurposing and compatibility guiding are off. Errors use the same frozen 4096-SPP reference and physical-subpixel metric schema as the preceding coverage experiments.

[Plots](<D:/Falcor9-Benchmarks/ssat_sigma6_angular2_cutoff2_coverage/20261001T094054Z/results.png>) · [Per-seed errors and timings](<D:/Falcor9-Benchmarks/ssat_sigma6_angular2_cutoff2_coverage/20261001T094054Z/results.json>) · [Selection statistics](<D:/Falcor9-Benchmarks/ssat_sigma6_angular2_cutoff2_coverage/20261001T094054Z/selection-analysis.json>)

## Parameters and meaning

- Spatial sigma: 6; angular sigma: 2; view cutoff: 2 from each angular query centre.
- Both modes retain the widened query layout: seven angular families at target-relative view offsets -3 through +3, horizontal spatial offsets -1, 0, +1 and vertical spatial offsets -3, 0, +3. Gather radius remains 1.
- Fixed 5 rows admits vertical offsets [-2,+2] every round. It uses the widened query layout clipped to five eligible rows; it is not the original five-row query layout.
- Moving 5 rows uses [-4,0], [-2,+2], [0,+4] once each across three rounds. A target/seed hash chooses their order independently of transport and race randomness. The query positions and weights do not move between rounds; only the eligible row band changes. Frame boundaries clip each band.
- The cutoff is the earlier inverse-enumeration interval, with its ±1/32 physical-subpixel numerical guard. Candidates must fall within at least one query family's guarded interval and spatial support. Admitted candidates retain the full sum of kernel weights from all containing families. This is neither a target-relative two-view limit nor a hard truncation of every weight component. At angular sigma 2 it excludes nonzero Gaussian tails.
- Fixed uses unique-candidate insertion. Moving uses unique-candidate insertion plus canonical upper/middle/lower pools, retaining each round's original seed.

## Results

Errors below are means over eight seeds; smaller is better. Distinct IDs counts unique selections over all three rounds per target and frame.

| Mode | MAPE | RMSE | Relative RMSE | Frame ms | Preselection GPU ms | Distinct IDs | Outside ±2 rows | Valid slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed 5 rows | 0.162297 | 0.583777 | 0.324888 | 75.866 | 23.285 | 13.309 | 0.00% | 99.961% |
| Moving 5 rows | 0.152180 | 0.579845 | 0.308742 | 88.278 | 35.574 | 15.830 | 28.39% | 99.947% |

Moving versus fixed at the requested parameters:

| Metric | Relative change | Paired mean change ± standard error | Improved seeds |
|---|---:|---:|---:|
| MAPE | -6.23% | -0.010116 ± 0.000039 | 8/8 |
| RMSE | -0.67% | -0.003932 ± 0.001116 | 7/8 |
| Relative RMSE | -4.97% | -0.016146 ± 0.001904 | 8/8 |

Moving changes frame time by +16.36%. This is a fixed-workload comparison; no matched-time quality claim is implied.

## Comparison with previous parameters

The previous coverage campaign used spatial sigma 3, angular sigma 0.5 and view cutoff 6. These rows compare the same modes and seeds across that joint parameter change; they do not isolate any individual parameter. Only quality is compared here, because the previous fixed-five implementation did not include unique-candidate insertion.

| Mode | ΔMAPE | ΔRMSE | Δrelative RMSE | Improved seeds MAPE/RMSE/relative RMSE |
|---|---:|---:|---:|---|
| Fixed 5 rows | -15.39% | +0.76% | -12.71% | 8, 0, 8 (of 8) |
| Moving 5 rows | -11.61% | +0.59% | -8.10% | 8, 2, 8 (of 8) |

## Validation and timing

Both modes passed GPU comparison with exhaustive enumeration of the same restricted candidate set. The oracle scans every spatial candidate and tests membership by an independent lens-period loop; it does not use pruned interval masks, weight-bound rejection or canonical pool assignment. It checks ordered selected IDs, kernel arithmetic, bound safety and the per-round row contract, at the requested sigmas. Tests include native, small and 1×1 frames, both view directions, eight shears and different round/slot counts. This validates the truncated selector, not agreement with the full untruncated Gaussian.

Native captures cover 8,186 sampled targets per seed. Checks reject out-of-range IDs, self-neighbours, duplicate IDs within a round and selections outside the mode's eligible band. Guidance and camera agree between modes. The query-kernel shader is byte-identical across both modes.

The host's angular-sigma restriction was relaxed only in a separately compiled plugin. Its compiler object, static library, DLL, PDBs and import library were written under this run's build directory. A baseline control at the old parameters reproduced the previous seed-100000 HDR pixels and selected IDs bit for bit.

Frame timing is the median of three fresh-process medians, each with 24 warmup frames and 16 renderFrame()+device.wait samples. Profiling, diagnostics and reuse counters are off during these measurements. The separately instrumented preselection value is the mean over three GPU frames with diagnostics and reuse counters disabled.

| Mode | Process median frame times (ms) |
|---|---|
| Fixed 5 rows | 76.223, 75.866, 75.855 |
| Moving 5 rows | 88.501, 88.152, 88.278 |

The shared sources and deployed renderer retain their original hashes; the isolated runtime was restored after the run. Defaults are unchanged. Results cover one scene/camera/calibration and eight seeds.

Run directory: `D:\Falcor9-Benchmarks\ssat_sigma6_angular2_cutoff2_coverage\20261001T094054Z`. Frozen shaders, GPU logs, the isolated plugin build, effective settings, HDR captures, selected IDs, guidance, all timing samples and reproduction scripts are retained there.

To repeat from the Falcor repository, use `tests/light_field/experiment_ssat_sigma6_angular2_coverage.py`: first `--stage prepare --run <new-directory>`, then `--stage run --run <same-directory>`, followed by `--stage analyze --run <same-directory>`. The existing accepted run should be retained as evidence. The prepare stage reads the existing Ninja build inputs and writes its outputs only into the new directory.

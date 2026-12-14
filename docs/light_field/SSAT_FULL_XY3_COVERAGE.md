# Full coverage with X/Y query offsets −3, 0, 3

Native Cornell, 1440 × 2560, eight paired seeds, one initial tree, six neighbours per round, three rounds. Spatial sigma 6, angular sigma 2, angular cutoff 2 from each query. Temporal reuse, repurposing and compatibility guiding are off. Errors use the same frozen 4096-SPP physical-subpixel reference as the preceding campaign.

Both modes use seven angular offsets −3 through +3, three X offsets and three Y offsets (63 queries), with radius-one gathers. Y offsets are −3, 0, 3; all nine gathered rows −4 through +4 are eligible in every round. The requested mode also uses X offsets −3, 0, 3, giving nine contiguous columns per angular family. The matched control uses X offsets −1, 0, 1 (five columns). This changes horizontal support and kernel weighting together.

| Mode | MAPE | RMSE | Relative RMSE | Frame ms | Preselection GPU ms | Distinct IDs / 3 rounds | Valid slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full: X ±1, Y ±3 | 0.150943 | 0.581760 | 0.313933 | 92.875 | 39.142 | 15.177 | 99.990% |
| Full: X ±3, Y ±3 | 0.140760 | 0.581991 | 0.301996 | 107.798 | 54.869 | 16.303 | 99.990% |

Requested X/Y ±3 versus the matched full-coverage control:

| Metric | Change | Paired mean ± standard error | Improved seeds |
|---|---:|---:|---:|
| mape_subpixel | -6.75% | -0.010183 ± 0.000048 | 8/8 |
| rmse_subpixel | +0.04% | +0.000231 ± 0.000911 | 4/8 |
| relrmse_subpixel | -3.80% | -0.011937 ± 0.002226 | 7/8 |

Frame time changes by +16.07%. This is a fixed-workload comparison; it does not establish equal-time quality.

Both variants pass GPU selected-ID comparison against exhaustive enumeration of the same guarded cutoff candidate set, including kernel arithmetic and upper-bound safety. Tests cover native, small and 1×1 dimensions, both view orders, eight shears, and multiple slot/round counts. Native diagnostics validate unique in-range nonself IDs and nine-row eligibility.

The wider implementation expands its address masks from 15 to 27 bits, updates the spatial kernel and bound, and examines every intersected lens period. Nine columns can intersect three raw periods; surviving angular runs are compacted into the two-run representation. Simply keeping the original first-two-period loop would lose candidates. The cutoff and ±1/32-subpixel numerical guard are unchanged.

Frame timing is the median of three fresh-process medians, each with 24 warmup frames and 16 renderFrame()+device.wait samples. Diagnostics, profiling and reuse counters are off. GPU preselection is measured separately over three instrumented frames with diagnostics disabled.

| Mode | Process median frame times (ms) |
|---|---|
| Full: X ±1, Y ±3 | 92.875, 92.444, 92.988 |
| Full: X ±3, Y ±3 | 108.081, 107.798, 107.684 |

All shader changes and the previously validated sigma-2 plugin are isolated in this run's copied runtime. Shared renderer sources, binaries and defaults retain their hashes. The isolated shaders are restored after rendering.

Run: `D:\Falcor9-Benchmarks\ssat_full_xy3\20261001T131740Z`. Frozen shaders, GPU oracle logs, effective properties, HDR images, selected IDs/guidance, raw timings and copied scripts are retained here.

[Plots](<D:/Falcor9-Benchmarks/ssat_full_xy3/20261001T131740Z/results.png>) · [Results](<D:/Falcor9-Benchmarks/ssat_full_xy3/20261001T131740Z/results.json>) · [Selection statistics](<D:/Falcor9-Benchmarks/ssat_full_xy3/20261001T131740Z/selection-analysis.json>)

Reproduce with `python tests/light_field/experiment_ssat_full_xy3.py --stage all --run <new-directory>`. Use `--stage run` to resume completed stages, and `--stage analyze` to regenerate this report.

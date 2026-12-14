# Fixed-weight SSAT coverage: experiments 1 and 2

Follow-up: [exact-selection implementation optimizations](SSAT_COVERAGE_OPTIMIZATIONS.md)
reduce moving-window frame time by 17.4% and fixed-nine-row time by 6.2% while
preserving the saved images and sampled neighbour IDs. The measurements below
describe the earlier implementations.

Cornell 1440 × 2560, one tree, six neighbours per round, three rounds, eight paired seeds. SSAT/PrunedRace uses gather radius 1, spatial sigma 3 and angular sigma 0.5. Temporal reuse, repurposing and compatibility guiding are off. The same frozen 4096-SPP reference and physical-subpixel metrics are used throughout.

[Plots](<D:/Falcor9-Benchmarks/ssat_fixed_weight_coverage/20261001T074606Z/coverage-results.png>) · [Per-seed results](<D:/Falcor9-Benchmarks/ssat_fixed_weight_coverage/20261001T074606Z/results.json>) · [Native selection statistics](<D:/Falcor9-Benchmarks/ssat_fixed_weight_coverage/20261001T074606Z/selection-analysis.json>)

## Findings

Broader contiguous support improves MAPE when candidate weights are held fixed. Seven rows capture essentially all of the nine-row relative-RMSE gain at lower cost; nine rows improve MAPE further. Both fixed wider windows slightly worsen ordinary RMSE.

Moving five-row windows achieve almost the same MAPE as full nine-row support, reduce RMSE by 0.94% and relative RMSE by 4.55%, but take 10.82% longer. Restricting each round to five rows did not make this implementation cheaper: it still enumerates the nine-row union and adds per-round eligibility work.

Moving windows select 13.60 distinct neighbours across three rounds, versus 12.22 with fixed nine rows and 9.37 with fixed five. They achieve this with fewer selected slots outside ±2 rows (28.0% versus 43.5% for fixed nine). The support schedule therefore deserves separate investigation from simply adding more distant candidates.

Retain seven rows as a useful cost/quality comparison and moving windows as a quality target for a cheaper implementation. The next implementation experiment should reduce enumeration/eligibility cost, then compare at matched time. These results do not justify changing the default selector.

## Controlled changes

**Experiment 1:** all W9 variants use the exact same nine-row weight kernel, with vertical kernel centers at -3, 0, 3 and radius-one gathers. Only eligibility changes: offsets [-2,2], [-3,3], or [-4,4]. Every candidate common to two variants retains the same weight and keyed race numerator. The original five-row kernel is retained as a separate control.

**Experiment 2:** use the same W9 kernel, with five contiguous eligible rows per round: [-4,0], [-2,2], [0,4]. A separate target/seed hash chooses one of six permutations of these windows. It reads no reservoirs, radiance, shift outcomes, or race results, and does not advance the transport RNG. Panel boundaries clip eligibility. Enumeration visits the nine-row union once, but generates race keys only for eligible rounds. The windows overlap; this does not prohibit neighbour repetition across rounds.

## Image error, cost and diversity

| Variant | MAPE | RMSE | relRMSE | Frame ms | Distinct IDs / frame | Selected slots outside ±2 rows | Valid slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.191467 | 0.577508 | 0.369937 | 92.70 | 9.455 | 0.00% | 99.992% |
| W9 / 5 rows | 0.191823 | 0.579364 | 0.372212 | 92.82 | 9.371 | 0.00% | 99.992% |
| W9 / 7 rows | 0.178517 | 0.581174 | 0.351937 | 105.62 | 11.017 | 28.61% | 99.994% |
| W9 / 9 rows | 0.172214 | 0.581940 | 0.351969 | 117.79 | 12.222 | 43.54% | 99.996% |
| W9 / moving 5 | 0.172161 | 0.576451 | 0.335970 | 130.54 | 13.604 | 28.00% | 99.991% |

## Paired effects with the weight function held fixed

Percent changes below use W9 / 5 rows as the control. Negative error changes mean improvement. Wins count seeds with lower error; there are eight seeds, not millions of independent observations.

| Variant | ΔMAPE | ΔRMSE | ΔrelRMSE | Wins MAPE/RMSE/relRMSE | Δframe time |
|---|---:|---:|---:|---|---:|
| W9 / 7 rows | -6.94% | +0.31% | -5.45% | 8/2/8 | +13.79% |
| W9 / 9 rows | -10.22% | +0.44% | -5.44% | 8/0/7 | +26.90% |
| W9 / moving 5 | -10.25% | -0.50% | -9.74% | 8/6/8 | +40.64% |

Paired mean ± standard error in the raw metric units:

| Comparison | ΔMAPE | ΔRMSE | ΔrelRMSE |
|---|---:|---:|---:|
| W9 / 9 rows − W9 / 5 rows | -0.019610 ± 0.000038 | +0.002576 ± 0.000752 | -0.020243 ± 0.006116 |
| W9 / moving 5 − W9 / 5 rows | -0.019663 ± 0.000044 | -0.002913 ± 0.001574 | -0.036243 ± 0.001464 |
| W9 / moving 5 − W9 / 9 rows | -0.000053 ± 0.000050 | -0.005489 ± 0.001198 | -0.015999 ± 0.007350 |
| W9 / 5 rows − Original | +0.000356 ± 0.000025 | +0.001856 ± 0.000774 | +0.002275 ± 0.000737 |

The W9 / 5 rows versus Original comparison isolates the earlier vertical-weight change on the same row support. The 5→7→9 W9 comparisons isolate added candidate support under a fixed weight function. Moving 5 versus W9 / 5 measures changing the support schedule; Moving 5 versus W9 / 9 measures restricting each round while retaining the same union across three rounds.

## Timing and validity

Each variant has three fresh-process timing measurements. Each process warms up for 24 frames and measures 16 renderFrame()+device.wait intervals. The table uses the median of the three process medians. Profiling, diagnostic capture, image capture and statistics readback are disabled/outside timed intervals. The first timing pass follows quality capture; subsequent passes use reverse and mixed orders.

| Variant | Process medians (ms) |
|---|---|
| Original | 92.698, 92.653, 92.704 |
| W9 / 5 rows | 92.798, 92.821, 92.844 |
| W9 / 7 rows | 105.597, 105.616, 105.638 |
| W9 / 9 rows | 118.505, 117.783, 117.793 |
| W9 / moving 5 | 130.976, 130.345, 130.544 |

A separate instrumented run locates the moving-window cost. These three-frame mean GPU stage times are diagnostic and are not substituted for the unprofiled headline timings:

| Variant | Neighbour preselection GPU ms |
|---|---:|
| W9 / 9 rows | 64.463 |
| W9 / moving 5 | 77.609 |

The additional cost is concentrated in neighbour preselection. This locates the stage to optimize; it does not identify a specific hardware cause such as register pressure or branch divergence.

All five variants passed the native exhaustive-enumeration GPU oracle, including bounds and ordered selected-ID equality across native/small/1×1 dimensions, both view orders, multiple shears, spatial sigmas, slot counts and round counts. Native capture analysis independently checks each moving-window interval, bounds, self-neighbours and within-round uniqueness. Every three-window order is a permutation.

Original and W9 / 9 reproduce all eight historical HDR images and selected-ID captures bit for bit. Native target guidance and camera parameters agree across the campaign. All four W9 LFSSAT kernel files have the same SHA-256. Source/deployed files in the shared checkout were not edited; the isolated runtime was restored.

This is one scene/camera/calibration and eight seeds. Fixed-workload errors and repeated timings do not by themselves establish equal-time performance. No matched-time PT or other-scene experiment is included.

## Artifacts

Run directory: `D:\Falcor9-Benchmarks\ssat_fixed_weight_coverage\20261001T074606Z`.

- `results.json`: per-seed errors, paired changes and all timing samples.
- `selection-analysis.json`: native neighbour statistics, permutation counts, hit/miss strata and hashes.
- `coverage-results.png`: error, runtime, diversity and row-usage plots.
- Variant folders: eight HDR images, raw selected IDs, guidance, effective properties and logs.
- `LFSSAT-*.slang`, `LFNeighbors-*.slang`, `oracle-*.log`, `tools/`: frozen variants, validation logs and runners.

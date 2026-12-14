# Indexed and PrunedRace: neighbour-distribution gap

The largest measured gap is SSAT candidate coverage and repeated use of a small
set of neighbours. The pruning machinery passed the full-enumeration checks.
Wider vertical coverage improves MAPE at fixed reuse work, but the tested
variants do not establish an overall quality/time improvement. Selector
defaults and shared shader sources remain unchanged.

Follow-up: [fixed-weight coverage and moving-window experiments](SSAT_FIXED_WEIGHT_COVERAGE.md)
separate candidate support from weights and test changing support across rounds.

[Baseline distribution plot](<D:/Falcor9-Benchmarks/ssat_distribution_ablation/20261001T052002Z/analysis-baseline/neighbor-distribution.png>) ·
[All tested variants](<D:/Falcor9-Benchmarks/ssat_distribution_ablation/20261001T052002Z/analysis/neighbor-distribution.png>) ·
[Panel map](<D:/Falcor9-Benchmarks/ssat_distribution_ablation/20261001T052002Z/analysis/neighbor-gap-map.png>)

## Measurement

Cornell, 1440 × 2560 DirectInterlaced, one initial tree, six neighbours per
round, three rounds, Gaussian filter, no repurposing, temporal reuse, or
compatibility guiding. Eight seeds; 8,186 sampled target IDs, with RGB channels
rotating across samples. Each method contributes about 1.18 million selected
slots. These are IDs captured before transport, so shift rejection is not
confounded with neighbour selection.

Indexed is the cached `Indexed/RankedPool` configuration: radius 8, angular
radius 4, top 25 candidates. PrunedRace is `SSAT/Weighted`, seven angular
families, radius-one gathers, spatial sigma 3, angular sigma 0.5, and the
original six-view enumeration cutoff.

Native shear, miss flags and target view coordinates were read back through
the optional diagnostic. Reconstructed target views match the native values
exactly in this capture. Guidance is identical across methods and seeds.
The isolated six-view baseline reproduced every saved selected-ID capture
from `neighbor_selection_diagnostic/20261001T022040Z` bit for bit and reproduced
the accepted baseline's eight image-error scores.

## Where the distributions differ

| Statistic | Indexed/RankedPool | SSAT/PrunedRace |
|---|---:|---:|
| Median absolute view separation | 1.072 | 1.899 |
| Neighbours more than two views away | 16.82% | 39.91% |
| Neighbours more than two rows away | 42.99% | 0% |
| Distinct neighbours across a frame's three rounds | 13.45 | 9.45 |
| Distinct neighbours across all 24 draws (eight seeds × three rounds) | 24.91 | 13.17 |
| Selected slots inside the Indexed top-25 pool | 100% | 65.29% |
| Selections containing duplicate IDs within a round | 28.95% | 0% |

**70.80% of Indexed's selected neighbours are outside SSAT's spatial windows.**
The SSAT stencil covers only 7.29 of the 25 Indexed pool entries on average
(29.21% of all valid pool entries). Vertical exclusion accounts for 42.99
percentage points; another 27.81 points lie within two rows but outside the
horizontal windows around the seven discrete angular centers. Reweighting
the existing candidates cannot recover these missing IDs.

**SSAT repeatedly chooses from a much smaller effective set.** Its six IDs
are unique within a round, but three rounds yield only 9.45 distinct IDs.
The corresponding Indexed value is 13.45, despite the existing Indexed draw's
duplicate-ID defect. Low overlap (0.903 shared IDs per paired draw) alone is
not proof of an incorrect sampler: the two methods have different support,
weights and random draws.

**The angular kernel is centered on each query, not solely on the target.**
SSAT forms centers `(x + shear*k, y, u + k)` for `k=-3..3`, then sums local
weights proportional to `exp(-((u_candidate-u-k)/sigmaU)^2)`.
Thus `sigmaU=0.5` does not mean all neighbours remain within half a view of the
target. It does not include a separate penalty on `k`. The calibrated
physical-subpixel lattice and separate windows produce strong peaks and gaps
in the resulting distribution; e.g. only 2.21% of SSAT selections have view
separation between 0.5 and 1, versus 21.76% for Indexed.

Indexed ranks the continuous metric
`r² = ((dx-shear*du)²+dy²)/8² + du²/4²`, retaining the top 25 supported IDs
under `exp(-9*r²)`. It then draws from that pool approximately uniformly.
SSAT weights each actual candidate by the summed stencil kernel and runs
the exponential race over it. Enumeration, kernel shape, and sampling
policy all differ; this is not a controlled comparison of two race
implementations. See [Indexed scoring and SSAT traversal](../../Source/Modules/ReSTIRPathTracing/LFNeighbors.slang)
and [SSAT query/weight construction](../../Source/Modules/ReSTIRPathTracing/LFSSAT.slang).

**Large shear residuals are mostly a background phenomenon here.** Across all
targets, 18.54% of PrunedRace selections fall outside Indexed's eligibility
ellipsoid. On nominal geometry hits this is 6.45%, with median EPI residual
2.59 pixels versus Indexed's 4.29. On nominal misses it is 100%, with median
residual 20.50 pixels versus 4.01. All targets with shear magnitude above 20
in this sample are misses. Raw screen distance or the all-target residual
tail therefore overstates the alignment problem on actual geometry.

The panel map places the complete pool mismatch at the upper/lower background
bands, while the diversity deficit also extends throughout the scene.
These maps show selection statistics, not spatial image error or proof of
which regions cause the error-metric gap.

## Controlled changes to PrunedRace

Each variant keeps the same six neighbours, three rounds, seven angular
families, seeds, camera and six-view cutoff. Quality uses the same frozen
4096-SPP reference and physical-subpixel metric schema. Timing uses a separate
24-frame warmup followed by 16 unprofiled `renderFrame()+device.wait` samples;
diagnostic capture is disabled before warmup. Timings are one-process medians.

| Variant | MAPE | RMSE | relRMSE | Frame ms | Distinct IDs / frame |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.191467 | 0.577508 | 0.369937 | 92.81 | 9.45 |
| Target-view Gaussian prior | 0.197237 | 0.579575 | 0.380580 | 93.21 | 8.84 |
| Nine contiguous vertical rows | 0.172214 | 0.581940 | 0.351969 | 118.21 | 12.22 |
| Nine rows + target-view prior | 0.184270 | 0.583615 | 0.362855 | 115.81 | 11.18 |
| Five rows spread over nine | 0.199454 | 0.584178 | 0.387355 | 94.26 | 9.56 |

The target-view prior multiplies weights by `exp(-(du/2)^2)`. It brings median
view separation closer to Indexed (1.25), but reduces diversity and worsens
MAPE by 3.01% and relRMSE by 2.88%. Matching this distance statistic is not a
useful quality objective by itself.

The nine-row variant moves the three vertical kernel centers from `-1,0,1`
to `-3,0,3`, retaining radius-one gathers. It enumerates every row from -4
through +4, with the corresponding row weights and bounds. It changes both
coverage and vertical weighting. MAPE improves **10.06%** (8/8 seeds),
relRMSE improves **4.86%** (6/8), RMSE worsens **0.77%** (8/8), and measured
frame time grows **27.36%**. The paired mean relRMSE change is -0.01797 with
standard error 0.00616. This is a quality tradeoff, not an equal-time win.

The five-row variant stretches vertical coordinates by two and visits only
`-4,-2,0,2,4`. It keeps five row iterations but barely increases per-frame
diversity, reduces overlap with the Indexed pool to 49.84%, and worsens all
three error metrics in all eight seeds. Simply spreading the existing rows
apart does not substitute for adding candidate coverage.

## Recommendation and limits

Prioritize broader, well-populated spatial support and diversity across rounds.
The nine contiguous rows provide direct evidence that candidate coverage can
improve MAPE, although a more efficient enumeration is needed before adopting
that version. A useful follow-up is a pruned traversal of a continuous
shear-aligned neighbourhood, with a selection kernel tested separately from
the traversal. The existing Analytic builder is a natural oracle/prototype
for matching Indexed eligibility; changing to its weighted draw would still
need quality and time measurements.

Do not adopt the near-view prior or the five spread rows from this experiment.
Do not interpret Indexed as an ideal without-replacement reference until its
known subset-draw duplicate issue is fixed and its quality baseline rerun.
The source pool itself contains unique IDs; the captured subset draw repeats
an ID in 28.95% of selections.

No tested change here improves all error metrics or establishes equal-time
rendering superiority. These results cover this Cornell camera, calibration,
and eight seeds. No matched PT run or other-scene validation was performed.

## Artifacts and validation

Run directory:
`D:/Falcor9-Benchmarks/ssat_distribution_ablation/20261001T052002Z`.

- `analysis-baseline/neighbor-distribution.png`: baseline distribution plot.
- `analysis/neighbor-distribution.png`: all five SSAT variants and Indexed.
- `analysis/neighbor-gap-map.png`: where the baseline discrepancy occurs.
- `analysis/distribution-analysis.json`: support, rank, hit/miss, shear-bin,
  cross-round diversity, and capture-hash measurements.
- `results.json`: all per-seed image errors, paired changes, and clean timings.
- `oracle-results.json`: four successful native `LightFieldSSATPruned` GPU
  checks, comparing pruned selection with full enumeration. The exhaustive
  reference/test scan was widened for the experimental vertical support;
  checks cover native/small/1×1 dimensions, both view orders, several shears,
  spatial sigmas, slot counts and round counts.
- `LFSSAT-*.slang`, `LFNeighbors-*.slang`, EXRs, raw selected IDs, native
  guidance, effective properties and logs retain each experimental variant.

The baseline and variants were rendered from an isolated runtime on D:.
Shared shader sources were not modified by the accepted experiment. The
isolated shaders were restored after rendering and oracle tests. An earlier
shared-runtime attempt was discarded when concurrent GPU work was detected;
none of its timings enter this report.

Reusable tools are in `tests/light_field/`: `analyze_neighbor_distribution.py`,
`experiment_ssat_distribution.py`, `experiment_ssat_spaced_rows.py`, and
`validate_ssat_distribution.py`. Persistent renderer changes only extend the
explicit diagnostic with native guidance readback; the quality worker can
capture it and disables capture before timing.

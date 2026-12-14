# Optional nominal EPIDirect rank tiles

`epiDirectNominalRankTiles=true` replaces the address-list searches in the existing
`epiDirectNominal=true` selector. It is disabled by default. This is a Point +
DiscreteNominal optimization; it does not change the Continuous selector, camera
rays, eligible band, random draws, selected-address order, or transport estimator.

## Static table

The existing GPU-authoritative nominal view map builds sorted CSR address lists.
For every row, aligned 128-address tile and view, one uint32 stores the list prefix
count and up to three local address offsets (255 marks unused entries). The host
checks the packing limits and fails explicitly if the calibration exceeds them.
There is no truncation. Rebuilds follow the existing nominal-index resource
preparation; changing depth or frame seed alone does not rebuild the table.

At native Go resolution the additional table is 22,978,560 bytes; total persistent
nominal tables occupy 56,832,004 bytes. Address decoding still uses the original CSR
lists. Preprocessing is excluded from steady-state frame timing.

## Exact queries

The numerical predicate remains:

```text
h = FP32(3 * guide.w)
shift = FP32(h * (candidateCamera - targetCamera))
rho(n) = FP32(FP32(float(n) - guide.x) - shift)
abs(rho(n)) <= FP32(3 * residualPixels)
```

For each candidate view, compute half-open integer column cuts once and reuse them
across rows. Arithmetic estimates are certified using the predicate at each cut's
predecessor and successor. A one-column correction is tried if necessary, followed
by an exact scalar-column binary search for extreme cancellation. Nonfinite
estimates are checked before integer conversion. This fallback searches integer
columns, not a CSR address list; the algorithm does not promise zero binary search
for every possible floating-point input.

For each row/view slice, `rankBefore(cut)` reads one packed word and performs three
integer comparisons. Two cuts in the same tile share the word. Empty cut intervals
are skipped. The two ranks identify the exact CSR slice. Target exclusion uses its
rank, then the unchanged Floyd sampler draws distinct ranks. Sorted ranks are
decoded together and final physical addresses are sorted as before.

The small specialization retains V <= 4 and row radius <= 1. Rank tiles also
supports V <= 16 and row radius <= 20 through an automatically selected streaming
specialization. Both retain capacities <= 8 and uniform selection. The original
CSR selector without rank tiles remains limited to V <= 4 and row radius <= 1.
Arbitrary geometry gates are not part of the monotone slice predicate. Existing
postselection gates remain separate.

## Wide-band streaming specialization

Setting `epiDirectNominalRankTiles=true` with either V > 4 or row radius > 1
compiles `LF_NOMINAL_STREAMED=1`. The renderer reports `epiNominalStreamed=true`.
No additional user option or table is required. Static tables already cover
every panel row and view; they are unchanged in size.

```text
compute exact packed column cuts once for each of at most 33 views
total = 0; selfRank = INVALID
for each clipped row, then each clipped view:
    span = rankPair(row, view, cuts[view]) + CSR row/view start
    remember target rank if this is the target group and its column is inside
    total += span.length
subtract the target if present
draw min(requested, total) distinct uniform ranks with the existing Floyd RNG
sort ranks and lift ranks past the excluded target
for each row/view group in the SAME order:
    recompute its span from the static rank tiles
    decode all selected ranks in this span through the CSR address array
    stop once all selected ranks have been decoded
sort the output physical addresses
```

There is no loop over every member of a slice. At the largest supported band,
33 views times 41 rows means up to 1,353 group queries per traversal, clipped at
panel and view-cone edges. The shader stores 33 packed cut words (132 source-level
bytes), rather than 1,353 span words (5,412 bytes). Metadata, ranks and outputs are
additional state; these figures are not compiled register-allocation measurements.
The second traversal trades extra table reads for bounded temporary storage.
No speedup at the wider band is implied without profiling.

The matching Continuous optimized cell-enumeration selector now accepts row
radius 20. It uses its existing dynamic row traversal, conservative period bounds,
exact acceptance certification/fallback and Algorithm R; the sampling algorithm
has not changed. Other Continuous selector variants retain row radius <= 8.

For the requested comparison set `epiDirectViewRadius=16`, `epiRowRadius=20`,
`epiDirectResidualRadius=1.0/3.0`, `epiNeighbors=6`. These are **plus/minus**
radii: 41 rows including the target row, and a horizontal tolerance of one
physical subpixel (one third of a logical pixel). Nominal mode includes up to
33 integer views; Continuous mode uses a continuous plus/minus-16 interval.
These camera models still require separate matching references for image errors.

Compute-only validation controller: `tests/light_field/validate_epi_wide_band.py`.
It uses saved diffuse-Cornell guides, literal full-row GPU oracles, independent
CPU support/RNG replay, narrow-band ID regression and uniform-frequency tests.
It never launches Mogwai or renders a scene.

## Validation and timing

Controller: `tests/light_field/benchmark_epi_nominal_rank_tiles.py`.
GPU tests: `LightFieldEPINominalRankTiles` and `LightFieldEPINominalValidate`.
`LF_NOMINAL_SHARED_SEARCH` is a test/private-runtime control for the earlier
shared-prefix CSR experiment, not a new public renderer option.

The campaign checks full native rank queries in both view orders, pathological
FP32 cuts, exhaustive candidate membership, selected-ID parity, native selector
timing, and eight-seed SSA rendered-image parity. Full-frame timing uses the
profiler-disabled protocol; separate GPU stage timings must not be subtracted
from profiler-disabled frame times.

Results and completion evidence belong in the allocated D: campaign and benchmark
catalog. A matching nominal reference is reused only after image parity is checked;
Continuous results remain a separate camera-model control.

## Completed native Cornell test

Run: `D:/Falcor9-Benchmarks/epi-direct-nominal-rank-tiles/20261112T032014229687Z`.
Fully diffuse Cornell, one tree, S6 → S6 → A6, six bounces, Point,
18.409167 mm/view, primary emission separate and reflected DI reused.

| Nominal selector | Frame ms (profiler off) | Final A selection ms (profiled) |
|---|---:|---:|
| Original CSR | 72.904150 | 8.643073 |
| Shared-prefix CSR control | 65.319500 | 8.378624 |
| Rank tiles | 60.895200 | 5.571199 |

Three independent timing processes per variant. Rank tiles reduce frame time
16.47% against original CSR and 6.77% against shared-prefix CSR. Isolated selector
cost falls from 4.058366 to 3.015276 ms. Profiling changes wall time substantially;
do not derive total savings by subtracting profiled stages from unprofiled frames.
The separate Continuous control measured 58.457550 ms.

Eight rendered seeds and all three rounds of sampled neighbour IDs match original
nominal CSR bitwise. Recomputed mean errors are RMSE 0.087414809,
relRMSE 0.210065409 and MAPE 0.124891390. No new matched PT test was run.
Full native rank checks (both view orders), 162,780 exhaustive support cases,
pathological cuts, packing guards and prior selector regressions passed. See the
run's REPORT.md, metrics.json and completion evidence for scope and provenance.

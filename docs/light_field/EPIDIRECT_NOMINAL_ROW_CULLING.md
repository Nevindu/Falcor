# Optional empty-row culling for nominal EPIDirect

`epiDirectNominalRowMaskTile` selects the optimization: `0` (default, off),
`4` or `8` horizontal **subpixel addresses** per mask tile. It requires
`epiDirectNominal=true` and `epiDirectNominalRankTiles=true`, hence the existing
Point / DiscreteNominal / full-sampling contract. Continuous and area sampling
are not changed. The nominal band remains controlled by `epiDirectViewRadius`,
`epiRowRadius`, and `epiDirectResidualRadius` (logical pixels).

## Persistent table

Build alongside the CSR/rank tables from the same GPU-exported nominal camera
map, including channel routing and view reversal:

```
mask[y / 32, n / tileWidth, cameraID(y,n)] |= 1u << (y % 32)
```

Each word answers whether that camera has any physical address in a horizontal
tile, independently for 32 rows. Native Go tables contain 22,809,600 bytes for
tile width 4 or 11,404,800 bytes for width 8. They are rebuilt with nominal
tables when the pass is recreated after an option/calibration change or when
frame dimensions change. Scene depth and ordinary camera motion do not require
rebuilding the display map. No table is generated per target or reuse round.

## Runtime algorithm

1. Use the unchanged staged-FP32 `lfNominalCut()` to compute each view's exact
   half-open integer interval `[a,b)`, once across all permitted rows.
2. For one aligned 32-row block, OR the masks for tiles intersecting `[a,b)` and
   clip the resulting row bits to the permitted panel rows. Empty intervals
   skip immediately. If the horizontal tile count is at least the permitted
   row count in that block, bypass mask loads and retain every permitted row.
3. Transpose the surviving bits into 32 row-major view bitsets, plus one row
   word for the possible 33rd view. Consume rows and view bits in increasing
   order. This preserves the original row/view rank ordering, not just support.
4. Query exact rank pairs only for surviving groups, count members and remember
   the target's raw rank for self-exclusion. Do not store per-survivor spans.
5. Run the unchanged distinct Floyd rank sampler with the same RNG stream.
6. Rebuild the block masks while decoding sorted ranks, stopping when all
   selected addresses are found. Keep the final physical-address sort.

Only one block's occupancy is kept at a time. The source-level arrays are 33
packed cuts and 32 low-view words, plus scalars and up to eight ranks/outputs;
these sizes are not measurements of compiler registers or spills.

## Correctness

Every eligible address belongs to an intersected tile and necessarily sets its
row bit for the correct camera. Therefore zero bits cannot remove eligible
addresses. A set bit can be a false positive because a tile extends outside
`[a,b)`; the existing exact rank query removes that ambiguity. Skipping only
zero-count groups in the same order leaves the population, target-excluded
rank mapping, RNG draws and selected IDs unchanged.

This is not a geometry gate or refill mechanism. Normal/depth rejection still
happens downstream and does not change. It does not improve fill for bands
containing fewer than the requested number of candidates.

Empty intervals are handled before `b-1`, allowed row masks never shift by 32,
and the 33rd view is stored separately. There is no fixed survivor limit and no
support truncation. Invalid/nonfinite guides retain the existing empty-result
behaviour.

## Validation and timing

Controller: `tests/light_field/benchmark_epi_nominal_row_culling.py`.
GPU tests are in `LFEPINominalTests.cpp` and `LFEPINominalTests.cs.slang`.
`LF_NOMINAL_MASK_TILE=4/8`, `LF_NOMINAL_TILES=1` and
`LF_NOMINAL_STREAMED=1` select the compute validation variant.

The campaign checks every native physical address against the authoritative
map, compares full-row support/counts and exact selected IDs with the unculled
path, and checks row-culling false negatives. Fixtures include saved Cornell
guides, both view orders, panel and 32-row-block boundaries, finite/nonfinite
and extreme disparities, tiny/wide bands and requested capacities 0/1/3/6/8.
Full-render comparisons use the same native diffuse Cornell SSA settings for
mask widths 0/4/8, with eight-seed image parity for optimized variants.

The intended performance target is a tall, narrow band. The optimization is
optional; mask reads/transposition can outweigh savings on short or broad
bands. Timing results belong in the allocated run's report, not in a universal
speedup claim. Stage timing uses separate profiler-ON captures; frame timing
uses independently warmed, fenced profiler-OFF processes.

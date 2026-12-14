# EPIDirect over representative cells

This opt-in selector keeps the configured nominal EPI band but restricts its donor
population to one physical subpixel per nominal view and spatial cell. All physical
subpixels remain receivers. Initial reservoirs, temporal reuse, spatial-prefix
rounds, path shifting, and reservoir combination retain their existing behavior.

Enable it in an existing full-sampling Point / DiscreteNominal EPIDirect setup:

```python
lightFieldOptions = {
    # Retain the rest of the existing LF configuration, including band and K.
    "jointPoolBuilder": "EPIDirect",
    "epiDirectNominal": True,
    "epiDirectNominalRankTiles": True,
    "epiDirectRepresentativeCells": True,
    "epiDirectRepresentativeCellSize": 0,
    "epiDirectNominalRowMaskTile": 0,
    "nominalGuiding": "None",
}
```

`epiDirectRepresentativeCells` defaults to false. Zero cell size resolves to
`ceil(sqrt(viewCount / 3))` logical pixels: **5 × 5 on 66-view Go**, or 15 encoded
horizontal subpixel positions by five rows. Explicit sizes 1–32 are supported.
Size one still coarsens the three channel positions to at most one donor per view
and pixel; it does not restore the original physical-subpixel population.

The nominal rank-tile flag selects the existing wide-band host configuration;
representative mode replaces the actual rank-tile buffers and shader queries.
View radius remains an integer 0–16, row radius 0–20, and residual radius 0–256
logical pixels. `epiNeighbors` retains its existing 0–8 limit and meaning.
The old continuous `epiDirectCellEnumeration` option is a separate selector and
must remain false. Nominal weighted guiding and the old row-mask override are
currently rejected in representative mode.

## Static table

After creating the calibrated nominal camera map, select the subpixel nearest
each full cell's center, separately for every view. Distance uses logical panel
coordinates, so a horizontal channel step is one third of a pixel. Ties choose
the smallest physical address. Empty cells stay invalid. Partial cells at panel
edges use the same full-cell center and consider only in-bounds subpixels.

Store physical donor IDs and cumulative row occupancy masks: each 32-bit word
covers 32 cell columns. A prefix records which representatives lie below each
local row cut. This table depends on calibration, view order, dimensions and cell
size. It does not depend on depth or path tracing results and is rebuilt with
the existing LF layout resources.

## Per-receiver selection

1. Use the current guide's signed disparity to analytically find the exact
   horizontal EPI interval for each permitted nominal view.
2. Convert that interval and the row band to intersecting cell ranges. Query
   occupancy words, using row-prefix differences for partial vertical cells.
3. Check the actual representative address in the two horizontal boundary cells.
   Interior cell columns are certified by their interval. Exclude the receiver
   itself when it is a representative.
4. Count eligible bits, draw a uniform subset of distinct representative ranks,
   and decode the selected physical IDs. Return `min(K, population)` donors,
   sorted by physical address; remaining slots are invalid.

The actual representative must satisfy the original FP32 nominal EPI predicate.
The algorithm does not snap an out-of-band donor into the band, search for a
replacement inside a rejected cell, or expand the band's support. It walks
intersecting occupancy words, not every donor subpixel or every cell interior.
Existing normal/depth gates still run after selection and may reduce the final
usable donor count without refill.

Uniformity is over the **representative population**, not all physical subpixels.
This changes the donor proposal distribution and its spatial correlations. It
does not establish reconstruction-quality parity or estimator unbiasedness.
Larger cells can produce fewer eligible donors for narrow bands. A performance
win over the existing selector or a cell gather requires measurement.

## Validation

Allocate a fresh D: directory using the workspace benchmark manager, then run:

```text
pythondist/python.exe tests/light_field/validate_epi_representative_cells.py D:/allocated/run
```

The controller makes a private runtime and build, records commands and hashes,
and runs CPU/GPU compute tests only. It checks option validation, representative
choice and every row-prefix bit, 16,384 GPU cases against a literal physical
subpixel gather, deterministic distinct selection, an 8,192-draw frequency check, production shader compilation,
and an unchanged nominal-selector regression. It includes both Go view orders,
the agreed signed disparity sweep through ±16 pixels/view, numerical extremes,
panel edges, small/zero bands, and partial cells. No renderer timings or image
quality results are implied by these tests.

Runtime diagnostics expose the enabled mode, requested and resolved cell size,
and representative/mask buffer sizes.

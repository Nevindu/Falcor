# Fixed projected-cell EPIDirect

This optional mode implements a single traversal of the SSAT-style 2x2 cell
footprint in each queried source view. It replaces exact EPI-band selection with
a different, bounded donor population. It does not reproduce SSAT's radiance
weights, filtering, or material-dependent dispatch.

In an existing full-sampling Point / DiscreteNominal EPIDirect configuration:

```python
"epiDirectNominal": True,
"epiDirectNominalRankTiles": True,
"epiDirectRepresentativeCells": False,
"epiDirectProjectedCells": True,
"epiDirectProjectedViewRadius": 4,  # 3 or 4 includes the current view
"epiDirectRepresentativeCellSize": 0,  # Auto: 5x5 logical pixels on Go
"epiDirectNominalRowMaskTile": 0,
"nominalGuiding": "None",
```

The mode defaults off. The projected radius defaults to one. A single setting
selects the camera offsets for all receivers, independent of material.

| Radius | Camera offsets | Maximum cell lookups |
|---|---|---:|
| 1 | -1, +1 | 8 |
| 2 | -2, -1, +1, +2 | 16 |
| 3 | -3 through +3, including 0 | 28 |
| 4 | -4 through +4, including 0 | 36 |

At offset zero, discard the receiver's own physical ID before drawing donors.
Other representatives from the same camera are eligible. Every physical
subpixel remains a receiver with its own initial reservoir. Radius four matches
the camera range of nominal V4 EPIDirect. The spatial footprint and distribution
of selected cameras can still differ.

`epiNeighbors` remains the requested donor count (up to eight; normally six for
SSA6). The static nearest-center representative table is shared with the exact
representative-cell mode. The optional cell size accepts 1..32 logical pixels;
zero is `ceil(sqrt(viewCount/3))`. Empty cells stay empty, partial edge cells retain
their full-cell center, and ties use the smallest physical donor ID.

For each receiver, use its current primary-hit guide and signed disparity to
project into each source view. In encoded stripe coordinates:

```text
h = 3 * disparity
projectedX = guide.x + h * viewOffset
cx = floor((projectedX + 0.5) * (1 / cellSize / 3) - 0.5)
cy = floor((receiverRow + 0.5) * (1 / cellSize) - 0.5)
```

Read the representatives in `(cx,cy)`, `(cx+1,cy)`, `(cx,cy+1)`, and `(cx+1,cy+1)`.
Skip out-of-panel cells, unavailable views and empty entries. The implementation
precomputes both cell reciprocals on the host and uses explicit FP32 multiply/add
stages in our guide coordinates, avoiding GPU reciprocal approximations changing
cell-boundary membership. This is not a
claim of bitwise equivalence to SSAT's depth-to-projection arithmetic.

Compact the valid IDs into a local list and use partial Fisher-Yates selection
to draw a uniform subset without replacement. No shuffle is needed if all donors
fit. Sort the chosen physical IDs for existing consumers; pad any unfilled slots
with invalid IDs. A static cell/view partition prevents duplicate candidates.
Invalid/nonfinite guides produce no donors.

There is no row-prefix-mask allocation, exact-band endpoint calculation, global
population/rank search, or second representative-table traversal. The existing
normal/depth gate still runs after selection with no refill. Path shifts,
Jacobians, reservoir combination, temporal reuse, and spatial-prefix rounds keep
their existing behavior.

The old `epiDirectViewRadius`, `epiRowRadius` and `epiDirectResidualRadius` do not
restrict this footprint. Band-only hot updates are rejected in projected mode;
change properties to select a new projected radius/cell size instead. Old option
values must still pass general host validation. Exact representative-cell mode,
nominal weighted guiding, and the old nominal row-mask override are incompatible.

This changes proposal support and correlations. Uniform donor selection alone
does not establish estimator unbiasedness or quality parity. No speedup is implied
until renderer timings have been measured. The nominal rank-tile option is retained
as a host configuration prerequisite, but rank tiles are not uploaded or queried
in projected mode. Runtime diagnostics name the mode `NominalProjectedCells2x2`,
report its candidate capacity and `epiProjectedIncludesCurrentView`, and set
`epiUsesExactBand` to false.

## Validation

Allocate a fresh D: run with the workspace benchmark manager, then invoke:

```text
pythondist/python.exe tests/light_field/validate_epi_projected_cells.py D:/allocated/run
```

This builds a private runtime, records source/binary hashes, and runs compute-only
tests covering 131,072 CPU-oracle membership cases, 65,536 sampling-frequency draws,
option serialization/validation, production shader compilation for all four radii with 3/6
ReSTIR slots, and the original nominal/exact-cell regression suite. Coverage
includes native Go, both view orders, partial cells, sizes 1/5/7/32, requested
counts 0..8, the signed disparity sweep through +/-16 pixels/view, numerical
extremes, deterministic selection, and independence from legacy band settings.
It does not render scenes or measure image quality or frame time.

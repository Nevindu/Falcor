# Interlaced same-view spatial reuse: R10 table

Implemented in Falcor 9 as `randomDiskSampling="SameViewTableR10"`, under
`neighbors="RandomScreenDisk"`. This is a selectable spatial-only control;
the existing EPI, EPIDirect, SSAT and ordinary disk selectors are unchanged.
Example: `scripts/ReSTIRPTLFSameView.py`.

## Meaning and settings

The supplied R10 table uses a radius of **10 pixels in a 372 x 682 quilt tile**.
On the 1440 x 2560 panel its ellipse radii are **38.709677419 panel pixels
horizontally and 37.536656891 rows vertically**. Horizontal integer offsets are
physical subpixel columns (three per panel pixel). `spatialRadius` is ignored
by this fixed, explicitly named preset; changing it does not resize the table.

Required options:

```python
lightFieldOptions = dict(
    representation="DirectInterlaced", filter="Point", repurposing=False,
    calibrationProfile="light_field/looking_glass_go.json",
    interlacedViewMode="Continuous",  # or "DiscreteNominal"
    neighbors="RandomScreenDisk", randomDiskSampling="SameViewTableR10",
    randomDiskGuiding="None", randomDiskGeometry="SingleView",  # optional: "None"
    spatialNeighbors=6, angularNeighbors=0, rounds=3,
    reuseSchedule="Direct", jointPoolBuilder="Analytic",
    jointNeighborSelection="RankedPool",
)
```

The table accepts the Go optical calibration, either view order, and frame
dimensions up to 1440 x 2560. Other optical calibrations are rejected rather
than silently using the wrong table. Baseline/view spacing is not baked into
the table and can change independently. Between zero and six spatial slots
are supported; six is the intended complete-sector configuration.

**Same view means the same nominal calibration bin.** Continuous mode retains
each subpixel's fractional camera view; selected views may differ by less than
one view unit. DiscreteNominal mode gives selected neighbours exactly the same
nominal camera view. Neither mode forces the same RGB channel.

## Selection

The table enumerates 13,698 offsets in the ellipse, retaining 422 offsets that
can share a nominal view bin for some target residue. It stores six angular
sectors plus a global copy: 844 eight-byte entries and seven range records.
The data are static; selected neighbours are not cached.

1. Compute the target residue with overflow-safe signed 32-bit integer math.
2. Search the shared threshold list once and load the twelve A/B prefix counts
   for this residue, packed into three words. Randomize the starting sector using
   the existing unbiased bounded-integer
   helper and the disk selector's separate `(target, frame seed, round)` stream.
3. In each visited sector, unpack its two counts and draw one integer rank
   uniformly over their union.
4. Decode the offset. Reject off-panel proposals and proposals whose actual
   Falcor nominal bin differs from the target's. Do not refill rejected slots.
5. Optionally apply the existing single-view normal/radial-depth gate to those
   proposals, also without refill. Use the existing forward/reverse shifts,
   reservoir merge and final shading.

With six slots there is one proposal per disjoint sector, hence no self hits or
duplicates. With fewer slots a randomly rotated consecutive subset of sectors
is visited. Draws are uniform **within each sector**, not a globally uniform
six-element subset of the entire ellipse. Panel clipping, precision checks,
and the optional surface gate can leave slots empty.

### Shared prefix counts

`LFSameViewR10Prefix.slangh` is generated from the unchanged offset table by
`tests/light_field/generate_sameview_prefix.py`. Its 422 distinct thresholds
partition the residue domain into 423 intervals. Each interval stores the twelve
sector counts in three 32-bit words (one byte per count). The additional static
metadata is 6,764 bytes; there is no per-target allocation or cached neighbour list.

The search is an upper bound: equality removes an A-family entry (`tau > residue`)
and admits a B-family entry (`tau <= residue`). Simultaneous threshold events are
applied together. Its bounded, unrolled search takes at most nine comparisons,
instead of the twelve independent prefix searches for six proposals. The generator
emits the required iteration bound, so regenerating the metadata cannot silently
truncate the search. Offsets, rank ordering, random-number consumption and proposal
rejection rules are unchanged. Each frame and round still draws fresh neighbours.

To regenerate or check the shared metadata from the authoritative offset table:

```text
python tests/light_field/generate_sameview_prefix.py
python tests/light_field/generate_sameview_prefix.py --check --validate
```

The validation checks every one of the 18,449,000 integer residues, all twelve
counts, packing, and every rank mapping at all interval representatives. The
GPU shader `LFSameViewSharedPrefixTests.cs.slang` exports actual GPU counts for
CPU comparison and compares selected IDs plus subsequent RNG outputs against
the original selector. `LF_SAMEVIEW_SHARED_PREFIX=0` retains the original searches
for controlled comparisons.

No depth/EPI guide, full neighbourhood gather, per-target neighbour-list cache,
or additional primary-ray trace is needed to generate these proposals. The
optional gate uses the existing primary-hit geometry buffer. This implementation
does not combine the table with angular EPI proposals in the same round.

## Sequential SSA schedule

`epiDirectSpatialRounds=2` replaces the first two of three optimized EPIDirect
rounds with the same-view table, then performs one unchanged EPIDirect round.
Use `neighbors="JointSpatioAngular"`, `jointPoolBuilder="EPIDirect"`,
`jointNeighborSelection="Weighted"`, `epiDirectCellEnumeration=True`,
`randomDiskSampling="SameViewTableR10"`, `spatialNeighbors=6`, `epiNeighbors=6`,
`rounds=3`, and `reuseSchedule="Direct"`. Continuous point sampling and full
sampling are required. `randomDiskGeometry="SingleView"` gates only the spatial
prefix; it never gates the remaining EPIDirect rounds. Other compatibility
weighting stays disabled.

EPIDirect's remaining rounds can now be gated independently by setting
`epiGeometryGate=True` (default false). This also works for pure optimized
EPIDirect with no spatial prefix. It rejects selected slots without refill,
using the same primary shading-normal/radial-depth test as the spatial gate.
The original SSA benchmark leaves this angular gate off. The paired AAA gate
experiment is driven by `tests/light_field/benchmark_epidirect_gate.py`.

The integer prefix can range from one to the configured round count (at most
three in EPIDirect). Zero retains ordinary EPIDirect and requires its ordinary
non-spatial options. Each round reads the preceding round's reservoir bank and
uses its own existing round-indexed random stream. Initial primary-hit EPI
guidance remains immutable across the schedule. This changes neighbour routing,
not shifts, reservoir merging, or final shading.

Here “A” denotes the current optimized EPIDirect joint band, not a restriction
to different nominal view bins: ±4 continuous views, ±1 row and ±8 horizontal
panel-pixel EPI residual in the benchmark preset. It can include same-bin donors.

## Calibration precision correction

The attachment's table represents exact decimal calibration. Falcor deliberately
rounds several calibration intermediates to binary32. They assign different bins
at **5,602 / 11,059,200 native subpixels (0.050655%)**, according to the CPU emulation
of the renderer expression. Thus exact-integer membership alone is insufficient.

The implemented selector evaluates Falcor's calibration for the target and for
each in-panel selected address (at most seven evaluations for six slots), and
only retains equal bins. This enforces same-renderer-bin membership but does
**not** claim that the integer proposal support equals exhaustive floating-point
support. Rare boundary targets may lose multiple slots. The renderer calibration
itself is unchanged. This is an intentional difference from the supplied
integer-only runtime description.

The existing estimator and its correction rules are unchanged. Guide-only
selection and sampler tests alone are not a proof that every possible reuse
configuration is unbiased; no new such general claim is made here.

## Validation

CPU validation (`tests/light_field/validate_sameview_table.py`):

- Regenerated arrays match the supplied HLSL, NPZ and binary tables.
- Full eligible sets match brute-force integer calibration at 600 targets,
  including panel borders: zero mismatches.
- All 1,268 unique threshold-adjacent residues pass modular membership and
  disjoint-sector/union checks.
- Interior eligible counts range from 205 to 218; sampled mean 210.885.
- All native panel subpixels checked for integer/renderer calibration differences.

GPU validation (`LFSameViewTableTests.cpp`, D3D12):

- 32,768 cases: 8,192 targets with both view orders and both view modes;
  three independently seeded reuse rounds and repeated deterministic draws.
- Zero returned wrong-bin, duplicate, self, out-of-panel, or outside-ellipse
  addresses; integer residue agrees with an independent int64 expression.
- Reversing the view order or changing the camera-view mode does not change the
  selected IDs. DiscreteNominal camera views agree exactly.
- Interior acceptance exceeds 98%; more than 90% of cases change between rounds.
- Option-validation tests reject unsupported configurations.

Native integration results are recorded in
`output/sameview-table-r10/validation-render.json` in the workspace parent of
Falcor. The explicit smoke-test driver is `tests/light_field/smoke_sameview_table.py`.
All three configurations passed on the verified fully diffuse Cornell scene at
1440 x 2560, 18.409167 mm/view spacing, one tree, three rounds, six slots, primary
emission separated and DI reused:

| Camera-view mode | Normal/depth gate | Finite nonnegative images | Repeated seed bitwise | Different seed changes image |
|---|---|---|---|---|
| Continuous | Off | Pass | Pass | Pass |
| Continuous | On | Pass | Pass | Pass |
| DiscreteNominal | On | Pass | Pass | Pass |

Each configuration captured seeds 100000, 204729, and 100000 (nine images total).
The ordinary random disk and single-view disk GPU tests, and existing general,
DiscreteNominal and anchor-RGB option tests also passed. The example preset
enables the optional gate; selecting this sampler alone does not turn it on.

This validation does not establish performance or error improvements against
EPI, EPIDirect, gated disk, or PT. No matched-PT benchmark is part of this task.

## Provenance

### Shared-search performance validation (2026-11-03)

The shared search was tested on native CoffeeMaker with point sampling, one tree,
six spatial neighbours, moving camera and the current temporal-view cache enabled.
Three alternating process repetitions measured 64 profiler-off fenced frames and
32 separate GPU timestamp frames per process:

| Workload / cost | Original searches (ms) | Shared search (ms) |
|---|---:|---:|
| S6 only, selection | 5.572736 | 4.382854 |
| S6 only, full frame | 47.415833 | 46.140700 |
| T→S6→A6, spatial selection | 5.684581 | 4.508352 |
| T→S6→A6, full frame | 98.266633 | 97.179617 |

All 18,449,000 GPU count records match the CPU oracle. Selected IDs and subsequent
RNG outputs match the unchanged selector across 67,928,064 GPU target-round checks
and 398,131,200 live full-pipeline spatial selections. All sixteen paired normal
captures (two seeds, four checkpoints, two workloads) are bitwise identical; four
additional diagnostic captures and eight marker-free production captures also
match. The optimized shaders are installed by default; the host DLL is unchanged.
Path shifting is unchanged. This is
a performance comparison at fixed work, not a new matched-PT quality benchmark.

Full settings, process ranges, validation and installation evidence are recorded in
`D:/Falcor9-Benchmarks/coffee-spatial-shared-search/20261104T022147402133Z/REPORT.md`.

### Original table

The user-supplied `lf_sameview_table.py` is preserved under `tests/light_field/`;
the two attached generator copies were identical. The supplied HLSL table is
preserved as `Source/Modules/ReSTIRPathTracing/LFSameViewR10.slangh`. The runtime
integration and calibration check are in `LFSameViewTable.slang`.

To regenerate a temporary export:

```text
python tests/light_field/lf_sameview_table.py --tile-radius 10 --strata 6 --out <temporary-stem>
```

The generated `.hlsli` is the source for the deployed `.slangh`; shader-copy
rules include it. Larger radii, different calibration, Gaussian-filtered
primaries, repurposing, and mixed spatial/angular proposals within a single round
remain unsupported. Sequential SSA is supported as described above.

# Precomputed nominal same-view rectangle

`randomDiskSampling="SameViewRect"` is an optional **Point + DiscreteNominal**
spatial selector. It supports full sampling with up to six proposals and the
existing normal/depth gate. It does not replace `SameViewTableR10` or change
Continuous ray generation.

## Population and units

For physical address `n=3*x+c`, select every in-panel address satisfying:

```text
cameraID(q) == cameraID(p)
abs(nq - np) <= sameViewRectRadiusN  # default 116 physical subpixel addresses
abs(yq - yp) <= sameViewRectRadiusY  # default 37 panel rows
q != p
```

The default rectangle is 233 address columns by 75 rows, approximately
plus/minus 38.67 logical panel pixels horizontally and plus/minus 37 rows
vertically. It includes all RGB channels. There is no separate residual bound:
at zero view difference, the EPI residual equals horizontal displacement.
`spatialRadius` and all angular EPI band settings are independent of this support.
There are no normal, depth, visibility or reservoir tests in static membership.

## Static precomputation

1. Evaluate the renderer's authoritative nominal-camera assignment on the GPU.
2. Build sorted per-row/per-camera CSR address lists using that map.
3. For each target, enumerate its exact clipped rectangular population once.
   Store offsets in row/address order, excluding self.
4. Deduplicate identical populations, comparing actual offset arrays after hash
   matches. Hash collisions cannot merge different populations.
5. Upload a target-to-pattern map, pattern start/count pairs, and packed uint16
   relative offsets. An offset code is `(dy+Ry)*(2*Rn+1)+(dx+Rn)`.

This trades one-time CPU construction and GPU memory for constant-size runtime
work. It avoids storing a separate full neighbour list for every target. The
static map comes from the same compiled camera function as nominal ray generation,
including view reversal; it is not an independently rounded calibration formula.
The rectangle area must fit uint16 offset encoding; unsupported sizes fail
explicitly. Host-generated lists include clipped edges, so no panel-boundary
rejection is needed at runtime.

The cache key includes dimensions, optical calibration, nominal assignment mode,
view reversal/count and both radii. Camera motion, scene depth, frame seed and
reuse round do not change the population. A newly created renderer instance builds
its own cache. Changing light-field properties can recreate that instance.

## Runtime selection

```text
pattern = targetPatterns[target]
(first, M) = patternRanges[pattern]
K = min(requested, M)
ranks = FloydUniformSubset(M, K, RNG(target, frameSeed, round, selectorTag))
selected = decode packedOffsets[first + ranks]
sort selected by physical address
pad unused slots with INVALID
apply the existing runtime normal/depth gate, when enabled
```

There is no runtime candidate enumeration, per-row counting, binary search,
calibration evaluation or EPI-guide dependency. The existing unbiased integer
range-reduction helper can retry an RNG draw; that is not geometric rejection.
The sampler guarantees exactly `min(requested,M)` distinct geometric proposals.
Postselection gating can reject proposals without refilling, as in current R10.
Seed and round are included in the RNG; only the population is cached, not the
chosen neighbours. Repeated addresses across rounds remain possible.

This samples a uniform subset of the whole rectangle. R10 instead takes one
proposal per spatial sector from an ellipse. Accordingly, R10 selected IDs and
rendered images are not expected to match this option bitwise. Geometry shifts,
MIS and conditional physical-channel shading are unchanged.

## Configuration

Spatial-only example (other transport/lighting settings supplied by the caller):

```python
lightFieldOptions = dict(
    representation="DirectInterlaced", interlacedViewMode="DiscreteNominal",
    filter="Point", repurposing=False,
    neighbors="RandomScreenDisk", spatialNeighbors=6, angularNeighbors=0,
    randomDiskSampling="SameViewRect", randomDiskGeometry="SingleView",
    sameViewRectRadiusN=116, sameViewRectRadiusY=37,
    jointPoolBuilder="Analytic", jointNeighborSelection="RankedPool",
    reuseSchedule="Direct", rounds=3,
)
```

For nominal SSA, keep the existing nominal angular configuration and set
`randomDiskSampling="SameViewRect"`, `epiDirectSpatialRounds=2` and the two
rectangle radii. The final A pass retains its own view/row/residual settings.
Nominal temporal reuse accepts both OwningChannel and LuminanceRGB targets.

Diagnostics report `sameViewRectRadiusN`, `sameViewRectRadiusY`,
`sameViewRectPatterns`, `sameViewRectBytes`, `sameViewRectBuilds` and
`sameViewRectBuildMs`. Build time includes map generation/readback, CPU construction
and buffer upload; it is startup work, not a steady-state selector measurement.

## Validation

CPU builder tests compare complete decoded populations with literal rectangle
enumeration, including small panels, boundaries, empty support and packing guards.
GPU tests compare uploaded populations and sampled addresses against the actual
nominal map, with seed/round and capacity variations. Exact RNG replay and
frequency checks validate the new stream, not parity with R10's different stream.

No scene-render benchmark is part of this implementation validation. GPU
selection speed and rendered quality must be measured separately before claiming
an improvement over R10.

Completed compute-only validation:
`D:/Falcor9-Benchmarks/sameview-rect-precomputed-validation/20261112T105352716839Z`.
FalcorTest and PathTracer Release builds passed. Native tables were constructed
for all 11,059,200 targets in both view orders; 32,768 GPU literal-population
cases and 131,072 sampling-frequency cases passed with zero membership or
CPU/GPU selected-ID mismatches. The native shared table has 111,251 populations
and occupies 88,599,828 bytes (84.50 MiB). CPU construction took 16.70 and 17.73
seconds for the two orders; these exclude GPU map generation and upload and are
not per-frame timings. Small-panel GPU checks, 160 exhaustive CPU small-map
cases and the four existing related option regressions also passed.

Reproduce after allocating a new run and building the two targets:

```powershell
python tests/light_field/validate_sameview_rect.py --out D:\Falcor9-Benchmarks\<allocated-run>
```

The controller saves source/binary hashes and copies, individual completion logs,
the two GPU reports and a combined `results.json`. The native oracle samples
4,096 target positions with four capacities per view order; it does not claim a
literal GPU exhaustive search at every native target.

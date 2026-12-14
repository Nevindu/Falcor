# Equal-count EPI proximity experiment

Status: completed on 2026-11-12. Native validation and eight quality seeds passed.
The original protocol below was followed; a NumPy analysis indexing error was corrected
without rerendering. Results: `D:/Falcor9-Benchmarks/cornell-nominal-proximity-equal-count/20261112T184356927884Z/REPORT.md`.

The question is whether tighter EPI residuals improve final angular reuse when they
provide the same number of usable input reservoirs. A normal six-slot comparison
mixes proximity with missing neighbours: the narrow band can pass fewer geometry
gates. Six distinct addresses can also inherit fewer than six distinct initial
paths after spatial reuse.

## Fixed configuration

Diffuse Cornell, native Go 1440×2560, DiscreteNominal point rays, current calibrated
18.409167 mm view spacing; one initial tree; six surface/diffuse/specular/transmission
bounce limits; Hybrid shifts. S1 and S2 use SameViewRect, six proposals each,
±116 horizontal subpixel addresses and ±37 rows, with the existing normal/depth gate.
Temporal reuse, repurposing and RTXDI are off. Primary emission is retained separately;
reflected direct lighting remains in reservoirs. Common luminance-target RGB reuse
and the existing conditional physical-channel final shading remain enabled.

Run S1/S2 **once per seed**. Before the normal final A pass, evaluate all six
diagnostic forks against that immutable S2 bank:

| A band | Gate-passing neighbours |
|---|---:|
| ±4 views, ±1 row, ±2 logical pixels residual | 3 and 6 |
| ±4 views, ±1 row, ±4 logical pixels residual | 3 and 6 |
| ±4 views, ±1 row, ±8 logical pixels residual | 3 and 6 |

The residuals above equal ±6, ±12 and ±24 horizontal subpixel addresses. Three
rows include the target row; same-view candidates remain eligible. All RGB channels
participate. No settings depend on measured radiance or reservoir weight.

## Equal count without hiding underfill

The diagnostic enumerates each exact nominal rank-tile slice, excludes self,
applies the existing normal/depth gate to every member, and uniformly samples
without replacement from the passing population using Algorithm R. It selects
min(K,population), without replacement/refill by duplicate. The unchanged production
selector still gates after drawing and remains the normal output path.

For K=6, compare all three bands only on the **same targets** where every band
has at least six passing candidates. Repeat separately for K=3. Report the retained
fraction and its R/G/B coverage. Do not compare the K=3 and K=6 headline masks as
though they were identical; a cross-K comparison must use their intersection.
Invalid primary guides and misses remain in the coverage accounting.

“Passing” means the normal/depth gate passes, not that a later shift contributes.
Visibility, Jacobian and target-function checks remain intact. Positive-shift rates
and contribution weights are outcomes, never criteria used to match the counts.
The common mask uses only deterministic primary geometry, not rendered errors.

## Compact captures and analysis

A fixed hashed cohort samples one pixel per 450 consecutive pixels, retaining all
three physical channels: 24,576 subpixel targets. Each fork records:

- Gate-passing population and selected count; target and source physical IDs.
- Actual GPU primary positions/normals and EPI disparity.
- Forward Jacobian, shifted luminance target, conditional-estimator input weight
  and colour ratio; canonical input included separately.
- Exact initial-target ancestry, carried in two optional uint sidecar buffers
  through the already-existing reservoir winner decisions. No added transport RNG.
- Reflected output and the matching retained primary emission.

The initial target ID uniquely labels the initial selected path **within one seed**
under this one-tree/no-temporal contract. It is not a hash of a replay seed. Equal
roots establish shared ancestry; different roots do not prove independence, and
shifted descendants of one root need not have identical radiance. The report includes
distinct positive-weight roots, duplicate-root incidence, and weight concentration
after grouping identical roots. None is advertised as an independent-sample ESS.

Score sampled physical-channel full illumination against the existing matching
16,384-SPP nominal PT reference. Use RMSE, relRMSE and MAPE with epsilon equal to
0.01 times the **full-reference mean**, unchanged across masks. Eight fresh seeds
provide paired differences and 95% seed-bootstrap intervals. Also report across-seed
variance, hit distance, shift-positive fraction and ancestry. These are cohort and
shared-support results, not a new full-image equal-time claim. The fixed-cohort
bootstrap does not measure uncertainty from spatial subsampling or reference noise.

Tighter residual can also change angular offsets, row/channel mix and ancestry.
Equal count removes the underfill confound; it does not isolate Euclidean distance
from every other selection property. The raw IDs/positions support those follow-ups.

## Validation before quality captures

1. Compile host code and compile the standalone selector/probe to DXIL offline.
   CPU tests enumerate Algorithm-R draw sequences and check metrics/ancestry/cohort.
2. On the GPU, compare exact slice membership against a literal full-row oracle
   on 384 fixed subpixel targets (every 64th cohort block), all six arms. Check
   fill, uniqueness, self exclusion and positive-weight ancestry for all targets.
3. Reconstruct the conditional output in a separate probe; require bitwise equality
   with the actual gather output for all targets and arms.
4. Require bitwise normal rendered-image parity between feature off, sidecar tracking
   only, and all fork captures. Require identical canonical source/geometry records
   across forks. Point-mode population must stay unchanged across seeds, nested
   across radii, and independent of requested count.
5. Only then permit the eight-seed capture phase. Fail closed on missing validation.

The explicit GPU validation/render commands are prepared but **not run during setup**.
Fork timings are deliberately not production performance measurements: complete
gating, ancestry and six alternate A passes add diagnostic work.

## Storage and commands

Allocate under D:\Falcor9-Benchmarks with benchmarks/manage.py. The controller
copies a private runtime and freezes settings, shader/source/binary hashes, scene,
calibration, reference hash and camera. It reuses the existing reference in place.
Each seed writes about 56.4 MiB of compact data; eight seeds plus validation and
the shared camera maps are about 0.52 GiB, excluding the private runtime and shader cache. No full images or
full reservoir banks are saved. Optional ancestry buffers add about 84.4 MiB VRAM.

From Falcor/tests/light_field, using a host Python with NumPy:

```text
python nominal_proximity_experiment.py prepare --out D:\Falcor9-Benchmarks\<allocated-run>
python nominal_proximity_experiment.py verify --out D:\Falcor9-Benchmarks\<allocated-run>
# The following commands launch rendering; wait for user authorization:
python nominal_proximity_experiment.py validate --out D:\Falcor9-Benchmarks\<allocated-run>
python nominal_proximity_experiment.py run --out D:\Falcor9-Benchmarks\<allocated-run>
# Offline, after captures exist:
python nominal_proximity_experiment.py analyze --out D:\Falcor9-Benchmarks\<allocated-run>
```

If tight and broad bands perform similarly at equal count but production differs,
underfill is implicated. If tighter bands improve at equal count, their proximity
benefit was previously masked. If broader bands still win and carry more distinct
roots or less concentrated root weights, diversity becomes a supported explanation,
not a proven causal conclusion; a separate diversity-matched intervention would
be needed. If six-neighbour coverage is small, report that limitation rather than
extrapolating the conditional result to the entire image.

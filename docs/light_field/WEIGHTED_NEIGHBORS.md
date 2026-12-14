# Geometry-weighted joint neighbor sampling

Set `lightFieldOptions.jointNeighborSelection` to `"Weighted"` to enable the new
optional mode. The default remains `"RankedPool"`. Weighted selection requires
`DirectInterlaced` and `JointSpatioAngular`; incompatible configurations report
an error. Both analytic and indexed enumeration are supported.

Repurposing OFF now shares candidate enumeration and scoring across all rounds,
while retaining independent round samplers. Native moving-frame time improves
from 340.278 to 239.736 ms, with exactly matching HDR. See
[WEIGHTED_SHARED_ROUNDS.md](WEIGHTED_SHARED_ROUNDS.md) for the implementation,
focused checks, and additional selected-ID memory.

```python
"lightFieldOptions": {
    "representation": "DirectInterlaced",
    "filter": "Gaussian",
    "repurposing": False,
    "neighbors": "JointSpatioAngular",
    "jointNeighborSelection": "Weighted",
    "jointPoolBuilder": "Analytic",
    "spatialNeighbors": 3,
    "angularNeighbors": 3,
    "rounds": 3,
    "cacheJointNeighbors": True,
    "reuseSchedule": "Direct",
}
```

## Selection

With repurposing OFF, one candidate is one physical subpixel target (pixel plus
R/G/B channel). Existing view/cell eligibility and the EPI ellipse remain in force.
For normalized squared EPI/spatial/angular distance `r2`, its geometry weight is
`exp(-9*r2)` within the existing support. Zero weights are ineligible. No radiance,
reservoir weight, successful-shift status or historical confidence enters selection.

For each eligible candidate, generate an independent exponential-race key
`-log(U)/weight`, using the LF neighbor random stream keyed by source group,
destination target and seed/round. Retain the smallest K keys in a max heap of
size K, where K is the requested joint count (at most eight). Sort only those K
final entries to return the race order. This implements sequential sampling
proportional to remaining weights, without replacement. It is not the old uniform
sampling among the highest-scoring 25. Group-ID tie breaking resolves finite-RNG
ties deterministically.

Duplicate addresses use the same candidate key and cannot obtain extra chances.
Retained duplicates are rejected; an evicted key cannot re-enter because the
heap's cutoff only improves. The analytic representative check is retained for
multi-member groups; singleton OFF groups need no representative search.
When repurposing is enabled, selection uses the existing complete-group geometry
score and the existing anchor/member policy after selection. GPU enumeration
oracles cover both grouping modes; native timing and image checks here use OFF.

## Caching and estimator accounting

Sampled lists are regenerated each frame seed and reuse round. A fixed seed keeps
its usual deterministic behavior. We do not indefinitely cache six random choices.
`cacheJointNeighbors=true` retains calibrated coordinates and nominal geometry
guidance, with existing invalidation, but allocates no ranked-pool buffer in this
mode. With the cache disabled the original direct coordinate/geometry evaluation
remains available. At native panel resolution the guidance cache is 132,710,400
bytes, versus 1,282,867,200 bytes for guidance plus ranked pools in the matched case.
The optimized OFF path additionally stores each round's selected IDs until that
round consumes them: 796,262,400 bytes for six neighbors and three native rounds.
All rounds share one traversal per frame, but choices still vary independently
with round and seed. Repurposing ON retains separate round traversals.

Selection is committed before examining source reservoir contents. Condition on
the selected geometry-only list S. Existing pairwise MIS partitions each chosen
source/central pair's target integral into complementary terms. For n chosen
neighbors, the central base term plus n complete pair terms, divided by n+1,
still estimates the same integral for any fixed S. Averaging over a different
geometry-only distribution of S needs no inverse neighbor-selection probability
and no new transport weight. This differs from estimating a sum over all possible
neighbors. The categorical correction for repurposing is unchanged.

Empty selected source reservoirs remain proposals; failed shifts receive the
existing reverse compensation. No outcome-dependent resampling is added. Fresh
paths, temporal reuse, immutable round sources and transport RNG remain unchanged.
Frame/round candidate randomness is separate from transport and reservoir merges.

## Native performance

This historical comparison predates subsequent optimizations. The ranked mode
now measures 152.445 ms; see [RANKED_POOL_HEAP.md](RANKED_POOL_HEAP.md). Weighted now
measures 239.736 ms; see [WEIGHTED_SHARED_ROUNDS.md](WEIGHTED_SHARED_ROUNDS.md).

RTX PRO 6000 Blackwell, D3D12, 1440x2560 Cornell, Gaussian, repurposing OFF,
Reconnection, Direct, six neighbors x three rounds, radii 8 pixels / 4 views,
temporal OFF, horizontal motion 0.00025 per frame. Six warmups and three measured
frames, identical profiling/wait policy. This is a short diagnostic comparison.

| Measurement | RankedPool | Weighted |
| --- | ---: | ---: |
| Whole-frame synchronized wall | 206.934 ms | 340.278 ms |
| Candidate-cache construction | 147.738 ms | absent |
| Guidance refresh | 0.966 ms | 0.567 ms |
| Neighbor selection, all three rounds | 7.176 ms | 282.120 ms |
| Forward/reverse shifts, all three rounds | 31.149 ms | 31.427 ms |
| Gather, all three rounds | 9.232 ms | 9.355 ms |

**Weighted mode is slower in this workload.** This original version avoided
top-25 maintenance, but enumerated and scored all targets again in every round.
The shared-traversal update removes that repetition for OFF. Ranked mode rebuilds only
changed pools and cheaply draws from those pools in later rounds. The tradeoff
must not be represented as a speedup over RankedPool. In the original comparison,
guidance/pool storage fell by 1,150,156,800 bytes;
reuse scratch remains bounded and unchanged. No static performance claim is made.

## Focused checks and evidence

- `LightFieldWeightedNeighborSampling`: 65,536 trials agree with exact ordered
  pair probabilities for unequal weights. Checks heap output against full key
  sorting, reverse enumeration, duplicate visits, empty/small neighborhoods and
  zero/nonfinite weights.
- `LightFieldWeightedJointPool`: analytic, indexed and exhaustive enumeration
  produce identical weighted choices/keys. Includes cached/direct coordinates,
  ON/OFF grouping, unequal anchor masses, view reversal, partial panels, native
  width/height strips and miss shears.
- Ranked analytic-pool regression, existing reuse estimator oracle and option
  validation pass. No existing tolerance was relaxed.
- `run_weighted_validation.py` runs OFF interlaced Cornell transport checks under
  Reconnection and Hybrid with temporal reuse and horizontal motion, then a
  focused Gaussian image comparison against conventional LF PT and RankedPool.
  It records four independent 128-frame realizations per method and includes
  finite-reference uncertainty. This is not a full convergence campaign.

The focused comparison passed: weighted RGB mean differences from PT were
`(+0.000315, -0.001298, -0.000621)`, with combined standard errors
`(0.003096, 0.002213, 0.000521)`. Both methods were within three combined standard
errors in every channel. Across these four runs, mean pixel variance was 0.011431
for Weighted versus 0.019912 for RankedPool; MSE against the finite PT mean was
0.016324 versus 0.022627. These small-image, few-run measurements do not establish
better quality per unit time, and the reference itself is noisy.

Evidence paths:

- Weighted native: `build/lf-deep-profile/20260927T231055Z/`.
- Matched ranked native: `build/lf-deep-profile/20260927T231203Z/`.
- Integration/image comparison: `build/lf-weighted-validation/20260927T231250Z/`.
- Unit logs: `build/lf-weighted-oracles.log` (weighted pool passes; initial sampling
  fixture link error), `build/lf-weighted-sampling.log` (corrected fixture passes),
  `build/lf-weighted-ranked-regression.log`, `build/lf-weighted-estimator.log`,
  `build/lf-weighted-options.log`.

The older Reservoir-Splatting checkout was not modified. Production deployment
provenance is recorded by the native/integration runners. No quilt or broad
transport/convergence suite was run.

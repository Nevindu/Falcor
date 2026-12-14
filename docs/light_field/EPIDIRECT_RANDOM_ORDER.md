# Experimental random-order EPIDirect

The optional `lightFieldOptions.epiDirectRandomOrder=true` selects a counted,
conservative-ticket sampler. It requires `jointPoolBuilder="EPIDirect"` and
`epiDirectCellEnumeration=true`. It defaults to false; ordinary optimized
EPIDirect remains unchanged. This is a Point/Continuous experimental option
under the existing EPIDirect configuration restrictions.

The candidate band is unchanged: `epiDirectViewRadius`, `epiDirectResidualRadius`
and the existing row radius. Calibration certificates and authoritative
ambiguous-boundary checks are retained. Selected-ID parity with the old
enumerator is deliberately not required.

## Algorithm

1. Traverse the existing conservative row/period bounds. Store nonempty stripe
   intervals as `(basePhysicalID, claimedPeriod, exclusivePrefixCount)`.
2. Draw a uniform rank among all unvisited tickets using rejection-corrected
   integer range reduction. A sorted list of visited ticket ranks maps the
   unvisited rank back to the original population; binary search locates its
   interval. This small-array implementation is not a constant-time hash map.
3. Certify membership with the existing FP32 certificate. Invoke the exact
   rounded forward calculation only if ambiguous. Self is an invalid ticket.
4. Retain eligible addresses until K have passed or the population is exhausted.
   Authoritative period ownership gives each eligible physical address one
   accepting ticket despite padded interval overlap.
5. Sort retained physical IDs and pad unfilled slots with INVALID.

The local RNG uses target, frame seed and reuse round in a separate domain.
It does not consume the merge RNG stream. The first K eligible tickets in a
uniform permutation give a uniform subset of the eligible addresses under
the ideal independent random-word model. The exact eligible population count
is unknown after early stopping and is not used by the transport estimator.

## Bounded storage and fallbacks

The current experimental limits are 64 interval descriptors (three uints each)
and 24 visited ticket ranks, plus the selected-ID array. The descriptors and
visited ranks have a combined declared payload of 864 bytes per invocation;
this is not a measurement of native registers or spilling. Values are local
to one target-round, with no persistent candidate buffer.

If interval storage or prefix-count arithmetic overflows, restart a complete
streaming enumeration before retaining any samples. If the draw budget is
exhausted, retain the accepted prefix and run Algorithm R only over **unvisited**
eligible tickets. Already rejected tickets are also excluded. Both paths use
unbiased bounded integer draws; neither truncates support or causes artificial
underfill. Geometry is immutable throughout a selection call.

## Validation and profiling

`tests/light_field/validate_epi_direct_random_order.py` requires an allocated
D: output directory. Its phases are `prepare`, `gpu`, `analyze`, `profile` and
`profile-analysis`. It only launches FalcorTest compute tests, never scene
rendering. It preserves completed input campaigns.

Validation covers:

- Exact small-population subset probabilities, including fallback continuation.
- Exhaustive shader support/fill checks across dimensions, calibrations, view
  reversal, near-parallel disparities, row radii and capacities 0/1/3/6/8.
- 4,095 saved Cornell guides with capacities three/six, two seeds and three rounds.
- Literal full-row support comparison, unique eligible ownership, duplicate
  rejection, and CPU replay of the new RNG and sampling algorithm.
- Forced interval overflow, zero-draw fallback and two-draw continuation.
- Address and pair inclusion frequencies on sixteen saved targets with 4,096
  seeds each. These are PRNG smoke tests, not a proof that finite PRNG streams
  are independent uniform random words.
- Bitwise preservation of the default selector's saved IDs and diagnostics.

The profile compares complete, counter-free selectors on 11,059,200 work items,
including interval construction, temporary metadata, selection and fallback.
Saved guides are tiled with varied seeds. Three independent processes per
capacity each use twelve paired ABBA/BAAB blocks and two dispatches per timestamp
interval. Compilation, upload and readback are excluded. The timed kernels'
selected IDs are compared with the diagnostic kernels.

Evidence: `D:/Falcor9-Benchmarks/epi-direct-random-order/20261105T075922755525Z/`.
See its `REPORT.md`, `results.json` and `profile-results.json` for measured
results and limitations. Do not infer a full-render or matched-PT improvement
from selector-only timing.

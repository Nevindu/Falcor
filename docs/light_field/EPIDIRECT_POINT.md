# Direct EPI-band proposals for point sampling

`lightFieldOptions.jointPoolBuilder="EPIDirect"` selects a bounded, direct
joint spatio-angular proposal generator. It is an opt-in prototype; the existing
EPI and SSAT selectors and their defaults are unchanged.

For the complete derivation, pseudocode, optimisation history and native Cornell
results, see the [consolidated EPIDirect report](EPIDIRECT_ALGORITHM_AND_RESULTS.md).

Load `scripts/ReSTIRLFEPIDirect.py` for a native Looking Glass Go point-mode
graph with four initial RIS trees, two reuse rounds and six requested neighbours.
Load the scene separately. The script enables accumulation for interactive
display; the validation worker captures individual frame estimates instead.

## Geometry and sampling

The selector uses the renderer's calibrated continuous view coordinate, slanted
stripe lattice and existing primary-hit EPI shear. It does not introduce a second
display-distance convention. The saved primary guide is shared across reuse
rounds; the selected neighbours are independently randomized each round.

For target guide `(k0, y0, v0, H)`, where `k0` is a subpixel-column coordinate
and `H` is the horizontal shear in logical panel pixels per view unit, accepted
addresses `(k,y)` satisfy:

```text
abs(v(k,y) - v0) <= epiDirectViewRadius
abs(y - round(y0)) <= epiRowRadius
abs((k - k0)/3 - H*(v(k,y) - v0)) <= epiDirectResidualRadius
```

The calibrated lens period makes view an affine function of stripe within each
period. The implementation projects the EPI band onto an integer period range,
draws a period, intersects its stripe interval with the view and residual bands,
then draws an integer stripe. Conservative bounds cover calibration rounding;
the exact forward calibration performs final acceptance. Panel boundaries,
self-neighbours and duplicates are rejected. In the default proposal mode,
there is no candidate enumeration,
indexed lookup, ranked pool, race, source-reservoir read or extra ray query in
the proposal generator.

Each slot first tries its assigned view stratum. Later attempts use the full
view interval to reduce failures in sparsely occupied strata. Rows and periods
are randomized, with target, frame seed, round, slot and attempt in the random
key. Random cyclic permutations and reflection vary stratum order. This is
period-then-address sampling: it is **not uniform over all eligible physical
subpixels** and does not reproduce the existing EPI selector's distribution.
No Gaussian score is applied.

`epiDirectOccupiedPeriods` conditions the period draw on immutable calibration
occupancy. The selector unions the masks for the raw view bins touched by the
current continuous view interval, restricts them to the projected period range,
and samples a uniformly random occupied period by bit rank. This avoids snapping
all empty-period draws to the same adjacent period. It preserves geometric
support but changes proposal probabilities and therefore individual images.
It is still not uniform over eligible subpixels. A set bit only establishes
calibration occupancy; the exact continuous view and depth-dependent residual
checks remain necessary. Coarse bins and conservative masks can admit failed
proposals.

The mask is built at layout preparation and reused across frames and rounds.
It occupies 37,857,284 bytes at native Go resolution, including precomputed
power-of-two bin unions. Any continuous bin range needs only two table reads per
mask word, and up to four words are retained in registers for rank selection.
Larger period ranges retain a general two-pass implementation with identical
sampling. There is no per-target
candidate cache. Target coefficients and the full view-band projection are
prepared outside the slot/attempt loops; each slot prepares its stratum once.
Neighbourhoods of at most three rows prepare their row geometry once per target
in scalar registers. Larger row neighbourhoods prepare the chosen row once per
attempt for all inverse/forward checks. This is temporary shader state, not a
persistent per-target GPU buffer.

## Options

| Option | Default | Meaning |
|---|---:|---|
| `epiNeighbors` | 6 | Requested joint neighbours; 0–8 supported |
| `epiRowRadius` | 1 | Integer row radius; 1 includes three rows |
| `epiDirectViewRadius` | 4 | Continuous calibrated view radius, clipped at the view-zone boundary |
| `epiDirectResidualRadius` | 8 | Horizontal EPI residual radius in logical panel pixels |
| `epiDirectMaxTries` | 4 | Maximum attempts per requested neighbour |
| `epiDirectStratifiedTries` | 2 | Initial attempts restricted to that slot's view stratum |
| `epiDirectOccupiedPeriods` | true | Randomly sample periods from the calibration occupancy union; false retains the original period proposal |
| `epiDirectEnumeration` | false | Verify all discrete addresses in the same band and select a uniform subset without replacement |
| `epiDirectIntervalRanks` | false | Count exact interval populations, then select distinct global ranks |
| `epiDirectCellEnumeration` | false | Certify candidate eligibility with FP32 bounds and verify ambiguous cases; retain enumeration's Algorithm R selection |
| `rounds` | 2 in preset | One to three rounds supported |

`epiSourceViewBudget`, EPI Gaussian sigmas, `epiOccupiedPeriods`, and the old
EPI shared-candidate/race controls are not used by this selector. EPIDirect has
its own occupancy switch and builds the unions from the existing immutable masks.
`jointNeighborSelection="Weighted"` selects the existing host routing; it does
not enable weighted sampling inside `EPIDirect`.
The three complete-band modes (`epiDirectEnumeration`, `epiDirectIntervalRanks`
and `epiDirectCellEnumeration`) are mutually exclusive.

### Verified discrete enumeration

Set `epiDirectEnumeration=true` to opt into the verified enumeration selector.
It keeps the same view, residual and row band and the same exact forward
acceptance. For every row it walks the projected integer period range, clips
each period to a conservative stripe interval, and verifies each integer stripe
before counting it. The authoritative period check gives every physical address
one owner despite overlapping conservative bounds. Self is removed before
selection. A size-K streaming reservoir selects distinct valid addresses, using
target/frame/round-specific randomness; selected IDs are sorted for merge order.

There is no segment-list cap and no candidate retry budget. Fill is
`min(epiNeighbors, eligibleAddressCount)` for the verified support. The retry,
stratification and occupied-period options are ignored in this mode, and the
occupancy-union table is not allocated. Geometry is enumerated separately in
each reuse round, with O(K) local selected-address storage and no persistent
candidate cache. This changes the sampling distribution and images; it is not
a bitwise-equivalent acceleration of the original period proposal.

### Corrected interval counting and distinct ranks

Set `epiDirectIntervalRanks=true` and `epiDirectEnumeration=false` to use the
count-and-rank implementation. It retains the same continuous view, row and
residual band and the renderer's FP32 forward calibration. It does not replace
the calibration with integer view bins or a decimal fixed-point approximation.

The first pass visits conservative period/stripe intervals and counts eligible
addresses. Blocks of at most 32 stripes are counted directly when conservative
bounds prove that every address passes. Otherwise, exact forward checks produce
an acceptance bit mask. This fallback is necessary at calibration boundaries
and near parallel EPI slopes: valid endpoints alone do not prove that all rounded
residuals inside the interval are valid. The period ownership check prevents
overlapping guarded intervals from counting an address twice. Self is excluded.
The 32-stripe block size is a processing width, not a cap on candidates or periods.

Floyd sampling then chooses `min(epiNeighbors, eligibleAddressCount)` distinct
global ranks. Integer rejection sampling removes the bounded-integer conversion
bias; each ideal random subset has equal probability. A second interval pass
maps the sorted ranks to addresses. Target, frame seed and reuse round determine
the random stream, so rounds retain independent randomized selection. Storage
is O(K), with no candidate list or persistent per-target cache. Retry,
stratification and occupied-period controls are ignored, and the occupancy-union
table is not allocated. The existing point-guide cache is still used.

This mode has the same complete support and guaranteed fill as verified
enumeration, but uses a different RNG domain and selection algorithm. Its IDs
and eventual images are not expected to match old Algorithm R bitwise. Existing
defaults are unchanged. Two interval passes can cost more geometric work than
one-pass enumeration; this implementation is not yet a demonstrated speedup.

Validation and reproduction commands are in
[`validate_epi_direct_interval_ranks.py`](../../tests/light_field/validate_epi_direct_interval_ranks.py).
The saved Cornell replay and synthetic compute-test report is in
[`build/epi-direct-interval-ranks/20261027/REPORT.md`](../../build/epi-direct-interval-ranks/20261027/REPORT.md).
No render or timing benchmarks were run for this change.

### Cell classification with exact boundary verification

Set the following options to opt into the cell classifier:

```python
jointPoolBuilder = "EPIDirect"
epiDirectCellEnumeration = True
epiDirectEnumeration = False
epiDirectIntervalRanks = False
```

The view, row and residual band is unchanged. In the validated Cornell preset
these radii are four continuous views, one row and eight logical panel pixels.
The saved floating-point guide is retained, and the actual target ID remains a
separate argument. This mode uses no Gaussian weighting. Retry, stratification
and occupied-period controls are ignored, and the occupancy-union table is not
allocated. All selector defaults remain unchanged; the new mode defaults OFF.

This is a staged optimization of exact enumeration. It retains the existing
conservative period and stripe intervals, including their completeness guards.
Each candidate stripe receives a cheaper FP32 classification before an exact
calibration call is considered. The rounded stripe-plus-tilt and offset
subtraction match the forward expression; a FP32 reciprocal multiplication
approximates its raw calibrated phase. A bound of `4*u*(abs(raw)+1)`, where
`u=2^-24`, is expanded outward by one floating-point ULP. Monotone, explicitly
rounded operations then propagate the raw interval through period ownership,
continuous view and EPI residual. A candidate is accepted or rejected directly
only when those bounds certify the decision. Ambiguous candidates use the
authoritative forward calibration and exact acceptance expression, including
the actual period owner. Extreme/nonfinite arithmetic and zero-crossing cases
also use the exact path.

There is no fixed endpoint-distance guard and no division by `1-h*s` in this
classifier. Near-parallel slopes are handled by bounded residual evaluation
rather than an arbitrarily widened endpoint collar. This implementation still
visits each candidate stripe in the conservative cells; it is not the proposed
approximately 15-operation relative-cell reformulation or a claim that the
candidate loop has been eliminated.

Candidates are processed in the same order as verified enumeration. The `ENUM`
random domain, Algorithm R state transitions, bounded-integer conversion and
draw schedule are unchanged; classification consumes no random values. This
preserves the eligible set and selected IDs in the validation below, including
independent round randomization. Output IDs retain the same sorted merge order.
The intended fill remains `min(epiNeighbors, eligibleAddressCount)`, with O(K)
selected-address storage and no persistent candidate cache.

Validation completed on D3D12 on 2026-10-28: 30,720 synthetic cases cover four
layouts, four calibrations, both view directions, capacities 0/1/3/6/8,
near-parallel slopes, narrow/zero residual bands and perturbed floating guide
anchors. The tests check each certified accept/reject against full-row exact
calibration, as well as selected IDs and adjacent period ownership. The saved
Cornell replay covers 4,095 targets, two seeds, three rounds and capacities three
and six (49,140 target-round/capacity cases). Candidate counts/hash sums and all
selected IDs match the exhaustive CPU oracle and existing GPU enumeration.
A further saved-guide GPU check scans every physical address in all band rows
for each of the 4,095 targets, comparing membership directly (not just counts or
hashes). It reports zero missing/extra memberships and zero wrong-period owners.
Old proposal and enumeration controls retain their archived IDs and counters.

Mean exact forward evaluations fell from 26.977045 to 0.233211 per target-round
(99.14% fewer). Mean selected count is unchanged: 2.999023 for capacity three,
5.995116 for capacity six. Three and six of the 4,095 targets respectively have
fewer eligible addresses than requested; there is no additional underfill.
The six-slot subsets change between the first two rounds for 99.646% of targets;
each round retains its original RNG stream, rather than forcing disjoint IDs.

The isolated, counter-free selector profile on an NVIDIA RTX PRO 6000 Blackwell
Workstation Edition (driver 596.71) measured 11,059,200 target-rounds per dispatch:

| Slots | Exact enumeration (ms) | Interval ranks (ms) | Verified cells (ms) | Cells vs enumeration |
|---:|---:|---:|---:|---:|
| 3 | 9.763455 | 18.071512 | 3.519263 | 2.774x faster; 63.95% less time |
| 6 | 9.840736 | 18.310741 | 3.545497 | 2.776x faster; 63.97% less time |

Values are means of 24 timestamp intervals per arm, each containing two
dispatches, in 12 rotating paired ABC/CBA blocks. Six-slot cells/enumeration
time ratio is 0.36029 with a paired-block bootstrap 95% interval [0.35511,
0.36321]. This describes repeated measurements in one GPU session, not
independent campaigns. Timed kernels write the same eight-ID output format and
their actual compiled outputs match the diagnostic replay. The initial failed
profiling attempt had an unbound output UAV; its data is quarantined and excluded.

The workload repeats the saved guide distribution with new seeds. These are
selector timings for one target-round per work item, not full-frame timings or
measurements of a complete three-round renderer. No scenes, paths or images were
rendered, no image-bitwise equivalence or new error metrics are claimed, and no
matched-PT campaign was run. Full-frame speed and locality still need measurement.
The unchanged band is the historical Cornell saved-guide configuration, not the
later 69.7-mm-baseline campaign. Existing bounded-pool uniform EPI has different
support and was not part of this exact-enumeration profile.

With FalcorTest rebuilt and NumPy available, run from the Falcor root:

```text
python tests/light_field/validate_epi_direct_cells.py prepare
python tests/light_field/validate_epi_direct_cells.py gpu
python tests/light_field/validate_epi_direct_cells.py analyze
python tests/light_field/validate_epi_direct_cells.py profile
```

The [validation harness](../../tests/light_field/validate_epi_direct_cells.py)
writes artifacts to
[`build/epi-direct-cells/20261028/`](../../build/epi-direct-cells/20261028/).
See [validation results](../../build/epi-direct-cells/20261028/results.json) and
[profile results](../../build/epi-direct-cells/20261028/profile-results.json) for
full-precision values, raw measurement locations and source hashes.
Selector-only timing excludes guide generation, path shifting, reservoir
merging and full-frame rendering costs.

Supported configuration: DirectInterlaced, Point, full sampling
(`repurposing=false`), JointSpatioAngular, primary-hit guidance (`Auto` or
`PrimaryHit`), temporal reuse OFF, no angular refill, and compatibility gates
OFF. Unsupported combinations are rejected. Gaussian measurement filtering,
repurposed anchors and position/normal compatibility gating are not implemented
for this first version.

## Estimator and bounded work

The shift, Jacobian, reverse-target evaluation and reservoir-merging code is
unchanged. Selection depends on point geometry and random keys, not sampled
radiance, reservoir weights or shift success. The existing central reservoir
remains available when proposals fail.

For the original retry-based mode, with six neighbours and four attempts,
there are at most 24 proposal attempts
per target per round. A failed slot is left invalid; six requested neighbours
does not guarantee six selected neighbours. Statistics should report occupancy
alongside timing. The existing `neighborOutOfBounds` counter also includes these
unfilled slots, so it must not be interpreted as a panel-boundary-only count.

## Validation and reproduction

`LightFieldEPIDirectOptions` tests host restrictions.
`LightFieldEPIDirectSlabs`, `LightFieldEPIDirectIntervals`,
`LightFieldEPIDirectNativeBoundaries` and `LightFieldEPIDirectSelection` test the
GPU implementation. Coverage includes near-parallel interval clipping,
calibration rounding, both view directions, native address boundaries,
capacities 0/1/3/6/8, replay, round variation, self-exclusion and duplicates.

`tests/light_field/validate_epi_direct.py` provides before/after EPI controls,
small and native Cornell captures, uninstrumented timing and separate profiling.
It audits the deployed runtime in place and never launches PT. Its native screen
uses only two unique seeds and different selector coverage, so its error results
are preliminary, not a matched-PT or equal-coverage conclusion.

The initial validation and measured results are stored in
`build/epi-direct/20261017/`; GPU/CPU test logs and source snapshots are in
`build/lf-epi-direct/20261017/`.

`tests/light_field/validate_epi_direct_occupied.py` compares occupied-period
sampling ON/OFF against the original saved native run, using identical coverage,
retry budgets and stratification. The `replay` phase obtains actual GPU attempt
counters in a separate test dispatch and requires its IDs to match the captured
render IDs. Timed rendering has no attempt counters. `LightFieldEPIDirectOccupied`
checks mask support at all native addresses in both view directions and across
narrow/boundary intervals; `LightFieldEPIDirectBitRanks` checks every set-bit rank
of 65,536 masks. Results and source snapshots are in
`build/epi-direct-occupied/20261017/`.

The [occupied-period validation report](../../build/epi-direct-occupied/20261017/REPORT.md)
records the final measurements. Hoisting with occupancy OFF preserves the old
native images bitwise and reduces selection from 10.65 to 9.48 ms. Occupancy ON
raises average native fill from 3.93 to 4.25, lowers attempts from 17.69 to 15.54,
and takes 11.56 ms for selection / 70.57 ms per frame. Compared with the original
68.32 ms EPIDirect, its squared time-error metrics improve 4.6–6.6% in the
two-seed screen. Existing uniform EPI still has lower error per unit time for
these tested presets. Numerical guards and stratification are unchanged.

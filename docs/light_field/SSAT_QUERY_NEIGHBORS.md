# SSAT-style finite-query weighted neighbors

`scripts/AreaReSTIRLFSSAT.py` enables this opt-in mode for interlaced rendering
with repurposing OFF. Existing Indexed and Analytic policies are unchanged.

```python
"lightFieldOptions": {
    "representation": "DirectInterlaced",
    "calibrationProfile": "light_field/looking_glass_go.json",
    "filter": "Gaussian",  # Point also supported.
    "repurposing": False,
    "neighbors": "JointSpatioAngular",
    "jointPoolBuilder": "SSAT",
    "jointNeighborSelection": "Weighted",
    "ssatGatherRadius": 1,
    "ssatSpatialSigma": 3.0,
    "ssatAngularSigma": 0.5,
    "ssatSampler": "Race",  # PrunedRace preserves choices; Envelope is experimental.
    "ssatEnvelopeFixedProposal": False,  # Envelope only; experimental and slower on Cornell.
    "spatialNeighbors": 3,
    "angularNeighbors": 3,
    "rounds": 1,  # May be increased to 3 (maximum 8).
    "reuseSchedule": "Direct",
}
```

For a destination at continuous calibrated coordinates `(X,Y,U)` and its nominal
depth-derived EPI shear `s`, query centers are
`(X+s*du+dx, Y+dy, U+du)`, with `dx,dy = -1,0,+1` pixels and
`du = -3,-2,-1,0,+1,+2,+3` continuous view units: **63 queries**.
Miss rays use the existing infinite-depth shear. The stencil uses unit spacing;
`spatialRadius` and `angularRadius` do not control it.

Each query gathers all RGB subpixels in a physical pixel window centered on
`floor(query.xy)`. Radius 1 means a **3×3 physical-pixel gather per query**,
distinct from the 3×3 stencil of query points. Radius is configurable from 0 to 7.
Windows clip to the panel. Queries outside the calibrated angular range are
omitted, without wrapping or clamping their view coordinate.

For each gathered subpixel, sum the geometry kernels from every query window
containing it:

`weight = sum(exp(-||candidate.xy-query.xy||²/sigmaX² - (candidate.u-query.u)²/sigmaU²))`.

The defaults are `sigmaX=3` physical pixels and `sigmaU=0.5` continuous view units
(both configurable from 0.01 through 32). The angular sigma is expressed in this
renderer's calibrated view coordinate, not the paper's physical viewing-plane
coordinate. This adapts SSAT's finite queries and sparse gathers to neighbor
selection; it does **not** reproduce SSAT's per-query normalized radiance
reconstruction. There are no radiance-dependent selection weights.

Overlapping windows contribute to the same candidate's complete weight. Each
candidate enters the weighted exponential-race sampler exactly once. It selects
`min(8, spatialNeighbors+angularNeighbors)` distinct subpixels; the default is six.
There is no top-25 pool, view/cell index or indexed fallback. The nine spatial
windows at each angular offset are traversed as their union, avoiding duplicate
calibration work; the separable kernel sum avoids evaluating all 63 kernels
individually. With radius 1 this visits at most 7×25 physical pixel addresses
before cross-view deduplication, or 525 subpixel addresses.

Enumeration and scoring are shared across rounds; each round has independent
random keys. Existing immutable source reservoirs, forward/reverse shifts and
reservoir normalization are retained. Empty slots and failed shifts retain the
existing proposal accounting. Temporal reuse remains a separate control.

Unsupported combinations (quilt, repurposing ON, RankedPool, non-joint reuse,
disabled EPI guidance, or angular refill) produce configuration errors.

## Focused validation

`LightFieldSSATQueries` compares the production traversal against exhaustive
enumeration of every panel subpixel and all 63 individual query kernels. It
checks support, duplicate ownership, aggregate weights and selected IDs for
one/three rounds, both view orders, all channels, panel/view edges, positive and
negative shear, small panels and gather radii 0/1/7. No index buffers are bound.
`LightFieldOptions` checks valid and unsupported configurations. Existing weighted
sampler and estimator tests cover distinct sampling and proposal accounting.

Render-validation controls: `LF_JOINT_BUILDER=SSAT`, `LF_JOINT_SELECTION=Weighted`,
`LF_REPURPOSE=0`, `LF_NEIGHBORS=JointSpatioAngular`. Optional controls are
`LF_SSAT_GATHER_RADIUS`, `LF_SSAT_SPATIAL_SIGMA`, `LF_SSAT_ANGULAR_SIGMA`.
Runtime statistics expose `neighborIndexBytes` (zero for SSAT) and
`ssatQueriesPerInteriorTarget` (63, before boundary clipping).

## Analytic pruning and envelope prototype (2026-09-28)

Set `lightFieldOptions.ssatSampler` to one of:

- `Race` (unchanged default): exhaustive physical-window union and weighted race.
- `PrunedRace` (recommended for Go): analytically invert each row's calibrated
  phase within the seven gather families. Visit only the conservative angular
  intervals, union overlapping families, then evaluate the original complete
  weight and candidate-specific key for contenders. A conservative weight bound
  rejects candidates that cannot beat a full race heap. The final sorted IDs
  remain traversal-independent.
- `Envelope` (experimental): build two main atoms and a uniform tail per retained
  row/period interval. Sample the overlapping mixture, accept using **complete
  W / marginal H**, and remove each committed label from every containing component.
  A 64-attempt cap completes the remaining choices with an independent weighted
  race, retaining the accepted prefix. This has the ideal sequential weighted
  law, not the original finite-key distribution or seeded output.

The optimized selectors currently require Go's stored calibration constants,
either view order, dimensions no larger than 1440x2560, radius 1, and angular
sigma 0.5. Other settings produce a configuration error; use `Race` for general
profiles, radii, or angular widths. Spatial sigma retains its existing range.
Misses use the same analytic seven-family path; there is no indexed miss fallback.
The validation runner accepts `LF_SSAT_SAMPLER` with these same names.

The inverse uses an outward 1/32-subpixel pad and a 0.001 raw-period guard.
The native D3D12 calibration oracle checks all 11,059,200 addresses in both view
orders; measured maximum inverse error was 0.0009765625 subpixels. The angular
cut is at six view units (12 sigma): the compiled FP32 angular factor is zero
there. This preserves FP32-positive contributions; it does not claim preservation
of infinite real Gaussian tails, or certification of an untested shader backend.

The envelope deliberately differs from the proposed ideal-Gaussian majorant:
it evaluates the actual angular kernel at **all** addresses in each short pruned
interval (at most four for these settings). Its two largest angular atoms get
their exact family weights. The remaining tail is bounded by `9 * max(wa)`:
both spatial sums are at most three. Marginal H accumulates in the same family
order as W. This avoids relying on a guessed exp-error multiplier and retains
small tails, at the cost of additional setup. It uses 35 local component slots,
not target-by-candidate global scratch. Actual hardware register/spill counters were not available in this
environment; declared local state is not a measured spill count.

The optimized envelope stores a packed interval length, main-atom offsets,
and four-bit initial/live masks per component. Main weights and the tail bound
remain FP32. Components occupy 700 bytes; component/family totals and metadata
bring declared per-invocation state to 880 bytes (previously 1,716 with 70 slots).
It samples a family, then one of its five row components.
This visits at most 7+5 mass slots per proposal. Overlapping removals
update only affected components/families and recompute parent sums from children;
no cancellation-prone subtraction is used. Empty branches are skipped, and
first-round state is not redundantly reset after initialization.

Setup reuses the angular values already calculated for the two main atoms.
Acceptance retains separate complete W and marginal H evaluations. A combined
evaluation using stored main contributions and evaluating only the tails was
implemented and passed bitwise weight checks, but made the native one-round
render substantially slower (246 ms versus 93 ms with separate evaluations).
Unrolling and staging its lookups did not remove the regression, so that path
was removed. The performance cause within the compiled shader is unmeasured;
this is not evidence of a quantified register-spill cost.
Tail draws use live-bit rank selection, without scanning committed IDs.
This retains the intended ideal mixture/conditional sampling law. Hierarchical
FP32 summation may change seeded choices relative to the older Envelope code;
seed identity is not an Envelope guarantee.

The 35-slot layout is specific to the validated Go/radius-one settings. A five-pixel
row union contains 15 subpixel addresses, spanning 14 address units. With the
six-view angular cutoff and outward 1/32-address guards, adjacent supported
period intervals are separated by
`L * (1 - 12/66) - 2/32 = 15.0321` address units, before small shader-rounding
perturbations. They cannot both intersect that row window. The shader checks
this condition and uses the complete residual race if it unexpectedly fails,
rather than silently dropping an interval. The native layout certificate checks
all 11,059,200 addresses in both view directions, with eight shears across the
addresses, plus the existing small-panel and boundary cases.

`ssatEnvelopeFixedProposal=true` keeps the original envelope masses throughout
each round. Repeated labels are rejected before evaluating W/H; accepted labels
are not removed from the mixture. This retains the ideal sequential weighted
sampling law after conditioning on unseen labels, with the same independent
residual-race completion after 64 attempts. It changes seeded selections and
can spend many attempts redrawing high-weight labels. It is an experimental
option, requires `ssatSampler="Envelope"`, and defaults to false.

`measureReuseSuccess=true` enables envelope attempt, fallback, bound-violation,
and selected-label counters under `readLightFieldStatistics()`. They are off
during headline timings. Envelope diagnostic counters replace the temporary
guidance counters for that frame; guidance count fields are zero in this case.

Focused tests: `LightFieldSSATPruned` checks positive support and exactly ordered
IDs for 8,192 destination/configuration pairs, one/three/eight rounds,
one/six/sixteen retained neighbors, spatial sigma 0.01/0.25/1/3/32,
native/panel-edge/tiny layouts, both view orders and zero/positive/negative/miss
shear. It checks bitwise row-reused weights, upper bounds and rejection edge
cases (ties, zero keys and partially filled heaps). `LightFieldSSATEnvelope`
checks bounds over full unpruned neighborhoods, explicit discrete mass sums
before/after overlapping deletions, component/family/root masses, exact reset
restoration over three rounds, bitwise equality of stored main weights to complete
family-kernel evaluation, distinct positive choices, undersubscribed
support, and first/ordered-pair probabilities in 16,384 trials each for normal
and forced-fallback paths. Existing SSAT query and reuse-estimator tests remain
applicable. These selector checks do not re-prove the transport engine.
`LightFieldSSATEnvelopeFixed` repeats the relevant bounds, distinctness,
multi-round and probability checks with the fixed proposal, including forced
fallback. Both tests passed after the 35-slot change.

`tests/light_field/run_ssat_optimized.py` runs only the matched native Cornell
one-/three-round comparison, one fixed seed for bitwise render regression,
three timed static frames after six warmups. It verifies deployed shaders,
finite/nonblank raw HDR, pruned/reference bitwise equality, zero envelope bound
violations, and subprocess completion. It does not regenerate the 4,096-spp PT
reference or run quilt/transport benchmark suites. `SSAT_BENCH_SAMPLERS` can
restrict the samplers; `SSAT_BENCH_ROUNDS` (default `1,3`) can restrict the rounds.
`SSAT_BENCH_PHASES=static,moving` adds the matched horizontal-motion probe:
camera position and target advance by 0.00025 world-X scene units per frame.
The runner records camera poses, checks guidance refresh and captures post-motion
HDR outside timing intervals. The default remains `static`.
Per-run reports and source hashes are saved under
`build/lf-ssat-optimized/`.

For Envelope experiments, `SSAT_ENVELOPE_FIXED=1` enables the fixed proposal.
`SSAT_ENVELOPE_PHASE_PROFILE=1` adds a separate single-round diagnostic after
the ordinary frame timings. The explicit `PathTracer.profileLightFieldEnvelope()`
API times setup plus state storage, sampling plus state loading, and a combined
diagnostic kernel. It uses at most 65,536 targets per batch (67.25 MiB scratch),
and checks the split and combined selected IDs against the renderer. These
instrumented timings include state-buffer traffic and altered shader compilation;
they are not an additive breakdown of the production kernel. Normal rendering
does not allocate or dispatch this profiler.

The retained hierarchy/storage optimization was measured on the matched native
Cornell D3D12 workload (1440x2560, repurposing and temporal OFF, six neighbors,
Direct scheduling, static camera, three timed frames after six warmups):

| Reuse rounds | Frame before / after (ms) | Preselection before / after (ms) |
| --- | ---: | ---: |
| 1 | 102.64 / 94.33 | 75.81 / 66.87 |
| 3 | 291.90 / 180.87 | 239.99 / 123.61 |

Both native diagnostic captures had zero envelope-bound violations, unchanged
fallback counts (102 / 306), finite nonblank HDR, verified deployed source,
and completed child processes. `LightFieldSSATEnvelope` passed on D3D12.
Envelope remains slower than the previously measured PrunedRace (52.50 / 103.89
ms). Full measurements, rejected optimization variants, diffs and test logs are
in `build/lf-envelope-hierarchy/20260928-summary/`; this optimization did not
repeat the dense-reference image-quality campaign.

### Envelope 35-slot layout and fixed-proposal experiment (2026-09-28)

Matched single-round native Cornell measurements, with the same settings above:

| Variant | Frame (ms) | Preselection (ms) | Proposals per target | Fallback targets |
| --- | ---: | ---: | ---: | ---: |
| Previous 70-slot deletion | 94.33 | 66.87 | 6.000 | 102 |
| 35-slot deletion (retained default within Envelope) | 58.55 | 32.42 | 6.000 | 102 |
| 35-slot fixed proposal (experimental option) | 88.84 | 61.41 | 10.542 | 104,770 |

The 35-slot layout reduced measured frame time by 37.9% and preselection by
51.5%. Its captured native raw HDR is bitwise identical to the previous 70-slot
Envelope. Fixed proposals were 51.7% slower than deletion for the whole frame;
the extra proposals and residual-race fallbacks outweighed avoiding mass updates.
Fallbacks occurred at 0.947% of targets versus 0.000922% with deletion. Counters
do not separately classify duplicate and other rejected proposals, so they do
not assign all extra attempts to duplicates.

Separate diagnostic GPU timings (means of three full-panel sweeps):

| Diagnostic kernel | Deletion (ms) | Fixed (ms) |
| --- | ---: | ---: |
| Setup + state write | 42.47 | 42.39 |
| Sampling + state read | 26.91 | 121.39 |
| Combined setup/sampling diagnostic | 28.21 | 107.10 |

The split transfers a 1,036-byte state per target, including queries: about
11.46 GB written plus 11.46 GB read per full-panel sweep, using bounded batches. The
combined diagnostic also differs from production in batching and diagnostic
outputs; it is particularly intrusive for the fixed variant. Consequently these
times cannot identify the exact setup/sampling shares of the 32.42 or 61.41 ms
production kernels. They do show that the fixed-proposal penalty occurs after
setup; hardware spill costs and an additive production breakdown remain
unmeasured. Both paths had zero selected-ID mismatches and bound violations.

Only the relevant two GPU tests and one-round native comparisons were rerun;
there was no new dense-reference or quilt campaign. Deployed-source checks,
finite/nonblank HDR checks and process cleanup passed. Results, profiler caveats,
source snapshots and logs are in `build/lf-envelope-35/20260928-summary/`.

### PrunedRace row reuse and key bounds (2026-09-28)

The horizontal-parallax path evaluates its vertical kernel once per visited
row (at most five), rather than for every candidate/family. It preserves the
reference's term order and `wx * wy * wa` multiplication order. With radius one,
the horizontal kernel is bounded by its contributing term count,
`3 - abs(pixel.x - familyBase.x)`. The bound uses actual angular factors and the
same family accumulation order:

`H = sum_i(horizontalTermCount_i * wy * wa_i) >= W`.

For each round the existing RNG supplies the exact same exponential numerator
`E`. A full heap with worst retained key `K` rejects only when `E/H > K`.
Equality, NaNs and partially filled heaps fail open; ordinary key/ID tie-breaking
remains unchanged. The full weight is evaluated if any round can still use the
candidate. The angular values and numerator are then reused. Family loops are
unrolled to avoid dynamically indexed angular scratch. This is an optimization
of the original race, not a new neighbor policy or estimator.

Matched single-round native Cornell measurements (same settings as above):

| Variant | Frame (ms) | Preselection (ms) |
| --- | ---: | ---: |
| Previous PrunedRace | 52.50 | 27.02 |
| Row reuse only | 51.53 | 25.44 |
| Row reuse + bounds, unrolled (retained) | 51.34 | 25.43 |

The measured improvement is small: 2.2% for the whole frame, 5.9% for
preselection. These short runs do not demonstrate an additional speedup from
early rejection over row reuse alone. A rolled bound implementation took
52.40 ms; a one-exponential nearest-angular bound took 54.09 ms and was rejected.
The 26 ms target was not reached. Internal enumeration/scoring/heap costs were
not separately timed, so this does not establish the remaining bottleneck.

The retained native raw HDR is bitwise identical to the saved original Race
image (all 11,059,200 RGB components). `LightFieldSSATPruned` and
`LightFieldWeightedNeighborSampling` passed on D3D12. Only the single-round
native case was timed; multiple rounds were covered by the focused GPU oracle.
Evidence is in `build/lf-ssat-race-bounds/20260928-summary/`.

Image quality and performance relative to Indexed/Analytic need matched-seed
measurements; finite queries deliberately change the candidate distribution.

### Checked on 2026-09-28

Release PathTracer and FalcorTest built successfully. On D3D12, the SSAT query
oracle, weighted sampler and reuse estimator tests passed; CPU option validation
passed. The query oracle covered 384 destinations/configurations.

Two focused Cornell probes ran at 65×33 for three frames each:

| Probe | Identity tests | Reuse inverse tests | Result |
| --- | ---: | ---: | --- |
| Point, 1 round, Reconnection, temporal OFF | 6,201 | 64,033 | All transport failure counters zero |
| Gaussian, 3 rounds, Hybrid, temporal ON | 6,176 | 230,682 | All transport failure counters zero |

Both produced finite nonblank raw HDR, allocated zero neighbor-index bytes, and
passed deployed-source hash checks. The temporal probe gathered 12,870 domains.
Processes exited after capture. Evidence and the focused runner are under
`build/lf-ssat-queries/20260928T150416Z/`. No native-resolution benchmark or dense
PT quality comparison was run for this new mode.

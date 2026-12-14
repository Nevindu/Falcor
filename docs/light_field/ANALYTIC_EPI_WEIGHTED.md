# Joint spatio-angular EPI neighbor selection

`jointPoolBuilder="EPI"` implements the supplied proposal as a **joint
spatio-angular selector** in Falcor 9, alongside SSAT. EPI proximity couples a
source's spatial position to its continuous camera coordinate. There is one
joint candidate pool and one budget, with no separate legacy spatial stage.

The earlier angular-only/combined integration was incorrect for the user's
intended algorithm and has been replaced. The supplied proposal/reference files
remain unchanged; the user's clarification takes precedence over their angular
integration wording. Other selectors retain their existing settings.

## Configuration

Load `scripts/AreaReSTIRLFEPI.py`, or set:

```python
"lightFieldOptions": {
    "representation": "DirectInterlaced",
    "calibrationProfile": "light_field/looking_glass_go.json",
    "filter": "Gaussian",
    "repurposing": False,                 # Trace one initial primary ray per target.
    "neighbors": "JointSpatioAngular",
    "jointPoolBuilder": "EPI",
    "jointNeighborSelection": "Weighted",
    "epiNeighbors": 6,                    # One joint budget per round, 0..8.
    "spatialNeighbors": 0,                # Ignored by EPI; no separate quota.
    "angularNeighbors": 0,                # Ignored by EPI; no separate quota.
    "angularRadius": 4,                   # Allowed distance in camera bins.
    "epiSourceViewBudget": 8,             # Includes the owning view bin.
    "epiRowRadius": 1,                    # Up to three rows per bin.
    "epiSigmaX": 1.0,
    "epiSigmaY": 1.0,
    "epiScoreMode": "Gaussian",           # Uniform is a selection diagnostic.
    "epiDistanceCutoff": 0.0,             # Zero disables normalized-distance cutoff.
    "epiLookup": "Arithmetic",           # Indexed remains an equivalence oracle.
    "epiGuidance": "Auto",               # PrimaryHit with repurposing OFF.
    "epiSharedCandidates": True,          # Visit geometry once for all round races.
    "epiGuided": True,
    "angularRefill": False,
    "rounds": 3,
}
```

The UI exposes **LF joint EPI selection** for compatible settings.
`AngularOnly`, `CombinedSpatioAngular`, and ranked selection are rejected with
this builder. The obsolete `angularNeighborSelection` property is removed.
`epiNeighbors=0` disables neighbor reuse even with nonzero legacy counts.
`epiSourceViewBudget=1` queries only the owning bin, which can still supply
other spatial neighbors. There is no fixed same-view/cross-view quota.

The preset runs **three reuse rounds**. EPI uses the existing interlaced range
of 1–8 rounds, exposed by the UI's **Reuse rounds** control. Each round selects
up to `epiNeighbors` distinct groups with its own seed; the same group can appear
again in a later round. Repurposing on/off and per-physical-target guidance are
supported. The proposal's optional with-replacement and shared-group-cache
variants are not implemented.

## Candidate construction and joint score

With repurposing OFF, `epiGuidance="Auto"` captures the first initial primary
intersection already traced by the LF path tracer. It writes the actual filtered
stripe/row/view coordinate and depth-derived EPI shear before RIS chooses a path
winner. There is no additional guidance ray query. Misses write the infinite-depth
shear, and boundary clamping matches the actual camera ray. Every target's guide
is refreshed each frame and remains immutable throughout all reuse rounds.

With repurposing ON, only group anchors are traced initially, so Auto retains the
deterministic nominal-ray guide. `PrimaryHit` explicitly requires repurposing OFF;
`Nominal` explicitly requests the old guidance policy for diagnostics. Nominal
geometry can use the existing geometry cache. A regular camera V-buffer is not
substituted for an LF ray's intersection. Physical stripe centers are
`((s+0.5)/3, y+0.5)`. Raw phase bins and reversed camera ordering have explicit adapters.

Query the owning view bin first, then alternating lower/higher bins within
`angularRadius`, without wrapping, up to `epiSourceViewBudget`. Each row near
the predicted EPI location contributes its predecessor/successor physical stripe
in that bin. Rescore each address at its **actual continuous camera coordinate**,
rather than the bin center used for lookup:

```text
dx = sourceX - (targetX + shear * (sourceView - targetView))
dy = sourceY - targetY
logScore = -0.5 * ((dx / epiSigmaX)^2 + (dy / epiSigmaY)^2)
```

Spatial and angular displacement are evaluated together. Sigma is in logical-panel
pixels, independent of the measurement filter. The view radius bounds the angular
domain; this score does not add SSAT's separate angular kernel. Uniform mode uses
equal scores after geometric eligibility and any cutoff.

Map addresses to groups and exclude only the target's own group. A group's score
is the maximum discovered address score. One log-space exponential race selects
up to M distinct groups from the entire pool. There is no preliminary spatial
draw. Retained IDs are sorted for deterministic reuse ordering.

The stateless hash has a separate selector domain and is keyed by seed, target
and group ID. Duplicate discoveries improve the same group's key; ties, eviction
and re-entry are deterministic. A fixed seed means fixed keys. With repurposing
OFF, each address belongs to one row/bin and each bracket removes coincident
endpoints, so candidates have unique singleton group IDs. This case uses a
fixed-capacity max-heap: reject against the worst retained key in O(1), or update
the heap in O(log M), with no duplicate scan. Repurposed ownership retains the
O(C*M) maximum-score group logic. Both paths retain identical race keys and the
final sorted-ID order. Here `C <= 2*viewBudget*(2*rowRadius+1)`.
The preset queries at most 48 addresses. This bounded discovered pool is not
the global nearest set along the continuous EPI.

## Lookup and resources

The supplied decimal integer oracle differs from the production FP32 mapping at
5,602 of 11,059,200 native addresses (earlier exhaustive enumeration). Stripe
2081, row 0 is decimal bin 32 but production bin 33. The implementation uses the
production rounded phase mapping. For each row/bin, arithmetic lookup inverts
the phase interval `pitch*(period + [bin,bin+1]/views) - rowOffset`, rounds its
endpoints to physical stripes, and checks only the nearest integer endpoint and
its adjacent correction using the authoritative forward calibration. It steps
through grating periods until the predecessor/successor is found; it does not
scan pixel windows, gather a pixel neighborhood, or binary-search an address list.
Original out-of-panel predictions remain authoritative; view bins never wrap.

A CPU pass when the layout is built certifies an outward rounding guard and the
maximum gap between occupied periods for this finite layout. Unsupported
precision ranges or gaps above 64 periods fail explicitly. This setup scan is
not repeated per frame and uploads two scalar bounds and an FP64 reciprocal of
the calibrated pitch. Candidate validation multiplies by this reciprocal and
rounds once to FP32, avoiding repeated software FP64 division while preserving
the forward map's separate rounded additions. The CPU certificate also checks
reciprocal quotient parity at every physical stripe. Native GPU tests
compare the result with the old row index at every address and both adjacent
fractional predictions, on both backends and view orders. Tiny layouts also test
empty bins and out-of-panel queries. Ray generation and calibration are unchanged.

The default allocates no EPI row index; `epiLookup="Indexed"` retains the old
44,912,644-byte native index as a diagnostic oracle. Primary guidance is 16 bytes
per physical target. The shared selector enumerates candidates and computes their
scores once, feeds independent exponential races for all rounds, then stores
only selected IDs in a round-major bank. For native Go, three rounds and six
neighbors this bank is 796,262,400 bytes and the primary guide is 176,947,200 bytes.
Candidate geometry is not materialized as a full global candidate list.
`epiSharedCandidates=False` retains per-round reconstruction for equivalence tests.

## Frozen sources and estimator

The shared preselection pass calls `LFNeighborhood.buildEPIPools()` once per
target after initial tracing and before neighbor reuse. Each round reads its
own sorted selected-ID list. It uses geometry and independent race keys, with no
selected path-reservoir input. Capturing the first primary measurement avoids
conditioning guidance on the RIS winner, but it does make guidance depend on an
initial sample. The former independent nominal-guide argument is therefore not
a proof for this mode; equivalence tests establish the implementation, not
unbiasedness of the complete adaptive estimator. Nominal mode remains available
for controlled comparisons.

In round 1, `selectNeighbors()` resolves groups through `gAnchors[group]` and
freezes canonical identities in `gCandidates`. Sources come from the immutable
shared-RGB canonical bank `mpLFFresh`; the central input may include temporal
history. Categorical correction remains `1/(groupSize*anchorProbability)`,
including reverse compensation.

Rounds 2 and 3 read physical-target reservoirs from the preceding round's output.
For repurposed groups, the existing reuse code chooses a uniform member of each
selected group, giving categorical correction one, and evaluates its source
target using that member's channel. Singleton groups simply use their target ID.
EPI representatives remain geometry lookup hints in every round; they do not
replace canonical anchors or the later uniform member draw.

The host binds an immutable input bank and a separate output bank, processes all
batches, then swaps banks for the next round. Geometry-based EPI scores stay the
same within a static frame; race keys use `frameSeed + 0x9e3779b9 * roundIndex`.
There is no additional fresh tracing per round, no in-place update of source
reservoirs, and no reuse of the fresh canonical bank in later rounds. This uses
the existing recursive LF reuse estimator and its existing correlation behavior.

Gather counts committed valid identities. Empty reservoirs or failed shifts do
not remove identities from forward/reverse pairwise terms or outer `count+1`
normalization. EPI scores and inverses never enter the target function, filter,
Jacobian, path weights, confidence or MIS. Empty geometric pools import zero
neighbors without a fallback spatial draw.

## Comparison with existing selectors

| Selector | Candidate construction | Selection |
| --- | --- | --- |
| Legacy combined S+A | Separate same-bin spatial and projected other-bin searches | Separate budgets; one angular source per chosen view |
| Joint Indexed/Analytic, RankedPool | Spatial/angular ellipsoid over groups | Top 25 scores, then uniform subset; Analytic accelerates the same support |
| Joint Indexed/Analytic, Weighted | Same joint ellipsoid support | Distinct exponential races using complete-group scores |
| SSAT Race/PrunedRace/Envelope | 63-query stencil and local physical-pixel gathers | One joint draw using summed query kernels; singleton grouping only |
| Joint EPI | Bounded row/bin brackets near the EPI, including owning bin | One joint draw using maximum discovered score per group; repurposing on/off |
| RandomScreenDisk | Physical-subpixel disk, optionally guided | Distinct disk samples; no view projection or EPI bracket lookup |

EPI and SSAT both select jointly. Their candidate domains and score aggregation
differ. EPI also differs from the existing `Analytic`+`Weighted` selector.
Fewer enumerated candidates alone do not establish a speedup or quality advantage.

## Validation

### Prepared EPI sigma ablation (not run)

The machine-readable design is
`tests/light_field/epi_sigma_ablation_plan.json`. This is a protocol, not an
execution script; preparing it does not launch, schedule or authorize rendering.

Sweep the Cartesian product `epiSigmaX x epiSigmaY`, with each axis taking
`0.25, 0.5, 1, 2, 4` logical-panel pixels. This gives 25 Gaussian configurations,
including the current `1/1` baseline. Add one `epiScoreMode="Uniform"` control
to test the benefit of Gaussian weighting over the same candidate pool.

Hold native Cornell at 1440x2560, one RIS tree, three independent reuse rounds,
six selected neighbours, eight queried bins, three rows, angular radius four,
and disabled normalized-distance cutoff. Keep the Gaussian measurement filter,
calibration, camera, primary-hit guidance and transport settings unchanged.
Repurposing and temporal reuse remain off. Use the production singleton heap;
occupied-period skipping remains disabled. The sigma sweep changes ranking
weights while candidate generation and its maximum of 48 addresses stay fixed.
Neither axis is a separate angular-distance Gaussian.

Use eight paired seeds and the existing audited 4096-spp reference, without
accumulation, denoising, tone mapping or masking. Compute RMSE, per-subpixel
relative RMSE and MAPE with the frozen denominator `reference + epsilon`, where
`epsilon=0.008456253378533818`. Retain per-seed values, means, standard errors
and paired differences versus `1/1`. Compare horizontal-only and vertical-only
slices, the equal-sigma diagonal, and interactions across the full grid.

Measure each configuration in three fresh processes: 24 warmup frames followed
by 16 unprofiled `renderFrame()+Device.wait` measurements. Use a fixed shuffled
order and rotate it by 9 and 18 positions for the later cycles. The headline
time is the median of the three process medians. Profile initial tracing,
preselection, source-ID resolution, reuse shifts and gather separately, with
all captures and neighbor diagnostics disabled during timing. The copied
profiling worker must explicitly clear `neighborDiagnosticSamples`; the current
worker's profiling options otherwise inherit it from quality captures.

For each error measure `E`, report both `t * mean(E_i^2)` and the historically
used `t * mean(E_i)^2`, with `t` in milliseconds and MAPE expressed as a ratio.
The predeclared primary efficiency metric is `t * mean(relRMSE_i^2)`; present
RMSE and MAPE tradeoffs as well. These are fixed-workload efficiency proxies,
not an equal-time rendering comparison, and the MAPE product is heuristic.

Capture sampled selected IDs and primary guides during quality runs to explain
error changes: same-view frequency, angular separation, vertical displacement,
EPI residual, baseline overlap and distinct neighbours across rounds. Require
paired primary guides to match. Larger sigmas do not expand spatial or angular
coverage in this design. They can still change heap replacement work and the
cost of shifting selected paths, which is why stage timing is included.

The planned budget is 26 configurations, 208 quality captures, 78 fresh timing
processes and 1,248 measured frames, plus one seeded PT reference-audit process.
Quality captures and separate profiling occur within the timing processes,
outside their unprofiled timing windows. Require the `1/1` baseline to reproduce
the saved production-heap images and selected IDs before the rest of the sweep.
Freeze provenance at execution and stop on reference or configuration mismatch.
There is no automatic range extension or follow-up experiment. Eight-seed
ranking is exploratory; report paired uncertainty and error/time Pareto plots
rather than claiming a universal optimum.

### Existing validation

Build `PathTracer` and `FalcorTest`, then run:

```text
FalcorTest.exe --test-case LightFieldEPI --xml-report build/lf-epi-three-round-unit.xml
python tests/light_field/run_epi_validation.py --output build/lf-validation/<fresh-name>
python tests/light_field/run_epi_round_validation.py --output build/lf-validation/<fresh-round-test-name>
```

The corrected implementation passes nine focused tests: options, arithmetic lookup,
projection, weighted reservoir, and integrated selection on D3D12 and Vulkan.
The production router is compared with exhaustive forward-map lookup, covering
reversed views, positive/zero/negative shear, Gaussian/uniform scores, cutoff,
M=0/1/4/8, ownership exclusion, same-view-only support and legacy spatial/angular
counts of both 0 and 8, for all three round seeds. It asserts nonempty same-view selection when eligible.
Native mapping, duplicate-group races and sampling-rate tests also pass. These
tests do not alone establish unbiasedness of the complete renderer.

`run_epi_arithmetic_validation.py` compares captured round IDs and raw HDR
bitwise between Arithmetic/Indexed and shared/per-round construction under the
same guidance policy. It covers 1/3/8 rounds, Direct/Compact/Fused schedules,
repurposing, temporal motion, multiple fresh trees, and empty support. Primary
guidance buffers are checked for finite values and varying depth, and primary
mode must not build the nominal guidance cache.

The weighted-reservoir GPU test also compares the singleton heap with the
independent linear selector for capacities 0..8, empty/short/full streams,
forward/reverse traversal and nonfinite scores, and checks heap ordering.

`experiment_epi_occupied_periods.py` builds a separate runtime, plugin and lookup
test executable to test static occupied-period bitsets after the heap change.
Its CPU layout pass marks each guarded inverse interval containing an
authoritative same-bin stripe. GPU bit scans skip empty intervals, retaining the
original search limit and rounded endpoint validation. The experiment compares
original linear selection, the production heap and heap-plus-skipping with
eight bins, three rows, six neighbours and three rounds. It checks native HDR
and sampled IDs bitwise, and rotates three fresh timing processes per variant.
`summarize_epi_occupied_periods.py` reports timings and unchanged-reference
time-error products. Occupied-period skipping is **not enabled in production**;
the default arithmetic lookup still allocates no row/period index.

The render runner compares seven selectors at equal maximum source count using
independent raw HDR frames and a matched measurement reference. It probes temporal
camera motion with unequal canonical-anchor weights, Compact/Fused scheduling,
empty pools, zero joint budget despite nonzero legacy counts, and same-view-only
selection. Properties, source/binary hashes and synchronized timings after warmup
are recorded. Small Cornell results are integration evidence; native, multi-scene,
equal-time measurements are needed for general performance claims.

The old `epi-comparison-20261010-v2` report describes the superseded angular-plus-
spatial integration. Its EPI results must not be attributed to the corrected
joint selector. The supplied Python reference validation was previously run
unchanged and recorded in `build/lf-epi-pseudocode-checks.json`.

An existing `LightFieldJointNeighborDraw` D3D12 shader-link failure was previously
reproduced without EPI changes; Vulkan passed. That baseline issue remains
unresolved. The full pre-existing LF suite has not been rerun.

## Historical nominal-guide joint-selector comparison

The one-round D3D12 run in `build/lf-validation/epi-joint-20261010` uses 128x64 Gaussian
measurements, repurposing/temporal OFF, six maximum imported sources, eight
independent raw frames per mode, and an independent 256-spp PT reference.
EPI uses `epiNeighbors=6` with both legacy counts set to zero. Timings are
synchronized wall frame times after three warmup frames, not isolated selector
GPU timings or native-resolution forecasts.

| Mode | Mean raw RMSE +/- standard error | Median frame ms |
| --- | ---: | ---: |
| legacy-combined | 0.7593 +/- 0.0493 | 1.161 |
| epi-uniform | 0.9051 +/- 0.0651 | 0.601 |
| epi-gaussian | 0.6969 +/- 0.0361 | 0.625 |
| joint-ranked | 0.8500 +/- 0.0482 | 0.508 |
| joint-weighted | 0.7967 +/- 0.0430 | 0.544 |
| ssat-race | 0.7329 +/- 0.0487 | 0.879 |
| random-disk | 0.8706 +/- 0.0688 | 0.528 |

The Gaussian EPI mean RMSE is lowest in this small run, but uncertainty overlaps
SSAT and other modes. Cached joint selection has lower frame time. This does
not establish a general quality winner, an equal-time advantage, or absence of
bias. The earlier combined-integration EPI measurements are superseded.

Evidence: [corrected comparison report](../../build/lf-validation/epi-joint-20261010/report.json),
[unit-test report](../../build/lf-epi-joint-unit.xml).

All six D3D12 integration probes passed with finite, nonnegative, nonblank raw HDR
and zero transport-validation failures: moving-camera temporal reuse with
repurposing and anchor weights [1,3,7]; joint Compact; joint Fused with uniform
scores; empty joint pool; zero joint budget with both legacy counts set to eight;
and owning-view-only selection. Empty-pool and zero-budget probes record zero
forward/reverse neighbor shifts. All launched render/test processes exited.

## Historical per-round reconstruction validation

The three-round extension removes EPI's validation/UI restriction and uses the
existing LF round scheduler and source resolution. The EPI preset now sets
`rounds=3`; the per-round joint budget remains six. Nine focused unit tests pass
on CPU/D3D12/Vulkan as applicable, with the selector oracle checked under all
three round seeds.

Eight D3D12 render cases at 96x48 pass, including one-round/three-round singleton
comparison, three schedules with repurposing and anchor weights [1,3,7], moving
camera with temporal reuse, empty EPI pools, and zero joint budget. Each active
three-round case executes nine reuse dispatches in this single-batch fixture.
Fresh tracing remains one path per group per frame. All raw HDR images are
finite, nonnegative and nonblank, with zero transport-validation failures.

Captured round-one selections are identical for configured rounds=1 and rounds=3.
Among the sampled targets, 51 change selected IDs between rounds 1/2 and 55
between rounds 2/3. The additional rounds change rendered output. Compact and
Fused match Direct exactly in this fixture. Three empty rounds match the
zero-neighbor central estimate exactly; both record zero neighbor shifts.
These are scheduling regressions, not a three-round quality or bias benchmark.

Evidence: [three-round unit tests](../../build/lf-epi-three-round-unit.xml),
[three-round render report](../../build/lf-validation/epi-three-rounds-20261010/report.json).

## Arithmetic/shared construction with primary guidance (2026-10-11)

The current preset enables Arithmetic, Auto guidance, shared candidates,
repurposing OFF, three rounds and six selected neighbors per round. Fifteen
D3D12 integration cases checked same-guide image/ID equivalence, schedules,
1/3/8 rounds, repurposed nominal guidance, multiple fresh trees, camera motion,
and empty support. All nine focused CPU/D3D12/Vulkan unit tests pass, including
native exact phase/bracket parity. Primary mode allocates no row index or
nominal geometry cache. Separate round races remain independent.
The retained build also passes a Vulkan primary-guided render with finite HDR,
valid captured geometry, distinct round selections, zero transport failures,
and matching source/deployed shader hashes. All 75 renderer source files match
the retained native benchmark snapshot byte-for-byte. PrunedRace's eight HDR
captures also match the previous benchmark bitwise.

Native Cornell results on RTX PRO 6000 Blackwell, 1440x2560, one initial RIS
tree, three rounds, six neighbors, temporal/repurposing OFF, matched 18-mm
reversed-view calibration, eight seeds and the audited 4096-spp PT reference:

| Selector | Frame ms | RMSE | relRMSE | MAPE |
| --- | ---: | ---: | ---: | ---: |
| Previous indexed/per-round EPI, nominal guide | 109.507 | 0.581571 | 0.400277 | 0.208962 |
| Arithmetic/shared EPI, initial primary guide | 95.414 | 0.663079 | 0.368963 | 0.181534 |
| SSAT PrunedRace, current matched rerun | 92.321 | 0.577508 | 0.369937 | 0.191467 |

Frame time is the median of three process medians, each with 24 warmup and 16
measured frames. EPI is 12.9% faster than the previous implementation and 3.4%
slower than PrunedRace. Primary guidance changes the selection distribution:
MAPE improves, while absolute RMSE worsens. Arithmetic and shared construction
alone preserve selections under the same guidance policy. The reciprocal
optimization preserves all eight native HDR images bitwise.

Stage profiling places the retained preselection at 42.191 ms, down from
76.893 ms in the first arithmetic version that repeated high-precision division.
The per-round selected-ID resolution takes 2.430 ms in total. Candidate/race
computation is still substantial even without pixel gathers or binary searches.
The profile is diagnostic; the headline timings above use profiling disabled.

| Selector | ms x RMSE^2 | ms x relRMSE^2 | ms x MAPE^2 |
| --- | ---: | ---: | ---: |
| Arithmetic/shared EPI, initial primary guide | 41.951220 | 12.989087 | 3.144327 |
| SSAT PrunedRace | 30.790617 | 12.634526 | 3.384461 |

These use time times the squared mean per-seed metric, with ratio-valued MAPE.
They are efficiency proxies, not rendered equal-time comparisons; MAPE's
product is heuristic. Relative metrics use `R + 0.008456253378533818`.
The reference is unchanged and finite-reference noise is not subtracted.

Full settings, effective properties, source snapshots, raw images, per-seed
scores, time-error variants, timing samples and provenance are retained in
`D:/Falcor9-Benchmarks/epi_arithmetic_primary/20261011-implementation/native-final/`.
The parent directory retains validation reports and profiling evidence.

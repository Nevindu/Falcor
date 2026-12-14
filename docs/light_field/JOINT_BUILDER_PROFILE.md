# Analytic joint-pool builder diagnostics — 2026-09-27

This investigation measures native 1440x2560 interlaced Cornell with random-anchor
ShiftedWarp repurposing ON, equal anchor weights, Reconnection, Direct scheduling,
J6 over three rounds, temporal OFF, and horizontal camera motion of 0.00025 world
units each frame. This reproduces the previously reported roughly 2.09-second
candidate-cache construction. All timings below refer to the GPU candidate-search
scope, not startup, steady-state cached rendering, or the complete frame.

## Method and interpretation

`tests/light_field/profile_joint_builder.py` temporarily replaces only the deployed
LFNeighbors and LFReuse shaders, records their contents and provenance, then restores
their exact original bytes in `finally`. Production source and the old reference
checkout are unchanged. Each case has an initial frame, two warmups, three measured
frames and one profiler-drain frame. Continuous rebuilds avoid the sparse GPU-event
timestamp issue seen in the earlier single-rebuild probe.

Prefix probes keep progressively more of the analytic builder. A stored checksum
makes each retained computation observable; empty pools make these diagnostic
programs unsuitable for image/correctness comparisons. The indexed fallback stays
enabled in prefix probes. The separate fallback-only and no-fallback probes isolate
the two execution branches.

These are ablations, not hardware timestamps around individual shader statements.
Removing ranking also removes its retained-group duplicate suppression, and each
variant can change compiler scheduling, register pressure and divergence. Therefore
prefix differences must not be presented as an exact additive partition of the
production kernel's time. The no-dedup full-ranking probe helps assess this coupling.

The counter probe runs the full original analytic selection algorithm, stores its
counts in a diagnostic cache, and aggregates them during first-round selection.
This is necessary because production clears the statistics buffer after building
the cache. Fallback counts/reasons cover every target. Operation counts sample
target IDs divisible by 1024 (10,800 targets); extrapolations are estimates from
that systematic sample, not exact population totals. Counter-run timings are not
used as production timings.

The first counter attempt wrote directly to statistics during cache construction;
those values were cleared and are invalid. Its zero counters are not evidence of
zero fallback activity. Only the corrected counter run is used below.

No renderer changes were accepted in this profiling task, so no broad rendering,
quilt, transport or convergence suite was run.

## Results

The main finding is that **12.902% of targets fall back to indexed search, and
that branch dominates this nominally analytic workload**. The equation solver
itself is inexpensive compared with address processing and pool maintenance.

| Candidate-search probe | GPU ms |
| --- | ---: |
| Full production builder | 2115.228 |
| Indexed fallback domains only | 1594.225 |
| Full analytic branch, fallback domains emit empty pools | 483.592 |
| Full builder without the pre-score retained-group scan | 1932.124 |

The isolated branches total 2077.817 ms, close to but not identical to the full
2115.228 ms. Separate compilations, divergence and scheduling prevent an exact
additive interpretation. Omitting fallbacks is a diagnostic, not a valid rendering
optimization: those targets still require a correct candidate pool.

With fallback work disabled in every following probe:

| Cumulative analytic work retained | GPU ms |
| --- | ---: |
| Row/period traversal and analytic interval equations | 5.913 |
| Plus address enumeration, group lookup and coarse eligibility | 42.456 |
| Plus precise calibrated member coordinates and support tests | 194.017 |
| Plus indexed-eligibility compatibility check | 190.841 |
| Plus full member-aware group scoring | 287.454 |
| Full ranked pool, including retained-group duplicate suppression | 483.592 |

Thus address/group processing adds about 37 ms in these prefixes; calibrated
member support adds about 152 ms; group scoring adds about 97 ms; and enabling
the full ranked-pool logic adds about 196 ms net. The compatibility check's small
negative difference is compiler/measurement variation, not negative work. Ranking
also changes how often support/scoring runs through its retained-group fast reject,
so its difference is not a standalone sorting timer. Group scoring itself includes
additional calibration, support evaluation, exponential weights and member loads.

The full builder without the pre-score duplicate scan was about 183 ms faster
(8.7%). `insert()` still performs its own duplicate rejection in that probe. This
is a promising focused follow-up, not an accepted optimization or an image-equivalence
claim from this task.

### Timing qualification

The table consistently uses the **final two GPU records of each three-record
capture**, retaining all raw samples in the evidence. The first fast interval
record was 56.476 ms despite complete measured frames taking only 25–26 ms;
the following records were 6.568 and 5.258 ms. The first address record was also
elevated (56.078 versus 42.490 and 42.422 ms). These early delayed records were
contaminated by warmup. This fixed final-two policy is used across all probes,
including the baseline, rather than selectively selecting each case's fastest
record. The tiny sample count supports diagnosis, not a rigorous benchmark claim.

The archived run scripts actually execute two warmups and three measured frames;
their inherited configuration metadata incorrectly says four/eight. Frame logs,
scripts and profiler records establish the actual counts. The maintained driver
now sets explicit matching metadata and uses six warmups to avoid this issue on
future runs. That driver-only warmup adjustment was not used for the recorded data.

## Fallback and workload counts

The corrected probe records **1,426,849 fallback targets out of 11,059,200**.
All hit the arithmetic guard; none hit the representation/radius/extreme-shear
guard or the degenerate-quadratic guard. For this calibration, evaluating the
guard formula gives approximately:

```text
rawError = 0.000568332
gamma = 1.019140 + 0.00940895 * abs(horizontalShear)
gamma > 1.25 when abs(horizontalShear) > 24.536 pixels/view
```

`rawError` is below its 0.01 limit. The conservative gamma limit therefore triggers
at much smaller shear than the separate 4096 limit. Improving coverage requires
tighter validated bounds or a cheaper correct fallback, not simply deleting the
safety condition.

Counts below are for the analytic branch only, sampled at 10,800 panel targets,
including zero analytic work for sampled fallback targets:

| Operation | Sample count | Estimated full-panel count (sample × 1024) |
| --- | ---: | ---: |
| Rows visited | 200,085 | 204,887,040 |
| Periods visited | 2,112,679 | 2,163,383,296 |
| Candidate addresses visited | 7,173,929 | 7,346,103,296 |
| Exact member support tests | 3,517,673 | 3,602,097,152 |
| Group compatibility checks | 251,942 | 257,988,608 |
| Complete-group score evaluations | 251,942 | 257,988,608 |
| Members evaluated inside group scoring | 702,486 | 719,345,664 |

Address counts include conservative interval overlap and revisits; they are not
unique neighbors. Only about 7.2% of sampled member support tests advance to group
scoring. In this sample the subsequent compatibility check rejects none. Neither
fact permits removing general support/compatibility rules without validation.

## Evidence and next priorities

- Initial full/prefix/no-dedup probes: `build/lf-joint-builder-profile/20260927T204259Z/`.
- Corrected counters and isolated branches: `build/lf-joint-builder-profile/20260927T204831Z/`.
- Analytic-only prefixes: `build/lf-joint-builder-profile/20260927T205056Z/`.
- Consolidated timings: `build/lf-joint-builder-profile/joint-builder-summary.json`.
- Exact fallback counts and sampled work: second run's `counts/decoded-counts.json`.

All three completed runs restored deployed shaders byte-for-byte. Final source-to-
deployment checks passed and no Mogwai/FalcorTest processes remained. An intermediate
counter-run setup assertion failed before launching a renderer; it also restored
the deployment and contributes no measurements.

The first optimization priority is the costly indexed fallback under moderate
shear. Next are excessive conservative address enumeration/calibration work and
the duplicate scans/ranked-pool maintenance. Solving the ellipse equations is not
the main target. The production renderer remains unchanged by this investigation.

The follow-up [edge-case investigation](JOINT_FALLBACK_EDGE_CASES.md) identifies
every native Cornell fallback as a nominal primary miss and reports 11,212 exact
pool comparisons with the gamma cutoff bypassed in a diagnostic copy.

# EPIDirect: joint spatio-angular neighbour generation

**Implementation and experiment report — 17 October 2026**

This report consolidates the point-sampled EPIDirect algorithm, its initial
validation, the investigation of unfilled neighbour slots, and the occupied-period
and calculation-hoisting optimisations completed so far. It describes the current
implementation and distinguishes measured GPU results from CPU-only experiments.
The report was assembled from existing code and recorded measurements; no new
rendering was performed to prepare it.

## 1. Findings

EPIDirect generates joint spatio-angular proposals by analytically intersecting a
depth-guided EPI band with the calibrated subpixel lattice. Runtime selection does
not enumerate a pixel neighbourhood, construct a candidate pool, or rank all
eligible addresses. It uses bounded rejection sampling: six requested neighbours
and four attempts per slot permit at most 24 proposals per target per round.

The main findings are:

- **The original implementation underfilled despite sufficient geometric support.**
  It selected 3.93 of six neighbours on average. In the sampled native targets,
  99.85% had at least six eligible addresses. Continuous inverse intervals often
  contained no eligible integer subpixel centre.
- **Hoisting alone is an image-preserving speed optimisation.** Selection fell
  from 10.65 to 9.48 ms, an 11.07% reduction. Total frame time fell from 68.32 to
  67.74 ms, or 0.84%. Images, full reservoir/emission hashes and sampled neighbour
  IDs match the original implementation bitwise in the tested cases.
- **Occupied-period sampling improves proposal efficiency and measured quality.**
  With the same geometric coverage, guards and retry budget, average fill rose
  from 3.93 to 4.25, while attempts fell from 17.69 to 15.54 per target-round.
  The combined implementation takes 11.56 ms for selection and 70.57 ms per frame.
  Relative to original EPIDirect, squared time-error metrics improve by 4.6–6.6%.
- **Existing uniform EPI remains better in error per unit time for these presets.**
  It takes 71.56 ms per frame, fills all six slots, and has lower RMSE, relRMSE
  and MAPE. Its coverage differs from EPIDirect, so this comparison does not
  isolate the quality of individual neighbours.

These are native Cornell results with two unique quality seeds. This EPIDirect
experiment sequence has not run a matched-PT comparison or established a
convergence advantage. EPIDirect remains opt-in; it has not replaced EPI or SSAT.

## 2. Design and relationship to the other selectors

The goal is to select useful neighbours around a target's EPI line with little
proposal-generation work. Spatial displacement and view displacement are coupled
by the primary-hit depth. The result is **one joint neighbour list**, not an
angular-only list followed by a separate spatial list.

| Method in this codebase | Runtime candidate construction | Selection |
|---|---|---|
| SSAT PrunedRace | Generate depth-guided query centres; analytically remove zero-weight support, then gather/enumerate surviving addresses | Apply the configured geometry score and race selection |
| Existing arithmetic EPI | Find addresses bracketing EPI predictions in selected view bins and rows; occupied-period lookup avoids empty searches | Select from a finite pool; candidate geometry can be shared across round-specific selections |
| EPIDirect | Draw a row and lens period, intersect calibrated view and EPI-residual intervals, then draw an integer stripe | Bounded proposals with exact acceptance, self/duplicate rejection and per-round randomisation |

For the EPI control used here, the eight-bin/three-row construction can propose
at most `8 × 3 × 2 = 48` addresses before validity and duplicate handling.
EPIDirect has no equivalent fixed 48-address pool: its support is the set of
physical addresses satisfying its geometric band, and each requested slot makes
at most four proposal attempts.

The user's original lens-plane pseudocode motivated direct inversion, but the
implemented version uses Falcor LF's existing calibration and primary-hit shear.
It does not introduce a second physical viewing-distance convention. In
particular, the convergence-plane distance is already accounted for by the
renderer when deriving the EPI shear. The original angular/spatial quota split,
world-position/normal acceptance gate, and blue-noise lookup are not part of this
first implementation. Random numbers currently come from deterministic integer
hashes, with angular stratification.

The existing shift mapping, Jacobian, reverse-target evaluation and reservoir
merge estimator are retained. Proposal selection reads geometry and calibration,
not source reservoir weights, sampled radiance, visibility or shift success.
An EPI-eligible neighbour is a proposal for reuse; eligibility does not guarantee
that its path can be shifted successfully.

Background: [existing EPI](ANALYTIC_EPI_WEIGHTED.md) and
[SSAT query construction](SSAT_QUERY_NEIGHBORS.md). No fresh PrunedRace timing
comparison was performed in this EPIDirect screen.

## 3. Coordinates and eligible neighbours

### 3.1 Calibration

Let `W` be logical panel width, `k` a horizontal physical-subpixel stripe index
in `[0, 3W-1]`, and `y` a panel row. The implementation uses the following
calibration quantities:

| Symbol | Meaning | Measured native configuration |
|---|---|---:|
| `P` | Lens period in horizontal stripe units (`lineCount`) | 18.449 |
| `N` | Number of calibrated view bins | 66 |
| `tau` | Row slant (`tanTilt`) | 0.150359 |
| `o` | Calibration offset | 5.4876 |
| `s` | View-order sign: +1 normally, -1 for reversed views | -1 |
| `W × height` | Logical panel resolution | 1440 × 2560 |

Here `P` is a calibrated stripe period, not the physical lens pitch in millimetres
from the original pseudocode. With row offset `b_y = 3*y*tau - o`, the ideal
within-period relation is:

```text
m      = floor((k + b_y) / P)
v(k,y) = s*N*((k + b_y)/P - m - 1/2)
```

The actual forward calibration deliberately rounds intermediate operations to
FP32. Inversion uses the affine relation with conservative bounds, then verifies
the result using the authoritative rounded forward map. Algebraically equivalent
reassociation is not assumed to give identical boundary decisions.

### 3.2 Primary guide and joint support

Each target stores a guide:

```text
guide = (k0, y0, v0, H)
```

`H` is horizontal EPI shear in **logical panel pixels per continuous view unit**.
The guide comes from the initial primary sample and hit, before RIS chooses its
winning path. It is refreshed each frame and reused throughout that frame's
reuse rounds. There is no extra guide-ray query in EPIDirect. Misses use the
existing infinite-depth guidance policy.

A candidate address `(k,y)` must satisfy:

```text
abs(v(k,y) - v0)                         <= V
abs(y - floor(y0 + 0.5))                 <= Ry
abs((k - k0)/3 - H*(v(k,y) - v0))         <= R
```

`V` is view radius, `Ry` row radius, and `R` horizontal EPI-residual radius in
logical pixels. Panel boundaries additionally clip the support. The default
values are `V=4`, `Ry=1`, `R=8`; the three rows are the centre row and its two
immediate neighbours when inside the panel.

The residual condition follows the EPI line while permitting displacement around
it. The three conditions jointly constrain angular and spatial separation.
There is no Gaussian preference for smaller residuals in EPIDirect.

The guide is consumed with its saved FP32 coordinates, including the renderer's
image-coordinate round trip. The selector does not replace these values with
idealised integer coordinates.

### 3.3 Three different meanings of bins and strata

- **66 calibration bins** describe the raw unit-view intervals used by the static
  occupancy masks.
- **Eight source bins** are the existing EPI control's per-target candidate
  construction budget.
- **Six strata** divide EPIDirect's allowed continuous view interval when six
  neighbours are requested. They vary with the target and are not six entries
  in the static calibration table.

## 4. Analytical period and stripe inversion

Convert to stripe units: `h = 3H`, `r = 3R`. For a selected row and view interval
`[vl,vh]`, define:

```text
C = (k0 + b_y - h*v0)/P - 1/2
T = h/P - s/N
```

Projecting the EPI-residual band onto lens periods gives the continuous range:

```text
periodLow  = C - r/P + min(T*vl, T*vh)
periodHigh = C + r/P + max(T*vl, T*vh)
```

The implementation expands this range conservatively, clips it to periods
intersecting the panel, then uses `ceil(periodLow)` and `floor(periodHigh)`.
After selecting one period `m`, the view relation is affine in stripe:

```text
a = s*N/P
b = s*N*(b_y/P - m - 1/2)
v = a*k + b
stripeResidual = (1 - h*a)*k + h*v0 - k0 - h*b
```

Intersect that period's stripe interval with the panel, the view slab
`vl <= a*k+b <= vh`, and the residual slab
`-r <= stripeResidual <= r`. Conservative integer endpoints bound the proposed
stripe range. Draw one integer stripe and validate its exact forward view,
actual period and residual. Padding admits extra proposals, not extra accepted
neighbours.

The slab clip handles a zero coefficient as a constant-membership test. For a
nonzero coefficient, it calculates the two roots directly and clips against
them. It does not clamp the denominator to an arbitrary epsilon or recover
roots by incrementing existing endpoints; those approaches can mishandle
near-parallel lines or cancellation beside a large constant.

The native layout certificate uses an outward stripe guard of `0.03125`
(1/32 stripe), with additional magnitude-dependent arithmetic guards. The
latest optimisation leaves these guards and final acceptance unchanged.
For example, the period guard is:

```text
stripeGuard/P
  + 1.907348633e-6 * (abs(C) + r/P + max(abs(T*vl),abs(T*vh)) + 1)
```

The equations explain the geometry; the operation order and full rounding guards
in [LFEPIDirect.slang](../../Source/Modules/ReSTIRPathTracing/LFEPIDirect.slang)
are authoritative for bitwise reproduction.

## 5. Current sampling algorithm

The following pseudocode captures the production control flow. `guarded*` helpers
use the preceding interval construction and the code's numerical guards.

```text
selectNeighbours(target, guide, frameSeed, round, K):
    output[0..7] = INVALID
    K = min(K, 8)
    reject invalid guide, K == 0, or empty view/row support

    fullViews = intersect([v0-V, v0+V], [-N/2, N/2])
    rows = clip(floor(y0+0.5) + [-Ry, +Ry], panelRows)
    targetTerms = prepareTarget(guide, calibration)
    fullBand = prepareBand(targetTerms, fullViews)
    if numberOfRows <= 3:
        prepare row geometry once in scalar local state

    key = hash(frameSeed, target, round)
    rotation, reflection = randomStratumPermutation(key, K)
    written = 0

    for slot in 0 .. K-1:
        stratum = permute(slot, rotation, reflection)
        assignedBand = prepareBand(stratum of fullViews)

        for attempt in 0 .. maxTries-1:
            rng = hash(key, slot, attempt)
            row = drawInteger(rows, rng)
            rowTerms = prepared row, or prepare selected row on demand
            band = assignedBand if attempt < stratifiedTries else fullBand

            periods = guardedPeriodRange(targetTerms, rowTerms, band)
            if empty(periods): continue

            if occupiedPeriods:
                masks = occupiedUnion(row, band.rawBins, periods)
                if popcount(masks) == 0: continue
                rank = drawInteger([0, popcount(masks)-1], rng)
                period = periodOfSetBit(masks, rank)
            else:
                period = drawInteger(periods, rng)

            stripes = guardedStripeInterval(targetTerms, rowTerms, band, period)
            if empty(stripes): continue
            stripe = drawInteger(stripes, rng)

            if exactForwardPeriod(stripe,row) != period: continue
            if exactViewOrResidualOutsideBand(stripe,row,guide,band): continue
            if initial stratum attempt lands on a nonlast stratum's upper edge:
                continue                     # half-open strata

            candidate = address(stripe, row)
            if candidate == target or candidate in output[0..written): continue
            output[written++] = candidate
            break                            # this requested slot succeeded

    return output                            # failures remain INVALID
```

With the current preset, each slot gets two attempts in its assigned angular
stratum, then two attempts over the full allowed view interval. Successes are
compacted into the output list. There is no unlimited refill after four failures.
The central reservoir remains available even if no neighbour is selected.

Round, target, frame seed, slot and attempt affect the random keys. Geometry and
calibration reuse therefore do not freeze the neighbour list between rounds.
The same neighbour may legitimately recur in a later round. This is separately
randomised selection, not a claim that reused path estimates are statistically
independent.

Integer draws use multiply-high mapping of a 32-bit hash into a bounded range.
Sampling chooses a row, then a period, then an address inside that period's
interval. Consequently, **EPIDirect is not uniform over every eligible physical
subpixel**, even though it has no Gaussian weight. Conditioning period draws on
occupancy also changes the distribution; it is not an image-preserving shortcut.

## 6. Occupied-period sampling and cached data

### 6.1 What the occupancy table means

The original EPIDirect draws from every integer period in the continuous
projection. Many such periods have no relevant discrete stripe. The occupied
variant restricts this draw using immutable display-calibration metadata:

```text
rawMask[row, rawViewBin] = bitset over conservatively occupied lens periods
```

These masks originate from the exact rounded calibration and conservative
period intervals. A set bit indicates calibration occupancy for a raw view bin;
it does not encode target depth, exact continuous-stratum membership, visibility
or surface compatibility.

At runtime, EPIDirect converts the current continuous view interval to raw,
unreversed unit bins, unions their masks, and clips the union to the projected
period range. It draws a random rank among the union's set bits. This preserves
access to eligible periods in the validated layouts without the many-to-one
probabilities that snapping empty draws to an adjacent occupied period would
create. Exact stripe/view/residual checks still follow.

### 6.2 Static range-union table

The first occupied implementation repeatedly ORed all covered bins at runtime.
That made selection much slower. The current implementation precomputes
power-of-two unions at layout preparation:

```text
U[row,0,bin] = rawMask[row,bin]
U[row,level,bin] = U[row,level-1,bin]
                     OR U[row,level-1,min(bin + 2^(level-1), N-1)]

unionOfBins(row, first, last):                 # inclusive bin range
    level = floor(log2(last-first+1))
    return U[row,level,first]
        OR U[row,level,last-2^level+1]
```

The two intervals may overlap; OR is idempotent, so overlap is harmless. Each
mask word now requires at most two table reads instead of a loop over bins.
For 66 bins there are seven levels.

For a projected range of at most four mask words, the shader retains the words
and their populations locally, selects the containing word, then selects the
bit rank with five stages of bisection/popcount. Wider ranges use a general
two-pass count-and-select path. These optimisations preserve the occupied
variant's distribution and random-number consumption.

### 6.3 Hoisted calculations and memory lifetimes

Target coefficients and full-band projection factors are prepared once per
target invocation; each assigned stratum is prepared once per slot. The default
three rows prepare their geometry once per target in explicit scalar local
states. Larger row neighbourhoods prepare the chosen row once per attempt.
FP32 operation order is retained. This avoids repeated work without adding a
global per-target row-state buffer.

| Data | Lifetime and role | Native size relevant to this study |
|---|---|---:|
| Existing primary guide, `float4` per target | Updated during initial tracing; read across reuse rounds | 176,947,200 bytes |
| Raw calibration masks and row offsets | Static source representation for occupancy construction | 5,416,964 bytes |
| EPIDirect masks with precomputed unions and row offsets | Static GPU metadata, reused across frames and rounds | 37,857,284 bytes |
| Prepared target, band and up to three row states | Local to one selector invocation | No new persistent per-target buffer |
| Existing EPI weighted-selection buffer in the measured control | Stores round selections | 530,841,600 bytes; absent for EPIDirect |

The raw mask size is a comparison with the source representation, not an
additional persistent EPIDirect GPU allocation on top of the expanded union
table. Sizes are bytes; MB figures elsewhere use decimal units.

Static preprocessing does inspect the finite calibration layout on the CPU,
including a temporary row index. It is not a wholly precomputation-free method.
That cost occurs at layout preparation, outside the reported steady-frame
timings; its latency was not benchmarked here. This is a calibration cache, not
a cache of scene-dependent neighbours or an indexed candidate pool. The
depth-dependent interval calculations still happen at runtime and each round.
The rest of the renderer's reservoir, shift and point-hit buffers still exist.

## 7. Investigation of unfilled slots

The original saved-data diagnosis used 4,095 sampled native target guides, two
seeds and two rounds. Exhaustive CPU support counting found:

| Quantity | Result |
|---|---:|
| Mean eligible neighbours | 15.7683 |
| Median; range | 14; 1–24 |
| Targets with at least six eligible neighbours | 99.8535% |
| Maximum possible mean fill for six slots | 5.9951 |
| Original observed sampled fill | 3.9345 |
| Missing slots caused by insufficient support | 0.0049 per target |
| Missing slots despite available support | 2.0606 per target |

Within a lens period, adjacent native stripes differ by about **3.5774 view
units**. A six-way stratum inside an unclipped +/-4-view range is only **1.3333
view units**, equivalent to **0.3727 stripe** before the residual constraint.
A continuous intersection can therefore be nonempty yet contain no integer
address. The depth-dependent residual constraint can narrow it further.

The original CPU replay reproduced all 98,280 saved output IDs, including invalid
slots. It attributed 54.43% of attempts to empty integer stripe intervals and
18.58% to exact-forward rejection. Conservative numerical bounds are part of the
remaining rejection cost, but removing the final checks would accept addresses
outside the specified support.

The latest counters below come from **actual GPU replay**, separately from timed
rendering. OFF and ON each replay 16,380 target-rounds; their IDs match the captured
rendered IDs exactly.

| Attempt outcome | Hoisting, occupancy OFF | Occupancy ON |
|---|---:|---:|
| Empty period range | 2,254 | 2,254 |
| Empty occupied-period union | 0 | 906 |
| Empty integer stripe interval | 157,683 | 108,811 |
| Exact-forward rejection | 53,818 | 61,588 |
| Target itself | 4,557 | 5,215 |
| Duplicate | 6,927 | 6,067 |
| Accepted | 64,447 | 69,738 |
| **Total attempts** | **289,686** | **254,579** |

Seventeen outcomes fall into different intermediate rejection categories in the
original CPU replay versus the GPU replay; the output neighbour IDs agree.
The table uses the GPU categories consistently.

Occupied sampling reduces attempts per accepted neighbour from **4.4950 to
3.6505**, and the sampled fraction filling all six slots rises from **21.18% to
26.67%**. Underfilling persists because the static mask cannot establish exact
continuous-view or depth-dependent residual validity. Self and duplicate
rejection also remain. The selected sample population has mean fills of 3.9345
and 4.2575; the corresponding full-frame means are 3.9299 and 4.2550.

Source: [original occupancy diagnosis](../../build/epi-direct/20261017/OCCUPANCY_DIAGNOSIS.md)
and [final GPU replay results](../../build/epi-direct-occupied/20261017/final/results.json).

## 8. Optimisation history

| Stage | What changed | Selection GPU time, ms | Image/distribution effect |
|---|---|---:|---|
| Original EPIDirect | Direct period/stripe proposals, no occupancy conditioning | 10.6545 | Baseline |
| First occupied implementation | Runtime bin-mask unions and random occupied-period rank | 21.4039 | Changed proposals and increased fill |
| Static unions + local mask reuse | Two-table-read unions; reuse up to four mask words | 13.0949 | Bitwise matches first occupied version |
| Final occupied + hoisting | Hoist repeated coefficients/bands and prepare up to three rows locally | 11.5611 | Bitwise matches first occupied version |
| Final hoisting, occupancy OFF | Same hoisting with original period proposal | 9.4753 | Bitwise matches original EPIDirect |

These intermediate stage measurements explain why adding a table did not
immediately make the selector faster. The straightforward union implementation
paid repeated memory reads and OR/popcount work. Precomputed range unions and
local reuse removed much of that overhead. The final occupied variant still
costs more than occupancy OFF, and its extra selected neighbours also increase
shift and gather work.

The latest change intentionally kept view/residual/row coverage, four attempts,
two initially stratified attempts, six strata and the numerical guards fixed.
It did not tighten inverse endpoints, change the estimator, change shifts or
introduce cross-round selected-neighbour caching.

## 9. Native Cornell experiment

### 9.1 Exact scope and configuration

| Setting | Value |
|---|---|
| Scene / device | Cornell Box / NVIDIA RTX PRO 6000 Blackwell Workstation Edition, D3D12 |
| Resolution | 1440 × 2560 logical pixels; 11,059,200 physical subpixel targets |
| Primary sampling | Point; `LegacyClamp` boundary policy |
| Initial sampling | Four RIS trees; initial RIS target is luminance |
| Reuse | Full sampling, repurposing OFF; two rounds; six requested neighbours |
| Shift mapping | Hybrid |
| Lighting policy | Primary emission separated; reflected direct illumination reused |
| Temporal reuse / decoupled shading | OFF / OFF |
| Transport | Three surface/diffuse/specular/transmission bounce limits; Russian roulette ON; Power emissive sampler |
| Execution | MinimalPayload; SER OFF; point-primary-hit cache ON |
| EPIDirect | View radius 4; residual radius 8 logical pixels; three rows; four attempts; first two stratified |
| EPI control | Arithmetic lookup; uniform selection; eight source bins; three rows; six slots; shared candidates and occupied-period lookup ON; distance cutoff disabled |

Primary-emission separation means camera-visible emitter radiance is retained
separately and included in the final image. Reflected direct light remains in
the reused reservoir (`sampleDI=true`). This is not the earlier configuration
that separated all direct illumination from the reservoir.

The saved campaign calibration uses `reverseViews=true`, view spacing
`0.018409167`, total baseline `1.215005022`, and convergence distance `1.2`.
The camera is at `(0, 0.28, 1.2)`, looking at `(0, 0.28, 0)`, with a 35 mm focal
length and 24 mm frame height. The exact saved floats are in
[configuration.json](../../build/epi-direct-occupied/20261017/final/native/direct-on-k6-r2/configuration.json).

**Use the saved campaign inputs for reproduction.** The general
`scripts/ReSTIRLFEPIDirect.py` example loads the standard Go profile, whose
view ordering and baseline differ from this benchmark. Merely loading that
example does not reproduce these measurements. The benchmark inputs are
[calibration.json](../../build/lf-joint-primary-equal-time/20261013/campaign-v3/calibration.json)
and [cornell_box.pyscene](../../build/lf-joint-primary-equal-time/20261013/campaign-v3/cornell_box.pyscene).

### 9.2 Timing and quality protocol

Frame timing uses two processes per method in reversed method order. Each process
preconditions for two seconds, warms 24 frames, and measures 16 fenced frames.
The reported frame time is the mean of the two process medians. Capture,
diagnostic readback, reuse-success counters and profiling are disabled during
these measurements.

GPU stage times come from separate 32-frame timestamp captures and are totals
across both reuse rounds. They are not additive components of the separately
measured fenced frame time. EPI selection includes its preselection and final
neighbour-selection passes; EPIDirect has no preselection pass.

Quality uses two unique seeds, **27182819** and **27287548**. The first is also
repeated for determinism, without counting the repeat as a third quality sample.
The same saved **16,384-SPP Point reference** is used for all methods; its hash
and provenance are checked by the analysis. Reference provenance is recorded in
the [reference campaign manifest](../../build/lf-current-equal-time/20261014/manifest.json).

Compilation and static calibration preparation are excluded from steady-frame
timing. Quality captures and GPU counter replay are excluded as well. No new PT
render, multi-second accumulated comparison or new reference was generated in
this EPIDirect sequence.

### 9.3 Timing and occupancy results

| Metric | Original Direct | Hoisting, occupancy OFF | Occupied + hoisting | Uniform EPI |
|---|---:|---:|---:|---:|
| Frame, ms | 68.3156 | 67.7442 | 70.5737 | 71.5616 |
| Selection, GPU ms | 10.6545 | 9.4753 | 11.5611 | 13.5345 |
| Shifts, GPU ms | 23.3258 | 23.3075 | 23.7635 | 24.3325 |
| Reservoir gather, GPU ms | 4.3795 | 4.3775 | 4.5756 | 5.2996 |
| Actual neighbours / target / round, full frame | 3.9299 | 3.9299 | 4.2550 | 6.0000 |
| Attempts / target / round, sampled | 17.6853 | 17.6853 | 15.5421 | — |

Original Direct is the earlier saved, audited run. The other three columns are
fresh runs of the final build. Before editing, the deployed runtime hashes were
verified against the original run. The original EPI control measured 71.4991 ms
per frame, versus 71.5616 ms in the final control.

Fresh process medians were 67.5893/67.8990 ms for occupancy OFF,
70.5489/70.5984 ms for occupancy ON, and 71.3954/71.7278 ms for EPI. They show
the repetition used here, not a confidence interval for all possible runs.

### 9.4 Error definitions and results

Errors are evaluated over **physical-subpixel components** of the interlaced
output. An R, G or B component is one measurement at its own calibrated LF
coordinate. There is no conversion of the interlaced RGB triplet to luminance.
For estimate `I_j` and reference `R_j` at physical component `j`:

```text
epsilon = 0.01 * mean_j(R_j) = 0.008461014028598241
e_j     = I_j - R_j
q_j     = e_j / (R_j + epsilon)

RMSE    = sqrt(mean_j(e_j^2))
relRMSE = sqrt(mean_j(q_j^2))
MAPE    = mean_j(abs(q_j))
```

The table averages each metric over the two unique seeds. For metric `E`, the
time-error statistic is `frame_ms * mean_seed(E_seed^2)`, not
`frame_ms * mean_seed(E_seed)^2`. MAPE is fractional before squaring; only its
display column below is multiplied by 100. Lower is better for all metrics.

| Metric | Original Direct | Hoisting, occupancy OFF | Occupied + hoisting | Uniform EPI |
|---|---:|---:|---:|---:|
| RMSE | 0.091735 | 0.091735 | 0.088162 | 0.077140 |
| relRMSE | 0.262687 | 0.262687 | 0.249833 | 0.217997 |
| MAPE, % | 15.1407 | 15.1407 | 14.5412 | 12.5768 |
| t × RMSE², ms × squared metric | 0.574892 | 0.570083 | 0.548542 | 0.425841 |
| t × relRMSE², ms | 4.714138 | 4.674709 | 4.405025 | 3.400872 |
| t × MAPE², ms | 1.566081 | 1.552982 | 1.492263 | 1.131940 |

Against original Direct, the combined version:

- Increases full-frame fill **8.27%** and reduces sampled attempts **12.12%**.
- Takes **3.31% longer** per frame.
- Reduces RMSE / relRMSE / MAPE by **3.89% / 4.89% / 3.96%**.
- Reduces the corresponding time-errors by **4.58% / 6.56% / 4.71%**.

Against the fresh hoisting-only control, its time-error improvements are
**3.78% / 5.77% / 3.91%**. Occupancy conditioning therefore improves this small
screen's cost-quality tradeoff, despite adding runtime. It does not catch the
existing EPI control.

The EPIDirect ON/OFF comparison retains the same eligible band and retry limit.
The EPI comparison changes candidate support, distribution and actual selected
count. Two quality seeds are insufficient for a statistical-significance or
general convergence claim, and time-error is not a substitute for a measured
matched-PT image comparison.

Authoritative measurements: [final results JSON](../../build/epi-direct-occupied/20261017/final/results.json).

## 10. Why the frame-time improvement is modest

The initial arithmetic EPIDirect reduced combined selection time by about
2.92 ms relative to the then-current EPI control, but most frame work remained
elsewhere. Initial tracing costs about 25 ms, shifting about 23–24 ms, and
gathering another 4–5 ms in these profiles. The EPI control already uses
arithmetic lookup, occupied-period skipping, shared candidate generation and
specialised uniform selection; it is not an exhaustive unoptimised search.

EPIDirect also repeatedly pays for failed proposals: row/period random draws,
interval intersection, integer conversion and sometimes exact calibration.
Removing enumeration does not make that work free. The occupied mask improves
the rejection rate but adds memory reads and bit-selection operations.

The original Direct run reduced active forward/reverse shifts from roughly
108.6/108.8 million to 77.8/78.1 million. Yet the shift shader still dispatches
the scheduled six neighbour slots and both directions; invalid work exits in
the shader. Partially active GPU groups still execute their active lanes.
Fewer valid neighbours therefore need not produce proportional timing savings.
The available evidence does not isolate hardware memory-traffic, divergence or
register costs, and this report does not assign unsupported percentages to them.

## 11. Validation and image equivalence

Recorded validation includes:

- A successful Release build and CPU option-validation tests.
- Static-union comparisons against direct ORs for every contiguous bin interval
  on sampled rows of small, intermediate and native layouts.
- GPU slab/interval tests, including zero and near-parallel coefficients,
  calibration rounding and boundaries.
- Native address checks over all 11,059,200 addresses in both view directions;
  occupied-support tests on D3D12 and Vulkan.
- Every set-bit rank of 65,536 test masks checked against an oracle.
- Selection capacities 0/1/3/6/8, deterministic replay, seed/round variation,
  address validity, band membership, self-exclusion and uniqueness.
- Native three-slot/three-round and six-slot/three-round smoke checks, alongside
  the main six-slot/two-round comparison.
- Separate GPU attempt replay that reproduces the captured rendered IDs.

| Comparison | Image / full reservoir-emission hashes / sampled IDs |
|---|---|
| Existing EPI before vs after these changes | Bitwise equal in the native tested cases |
| Original Direct vs final occupancy OFF | Bitwise equal for both unique seeds and repeated seed |
| First occupied Direct vs final occupied Direct | Bitwise equal after static-union and hoisting optimisations |
| First occupied vs final occupied, three rounds and 3/6 slots | Bitwise equal in the smoke checks |
| Original Direct vs occupancy ON | Intentionally different neighbour distribution and images |

These are evidence for the tested configurations, not a promise of identical
images across GPU backends or all possible settings. Preserving the shift
estimator and passing geometry/replay tests also does not constitute a new
mathematical proof of the full renderer's estimator.

Evidence: [GPU test log](../../build/epi-direct-occupied/20261017/final/gpu-tests.log),
[CPU/union test log](../../build/epi-direct-occupied/20261017/range-union/cpu-tests.log),
[three-round parity](../../build/epi-direct-occupied/20261017/final/three-round-parity.json),
and [runtime/source audit](../../build/epi-direct-occupied/20261017/final/manifest.json).

## 12. Current controls and remaining work

### 12.1 Supported controls

Select `lightFieldOptions.jointPoolBuilder="EPIDirect"` with DirectInterlaced,
Point, full sampling, JointSpatioAngular and primary-hit guidance. Temporal reuse,
angular refill and surface-compatibility gates must be OFF. Host validation
rejects unsupported combinations.

| Option | Current default/preset | Meaning |
|---|---:|---|
| `epiNeighbors` | 6 | Requested joint neighbours, 0–8 supported |
| `epiRowRadius` | 1 | Up to three panel rows |
| `epiDirectViewRadius` | 4 | Continuous view radius, clipped to the view zone |
| `epiDirectResidualRadius` | 8 | Horizontal residual radius in logical panel pixels |
| `epiDirectMaxTries` | 4 | Maximum proposals per requested slot |
| `epiDirectStratifiedTries` | 2 | Initial proposals confined to the assigned stratum |
| `epiDirectOccupiedPeriods` | true | Condition period draws on static calibration occupancy |
| `rounds` | 2 in example | One to three rounds supported |

`jointNeighborSelection="Weighted"` is required by the existing host routing;
it does **not** enable Gaussian weighting inside EPIDirect. The old EPI sigmas,
source-bin budget, occupancy switch and shared-candidate/race controls do not
control this selector. `epiDirectOccupiedPeriods=false` retains the original
period distribution while keeping the calculation optimisations.

Gaussian primary filtering, repurposed anchors and world-position/normal
compatibility gating are not implemented in EPIDirect. The existing EPI mode
has separate capabilities and should not be confused with this point-only mode.
The diagnostic `neighborOutOfBounds` count also includes unfilled EPIDirect
slots; it is not a count only of panel-boundary failures.

### 12.2 Explored but not implemented: coarser strata

A CPU-only saved-guide screen changed the number of angular strata while keeping
six requested slots, four attempts, two initially stratified attempts and the
same total geometric support. These results predate occupied-period sampling:

| Angular strata | Sampled mean fill | Attempts / target-round | Full six-slot fraction |
|---|---:|---:|---:|
| 6, original control | 3.9345 | 17.6853 | 21.18% |
| 3 | 4.1392 | 16.0495 | 25.66% |
| 2 | 4.1911 | 15.6306 | 26.70% |
| 1 | 4.3215 | 14.8205 | 29.37% |

This suggests a proposal-efficiency opportunity, but these variants have not
been rendered or timed on the GPU. They alter the distribution and could worsen
image error despite filling more slots. Production still uses one stratum per
requested neighbour.

### 12.3 Next evidence needed

The remaining immediate target is the high number of empty integer stripe
intervals and exact-forward rejections. A tighter, validated discrete interval
construction could improve successful proposals without adding retries. Any
such change should preserve support and be measured against the current
occupied baseline for fill, attempts, selection cost and image error.

An isolated coarser-stratum experiment is another candidate, with unchanged
coverage and retry limits. It should follow the same quality checks; the CPU
occupancy result alone is insufficient to adopt it. Increasing retries would
buy more neighbours with more selection work and has not been established as a
better tradeoff.

Before claiming an advantage over EPI or PT, separate the effect of increased
neighbour count from neighbour quality, use more independent quality seeds, and
then measure a matched-PT comparison. Current evidence supports a useful
EPIDirect optimisation and a remaining sampling-efficiency problem; it does not
show that direct generation alone is enough to beat PT, or that the approach
can never do so.

## 13. Code, artifacts and reproduction

| Item | Location |
|---|---|
| Main selector and exact acceptance | [LFEPIDirect.slang](../../Source/Modules/ReSTIRPathTracing/LFEPIDirect.slang) |
| Static mask/union construction and inverse certificate | [LightFieldGrouping.cpp](../../Source/Modules/ReSTIRPathTracing/LightFieldGrouping.cpp) |
| Host allocation/binding and diagnostics | [ReSTIRPathTracingLF.cpp](../../Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp) |
| Selection routing | [LFNeighbors.slang](../../Source/Modules/ReSTIRPathTracing/LFNeighbors.slang) |
| Options and validation | [LightField.h](../../Source/Modules/ReSTIRPathTracing/LightField.h), [LightField.cpp](../../Source/Modules/ReSTIRPathTracing/LightField.cpp) |
| Interactive example | [ReSTIRLFEPIDirect.py](../../scripts/ReSTIRLFEPIDirect.py) |
| Compact usage guide | [EPIDIRECT_POINT.md](EPIDIRECT_POINT.md) |
| Initial implementation results | [Original report](../../build/epi-direct/20261017/REPORT.md) |
| Initial support/attempt investigation | [Occupancy diagnosis](../../build/epi-direct/20261017/OCCUPANCY_DIAGNOSIS.md) |
| Final optimisation report and measurements | [Report](../../build/epi-direct-occupied/20261017/REPORT.md), [results JSON](../../build/epi-direct-occupied/20261017/final/results.json) |
| Captured measurement controller | [controller.py](../../build/epi-direct-occupied/20261017/final/controller.py) |
| Current validation controller | [validate_epi_direct_occupied.py](../../tests/light_field/validate_epi_direct_occupied.py) |
| Initial validation controller | [validate_epi_direct.py](../../tests/light_field/validate_epi_direct.py) |
| GPU/CPU test implementation | [LFEPIDirectTests.cpp](../../Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cpp), [GPU tests](../../Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cs.slang) |

The final manifest records production-source and deployed-runtime hashes. The
controller used for measurement is preserved byte-for-byte. A later change to
the repository controller only clears `progress.active` after each phase; the
manifest records that change, and no rendering or analysis logic changed.

For a future rerun, build/deploy Release as required by the existing workflow,
retain the saved scene/calibration/reference inputs, and use a **fresh output
directory**. For example, from the Falcor root, with the Python environment
configured for the existing validation scripts:

```powershell
$campaignOut = 'build/epi-direct-occupied/new-validation'
python tests/light_field/validate_epi_direct_occupied.py prepare --out $campaignOut
python tests/light_field/validate_epi_direct_occupied.py small   --out $campaignOut
python tests/light_field/validate_epi_direct_occupied.py native  --out $campaignOut
python tests/light_field/validate_epi_direct_occupied.py replay  --out $campaignOut
python tests/light_field/validate_epi_direct_occupied.py timing  --out $campaignOut
python tests/light_field/validate_epi_direct_occupied.py profile --out $campaignOut
python tests/light_field/validate_epi_direct_occupied.py analyze --out $campaignOut
```

These commands are documentation, not runs performed for this report. The
controller deliberately refuses to mix different runtime/controller hashes in
an existing campaign. It never launches a matched-PT benchmark. Build artifacts
are local experiment evidence and may be removed by a build cleanup; preserve
the linked campaign data separately when archiving this report for publication.

## 14. Follow-up: verified discrete enumeration

A subsequent implementation on 17 October 2026 adds the opt-in
`epiDirectEnumeration=true` mode. It preserves the band, guards and exact
acceptance, enumerates each row's analytically bounded periods and stripes,
removes self before counting, and selects a size-K uniform subset with a streaming
reservoir. Exact period ownership provides unique addresses. There is no
segment cap or retry-induced underfill. The original occupied-period proposal
remains the default.

Fresh native Cornell measurements retain the preceding four-tree/two-round/
six-neighbour configuration and lighting policy:

| Metric | Occupied EPIDirect | Verified enumeration | Uniform EPI |
|---|---:|---:|---:|
| Full-frame neighbours / target / round | 4.2550 | 5.9973 | 6.0000 |
| Frame, ms | 70.4927 | 79.1565 | 71.7187 |
| Selection, GPU ms | 11.5793 | 18.8650 | 13.5621 |
| Shifts, GPU ms | 23.7675 | 24.6261 | 24.3143 |
| RMSE | 0.088162 | 0.076878 | 0.077140 |
| relRMSE | 0.249833 | 0.215006 | 0.217997 |
| MAPE, % | 14.5412 | 12.8486 | 12.5768 |
| t × RMSE² | 0.547912 | 0.467832 | 0.426776 |
| t × relRMSE² | 4.399968 | 3.659309 | 3.408340 |
| t × MAPE² | 1.490550 | 1.306772 | 1.134425 |

Enumeration matches the exhaustive eligible counts for all 4,095 saved native
guides and fills `min(6, eligibleCount)`. On those sampled guides it examines
59.37 periods and verifies 26.98 stripes per target-round to find 15.77 eligible
addresses. Its mean sampled fill is 5.9951; the full-frame mean above is 5.9973.
The new enumeration oracle passes on D3D12 and Vulkan, and native three-round
smoke tests pass for three and six slots. Both controls retain bitwise equality
with their previous native images, full reservoir/emission hashes and sampled
IDs.

The added fill improves time-error over occupied Direct by 12–17%, but enumeration
takes 10.37% longer per frame than EPI and has worse time-error on all three
metrics. Selection remains its main performance issue. Geometry is rebuilt per
round with O(K) local storage; no cross-round candidate cache or occupancy table
is used by this first enumeration version. Two unique quality seeds are used;
there is no matched-PT or convergence claim. See the
[complete enumeration report](../../build/epi-direct-enumeration/20261017/REPORT.md)
for validation, per-process timings, exact configuration and reproduction.

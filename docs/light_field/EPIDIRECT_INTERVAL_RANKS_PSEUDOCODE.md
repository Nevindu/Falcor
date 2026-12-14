# EPIDirect: interval-rank and original selector pseudocode

Implementation snapshot: 27 October 2026.

This document describes the implemented point-sampling selectors in `LFEPIDirect.slang`. It includes three variants so that “EPIDirect” and “existing enumeration” are unambiguous:

| Variant | Selection method | Configuration under `jointPoolBuilder="EPIDirect"` |
|---|---|---|
| **A. New interval-rank selector** | Count exact eligible populations, draw distinct ranks, map ranks to addresses | `epiDirectIntervalRanks=true`, `epiDirectEnumeration=false` |
| **B. Verified enumeration** | Check each address and stream accepted addresses through Algorithm R | `epiDirectIntervalRanks=false`, `epiDirectEnumeration=true` |
| **C. Original EPIDirect proposals** | Random row/period/address proposals with a bounded retry budget | Both flags `false`; `epiDirectOccupiedPeriods` optionally skips calibration-empty periods |

Variant B is the **26.98 forward-check** comparator discussed previously. Variant C is the original EPIDirect algorithm, including its occupied-period optimization. The separately named `jointPoolBuilder="EPI"` selector is a different implementation and is not one of these three variants.

The pseudocode exposes the algorithms and their shared geometry. Profiling counters, buffer bindings and some scalar-register optimizations are omitted. Array notation and `yield` describe local storage and streaming iteration; they do not imply allocating a full candidate array on the GPU.

## 1. Inputs, units and common eligibility band

All three variants use a saved primary-hit guide and the same continuous calibrated view mapping.

| Symbol | Meaning |
|---|---|
| `W`, `H` | Panel width and height in logical pixels; native Go is 1440 × 2560 |
| `Ws = 3*W` | Number of horizontal subpixel addresses; native Go is 4320 |
| `k = 3*x + c` | Integer horizontal subpixel address, with RGB channel `c` in `{0,1,2}` |
| `id(k,y) = y*Ws + k` | Linear subpixel target/source ID |
| `guide = (k0,y0,v0,a)` | Target stripe coordinate, row, continuous view coordinate and primary-hit EPI disparity |
| `a` | Disparity in **logical panel pixels per continuous view unit** |
| `h = 3*a` | Disparity in horizontal subpixel-address units per continuous view unit |
| `P`, `N`, `tilt`, `O` | Calibrated lens period, view count, `tanTilt`, and phase offset |
| `sgn` | `-1` for reversed views, otherwise `+1` |
| `V`, `Ry`, `Rx` | View radius, integer row radius and horizontal residual radius in logical pixels |
| `K` | Requested neighbours, clamped to the supported capacity of eight |
| `seed`, `round` | Caller-provided random seed and reuse-round index |

The guide uses zero-based stripe and row coordinates. The displayed physical centres would be `((k+0.5)/3, y+0.5)`; do not add those offsets to the guide when reproducing the implementation.

The common eligibility conditions are:

```text
0 <= k < Ws
0 <= y < H
id(k,y) != target

viewLo = max(-N/2, v0 - V)
viewHi = min(+N/2, v0 + V)
viewLo <= calibratedView(k,y) <= viewHi

rowLo = max(0,   floor(y0 + 0.5) - Ry)
rowHi = min(H-1, floor(y0 + 0.5) + Ry)
rowLo <= y <= rowHi

abs((k - k0) - (3*a)*(calibratedView(k,y) - v0)) <= 3*Rx
```

The shader evaluates the final expression with its existing FP32 operation order. The equivalent real-arithmetic expression in logical pixels is `abs((k-k0)/3 - a*(v-v0)) <= Rx`; rearranging the shader expression can change boundary decisions.

The validated Cornell band was `V=4`, `Ry=1`, `Rx=8`: up to three rows, ±4 continuous view units, and ±8 logical pixels of horizontal EPI residual. The target view is not excluded; these are joint spatio-angular selectors.

Supported integration is Point filtering, Continuous view geometry, full sampling (`repurposing=false`), primary-hit guidance, one to three reuse rounds, temporal reuse off, and no surface-compatibility gate. Every physical source address is in the full-sampling domain. The selector does not inspect source reservoir weights, normals, radiance or shift success.

## 2. Shared calibration and interval helpers

### 2.1 Authoritative forward calibration

`f32` and `f64` denote explicit conversions. Preserve these rounding points when implementing an oracle. `inversePitch` is the layout-certified double-precision reciprocal used by the current shader.

```text
function PREPARE_ROW_CALIBRATION(y):
    return f32(f64(3*y) * f64(tilt))

function FORWARD(k, tilted):
    sum       = f32(f64(k) + f64(tilted))
    numerator = f32(f64(sum) - f64(O))
    raw       = f32(f64(numerator) * inversePitch)
    period    = floor(raw)
    phase     = f32(raw - f32(period))
    scaled    = f32(f64(N) * f64(phase))
    value     = f32(f64(scaled) - f64(f32(0.5*f32(N))))
    view      = -value if reverseViews else value
    return (view, period)

function EXACT_ACCEPT(k, row, expectedPeriod, views):
    (v, owner) = FORWARD(k, row.tilted)
    difference = f32(v - v0)
    prediction = f32(h * difference)
    residual   = f32(f32(f32(k) - k0) - prediction)
    return owner == expectedPeriod
       and finite(v) and finite(residual)
       and views.lo <= v <= views.hi
       and abs(residual) <= radius
```

Here and below `radius=3*Rx`. `EXACT_ACCEPT` assumes the caller already clipped the address to the panel and row range. Self-exclusion is handled separately. Period ownership is important: conservative intervals can overlap, but each physical address must belong to only its authoritative forward-calibration period.

### 2.2 Conservative period and stripe bounds

All three selectors reuse the existing `prepareTarget`, `prepareRow`, `prepareBand`, `periodBoundsPrepared` and `stripeBoundsPrepared` routines. The following pseudocode includes their guards rather than replacing them with an arbitrary epsilon.

All arithmetic in this block is FP32 unless explicitly stated. Preserve source operation order; parentheses indicate dependencies, and each intermediate is rounded as in the shader. `G` is the layout-certified `stripeGuard`. `E = 0.000001907348633` is the source's arithmetic-error factor.

```text
function PREPARE_TARGET(guide):
    h            = 3*a
    radius       = 3*Rx
    slope        = sgn*N/P
    tau          = h/P - sgn/N
    radiusOverP  = radius/P
    absSlopeW    = abs(slope)*Ws
    coefficient  = 1 - h*slope
    hView        = h*v0
    residualBase = Ws + abs(k0) + abs(h)*(N + abs(v0))
    return these values

function PREPARE_ROW(y):
    tilted      = PREPARE_ROW_CALIBRATION(y)
    b           = tilted - O
    c           = (k0 + b - hView)/P - 0.5
    firstPeriod = floor((b - G)/P)
    lastPeriod  = floor((Ws - 1 + b + G)/P)
    return {y, tilted, b, c, firstPeriod, lastPeriod}

function PERIOD_BOUNDS(row, views):
    tv0 = tau*views.lo
    tv1 = tau*views.hi
    guard = G/P + E*(abs(row.c) + radiusOverP
                    + max(abs(tv0),abs(tv1)) + 1)
    lo = max(row.c - radiusOverP + min(tv0,tv1) - guard,
             row.firstPeriod)
    hi = min(row.c + radiusOverP + max(tv0,tv1) + guard,
             row.lastPeriod)
    if not finite(lo,hi) or lo > hi: return EMPTY
    return integer interval [ceil(lo), floor(hi)]

function CLIP_LINEAR(interval, coefficient, constant, band):
    # Retain x for which band.lo <= coefficient*x + constant <= band.hi.
    if interval or band is empty/nonfinite: return EMPTY
    if not finite(coefficient,constant): return EMPTY
    if coefficient == 0:
        return interval if band.lo <= constant <= band.hi else EMPTY
    r0 = (band.lo - constant)/coefficient
    r1 = (band.hi - constant)/coefficient
    # Infinite roots from a tiny finite slope may clip against a finite panel.
    return INTERSECT(interval, [min(r0,r1), max(r0,r1)])

function STRIPE_BOUNDS(row, views, period):
    interval = [max(0,    P*period     - row.b - G),
                min(Ws-1, P*(period+1) - row.b + G)]
    if interval is empty: return EMPTY

    intercept = sgn*N*(row.b/P - period - 0.5)
    viewGuard = abs(slope)*G + E*(absSlopeW + abs(intercept) + N + 1)
    interval = CLIP_LINEAR(interval, slope, intercept,
                           [views.lo-viewGuard, views.hi+viewGuard])
    if interval is empty: return EMPTY

    constant = hView - k0 - h*intercept
    residualGuard = abs(h)*viewGuard + E*(residualBase + abs(constant) + 1)
    interval = CLIP_LINEAR(interval, coefficient, constant,
                           [-radius-residualGuard, radius+residualGuard])
    if interval is empty: return EMPTY

    lo = clamp(interval.lo-G, 0, Ws-1)
    hi = clamp(interval.hi+G, 0, Ws-1)
    return integer interval [ceil(lo), floor(hi)]
```

Empty integer intervals are skipped. The exact parallel case is handled explicitly; there is no denominator clamp that silently changes the EPI band. Guarded intervals are supersets, so membership in an interval alone does not establish candidate eligibility.

## 3. Variant A: corrected interval counting and distinct ranks

### 3.1 Exact acceptance mask for a block

The implementation processes at most 32 consecutive stripe addresses at a time. This is a bit-mask width, **not a limit on total candidates, lens periods or intervals**.

Within one authoritative period, the forward view is monotone in `k`. The rounded prediction operand is therefore bounded by its endpoint values. Bounding the spatial and prediction operands independently encloses every residual, including cases where the residual itself is not monotone.

```text
function INTERVAL_MASK(row, views, period, first, last, target):
    assert 1 <= last-first+1 <= 32
    (v0b, owner0) = FORWARD(first, row.tilted)
    (v1b, owner1) = (v0b,owner0) if first == last
                   else FORWARD(last, row.tilted)

    product0 = f32(h * f32(v0b - v0))
    product1 = f32(h * f32(v1b - v0))
    spatial0 = f32(f32(first) - k0)
    spatial1 = f32(f32(last)  - k0)
    lowerResidual = f32(spatial0 - max(product0,product1))
    upperResidual = f32(spatial1 - min(product0,product1))

    wholeBlockValid =
        owner0 == period and owner1 == period
        and finite(lowerResidual,upperResidual)
        and min(v0b,v1b) >= views.lo
        and max(v0b,v1b) <= views.hi
        and lowerResidual >= -radius
        and upperResidual <= +radius

    if wholeBlockValid:
        mask = LOW_BITS_SET(last-first+1)  # 32 means 0xffffffff
    else:
        mask = 0
        for k = first .. last:
            # Reuse the already evaluated endpoints.
            (v,owner) = cached endpoint if k is first or last
                        else FORWARD(k,row.tilted)
            difference = f32(v-v0)
            prediction = f32(h*difference)
            residual   = f32(f32(f32(k)-k0)-prediction)
            if owner == period and finite(v,residual)
               and views.lo <= v <= views.hi
               and abs(residual) <= radius:
                mask |= 1 << (k-first)

    baseID = id(first,row.y)
    if baseID <= target < baseID + (last-first+1):
        mask &= ~(1 << (target-baseID))
    return mask
```

The fallback verifies ambiguous blocks discretely. Checking only that both endpoint residuals pass would not provide the same guarantee near FP32 cancellation or parallelism.

### 3.2 Random integer conversion and distinct ranks

All integer arithmetic marked `u32` wraps modulo `2^32`. Products used for multiply-high/low are unsigned 64-bit. `n` is positive in both bounded-integer functions.

```text
function HASH32(x):
    x = u32((x XOR (x >> 16)) * 0x7feb352d)
    x = u32((x XOR (x >> 15)) * 0x846ca68b)
    return x XOR (x >> 16)

function NEXT_WORD(inout state):
    state = u32(state + 0x9e3779b9)
    return HASH32(state)

function UNBIASED_INTEGER(inout state, n):
    threshold = u32(0-n) % n
    repeat:
        product = u64(NEXT_WORD(state)) * u64(n)
        if LOW32(product) >= threshold:
            return HIGH32(product)  # In [0,n-1].

function DISTINCT_RANKS(total, K, target, seed, round):
    take  = min(K,8,total)
    state = HASH32(seed XOR HASH32(target XOR 0x49524e4b)
                        XOR HASH32(round  XOR 0x524f554e))
    ranks = []                         # At most eight entries.
    for j = total-take .. total-1:
        draw = UNBIASED_INTEGER(state,j+1)
        ranks.append(j if draw is already in ranks else draw)
    sort ranks ascending
    return ranks
```

This is Floyd's subset algorithm. A collision substitutes the newly introduced ordinal `j`; it does not retry a candidate. The integer-conversion rejection loop is separate and removes modulo/multiply-high rounding bias under ideal uniform random words. The shader uses its deterministic hash-based pseudorandom stream.

### 3.3 Count, draw and map

```text
generator BLOCKS(guide, views, rows):
    # Streaming traversal; no array of all blocks is retained.
    for y = rows.lo .. rows.hi:
        row = PREPARE_ROW(y)
        for period in PERIOD_BOUNDS(row,views), ascending:
            [L,U] = STRIPE_BOUNDS(row,views,period)
            if empty: continue
            for first = L .. U step 32:
                last = min(first+31,U)
                yield (row,period,first,last)

function SELECT_INTERVAL_RANKS(guide,target,seed,round,K):
    selected[8] = INVALID
    K = min(K,8)
    if K == 0 or guide is nonfinite: return selected
    views, rows = common clipped ranges from Section 1
    if views.hi <= views.lo: return selected
    PREPARE_TARGET(guide)

    # Pass 1: count the complete eligible domain.
    total = 0
    for (row,period,first,last) in BLOCKS(guide,views,rows):
        mask = INTERVAL_MASK(row,views,period,first,last,target)
        total += POPCOUNT(mask)

    take = min(K,total)
    if take == 0: return selected
    ranks = DISTINCT_RANKS(total,K,target,seed,round)

    # Pass 2: reconstruct masks and locate the selected global ranks.
    preceding = 0
    nextRank = 0
    for (row,period,first,last) in BLOCKS(guide,views,rows):
        mask = INTERVAL_MASK(row,views,period,first,last,target)
        count = POPCOUNT(mask)
        while nextRank < take and ranks[nextRank] < preceding+count:
            localRank = ranks[nextRank]-preceding
            bit = SELECT_SET_BIT(mask,localRank)  # Zero-based rank, low bit first.
            selected[nextRank] = id(first+bit,row.y)
            nextRank += 1
        if nextRank == take: return selected
        preceding += count

    return selected
```

The second pass uses the same immutable guide and calibration as the first. Ascending rows, periods and stripe addresses define the ordinal order. The output is consequently ordered by physical ID. Fill is exactly `min(K,total)` for the verified domain. There is no candidate retry limit, fixed segment-list cap, or retained per-target candidate pool. Ambiguous intervals still require address checks, and interval geometry is revisited in pass two.

## 4. Variant B: verified EPIDirect enumeration

This is the existing complete enumeration comparator. It checks each stripe in the conservative intervals once and applies streaming reservoir sampling to the eligible addresses.

```text
function LEGACY_INTEGER(inout state,n):
    return HIGH32(u64(NEXT_WORD(state))*u64(n))

function SELECT_ENUMERATED(guide,target,seed,round,K):
    selected[8] = INVALID
    K = min(K,8)
    if K == 0 or guide is nonfinite: return selected
    views, rows = common clipped ranges from Section 1
    if views.hi <= views.lo: return selected
    PREPARE_TARGET(guide)
    state = HASH32(seed XOR HASH32(target XOR 0x454e554d)
                        XOR HASH32(round  XOR 0x524f554e))
    eligible = 0

    for y = rows.lo .. rows.hi:
        row = PREPARE_ROW(y)
        for period in PERIOD_BOUNDS(row,views), ascending:
            [L,U] = STRIPE_BOUNDS(row,views,period)
            for k = L .. U:                         # Skip empty intervals.
                if not EXACT_ACCEPT(k,row,period,views): continue
                candidate = id(k,y)
                if candidate == target: continue
                eligible += 1
                slot = eligible-1 if eligible <= K
                       else LEGACY_INTEGER(state,eligible)
                if slot < K:
                    selected[slot] = candidate

    sort selected[0:K] ascending, with INVALID last
    return selected
```

Algorithm R targets a uniform subset without replacement. This legacy implementation uses multiply-high conversion without low-word rejection, so its finite-word bounded draw has a tiny integer-conversion bias; the new rank sampler explicitly removes that conversion bias. Its RNG domain and word consumption also differ from Variant A. Equal support and equal fill therefore do not imply identical selected IDs.

“Streaming reservoir” here means selecting neighbour **addresses**. It is separate from the later ReSTIR path-reservoir merge and does not use radiance weights.

## 5. Variant C: original EPIDirect proposals

The original selector tries a bounded number of direct proposals for each requested slot. Early attempts use a view stratum assigned to that slot; later attempts use the full view band. Rows, periods and stripes are sampled. Failed or duplicate proposals consume an attempt.

### 5.1 Optional calibration occupancy lookup

At layout preparation, the existing optimization constructs per-row masks of lens periods containing physical subpixels in raw view bins. It also stores unions for power-of-two bin spans. These calibration masks are reusable across targets, frames and rounds; they are not depth-dependent candidate lists.

```text
function OCCUPIED_PERIOD_DRAW(row,views,[pLo,pHi],inout state):
    raw0 = sgn*views.lo + 0.5*N
    raw1 = sgn*views.hi + 0.5*N
    pad = E*(N+1)
    bLo = clamp(floor(min(raw0,raw1)-pad),0,N-1)
    bHi = clamp(floor(max(raw0,raw1)+pad),0,N-1)

    # Obtain the exact union of calibration masks for the inclusive bin range.
    level = floor(log2(bHi-bLo+1))
    span = 2^level
    union = STORED_BIN_UNION(row,level,bLo)
            OR STORED_BIN_UNION(row,level,bHi+1-span)
    union = RESTRICT_PERIOD_BITS(union,[pLo,pHi])
    population = POPCOUNT_ALL_WORDS(union)
    if population == 0: return INVALID
    rank = LEGACY_INTEGER(state,population)
    return PERIOD_OF_RANKED_SET_BIT(union,rank)
```

The source operates on bit-mask words: up to four words are retained in scalar registers for the common case; larger ranges use two word traversals. This is an occupancy-conditioned period draw. A set period bit still needs exact continuous-view and EPI-residual checks.

### 5.2 One proposal

```text
function SAMPLE_BAND(row,views,upperExclusive,inout state):
    periods = PERIOD_BOUNDS(row,views)
    if periods is empty: return INVALID

    if epiDirectOccupiedPeriods:
        period = OCCUPIED_PERIOD_DRAW(row,views,periods,state)
        if period == INVALID: return INVALID
    else:
        period = periods.lo + LEGACY_INTEGER(state,periods.hi-periods.lo+1)

    [L,U] = STRIPE_BOUNDS(row,views,period)
    if L > U: return INVALID
    k = L + LEGACY_INTEGER(state,U-L+1)

    if not EXACT_ACCEPT(k,row,period,views): return INVALID
    # Reuse the view computed by EXACT_ACCEPT; do not evaluate it again.
    if upperExclusive and acceptedView >= views.hi: return INVALID
    return id(k,row.y)
```

### 5.3 Slot and retry loops

```text
function SELECT_DIRECT_PROPOSALS(guide,target,seed,round,K):
    selected[8] = INVALID
    K = min(K,8)
    if K == 0 or guide is nonfinite: return selected
    fullViews, rows = common clipped ranges from Section 1
    if fullViews.hi <= fullViews.lo or rows is empty: return selected
    PREPARE_TARGET(guide)
    prepare the full view band once

    # The source prepares up to three row states in scalar registers.
    # For wider row ranges it prepares only the row chosen by each attempt.
    cache row states if rows contains at most three rows

    base = HASH32(seed XOR HASH32(target XOR 0x45504449)
                       XOR HASH32(round  XOR 0x524f554e))
    permutationState = base
    rotation = LEGACY_INTEGER(permutationState,K)
    reflect  = LEGACY_INTEGER(permutationState,2) != 0
    accepted = 0

    for slot = 0 .. K-1:
        stratum = (slot+rotation) % K
        if reflect: stratum = K-1-stratum
        assigned.lo = lerp(fullViews.lo,fullViews.hi,stratum/K)
        assigned.hi = lerp(fullViews.lo,fullViews.hi,(stratum+1)/K)
        prepare assigned view band once

        for attempt = 0 .. maxTries-1:
            state = HASH32(base XOR HASH32(u32(slot    + 0x534c4f54))
                                XOR HASH32(u32(attempt + 0x54525921)))
            stratified = attempt < stratifiedTries
            views = assigned if stratified else fullViews
            upperExclusive = stratified and stratum+1 < K
            y = rows.lo + LEGACY_INTEGER(state,rows.hi-rows.lo+1)
            row = cached row state or PREPARE_ROW(y)
            candidate = SAMPLE_BAND(row,views,upperExclusive,state)

            if candidate == INVALID: continue
            if candidate == target: continue
            if candidate in selected[0:accepted]: continue
            selected[accepted] = candidate
            accepted += 1
            break

    return selected  # Accepted IDs packed in acceptance order; trailing INVALIDs.
```

With `K=6` and the default `maxTries=4`, this makes at most 24 proposals per target per round. `stratifiedTries=2` uses the assigned view stratum for the first two attempts. Underfill can occur even when more than six eligible addresses exist, because proposals can hit empty intervals, fail exact checks, repeat a previous neighbour, or choose self.

Selecting a row, then a period, then an address does not give equal probability to all eligible subpixels. Occupied-period sampling reduces empty-period attempts but does not turn this proposal distribution into the complete-domain uniform subset used by Variant A.

## 6. Integration, caching and ordering

```text
function SELECT_NEIGHBOURS(guide,target,seed,round,K):
    if epiDirectIntervalRanks:
        assert not epiDirectEnumeration
        return SELECT_INTERVAL_RANKS(guide,target,seed,round,K)
    if epiDirectEnumeration:
        return SELECT_ENUMERATED(guide,target,seed,round,K)
    return SELECT_DIRECT_PROPOSALS(guide,target,seed,round,K)

for each reuse round:
    neighbours = SELECT_NEIGHBOURS(savedPrimaryGuide,target,roundSeed,round,K)
    pass neighbours to the existing shift and reservoir-merge stages
```

The primary guide is reused across rounds. Each round recomputes its selection with round-dependent randomness; the selected neighbour list is not frozen across rounds. Variants A and B use O(K) selected-address/rank storage and do not allocate the occupied-period table. Variant C can use the shared calibration occupancy table. None of these changes alter path shifting, Jacobians or the path-reservoir estimator.

Variants A and B output ascending physical IDs. Variant C retains acceptance order. The new RNG changes selected subsets, so bitwise image equivalence with the older modes is not expected.

## 7. Validation and the work-count comparison

Saved Cornell validation used 4,095 target guides, two seeds and three round keys, for both three-slot and six-slot configurations. The third-round keys were generated from the saved guides without tracing additional rays.

| Requested slots | Validated target-round cases | Mean selected | Targets with all requested slots |
|---:|---:|---:|---:|
| 3 | 24,570 | 2.999023 | 99.927% |
| 6 | 24,570 | 5.995116 | 99.853% |

All 49,140 new-mode cases matched exhaustive CPU candidate counts and selected IDs under the same rank RNG. No duplicates or out-of-band selections occurred. The eligible pool ranged from 1 to 24 addresses, averaging 15.768254. Three of the 4,095 targets had fewer than three eligible addresses; six had fewer than six. All available slots up to `min(K,total)` were filled.

An additional 30,720 synthetic cases checked interval masks, support and selection across different calibrations, view directions, dimensions, capacities, residual radii, row radii and near-parallel slopes. Legacy modes reproduced their archived selected IDs and counters bitwise.

The following are **mean arithmetic-work counts per target per reuse round**, not milliseconds, ray counts or numbers of selected neighbours:

| Six-slot selector | Forward-calibration evaluations |
|---|---:|
| Variant A: new interval ranks, both passes combined | 50.765812 |
| Variant B: verified enumeration, one pass | 26.977045 |

Variant A reduces selection to a small number of rank draws but revisits interval geometry. In these saved guides, that increases forward-calibration work. These correctness results establish support and fill, not a speedup or an image-quality improvement. No rendering, frame-time or matched-PT benchmarks were run for the new mode.

## 8. Source and result files

- [Selector implementation: LFEPIDirect.slang](</C:/Users/nevi/workspace/Light field rendering/Falcor/Source/Modules/ReSTIRPathTracing/LFEPIDirect.slang>) — `selectIntervalRanks`, `intervalRankMask`, `lfEPIDirectDistinctRanks`, `selectEnumerated`, `selectDetailed`, and shared calibration helpers.
- [Options and usage: EPIDIRECT_POINT.md](</C:/Users/nevi/workspace/Light field rendering/Falcor/docs/light_field/EPIDIRECT_POINT.md>).
- [Replay validation harness](</C:/Users/nevi/workspace/Light field rendering/Falcor/tests/light_field/validate_epi_direct_interval_ranks.py>).
- [Validation report](</C:/Users/nevi/workspace/Light field rendering/Falcor/build/epi-direct-interval-ranks/20261027/REPORT.md>).
- [Exact saved results and source hashes](</C:/Users/nevi/workspace/Light field rendering/Falcor/build/epi-direct-interval-ranks/20261027/results.json>).

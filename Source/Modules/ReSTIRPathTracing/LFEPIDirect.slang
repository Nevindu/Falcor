// SPDX-License-Identifier: BSD-3-Clause
// Bounded, geometry-only proposals in a calibrated EPI band. No candidate
// window, ranked pool, reservoir reads, or visibility queries are used here.
import LightField;
#ifndef LF_EPI_ADJACENT_SPLIT
#define LF_EPI_ADJACENT_SPLIT 0
#endif

#ifndef LF_DIRECT_EPI_OCCUPIED_PERIODS
#define LF_DIRECT_EPI_OCCUPIED_PERIODS 0
#endif

#ifndef LF_DIRECT_EPI_ENUMERATE
#define LF_DIRECT_EPI_ENUMERATE 0
#endif

#ifndef LF_DIRECT_EPI_INTERVAL_RANKS
#define LF_DIRECT_EPI_INTERVAL_RANKS 0
#endif

#ifndef LF_DIRECT_EPI_CELLS
#define LF_DIRECT_EPI_CELLS 0
#endif

#ifndef LF_DIRECT_EPI_RANDOM_ORDER
#define LF_DIRECT_EPI_RANDOM_ORDER 0
#endif
#ifndef LF_DIRECT_RANDOM_STRIPES
#define LF_DIRECT_RANDOM_STRIPES 64
#endif
#ifndef LF_DIRECT_RANDOM_DRAWS
#define LF_DIRECT_RANDOM_DRAWS 24
#endif
static const uint kLFDirectRandomStripes = LF_DIRECT_RANDOM_STRIPES;
static const uint kLFDirectRandomDraws = LF_DIRECT_RANDOM_DRAWS;

static const uint kLFEPIDirectInvalid = 0xffffffffu;
#ifndef LF_DIRECT_EPI_CAPACITY
#define LF_DIRECT_EPI_CAPACITY 8
#endif
static const uint kLFEPIDirectCapacity = LF_DIRECT_EPI_CAPACITY;

// Register-local preparation, shared by all slots/attempts of one target.
// Preserve the original FP32 operation order; these are common subexpressions,
// not reassociations of the conservative interval/acceptance arithmetic.
struct LFEPIDirectTarget
{
    float4 guide;
    float pitch, n, sign, width, h, radius, a, t, radiusOverPitch;
    float absAWidth, coefficient, hView, residualBase;
};
struct LFEPIDirectRow
{
    uint row;
    float tilted, b, c, firstPeriod, lastPeriod;
};
struct LFEPIDirectBand
{
    float2 views;
    float low, high, maxAbs;
    uint2 bins;
};

uint lfEPIDirectHash(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

uint lfEPIDirectInteger(inout uint state, uint count)
{
    state += 0x9e3779b9u;
    // Multiply-high avoids a float conversion and always stays in [0,count).
    return uint((uint64_t(lfEPIDirectHash(state)) * uint64_t(count)) >> 32);
}

uint lfEPIDirectSelectBit(uint mask, uint rank)
{
    uint bit = 0u;
    [unroll] for (uint shift = 16u; shift > 0u; shift >>= 1u)
    {
        uint below = countbits(mask & ((1u << shift) - 1u));
        if (rank >= below) { rank -= below; mask >>= shift; bit += shift; }
    }
    return bit;
}

// Unbiased bounded integer from uniform 32-bit words. Keep the established
// hash/state transition; reject the small multiply-low remainder instead of
// silently biasing a distinct ordinal toward the first addresses.
uint lfEPIDirectRankInteger(inout uint state, uint count, inout uint words)
{
    uint threshold = (0u - count) % count;
    for (;;)
    {
        state += 0x9e3779b9u;
        ++words;
        uint64_t product = uint64_t(lfEPIDirectHash(state)) * uint64_t(count);
        if (uint(product) >= threshold) return uint(product >> 32);
    }
}

// Floyd's size-K subset of [0,total). No candidate rejection or duplicate
// retries: a collided draw is replaced by the newly introduced ordinal j.
void lfEPIDirectDistinctRanks(uint total, uint capacity, uint target, uint seed, uint round,
    out uint ranks[kLFEPIDirectCapacity], out uint words)
{
    for (uint i = 0u; i < kLFEPIDirectCapacity; ++i) ranks[i] = kLFEPIDirectInvalid;
    words = 0u;
    uint take = min(min(capacity, kLFEPIDirectCapacity), total);
    uint rng = lfEPIDirectHash(seed ^ lfEPIDirectHash(target ^ 0x49524e4bu) ^ lfEPIDirectHash(round ^ 0x524f554eu));
    for (uint i = 0u; i < take; ++i)
    {
        uint j = total - take + i;
        uint draw = lfEPIDirectRankInteger(rng, j + 1u, words);
        bool exists = false;
        for (uint previous = 0u; previous < i; ++previous) exists = exists || ranks[previous] == draw;
        ranks[i] = exists ? j : draw;
    }
    for (uint i = 1u; i < take; ++i)
    {
        uint value = ranks[i], j = i;
        while (j > 0u && ranks[j - 1u] > value) { ranks[j] = ranks[j - 1u]; --j; }
        ranks[j] = value;
    }
}

// Intersect an already bounded interval with low <= coefficient*x+constant <= high.
// Handle the constant/parallel case without a denominator clamp. Compute roots
// directly: incrementing endpoints loses small slopes beside a large constant.
bool lfEPIDirectClip(inout float2 interval, float coefficient, float constant, float2 band)
{
    if (interval.x > interval.y || !all(isfinite(interval)) || !all(isfinite(band))) return false;
    if (!isfinite(coefficient) || !isfinite(constant)) return false;
    if (coefficient == 0.f) return constant >= band.x && constant <= band.y;
    float2 roots = (band - constant) / coefficient;
    // Infinite roots from a tiny finite slope clip safely to the finite panel.
    interval = float2(max(interval.x, min(roots.x, roots.y)), min(interval.y, max(roots.x, roots.y)));
    return interval.x <= interval.y;
}

#ifndef LF_DIRECT_EPI_NOMINAL
#define LF_DIRECT_EPI_NOMINAL 0
#endif
#if LF_DIRECT_EPI_NOMINAL
import LFEPINominal;
#endif
struct LFEPIDirect
{
#if LF_DIRECT_EPI_NOMINAL
    LFEPINominal nominal;
#endif
    uint neighborCount, rowRadius, maxTries, stratifiedTries;
    float viewRadius, residualRadius; // Views and logical-panel pixels, respectively.
    float stripeGuard;              // Layout-time certified outward rounding guard.
    double inversePitch;            // Certified equivalent to the forward division.
    StructuredBuffer<uint> periodRowWords;
    StructuredBuffer<uint> periodMasks;

    LFEPIDirectTarget prepareTarget(LightField lf, float4 guide)
    {
        LFEPIDirectTarget t;
        t.guide = guide;
        t.pitch = lf.params.lineCount; t.n = float(lf.params.viewCount);
        t.sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
        t.width = float(3u * lf.params.frameDim.x);
        t.h = 3.f * guide.w; t.radius = 3.f * residualRadius;
        t.a = t.sign * t.n / t.pitch;
        t.t = t.h / t.pitch - t.sign / t.n;
        t.radiusOverPitch = t.radius / t.pitch;
        t.absAWidth = abs(t.a) * t.width;
        t.coefficient = 1.f - t.h * t.a;
        t.hView = t.h * guide.z;
        t.residualBase = t.width + abs(guide.x) + abs(t.h) * (t.n + abs(guide.z));
        return t;
    }

    LFEPIDirectRow prepareRow(LightField lf, LFEPIDirectTarget t, uint row)
    {
        LFEPIDirectRow r;
        r.row = row;
        precise float tilted = float(double(3u * row) * double(lf.params.tanTilt));
        r.tilted = tilted; r.b = tilted - lf.params.offset;
        r.c = (t.guide.x + r.b - t.hView) / t.pitch - .5f;
        r.firstPeriod = floor((r.b - stripeGuard) / t.pitch);
        r.lastPeriod = floor((t.width - 1.f + r.b + stripeGuard) / t.pitch);
        return r;
    }

    LFEPIDirectBand prepareBand(LFEPIDirectTarget t, float2 views)
    {
        LFEPIDirectBand b;
        b.views = views;
        float2 tv = t.t * views;
        b.low = min(tv.x, tv.y); b.high = max(tv.x, tv.y);
        b.maxAbs = max(abs(tv.x), abs(tv.y));
        // Masks use raw, unreversed unit view bins. Outward padding here only
        // prevents a bin exclusion due to recentering roundoff; exact continuous
        // view and EPI-residual acceptance below are unchanged.
        float2 raw = t.sign * views + .5f * t.n;
        float pad = 0.000001907348633f * (t.n + 1.f);
        b.bins = uint2(clamp(floor(float2(min(raw.x, raw.y) - pad,
            max(raw.x, raw.y) + pad)), 0.f, t.n - 1.f));
        return b;
    }

    float rowOffset(LightField lf, uint row)
    {
        precise float tilted = float(double(3u * row) * double(lf.params.tanTilt));
        precise float b = tilted - lf.params.offset;
        return b;
    }

    void forward(LightField lf, uint stripe, uint row, out float view, out int period)
    {
        precise float tilted = float(double(3u * row) * double(lf.params.tanTilt));
        forwardPrepared(lf, stripe, tilted, view, period);
    }

    void forwardPrepared(LightField lf, uint stripe, float tilted, out float view, out int period)
    {
        // Match LightField.phase()/view() and LFEPISelector.phaseAtStripe().
        precise float sum = float(double(stripe) + double(tilted));
        precise float numerator = float(double(sum) - double(lf.params.offset));
        precise float raw = float(double(numerator) * inversePitch);
        period = int(floor(raw));
        precise float phase = raw - float(period);
        precise float scaled = float(double(lf.params.viewCount) * double(phase));
        precise float value = float(double(scaled) - double(.5f * float(lf.params.viewCount)));
        view = lf.params.reverseViews != 0 ? -value : value;
    }

    bool periodBounds(LightField lf, float4 guide, uint row, float2 views, out int2 periods)
    {
        periods = int2(1, 0);
        if (row >= lf.params.frameDim.y || views.x > views.y || !all(isfinite(guide)) || !all(isfinite(views))) return false;
        LFEPIDirectTarget t = prepareTarget(lf, guide);
        return periodBoundsPrepared(t, prepareRow(lf, t, row), prepareBand(t, views), periods);
    }

    bool periodBoundsPrepared(LFEPIDirectTarget t, LFEPIDirectRow r, LFEPIDirectBand band, out int2 periods)
    {
        periods = int2(1, 0);
        float low = r.c - t.radiusOverPitch + band.low;
        float high = r.c + t.radiusOverPitch + band.high;
        // The affine model approximates the deliberately rounded forward map.
        // Pad its period projection as well as arithmetic cancellation here.
        float guard = stripeGuard / t.pitch + 0.000001907348633f *
            (abs(r.c) + t.radiusOverPitch + band.maxAbs + 1.f);
        // Clamp before integer conversion, including extreme finite depth shears.
        low = max(low - guard, r.firstPeriod);
        high = min(high + guard, r.lastPeriod);
        if (!isfinite(low) || !isfinite(high) || low > high) return false;
        periods = int2(int(ceil(low)), int(floor(high)));
        return periods.x <= periods.y;
    }

    bool stripeBounds(LightField lf, float4 guide, uint row, float2 views, int period, out int2 stripes)
    {
        stripes = int2(1, 0);
        if (row >= lf.params.frameDim.y || views.x > views.y || !all(isfinite(guide)) || !all(isfinite(views))) return false;
        LFEPIDirectTarget t = prepareTarget(lf, guide);
        return stripeBoundsPrepared(t, prepareRow(lf, t, row), views, period, stripes);
    }

    bool stripeBoundsPrepared(LFEPIDirectTarget t, LFEPIDirectRow r, float2 views, int period, out int2 stripes)
    {
        stripes = int2(1, 0);
        float pitch = t.pitch, n = t.n, b0 = r.b, width = t.width;
        float2 interval = float2(max(0.f, pitch * float(period) - b0 - stripeGuard),
            min(width - 1.f, pitch * float(period + 1) - b0 + stripeGuard));
        if (interval.x > interval.y) return false;
        float a = t.a;
        float b = t.sign * n * (b0 / pitch - float(period) - .5f);
        float h = t.h;
        float viewGuard = abs(a) * stripeGuard + 0.000001907348633f *
            (t.absAWidth + abs(b) + n + 1.f);
        if (!lfEPIDirectClip(interval, a, b, views + float2(-viewGuard, viewGuard))) return false;
        float constant = t.hView - t.guide.x - h * b;
        float residualGuard = abs(h) * viewGuard + 0.000001907348633f *
            (t.residualBase + abs(constant) + 1.f);
        float radius = t.radius;
        if (!lfEPIDirectClip(interval, t.coefficient, constant,
            float2(-radius - residualGuard, radius + residualGuard))) return false;
        // Final forward checks remove padding, including the half-open phase edge.
        interval = clamp(interval + float2(-stripeGuard, stripeGuard), 0.f, width - 1.f);
        stripes = int2(int(ceil(interval.x)), int(floor(interval.y)));
        return stripes.x <= stripes.y;
    }

    bool acceptsView(LightField lf, float4 guide, uint row, float2 views, int period, uint stripe, out float view)
    {
        view = 0.f;
        if (row >= lf.params.frameDim.y || stripe >= 3u * lf.params.frameDim.x) return false;
        int actualPeriod;
        forward(lf, stripe, row, view, actualPeriod);
        precise float difference = view - guide.z;
        precise float prediction = (3.f * guide.w) * difference;
        precise float residual = (float(stripe) - guide.x) - prediction;
        return actualPeriod == period && isfinite(view) && isfinite(residual) &&
            view >= views.x && view <= views.y && abs(residual) <= 3.f * residualRadius;
    }

    bool accepts(LightField lf, float4 guide, uint row, float2 views, int period, uint stripe)
    {
        float view;
        return acceptsView(lf, guide, row, views, period, stripe, view);
    }

    uint occupiedWord(uint base, uint words, uint2 bins, uint2 bits, uint word, uint n)
    {
        uint level = uint(firstbithigh(bins.y - bins.x + 1u));
        uint first = level * n + bins.x;
        uint last = level * n + bins.y + 1u - (1u << level);
        uint mask = periodMasks[base + first * words + word] | periodMasks[base + last * words + word];
        if (word == (bits.x >> 5)) mask &= 0xffffffffu << (bits.x & 31u);
        if (word == (bits.y >> 5)) mask &= 0xffffffffu >> (31u - (bits.y & 31u));
        return mask;
    }

    // Uniform rank among the union's occupied periods, not a nearest-period
    // snap. Mask unions contain no duplicate periods when bins overlap.
    bool sampleOccupiedPeriod(LFEPIDirectTarget t, LFEPIDirectRow r, uint2 bins,
        int2 periods, inout uint rng, out int period)
    {
        period = 0;
        int origin = int(floor(r.b / t.pitch)) - 1;
        uint base = periodRowWords[r.row];
        uint n = uint(t.n), levels = uint(firstbithigh(n)) + 1u;
        uint words = (periodRowWords[r.row + 1u] - base) / (n * levels);
        periods = int2(max(periods.x, origin), min(periods.y, origin + int(32u * words) - 1));
        if (periods.x > periods.y) return false;
        uint2 bits = uint2(periods - origin);
        uint firstWord = bits.x >> 5, lastWord = bits.y >> 5;
        // The native preset fits at most four words. Keep the union in four
        // scalar registers so rank selection does not load those words twice.
        // Wide bands/calibrations retain the general two-pass path below.
        if (lastWord - firstWord < 4u)
        {
            uint4 masks = uint4(0u);
            [unroll] for (uint i = 0u; i < 4u; ++i)
                if (firstWord + i <= lastWord)
                    masks[i] = occupiedWord(base, words, bins, bits, firstWord + i, n);
            uint4 counts = countbits(masks);
            uint total = counts.x + counts.y + counts.z + counts.w;
            if (total == 0u) return false;
            uint rank = lfEPIDirectInteger(rng, total);
            uint offset = uint(rank >= counts.x) + uint(rank >= counts.x + counts.y) +
                uint(rank >= counts.x + counts.y + counts.z);
            uint preceding = offset == 0u ? 0u : offset == 1u ? counts.x :
                offset == 2u ? counts.x + counts.y : counts.x + counts.y + counts.z;
            period = origin + int(32u * (firstWord + offset) + lfEPIDirectSelectBit(masks[offset], rank - preceding));
            return true;
        }
        uint count = 0u;
        for (uint word = firstWord; word <= lastWord; ++word)
            count += countbits(occupiedWord(base, words, bins, bits, word, n));
        if (count == 0u) return false;
        uint rank = lfEPIDirectInteger(rng, count);
        for (uint word = firstWord; word <= lastWord; ++word)
        {
            uint mask = occupiedWord(base, words, bins, bits, word, n);
            uint population = countbits(mask);
            if (rank >= population) { rank -= population; continue; }
            period = origin + int(32u * word + lfEPIDirectSelectBit(mask, rank));
            return true;
        }
        return false;
    }

    uint sampleBandPrepared(LightField lf, LFEPIDirectTarget t, LFEPIDirectRow r,
        LFEPIDirectBand band, bool upperExclusive, inout uint rng, out uint rejection)
    {
        rejection = 0u;
        int2 periods;
        if (!periodBoundsPrepared(t, r, band, periods)) { rejection = 1u; return kLFEPIDirectInvalid; }
        int period;
#if LF_DIRECT_EPI_OCCUPIED_PERIODS
        if (!sampleOccupiedPeriod(t, r, band.bins, periods, rng, period)) { rejection = 2u; return kLFEPIDirectInvalid; }
#else
        period = periods.x + int(lfEPIDirectInteger(rng, uint(periods.y - periods.x + 1)));
#endif
        int2 stripes;
        if (!stripeBoundsPrepared(t, r, band.views, period, stripes)) { rejection = 3u; return kLFEPIDirectInvalid; }
        uint stripe = uint(stripes.x) + lfEPIDirectInteger(rng, uint(stripes.y - stripes.x + 1));
        float view; int actualPeriod;
        forwardPrepared(lf, stripe, r.tilted, view, actualPeriod);
        precise float difference = view - t.guide.z;
        precise float prediction = t.h * difference;
        precise float residual = (float(stripe) - t.guide.x) - prediction;
        if (actualPeriod != period || !isfinite(view) || !isfinite(residual) ||
            view < band.views.x || view > band.views.y || abs(residual) > t.radius ||
            (upperExclusive && view >= band.views.y)) { rejection = 4u; return kLFEPIDirectInvalid; }
        return r.row * (3u * lf.params.frameDim.x) + stripe;
    }

    void select(LightField lf, float4 guide, uint target, uint seed, uint round, out uint selected[kLFEPIDirectCapacity])
    {
        // Counters are dead code in rendering. The GPU diagnostic entry point
        // calls selectDetailed and exports them in a separate, untimed dispatch.
        uint counters[8];
#if LF_DIRECT_EPI_NOMINAL
        uint ids[kLFNominalCapacity];
#if LF_EPI_ADJACENT_SPLIT
        // Experimental six-slot split; no radiance-dependent selection/refill.
        // Validated only for viewRadius<=4, rowRadius<=1, neighborCount==6.
        uint broad[kLFNominalCapacity];
        uint adjacentPopulation = nominal.selectStratum(lf, guide, target, seed, round, 3u, uint(viewRadius), rowRadius, residualRadius, 1u, ids);
        uint broadPopulation = nominal.selectStratum(lf, guide, target, seed, round, 3u, uint(viewRadius), rowRadius, residualRadius, 2u, broad);
#if LF_EPI_ADJACENT_SPLIT == 2
        // Capacity-matched control: transfer unused stratum quota before any
        // geometry/transport evaluation. This depends only on pool populations.
        uint adjacentTake = min(3u, adjacentPopulation);
        uint broadTake = min(6u - adjacentTake, broadPopulation);
        adjacentTake = min(6u - broadTake, adjacentPopulation);
        if (adjacentTake != 3u)
            nominal.selectStratum(lf, guide, target, seed, round, adjacentTake, uint(viewRadius), rowRadius, residualRadius, 1u, ids);
        if (broadTake != 3u)
            nominal.selectStratum(lf, guide, target, seed, round, broadTake, uint(viewRadius), rowRadius, residualRadius, 2u, broad);
        for (uint i = 0u; i < kLFEPIDirectCapacity; ++i)
            selected[i] = i < adjacentTake ? ids[i] : i < adjacentTake + broadTake ? broad[i-adjacentTake] : kLFEPIDirectInvalid;
#else
        for (uint i = 0u; i < kLFEPIDirectCapacity; ++i)
            selected[i] = i < 3u ? ids[i] : i < 6u ? broad[i-3u] : kLFEPIDirectInvalid;
#endif
#else
        nominal.select(lf, guide, target, seed, round, neighborCount, uint(viewRadius), rowRadius, residualRadius, ids);
        for(uint i=0u;i<kLFEPIDirectCapacity;++i) selected[i]=i<8u ? ids[i] : kLFEPIDirectInvalid;
#endif
#elif LF_DIRECT_EPI_RANDOM_ORDER
        selectRandomOrder(lf, guide, target, seed, round, selected, counters);
#elif LF_DIRECT_EPI_CELLS
        selectCells(lf, guide, target, seed, round, selected, counters);
#elif LF_DIRECT_EPI_INTERVAL_RANKS
        selectIntervalRanks(lf, guide, target, seed, round, selected, counters);
#elif LF_DIRECT_EPI_ENUMERATE
        selectEnumerated(lf, guide, target, seed, round, selected, counters);
#else
        selectDetailed(lf, guide, target, seed, round, selected, counters);
#endif
    }

    // 0 = certainly rejected, 1 = certainly eligible, 2 = exact check needed.
    // The conservative analytic cell bounds provide completeness. This cheap
    // interior certificate never changes the calibrated map or the guide.
    // FP32 sum/numerator match the rounded FP64 operations in forwardPrepared.
    // Replacing its certified FP64 reciprocal multiplication with FP32 has at
    // approximately three unit roundoffs of relative error (reciprocal
    // conversion, fast multiplication, authoritative final rounding), plus
    // second-order terms. The fourth unit roundoff plus additive
    // headroom encloses both rounded interval endpoints. Extremely small/large
    // values use the exact path rather than relying on denormal/overflow rules.
    uint cellClassify(LightField lf, LFEPIDirectTarget t, LFEPIDirectRow r,
        float2 views, int period, uint stripe)
    {
        precise float sum = float(stripe) + r.tilted;
        precise float numerator = sum - lf.params.offset;
        precise float reciprocal = float(inversePitch);
        precise float raw = numerator * reciprocal;
        if (!isfinite(raw) || !isfinite(reciprocal) || !isfinite(sum) || !isfinite(numerator) ||
            reciprocal < 1e-20f || reciprocal > 1e20f || abs(numerator) < 1e-20f ||
            abs(sum) < 1e-20f || t.n > 16777216.f || abs(raw) < 1e-20f || abs(raw) >= 4194304.f) return 2u;
        // 2^-22 = 4u. The additive one pays for endpoint rounding even at
        // zero-crossing/negative periods; an extra outward ULP closes the bound.
        precise float error = 0.0000002384185791015625f * (abs(raw) + 1.f);
        precise float low = raw - error;
        precise float high = raw + error;
        // Avoid signed-zero/FTZ ambiguity in the outward-ULP operation.
        if (low <= 0.f && high >= 0.f) return 2u;
        low = asfloat(asuint(low) + (low > 0.f ? 0xffffffffu : 1u));
        high = asfloat(asuint(high) + (high >= 0.f ? 1u : 0xffffffffu));
        if (!isfinite(low) || !isfinite(high)) return 2u;
        int first = int(floor(low)), last = int(floor(high));
        if (period < first || period > last) return 0u;
        if (first != period || last != period) return 2u;

        // All following operations are monotone, explicitly rounded FP32
        // counterparts of forwardPrepared/EXACT_ACCEPT. They enclose the exact
        // discrete view and residual without dividing by 1-h*s. Parallel EPI
        // lines therefore need no special denominator or arbitrary guard.
        precise float phaseLow = low - float(period);
        precise float phaseHigh = high - float(period);
        precise float scaledLow = t.n * phaseLow;
        precise float scaledHigh = t.n * phaseHigh;
        precise float valueLow = scaledLow - .5f * t.n;
        precise float valueHigh = scaledHigh - .5f * t.n;
        float vLow = t.sign > 0.f ? valueLow : -valueHigh;
        float vHigh = t.sign > 0.f ? valueHigh : -valueLow;
        precise float differenceLow = vLow - t.guide.z;
        precise float differenceHigh = vHigh - t.guide.z;
        precise float p0 = t.h * differenceLow;
        precise float p1 = t.h * differenceHigh;
        precise float spatial = float(stripe) - t.guide.x;
        precise float residualLow = spatial - max(p0, p1);
        precise float residualHigh = spatial - min(p0, p1);
        if (!isfinite(residualLow) || !isfinite(residualHigh)) return 2u;
        if (vHigh < views.x || vLow > views.y || residualHigh < -t.radius || residualLow > t.radius) return 0u;
        if (vLow >= views.x && vHigh <= views.y && residualLow >= -t.radius && residualHigh <= t.radius) return 1u;
        return 2u;
    }

    void selectCells(LightField lf, float4 guide, uint target, uint seed, uint round,
        out uint selected[kLFEPIDirectCapacity], out uint counters[8])
    {
        // Periods, nonempty cells, exact forwards, exact rejects, certified
        // accepts, eligible count, selected count, eligible-address hash sum.
        // Counters are removed by dead-code elimination in production/profile.
        for (uint i = 0u; i < kLFEPIDirectCapacity; ++i) selected[i] = kLFEPIDirectInvalid;
        for (uint i = 0u; i < 8u; ++i) counters[i] = 0u;
        uint capacity = min(neighborCount, kLFEPIDirectCapacity);
        if (capacity == 0u || !all(isfinite(guide))) return;
        float halfViews = .5f * float(lf.params.viewCount);
        float2 views = float2(max(-halfViews, guide.z-viewRadius), min(halfViews, guide.z+viewRadius));
        if (!(views.y > views.x)) return;
        int firstRow = max(0, int(floor(guide.y+.5f))-int(rowRadius));
        int lastRow = min(int(lf.params.frameDim.y)-1, int(floor(guide.y+.5f))+int(rowRadius));
        LFEPIDirectTarget t = prepareTarget(lf, guide);
        LFEPIDirectBand band = prepareBand(t, views);
        uint rng = lfEPIDirectHash(seed ^ lfEPIDirectHash(target ^ 0x454e554du) ^ lfEPIDirectHash(round ^ 0x524f554eu));
        uint eligible = 0u;
        for (int row = firstRow; row <= lastRow; ++row)
        {
            LFEPIDirectRow r = prepareRow(lf, t, uint(row));
            int2 periods;
            if (!periodBoundsPrepared(t, r, band, periods)) continue;
            for (int period = periods.x; period <= periods.y; ++period)
            {
                ++counters[0];
                int2 stripes;
                if (!stripeBoundsPrepared(t, r, views, period, stripes)) continue;
                ++counters[1];
                for (int stripe = stripes.x; stripe <= stripes.y; ++stripe)
                {
                    uint id = uint(row)*(3u*lf.params.frameDim.x)+uint(stripe);
                    if (id == target) continue;
                    uint state = cellClassify(lf, t, r, views, period, uint(stripe));
                    if (state == 0u) continue;
                    if (state == 2u)
                    {
                        ++counters[2];
                        float view; int actualPeriod;
                        forwardPrepared(lf, uint(stripe), r.tilted, view, actualPeriod);
                        precise float difference = view-guide.z;
                        precise float prediction = t.h*difference;
                        precise float residual = (float(stripe)-guide.x)-prediction;
                        if (actualPeriod != period || !isfinite(view) || !isfinite(residual) ||
                            view < views.x || view > views.y || abs(residual) > t.radius)
                        { ++counters[3]; continue; }
                    }
                    else ++counters[4];
                    ++eligible;
                    counters[7] += lfEPIDirectHash(id);
                    // Identical order, RNG domain, draws and integer mapping to
                    // selectEnumerated. Exact checks never consume randomness.
                    uint slot = eligible <= capacity ? eligible-1u : lfEPIDirectInteger(rng, eligible);
                    if (slot < capacity) selected[slot] = id;
                }
            }
        }
        counters[5] = eligible; counters[6] = min(capacity, eligible);
        for (uint i = 1u; i < capacity; ++i)
        {
            uint value = selected[i], j = i;
            while (j > 0u && selected[j-1u] > value) { selected[j] = selected[j-1u]; --j; }
            selected[j] = value;
        }
    }

    // Experimental counted conservative tickets, visited in uniform random order.
    // These counters are diagnostic only: periods, intervals, membership tests,
    // authoritative forwards, random draws, interval overflow, draw overflow, fill.
    bool randomTicketEligible(LightField lf, LFEPIDirectTarget t, LFEPIDirectRow r,
        float2 views, int period, uint stripe, uint target, inout uint counters[8])
    {
        if (r.row * (3u * lf.params.frameDim.x) + stripe == target) return false;
        ++counters[2];
        uint state = cellClassify(lf, t, r, views, period, stripe);
        if (state != 2u) return state == 1u;
        ++counters[3];
        float view; int owner;
        forwardPrepared(lf, stripe, r.tilted, view, owner);
        precise float difference = view - t.guide.z;
        precise float prediction = t.h * difference;
        precise float residual = (float(stripe) - t.guide.x) - prediction;
        return owner == period && isfinite(view) && isfinite(residual) &&
            view >= views.x && view <= views.y && abs(residual) <= t.radius;
    }

    // Algorithm R over ONLY unvisited tickets. Retain the accepted permutation
    // prefix; rejected draws must also be excluded. No retry-induced underfill.
    void randomRemainder(LightField lf, LFEPIDirectTarget t, float2 views, LFEPIDirectBand band,
        int firstRow, int lastRow, uint target, uint capacity, uint keep,
        uint visited[LF_DIRECT_RANDOM_DRAWS], uint drawn, inout uint rng,
        inout uint selected[kLFEPIDirectCapacity], inout uint counters[8])
    {
        uint ordinal = 0u, cursor = 0u, eligible = 0u, words = 0u;
        for (int row = firstRow; row <= lastRow; ++row)
        {
            LFEPIDirectRow r = prepareRow(lf, t, uint(row));
            int2 periods;
            if (!periodBoundsPrepared(t, r, band, periods)) continue;
            for (int period = periods.x; period <= periods.y; ++period)
            {
                ++counters[0];
                int2 stripes;
                if (!stripeBoundsPrepared(t, r, views, period, stripes)) continue;
                ++counters[1];
                for (int stripe = stripes.x; stripe <= stripes.y; ++stripe)
                {
                    uint ticket = ordinal++;
                    if (cursor < drawn && visited[cursor] == ticket) { ++cursor; continue; }
                    if (!randomTicketEligible(lf, t, r, views, period, uint(stripe), target, counters)) continue;
                    ++eligible;
                    uint slot = eligible <= capacity - keep ? eligible - 1u : lfEPIDirectRankInteger(rng, eligible, words);
                    if (slot < capacity - keep) selected[keep + slot] = uint(row) * (3u * lf.params.frameDim.x) + uint(stripe);
                }
            }
        }
        counters[7] = keep + min(capacity - keep, eligible);
    }

    void selectRandomOrderLimited(LightField lf, float4 guide, uint target, uint seed, uint round,
        uint stripeLimit, uint drawLimit, out uint selected[kLFEPIDirectCapacity], out uint counters[8])
    {
        for (uint i = 0u; i < kLFEPIDirectCapacity; ++i) selected[i] = kLFEPIDirectInvalid;
        for (uint i = 0u; i < 8u; ++i) counters[i] = 0u;
        uint capacity = min(neighborCount, kLFEPIDirectCapacity);
        if (capacity == 0u || !all(isfinite(guide))) return;
        float halfViews = .5f * float(lf.params.viewCount);
        float2 views = float2(max(-halfViews, guide.z - viewRadius), min(halfViews, guide.z + viewRadius));
        if (!(views.y > views.x)) return;
        int firstRow = max(0, int(floor(guide.y + .5f)) - int(rowRadius));
        int lastRow = min(int(lf.params.frameDim.y) - 1, int(floor(guide.y + .5f)) + int(rowRadius));
        LFEPIDirectTarget t = prepareTarget(lf, guide);
        LFEPIDirectBand band = prepareBand(t, views);
        uint rng = lfEPIDirectHash(seed ^ lfEPIDirectHash(target ^ 0x52414e44u) ^ lfEPIDirectHash(round ^ 0x524f554eu));
        // Base physical ID, claimed period, exclusive prefix ticket count.
        uint3 intervals[LF_DIRECT_RANDOM_STRIPES];
        uint visited[LF_DIRECT_RANDOM_DRAWS];
        for (uint i = 0u; i < LF_DIRECT_RANDOM_DRAWS; ++i) visited[i] = kLFEPIDirectInvalid;
        uint count = 0u, total = 0u, drawn = 0u, keep = 0u, words = 0u;
        bool overflow = false;
        stripeLimit = min(stripeLimit, uint(LF_DIRECT_RANDOM_STRIPES));
        drawLimit = min(drawLimit, uint(LF_DIRECT_RANDOM_DRAWS));
        for (int row = firstRow; row <= lastRow && !overflow; ++row)
        {
            LFEPIDirectRow r = prepareRow(lf, t, uint(row));
            int2 periods;
            if (!periodBoundsPrepared(t, r, band, periods)) continue;
            for (int period = periods.x; period <= periods.y; ++period)
            {
                ++counters[0];
                int2 stripes;
                if (!stripeBoundsPrepared(t, r, views, period, stripes)) continue;
                ++counters[1];
                uint length = uint(stripes.y - stripes.x + 1);
                if (count == stripeLimit || length > 0xffffffffu - total) { overflow = true; break; }
                total += length;
                intervals[count++] = uint3(uint(row) * (3u * lf.params.frameDim.x) + uint(stripes.x), asuint(period), total);
            }
        }
        if (overflow)
        {
            counters[5] = 1u;
            randomRemainder(lf, t, views, band, firstRow, lastRow, target, capacity, 0u,
                visited, 0u, rng, selected, counters);
        }
        else
        {
            while (keep < capacity && drawn < total && drawn < drawLimit)
            {
                uint rank = lfEPIDirectRankInteger(rng, total - drawn, words);
                // Select the rank-th unvisited ticket. Sorted exclusion list is
                // a bounded small-array implementation, not an O(1) dictionary.
                for (uint j = 0u; j < drawn; ++j) if (visited[j] <= rank) ++rank;
                uint pos = drawn;
                while (pos > 0u && visited[pos - 1u] > rank) { visited[pos] = visited[pos - 1u]; --pos; }
                visited[pos] = rank; ++drawn; ++counters[4];
                uint lo = 0u, hi = count;
                while (lo < hi)
                {
                    uint mid = (lo + hi) >> 1u;
                    if (intervals[mid].z <= rank) lo = mid + 1u; else hi = mid;
                }
                uint preceding = lo == 0u ? 0u : intervals[lo - 1u].z;
                uint id = intervals[lo].x + rank - preceding;
                uint row = id / (3u * lf.params.frameDim.x), stripe = id % (3u * lf.params.frameDim.x);
                LFEPIDirectRow r = prepareRow(lf, t, row);
                if (randomTicketEligible(lf, t, r, views, asint(intervals[lo].y), stripe, target, counters)) selected[keep++] = id;
            }
            counters[7] = keep;
            if (keep < capacity && drawn < total)
            {
                counters[6] = 1u;
                randomRemainder(lf, t, views, band, firstRow, lastRow, target, capacity, keep,
                    visited, drawn, rng, selected, counters);
            }
        }
        for (uint i = 1u; i < capacity; ++i)
        {
            uint value = selected[i], j = i;
            while (j > 0u && selected[j - 1u] > value) { selected[j] = selected[j - 1u]; --j; }
            selected[j] = value;
        }
    }

    void selectRandomOrder(LightField lf, float4 guide, uint target, uint seed, uint round,
        out uint selected[kLFEPIDirectCapacity], out uint counters[8])
    {
        selectRandomOrderLimited(lf, guide, target, seed, round, LF_DIRECT_RANDOM_STRIPES,
            LF_DIRECT_RANDOM_DRAWS, selected, counters);
    }

    // Exact eligibility mask for a block of at most 32 consecutive stripes.
    // The forward map is monotone inside one authoritative period. Rounded
    // subtraction/multiplication are monotone too. Bounding the two residual
    // operands independently therefore encloses every discrete residual, even
    // near parallelism where the residual itself need not be monotone.
    // Ambiguous blocks use exact discrete checks; no endpoint-only assumption.
    uint intervalRankMask(LightField lf, LFEPIDirectTarget t, LFEPIDirectRow r, float2 views,
        int period, int first, int last, uint target, inout uint evaluations, inout uint dense, inout uint verified)
    {
        float v0, v1; int p0, p1;
        forwardPrepared(lf, uint(first), r.tilted, v0, p0); ++evaluations;
        if (first == last) { v1 = v0; p1 = p0; }
        else { forwardPrepared(lf, uint(last), r.tilted, v1, p1); ++evaluations; }
        precise float d0 = v0 - t.guide.z;
        precise float d1 = v1 - t.guide.z;
        precise float product0 = t.h * d0;
        precise float product1 = t.h * d1;
        precise float spatial0 = float(first) - t.guide.x;
        precise float spatial1 = float(last) - t.guide.x;
        precise float low = spatial0 - max(product0, product1);
        precise float high = spatial1 - min(product0, product1);
        uint count = uint(last - first + 1), mask = 0u;
        if (p0 == period && p1 == period && isfinite(low) && isfinite(high) &&
            min(v0, v1) >= views.x && max(v0, v1) <= views.y && low >= -t.radius && high <= t.radius)
        {
            mask = count == 32u ? 0xffffffffu : (1u << count) - 1u;
            ++dense;
        }
        else
        {
            for (uint bit = 0u; bit < count; ++bit)
            {
                int stripe = first + int(bit);
                float v; int owner;
                if (stripe == first) { v = v0; owner = p0; }
                else if (stripe == last) { v = v1; owner = p1; }
                else { forwardPrepared(lf, uint(stripe), r.tilted, v, owner); ++evaluations; }
                ++verified;
                precise float difference = v - t.guide.z;
                precise float prediction = t.h * difference;
                precise float residual = (float(stripe) - t.guide.x) - prediction;
                if (owner == period && isfinite(v) && isfinite(residual) &&
                    v >= views.x && v <= views.y && abs(residual) <= t.radius) mask |= 1u << bit;
            }
        }
        uint base = r.row * (3u * lf.params.frameDim.x) + uint(first);
        if (target >= base && target - base < count) mask &= ~(1u << (target - base));
        return mask;
    }

    // Two bounded-by-domain passes with O(K) storage, not a capped segment list:
    // count exact interval populations, draw distinct global ranks, then map
    // those ranks to addresses. Geometry is immutable between the two passes.
    void selectIntervalRanks(LightField lf, float4 guide, uint target, uint seed, uint round,
        out uint selected[kLFEPIDirectCapacity], out uint counters[8])
    {
        // Across both passes: period visits, blocks, forward evaluations, dense
        // blocks, individually verified stripes; then eligible, selected, RNG words.
        for (uint i = 0u; i < kLFEPIDirectCapacity; ++i) selected[i] = kLFEPIDirectInvalid;
        for (uint i = 0u; i < 8u; ++i) counters[i] = 0u;
        uint capacity = min(neighborCount, kLFEPIDirectCapacity);
        if (capacity == 0u || !all(isfinite(guide))) return;
        float halfViews = .5f * float(lf.params.viewCount);
        float2 views = float2(max(-halfViews, guide.z - viewRadius), min(halfViews, guide.z + viewRadius));
        if (!(views.y > views.x)) return;
        int firstRow = max(0, int(floor(guide.y + .5f)) - int(rowRadius));
        int lastRow = min(int(lf.params.frameDim.y) - 1, int(floor(guide.y + .5f)) + int(rowRadius));
        LFEPIDirectTarget t = prepareTarget(lf, guide);
        LFEPIDirectBand band = prepareBand(t, views);
        uint ranks[kLFEPIDirectCapacity], words = 0u, nextRank = 0u, take = 0u;
        for (uint pass = 0u; pass < 2u; ++pass)
        {
            uint preceding = 0u;
            for (int row = firstRow; row <= lastRow; ++row)
            {
                LFEPIDirectRow r = prepareRow(lf, t, uint(row));
                int2 periods;
                if (!periodBoundsPrepared(t, r, band, periods)) continue;
                for (int period = periods.x; period <= periods.y; ++period)
                {
                    ++counters[0];
                    int2 stripes;
                    if (!stripeBoundsPrepared(t, r, views, period, stripes)) continue;
                    for (int first = stripes.x; first <= stripes.y; first += 32)
                    {
                        ++counters[1];
                        uint mask = intervalRankMask(lf, t, r, views, period, first, min(first + 31, stripes.y),
                            target, counters[2], counters[3], counters[4]);
                        uint count = countbits(mask);
                        if (pass != 0u)
                        {
                            while (nextRank < take && ranks[nextRank] < preceding + count)
                            {
                                uint stripe = uint(first) + lfEPIDirectSelectBit(mask, ranks[nextRank] - preceding);
                                selected[nextRank++] = uint(row) * (3u * lf.params.frameDim.x) + stripe;
                            }
                            if (nextRank == take) { counters[6] = nextRank; return; }
                        }
                        preceding += count;
                    }
                }
            }
            if (pass == 0u)
            {
                counters[5] = preceding;
                take = min(capacity, preceding);
                if (take == 0u) return;
                lfEPIDirectDistinctRanks(preceding, capacity, target, seed, round, ranks, words);
                counters[7] = words;
            }
        }
        counters[6] = nextRank;
    }

    // Enumerate conservative intervals, verify each address, then Algorithm R.
    // Fixed O(K) storage, no segment cap, and no retries after choosing a rank.
    // Exact period ownership makes overlapping guarded intervals disjoint.
    void selectEnumerated(LightField lf, float4 guide, uint target, uint seed, uint round,
        out uint selected[kLFEPIDirectCapacity], out uint counters[8])
    {
        // projected periods, nonempty intervals, tested stripes, forward rejects,
        // self, eligible addresses, retained addresses, eligible-address hash sum.
        for (uint i = 0u; i < kLFEPIDirectCapacity; ++i) selected[i] = kLFEPIDirectInvalid;
        for (uint i = 0u; i < 8u; ++i) counters[i] = 0u;
        uint capacity = min(neighborCount, kLFEPIDirectCapacity);
        if (capacity == 0u || !all(isfinite(guide))) return;
        float halfViews = .5f * float(lf.params.viewCount);
        float2 views = float2(max(-halfViews, guide.z - viewRadius), min(halfViews, guide.z + viewRadius));
        if (!(views.y > views.x)) return;
        int firstRow = max(0, int(floor(guide.y + .5f)) - int(rowRadius));
        int lastRow = min(int(lf.params.frameDim.y) - 1, int(floor(guide.y + .5f)) + int(rowRadius));
        LFEPIDirectTarget t = prepareTarget(lf, guide);
        LFEPIDirectBand band = prepareBand(t, views);
        uint rng = lfEPIDirectHash(seed ^ lfEPIDirectHash(target ^ 0x454e554du) ^ lfEPIDirectHash(round ^ 0x524f554eu));
        uint eligible = 0u;
        for (int row = firstRow; row <= lastRow; ++row)
        {
            LFEPIDirectRow r = prepareRow(lf, t, uint(row));
            int2 periods;
            if (!periodBoundsPrepared(t, r, band, periods)) continue;
            for (int period = periods.x; period <= periods.y; ++period)
            {
                ++counters[0];
                int2 stripes;
                if (!stripeBoundsPrepared(t, r, views, period, stripes)) continue;
                ++counters[1];
                for (int stripe = stripes.x; stripe <= stripes.y; ++stripe)
                {
                    ++counters[2];
                    float view; int actualPeriod;
                    forwardPrepared(lf, uint(stripe), r.tilted, view, actualPeriod);
                    precise float difference = view - guide.z;
                    precise float prediction = t.h * difference;
                    precise float residual = (float(stripe) - guide.x) - prediction;
                    if (actualPeriod != period || !isfinite(view) || !isfinite(residual) ||
                        view < views.x || view > views.y || abs(residual) > t.radius)
                    { ++counters[3]; continue; }
                    uint candidate = uint(row) * (3u * lf.params.frameDim.x) + uint(stripe);
                    if (candidate == target) { ++counters[4]; continue; }
                    ++eligible;
                    counters[7] += lfEPIDirectHash(candidate);
                    uint slot = eligible <= capacity ? eligible - 1u : lfEPIDirectInteger(rng, eligible);
                    if (slot < capacity) selected[slot] = candidate;
                }
            }
        }
        counters[5] = eligible;
        counters[6] = min(capacity, eligible);
        // Canonical merge order; round randomisation changes the subset, not
        // merely its ordering. Invalid slots sort after all physical addresses.
        for (uint i = 1u; i < capacity; ++i)
        {
            uint value = selected[i], j = i;
            while (j > 0u && selected[j - 1u] > value) { selected[j] = selected[j - 1u]; --j; }
            selected[j] = value;
        }
    }

    void selectDetailed(LightField lf, float4 guide, uint target, uint seed, uint round,
        out uint selected[kLFEPIDirectCapacity], out uint counters[8])
    {
        // attempts, empty period range, empty mask, empty stripe interval,
        // exact-forward rejection, self, duplicate, accepted.
        for (uint i = 0u; i < kLFEPIDirectCapacity; ++i) selected[i] = kLFEPIDirectInvalid;
        for (uint i = 0u; i < 8u; ++i) counters[i] = 0u;
        uint capacity = min(neighborCount, kLFEPIDirectCapacity);
        if (capacity == 0u || !all(isfinite(guide))) return;
        float halfViews = .5f * float(lf.params.viewCount);
        float2 fullViews = float2(max(-halfViews, guide.z - viewRadius), min(halfViews, guide.z + viewRadius));
        if (!(fullViews.y > fullViews.x)) return;
        int centerRow = int(floor(guide.y + .5f));
        int firstRow = max(0, centerRow - int(rowRadius));
        int lastRow = min(int(lf.params.frameDim.y) - 1, centerRow + int(rowRadius));
        if (firstRow > lastRow) return;
        LFEPIDirectTarget prepared = prepareTarget(lf, guide);
        LFEPIDirectBand fullBand = prepareBand(prepared, fullViews);
        // The default three-row neighbourhood repeatedly revisits the same
        // rows. Explicit scalar row states avoid an indexed local array/spill.
        // Larger row radii retain on-demand preparation with identical draws.
        bool cacheRows = lastRow - firstRow < 3;
        LFEPIDirectRow row0 = (LFEPIDirectRow)0, row1 = (LFEPIDirectRow)0, row2 = (LFEPIDirectRow)0;
        if (cacheRows)
        {
            row0 = prepareRow(lf, prepared, uint(firstRow));
            row1 = prepareRow(lf, prepared, uint(min(firstRow + 1, lastRow)));
            row2 = prepareRow(lf, prepared, uint(min(firstRow + 2, lastRow)));
        }
        uint base = lfEPIDirectHash(seed ^ lfEPIDirectHash(target ^ 0x45504449u) ^ lfEPIDirectHash(round ^ 0x524f554eu));
        uint permutation = base;
        uint rotation = lfEPIDirectInteger(permutation, capacity);
        bool reverse = lfEPIDirectInteger(permutation, 2u) != 0u;
        uint count = 0u;
        for (uint slot = 0; slot < capacity; ++slot)
        {
            // A random cyclic permutation/reflection visits every view stratum.
            uint stratum = (slot + rotation) % capacity;
            if (reverse) stratum = capacity - 1u - stratum;
            float2 assigned = lerp(fullViews.x, fullViews.y, float2(stratum, stratum + 1u) / float(capacity));
            LFEPIDirectBand assignedBand = prepareBand(prepared, assigned);
            for (uint attempt = 0; attempt < maxTries; ++attempt)
            {
                ++counters[0];
                uint rng = lfEPIDirectHash(base ^ lfEPIDirectHash(slot + 0x534c4f54u) ^ lfEPIDirectHash(attempt + 0x54525921u));
                bool stratified = attempt < stratifiedTries;
                uint row = uint(firstRow) + lfEPIDirectInteger(rng, uint(lastRow - firstRow + 1));
                LFEPIDirectRow preparedRow;
                if (cacheRows) preparedRow = row == uint(firstRow) ? row0 : row == uint(firstRow + 1) ? row1 : row2;
                else preparedRow = prepareRow(lf, prepared, row);
                uint rejection;
                uint candidate = sampleBandPrepared(lf, prepared, preparedRow, stratified ? assignedBand : fullBand,
                    stratified && stratum + 1u < capacity, rng, rejection);
                if (candidate == kLFEPIDirectInvalid) { ++counters[rejection]; continue; }
                if (candidate == target) { ++counters[5]; continue; }
                bool duplicate = false;
                for (uint previous = 0; previous < count; ++previous) duplicate = duplicate || selected[previous] == candidate;
                if (duplicate) { ++counters[6]; continue; }
                selected[count++] = candidate;
                ++counters[7];
                break;
            }
        }
    }
};

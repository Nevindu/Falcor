// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFEPIDirect;
import ReSTIRPathTracing.LightField;

LightField gLF;
LFEPIDirect gDirect;
RWStructuredBuffer<uint4> result;
RWByteAddressBuffer errors;
uint gCount;
uint gWorkCount;
RWStructuredBuffer<uint> profileIDs;
StructuredBuffer<float4> replayGuides;
StructuredBuffer<uint4> replayKeys;

bool occupiedSupport(LFEPIDirect direct, float4 guide, uint row, float2 views, int period)
{
#if LF_DIRECT_EPI_OCCUPIED_PERIODS
    LFEPIDirectTarget t = direct.prepareTarget(gLF, guide);
    LFEPIDirectRow r = direct.prepareRow(gLF, t, row);
    LFEPIDirectBand b = direct.prepareBand(t, views);
    uint rng = 0; int selected;
    return direct.sampleOccupiedPeriod(t, r, b.bins, int2(period, period), rng, selected) && selected == period;
#else
    return true;
#endif
}

uint testHash(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; return x ^ (x >> 16);
}

// Independently reconstruct the period from the staged forward calibration.
// This deliberately does not call the new module's affine inverse.
int forwardPeriod(uint stripe, uint row)
{
    precise float tilted = float(double(3u * row) * double(gLF.params.tanTilt));
    precise float sum = float(double(stripe) + double(tilted));
    precise float numerator = float(double(sum) - double(gLF.params.offset));
#if FALCOR_D3D12
    precise float approximate = numerator / gLF.params.lineCount;
    precise double residual = double(numerator) - double(approximate) * double(gLF.params.lineCount);
    precise float raw = float(double(approximate) + residual / double(gLF.params.lineCount));
#else
    precise float raw = float(double(numerator) / double(gLF.params.lineCount));
#endif
    return int(floor(raw));
}

float probeShear(uint t)
{
    float sign = gLF.params.reverseViews != 0 ? -1.f : 1.f;
    float pole = gLF.params.lineCount / (3.f * sign * float(gLF.params.viewCount));
    switch (t % 12u)
    {
    case 0: return 0.f;
    case 1: return .1f;
    case 2: return -.1f;
    case 3: return 1.f;
    case 4: return -1.f;
    case 5: return 10.f;
    case 6: return -10.f;
    case 7: return pole;
    case 8: return asfloat(asuint(pole) + 1u);
    case 9: return asfloat(asuint(pole) - 1u);
    case 10: return 100.f;
    default: return -100.f;
    }
}

[numthreads(64, 1, 1)]
void intervalOracle(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    uint width = 3u * gLF.params.frameDim.x;
    uint row = t % 4u == 0u ? 0u : t % 4u == 1u ? gLF.params.frameDim.y / 2u :
        t % 4u == 2u ? gLF.params.frameDim.y - 1u : testHash(t + 151u) % gLF.params.frameDim.y;
    uint stripe = t % 4u == 0u ? 0u : t % 4u == 1u ? width / 2u :
        t % 4u == 2u ? width - 1u : testHash(t + 713u) % width;
    if (t % 31u == 0u)
    {
        // A measured large affine/forward discrepancy in native calibration.
        row = min(2447u, gLF.params.frameDim.y - 1u);
        stripe = min(3794u, width - 1u);
    }
    float view = gLF.view(uint2(stripe / 3u, row), stripe % 3u);
    float4 guide = float4(float(stripe), float(row), view, probeShear(t));
    LFEPIDirect direct = gDirect;
    const float radii[7] = {0.f, .00005f, .01f, .25f, 1.f, 3.f, 10.f};
    direct.residualRadius = radii[(t / 12u) % 7u];
    const float widths[6] = {.00005f, .001f, .1f, 1.f, 8.f, 1000.f};
    float extent = widths[(t / 84u) % 6u];
    float halfViews = .5f * float(gLF.params.viewCount);
    float2 views = clamp(float2(view - extent, view + extent), -halfViews, halfViews);
    // Exact boundary probes include the anchor at a stratum endpoint.
    if (t % 5u == 0u) views.x = view;
    if (t % 7u == 0u) views.y = view;

    int2 periods;
    bool hasPeriods = direct.periodBounds(gLF, guide, row, views, periods);
    uint missing = 0, disagreement = 0, eligible = 0;
    for (uint k = 0; k < width; ++k)
    {
        float v = gLF.view(uint2(k / 3u, row), k % 3u);
        float residual = float(k) - guide.x - (3.f * guide.w) * (v - guide.z);
        bool expected = v >= views.x && v <= views.y && abs(residual) <= 3.f * direct.residualRadius;
        int period = forwardPeriod(k, row);
        bool accepted = direct.accepts(gLF, guide, row, views, period, k);
        disagreement += uint(accepted != expected);
        disagreement += uint(direct.accepts(gLF, guide, row, views, period + 1, k));
        disagreement += uint(direct.accepts(gLF, guide, row, views, period - 1, k));
        if (!expected) continue;
        ++eligible;
        missing += uint(!occupiedSupport(direct, guide, row, views, period));
        missing += uint(!hasPeriods || period < periods.x || period > periods.y);
        int2 stripes;
        bool hasStripes = direct.stripeBounds(gLF, guide, row, views, period, stripes);
        missing += uint(!hasStripes || int(k) < stripes.x || int(k) > stripes.y);
    }
    result[t] = uint4(missing, disagreement, eligible, 0);
}

[numthreads(64, 1, 1)]
void clipOracle(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    const float slopes[9] = {0.f, 1.f, -1.f, 1e-8f, -1e-8f, 1e8f, -1e8f, .25f, -4.f};
    float slope = slopes[t % 9u];
    float offset = float(int((t / 9u) % 9u) - 4) * .25f;
    float2 original = t % 3u == 0u ? float2(-10.f, 10.f) :
        t % 3u == 1u ? float2(0.f, 0.f) : float2(3.f, 7.f);
    float point = float(int(testHash(t + 114u) % 49u) - 24) * .5f;
    float center = slope * point + offset;
    float radius = t % 4u == 0u ? 0.f : t % 4u == 1u ? abs(slope) * 1.25f : t % 4u == 2u ? 1.f : 1e-7f;
    float2 band = float2(center - radius, center + radius);
    if (t < 2u)
    {
        // Rounded endpoint-increment updates can incorrectly lose x=0 here.
        slope = t == 0u ? 1e-8f : -1e-8f;
        offset = 1.f; original = float2(-10.f, 10.f); band = float2(1.f, 1.f);
    }
    float2 interval = original;
    bool valid = lfEPIDirectClip(interval, slope, offset, band);
    uint failures = 0;
    // Independent membership enumeration verifies both signs and exact-zero
    // slopes, including one-point intersections and nearly parallel bands.
    for (int j = -40; j <= 40; ++j)
    {
        double x = double(j) * .25;
        double f = double(slope) * x + double(offset);
        bool expected = x >= double(original.x) && x <= double(original.y) &&
            f >= double(band.x) && f <= double(band.y);
        bool actual = valid && x >= double(interval.x) && x <= double(interval.y);
        // Roundoff at the boundary of the returned FP32 interval is allowed;
        // points farther than a few ULPs must have exactly matching membership.
        double margin = 4e-6 * max(1., abs(x));
        bool nearBoundary = valid && (abs(x - double(interval.x)) <= margin || abs(x - double(interval.y)) <= margin);
        // Near-parallel cancellation may make a conservative interval wider;
        // final forward acceptance removes those extras. It must never remove
        // an actual member. Ordinary slopes must also have tight membership.
        bool mismatch = expected && !actual || (!expected && actual && abs(slope) > 1e-6f);
        failures += uint(mismatch && !nearBoundary);
    }
    failures += uint(valid && (!all(isfinite(interval)) || interval.x > interval.y));
    failures += uint(valid && (interval.x < original.x - 1e-5f || interval.y > original.y + 1e-5f));
    result[t] = uint4(failures, uint(valid), asuint(interval.x), asuint(interval.y));
}

[numthreads(64, 1, 1)]
void nativeBoundaryOracle(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x + 65536u * tid.y;
    if (id >= gCount) return;
    float4 guide = float4(gLF.center(id), probeShear(id));
    uint stripe = uint(guide.x), row = uint(guide.y);
    int period = forwardPeriod(stripe, row);
    float halfViews = .5f * float(gLF.params.viewCount);
    float2 views = clamp(float2(guide.z - 1e-4f, guide.z + 1e-4f), -halfViews, halfViews);
    LFEPIDirect direct = gDirect;
    direct.residualRadius = 1e-5f;
    int2 periods, stripes;
    uint failures = 0;
    bool periodOK = direct.periodBounds(gLF, guide, row, views, periods);
    bool stripeOK = direct.stripeBounds(gLF, guide, row, views, period, stripes);
    failures += uint(!periodOK || period < periods.x || period > periods.y);
    failures += uint(!stripeOK || int(stripe) < stripes.x || int(stripe) > stripes.y);
    failures += uint(!direct.accepts(gLF, guide, row, views, period, stripe));
    failures += uint(!occupiedSupport(direct, guide, row, views, period));
    if (failures != 0u)
    {
        uint ignored;
        errors.InterlockedAdd(0, failures, ignored);
    }
}

[numthreads(64, 1, 1)]
void selectionOracle(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    uint target = testHash(t + 12345u) % gLF.targetCount();
    float4 guide = float4(gLF.center(target), probeShear(t));
    uint seed = testHash(t + 81871u);
    uint a[8], repeat[8], nextRound[8], nextSeed[8];
    gDirect.select(gLF, guide, target, seed, 0u, a);
    gDirect.select(gLF, guide, target, seed, 0u, repeat);
    gDirect.select(gLF, guide, target, seed, 1u, nextRound);
    gDirect.select(gLF, guide, target, seed + 1u, 0u, nextSeed);
    uint failures = 0, count = 0, changedRound = 0, changedSeed = 0;
    for (uint i = 0; i < 8u; ++i)
    {
        failures += uint(a[i] != repeat[i]);
        changedRound |= uint(a[i] != nextRound[i]);
        changedSeed |= uint(a[i] != nextSeed[i]);
        if (i >= gDirect.neighborCount) failures += uint(a[i] != 0xffffffffu);
        if (a[i] == 0xffffffffu) continue;
        ++count;
        failures += uint(a[i] >= gLF.targetCount() || a[i] == target);
        for (uint j = 0; j < i; ++j) failures += uint(a[i] == a[j]);
        if (a[i] >= gLF.targetCount()) continue;
        float3 q = gLF.center(a[i]);
        float residual = q.x - guide.x - (3.f * guide.w) * (q.z - guide.z);
        failures += uint(abs(q.y - guide.y) > float(gDirect.rowRadius));
        failures += uint(abs(q.z - guide.z) > gDirect.viewRadius + 1e-5f);
        failures += uint(abs(residual) > 3.f * gDirect.residualRadius + 1e-4f);
    }
    failures += uint(count > gDirect.neighborCount);
    result[t] = uint4(failures, count, changedRound, changedSeed);
}

[numthreads(64, 1, 1)]
void rankOracle(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    uint mask = t == 0u ? 0xffffffffu : testHash(t);
    uint rank = 0u, failures = 0u;
    for (uint bit = 0u; bit < 32u; ++bit)
        if ((mask & (1u << bit)) != 0u) failures += uint(lfEPIDirectSelectBit(mask, rank++) != bit);
    result[t] = uint4(failures, 0, 0, 0);
}

[numthreads(64, 1, 1)]
void capturedReplay(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    uint4 keys = replayKeys[t];
    uint selected[8], counters[8];
#if LF_DIRECT_EPI_RANDOM_ORDER
    gDirect.selectRandomOrderLimited(gLF, replayGuides[t], keys.x, keys.y, keys.z,
        LF_DIRECT_RANDOM_TEST_MODE == 2 ? 1u : kLFDirectRandomStripes,
        LF_DIRECT_RANDOM_TEST_MODE == 3 ? 0u : LF_DIRECT_RANDOM_TEST_MODE == 4 ? 2u : kLFDirectRandomDraws,
        selected, counters);
#elif LF_DIRECT_EPI_CELLS
    gDirect.selectCells(gLF, replayGuides[t], keys.x, keys.y, keys.z, selected, counters);
#elif LF_DIRECT_EPI_INTERVAL_RANKS
    gDirect.selectIntervalRanks(gLF, replayGuides[t], keys.x, keys.y, keys.z, selected, counters);
#elif LF_DIRECT_EPI_ENUMERATE
    gDirect.selectEnumerated(gLF, replayGuides[t], keys.x, keys.y, keys.z, selected, counters);
#else
    gDirect.selectDetailed(gLF, replayGuides[t], keys.x, keys.y, keys.z, selected, counters);
#endif
    result[t * 4u] = uint4(selected[0], selected[1], selected[2], selected[3]);
    result[t * 4u + 1u] = uint4(selected[4], selected[5], selected[6], selected[7]);
    result[t * 4u + 2u] = uint4(counters[0], counters[1], counters[2], counters[3]);
    result[t * 4u + 3u] = uint4(counters[4], counters[5], counters[6], counters[7]);
}

// Saved-guide exact support proof: scan every physical address of every band
// row. Compare the actual analytic-bound/certificate/fallback decision with an
// independent forward-only oracle, so count/hash collisions cannot hide a miss.
[numthreads(64, 1, 1)]
void capturedCellSupport(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x; if (index >= gCount) return;
    float4 guide = replayGuides[index];
    uint target = replayKeys[index].x;
    uint width = 3u * gLF.params.frameDim.x;
    float halfViews = .5f * float(gLF.params.viewCount);
    float2 views = float2(max(-halfViews, guide.z-gDirect.viewRadius), min(halfViews, guide.z+gDirect.viewRadius));
    int firstRow = max(0, int(floor(guide.y+.5f))-int(gDirect.rowRadius));
    int lastRow = min(int(gLF.params.frameDim.y)-1, int(floor(guide.y+.5f))+int(gDirect.rowRadius));
    LFEPIDirectTarget t = gDirect.prepareTarget(gLF, guide);
    LFEPIDirectBand band = gDirect.prepareBand(t, views);
    uint disagreement = 0u, expectedCount = 0u, generatedCount = 0u, wrongOwner = 0u;
    for (int row = firstRow; row <= lastRow; ++row)
    {
        LFEPIDirectRow r = gDirect.prepareRow(gLF, t, uint(row));
        int2 periods;
        bool hasPeriods = gDirect.periodBoundsPrepared(t, r, band, periods);
        for (uint stripe = 0u; stripe < width; ++stripe)
        {
            uint id = uint(row)*width+stripe;
            float exactView = gLF.view(uint2(stripe/3u, uint(row)), stripe%3u);
            precise float difference = exactView-guide.z;
            precise float prediction = (3.f*guide.w)*difference;
            precise float residual = (float(stripe)-guide.x)-prediction;
            bool expected = id != target && exactView >= views.x && exactView <= views.y && abs(residual) <= 3.f*gDirect.residualRadius;
            int actualPeriod = forwardPeriod(stripe, uint(row));
            bool generated = false;
            if (hasPeriods && actualPeriod >= periods.x && actualPeriod <= periods.y && id != target)
            {
                int2 stripes;
                if (gDirect.stripeBoundsPrepared(t, r, views, actualPeriod, stripes) &&
                    int(stripe) >= stripes.x && int(stripe) <= stripes.y)
                {
                    uint classification = gDirect.cellClassify(gLF, t, r, views, actualPeriod, stripe);
                    if (classification == 1u) generated = true;
                    else if (classification == 2u)
                        generated = gDirect.accepts(gLF, guide, uint(row), views, actualPeriod, stripe);
                }
            }
            disagreement += uint(generated != expected);
            expectedCount += uint(expected); generatedCount += uint(generated);
            // The only rounded tooth-boundary neighbours in this native
            // calibration are adjacent periods. Exercise both owners even
            // when the conservative outer interval would have excluded them.
            [unroll] for (int side = -1; side <= 1; side += 2)
            {
                int alternate = actualPeriod + side;
                uint classification = gDirect.cellClassify(gLF, t, r, views, alternate, stripe);
                wrongOwner += uint(classification == 1u);
                if (classification == 2u)
                    wrongOwner += uint(gDirect.accepts(gLF, guide, uint(row), views, alternate, stripe));
            }
        }
    }
    result[index] = uint4(disagreement, expectedCount, generatedCount, wrongOwner);
}

// Full physical-row oracle, independent of inverse bounds and block counting.
// Every produced mask bit is also checked, including the fast dense branch.
[numthreads(64, 1, 1)]
void intervalRankOracle(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    uint target = testHash(t + 12345u) % gLF.targetCount();
    uint width = 3u * gLF.params.frameDim.x;
    float4 guide = float4(gLF.center(target), probeShear(t));
    LFEPIDirect direct = gDirect;
    const float radii[4] = {0.f, .001f, 8.f, 64.f};
    direct.residualRadius = radii[(t / 12u) % 4u];
    direct.rowRadius = (t / 48u) % 4u;
    uint seed = testHash(t + 81871u), capacity = min(direct.neighborCount, 8u);
    uint actual[8], counters[8], again[8], extra[8], next[8];
    direct.selectIntervalRanks(gLF, guide, target, seed, 0u, actual, counters);
    direct.select(gLF, guide, target, seed, 0u, again);
    direct.selectIntervalRanks(gLF, guide, target, seed, 1u, next, extra);
    uint expected[8]; for (uint i = 0; i < 8u; ++i) expected[i] = 0xffffffffu;
    uint eligible = 0u, failures = 0u, changed = 0u;
    float halfViews = .5f * float(gLF.params.viewCount);
    float2 views = float2(max(-halfViews, guide.z-direct.viewRadius), min(halfViews, guide.z+direct.viewRadius));
    int firstRow = max(0, int(floor(guide.y+.5f))-int(direct.rowRadius));
    int lastRow = min(int(gLF.params.frameDim.y)-1, int(floor(guide.y+.5f))+int(direct.rowRadius));
    LFEPIDirectTarget prepared = direct.prepareTarget(gLF, guide);
    LFEPIDirectBand band = direct.prepareBand(prepared, views);
    uint masksCount = 0u;
    if (capacity > 0u)
    for (int row = firstRow; row <= lastRow; ++row)
    {
        LFEPIDirectRow pr = direct.prepareRow(gLF, prepared, uint(row));
        int2 periods;
        if (!direct.periodBoundsPrepared(prepared, pr, band, periods)) continue;
        for (int period = periods.x; period <= periods.y; ++period)
        {
            int2 bounds;
            if (!direct.stripeBoundsPrepared(prepared, pr, views, period, bounds)) continue;
            for (int first = bounds.x; first <= bounds.y; first += 32)
            {
                int last = min(first + 31, bounds.y);
                uint evaluations = 0u, dense = 0u, verified = 0u;
                uint mask = direct.intervalRankMask(gLF, prepared, pr, views, period, first, last,
                    target, evaluations, dense, verified);
                masksCount += countbits(mask);
                for (int k = first; k <= last; ++k)
                {
                    float v = gLF.view(uint2(uint(k)/3u,uint(row)),uint(k)%3u);
                    precise float dv = v-guide.z;
                    precise float prediction = (3.f*guide.w)*dv;
                    precise float residual = (float(k)-guide.x)-prediction;
                    bool wanted = uint(row)*width+uint(k) != target && forwardPeriod(uint(k),uint(row)) == period &&
                        v >= views.x && v <= views.y && abs(residual) <= 3.f*direct.residualRadius;
                    failures += uint(wanted != ((mask & (1u << uint(k-first))) != 0u));
                }
            }
        }
    }
    uint ranks[8], words = 0u, ordinal = 0u;
    for (uint pass = 0u; pass < 2u; ++pass)
    {
        if (capacity > 0u)
        for (int row = firstRow; row <= lastRow; ++row)
        for (uint k = 0u; k < width; ++k)
        {
            uint id = uint(row)*width+k;
            float view = gLF.view(uint2(k/3u,uint(row)),k%3u);
            precise float dv = view-guide.z;
            precise float prediction = (3.f*guide.w)*dv;
            precise float residual = (float(k)-guide.x)-prediction;
            if (id == target || view < views.x || view > views.y || abs(residual) > 3.f*direct.residualRadius) continue;
            if (pass == 0u) ++eligible;
            else
            {
                for (uint slot = 0u; slot < min(capacity,eligible); ++slot)
                    if (ranks[slot] == ordinal) expected[slot] = id;
                ++ordinal;
            }
        }
        if (pass == 0u) lfEPIDirectDistinctRanks(eligible,capacity,target,seed,0u,ranks,words);
    }
    for (uint i = 0u; i < 8u; ++i)
    {
        failures += uint(actual[i] != expected[i] || actual[i] != again[i]);
        changed |= uint(actual[i] != next[i]);
    }
    failures += uint(counters[5] != eligible || counters[6] != min(capacity,eligible) || masksCount != eligible);
    result[t] = uint4(failures, eligible, changed, counters[3]);
}

// Exhaustive physical-stripe oracle. Does not use inverse period/stripe bounds.
[numthreads(64, 1, 1)]
void enumerationOracle(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    uint target = testHash(t + 12345u) % gLF.targetCount();
    float4 guide = float4(gLF.center(target), probeShear(t));
    LFEPIDirect direct = gDirect;
    const float radii[4] = {0.f, .001f, 8.f, 64.f};
    direct.residualRadius = radii[(t / 12u) % 4u];
    uint seed = testHash(t + 81871u), capacity = min(direct.neighborCount, 8u);
    uint actual[8], counters[8], again[8], extra[8], next[8];
    direct.selectEnumerated(gLF, guide, target, seed, 0u, actual, counters);
    direct.selectEnumerated(gLF, guide, target, seed, 0u, again, extra);
    direct.selectEnumerated(gLF, guide, target, seed, 1u, next, extra);
    uint expected[8]; for (uint i = 0; i < 8u; ++i) expected[i] = 0xffffffffu;
    uint eligible = 0u, sum = 0u, failures = 0u, changed = 0u;
    uint rng = testHash(seed ^ testHash(target ^ 0x454e554du) ^ testHash(0x524f554eu));
    float halfViews = .5f * float(gLF.params.viewCount);
    float2 views = float2(max(-halfViews, guide.z-direct.viewRadius), min(halfViews, guide.z+direct.viewRadius));
    int first = max(0, int(floor(guide.y+.5f))-int(direct.rowRadius));
    int last = min(int(gLF.params.frameDim.y)-1, int(floor(guide.y+.5f))+int(direct.rowRadius));
    if (capacity > 0u)
    for (int row = first; row <= last; ++row)
    for (uint k = 0; k < 3u*gLF.params.frameDim.x; ++k)
    {
        uint id = uint(row)*3u*gLF.params.frameDim.x+k;
        float view = gLF.view(uint2(k/3u, uint(row)), k%3u);
        precise float dv = view-guide.z;
        precise float prediction = (3.f*guide.w)*dv;
        precise float residual = (float(k)-guide.x)-prediction;
        if (id == target || view < views.x || view > views.y || abs(residual) > 3.f*direct.residualRadius) continue;
        ++eligible; sum += testHash(id);
        uint slot = eligible-1u;
        if (eligible > capacity)
        {
            rng += 0x9e3779b9u;
            slot = uint((uint64_t(testHash(rng))*uint64_t(eligible)) >> 32);
        }
        if (slot < capacity) expected[slot] = id;
    }
    for (uint i = 1u; i < capacity; ++i)
    {
        uint value = expected[i], j = i;
        while (j > 0u && expected[j-1u] > value) { expected[j] = expected[j-1u]; --j; }
        expected[j] = value;
    }
    for (uint i = 0; i < 8u; ++i)
    {
        failures += uint(actual[i] != expected[i] || actual[i] != again[i]);
        changed |= uint(actual[i] != next[i]);
    }
    failures += uint(counters[5] != eligible || counters[6] != min(capacity, eligible) || counters[7] != sum);
    result[t] = uint4(failures, eligible, changed, counters[0]);
}

// Independent exhaustive full-row support, Algorithm R and per-address
// certificate checks. Includes near-parallel shears and rounded guide anchors.
[numthreads(64, 1, 1)]
void cellOracle(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    uint target = testHash(t + 12345u) % gLF.targetCount();
    uint width = 3u * gLF.params.frameDim.x;
    float4 guide = float4(gLF.center(target), probeShear(t));
    if (guide.x > 0.f && t % 3u != 0u)
        guide.x = asfloat(asuint(guide.x) + (t % 3u == 1u ? 1u : 0xffffffffu));
    LFEPIDirect direct = gDirect;
    const float radii[4] = {0.f, .001f, 8.f, 64.f};
    direct.residualRadius = radii[(t / 12u) % 4u];
    direct.rowRadius = (t / 48u) % 4u;
    const float widths[4] = {.0001f, 4.f, 32.f, 1000.f};
    direct.viewRadius = widths[(t / 12u) % 4u];
    // Put a real neighbouring row exactly on/next to a residual edge. This
    // includes narrow nearly-parallel cases where a constant endpoint collar
    // would incorrectly certify an entire cell.
    if (t % 13u == 0u && direct.rowRadius > 0u && gLF.params.frameDim.y > 1u)
    {
        uint row = target / width, stripe = target % width;
        uint neighborRow = row > 0u ? row - 1u : row + 1u;
        float v = gLF.view(uint2(stripe / 3u, neighborRow), stripe % 3u);
        precise float dv = v - guide.z;
        precise float prediction = (3.f * guide.w) * dv;
        precise float residual = (float(stripe) - guide.x) - prediction;
        direct.residualRadius = abs(residual) / 3.f;
    }
    uint seed = testHash(t + 81871u), capacity = min(direct.neighborCount, 8u);
    uint actual[8], counters[8], dispatched[8], other[8], next[8];
    direct.selectCells(gLF, guide, target, seed, 0u, actual, counters);
    direct.select(gLF, guide, target, seed, 0u, dispatched);
    direct.selectCells(gLF, guide, target, seed, 1u, next, other);
    uint expected[8]; for (uint i = 0u; i < 8u; ++i) expected[i] = 0xffffffffu;
    uint eligible = 0u, sum = 0u, failures = 0u, changed = 0u;
    uint rng = testHash(seed ^ testHash(target ^ 0x454e554du) ^ testHash(0x524f554eu));
    float halfViews = .5f * float(gLF.params.viewCount);
    float2 views = float2(max(-halfViews, guide.z-direct.viewRadius), min(halfViews, guide.z+direct.viewRadius));
    int first = max(0, int(floor(guide.y+.5f))-int(direct.rowRadius));
    int last = min(int(gLF.params.frameDim.y)-1, int(floor(guide.y+.5f))+int(direct.rowRadius));
    LFEPIDirectTarget prepared = direct.prepareTarget(gLF, guide);
    if (capacity > 0u)
    for (int row = first; row <= last; ++row)
    {
        LFEPIDirectRow pr = direct.prepareRow(gLF, prepared, uint(row));
        for (uint k = 0u; k < width; ++k)
        {
            uint id = uint(row) * width + k;
            float view = gLF.view(uint2(k/3u, uint(row)), k%3u);
            precise float dv = view-guide.z;
            precise float prediction = (3.f*guide.w)*dv;
            precise float residual = (float(k)-guide.x)-prediction;
            bool wanted = view >= views.x && view <= views.y && abs(residual) <= 3.f*direct.residualRadius;
            int period = forwardPeriod(k, uint(row));
            uint classification = direct.cellClassify(gLF, prepared, pr, views, period, k);
            failures += uint(classification > 2u || (classification == 0u && wanted) || (classification == 1u && !wanted));
            // Expanded adjacent cells must not certify ownership of this ID.
            if (t % 7u == 0u)
            {
                failures += uint(direct.cellClassify(gLF, prepared, pr, views, period-1, k) == 1u);
                failures += uint(direct.cellClassify(gLF, prepared, pr, views, period+1, k) == 1u);
            }
            if (id == target || !wanted) continue;
            ++eligible; sum += testHash(id);
            uint slot = eligible-1u;
            if (eligible > capacity)
            {
                rng += 0x9e3779b9u;
                slot = uint((uint64_t(testHash(rng))*uint64_t(eligible)) >> 32);
            }
            if (slot < capacity) expected[slot] = id;
        }
    }
    for (uint i = 1u; i < capacity; ++i)
    {
        uint value = expected[i], j = i;
        while (j > 0u && expected[j-1u] > value) { expected[j] = expected[j-1u]; --j; }
        expected[j] = value;
    }
    for (uint i = 0u; i < 8u; ++i)
    {
        failures += uint(actual[i] != expected[i] || actual[i] != dispatched[i]);
        changed |= uint(actual[i] != next[i]);
    }
    failures += uint(counters[5] != eligible || counters[6] != min(capacity, eligible) || counters[7] != sum);
    result[t] = uint4(failures, eligible, changed, counters[4]);
}

// Timed dispatch writes only selected IDs. Diagnostic work counters are dead
// and removed by compilation. Two-dimensional dispatch covers native targets.
[numthreads(64, 1, 1)]
void selectorProfile(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x + 65536u * tid.y;
    if (index >= gWorkCount) return;
    uint query = index % gCount, repeat = index / gCount;
    uint4 keys = replayKeys[query];
    uint seed = keys.y + 0x85ebca6bu * repeat;
    uint selected[8], ignored[8];
#if LF_DIRECT_EPI_RANDOM_ORDER
    gDirect.selectRandomOrder(gLF, replayGuides[query], keys.x, seed, keys.z, selected, ignored);
#elif LF_DIRECT_EPI_CELLS
    gDirect.selectCells(gLF, replayGuides[query], keys.x, seed, keys.z, selected, ignored);
#elif LF_DIRECT_EPI_INTERVAL_RANKS
    gDirect.selectIntervalRanks(gLF, replayGuides[query], keys.x, seed, keys.z, selected, ignored);
#else
    gDirect.selectEnumerated(gLF, replayGuides[query], keys.x, seed, keys.z, selected, ignored);
#endif
    [unroll] for (uint i = 0u; i < 8u; ++i) profileIDs[index * 8u + i] = selected[i];
}

// Export the actual conservative GPU ticket population for independent CPU
// permutation/RNG replay. 255 tickets is a diagnostic fixture limit only.
[numthreads(64, 1, 1)]
void randomTicketExport(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x; if (index >= gCount) return;
    float4 guide = replayGuides[index]; uint target = replayKeys[index].x;
    float halfViews = .5f * float(gLF.params.viewCount);
    float2 views = float2(max(-halfViews, guide.z-gDirect.viewRadius), min(halfViews, guide.z+gDirect.viewRadius));
    LFEPIDirectTarget t = gDirect.prepareTarget(gLF, guide);
    LFEPIDirectBand band = gDirect.prepareBand(t, views);
    int first = max(0, int(floor(guide.y+.5f))-int(gDirect.rowRadius));
    int last = min(int(gLF.params.frameDim.y)-1, int(floor(guide.y+.5f))+int(gDirect.rowRadius));
    uint ordinal = 0u, intervalCount = 0u;
    for (int row = first; row <= last; ++row)
    {
        LFEPIDirectRow r = gDirect.prepareRow(gLF, t, uint(row)); int2 periods;
        if (!gDirect.periodBoundsPrepared(t, r, band, periods)) continue;
        for (int period = periods.x; period <= periods.y; ++period)
        {
            int2 stripes; if (!gDirect.stripeBoundsPrepared(t, r, views, period, stripes)) continue;
            ++intervalCount;
            for (int stripe = stripes.x; stripe <= stripes.y; ++stripe)
            {
                uint id = uint(row)*(3u*gLF.params.frameDim.x)+uint(stripe);
                bool valid = id != target && gDirect.accepts(gLF, guide, uint(row), views, period, uint(stripe));
                if (ordinal < 255u) result[index*256u+1u+ordinal] = uint4(id, asuint(period), uint(valid), intervalCount);
                ++ordinal;
            }
        }
    }
    result[index*256u] = uint4(ordinal, intervalCount, 0u, 0u);
}

[numthreads(64, 1, 1)]
void randomOrderOracle(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x; if (index >= gCount) return;
    uint target = testHash(index+12345u)%gLF.targetCount(), width=3u*gLF.params.frameDim.x;
    float4 guide = float4(gLF.center(target), probeShear(index));
    LFEPIDirect direct=gDirect;
    const float radii[4]={0.f,.001f,8.f,64.f};
    direct.residualRadius=radii[(index/12u)%4u]; direct.rowRadius=(index/48u)%4u;
    uint capacity=min(direct.neighborCount,8u), actual[8], again[8], counters[8], extra[8];
    uint stripeLimit=LF_DIRECT_RANDOM_TEST_MODE==2?1u:kLFDirectRandomStripes;
    uint drawLimit=LF_DIRECT_RANDOM_TEST_MODE==3?0u:LF_DIRECT_RANDOM_TEST_MODE==4?2u:kLFDirectRandomDraws;
    direct.selectRandomOrderLimited(gLF,guide,target,100000u,index%3u,stripeLimit,drawLimit,actual,counters);
    direct.selectRandomOrderLimited(gLF,guide,target,100000u,index%3u,stripeLimit,drawLimit,again,extra);
    float halfViews=.5f*float(gLF.params.viewCount);
    float2 views=float2(max(-halfViews,guide.z-direct.viewRadius),min(halfViews,guide.z+direct.viewRadius));
    int first=max(0,int(guide.y)-int(direct.rowRadius)),last=min(int(gLF.params.frameDim.y)-1,int(guide.y)+int(direct.rowRadius));
    uint eligible=0u, failures=0u, found=0u;
    for(int row=first; row<=last; ++row)
    for(uint k=0u; k<width; ++k)
    {
        uint id=uint(row)*width+k;
        float v=gLF.view(uint2(k/3u,uint(row)),k%3u);
        precise float dv=v-guide.z; precise float prediction=(3.f*guide.w)*dv;
        precise float residual=(float(k)-guide.x)-prediction;
        bool wanted=id!=target && v>=views.x && v<=views.y && abs(residual)<=3.f*direct.residualRadius;
        eligible+=uint(wanted);
        for(uint j=0u;j<capacity;++j) if(actual[j]==id){++found; failures+=uint(!wanted);}
    }
    for(uint j=0u;j<8u;++j)
    {
        failures+=uint(actual[j]!=again[j]);
        if(j>=capacity) failures+=uint(actual[j]!=kLFEPIDirectInvalid);
        if(actual[j]!=kLFEPIDirectInvalid)
            for(uint k=0u;k<j;++k) failures+=uint(actual[j]==actual[k]);
    }
    failures+=uint(found!=min(capacity,eligible) || counters[7]!=found);
    result[index]=uint4(failures,eligible,counters[5],counters[6]);
}

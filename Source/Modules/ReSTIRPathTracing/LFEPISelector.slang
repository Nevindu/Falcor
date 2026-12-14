// SPDX-License-Identifier: BSD-3-Clause
// Geometry-only candidate construction. No reservoir/path resources.
import LightField;

static const uint kLFEPIInvalid = 0xffffffffu;

// The preselection pass compiles LF_REUSE_SLOTS from epiNeighbors. Limit this
// specialization to the validated scalar, uniform, singleton path; grouped
// ownership and other weighting/capacity modes retain the general pool.
#if LF_EPI_MULTIROUND && LF_SINGLETON_INTERLACED && LF_EPI_UNIFORM_FAST && \
    !LF_EPI_COMPATIBILITY && !LF_EPI_ZERO_FALLBACK && (LF_REUSE_SLOTS == 3 || LF_REUSE_SLOTS == 6)
#define LF_EPI_FIXED_SLOTS LF_REUSE_SLOTS
static const uint kLFEPIWidth = LF_EPI_FIXED_SLOTS;
#else
#define LF_EPI_FIXED_SLOTS 0
static const uint kLFEPIWidth = 8;
#endif
static const uint kLFEPIFixedSlots = LF_EPI_FIXED_SLOTS;
#define LF_EPI_STRATIFIED_ACTIVE (LF_EPI_STRATIFIED && LF_EPI_FIXED_SLOTS == 6)

uint lfEPIHash(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

float lfEPILogRace(uint epoch, uint target, uint group)
{
    uint h = lfEPIHash(lfEPIHash(epoch ^ 0x4550494eu) ^ lfEPIHash(target) ^ lfEPIHash(group ^ 0x9e3779b9u));
    // 23 bits plus a half-step are representable in FP32: strictly (0,1).
    float u = (float(h >> 9) + 0.5f) * (1.f / 8388608.f);
#if LF_EPI_UNIFORM_FAST
    // Uniform weights: decreasing log(-log(u)) has the same ordering as -u.
    // Keep the same candidate/target/round hash and final source-ID ordering.
    return -u;
#else
    return log(-log(u));
#endif
}

#define LF_EPI_STRUCT_KEY (LF_EPI_COMPATIBILITY || LF_EPI_ZERO_FALLBACK)
#if LF_EPI_STRUCT_KEY
struct LFEPIRaceKey
{
    float value;
#if LF_EPI_ZERO_FALLBACK
    bool zeroWeight; // Lexicographic tier: every positive weight precedes every zero weight.
#endif
};
#else
// Preserve the original scalar heap when compatibility is disabled. Native
// measurements favor the struct layout for compatibility and scalar otherwise.
typedef float LFEPIRaceKey;
#endif

float lfEPIKeyValue(LFEPIRaceKey key)
{
#if LF_EPI_STRUCT_KEY
    return key.value;
#else
    return key;
#endif
}

LFEPIRaceKey lfEPIMakeRaceKey(uint epoch, uint target, uint group, float logScore, bool zeroWeight)
{
#if LF_EPI_STRUCT_KEY
    LFEPIRaceKey key;
    key.value = lfEPILogRace(epoch, target, group) - logScore;
#if LF_EPI_ZERO_FALLBACK
    key.zeroWeight = zeroWeight;
#endif
    return key;
#else
    return lfEPILogRace(epoch, target, group) - logScore;
#endif
}

struct LFEPIPool
{
    uint groups[kLFEPIWidth];
    uint representatives[kLFEPIWidth];
    LFEPIRaceKey keys[kLFEPIWidth];
    uint count;
#if LF_EPI_STRATIFIED_ACTIVE
    uint occupiedMask, representedMask;

    // Keep each nonempty stratum's best key plus the globally best remaining
    // keys in unused slots. Six slots suffice, including clipped/empty strata.
    // Candidate IDs are unique; priorities depend only on geometry/seed/round.
    [mutating] void offerStratified(uint epoch, uint target, uint group, uint stratum)
    {
        float key = lfEPILogRace(epoch, target, group);
        bool overflow = true;
        [unroll] for (uint slot = 0; slot < 6; ++slot) if (slot == stratum)
        {
            uint bit = 1u << slot;
            if ((representedMask & bit) == 0 || better(key, group, keys[slot], groups[slot]))
            {
                float oldKey = keys[slot]; uint oldGroup = groups[slot];
                overflow = (occupiedMask & bit) != 0;
                keys[slot] = key; groups[slot] = group;
                key = oldKey; group = oldGroup;
                occupiedMask |= bit; representedMask |= bit;
            }
        }
        [unroll] for (uint slot = 0; slot < 6; ++slot)
        {
            uint bit = 1u << slot;
            if (overflow && (representedMask & bit) == 0 &&
                ((occupiedMask & bit) == 0 || better(key, group, keys[slot], groups[slot])))
            {
                float oldKey = keys[slot]; uint oldGroup = groups[slot];
                overflow = (occupiedMask & bit) != 0;
                keys[slot] = key; groups[slot] = group;
                key = oldKey; group = oldGroup; occupiedMask |= bit;
            }
        }
        count = countbits(occupiedMask);
    }
#endif

    bool better(LFEPIRaceKey a, uint aID, LFEPIRaceKey b, uint bID)
    {
#if LF_EPI_ZERO_FALLBACK
        if (a.zeroWeight != b.zeroWeight) return !a.zeroWeight;
#endif
#if LF_EPI_STRUCT_KEY
        return a.value < b.value || (a.value == b.value && aID < bID);
#else
        return a < b || (a == b && aID < bID);
#endif
    }

    // Singleton ownership only: rows/bins are visited once and bracket removes
    // coincident endpoints, so every offered group is unique. Fixed-slot pools
    // stay key-sorted; the general heap keeps the worst key at its root.
    // Grouped ownership must use offer() to retain maximum-score deduplication.
    [mutating] void offerUnique(uint capacity, uint epoch, uint target, uint group, float logScore, bool zeroWeight = false)
    {
        if (capacity == 0 || !isfinite(logScore)) return;
        LFEPIRaceKey key = lfEPIMakeRaceKey(epoch, target, group, logScore, zeroWeight);
#if LF_EPI_STRUCT_KEY
        if (!isfinite(key.value)) return;
#else
        if (!isfinite(key)) return;
#endif
#if LF_EPI_FIXED_SLOTS
        // Constant indices let the compiler keep race keys in scalar registers
        // instead of dynamically indexing several simultaneously live heaps.
        // Preserve the same total key ordering and independent per-round hashes.
        [unroll] for (uint slot = 0; slot < LF_EPI_FIXED_SLOTS; ++slot)
        {
            if (slot >= count || better(key, group, keys[slot], groups[slot]))
            {
                LFEPIRaceKey oldKey = keys[slot]; uint oldGroup = groups[slot];
                keys[slot] = key; groups[slot] = group;
                key = oldKey; group = oldGroup;
            }
        }
        count = min(count + 1u, uint(LF_EPI_FIXED_SLOTS));
#else
        uint node;
        if (count == capacity)
        {
            if (!better(key, group, keys[0], groups[0])) return;
            node = 0;
            while (2u * node + 1u < count)
            {
                uint child = 2u * node + 1u;
                if (child + 1u < count && better(keys[child], groups[child], keys[child + 1u], groups[child + 1u])) ++child;
                if (!better(key, group, keys[child], groups[child])) break;
                groups[node] = groups[child]; keys[node] = keys[child];
                node = child;
            }
        }
        else
        {
            node = count++;
            while (node > 0)
            {
                uint parent = (node - 1u) / 2u;
                if (!better(keys[parent], groups[parent], key, group)) break;
                groups[node] = groups[parent]; keys[node] = keys[parent];
                node = parent;
            }
        }
        groups[node] = group; keys[node] = key;
#endif
    }

    [mutating] void offer(uint capacity, uint epoch, uint target, uint group, uint address, float logScore, bool zeroWeight = false)
    {
        if (capacity == 0 || !isfinite(logScore)) return;
        LFEPIRaceKey key = lfEPIMakeRaceKey(epoch, target, group, logScore, zeroWeight);
#if LF_EPI_STRUCT_KEY
        if (!isfinite(key.value)) return;
#else
        if (!isfinite(key)) return;
#endif
        uint slot = count;
        for (uint i = 0; i < count; ++i) if (groups[i] == group)
        {
            // Revisited ownership improves the maximum discovered score;
            // it never receives a second random variate or occurrence.
            if (better(key, address, keys[i], representatives[i]))
            { keys[i] = key; representatives[i] = address; }
            return;
        }
        if (count == capacity)
        {
            slot = 0;
            for (uint i = 1; i < count; ++i)
                if (better(keys[slot], groups[slot], keys[i], groups[i])) slot = i;
            if (!better(key, group, keys[slot], groups[slot])) return;
        }
        else ++count;
        groups[slot] = group; representatives[slot] = address; keys[slot] = key;
    }

    void sortedIDs(out uint selected[kLFEPIWidth])
    {
#if LF_EPI_STRATIFIED_ACTIVE
        for (uint i = 0; i < kLFEPIWidth; ++i) selected[i] = (occupiedMask & (1u << i)) != 0 ? groups[i] : kLFEPIInvalid;
        uint sortCount = kLFEPIWidth;
#else
        for (uint i = 0; i < kLFEPIWidth; ++i) selected[i] = i < count ? groups[i] : kLFEPIInvalid;
        uint sortCount = count;
#endif
        for (uint i = 1; i < sortCount; ++i)
        {
            uint value = selected[i], j = i;
            while (j > 0 && selected[j - 1] > value) { selected[j] = selected[j - 1]; --j; }
            selected[j] = value;
        }
    }
};

#ifndef LF_EPI_ROUNDS
#define LF_EPI_ROUNDS 1
#endif
#ifndef LF_SINGLETON_INTERLACED
#define LF_SINGLETON_INTERLACED 0
#endif
struct LFEPIRounds
{
    LFEPIPool pools[LF_EPI_ROUNDS];
#if LF_EPI_STRATIFIED_ACTIVE
    [mutating] void offerStratified(uint epoch, uint target, uint group, uint stratum)
    {
        [unroll] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)
            pools[round].offerStratified(epoch + 0x9e3779b9u * round, target, group, stratum);
    }
#endif
    [mutating] void offer(uint capacity, uint epoch, uint target, uint group, uint address, float logScore, bool zeroWeight = false)
    {
        [unroll] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)
#if LF_SINGLETON_INTERLACED
            pools[round].offerUnique(capacity, epoch + 0x9e3779b9u * round, target, group, logScore, zeroWeight);
#else
            pools[round].offer(capacity, epoch + 0x9e3779b9u * round, target, group, address, logScore, zeroWeight);
#endif
    }
};

struct LFEPISelector
{
    // CSR row/raw-phase-bin lists, sorted by integer physical stripe.
    StructuredBuffer<uint> rowOffsets;
    StructuredBuffer<uint> stripes;
    uint neighborCount, viewBudget, rowRadius;
    float sigmaX, sigmaY, distanceCutoff;
    bool uniformScore;
    bool arithmeticLookup;
    float stripeGuard;
    uint periodSteps;
    double inversePitch;

    // Immutable calibration occupancy only; not a per-frame candidate cache.
    StructuredBuffer<uint> periodRowWords;
    StructuredBuffer<uint> periodMasks;

    int occupiedPeriod(uint base, int first, int period, int limit, bool left)
    {
        int bit = period - first, lastBit = limit - first;
        int word = bit >> 5, lastWord = lastBit >> 5;
        uint mask = periodMasks[base + uint(word)];
        mask &= left ? (0xffffffffu >> (31u - uint(bit & 31))) : (0xffffffffu << uint(bit & 31));
        for (;;)
        {
            if (mask != 0)
            {
                int found = first + 32 * word + int(left ? firstbithigh(mask) : firstbitlow(mask));
                return (left ? found >= limit : found <= limit) ? found : -2147483647;
            }
            if (word == lastWord) return -2147483647;
            word += left ? -1 : 1;
            mask = periodMasks[base + uint(word)];
        }
    }

    float phaseAtStripe(LightField lf, uint stripe, float tilted)
    {
        // The divisor is an immutable binary32 calibration coefficient. Its
        // host-computed FP64 reciprocal lets us round the quotient to FP32
        // without repeating software FP64 division for every candidate.
        // Keep the forward map's separate FP32 sum and subtraction intact.
        precise float sum = float(double(stripe) + double(tilted));
        precise float numerator = float(double(sum) - double(lf.params.offset));
        precise float raw = float(double(numerator) * inversePitch);
        precise float phase = raw - floor(raw);
        return phase;
    }

    uint2 bracketIndexed(float prediction, uint row, uint rawView, uint viewCount)
    {
        uint2 result = uint2(kLFEPIInvalid);
        if (!isfinite(prediction)) return result;
        uint bin = row * viewCount + rawView;
        uint begin = rowOffsets[bin], end = rowOffsets[bin + 1u];
        uint lo = begin, hi = end;
        while (lo < hi)
        {
            uint mid = lo + (hi - lo) / 2u;
            if (float(stripes[mid]) < prediction) lo = mid + 1u;
            else hi = mid;
        }
        // Exact intersections appear once; original out-of-panel prediction
        // is retained for scoring. No clamp or view-endpoint wrap.
        if (lo < end && float(stripes[lo]) == prediction) return uint2(stripes[lo], kLFEPIInvalid);
        if (lo > begin) result.x = stripes[lo - 1u];
        if (lo < end) result.y = stripes[lo];
        return result;
    }

    // One phase interval per grating period. Select the closest integer on the
    // requested side directly; only its adjacent endpoint may need correction.
    uint intervalEndpoint(LightField lf, int period, uint rawView, float tilted, float b,
        float prediction, bool left, out float cameraView)
    {
        cameraView = 0.f;
        float pitch = lf.params.lineCount, views = float(lf.params.viewCount);
        precise float lo = pitch * (float(period) + float(rawView) / views) - b - stripeGuard;
        precise float hi = pitch * (float(period) + float(rawView + 1u) / views) - b + stripeGuard;
        int first = max(0, int(ceil(lo))), last = min(int(3u * lf.params.frameDim.x) - 1, int(floor(hi)));
        // Clamp only for integer conversion. The original prediction remains
        // authoritative for left/right qualification, including out-of-panel queries.
        float bounded = clamp(prediction, -1.f, float(3u * lf.params.frameDim.x));
        int candidate = left ? min(last, int(floor(bounded))) : max(first, int(ceil(bounded)));
        for (uint correction = 0; correction < 2; ++correction)
        {
            if (candidate < first || candidate > last) break;
            float phase = phaseAtStripe(lf, uint(candidate), tilted);
            uint actual = min(uint(phase * views), lf.params.viewCount - 1u);
            if (actual == rawView && (left ? float(candidate) <= prediction : float(candidate) >= prediction))
            {
                cameraView = lf.cameraViewFromPhase(phase);
                return uint(candidate);
            }
            candidate += left ? -1 : 1;
        }
        return kLFEPIInvalid;
    }

    uint2 bracket(LightField lf, float prediction, uint row, uint rawView, out float2 cameraViews)
    {
        cameraViews = 0.f;
        if (!arithmeticLookup)
        {
            uint2 hits = bracketIndexed(prediction, row, rawView, lf.params.viewCount);
            for (uint h = 0; h < 2; ++h) if (hits[h] != kLFEPIInvalid)
                cameraViews[h] = lf.view(uint2(hits[h] / 3u, row), hits[h] % 3u);
            return hits;
        }
        uint2 result = uint2(kLFEPIInvalid);
        if (!isfinite(prediction)) return result;
        precise float tilted = float(double(3u * row) * double(lf.params.tanTilt));
        precise float b = tilted - lf.params.offset;
        float pitch = lf.params.lineCount, end = float(3u * lf.params.frameDim.x - 1u);
        int firstPeriod = int(floor(b / pitch)) - 1;
        int lastPeriod = int(floor((end + b) / pitch)) + 1;
        int origin = int(floor((clamp(prediction, 0.f, end) + b) / pitch));
        // Include a neighboring period to cover rounded phase wraps. The host
        // certifies the maximum gap on this finite layout, including its edges.
        for (uint side = 0; side < 2; ++side)
        {
            bool left = side == 0;
            int period = origin + (left ? 1 : -1);
#if LF_EPI_OCCUPIED_PERIODS
            if (period < firstPeriod || period > lastPeriod) continue;
            uint words = (uint(lastPeriod - firstPeriod + 1) + 31u) / 32u;
            uint base = periodRowWords[row] + rawView * words;
            int limit = left ? max(firstPeriod, period - int(periodSteps) + 1) : min(lastPeriod, period + int(periodSteps) - 1);
#endif
            for (uint step = 0; step < periodSteps; ++step, period += left ? -1 : 1)
            {
#if LF_EPI_OCCUPIED_PERIODS
                if (left ? period < limit : period > limit) break;
                period = occupiedPeriod(base, firstPeriod, period, limit, left);
                if (period == -2147483647) break;
#else
                if (period < firstPeriod || period > lastPeriod) break;
#endif
                float view;
                uint hit = intervalEndpoint(lf, period, rawView, tilted, b, prediction, left, view);
                if (hit != kLFEPIInvalid) { result[side] = hit; cameraViews[side] = view; break; }
            }
        }
        if (result.x == result.y) result.y = kLFEPIInvalid;
        return result;
    }

    float representativeCameraView(LightField lf, uint rawView)
    {
        float v = float(rawView) + 0.5f - 0.5f * float(lf.params.viewCount);
        return lf.params.reverseViews != 0 ? -v : v;
    }

    float2 nativePanelXY(float3 q) { return float2((q.x + 0.5f) / 3.f, q.y + 0.5f); }

    float2 projectGuide(float3 guide, float shear, float cameraView)
    {
        // Exact off-axis horizontal EPI equation for the current parallel
        // camera generator. A nominal miss uses its existing infinite-depth
        // shear. Both coordinates are physical stripe centers, in pixels.
        return nativePanelXY(guide) + float2(shear * (cameraView - guide.z), 0.f);
    }

    bool score(LightField lf, float3 guide, float shear, uint address, out float logScore)
    {
        float3 source = lf.center(address); // Nominal source domain; the primary guide retains its filter jitter.
        return scoreCoordinate(source, guide, shear, logScore);
    }

    bool scoreCoordinate(float3 source, float3 guide, float shear, out float logScore)
    {
        float2 error = (nativePanelXY(source) - projectGuide(guide, shear, source.z)) / float2(sigmaX, sigmaY);
        float r2 = dot(error, error);
        logScore = uniformScore ? 0.f : -0.5f * r2;
        return isfinite(r2) && (distanceCutoff == 0.f || sqrt(r2) <= distanceCutoff);
    }
};

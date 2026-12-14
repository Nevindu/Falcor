// SPDX-License-Identifier: BSD-3-Clause
import LightField;
import LFSSAT;
import LFCompatibility;
#ifndef LF_WEIGHTED_FIRST_ROUND
#define LF_WEIGHTED_FIRST_ROUND 0
#endif
#ifndef LF_ANALYTIC_EPI
#define LF_ANALYTIC_EPI 0
#endif
#ifndef LF_DIRECT_EPI
#define LF_DIRECT_EPI 0
#endif
#if LF_DIRECT_EPI
import LFEPIDirect;
#endif
#if LF_ANALYTIC_EPI
import LFEPISelector;
#endif
#if LF_SSAT_ENVELOPE
import LFSSATEnvelope;
#ifndef LF_SSAT_ATTEMPT_CAP
#define LF_SSAT_ATTEMPT_CAP 64
#endif
#endif
import Scene.RaytracingInline;
import Utils.Sampling.SampleGenerator;

static const uint kLFInvalid = 0xffffffffu;
static const uint kLFSlots = 16;
#if LF_WEIGHTED_JOINT
static const uint kLFPool = LF_REUSE_SLOTS;
#else
static const uint kLFPool = 25;
#endif

// Exponential races implement geometry-weighted sampling without replacement.
// Key each group independently of traversal/duplicate visits and transport RNG.
float lfWeightedNeighborNumerator(uint group, uint target, uint seed)
{
    SampleGenerator rng = SampleGenerator(uint2(group, target ^ 0x574e4549u), seed);
#if LF_SSAT_UNIFORM_FAST
    // Same independent stream. All admitted candidates have weight one.
    return sampleNext1D(rng);
#else
    return -log(1.f - sampleNext1D(rng));
#endif
}

float lfWeightedNeighborKey(uint group, float weight, uint target, uint seed)
{
    return lfWeightedNeighborNumerator(group, target, seed) / weight;
}

#if LF_SSAT_UNIFORM
static const int kLFSSATWindowRadius = LF_SSAT_UNIFORM_STEP + 1;
#else
static const int kLFSSATWindowRadius = 2;
#endif
static const int kLFSSATWindowLastStripe = 3 * (2 * kLFSSATWindowRadius + 1) - 1;
// At most 27 stripes for the supported radius-one spatial query stencils.
uint lfSSATIntervalMask(int first, int last, int base)
{
    int lo = max(first - base, 0);
    int hi = min(last - base, kLFSSATWindowLastStripe);
    if (lo > hi) return 0u;
    return ((1u << uint(hi - lo + 1)) - 1u) << uint(lo);
}

bool lfSameJointGuidance(float3 previous, float3 current)
{
    return all(isfinite(previous)) && all(isfinite(current)) && all(asuint(previous) == asuint(current));
}

struct LFNeighborPool
{
    uint groups[kLFPool];
    float scores[kLFPool];
    uint count;
#if LF_WEIGHTED_JOINT
    uint target, seed;
    bool worse(float a, uint aID, float b, uint bID)
    {
        return a > b || (a == b && aID > bID);
    }
    [mutating] void sinkRoot()
    {
        uint node = 0;
        while (2u * node + 1u < count)
        {
            uint child = 2u * node + 1u;
            if (child + 1u < count && worse(scores[child + 1u], groups[child + 1u], scores[child], groups[child])) ++child;
            if (!worse(scores[child], groups[child], scores[node], groups[node])) break;
            float key = scores[node]; uint group = groups[node];
            scores[node] = scores[child]; groups[node] = groups[child];
            scores[child] = key; groups[child] = group;
            node = child;
        }
    }
    bool rejectsWeightBound(float numerator, float upperWeight)
    {
        // E/H <= E/W for positive W <= H. Fail open on ties (and NaNs),
        // preserving the original candidate-ID tie break and zero keys.
        return count == kLFPool && numerator / upperWeight > scores[0];
    }
    [mutating] void insertWeightedKey(uint group, float key)
    {
        if (count == kLFPool && !worse(scores[0], groups[0], key, group)) return;
        // Keep duplicate protection for the other neighborhood traversals.
#if !LF_SSAT_UNIFORM
        for (uint i = 0; i < count; ++i) if (groups[i] == group) return;
#endif
        if (count == kLFPool)
        {
            scores[0] = key; groups[0] = group; sinkRoot();
        }
        else
        {
            uint node = count++;
            while (node > 0)
            {
                uint parent = (node - 1u) / 2u;
                if (!worse(key, group, scores[parent], groups[parent])) break;
                scores[node] = scores[parent]; groups[node] = groups[parent]; node = parent;
            }
            scores[node] = key; groups[node] = group;
        }
    }
#else
    // Joint enumeration keeps the worst retained candidate at the root.
    // Other neighborhood modes retain their original sorted-insertion path.
    bool rankedHeap;
    bool rankWorse(float a, uint aID, float b, uint bID)
    {
        return a < b || (a == b && aID > bID);
    }
    [mutating] void sinkRanked(uint size, float score, uint group)
    {
        uint node = 0;
        while (2u * node + 1u < size)
        {
            uint child = 2u * node + 1u;
            if (child + 1u < size && rankWorse(scores[child + 1u], groups[child + 1u], scores[child], groups[child])) ++child;
            if (!rankWorse(scores[child], groups[child], score, group)) break;
            scores[node] = scores[child]; groups[node] = groups[child];
            node = child;
        }
        scores[node] = score; groups[node] = group;
    }
    [mutating] void insertRanked(uint group, float score)
    {
        if (count == kLFPool && !rankWorse(scores[0], groups[0], score, group)) return;
        for (uint i = 0; i < count; ++i) if (groups[i] == group) return;
        if (count == kLFPool) sinkRanked(count, score, group);
        else
        {
            uint node = count++;
            while (node > 0)
            {
                uint parent = (node - 1u) / 2u;
                if (!rankWorse(score, group, scores[parent], groups[parent])) break;
                scores[node] = scores[parent]; groups[node] = groups[parent]; node = parent;
            }
            scores[node] = score; groups[node] = group;
        }
    }
#endif

    [mutating] void finishRanked()
    {
#if !LF_WEIGHTED_JOINT
        if (!rankedHeap) return;
        // In-place heapsort once after enumeration restores precisely the old
        // descending-score / ascending-ID order used by the cached subset RNG.
        for (uint size = count; size > 1u; --size)
        {
            uint worst = groups[0]; float worstScore = scores[0];
            sinkRanked(size - 1u, scores[size - 1u], groups[size - 1u]);
            groups[size - 1u] = worst; scores[size - 1u] = worstScore;
        }
        rankedHeap = false;
#endif
    }

    [mutating] void insert(uint group, float score)
    {
        if (!(score > 0.f)) return;
#if LF_WEIGHTED_JOINT
        if (!isfinite(score)) return;
        float key = lfWeightedNeighborKey(group, score, target, seed);
        // Revisited groups use identical keys. Evicted keys cannot re-enter:
        // the full heap's cutoff only improves as enumeration proceeds.
        insertWeightedKey(group, key);
#else
        if (rankedHeap) { insertRanked(group, score); return; }
        // Reject below the full pool's cutoff before touching all 25 entries.
        if (count == kLFPool && (score < scores[kLFPool - 1] ||
            (score == scores[kLFPool - 1] && group >= groups[kLFPool - 1]))) return;
        uint pos = count;
        for (uint i = 0; i < count; ++i)
        {
            if (groups[i] == group) return;
            if (pos == count && (score > scores[i] || (score == scores[i] && group < groups[i]))) pos = i;
        }
        if (pos >= kLFPool) return;
        uint last = min(count, kLFPool - 1);
        for (uint i = last; i > pos; --i) { groups[i] = groups[i - 1]; scores[i] = scores[i - 1]; }
        groups[pos] = group; scores[pos] = score; count = min(count + 1, kLFPool);
#endif
    }
};

#if LF_WEIGHTED_MULTIROUND
// Only used for interlaced singleton targets. Geometry is enumerated once;
// each round retains its own unchanged race keys and independent sample.
struct LFJointPool
{
    LFNeighborPool rounds[LF_WEIGHTED_ROUNDS];
#if LF_CAPTURE_NEIGHBORS
    uint diagnosticVisits, diagnosticPositive;
#endif
    [mutating] void insert(uint group, float2 scores)
    {
        [unroll] for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
            rounds[round].insert(group, round + LF_WEIGHTED_FIRST_ROUND == 0 ? scores.x : scores.y);
    }
    [mutating] void finishRanked() {}
};
#else
typedef LFNeighborPool LFJointPool;
#endif

struct LFNeighborhood
{
    LightField lf;
    StructuredBuffer<LFGroup> groups;
    StructuredBuffer<uint> groupViews;
    StructuredBuffer<uint> targetGroups;
    StructuredBuffer<uint> offsets;
    StructuredBuffer<uint> indices;
    StructuredBuffer<float3> cachedGuidance; // shear, miss flag, exact calibrated view
    StructuredBuffer<LFCompatibilityHit> compatibilityHits;
    bool useCachedCoordinates;
    uint2 cells;
    float3 anchorWeights;
    uint mode; // None, S, A, combined, joint, interlaced disk, quilt disk
    uint spatialCount;
    uint angularCount;
    float spatialRadius;
    uint angularRadius;
    bool epiGuided;
    bool angularRefill;
#if LF_ANALYTIC_EPI || LF_DIRECT_EPI
    StructuredBuffer<float4> epiPrimaryGuide; // actual primary sample xyz and depth-derived shear
    bool useEPIPrimaryGuide;
#if LF_DIRECT_EPI
    LFEPIDirect epiDirect;
    uint selectionRound;
#else
    LFEPISelector epi;
#if LF_EPI_COMPATIBILITY
    float epiCompatibilityAlpha, epiCompatibilitySolidAngle, epiCompatibilityNormalPower;
#endif
#endif
#endif
    bool freshSources;
    uint selectionSeed;
    uint ssatGatherRadius;
    float ssatSpatialSigma, ssatAngularSigma;
    float compatibilitySolidAngle, compatibilityNormalPower;

    LFNeighborPool newPool(uint id)
    {
        LFNeighborPool pool = {};
#if LF_WEIGHTED_JOINT
        pool.target = id; pool.seed = selectionSeed;
#else
        pool.rankedHeap = true;
#endif
        return pool;
    }

    LFJointPool newJointPool(uint id)
    {
#if LF_WEIGHTED_MULTIROUND
        LFJointPool pool = {};
        [unroll] for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
        {
            pool.rounds[round] = newPool(id);
            pool.rounds[round].seed = selectionSeed + 0x9e3779b9u * (round + LF_WEIGHTED_FIRST_ROUND);
        }
        return pool;
#else
        return newPool(id);
#endif
    }

    uint jointGroup(uint id)
    {
#if LF_WEIGHTED_MULTIROUND
        return id; // OFF grouping emits group i containing target i.
#else
        return lfGroupIndex(targetGroups, id);
#endif
    }

#if LF_WEIGHTED_MULTIROUND
    float2 singletonScores(uint id, float r2)
    {
        float value = r2 <= 1.f + 1e-6f ? exp(-9.f * r2) : 0.f;
        float weight = anchorWeights[lf.channel(id)];
        // Preserve first-round multiply/divide rounding for unequal weights.
        return float2((weight * value) / weight, value);
    }
#endif

    float3 coordinate(uint id)
    {
        if (useCachedCoordinates && lf.params.representation == 1)
        {
            uint2 p = lf.pixel(id);
            return float3(float(3u * p.x + lf.channel(id)) / 3.f, float(p.y), cachedGuidance[id].z);
        }
        float3 q = lf.center(id);
        if (lf.params.representation == 1) q.x /= 3.f;
        return q;
    }

    // x: horizontal EPI shear, y: nominal ray missed geometry (not vertical shear).
    float2 depthGuidance(uint id)
    {
        Ray ray = lf.ray(id, 0.f);
        SceneRayQuery<USE_ALPHA_TEST != 0> query;
        float t;
        HitInfo hit = query.traceRay(ray, t);
        float depth = t * dot(ray.dir, normalize(lf.camera.w));
        float inverseDepth = hit.isValid() && depth > 1e-6f ? 1.f / depth : 0.f;
        float width = lf.params.representation == 1 ? lf.params.frameDim.x : lf.tileDim().x;
        return float2(0.5f * width * length(lf.camera.w) / length(lf.camera.u) * lf.params.viewSpacing *
            (1.f / lf.params.convergenceDistance - inverseDepth), hit.isValid() ? 0.f : 1.f);
    }

    float2 depthShear(uint id) { return float2(depthGuidance(id).x, 0.f); }

    float memberWeight(uint id)
    {
        return freshSources && lf.params.representation == 1 ? anchorWeights[lf.channel(id)] : 1.f;
    }

    float score(uint groupID, float3 q, float2 shear, bool joint)
    {
        LFGroup group = lfLoadGroup(groups, groupViews, groupID);
        float result = 0.f, mass = 0.f;
        for (uint i = 0; i < group.count; ++i)
        {
            float3 delta = coordinate(group.members[i]) - q;
            float2 xy = (delta.xy - shear * delta.z) / spatialRadius;
            float angular = delta.z / float(angularRadius);
            float r2 = dot(xy, xy) + (joint ? angular * angular : 0.f);
            float weight = memberWeight(group.members[i]);
            result += weight * (r2 <= 1.f + 1e-6f ? exp(-9.f * r2) : 0.f);
            mass += weight;
        }
        return result / mass;
    }

    // Only the first supported member in the fixed group order proposes this
    // group. The analytic bounds enumerate every supported member, so this
    // removes duplicate member proposals without dropping any eligible group.
    bool isJointRepresentative(uint groupID, uint member, float3 q, float2 shear)
    {
        LFGroup group = lfLoadGroup(groups, groupViews, groupID);
        for (uint i = 0; i < group.count; ++i)
        {
            if (group.members[i] == member) return true;
            float3 delta = coordinate(group.members[i]) - q;
            float2 xy = (delta.xy - shear * delta.z) / spatialRadius;
            float angular = delta.z / float(angularRadius);
            if (dot(xy, xy) + angular * angular <= 1.f + 1e-6f) return false;
        }
        return false;
    }

    void search(uint id, uint view, float3 q, float2 shear, bool joint, inout LFJointPool pool)
    {
        if (view >= lf.params.viewCount) return;
        uint own = jointGroup(id);
        float v = lf.params.representation == 1 ? float(view) + 0.5f - 0.5f * lf.params.viewCount : float(view) - 0.5f * float(lf.params.viewCount - 1);
        // Interlaced index labels are already reversed; quilt labels are not.
        if (lf.params.reverseViews != 0 && lf.params.representation == 2) v = -v;
        float2 center = q.xy + shear * (v - q.z);
        float pad = spatialRadius + abs(shear.x); // Fractional phase within a view bin.
        int2 lo = max(int2(floor((center - pad) / 16.f)), 0);
        int2 hi = min(int2(floor((center + pad) / 16.f)), int2(cells) - 1);
        for (int y = lo.y; y <= hi.y; ++y) for (int x = lo.x; x <= hi.x; ++x)
        {
            uint bin = (view * cells.y + y) * cells.x + x;
            for (uint i = offsets[bin]; i < offsets[bin + 1]; ++i)
            {
                uint group = indices[i];
                if (group != own)
                {
#if LF_WEIGHTED_MULTIROUND
                    float3 delta = coordinate(group) - q;
                    float2 xy = (delta.xy - shear * delta.z) / spatialRadius;
                    float angular = delta.z / float(angularRadius);
                    pool.insert(group, singletonScores(group, dot(xy, xy) + (joint ? angular * angular : 0.f)));
#else
                    pool.insert(group, score(group, q, shear, joint));
#endif
                }
            }
        }
    }

    uint requestedCount()
    {
#if LF_QUILT_DISK
#if LF_QUILT_COMBINED_SA
        return spatialCount + angularCount;
#else
        return 6u;
#endif
#elif LF_DIRECT_EPI
        return epiDirect.neighborCount;
#elif LF_ANALYTIC_EPI
        return epi.neighborCount;
#else
        if (mode == 0) return 0;
        if (mode == 1 || mode == 5) return spatialCount;
        if (mode == 2) return angularCount;
        return mode == 4 ? min(8u, spatialCount + angularCount) : spatialCount + angularCount;
#endif
    }

    LFJointPool buildJointPoolIndexed(uint id, float2 shear)
    {
        LFJointPool pool = newJointPool(id);
        uint ownView = lfLoadGroup(groups, groupViews, jointGroup(id)).view;
        float3 q = coordinate(id);
        for (int dv = -int(angularRadius); dv <= int(angularRadius); ++dv)
            search(id, uint(int(ownView) + dv), q, shear, true, pool);
        pool.finishRanked();
        return pool;
    }

    // Preserve the indexed builder's group eligibility, independently of its
    // traversal order. A group's eligible member need not be the member whose
    // cell the old search visits. Check every member, just as its CSR index does.
    bool indexedJointGroupVisible(uint groupID, uint ownView, float3 q, float2 shear)
    {
        uint view = lfLoadGroup(groups, groupViews, groupID).view;
        if (abs(int(view) - int(ownView)) > int(angularRadius)) return false;
        float v = float(view) + 0.5f - 0.5f * lf.params.viewCount;
        float2 center = q.xy + shear * (v - q.z);
        float pad = spatialRadius + abs(shear.x);
        int2 lo = max(int2(floor((center - pad) / 16.f)), 0);
        int2 hi = min(int2(floor((center + pad) / 16.f)), int2(cells) - 1);
#if LF_WEIGHTED_MULTIROUND
        int2 cell = int2(lf.pixel(groupID) / 16u);
        return all(cell >= lo) && all(cell <= hi);
#else
        LFGroup group = lfLoadGroup(groups, groupViews, groupID);
        for (uint i = 0; i < group.count; ++i)
        {
            int2 cell = int2(lf.pixel(group.members[i]) / 16u);
            if (all(cell >= lo) && all(cell <= hi)) return true;
        }
        return false;
#endif
    }

    LFJointPool buildJointPoolAnalytic(uint id, float2 shear, bool nominalMiss = false)
    {
        // The bounded FP32 broad phase is only used in its numerically safe
        // domain. Unusual calibration/radii/disparities use the existing search.
        float L = lf.params.lineCount, N = float(lf.params.viewCount);
        float Rs = spatialRadius, Rv = float(angularRadius), alpha = shear.x;
        if (lf.params.representation != 1 || lf.params.interlacedViewMode != 0 || shear.y != 0.f ||
            !isfinite(alpha) || abs(alpha) > 4096.f || Rs < 0.25f || Rs > 4096.f ||
            L < 1.f || L > 4096.f || N > 4096.f || any(lf.params.frameDim > 65536u))
            return buildJointPoolIndexed(id, shear);

        LFJointPool pool = newJointPool(id);
        uint own = jointGroup(id), ownView = lfLoadGroup(groups, groupViews, own).view;
        float3 q = coordinate(id);
        uint2 pixel = lf.pixel(id);
        float n0 = float(3u * pixel.x + lf.channel(id));
        float sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
        float a = sign * N / L, k = 1.f / 3.f - alpha * a;
        float invS2 = 1.f / (Rs * Rs), invV2 = 1.f / (Rv * Rv);
        float A = k * k * invS2 + a * a * invV2;
        if (!isfinite(A) || A < 1e-12f) return buildJointPoolIndexed(id, shear);

        // 32u bounds the short calibrated arithmetic chains, including the
        // rounded tilted row, sum, offset, quotient and continuous view. Bounds
        // use magnitudes before cancellation. Period overlap covers phase wraps.
        // The same allowance covers forming D in the analytic branch.
        const float guard = 32.f * 5.960464477539063e-8f;
        float lastN = float(3u * lf.params.frameDim.x - 1u);
        float rowMagnitude = abs(3.f * float(lf.params.frameDim.y - 1u) * lf.params.tanTilt);
        float rawError = guard * ((lastN + rowMagnitude + abs(lf.params.offset)) / L + 1.f);
        float viewError = N * (2.f * rawError + guard);
        float spatialError = guard * (lastN / 3.f + abs(alpha) * N + 1.f);
        // Triangle inequality in normalized (EPI residual, row, view) space.
        // Include the actual r2 <= 1 + 1e-6 predicate, not just the ideal ellipse.
        float gamma = 1.00001f + (spatialError + abs(alpha) * viewError) / Rs + viewError / Rv;
        // A miss has zero inverse depth and a finite, constant convergence
        // shear. Keep its full conservative expansion; the expansion-size cap
        // must not route ordinary background rays back through indexed search.
        if (!isfinite(gamma) || (!nominalMiss && gamma > 1.25f) || rawError > 0.01f)
            return buildJointPoolIndexed(id, shear);

        int yMin = max(0, int(floor(q.y - gamma * Rs)) - 1);
        int yMax = min(int(lf.params.frameDim.y) - 1, int(ceil(q.y + gamma * Rs)) + 1);
        for (int y = yMin; y <= yMax; ++y)
        {
            float dy = float(y) - q.y;
            float rowBudget = gamma * gamma - dy * dy * invS2;
            if (rowBudget < -guard * (gamma * gamma + 1.f)) continue;
            float halfX = sqrt(max(0.f, rowBudget) + guard) * sqrt(Rs * Rs + alpha * alpha * Rv * Rv);
            int nMin = max(0, int(floor(n0 - 3.f * halfX)) - 2);
            int nMax = min(int(lastN), int(ceil(n0 + 3.f * halfX)) + 2);
            float by = 3.f * float(y) * lf.params.tanTilt - lf.params.offset;
            int mMin = int(floor((float(nMin) + by) / L - rawError)) - 1;
            int mMax = int(floor((float(nMax) + by) / L + rawError)) + 1;
            int previousFirst = 1, previousLast = 0;
            for (int m = mMin; m <= mMax; ++m)
            {
                float D = sign * (N * ((n0 + by) / L - float(m)) - 0.5f * N) - q.z;
                float center = D * (alpha * k * invS2 - a * invV2) / A;
                float minimum = dy * dy * invS2 + D * D * invS2 * invV2 / (9.f * A);
                float remaining = gamma * gamma - minimum;
                float uncertainty = guard * 8.f * (gamma * gamma + abs(minimum) + 1.f);
                if (remaining < -uncertainty) continue;

                // Closed broad intervals intentionally include both period
                // endpoints. Actual shader coordinates/scoring decide support.
                // Ambiguous tangencies expand instead of dropping candidates.
                float halfN = sqrt(max(0.f, remaining + uncertainty) / A);
                float endpointPad = 2.f + guard * 8.f * (abs(n0) + abs(center) + halfN + abs(by) + abs(float(m) * L));
                float left = max(n0 + center - halfN - endpointPad, (float(m) - rawError) * L - by - endpointPad);
                float right = min(n0 + center + halfN + endpointPad, (float(m + 1) + rawError) * L - by + endpointPad);
                // Every supported member must also satisfy the angular bound.
                // Invert it independently of the potentially ill-conditioned
                // EPI quadratic. Include calibration error and cancellation in
                // forming the endpoint, without the quadratic's two-address pad.
                // Overlapping period enumeration still covers calibrated wraps.
                float angularCenter = (float(m) + 0.5f + sign * q.z / N) * L - by;
                float angularPad = guard * 8.f * (abs(float(m) * L) + abs(by) + abs(angularCenter) + L + 1.f);
                float angularHalf = (Rv * 1.00001f + viewError) * L / N + angularPad;
                left = max(left, angularCenter - angularHalf);
                right = min(right, angularCenter + angularHalf);
                int first = max(nMin, int(ceil(left)));
                int last = min(nMax, int(floor(right)));
                for (int n = first; n <= last; ++n)
                {
                    // Neighboring conservative period intervals overlap. An
                    // address's eligibility and group score are immutable here.
                    if (n >= previousFirst && n <= previousLast) continue;
                    uint member = lf.targetID(uint2(uint(n) / 3u, uint(y)), uint(n) % 3u);
                    uint group = jointGroup(member);
                    if (group == own || abs(int(lfLoadGroup(groups, groupViews, group).view) - int(ownView)) > int(angularRadius)) continue;
                    // A conservative branch can contain extra addresses. The
                    // existing member predicate is the final support authority.
                    float3 delta = coordinate(member) - q;
                    float2 xy = (delta.xy - shear * delta.z) / spatialRadius;
                    float angular = delta.z / float(angularRadius);
                    float r2 = dot(xy, xy) + angular * angular;
                    if (r2 > 1.f + 1e-6f) continue;
#if !LF_WEIGHTED_MULTIROUND
                    if (!isJointRepresentative(group, member, q, shear)) continue;
#endif
                    if (!indexedJointGroupVisible(group, ownView, q, shear)) continue;
                    // score() evaluates ALL members and their full weight mass.
                    // No address-level density or partial-group normalization.
                    // insert() streams a bounded, deterministic, unique top 25.
#if LF_WEIGHTED_MULTIROUND
                    pool.insert(group, singletonScores(member, r2));
#else
                    pool.insert(group, score(group, q, shear, true));
#endif
                }
                previousFirst = first; previousLast = last;
            }
        }
        pool.finishRanked();
        return pool;
    }

    LFJointPool buildJointPoolSSATReference(uint id, float2 shear)
    {
        LFJointPool pool = newJointPool(id);
        LFSSATQueries queries;
        queries.initialize(lf, coordinate(id), shear, ssatGatherRadius, ssatSpatialSigma, ssatAngularSigma);
#if LF_COMPATIBILITY_PRUNED
        LFCompatibilityHit targetHit = compatibilityHits[id];
        float targetRadius = max(length(targetHit.positionW - lf.ray(id, 0.f).origin) *
            sqrt(compatibilitySolidAngle / 3.14159265358979323846f), 1e-6f);
#endif
        // Query-centered, index-free gathering. The nine spatial windows at a
        // given view are visited as their exact union, with no bounding scan
        // over empty space between distant angular query centers.
        for (uint query = 0; query < 7; ++query)
        {
            if ((queries.validMask & (1u << query)) == 0) continue;
#if LF_SSAT_UNIFORM
            int extent = int(ssatGatherRadius) + LF_SSAT_UNIFORM_STEP;
#else
            int extent = int(ssatGatherRadius + 1u);
#endif
            int2 lo = max(queries.bases[query] - extent, 0);
            int2 hi = min(queries.bases[query] + extent, int2(lf.params.frameDim) - 1);
            for (int y = lo.y; y <= hi.y; ++y) for (int x = lo.x; x <= hi.x; ++x)
            {
                int2 pixel = int2(x, y);
                if (!queries.firstVisit(query, pixel)) continue;
                for (uint channel = 0; channel < 3; ++channel)
                {
                    uint candidate = lf.targetID(uint2(pixel), channel);
                    if (candidate == id) continue;
#if LF_SSAT_UNIFORM
                    bool admitted = false;
                    for (uint family = 0; family < 7; ++family)
                        admitted = admitted || queries.cutoffFamilyAllows(lf, family, pixel, channel);
                    if (!admitted) continue;
#endif
                    float w = queries.weight(coordinate(candidate), pixel);
#if LF_WEIGHTED_MULTIROUND && LF_CAPTURE_NEIGHBORS
                    ++pool.diagnosticVisits;
                    pool.diagnosticPositive += uint(w > 0.f && isfinite(w));
#endif
#if LF_COMPATIBILITY_PRUNED
                    w *= lfCompatibilityWeight(targetHit, compatibilityHits[candidate],
                        targetRadius, compatibilityNormalPower);
#endif
#if LF_WEIGHTED_MULTIROUND
                    pool.insert(candidate, float2(w));
#else
                    pool.insert(candidate, w);
#endif
                }
            }
        }
        return pool;
    }

    LFJointPool buildJointPoolSSATPruned(uint id, float2 shear)
    {
        LFJointPool pool = newJointPool(id);
        LFSSATQueries queries;
        queries.initialize(lf, coordinate(id), shear, ssatGatherRadius, ssatSpatialSigma, ssatAngularSigma);
#if LF_COMPATIBILITY_PRUNED
        LFCompatibilityHit targetHit = compatibilityHits[id];
        float3 targetEye = lf.ray(id, 0.f).origin;
        float targetRadius = max(length(targetHit.positionW - targetEye) *
            sqrt(compatibilitySolidAngle / 3.14159265358979323846f), 1e-6f);
#endif
        int targetY = int(lf.pixel(id).y);
        for (int y = max(0, targetY - kLFSSATWindowRadius); y <= min(int(lf.params.frameDim.y) - 1, targetY + kLFSSATWindowRadius); ++y)
        {
            float wy = queries.horizontalShearRowWeight(y);
            uint masks[7];
            for (uint i = 0; i < 7; ++i) masks[i] = 0;
            for (uint i = 0; i < 7; ++i)
            {
                int4 ranges = queries.prunedRanges(lf, i, y);
                int base = 3 * (queries.bases[i].x - kLFSSATWindowRadius);
                uint remaining = lfSSATIntervalMask(ranges.x, ranges.y, base) |
                    lfSSATIntervalMask(ranges.z, ranges.w, base);
                // Earlier query windows own overlapping addresses, even when
                // their own pruned angular range did not enumerate the address.
                // Intersect windows in query order to preserve firstVisit().
                for (uint previous = 0; previous < i && remaining != 0u; ++previous)
                {
                    if ((queries.validMask & (1u << previous)) == 0u ||
                        abs(y - queries.bases[previous].y) > kLFSSATWindowRadius) continue;
                    int previousBase = 3 * (queries.bases[previous].x - kLFSSATWindowRadius);
                    uint owned = remaining & lfSSATIntervalMask(previousBase, previousBase + kLFSSATWindowLastStripe, base);
                    if (owned == 0u) continue;
                    int offset = base - previousBase;
                    masks[previous] |= offset >= 0 ? owned << uint(offset) : owned >> uint(-offset);
                    remaining &= ~owned;
                }
                masks[i] |= remaining;
            }
            for (uint i = 0; i < 7; ++i) while (masks[i] != 0)
            {
                uint bit = firstbitlow(masks[i]); masks[i] &= masks[i] - 1u;
                uint n = uint(3 * (queries.bases[i].x - kLFSSATWindowRadius)) + bit;
                uint candidate = uint(y) * (3u * lf.params.frameDim.x) + n;
                if (candidate == id) continue;
                float3 q = coordinate(candidate);
                int2 pixel = int2(n / 3u, y);
                float angularWeights[7];
                float upperWeight = queries.weightUpperBound(q, pixel, wy, angularWeights);
                if (!(upperWeight > 0.f)) continue;
#if LF_WEIGHTED_MULTIROUND
                float numerators[LF_WEIGHTED_ROUNDS];
                uint survivingRounds = 0;
                [unroll] for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
                {
                    float e = lfWeightedNeighborNumerator(candidate, id, pool.rounds[round].seed);
                    numerators[round] = e;
                    if (!pool.rounds[round].rejectsWeightBound(e, upperWeight)) survivingRounds |= 1u << round;
                }
                if (survivingRounds == 0) continue;
#if LF_COMPATIBILITY_PRUNED
                float compatibility = lfCompatibilityWeight(targetHit, compatibilityHits[candidate],
                    targetRadius, compatibilityNormalPower);
                if (!(compatibility > 0.f) || !isfinite(compatibility)) continue;
                upperWeight *= compatibility;
                [unroll] for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
                    if ((survivingRounds & (1u << round)) != 0 &&
                        pool.rounds[round].rejectsWeightBound(numerators[round], upperWeight))
                        survivingRounds &= ~(1u << round);
                if (survivingRounds == 0) continue;
#endif
                float w = queries.weightFromAngularRow(q, pixel, wy, angularWeights);
#if LF_COMPATIBILITY_PRUNED
                w *= compatibility;
#endif
                if (!(w > 0.f) || !isfinite(w)) continue;
                [unroll] for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
                    if ((survivingRounds & (1u << round)) != 0) pool.rounds[round].insertWeightedKey(candidate, numerators[round] / w);
#elif LF_WEIGHTED_JOINT
                float e = lfWeightedNeighborNumerator(candidate, id, pool.seed);
                if (pool.rejectsWeightBound(e, upperWeight)) continue;
#if LF_COMPATIBILITY_PRUNED
                float compatibility = lfCompatibilityWeight(targetHit, compatibilityHits[candidate],
                    targetRadius, compatibilityNormalPower);
                if (!(compatibility > 0.f) || !isfinite(compatibility)) continue;
                if (pool.rejectsWeightBound(e, upperWeight * compatibility)) continue;
#endif
                float w = queries.weightFromAngularRow(q, pixel, wy, angularWeights);
#if LF_COMPATIBILITY_PRUNED
                w *= compatibility;
#endif
                if (w > 0.f && isfinite(w)) pool.insertWeightedKey(candidate, e / w);
#else
                float w = queries.weightFromAngularRow(q, pixel, wy, angularWeights);
#if LF_COMPATIBILITY_PRUNED
                w *= lfCompatibilityWeight(targetHit, compatibilityHits[candidate],
                    targetRadius, compatibilityNormalPower);
#endif
                pool.insert(candidate, w);
#endif
            }
        }
        return pool;
    }

    LFJointPool buildJointPoolSSAT(uint id, float2 shear)
    {
#if LF_SSAT_PRUNED
        return buildJointPoolSSATPruned(id, shear);
#else
        return buildJointPoolSSATReference(id, shear);
#endif
    }

#if LF_SSAT_ENVELOPE
    void drawSSATEnvelope(inout LFSSATEnvelope envelope, LFSSATQueries queries, uint id, uint round,
        out uint selected[kLFSlots], out uint4 statistics)
    {
        for (uint s = 0; s < kLFSlots; ++s) selected[s] = kLFInvalid;
        statistics = 0;
        envelope.reset();
        statistics.z = envelope.validLayout ? 0u : 1u;
        SampleGenerator rng = SampleGenerator(uint2(id, 0x45504945u), selectionSeed + 0x9e3779b9u * round);
        uint count = 0;
        for (uint attempt = 0; attempt < LF_SSAT_ATTEMPT_CAP && count < LF_REUSE_SLOTS; ++attempt)
        {
            ++statistics.x;
            uint candidate = envelope.propose(rng);
            if (candidate == kLFInvalid) break;
#if LF_SSAT_ENVELOPE_FIXED
            // Conditioning a fixed corrected proposal on unseen IDs has the
            // same ideal sequential weighted-without-replacement law.
            bool used = false;
            for (uint s = 0; s < count; ++s) used = used || selected[s] == candidate;
            if (used) continue;
#endif
            // Full W remains faster here on the measured D3D12 native workload
            // than interleaving cached atom lookups with conditional tail kernels.
            float w = queries.weight(coordinate(candidate), int2(lf.pixel(candidate)));
            if (!(w > 0.f) || !isfinite(w)) continue;
            float h = envelope.height(lf, queries, candidate);
            statistics.z += h < w ? 1u : 0u; // A bound violation fails diagnostic acceptance.
            if (sampleNext1D(rng) * h < w)
            {
                selected[count++] = candidate;
#if !LF_SSAT_ENVELOPE_FIXED
                envelope.remove(lf, queries, candidate);
#endif
            }
        }
        if (count < LF_REUSE_SLOTS)
        {
            statistics.y = 1;
            // Fresh independent race on the residual labels, conditional on the
            // committed prefix. Keep empty proposals; never inspect reservoirs.
            LFNeighborPool residual = newPool(id);
            residual.seed = (selectionSeed + 0x9e3779b9u * round) ^ 0x46414c4cu;
            for (uint k = 0; k < 7; ++k)
            {
                if ((queries.validMask & (1u << k)) == 0) continue;
                int2 lo = max(queries.bases[k] - 2, 0);
                int2 hi = min(queries.bases[k] + 2, int2(lf.params.frameDim) - 1);
                for (int y = lo.y; y <= hi.y; ++y) for (int x = lo.x; x <= hi.x; ++x)
                {
                    if (!queries.firstVisit(k, int2(x, y))) continue;
                    for (uint c = 0; c < 3; ++c)
                    {
                        uint candidate = lf.targetID(uint2(x, y), c);
                        bool used = candidate == id;
                        for (uint s = 0; s < count; ++s) used = used || selected[s] == candidate;
                        if (!used) residual.insert(candidate, queries.weight(coordinate(candidate), int2(x, y)));
                    }
                }
            }
            uint tail[kLFSlots];
            for (uint s = 0; s < kLFSlots; ++s) tail[s] = kLFInvalid;
            drawPool(residual, LF_REUSE_SLOTS, rng, tail);
            for (uint s = 0; count < LF_REUSE_SLOTS && tail[s] != kLFInvalid; ++s) selected[count++] = tail[s];
        }
        statistics.w = count;
    }
#endif

    LFJointPool buildJointPool(uint id, float2 shear, bool nominalMiss = false)
    {
#if LF_SSAT_JOINT
        return buildJointPoolSSAT(id, shear);
#elif LF_ANALYTIC_JOINT
        return buildJointPoolAnalytic(id, shear, nominalMiss);
#else
        return buildJointPoolIndexed(id, shear);
#endif
    }

    void drawPool(inout LFNeighborPool pool, uint requested, inout SampleGenerator rng, inout uint selected[kLFSlots])
    {
#if LF_WEIGHTED_JOINT
        // Only sort the final small sample. Ascending race keys give the
        // sequential weight-proportional order, independent of traversal.
        while (pool.count > 0)
        {
            selected[pool.count - 1u] = pool.groups[0];
            --pool.count;
            if (pool.count > 0)
            {
                pool.groups[0] = pool.groups[pool.count]; pool.scores[0] = pool.scores[pool.count];
                pool.sinkRoot();
            }
        }
#else
        for (uint i = 0; i < requested; ++i)
        {
            if (pool.count > 0)
            {
                uint pick = min(uint(sampleNext1D(rng) * pool.count), pool.count - 1);
                selected[i] = pool.groups[pick];
                pool.groups[pick] = pool.groups[--pool.count];
            }
        }
#endif
    }

#if !LF_WEIGHTED_MULTIROUND
#if LF_ANALYTIC_EPI
    LFEPIRounds buildEPIPools(uint id)
    {
        LFEPIRounds pool = {};
        if (epi.neighborCount == 0) return pool;
        float3 guide;
        float shear;
        if (useEPIPrimaryGuide)
        {
            float4 primary = epiPrimaryGuide[id];
            guide = primary.xyz; shear = primary.w;
        }
        else
        {
            guide = lf.center(id);
            shear = useCachedCoordinates ? cachedGuidance[id].x : depthGuidance(id).x;
        }
        if (!all(isfinite(guide)) || !isfinite(shear)) return pool;
#if LF_EPI_COMPATIBILITY
        // Nominal guide hits are independent of filter jitter, path samples and
        // reservoir selection. Shared across rounds, refreshed each frame.
        LFCompatibilityHit targetHit = compatibilityHits[id];
        float targetRadius = max(length(targetHit.positionW - lf.ray(id, 0.f).origin) *
            sqrt(epiCompatibilitySolidAngle / 3.14159265358979323846f), 1e-6f);
#endif
        uint own = lfGroupIndex(targetGroups, id), ownView = lfLoadGroup(groups, groupViews, own).view;
#if LF_EPI_SPARSE_COVERAGE
        // Fixed work budget over a wider support. Stratify the row-major list of
        // admissible (row, view) pairs, not the six final selection slots. Separate
        // RNG domain leaves the existing independent per-round race keys intact.
        int centerRow = int(floor(guide.y + 0.5f));
        int rowLo = max(0, centerRow - int(epi.rowRadius));
        int rowHi = min(int(lf.params.frameDim.y) - 1, centerRow + int(epi.rowRadius));
        int viewLo = max(0, int(ownView) - int(angularRadius));
        int viewHi = min(int(lf.params.viewCount) - 1, int(ownView) + int(angularRadius));
        if (rowHi < rowLo || viewHi < viewLo) return pool;
        uint viewCount = uint(viewHi - viewLo + 1);
        uint pairCount = uint(rowHi - rowLo + 1) * viewCount;
        uint queryCount = min(24u, pairCount);
        for (uint query = 0; query < queryCount; ++query)
        {
            uint begin = query * pairCount / queryCount;
            uint end = (query + 1u) * pairCount / queryCount;
            uint width = end - begin;
            uint h = lfEPIHash(lfEPIHash(selectionSeed ^ 0x434f5645u) ^
                lfEPIHash(id) ^ lfEPIHash(query ^ 0x726f7773u));
            // Bounded integer draw without modulo bias; every stratum is nonempty.
            uint threshold = (0u - width) % width;
            while (h < threshold) h = lfEPIHash(h + 0x9e3779b9u);
            uint index = begin + h % width;
            uint row = uint(rowLo) + index / viewCount;
            uint view = uint(viewLo) + index % viewCount;
            uint rawView = lf.params.reverseViews != 0 ? lf.params.viewCount - 1u - view : view;
            float2 prediction = epi.projectGuide(guide, shear, epi.representativeCameraView(lf, rawView));
            if (!all(isfinite(prediction))) continue;
            float2 sourceViews;
            uint2 hits = epi.bracket(lf, 3.f * prediction.x - 0.5f, row, rawView, sourceViews);
            for (uint sideHit = 0; sideHit < 2; ++sideHit)
            {
                if (hits[sideHit] == kLFInvalid) continue;
                uint address = row * (3u * lf.params.frameDim.x) + hits[sideHit];
                float logScore;
                if (address != own && epi.scoreCoordinate(float3(hits[sideHit], row, sourceViews[sideHit]), guide, shear, logScore))
                    pool.offer(epi.neighborCount, selectionSeed, id, address, address, logScore, false);
            }
        }
#else
        uint queried = 0;
#if LF_EPI_STRATIFIED && LF_EPI_MULTIROUND
        // Find the middle of the actual queried angular interval, including
        // clipped view boundaries. This visits view numbers, not candidate geometry.
        uint queryCount = 0, minView = ownView, maxView = ownView;
        for (uint d = 0; d <= angularRadius && queryCount < epi.viewBudget; ++d)
        for (uint s = 0; s < (d == 0 ? 1u : 2u) && queryCount < epi.viewBudget; ++s)
        {
            int v = int(ownView) + (s == 0 ? -int(d) : int(d));
            if (v < 0 || v >= int(lf.params.viewCount)) continue;
            minView = min(minView, uint(v)); maxView = max(maxView, uint(v)); ++queryCount;
        }
        uint splitView = (minView + maxView + 1u) / 2u;
#endif
        // Geometry is visited once. Every round receives its independent race
        // key for the same candidate and score; source banks are resolved later.
        for (uint distance = 0; distance <= angularRadius && queried < epi.viewBudget; ++distance)
        for (uint side = 0; side < (distance == 0 ? 1u : 2u) && queried < epi.viewBudget; ++side)
        {
            int view = int(ownView) + (side == 0 ? -int(distance) : int(distance));
            if (view < 0 || view >= int(lf.params.viewCount)) continue;
            uint rawView = lf.params.reverseViews != 0 ? lf.params.viewCount - 1u - uint(view) : uint(view);
            ++queried;
            float2 prediction = epi.projectGuide(guide, shear, epi.representativeCameraView(lf, rawView));
            if (!all(isfinite(prediction))) continue;
            int centerRow = int(floor(prediction.y));
            for (int row = max(0, centerRow - int(epi.rowRadius));
                row <= min(int(lf.params.frameDim.y) - 1, centerRow + int(epi.rowRadius)); ++row)
            {
                float2 sourceViews;
                uint2 hits = epi.bracket(lf, 3.f * prediction.x - 0.5f, uint(row), rawView, sourceViews);
                for (uint sideHit = 0; sideHit < 2; ++sideHit)
                {
                    if (hits[sideHit] == kLFInvalid) continue;
                    uint address = uint(row) * (3u * lf.params.frameDim.x) + hits[sideHit];
#if LF_SINGLETON_INTERLACED
                    uint group = address;
#else
                    uint group = lfGroupIndex(targetGroups, address);
#endif
                    float logScore;
                    if (group != own && epi.scoreCoordinate(float3(hits[sideHit], uint(row), sourceViews[sideHit]), guide, shear, logScore))
                    {
                        bool zeroWeight = false;
#if LF_EPI_COMPATIBILITY
                        logScore += lfCompatibilityBlendLogWeight(targetHit, compatibilityHits[address],
                            targetRadius, epiCompatibilityNormalPower, epiCompatibilityAlpha, zeroWeight);
#endif
#if LF_EPI_STRATIFIED && LF_EPI_MULTIROUND
                        uint stratum = 3u * uint(uint(view) >= splitView) + uint(row - centerRow + 1);
                        pool.offerStratified(selectionSeed, id, group, stratum);
#else
                        pool.offer(epi.neighborCount, selectionSeed, id, group, address, logScore, zeroWeight);
#endif
                    }
                }
            }
        }
#endif // LF_EPI_SPARSE_COVERAGE
        return pool;
    }

    void selectEPIJoint(uint id, out uint selected[kLFSlots])
    {
        LFEPIRounds pools = buildEPIPools(id);
        uint ids[kLFEPIWidth]; pools.pools[0].sortedIDs(ids);
        for (uint i = 0; i < kLFSlots; ++i) selected[i] = i < kLFEPIWidth ? ids[i] : kLFInvalid;
    }

#endif
    void select(uint id, inout SampleGenerator rng, out uint selected[kLFSlots])
    {
#if LF_DIRECT_EPI
        uint direct[kLFEPIDirectCapacity];
        epiDirect.select(lf, epiPrimaryGuide[id], id, selectionSeed, selectionRound, direct);
        for (uint i = 0; i < kLFSlots; ++i) selected[i] = i < kLFEPIDirectCapacity ? direct[i] : kLFInvalid;
#elif LF_ANALYTIC_EPI
        selectEPIJoint(id, selected);
#else
        for (uint i = 0; i < kLFSlots; ++i) selected[i] = kLFInvalid;
        uint ownView = lfLoadGroup(groups, groupViews, lfGroupIndex(targetGroups, id)).view;
        float3 q = coordinate(id);
        float2 guidance = (epiGuided || mode == 4) ?
            (useCachedCoordinates ? cachedGuidance[id].xy : depthGuidance(id)) : float2(0);
        float2 shear = float2(guidance.x, 0.f);
        uint written = 0;
        if (mode == 1 || mode == 3 || mode == 4)
        {
            LFNeighborPool pool = {};
            if (mode == 4)
            {
                pool = buildJointPool(id, shear, guidance.y != 0.f);
            }
            else search(id, ownView, q, 0.f, false, pool);
            uint requested = mode == 4 ? requestedCount() : spatialCount;
            // Commit a randomized subset of the geometry-ranked pool. Scores
            // have no role in transport weights or outcome-dependent retries.
            drawPool(pool, requested, rng, selected);
            written += requested;
        }
        if (mode == 2 || mode == 3)
        {
            uint views[64]; uint count = 0;
            for (int dv = -int(angularRadius); dv <= int(angularRadius); ++dv)
            {
                int view = int(ownView) + dv;
                if (dv != 0 && view >= 0 && view < int(lf.params.viewCount)) views[count++] = uint(view);
            }
            for (uint i = 0; i < angularCount; ++i)
            {
                if (count > 0)
                {
                    uint pick = min(uint(sampleNext1D(rng) * count), count - 1);
                    uint view = views[pick]; views[pick] = views[--count];
                    LFNeighborPool pool = {};
                    search(id, view, q, shear, false, pool);
                    if (pool.count == 0 && angularRefill) search(id, view, q, 0.f, false, pool);
                    if (pool.count > 0) selected[written] = pool.groups[0];
                }
                ++written;
            }
        }
#endif
    }
#endif
};

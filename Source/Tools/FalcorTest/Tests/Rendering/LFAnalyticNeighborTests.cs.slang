// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFNeighbors;
import Utils.Sampling.SampleGenerator;
LFNeighborhood gNeighbors;
uint gGroupCount;
uint gTargetCount;
RWStructuredBuffer<uint4> result;
RWStructuredBuffer<float3> coordinateOutput;

[numthreads(64, 1, 1)]
void initializeCoordinates(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < gTargetCount) coordinateOutput[tid.x] = float3(0.f, 0.f, gNeighbors.lf.center(tid.x).z);
}

uint comparePools(LFNeighborPool a, LFNeighborPool b)
{
#if LF_WEIGHTED_JOINT
    // Heap layout is traversal-dependent; compare canonical priority order.
    for (uint i = 0; i < a.count; ++i) for (uint j = i + 1; j < a.count; ++j)
        if (a.worse(a.scores[i], a.groups[i], a.scores[j], a.groups[j]))
        { uint id = a.groups[i]; float s = a.scores[i]; a.groups[i] = a.groups[j]; a.scores[i] = a.scores[j]; a.groups[j] = id; a.scores[j] = s; }
    for (uint i = 0; i < b.count; ++i) for (uint j = i + 1; j < b.count; ++j)
        if (b.worse(b.scores[i], b.groups[i], b.scores[j], b.groups[j]))
        { uint id = b.groups[i]; float s = b.scores[i]; b.groups[i] = b.groups[j]; b.scores[i] = b.scores[j]; b.groups[j] = id; b.scores[j] = s; }
#endif
    uint errors = uint(a.count != b.count);
    for (uint i = 0; i < min(a.count, b.count); ++i)
        errors += uint(a.groups[i] != b.groups[i] || asuint(a.scores[i]) != asuint(b.scores[i]));
    return errors;
}

[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint query = tid.x;
    uint id = query < 3 ? query : (query * 104729u) % gTargetCount;
    LFNeighborhood n = gNeighbors;
    n.selectionSeed = 713u + query * 0x9e3779b9u;
    n.freshSources = (query & 1u) != 0;
    n.spatialRadius = query % 11u == 0 ? 0.125f : (query % 3u == 0 ? 1.f : 8.f);
    n.angularRadius = query % 5u == 0 ? 1u : 4u;
    float sign = n.lf.params.reverseViews != 0 ? -1.f : 1.f;
    float slopes[12] = {0.f, 0.25f, -0.25f, 4.f, -4.f,
        sign * n.lf.params.lineCount / (3.f * n.lf.params.viewCount), 1024.f, 1e5f,
        57.272953f, -57.272953f, 24.535f, 24.537f};
    uint slopeIndex = query % 12u;
    bool nominalMiss = slopeIndex >= 8u;
    float2 shear = float2(slopes[slopeIndex], 0);
    LFNeighborhood cached = n;
    cached.useCachedCoordinates = (query & 2u) != 0;
    LFNeighborPool analytic = cached.buildJointPoolAnalytic(id, shear, nominalMiss);
    LFNeighborPool indexed = n.buildJointPoolIndexed(id, shear);
    LFNeighborPool exhaustive = n.newPool(id);
#if !LF_WEIGHTED_JOINT
    exhaustive.rankedHeap = false; // Independent legacy sorted-insertion oracle.
#endif
    float3 q = n.coordinate(id);
    uint own = n.targetGroups[id], ownView = n.groups[own].view;
    for (uint group = 0; group < gGroupCount; ++group)
        if (group != own && n.indexedJointGroupVisible(group, ownView, q, shear))
            exhaustive.insert(group, n.score(group, q, shear, true));
    uint selectedA[kLFSlots], selectedB[kLFSlots];
    for (uint i = 0; i < kLFSlots; ++i) selectedA[i] = selectedB[i] = kLFInvalid;
    SampleGenerator rngA = SampleGenerator(uint2(query, 7), 713);
    SampleGenerator rngB = SampleGenerator(uint2(query, 7), 713);
    uint4 errors = uint4(comparePools(analytic, exhaustive), comparePools(analytic, indexed), 0, analytic.count);
    n.drawPool(analytic, 6, rngA, selectedA);
    n.drawPool(indexed, 6, rngB, selectedB);
    for (uint i = 0; i < kLFSlots; ++i) errors.z += uint(selectedA[i] != selectedB[i]);
    errors.z += uint(sampleNext1D(rngA) != sampleNext1D(rngB));
    // Exact cache eligibility, including one-ULP changes and invalid guidance.
    float3 previous = float3(57.272953f, 1.f, -4.f);
    errors.z += uint(!lfSameJointGuidance(previous, previous));
    for (uint component = 0; component < 3; ++component)
    {
        float3 changed = previous;
        changed[component] = asfloat(asuint(changed[component]) + 1u);
        errors.z += uint(lfSameJointGuidance(previous, changed));
    }
    errors.z += uint(lfSameJointGuidance(float3(0.f), float3(asfloat(0x80000000u), 0.f, 0.f)));
    float3 invalid = float3(asfloat(0x7f800000u), 1.f, 0.f);
    errors.z += uint(lfSameJointGuidance(invalid, invalid));
    invalid.x = asfloat(0x7fc00000u);
    errors.z += uint(lfSameJointGuidance(invalid, invalid));
    result[query] = errors;
}

#if !LF_WEIGHTED_JOINT
[numthreads(64, 1, 1)]
void rankedHeap(uint3 tid : SV_DispatchThreadID)
{
    LFNeighborPool heap = {}, reference = {};
    heap.rankedHeap = true;
    uint visits = tid.x % 257u;
    for (uint i = 0; i < visits; ++i)
    {
        uint group = (tid.x & 1u) != 0 ? (96u - i % 97u) : (37u * i + tid.x) % 97u;
        // Fixed scores per group, with ties, increasing/decreasing streams,
        // duplicate visits, invalid scores and more than 25 surviving groups.
        float score = tid.x % 3u == 0 ? float(group) : tid.x % 3u == 1 ? float(97u - group) : float(group % 9u);
        if (group == 0) score = asfloat(0x80000000u);
        if (group == 1) score = asfloat(0x7fc00000u);
        if (group == 2) score = -1.f;
        if (group == 3) score = asfloat(0x7f800000u);
        heap.insert(group, score); reference.insert(group, score);
    }
    heap.finishRanked();
    uint errors = comparePools(heap, reference);
    heap.finishRanked(); // Idempotence after the one final sort.
    errors += comparePools(heap, reference);
    uint selectedA[kLFSlots], selectedB[kLFSlots];
    for (uint i = 0; i < kLFSlots; ++i) selectedA[i] = selectedB[i] = kLFInvalid;
    SampleGenerator rngA = SampleGenerator(uint2(tid.x, 17), 713), rngB = SampleGenerator(uint2(tid.x, 17), 713);
    gNeighbors.drawPool(heap, 6, rngA, selectedA);
    gNeighbors.drawPool(reference, 6, rngB, selectedB);
    for (uint i = 0; i < kLFSlots; ++i) errors += uint(selectedA[i] != selectedB[i]);
    errors += uint(sampleNext1D(rngA) != sampleNext1D(rngB));
    result[tid.x] = uint4(errors, visits, 0, 0);
}
#endif

#if LF_WEIGHTED_JOINT
[numthreads(64, 1, 1)]
void weightedSampling(uint3 tid : SV_DispatchThreadID)
{
    LFNeighborPool a = {}, b = {}, empty = {};
    a.seed = b.seed = tid.x; a.target = b.target = tid.x % 97u;
    float weights[3] = {1.f, 3.f, 6.f};
    for (uint i = 0; i < 3; ++i) a.insert(i, weights[i]);
    // Reversed traversal and repeated addresses must not alter the sample.
    for (int j = 2; j >= 0; --j) { b.insert(uint(j), weights[j]); b.insert(uint(j), weights[j]); }
    a.insert(99, 0.f); a.insert(99, -1.f); a.insert(99, asfloat(0x7fc00000u)); a.insert(99, asfloat(0x7f800000u));
    uint errors = comparePools(a, b);
    uint selected[kLFSlots];
    for (uint i = 0; i < kLFSlots; ++i) selected[i] = kLFInvalid;
    LFNeighborhood n = gNeighbors;
    SampleGenerator rng = SampleGenerator(uint2(tid.x, 0), 7);
    n.drawPool(a, 2, rng, selected);
    // Independent full sorting of race keys, rather than the production heap.
    uint ids[3] = {0, 1, 2};
    float keys[3];
    for (uint i = 0; i < 3; ++i) keys[i] = lfWeightedNeighborKey(i, weights[i], b.target, b.seed);
    for (uint i = 0; i < 3; ++i) for (uint j = i + 1; j < 3; ++j)
        if (keys[ids[j]] < keys[ids[i]] || (keys[ids[j]] == keys[ids[i]] && ids[j] < ids[i]))
        { uint tmp = ids[i]; ids[i] = ids[j]; ids[j] = tmp; }
    errors += uint(selected[0] != ids[0] || selected[1] != ids[1]);
    uint first = selected[0], second = selected[1];
    for (uint i = 0; i < kLFSlots; ++i) selected[i] = kLFInvalid;
    n.drawPool(empty, 2, rng, selected);
    uint boundaryErrors = uint(selected[0] != kLFInvalid || selected[1] != kLFInvalid);
    empty.insert(7, 1.f);
    n.drawPool(empty, 2, rng, selected);
    boundaryErrors += uint(selected[0] != 7 || selected[1] != kLFInvalid);
    result[tid.x] = uint4(first, second, errors, boundaryErrors);
}
#endif

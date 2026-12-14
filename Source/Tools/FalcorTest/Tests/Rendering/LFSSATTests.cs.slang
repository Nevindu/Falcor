// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFNeighbors;
import ReSTIRPathTracing.LFSSAT;
import Utils.Sampling.SampleGenerator;
LFNeighborhood gNeighbors;
uint gTargetCount;
RWStructuredBuffer<uint4> result;

// Independent reference: enumerate all 63 query points and their individual
// pixel windows, without the production union, deduplication or factorization.
float referenceWeight(LFNeighborhood n, float3 q, float2 shear, uint candidate, out bool supported)
{
    float3 c = n.coordinate(candidate);
    int2 pixel = int2(n.lf.pixel(candidate));
    float weight = 0.f;
    supported = false;
    for (int du = -3; du <= 3; ++du)
    for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx)
    {
        float3 query = float3(q.xy + shear * float(du) + float2(dx, dy), q.z + float(du));
        float raw = (n.lf.params.reverseViews != 0 ? -query.z : query.z) + 0.5f * n.lf.params.viewCount;
        if (raw < 0.f || raw >= n.lf.params.viewCount) continue;
        if (any(abs(pixel - int2(floor(query.xy))) > int(n.ssatGatherRadius))) continue;
        supported = true;
        float3 d = (c - query) / float3(n.ssatSpatialSigma, n.ssatSpatialSigma, n.ssatAngularSigma);
        weight += exp(-dot(d, d));
    }
    return weight;
}

[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint test = tid.x;
    uint id = test < 3 ? test : test < 6 ? gTargetCount - test + 2 : (test * 104729u) % gTargetCount;
    LFNeighborhood n = gNeighbors;
    n.selectionSeed = 713u + 37u * test;
    float slopes[6] = {0.f, 0.25f, -0.25f, 4.f, -4.f, 57.272953f};
    float2 shear = float2(slopes[test % 6], test % 7 == 0 ? 0.125f : 0.f);
    float3 q = n.coordinate(id);
    LFSSATQueries queries;
    queries.initialize(n.lf, q, shear, n.ssatGatherRadius, n.ssatSpatialSigma, n.ssatAngularSigma);
    LFJointPool actual = n.buildJointPool(id, shear);
    LFJointPool expected = n.newJointPool(id);
    uint4 errors = 0;
    for (uint candidate = 0; candidate < gTargetCount; ++candidate)
    {
        bool supported;
        float w = referenceWeight(n, q, shear, candidate, supported);
        int2 pixel = int2(n.lf.pixel(candidate));
        uint visits = 0;
        for (uint query = 0; query < 7; ++query)
            visits += queries.contains(query, pixel) && queries.firstVisit(query, pixel) ? 1u : 0u;
        errors.x += visits != (supported ? 1u : 0u) ? 1u : 0u;
        float fast = queries.weight(n.coordinate(candidate), pixel);
        errors.y += abs(fast - w) > 1e-6f + 1e-4f * abs(w) ? 1u : 0u;
        if (candidate != id)
        {
#if LF_WEIGHTED_MULTIROUND
            expected.insert(candidate, float2(w));
#else
            expected.insert(candidate, w);
#endif
        }
    }
    for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
    {
#if LF_WEIGHTED_MULTIROUND
        LFNeighborPool a = actual.rounds[round], b = expected.rounds[round];
#else
        LFNeighborPool a = actual, b = expected;
#endif
        uint selectedA[kLFSlots], selectedB[kLFSlots];
        for (uint slot = 0; slot < kLFSlots; ++slot) selectedA[slot] = selectedB[slot] = kLFInvalid;
        SampleGenerator rngA = SampleGenerator(uint2(id, 0x4e454947u), n.selectionSeed + 0x9e3779b9u * round);
        SampleGenerator rngB = rngA;
        n.drawPool(a, LF_REUSE_SLOTS, rngA, selectedA);
        n.drawPool(b, LF_REUSE_SLOTS, rngB, selectedB);
        for (uint slot = 0; slot < kLFSlots; ++slot)
        {
            errors.z += selectedA[slot] != selectedB[slot] ? 1u : 0u;
            errors.w += selectedA[slot] != kLFInvalid ? 1u : 0u;
        }
    }
    result[test] = errors;
}

// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFNeighbors;
import Utils.Sampling.SampleGenerator;
LFNeighborhood gNeighbors;
uint gTargetCount;
RWStructuredBuffer<float3> coordinateOutput;
RWStructuredBuffer<uint2> result;

[numthreads(64, 1, 1)]
void initializeCoordinates(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < gTargetCount) coordinateOutput[tid.x] = float3(0, 0, gNeighbors.lf.center(tid.x).z);
}

[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint query = tid.x;
    uint id = query < 3 ? query : (query * 104729u) % gTargetCount;
    LFNeighborhood n = gNeighbors;
    n.useCachedCoordinates = (query & 1u) != 0;
    n.selectionSeed = 713u + 37u * query;
    n.spatialRadius = query % 11u == 0 ? 0.125f : 8.f;
    n.angularRadius = query % 5u == 0 ? 1u : 4u;
    float sign = n.lf.params.reverseViews != 0 ? -1.f : 1.f;
    float slopes[8] = {0.f, 0.25f, -0.25f, 4.f, -4.f,
        sign * n.lf.params.lineCount / (3.f * n.lf.params.viewCount), 57.272953f, -57.272953f};
    float2 shear = float2(slopes[query % 8u], 0);
    bool miss = query % 8u >= 6u;
#if LF_WEIGHTED_MULTIROUND
    LFJointPool allRounds = n.buildJointPoolAnalytic(id, shear, miss);
#endif
    for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
    {
#if LF_WEIGHTED_MULTIROUND
        LFNeighborPool pool = allRounds.rounds[round];
#else
        n.freshSources = round == 0;
        n.selectionSeed = 713u + 37u * query + 0x9e3779b9u * round;
        // Generic, unspecialized reference: a separate traversal per round.
        LFNeighborPool pool = n.buildJointPoolAnalytic(id, shear, miss);
#endif
        uint selected[kLFSlots];
        for (uint slot = 0; slot < kLFSlots; ++slot) selected[slot] = kLFInvalid;
        SampleGenerator rng = SampleGenerator(uint2(id, 0x4e454947u), 713u + 37u * query + 0x9e3779b9u * round);
        n.drawPool(pool, LF_REUSE_SLOTS, rng, selected);
        uint rngState = asuint(sampleNext1D(rng));
        for (uint slot = 0; slot < kLFSlots; ++slot)
            result[(query * LF_WEIGHTED_ROUNDS + round) * kLFSlots + slot] = uint2(selected[slot], rngState);
    }
}

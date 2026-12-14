// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFNeighbors;
import ReSTIRPathTracing.LFEPISelector;
import Utils.Sampling.SampleGenerator;
RWStructuredBuffer<uint4> result;
uint gCount;
LFNeighborhood gNeighbors;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint trial = tid.x;
    if (trial >= gCount) return;
    LFEPIRounds epi = {};
    LFNeighborhood n = gNeighbors;
    n.selectionSeed = trial + 12345u;
    LFJointPool ssat = n.newJointPool(42u);
    for (uint i = 0; i < 5; ++i)
    {
        epi.offer(2u, n.selectionSeed, 42u, i, i, 0.f);
        ssat.insert(i, float2(1.f));
    }
    [unroll] for (uint round = 0; round < 3; ++round)
    {
        uint a[kLFEPIWidth], b[kLFSlots];
        epi.pools[round].sortedIDs(a);
        for (uint j = 0; j < kLFSlots; ++j) b[j] = kLFInvalid;
        SampleGenerator rng = SampleGenerator(uint2(42u, 0x4e454947u), n.selectionSeed);
        n.drawPool(ssat.rounds[round], 2u, rng, b);
        result[3u * trial + round] = uint4(a[0], a[1], b[0], b[1]);
    }
}

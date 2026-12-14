// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFEPISelector;
import ReSTIRPathTracing.LFCompatibility;

RWStructuredBuffer<uint4> result;
uint gCount, gCase;
float gAlpha;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCount) return;
    LFCompatibilityHit target = {};
    target.normalW = float3(0, 0, 1);
    LFEPIRounds pools = {};
    for (uint j = 0; j < 4; ++j)
    {
        LFCompatibilityHit candidate = {};
        candidate.normalW = float3(0, 0, 1);
        candidate.positionW = float3(float(j) * log(2.f), 0, 0);
        if (j == 3 || gCase == 1 || (gCase == 2 && j > 0)) candidate.normalW = float3(0, 0, -1);
        if (gCase == 3)
        {
            candidate.positionW = float3(j == 1 ? 1000.f : 0.f, 0, 0);
            candidate.normalW = float3(0, 0, j < 2 ? 1.f : -1.f);
        }
        if (gCase == 4)
        {
            candidate.positionW = 0.f;
            candidate.normalW = j == 0 ? float3(0, 0, 1) : j == 1 ? float3(sqrt(0.5f), 0, sqrt(0.5f)) :
                j == 2 ? float3(sqrt(0.75f), 0, 0.5f) : float3(0, 0, -1);
        }
        if (gCase == 5) { target.normalW = 0.f; candidate.normalW = j < 2 ? float3(0) : float3(0, 0, 1); }
        bool zeroWeight;
        float score = lfCompatibilityBlendLogWeight(target, candidate, 1.f, 8.f, gAlpha, zeroWeight);
        pools.offer(2, tid.x * 7919u, 17, j, j, score, zeroWeight);
    }
    uint4 output = 0;
    for (uint round = 0; round < 3; ++round)
    {
        uint ids[kLFEPIWidth]; pools.pools[round].sortedIDs(ids);
        output.w += uint(pools.pools[round].count != 2 || ids[0] == ids[1]);
        for (uint k = 0; k < 2; ++k) output[round] |= 1u << ids[k];
    }
    result[tid.x] = output;
}

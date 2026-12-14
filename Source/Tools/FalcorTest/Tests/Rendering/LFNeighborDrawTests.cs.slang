// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFNeighbors;
import Utils.Sampling.SampleGenerator;
RWStructuredBuffer<uint4> result;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x;
    LFNeighborhood neighborhood = {};
    LFNeighborPool a = {}, b = {}, c = {};
    a.count = b.count = c.count = kLFPool;
    for (uint i = 0; i < kLFPool; ++i) a.groups[i] = b.groups[i] = c.groups[i] = i;
    SampleGenerator rngA = SampleGenerator(uint2(id, 0x4e454947u), 713u);
    SampleGenerator rngB = SampleGenerator(uint2(id, 0x4e454947u), 713u);
    SampleGenerator rngC = SampleGenerator(uint2(id, 0x4e454947u), 713u + 0x9e3779b9u);
    uint first[kLFSlots], repeat[kLFSlots], nextRound[kLFSlots];
    for (uint i = 0; i < kLFSlots; ++i) first[i] = repeat[i] = nextRound[i] = kLFInvalid;
    neighborhood.drawPool(a, 6, rngA, first);
    neighborhood.drawPool(b, 6, rngB, repeat);
    neighborhood.drawPool(c, 6, rngC, nextRound);
    uint errors = 0, changed = 0;
    for (uint i = 0; i < 6; ++i)
    {
        errors += first[i] != repeat[i] || first[i] >= kLFPool || nextRound[i] >= kLFPool;
        changed += first[i] != nextRound[i];
        for (uint j = 0; j < i; ++j) errors += first[i] == first[j] || nextRound[i] == nextRound[j];
    }
    errors += sampleNext1D(rngA) != sampleNext1D(rngB);
    result[id] = uint4(errors, changed, first[0], a.count);
}

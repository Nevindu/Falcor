// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFEPISelector;

RWStructuredBuffer<uint4> result;
uint gCount;

// Permuted unique IDs exercise tie-breaking independently of visit order.
uint candidateID(uint i) { return ((13u * i) % 53u) * 17u + 3u; }
float candidateScore(uint trial, uint epoch, uint id)
{
    if (trial % 3u == 1u) return lfEPILogRace(epoch, trial, id); // All race keys tie at zero.
    if (trial % 3u == 2u)
    {
        if (id % 7u == 0u) return asfloat(0x7fc00000u);
        if (id % 7u == 1u) return asfloat(0x7f800000u);
        if (id % 7u == 2u) return asfloat(0xff800000u);
    }
    return 0.f;
}

[numthreads(64, 1, 1)]
void oracle(uint3 tid : SV_DispatchThreadID)
{
    uint trial = tid.x;
    if (trial >= gCount) return;
    uint candidates = trial % 49u;
    [unroll] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)
    {
        uint epoch = trial + 12345u + 0x9e3779b9u * round;
        LFEPIPool pool = {};
        for (uint visit = 0; visit < candidates; ++visit)
        {
            uint id = candidateID((trial & 1u) ? candidates - visit - 1u : visit);
            pool.offerUnique(LF_REUSE_SLOTS, epoch, trial, id, candidateScore(trial, epoch, id));
        }
        uint selected[kLFEPIWidth]; pool.sortedIDs(selected);
        uint failures = 0, validCount = 0, expectedCount = 0;
        // Exhaustive rank oracle, independent of either heap or insertion logic.
        for (uint i = 0; i < candidates; ++i)
        {
            uint id = candidateID(i);
            float score = candidateScore(trial, epoch, id);
            if (!isfinite(score)) continue;
            ++validCount;
            float key = lfEPILogRace(epoch, trial, id) - score;
            uint rank = 0;
            for (uint j = 0; j < candidates; ++j)
            {
                uint otherID = candidateID(j);
                float otherScore = candidateScore(trial, epoch, otherID);
                if (!isfinite(otherScore)) continue;
                float otherKey = lfEPILogRace(epoch, trial, otherID) - otherScore;
                rank += uint(otherKey < key || (otherKey == key && otherID < id));
            }
            uint found = 0;
            for (uint j = 0; j < kLFEPIWidth; ++j) found += uint(selected[j] == id);
            bool expected = rank < LF_REUSE_SLOTS;
            expectedCount += uint(expected);
            failures += uint(found != uint(expected));
        }
        failures += uint(pool.count != min(validCount, uint(LF_REUSE_SLOTS)) || pool.count != expectedCount);
        for (uint i = 0; i < kLFEPIWidth; ++i)
        {
            if (i >= pool.count) failures += uint(selected[i] != kLFEPIInvalid);
            else if (i > 0) failures += uint(selected[i - 1] >= selected[i]);
        }
        result[trial * LF_EPI_ROUNDS + round] = uint4(failures, kLFEPIFixedSlots, pool.count, 0);
    }
}

[numthreads(64, 1, 1)]
void rates(uint3 tid : SV_DispatchThreadID)
{
    uint trial = tid.x;
    if (trial >= gCount) return;
    LFEPIRounds pools = {};
    for (uint id = 0; id < 12; ++id) pools.offer(LF_REUSE_SLOTS, trial + 12345u, 42u, id, id, 0.f);
    [unroll] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)
    {
        uint selected[kLFEPIWidth]; pools.pools[round].sortedIDs(selected);
        uint mask = 0, failures = 0;
        for (uint i = 0; i < LF_REUSE_SLOTS; ++i)
        {
            failures += uint(selected[i] >= 12);
            uint bit = 1u << (selected[i] % 12u);
            failures += uint((mask & bit) != 0);
            mask |= bit;
        }
        result[trial * LF_EPI_ROUNDS + round] = uint4(mask, failures, kLFEPIFixedSlots, pools.pools[round].count);
    }
}

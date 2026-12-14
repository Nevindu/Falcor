// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFEPISelector;
RWStructuredBuffer<uint4> result;
uint gCount;
uint stratumOf(uint id, uint trial) { return (id * 7u + id / 3u) % (1u + trial % 6u); }
bool precedes(float a, uint ai, float b, uint bi) { return a < b || (a == b && ai < bi); }

[numthreads(64, 1, 1)]
void oracle(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    uint n = t % 49u;
    LFEPIRounds pool = {};
    for (uint i = 0; i < n; ++i)
    {
        uint id = (t & 1u) ? n - 1u - i : i;
        pool.offerStratified(t + 321u, t, id, stratumOf(id, t));
    }
    uint failures = 0;
    [unroll] for (uint r = 0; r < 3; ++r)
    {
        uint epoch = t + 321u + 0x9e3779b9u * r;
        uint winners[6]; uint regions = 0;
        for (uint s = 0; s < 6; ++s)
        {
            winners[s] = kLFEPIInvalid; float best = 1.f;
            for (uint id = 0; id < n; ++id) if (stratumOf(id, t) == s)
            {
                float key = lfEPILogRace(epoch, t, id);
                if (precedes(key, id, best, winners[s])) { best = key; winners[s] = id; }
            }
            regions += uint(winners[s] != kLFEPIInvalid);
        }
        uint selected[kLFEPIWidth]; pool.pools[r].sortedIDs(selected);
        failures += uint(pool.pools[r].count != min(n, 6u));
        for (uint id = 0; id < n; ++id)
        {
            bool winner = winners[stratumOf(id, t)] == id;
            uint rank = 0, found = 0;
            float key = lfEPILogRace(epoch, t, id);
            for (uint other = 0; other < n; ++other)
                if (winners[stratumOf(other, t)] != other &&
                    precedes(lfEPILogRace(epoch, t, other), other, key, id)) ++rank;
            for (uint j = 0; j < 6; ++j) found += uint(selected[j] == id);
            failures += uint(found != uint(winner || rank < 6u - regions));
        }
        for (uint j = 0; j < 6; ++j)
            failures += uint(j < min(n, 6u) ? (selected[j] >= n || (j > 0 && selected[j-1] >= selected[j])) : selected[j] != kLFEPIInvalid);
    }
    result[t] = uint4(failures, 0, 0, 0);
}

[numthreads(64, 1, 1)]
void rates(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x; if (t >= gCount) return;
    LFEPIRounds pool = {};
    for (uint id = 0; id < 24; ++id) pool.offerStratified(t + 12345u, 42u, id, id / 4u);
    uint4 v = 0;
    [unroll] for (uint r = 0; r < 3; ++r)
    {
        uint ids[kLFEPIWidth]; pool.pools[r].sortedIDs(ids);
        uint mask = 0, strata = 0;
        for (uint j = 0; j < 6; ++j) { mask |= 1u << ids[j]; strata |= 1u << (ids[j] / 4u); }
        v[r] = mask; v.w += uint(countbits(mask) != 6 || strata != 63u);
    }
    result[t] = v;
}

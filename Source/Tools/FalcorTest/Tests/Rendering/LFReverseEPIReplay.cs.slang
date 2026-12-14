// SPDX-License-Identifier: BSD-3-Clause
// Untimed validation oracle only. No scene, paths, reuse or renderer integration.
#define LF_EPI_COMPATIBILITY 0
#define LF_EPI_ZERO_FALLBACK 0
#define LF_EPI_STRATIFIED 0
#define LF_EPI_OCCUPIED_PERIODS 0
import ReSTIRPathTracing.LightField;
import ReSTIRPathTracing.LFEPISelector;

LightField gLF;
RWStructuredBuffer<float2> mapping;
StructuredBuffer<float4> guides;
StructuredBuffer<uint4> replayKeys;
StructuredBuffer<float4> settings;
RWStructuredBuffer<uint4> result;
RWStructuredBuffer<float2> raceDetails;
RWStructuredBuffer<float> rngValues;
uint gCount, gFirst;

[numthreads(64, 1, 1)]
void rngGrid(uint3 tid : SV_DispatchThreadID)
{
    uint n = gFirst + tid.x;
    if (n >= 8388608u) return;
    float u = (float(n) + .5f) * (1.f / 8388608.f);
    rngValues[n] = log(-log(u));
}

[numthreads(64, 1, 1)]
void calibration(uint3 tid : SV_DispatchThreadID)
{
    uint id = gFirst + tid.x;
    if (id >= gLF.targetCount()) return;
    uint2 p = gLF.pixel(id);
    float phase = gLF.phase(p, gLF.channel(id));
    precise float scaled = float(double(gLF.params.viewCount) * double(phase));
    precise float v = float(double(scaled) - double(.5f * float(gLF.params.viewCount)));
    uint raw = min(uint(floor(scaled)), gLF.params.viewCount - 1u);
    mapping[id] = float2(gLF.params.reverseViews != 0 ? -v : v, asfloat(raw));
}

[numthreads(64, 1, 1)]
void exhaustive(uint3 tid : SV_DispatchThreadID)
{
    uint query = gFirst + tid.x;
    if (query >= gCount || tid.x >= 256u) return;
    float4 guide = guides[query];
    uint4 input = replayKeys[query];
    uint target = input.x, seed = input.y, capacity = input.w;
    uint n = gLF.params.viewCount, width = 3u * gLF.params.frameDim.x;
    uint ownRaw = asuint(mapping[target].y);
    uint own = gLF.params.reverseViews != 0 ? n - 1u - ownRaw : ownRaw;
    uint mask[3] = {0, 0, 0};
    uint queried = 0;
    for (uint d = 0; d <= 4 && queried < 8; ++d)
    for (uint side = 0; side < (d == 0 ? 1u : 2u) && queried < 8; ++side)
    {
        int v = int(own) + (side == 0 ? -int(d) : int(d));
        if (v < 0 || v >= int(n)) continue;
        uint raw = gLF.params.reverseViews != 0 ? n - 1u - uint(v) : uint(v);
        mask[raw / 32] |= 1u << (raw % 32); ++queried;
    }
    LFEPISelector epi;
    epi.sigmaX = settings[query].x; epi.sigmaY = settings[query].y;
    epi.distanceCutoff = settings[query].z; epi.uniformScore = false;
    LFEPIRounds pools = {};
    uint eligible = 0;
    int row0 = int(floor(guide.y + .5f));
    for (int row = max(0, row0 - 1); row <= min(int(gLF.params.frameDim.y) - 1, row0 + 1); ++row)
    for (uint stripe = 0; stripe < width; ++stripe)
    {
        uint id = uint(row) * width + stripe;
        float2 mapped = mapping[id];
        uint raw = asuint(mapped.y);
        if (id == target || (mask[raw / 32] & (1u << (raw % 32))) == 0) continue;
        float score;
        if (!epi.scoreCoordinate(float3(stripe, row, mapped.x), guide.xyz, guide.w, score)) continue;
        ++eligible;
        pools.offer(capacity, seed, target, id, id, score);
    }
    [unroll] for (uint round = 0; round < 3; ++round)
    {
        uint ids[kLFEPIWidth]; pools.pools[round].sortedIDs(ids);
        uint epoch = seed + 0x9e3779b9u * round;
        for (uint slot = 0; slot < 8; ++slot)
        {
            uint id = ids[slot];
            uint4 value = uint4(kLFEPIInvalid, 0, 0, 0);
            if (id != kLFEPIInvalid)
            {
                float key = 0.f;
                for (uint i = 0; i < pools.pools[round].count; ++i)
                    if (pools.pools[round].groups[i] == id) key = pools.pools[round].keys[i];
                uint h = lfEPIHash(lfEPIHash(epoch ^ 0x4550494eu) ^ lfEPIHash(target) ^ lfEPIHash(id ^ 0x9e3779b9u));
                float u = (float(h >> 9) + .5f) * (1.f / 8388608.f);
                value = uint4(id, asuint(key), h, asuint(u));
                if (slot < 6)
                {
                    float score;
                    uint row = id / width, stripe = id % width;
                    epi.scoreCoordinate(float3(stripe, row, mapping[id].x), guide.xyz, guide.w, score);
                    raceDetails[(query * 3u + round) * 6u + slot] = float2(lfEPILogRace(epoch, target, id), score);
                }
            }
            result[query * 25u + round * 8u + slot] = value;
        }
    }
    result[query * 25u + 24u] = uint4(eligible, pools.pools[0].count, 0, 0);
}

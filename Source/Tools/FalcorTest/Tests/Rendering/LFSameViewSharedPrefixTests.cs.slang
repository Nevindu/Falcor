// Shared-prefix optimization versus the unchanged sector-prefix oracle.
import ReSTIRPathTracing.LFSameViewTable;
import ReSTIRPathTracing.LightField;
import ReSTIRPathTracing.LFRandomDisk;
import Utils.Sampling.SampleGenerator;
LightField gLF;
RWStructuredBuffer<uint> result;
RWStructuredBuffer<uint3> sharedRecords;
uint gWork, gSeed, gMixed;

[numthreads(64, 1, 1)]
void exportCounts(uint3 tid : SV_DispatchThreadID)
{
    uint r = tid.x + 65536u * tid.y;
    if (r < gWork) sharedRecords[r] = lfSameViewSharedPrefixes(r);
}

// Pre-optimization selector. Keep the independent twelve-prefix-search path.
void originalSelect(LightField lf, uint id, uint requested, inout SampleGenerator rng, out uint selected[16])
{
    for (uint i = 0u; i < 16u; ++i) selected[i] = 0xffffffffu;
    if (requested == 0u) return;
    uint width = 3u * lf.params.frameDim.x;
    int2 p = int2(id % width, id / width);
    uint residue = lfSameViewResidue(uint(p.x), uint(p.y)).y;
    uint ownBin = lfSameViewBin(lf, id);
    uint start = lfDiskInteger(rng, 6u);
    for (uint i = 0u; i < min(requested, 6u); ++i)
    {
        uint sector = (start + i) % 6u;
        uint2 counts = lfSameViewCounts(sector, residue);
        if (counts.x + counts.y == 0u) continue;
        int2 q = p + lfSameViewOffset(sector, counts, lfDiskInteger(rng, counts.x + counts.y));
        if (any(q < 0) || q.x >= int(width) || q.y >= int(lf.params.frameDim.y)) continue;
        uint candidate = uint(q.y) * width + uint(q.x);
        if (lfSameViewBin(lf, candidate) == ownBin) selected[i] = candidate;
    }
}

void addResult(uint a, uint b, uint c, uint d)
{
    uint4 sum = uint4(WaveActiveSum(a), WaveActiveSum(b), WaveActiveSum(c), WaveActiveSum(d));
    if (WaveIsFirstLane())
    {
        InterlockedAdd(result[0], sum.x); InterlockedAdd(result[1], sum.y);
        InterlockedAdd(result[2], sum.z); InterlockedAdd(result[3], sum.w);
    }
}

[numthreads(64, 1, 1)]
void samples(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x + 65536u * tid.y;
    if (i >= gWork) return;
    LightField lf = gLF;
    uint id = i, requested = 6u;
    if (gMixed != 0)
    {
        uint width = lf.params.frameDim.x * 3u, height = lf.params.frameDim.y;
        uint n = (i * 2654435761u) % width, y = (i * 2246822519u) % height;
        if (i % 5u == 0u) n = (i & 1u) ? 0u : width - 1u;
        if (i % 7u == 0u) y = (i & 1u) ? 0u : height - 1u;
        id = y * width + n; requested = i % 7u;
        lf.params.reverseViews = (i / 7u) & 1u;
        lf.params.interlacedViewMode = (i / 14u) & 1u;
    }
    uint idErrors = 0u, rngErrors = 0u, filled = 0u;
    for (uint round = 0; round < 3; ++round)
    {
        SampleGenerator rng = SampleGenerator(uint2(id, 0x4449534bu), gSeed + 0x9e3779b9u * round);
        SampleGenerator original = rng;
        uint selected[16], reference[16];
        lfSameViewSelect(lf, id, requested, rng, selected);
        originalSelect(lf, id, requested, original, reference);
        for (uint slot = 0; slot < 16; ++slot)
        {
            idErrors += uint(selected[slot] != reference[slot]);
            filled += uint(selected[slot] != 0xffffffffu);
        }
        for (uint k = 0; k < 4; ++k) rngErrors += uint(rng.next() != original.next());
    }
    addResult(3u, idErrors, rngErrors, filled);
}


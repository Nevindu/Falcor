import ReSTIRPathTracing.LFSameViewTable;
import ReSTIRPathTracing.LightField;
import Utils.Sampling.SampleGenerator;
LightField gLF;
StructuredBuffer<uint4> gCases; // target, seed, requested, reverse/mode flags
RWStructuredBuffer<uint> result;
uint gCount;

[numthreads(64, 1, 1)]
void samples(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCount) return;
    uint4 c = gCases[tid.x];
    LightField lf = gLF;
    lf.params.reverseViews = c.w & 1u;
    lf.params.interlacedViewMode = c.w >> 1u;
    uint width = 3u * lf.params.frameDim.x;
    uint n = c.x % width, y = c.x / width;
    uint2 exact = lfSameViewResidue(n, y);
    // Independent int64 expression, evaluated without the int32 modular shortcut.
    int64_t phase = (int64_t(n) * 1000000 + int64_t(y) * 451077 - 5487600) % 18449000;
    if (phase < 0) phase += 18449000;
    uint t = uint(phase * 66);
    uint errors = uint(exact.x != t / 18449000u || exact.y != t % 18449000u);
    uint ownBin = lfSameViewBin(lf, c.x);
    for (uint round = 0u; round < 3u; ++round)
    {
        SampleGenerator rng = SampleGenerator(uint2(c.x, 0x4449534bu), c.y + 0x9e3779b9u * round);
        SampleGenerator repeat = rng;
        uint selected[16], repeated[16];
        lfSameViewSelect(lf, c.x, c.z, rng, selected);
        lfSameViewSelect(lf, c.x, c.z, repeat, repeated);
        for (uint i = 0u; i < 16u; ++i)
        {
            uint q = selected[i];
            errors += uint(q != repeated[i]);
            if (i >= c.z) errors += uint(q != 0xffffffffu);
            if (i < 6u) result[tid.x * 22u + round * 6u + i] = q;
            if (q == 0xffffffffu) continue;
            errors += uint(q == c.x || q >= lf.targetCount());
            errors += uint(lfSameViewBin(lf, q) != ownBin);
            int2 delta = int2(q % width, q / width) - int2(n, y);
            float2 scaled = float2(delta) / float2(3.f * (10.f*1440.f/372.f), 10.f*2560.f/682.f);
            errors += uint(dot(scaled, scaled) > 1.000001f);
            for (uint previous = 0u; previous < i; ++previous) errors += uint(q == selected[previous]);
            if (lf.params.interlacedViewMode == 1u)
                errors += uint(lf.view(lf.pixel(q), lf.channel(q)) != lf.view(lf.pixel(c.x), lf.channel(c.x)));
        }
    }
    result[tid.x*22u+18u] = errors;
    result[tid.x*22u+19u] = exact.x;
    result[tid.x*22u+20u] = exact.y;
    result[tid.x*22u+21u] = ownBin;
}

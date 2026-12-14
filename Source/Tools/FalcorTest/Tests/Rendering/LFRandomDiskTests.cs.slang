// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFRandomDisk;
import ReSTIRPathTracing.LFCompatibility;
import Utils.Sampling.SampleGenerator;
LFRandomDisk disk;
uint destination;
uint requested;
uint guided;
float targetRadius;
RWStructuredBuffer<uint> result;
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    SampleGenerator rng = SampleGenerator(uint2(destination, 0x4449534bu), tid.x);
    uint selected[16];
    if (guided != 0) disk.selectGuided(destination, requested, targetRadius, rng, selected);
    else disk.select(destination, requested, rng, selected);
    for (uint i = 0; i < 16; ++i) result[16 * tid.x + i] = selected[i];
}

[numthreads(64, 1, 1)]
void singleViewChecks(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x != 0) return;
    for (uint i = 0; i < 8; ++i) result[i] = disk.singleViewTarget(destination, i);
    LFCompatibilityHit a = {float3(0, 0, 1), float3(0, 0, 1)};
    LFCompatibilityHit b = a;
    result[8] = lfSingleViewGeometry(a, b, float3(0));
    b.positionW.z = 1.05f;
    result[9] = lfSingleViewGeometry(a, b, float3(0));
    b.positionW.z = 1.11f;
    result[10] = lfSingleViewGeometry(a, b, float3(0));
    b = a; b.normalW = float3(sqrt(.75f), 0, .5f);
    result[11] = lfSingleViewGeometry(a, b, float3(0));
    b.normalW = float3(0, 1, 0);
    result[12] = lfSingleViewGeometry(a, b, float3(0));
    b.normalW = float3(0);
    result[13] = lfSingleViewGeometry(a, b, float3(0));
    // Directional 10% radial gate: 1 -> 1.105 fails, reverse passes.
    b = a; b.positionW.z = 1.105f;
    result[14] = lfSingleViewGeometry(a, b, float3(0));
    result[15] = lfSingleViewGeometry(b, a, float3(0));
}

[numthreads(64, 1, 1)]
void singleViewProposals(uint3 tid : SV_DispatchThreadID)
{
    SampleGenerator rng = SampleGenerator(uint2(destination, 0x4449534bu), tid.x);
    SampleGenerator oracleRng = rng;
    uint start = uint(sampleNext1D(oracleRng) * disk.singleViewOffsetCount);
    uint selected[16];
    disk.selectSingleView(destination, requested, rng, selected);
    result[17 * tid.x] = start;
    for (uint i = 0; i < 16; ++i) result[17 * tid.x + i + 1] = selected[i];
}

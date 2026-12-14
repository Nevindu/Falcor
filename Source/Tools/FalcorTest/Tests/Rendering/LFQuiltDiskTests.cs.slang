// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFQuiltDisk;
import ReSTIRPathTracing.LightField;
import Utils.Sampling.SampleGenerator;
LightField gLF;
LFQuiltDisk gDisk;
uint gTarget;
float gShear;
RWStructuredBuffer<uint> result;
StructuredBuffer<uint4> gCases; // Target ID, shear bits, reverse views, ignored disk window.
uint gCaseCount;

// Packed w: spatial count, angular count, other-view cap (4, 4, 8 bits).
[numthreads(64, 1, 1)]
void combinedCases(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCaseCount) return;
    uint4 c = gCases[tid.x];
    LightField lf = gLF;
    lf.params.reverseViews = c.z;
    LFQuiltDisk disk = gDisk;
    disk.angularViewCount = c.w >> 8u;
    uint s = c.w & 15u, a = (c.w >> 4u) & 15u;
    SampleGenerator rng = SampleGenerator(uint2(c.x, 0x5155494cu), tid.x);
    uint selected[16];
    disk.selectCombined(lf, c.x, asfloat(c.y), rng, s, a, selected);
    for (uint i = 0; i < 16; ++i) result[17u * tid.x + i] = selected[i];
    uint differences = 0u;
    // Six-donor endpoints must exactly reproduce the existing S/A selectors.
    if ((s == 6u && a == 0u) || (s == 0u && a == 6u && disk.angularViewCount == 0u))
    {
        disk.pureEPI = s == 0u;
        disk.viewCount = 1u;
        SampleGenerator referenceRng = SampleGenerator(uint2(c.x, 0x5155494cu), tid.x);
        uint reference[16];
        disk.select(lf, c.x, s != 0u ? 0.f : asfloat(c.y), referenceRng, reference);
        for (uint i = 0; i < 16; ++i) differences += uint(reference[i] != selected[i]);
    }
    result[17u * tid.x + 16u] = differences;
}

[numthreads(64, 1, 1)]
void addresses(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gLF.params.viewCount * 8u) return;
    result[tid.x] = gDisk.target(gLF, gTarget, tid.x / 8u, gShear, tid.x % 8u);
}

[numthreads(64, 1, 1)]
void samples(uint3 tid : SV_DispatchThreadID)
{
    SampleGenerator rng = SampleGenerator(uint2(gTarget, 0x5155494cu), tid.x);
    uint selected[16];
    gDisk.select(gLF, gTarget, gShear, rng, selected);
    for (uint i = 0; i < 16; ++i) result[16u * tid.x + i] = selected[i];
}

// Exhaustive address enumeration is independent of the production binary searches.
// Test both interval completeness and the six distinct selections made from it.
[numthreads(64, 1, 1)]
void intervals(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCaseCount) return;
    uint4 c = gCases[tid.x];
    LightField lf = gLF;
    lf.params.reverseViews = c.z;
    LFQuiltDisk disk = gDisk;
    disk.viewCount = c.w;
    float shear = asfloat(c.y);
    uint own = lf.quiltView(lf.pixel(c.x));
    uint2 window = disk.inBoundsViews(lf, c.x, shear);
    uint eligible = 0u, errors = 0u;
    for (uint view = 0u; view < lf.params.viewCount; ++view)
    {
        bool valid = disk.target(lf, c.x, view, shear, 0u) != 0xffffffffu;
        bool inside = view >= window.x && view < window.x + window.y;
        if (valid != inside) ++errors;
        if (valid && view != own) ++eligible;
    }
    SampleGenerator rng = SampleGenerator(uint2(c.x, 0x5155494cu), tid.x);
    uint selected[16];
    disk.select(lf, c.x, shear, rng, selected);
    uint validCount = 0u;
    for (uint slot = 0u; slot < 16u; ++slot)
    {
        bool valid = selected[slot] != 0xffffffffu;
        if (valid != (slot < min(eligible, kLFQuiltDiskNeighbors))) ++errors;
        if (!valid) continue;
        ++validCount;
        if (selected[slot] >= lf.targetCount()) { ++errors; continue; }
        uint view = lf.quiltView(lf.pixel(selected[slot]));
        if (view == own || selected[slot] != disk.target(lf, c.x, view, shear, 0u)) ++errors;
        for (uint previous = 0u; previous < slot; ++previous)
            if (lf.quiltView(lf.pixel(selected[previous])) == view) ++errors;
    }
    result[4u * tid.x] = errors;
    result[4u * tid.x + 1u] = eligible;
    result[4u * tid.x + 2u] = validCount;
    result[4u * tid.x + 3u] = window.y;
}

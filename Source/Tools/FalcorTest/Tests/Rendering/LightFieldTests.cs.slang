// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LightField;
import Utils.Math.Ray;
import Utils.Sampling.SampleGenerator;
import ReSTIRPathTracing.LFTemporalDomains;
import ReSTIRPathTracing.LFEPISelector;
LightField gLF;
LightField gQuilt;
StructuredBuffer<uint> quiltNearestSourceIDs;
RWStructuredBuffer<uint> quiltNearestFirstFailure;
RWStructuredBuffer<float4> result;
RWStructuredBuffer<uint> errors;
LFEPISelector gEPI;

bool quiltNearestSameRay(Ray a, Ray b)
{
    return all(asuint(a.origin) == asuint(b.origin)) && all(asuint(a.dir) == asuint(b.dir)) &&
        asuint(a.tMin) == asuint(b.tMin) && asuint(a.tMax) == asuint(b.tMax);
}

[numthreads(256, 1, 1)]
void quiltNearestRays(uint3 tid : SV_DispatchThreadID)
{
    uint bad = 0, firstFailure = ~0u;
    for (uint id = tid.x; id < gLF.targetCount(); id += 8192u)
    {
        uint source = quiltNearestSourceIDs[id];
        uint failure = 0;
        if (source >= gQuilt.targetCount()) failure |= 1u;
        else
        {
            uint2 local = gQuilt.pixel(source) % gQuilt.tileDim();
            if (any(gLF.nearestQuiltPixel(gLF.pixel(id)) != local)) failure |= 2u;
            if (asuint(gLF.center(id).z) != asuint(gQuilt.center(source).z)) failure |= 4u;
            Ray direct = gLF.ray(id, 0.f), quilt = gQuilt.ray(source, 0.f);
            if (!quiltNearestSameRay(direct, quilt)) failure |= 8u;
            Ray previousDirect = gLF.ray(id, 0.f, true), previousQuilt = gQuilt.ray(source, 0.f, true);
            if (!quiltNearestSameRay(previousDirect, previousQuilt)) failure |= 16u;
            if (any(!isfinite(direct.origin)) || any(!isfinite(direct.dir))) failure |= 32u;
        }
        if (failure != 0 && firstFailure == ~0u) firstFailure = id;
        bad |= failure;
    }
    errors[tid.x] = bad;
    quiltNearestFirstFailure[tid.x] = firstFailure;
}

// Independent geometric oracle: project a world-space point from the actual
// filtered target ray into a nominal source camera, including misses and roll.
[numthreads(64, 1, 1)]
void discreteNominal(uint3 tid : SV_DispatchThreadID)
{
    uint id = (tid.x * 1664525u + 1013904223u) % gLF.targetCount();
    if (tid.x < 6u) id = tid.x < 3u ? tid.x : gLF.targetCount() - 6u + tid.x;
    uint source = (id + 71u) % gLF.targetCount();
    uint2 p = gLF.pixel(id);
    uint raw = min(uint(gLF.phase(p, gLF.channel(id)) * float(gLF.params.viewCount)), gLF.params.viewCount - 1u);
    uint j = gLF.params.reverseViews != 0 ? gLF.params.viewCount - 1u - raw : raw;
    float expectedView = float(j) - .5f * float(gLF.params.viewCount - 1u);
    uint bad = uint(gLF.center(id).z != expectedView);

    LightField continuous = gLF;
    continuous.params.interlacedViewMode = 0;
    SampleGenerator rng = SampleGenerator(uint2(id, 47), 91), oldRng = rng;
    float3 z = gLF.sampleFilter(rng), oldZ = continuous.sampleFilter(oldRng);
    if (any(asuint(z) != asuint(oldZ)) || sampleNext1D(rng) != sampleNext1D(oldRng) ||
        asuint(gLF.normalizedDensity(z)) != asuint(continuous.normalizedDensity(z))) bad |= 2u;
    SampleGenerator strata = SampleGenerator(uint2(id, 51), 17), oldStrata = strata;
    float3 lhs = gLF.samplePrimaryFilterLHS4(rng, strata, tid.x % 4u, 4);
    float3 oldLhs = continuous.samplePrimaryFilterLHS4(oldRng, oldStrata, tid.x % 4u, 4);
    if (any(asuint(lhs) != asuint(oldLhs)) || sampleNext1D(rng) != sampleNext1D(oldRng)) bad |= 2u;

    float3 q = gLF.sampleCoordinate(gLF.center(id), z);
    float angularOffset = gLF.params.filter == 0 ? 0.f :
        gLF.params.filterRow2.x * z.x + gLF.params.filterRow2.y * z.y + gLF.params.filterRow2.z * z.z;
    if (abs(q.z - (expectedView + angularOffset)) > 1e-5f) bad |= 4u;
    Ray ray = gLF.ray(id, z), replay = gLF.ray(id, z, true);
    float3 expectedOrigin = gLF.camera.origin + (expectedView + angularOffset) * gLF.params.viewSpacing * normalize(gLF.camera.u);
    if (length(ray.origin - expectedOrigin) > 2e-6f ||
        length(ray.origin - replay.origin) + length(ray.dir - replay.dir) > 1e-5f) bad |= 8u;

    float3 guide = gLF.primaryGuideCoordinate(id, z), recovered; float residual;
    bool valid = gLF.rayToSample(ray, false, recovered, residual);
    if (!valid || residual > 1e-4f || any(abs(recovered - guide) > .003f) || guide.z != q.z) bad |= 16u;
    float3 virtualCenter = gLF.center(id) + float3(.17f, -.23f, .31f);
    Ray virtualRay = gLF.rayAt(virtualCenter, 0.f);
    valid = gLF.rayToSample(virtualRay, false, recovered, residual);
    if (!valid || abs(recovered.z - virtualCenter.z) > .003f) bad |= 32u;

    float depth = tid.x % 4u == 0 ? .25f : tid.x % 4u == 1 ? gLF.params.convergenceDistance : 7.f;
    bool miss = tid.x % 4u == 3;
    float3 point = ray.origin + ray.dir * (depth / dot(ray.dir, normalize(gLF.camera.w)));
    Ray sourceRay = gLF.ray(source, 0.f);
    Ray projected = Ray(sourceRay.origin, miss ? ray.dir : normalize(point - sourceRay.origin), 0.f, 1e30f);
    valid = gLF.rayToSample(projected, false, recovered, residual);
    float shear = .5f * float(gLF.params.frameDim.x) * length(gLF.camera.w) / length(gLF.camera.u) *
        gLF.params.viewSpacing * (1.f / gLF.params.convergenceDistance - (miss ? 0.f : 1.f / depth));
    float2 prediction = gEPI.projectGuide(guide, shear, gLF.center(source).z);
    if (!valid || length(prediction - gEPI.nativePanelXY(recovered)) > .01f) bad |= 64u;
    float nominalDifference = gLF.center(source).z - gLF.center(id).z;
    if (nominalDifference != round(nominalDifference)) bad |= 128u;
    errors[tid.x] = bad;
}

[numthreads(64, 1, 1)]
void primaryLHS4(uint3 tid : SV_DispatchThreadID)
{
    uint bad = 0;
    for (uint i = 0; i < 4; ++i)
    {
        SampleGenerator rng = SampleGenerator(uint2(tid.x, 0x46494c54u), 41u * 6u + i);
        SampleGenerator strata = SampleGenerator(uint2(tid.x, 0x53545241u), 41u * 6u);
        SampleGenerator a = rng, b = strata;
        float3 proposal = gLF.gaussianLHS4Proposal(a, b, i);
        float3 z = gLF.samplePrimaryFilterLHS4(rng, strata, i, 4);
        result[8 * tid.x + 2 * i] = float4(proposal, dot(proposal, proposal) > 9.f ? 1.f : 0.f);
        result[8 * tid.x + 2 * i + 1] = float4(z, 0.f);
        if (any(!isfinite(z)) || dot(z, z) > 9.00001f) ++bad;
        // Incomplete groups preserve both the old output and RNG advancement.
        SampleGenerator tailA = a, tailB = a;
        float3 old = gLF.sampleFilter(tailA);
        float3 tail = gLF.samplePrimaryFilterLHS4(tailB, b, 20u + (i & 1u), 22u);
        if (any(old != tail) || sampleNext1D(tailA) != sampleNext1D(tailB)) ++bad;
    }
    errors[tid.x] = bad;
}

[numthreads(64, 1, 1)]
void temporal(uint3 tid : SV_DispatchThreadID)
{
    uint id = (tid.x * 1664525u + 1013904223u) % gLF.targetCount();
    uint bad = 0;
    float3 query = gLF.center(id);
    LFTemporalDomains cardinal = lfFindTemporalDomains(gLF, id, query, 8, 2);
    if (cardinal.count != 1 || cardinal.ids[0] != id || cardinal.beta[0] != 1.f) ++bad;
    query += float3(0.17f, -0.23f, gLF.params.representation == 1 ? 0.31f : 0.f);
    LFTemporalDomains domains = lfFindTemporalDomains(gLF, id, query, 8, 2);
    float mass = 0.f;
    for (uint i = 0; i < domains.count; ++i)
    {
        mass += domains.beta[i];
        if (domains.ids[i] >= gLF.targetCount() || domains.beta[i] <= 0.f) ++bad;
        if (gLF.channel(domains.ids[i]) != gLF.channel(id)) ++bad;
        if (gLF.params.representation == 2 && gLF.quiltView(gLF.pixel(domains.ids[i])) != gLF.quiltView(gLF.pixel(id))) ++bad;
    }
    if (domains.count > 0 && abs(mass - 1.f) > 1e-6f) ++bad;
    if (gLF.params.filter == 0)
    {
        if (domains.count > 1) ++bad;
        if (domains.count == 1 && any(query != gLF.center(domains.ids[0]))) ++bad;
    }
    else
    {
        SampleGenerator rng = SampleGenerator(uint2(id, 47), 91);
        float3 z = gLF.sampleFilter(rng);
        float density = lfTemporalDensity(gLF, domains, z, query);
        float partition = 0.f;
        for (uint i = 0; i < domains.count; ++i)
        {
            float3 local = z + gLF.standardOffset(query - gLF.center(domains.ids[i]));
            if (density > 0.f) partition += domains.beta[i] * gLF.normalizedDensity(local) / density;
        }
        if (density > 0.f && abs(partition - 1.f) > 1e-6f) ++bad;
        // Local coordinate arithmetic must roundtrip without adding/subtracting
        // native-resolution absolute coordinates.
        if (any(abs(gLF.standardOffset(gLF.offset(z)) - z) > 1e-5f)) ++bad;
    }
    errors[tid.x] = bad;
}

[numthreads(256, 1, 1)]
void addressing(uint3 tid : SV_DispatchThreadID)
{
    uint bad = 0;
    for (uint id = tid.x; id < gLF.targetCount(); id += 8192)
    {
        uint c = gLF.channel(id);
        uint2 p = gLF.pixel(id);
        if (gLF.targetID(p, c == 3 ? 0 : c) != id || any(p >= gLF.params.frameDim)) ++bad;
    }
    errors[tid.x] = bad;
}

[numthreads(256, 1, 1)]
void camera(uint3 tid : SV_DispatchThreadID)
{
    uint id = (tid.x * 1664525u + 1013904223u) % gLF.targetCount();
    Ray r = gLF.ray(id, 0.f);
    float3 recovered;
    float residual;
    bool valid = gLF.rayToSample(r, false, recovered, residual);
    Ray old = gLF.ray(id, 0.f, true);
    result[4 * tid.x] = float4(gLF.center(id), float(id));
    result[4 * tid.x + 1] = float4(r.origin, valid ? residual : -1.f);
    result[4 * tid.x + 2] = float4(r.dir, length(r.dir - old.dir) + length(r.origin - old.origin));
    result[4 * tid.x + 3] = float4(recovered, 0.f);
}

[numthreads(256, 1, 1)]
void filter(uint3 tid : SV_DispatchThreadID)
{
    SampleGenerator rng = SampleGenerator(uint2(tid.x, 0), 41);
    float3 z = gLF.sampleFilter(rng);
    // Midpoint quadrature over the normalized support's bounding box.
    uint3 cell = uint3(tid.x % 64, (tid.x / 64) % 64, tid.x / 4096);
    float extent = gLF.params.filter == 1 ? 0.5f : gLF.params.truncation;
    float3 q = (float3(cell) + 0.5f) / 64.f * (2.f * extent) - extent;
    bool pixel2D = gLF.params.representation == 2 && gLF.params.quiltFilter == 0;
    float volume = pixel2D ? 4.f * extent * extent : 8.f * extent * extent * extent;
    result[tid.x] = float4(z, gLF.normalizedDensity(q) * volume);
    errors[tid.x] = (gLF.params.filter == 0 ? any(z != 0.f) : !(gLF.normalizedDensity(z) > 0.f)) ? 1 : 0;
}

StructuredBuffer<LFGroup> singletonReference;
StructuredBuffer<uint> singletonViews;
StructuredBuffer<uint> singletonMap;
RWStructuredBuffer<uint> singletonAnchors;
[numthreads(64, 1, 1)]
void singletonStorage(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x;
    if (id >= 257u) return;
    LFGroup expected = singletonReference[id];
    LFGroup actual = lfLoadGroup(singletonReference, singletonViews, id);
#if LF_SINGLETON_GROUPS
    uint expectedID = id;
#else
    uint expectedID = singletonMap[id];
#endif
    errors[id] = uint(any(actual.members != expected.members) || actual.count != expected.count || actual.view != expected.view ||
        lfGroupIndex(singletonMap, id) != expectedID || lfGroupIndex(singletonAnchors, id) != expectedID);
}

import ReSTIRPathTracing.LFCompatibility;
StructuredBuffer<LFCompatibilityHit> gateFull;
RWStructuredBuffer<float4> gateCompact;
float3 gateCamera;
uint gateCount;
[numthreads(64, 1, 1)]
void prepareGeometryGate(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gateCount) return;
    LFCompatibilityHit hit = gateFull[tid.x];
    gateCompact[tid.x] = lfMakeGeometryGate(hit.positionW, hit.normalW, gateCamera);
}
[numthreads(64, 1, 1)]
void compareGeometryGate(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x;
    if (id >= gateCount) return;
    uint bad = 0;
    for (uint k = 0; k < 4; ++k)
    {
        uint other = k == 0 ? id : k == 1 ? (id ^ 1u) : (id * (k * 7919u) + 17u) % gateCount;
        bool expected = lfSingleViewGeometry(gateFull[id], gateFull[other], gateCamera);
        bool actual = lfSingleViewGeometryGate(gateCompact[id], gateCompact[other]);
        bad += uint(expected != actual);
    }
    errors[id] = bad;
}

// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFEPISelector;
import ReSTIRPathTracing.LightField;
import Utils.Math.Ray;

LightField gLF;
LFEPISelector gEPI;
StructuredBuffer<float4> queries;
RWStructuredBuffer<uint4> result;
RWByteAddressBuffer errors;
uint gCount;

[numthreads(64, 1, 1)]
void lookup(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCount) return;
    float4 q = queries[tid.x];
    float2 views;
    result[tid.x] = uint4(gEPI.bracket(gLF, q.x, uint(q.y), uint(q.z), views), 0, 0);
}

[numthreads(64, 1, 1)]
void mappingParity(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x + 65536u * tid.y;
    if (id >= gLF.targetCount()) return;
    uint2 p = gLF.pixel(id);
    uint stripe = 3u * p.x + gLF.channel(id);
    uint raw = min(uint(gLF.phase(p, gLF.channel(id)) * gLF.params.viewCount), gLF.params.viewCount - 1u);
    float2 views;
    uint2 hit = gEPI.bracket(gLF, float(stripe), p.y, raw, views);
    uint failures = uint(hit.x != stripe || hit.y != kLFEPIInvalid || asuint(views.x) != asuint(gLF.view(p, gLF.channel(id))));
    precise float tilted = float(double(3u * p.y) * double(gLF.params.tanTilt));
    failures += uint(asuint(gEPI.phaseAtStripe(gLF, stripe, tilted)) != asuint(gLF.phase(p, gLF.channel(id))));
    // Every native address probes both neighboring gaps, not only exact hits.
    for (uint side = 0; side < 2; ++side)
    {
        float x = float(stripe) + (side == 0 ? -.25f : .25f);
        uint2 actual = gEPI.bracket(gLF, x, p.y, raw, views);
        uint2 expected = gEPI.bracketIndexed(x, p.y, raw, gLF.params.viewCount);
        failures += uint(any(actual != expected));
        for (uint h = 0; h < 2; ++h)
            if (actual[h] != kLFEPIInvalid)
                failures += uint(asuint(views[h]) != asuint(gLF.view(uint2(actual[h] / 3u, p.y), actual[h] % 3u)));
    }
    if (failures != 0) { uint ignored; errors.InterlockedAdd(0, failures, ignored); }
}

void item(uint visit, out uint group, out uint address, out float logScore)
{
    // Duplicate addresses, equal scores, improvements, eviction and re-entry.
    uint h = lfEPIHash(visit % 143u);
    group = h % 29u;
    address = (visit % 143u) * 3u;
    logScore = -(float((h >> 16) % 17u) + (visit < 32u ? 1000.f : 0.f));
}

[numthreads(64, 1, 1)]
void reservoirOracle(uint3 tid : SV_DispatchThreadID)
{
    uint trial = tid.x, capacity = trial % 9u;
    if (trial >= gCount) return;
    LFEPIPool pool = {}, reversed = {}, smaller = {};
    for (uint i = 0; i < 192; ++i)
    {
        uint g, a; float s; item(i, g, a, s);
        pool.offer(capacity, trial, 51u, g, a, s);
        smaller.offer(capacity == 0 ? 0 : capacity - 1u, trial, 51u, g, a, s);
        item(191u - i, g, a, s);
        reversed.offer(capacity, trial, 51u, g, a, s);
    }
    float keys[29]; uint reps[29];
    for (uint g = 0; g < 29; ++g)
    {
        float best = -1e30f; uint address = kLFEPIInvalid;
        for (uint i = 0; i < 192; ++i)
        {
            uint candidate, a; float s; item(i, candidate, a, s);
            if (candidate == g && (s > best || (s == best && a < address))) { best = s; address = a; }
        }
        keys[g] = lfEPILogRace(trial, 51u, g) - best; reps[g] = address;
    }
    uint failures = 0;
    for (uint i = 0; i < pool.count; ++i)
    {
        uint g = pool.groups[i], rank = 0;
        for (uint other = 0; other < 29; ++other)
            rank += uint(keys[other] < keys[g] || (keys[other] == keys[g] && other < g));
        failures += uint(rank >= capacity || lfEPIKeyValue(pool.keys[i]) != keys[g] || pool.representatives[i] != reps[g]);
        uint found = 0;
        for (uint j = 0; j < reversed.count; ++j)
            found += uint(reversed.groups[j] == g && lfEPIKeyValue(reversed.keys[j]) == keys[g] && reversed.representatives[j] == reps[g]);
        failures += uint(found != 1);
    }
    for (uint i = 0; i < smaller.count; ++i)
    {
        bool found = false;
        for (uint j = 0; j < pool.count; ++j) found = found || smaller.groups[i] == pool.groups[j];
        failures += uint(!found);
    }
    failures += uint(pool.count != capacity || reversed.count != capacity);
    result[trial] = uint4(failures, pool.count, 0, 0);
}

[numthreads(64, 1, 1)]
void singletonHeapOracle(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCount) return;
    uint capacity = tid.x % 9u, visits = (tid.x / 9u) % 34u;
    LFEPIPool heap = {}, reverse = {}, reference = {};
    // Includes empty/underfull/full pools and invalid scores. The permutation
    // visits each ID once; the reference retains its independent linear scan.
    for (uint i = 0; i < visits; ++i)
    {
        uint group = (i * 17u) % 37u;
        float score = i % 11u == 0 ? asfloat(0x7fc00000u) : -float(group % 7u);
        heap.offerUnique(capacity, tid.x, 51u, group, score);
        reference.offer(capacity, tid.x, 51u, group, group, score);
        uint j = visits - 1u - i, r = (j * 17u) % 37u;
        reverse.offerUnique(capacity, tid.x, 51u, r, j % 11u == 0 ? asfloat(0x7f800000u) : -float(r % 7u));
    }
    uint a[kLFEPIWidth], b[kLFEPIWidth], c[kLFEPIWidth];
    heap.sortedIDs(a); reference.sortedIDs(b); reverse.sortedIDs(c);
    uint failures = uint(heap.count != reference.count || heap.count != reverse.count);
    for (uint i = 0; i < kLFEPIWidth; ++i) failures += uint(a[i] != b[i] || a[i] != c[i]);
    // Check heap ordering too, including deterministic ID tie-breaking.
    for (uint i = 1; i < heap.count; ++i)
    {
        uint p = (i - 1u) / 2u;
        failures += uint(heap.better(heap.keys[p], heap.groups[p], heap.keys[i], heap.groups[i]));
    }
    result[tid.x] = uint4(failures, heap.count, 0, 0);
}

[numthreads(64, 1, 1)]
void reservoirRates(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCount) return;
    LFEPIPool one = {}, two = {}, exhausted = {};
    const float weights[3] = {1.f, 2.f, 7.f};
    for (uint g = 0; g < 3; ++g)
    {
        one.offer(1, tid.x, 71u, g, g, log(weights[g]));
        two.offer(2, tid.x, 71u, g, g, log(weights[g]));
        exhausted.offer(8, tid.x, 71u, g, g, log(weights[g]));
    }
    uint second = two.groups[0] == one.groups[0] ? two.groups[1] : two.groups[0];
    result[tid.x] = uint4(one.groups[0], second, exhausted.count, 0);
}

[numthreads(64, 1, 1)]
void projectionOracle(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCount) return;
    uint id = (tid.x * 7919u) % gLF.targetCount(), source = (id + 71u) % gLF.targetCount();
    float depth = tid.x % 4u == 0 ? 0.25f : tid.x % 4u == 1 ? gLF.params.convergenceDistance : 7.f;
    bool miss = tid.x % 4u == 3;
    Ray targetRay = gLF.ray(id, 0.f), sourceRay = gLF.ray(source, 0.f);
    float3 point = targetRay.origin + targetRay.dir * (depth / dot(targetRay.dir, normalize(gLF.camera.w)));
    Ray projected = Ray(sourceRay.origin, miss ? targetRay.dir : normalize(point - sourceRay.origin), 0.f, 1e30f);
    float3 sample; float residual;
    bool valid = gLF.rayToSample(projected, false, sample, residual);
    float shear = 0.5f * float(gLF.params.frameDim.x) * length(gLF.camera.w) / length(gLF.camera.u) *
        gLF.params.viewSpacing * (1.f / gLF.params.convergenceDistance - (miss ? 0.f : 1.f / depth));
    float3 guide = gLF.center(id);
    float2 prediction = gEPI.projectGuide(guide, shear, gLF.center(source).z);
    float error = length(prediction - gEPI.nativePanelXY(sample));
    float logScore;
    bool scored = gEPI.score(gLF, guide, shear, source, logScore);
    result[tid.x] = uint4(uint(!valid || error > .01f || !scored || !isfinite(logScore)), asuint(error), 0, 0);
}

// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LightField;
import ReSTIRPathTracing.LFSameViewRect;

LightField gLF;
LFSameViewRect gRect;
StructuredBuffer<uint> packedViews;
StructuredBuffer<uint4> keys; // target, frame seed, reuse round, requested
RWStructuredBuffer<uint4> result;
RWStructuredBuffer<uint> selectedIDs;
uint gCount, gBase;

uint cameraID(uint id) { return (packedViews[id >> 2u] >> (8u * (id & 3u))) & 255u; }
uint offsetCode(uint index) { return (gRect.packedOffsets[index >> 1u] >> (16u * (index & 1u))) & 65535u; }

[numthreads(64, 1, 1)]
void oracle(uint3 tid : SV_DispatchThreadID)
{
    uint i = gBase + tid.x + 65536u * tid.y;
    if (i >= gCount) return;
    uint4 key = keys[i];
    uint ids[16];
    uint reported = gRect.select(gLF, key.x, key.w, key.y, key.z, ids);
    uint stride = 3u * gLF.params.frameDim.x, height = gLF.params.frameDim.y;
    uint n0 = key.x % stride, y0 = key.x / stride, j0 = cameraID(key.x);
    uint pattern = gRect.targetPatterns[key.x];
    uint first = gRect.patternRanges[2u * pattern], population = gRect.patternRanges[2u * pattern + 1u];
    uint width = 2u * gRect.radiusN + 1u, failures = 0u, count = 0u, fill = 0u;
    // Independent literal rectangle traversal; no CSR queries or deduplication.
    for (int y = max(0, int(y0) - int(gRect.radiusY)); y <= min(int(height) - 1, int(y0) + int(gRect.radiusY)); ++y)
    for (int n = max(0, int(n0) - int(gRect.radiusN)); n <= min(int(stride) - 1, int(n0) + int(gRect.radiusN)); ++n)
    {
        uint q = uint(y) * stride + uint(n);
        if (q == key.x || cameraID(q) != j0) continue;
        uint expected = uint(y - int(y0) + int(gRect.radiusY)) * width + uint(n - int(n0) + int(gRect.radiusN));
        if (count < population) failures += uint(offsetCode(first + count) != expected);
        else ++failures;
        ++count;
    }
    failures += uint(count != population);
    if (key.w > 0u) failures += uint(reported != population);
    // The nominal center is half-integral for an even camera count.
    uint expectedCamera = uint(gLF.center(key.x).z + .5f * float(gLF.params.viewCount - 1u));
    failures += uint(expectedCamera != j0);
    for (uint k = 0u; k < 16u; ++k)
    {
        selectedIDs[16u * i + k] = ids[k];
        if (ids[k] == 0xffffffffu)
        {
            failures += uint(k < min(key.w, count));
            continue;
        }
        ++fill;
        failures += uint(k >= key.w || ids[k] >= stride * height || ids[k] == key.x);
        if (ids[k] < stride * height)
        {
            failures += uint(cameraID(ids[k]) != j0 ||
                abs(int(ids[k] % stride) - int(n0)) > int(gRect.radiusN) ||
                abs(int(ids[k] / stride) - int(y0)) > int(gRect.radiusY));
            uint j = uint(gLF.center(ids[k]).z + .5f * float(gLF.params.viewCount - 1u));
            failures += uint(j != j0);
        }
        if (k > 0u) failures += uint(ids[k - 1u] >= ids[k]);
    }
    failures += uint(fill != min(key.w, count));
    result[i] = uint4(failures, count, fill, reported);
}

[numthreads(64, 1, 1)]
void samples(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x + 65536u * tid.y;
    if (i >= gCount) return;
    uint4 key = keys[i];
    uint ids[16];
    gRect.select(gLF, key.x, key.w, key.y, key.z, ids);
    for (uint k = 0u; k < 16u; ++k) selectedIDs[16u * i + k] = ids[k];
}

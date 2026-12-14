// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFNeighbors;
import ReSTIRPathTracing.LFEPISelector;
import Utils.Sampling.SampleGenerator;

LFNeighborhood gNeighbors;
RWStructuredBuffer<uint4> result;
uint gCount;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCount) return;
    uint id = (tid.x * 7919u) % gNeighbors.lf.targetCount();
    float shear = gNeighbors.cachedGuidance[id].x;
    uint selected[kLFSlots];
    for (uint i = 0; i < kLFSlots; ++i) selected[i] = kLFInvalid;
    uint own = gNeighbors.targetGroups[id], ownView = gNeighbors.groups[own].view;
    SampleGenerator rng = SampleGenerator(uint2(tid.x, 0), 713u);
    // Exercise the production router, including bypass of the legacy spatial stage.
    gNeighbors.select(id, rng, selected);
    float3 guide = gNeighbors.lf.center(id);
    LFEPIPool oracle = {};
    uint queried = 0;
    for (uint d = 0; d <= gNeighbors.angularRadius && queried < gNeighbors.epi.viewBudget; ++d)
    for (uint side = 0; side < (d == 0 ? 1u : 2u) && queried < gNeighbors.epi.viewBudget; ++side)
    {
        int view = int(ownView) + (side == 0 ? -int(d) : int(d));
        if (view < 0 || view >= int(gNeighbors.lf.params.viewCount)) continue;
        ++queried;
        uint raw = gNeighbors.lf.params.reverseViews != 0 ? gNeighbors.lf.params.viewCount - 1u - uint(view) : uint(view);
        float prediction = 3.f * gNeighbors.epi.projectGuide(guide, shear,
            gNeighbors.epi.representativeCameraView(gNeighbors.lf, raw)).x - 0.5f;
        int centerRow = int(gNeighbors.lf.pixel(id).y);
        for (int y = max(0, centerRow - int(gNeighbors.epi.rowRadius));
            y <= min(int(gNeighbors.lf.params.frameDim.y) - 1, centerRow + int(gNeighbors.epi.rowRadius)); ++y)
        {
            uint2 hits = uint2(kLFInvalid);
            // Independent exhaustive forward-map scan, no inverse/index query.
            for (uint s = 0; s < 3u * gNeighbors.lf.params.frameDim.x; ++s)
            {
                uint v = uint(gNeighbors.lf.phase(uint2(s / 3u, y), s % 3u) * gNeighbors.lf.params.viewCount);
                if (v != raw) continue;
                if (float(s) <= prediction) hits.x = s;
                if (float(s) >= prediction && hits.y == kLFInvalid) hits.y = s;
            }
            for (uint h = 0; h < 2; ++h)
            {
                if (hits[h] == kLFInvalid) continue;
                uint address = uint(y) * 3u * gNeighbors.lf.params.frameDim.x + hits[h];
                uint group = gNeighbors.targetGroups[address];
                float score;
                if (group != own && gNeighbors.epi.score(gNeighbors.lf, guide, shear, address, score))
                    oracle.offer(gNeighbors.epi.neighborCount, gNeighbors.selectionSeed, id, group, address, score);
            }
        }
    }
    uint failures = uint(gNeighbors.requestedCount() != gNeighbors.epi.neighborCount), count = 0;
    for (uint i = 0; i < kLFSlots; ++i)
    {
        if (selected[i] == kLFInvalid) continue;
        ++count;
        bool found = false;
        for (uint j = 0; j < oracle.count; ++j) found = found || selected[i] == oracle.groups[j];
        failures += uint(!found || selected[i] == own);
        if (gNeighbors.epi.viewBudget == 1) failures += uint(gNeighbors.groups[selected[i]].view != ownView);
        for (uint j = 0; j < i; ++j) failures += uint(selected[i] == selected[j]);
    }
    result[tid.x] = uint4(failures + uint(count != oracle.count), count, 0, 0);
}

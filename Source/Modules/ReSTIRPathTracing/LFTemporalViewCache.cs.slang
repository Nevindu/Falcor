// SPDX-License-Identifier: BSD-3-Clause
import LightField;
import LFTemporalLookup;

LightField gLF;
RWStructuredBuffer<float> gOutputViews;

// This program is compiled with LF_TEMPORAL_VIEW_CACHE=0. Preserve the same
// rounding and reciprocal correction as the uncached candidate scoring path.
[numthreads(256, 1, 1)]
void buildViews(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x + 65536u * tid.y;
    if (id >= gLF.params.frameDim.x * gLF.params.frameDim.y * 3u) return;
#if LF_TEMPORAL_FAST_SCORE
    gOutputViews[id] = lfTemporalFastCenter(gLF, gLF.pixel(id), gLF.channel(id),
        1.0 / double(gLF.params.lineCount)).z;
#else
    gOutputViews[id] = gLF.center(id).z;
#endif
}

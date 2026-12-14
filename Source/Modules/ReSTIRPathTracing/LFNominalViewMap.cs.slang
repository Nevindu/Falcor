// SPDX-License-Identifier: BSD-3-Clause
import LightField;
LightField gLF;
RWStructuredBuffer<uint> cameraIDs;
[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint id=tid.x+65536u*tid.y;
    if(id>=gLF.targetCount()) return;
    // center() is the shared ray-generation/replay mapping, including reversal.
    cameraIDs[id]=uint(gLF.center(id).z+0.5f*float(gLF.params.viewCount-1u));
}

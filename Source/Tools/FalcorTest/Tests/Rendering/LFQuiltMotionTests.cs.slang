// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFQuiltMotion;
import ReSTIRPathTracing.LightField;
import ReSTIRPathTracing.LFTemporalDomains;
LightField gLF;
StructuredBuffer<uint> gIDs;
StructuredBuffer<float4> gPoints;
RWStructuredBuffer<float4> result;
RWStructuredBuffer<uint> donors;
uint gCount;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= gCount) return;
    uint id = gIDs[i];
    float4 point = gPoints[i];
    float2 motion = lfQuiltMotionVector(gLF, id, point.xyz, point.w != 0.f);
    float3 query;
    bool valid = lfQuiltTemporalLocalize(gLF, id, motion, query);
    LFTemporalDomains domains = {};
    if (valid) domains = lfFindTemporalDomains(gLF, id, query, 1, 0);
    result[i] = float4(motion, query.xy);
    donors[i] = domains.count > 0 ? domains.ids[0] : ~0u;
}

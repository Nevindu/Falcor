// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFTemporalGeometry;
import ReSTIRPathTracing.LightField;
import Utils.Math.Ray;
struct Input { float4 originView; float4 directionHit; float4 point; };
LightField gLF;
StructuredBuffer<Input> inputs;
RWStructuredBuffer<float4> result;
uint gCount;
[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x; if (i >= gCount) return;
    Input input = inputs[i];
    Ray ray = Ray(input.originView.xyz,input.directionHit.xyz,0.f,1e30f);
    float3 query;
    bool valid = lfTemporalProjectGeneral(gLF,input.originView.w,ray,input.directionHit.w != 0.f,input.point.xyz,query);
    result[i] = float4(query,valid ? 1.f : 0.f);
}

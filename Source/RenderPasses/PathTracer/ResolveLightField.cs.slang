// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LightField;
#if USE_RESTIRPT
import ReSTIRPathTracing.PathReservoir;
#if LF_INTERLACED_RGB_REUSE && LF_DECOUPLED_SHADING
StructuredBuffer<float> gConditionalColor;
#endif
#if LF_ANCHOR_RGB_SHIFT
StructuredBuffer<float> gFinalIndirect;
#else
StructuredBuffer<PathReservoir> gReservoirs;
#endif
#endif
LightField gLF;
StructuredBuffer<float4> gTargetColor;
#if LF_ANCHOR_RGB_COPY
StructuredBuffer<uint> gTargetGroups;
#endif
RWTexture2D<float4> gOutput;

float3 contribution(uint id)
{
#if LF_ANCHOR_RGB_COPY
    // Reconstruct only after all RGB reuse rounds; copied members never become proposals.
    id = gTargetGroups[id];
#endif
#if USE_RESTIRPT
#if LF_ANCHOR_RGB_SHIFT
    return gTargetColor[id].xyz + float3(gFinalIndirect[id]);
#else
#if LF_DECOUPLED_SHADING
#if LF_INTERLACED_RGB_REUSE
    // Each physical target is written once by gather, then read by this one pixel writer.
    float3 indirect = float3(gConditionalColor[id]);
#else
    // The last quilt gather already wrote the conditional RGB contribution.
    // This texture is per-pixel and no neighboring pixel is read by resolve.
    float3 indirect = gOutput[gLF.pixel(id)].xyz;
#endif
#else
    PathReservoir r = gReservoirs[id];
    float3 indirect = r.integrand * r.weight;
#endif
#if LF_SEPARATE_DI || LF_SEPARATE_PRIMARY_EMISSION
    // Retained primary emission, or all primary light when DI is separated,
    // is averaged over initial trees in the target's color buffer.
    // It is never shifted, selected by a reservoir, or repeated per reuse round.
    return gTargetColor[id].xyz + indirect;
#else
    return indirect;
#endif
#endif
#else
    return gTargetColor[id].xyz;
#endif
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= gLF.params.frameDim)) return;
    uint id = gLF.targetID(tid.xy, 0);
    float3 color;
    if (gLF.params.representation == 1)
        color = float3(contribution(id).x, contribution(id + 1).y, contribution(id + 2).z);
    else color = contribution(id);
    gOutput[tid.xy] = float4(color, 1.f);
}

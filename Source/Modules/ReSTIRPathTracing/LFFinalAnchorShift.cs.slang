// SPDX-License-Identifier: BSD-3-Clause
// Expand the final compact RGB anchor reservoirs only after all reuse rounds.
// Every group owns its members, so scalar output stores cannot race. No full
// per-subpixel reservoir bank is allocated or participates in spatial reuse.
import LFShift;
import LFEstimator;
import LFStatistics;
import LightField;
import PathReservoir;
import ReSTIRPT;

LightField gLF;
ReSTIRPT gReSTIR;
ReSTIRPathTracingParams gParams;
float3 gAnchorWeights;
uint gGroupCount;
StructuredBuffer<LFGroup> gGroups;
    StructuredBuffer<uint> gGroupViews;
StructuredBuffer<uint> gAnchors;
StructuredBuffer<PathReservoir> gSources;
RWStructuredBuffer<float> gIndirect;
#if LF_CAPTURE_EXPANSION
RWStructuredBuffer<float4> gExpansionRecords; // Destination integrand.xyz, Jacobian.
#endif

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x + 65536u * tid.y;
    if (index >= gGroupCount) return;
    LFGroup group = lfLoadGroup(gGroups, gGroupViews, index);
    uint anchor = lfGroupIndex(gAnchors, index);
    PathReservoir source = gSources[index];
    float3 f[3];
    float jacobian[3];
    float sourceHat = lfTarget(source.integrand, 3u);
    float compensation = 0.f, mass = 0.f;
    uint shifts = 0, failures = 0;
    for (uint i = 0; i < group.count; ++i)
    {
        uint id = group.members[i];
        mass += gAnchorWeights[id % 3u];
        float J = id == anchor ? 1.f : 0.f;
        PathReservoir shifted = source;
        if (id != anchor)
        {
            shifted.integrand = 0.f;
            if (source.weight > 0.f)
            {
                shifted = shiftLFPath(gLF, gReSTIR, gParams, source, id, float3(0), false, J);
                ++shifts;
                failures += uint(J == 0.f);
#if LF_VALIDATE_TRANSPORT
                if (J > 0.f)
                {
                    float inverseJ;
                    PathReservoir inverse = shiftLFPath(gLF, gReSTIR, gParams, shifted, anchor, float3(0), false, inverseJ);
                    uint ignored;
                    gReSTIR.lfStatistics.InterlockedAdd(20, 1, ignored);
                    if (any(abs(inverse.integrand - source.integrand) > 1e-5f + 1e-3f * abs(source.integrand)) ||
                        !all(isfinite(inverse.integrand)) || abs(inverseJ * J - 1.f) > 0.00101f)
                        gReSTIR.lfStatistics.InterlockedAdd(24, 1, ignored);
                }
#endif
            }
            compensation += lfAnchorReverseCompensation(sourceHat, lfTarget(shifted.integrand, 3u) * J, group.count);
        }
        f[i] = shifted.integrand;
        jacobian[i] = J;
#if LF_CAPTURE_EXPANSION
        gExpansionRecords[id] = float4(f[i], J);
#endif
    }
    float alpha = gAnchorWeights[anchor % 3u] / mass;
    for (uint i = 0; i < group.count; ++i)
    {
        uint id = group.members[i];
        float factor = lfFinalAnchorCoefficient(sourceHat, lfTarget(f[i], 3u) * jacobian[i],
            compensation, group.count, alpha, id == anchor);
        // Analytically resolve the single weighted candidate; no final RIS draw
        // or per-target path record is needed. Failed shifts contribute zero.
        gIndirect[id] = f[i][id % 3u] * jacobian[i] * source.weight * factor;
    }
    lfCountWave(gReSTIR.lfStatistics, 4, shifts);
    lfCountWave(gReSTIR.lfStatistics, 8, failures);
}

// SPDX-License-Identifier: BSD-3-Clause
// Read-only conditional-estimator probes. No reservoir or RNG writes.
import PathReservoir;
import LFEstimator;

StructuredBuffer<PathReservoir> gCentral, gSources, gScratch;
StructuredBuffer<uint4> gCandidates;
struct LFProbeForward
{
    float3 integrand;
    float jacobian;
    float reconnectionJacobian;
};
StructuredBuffer<LFProbeForward> gForward;
RWStructuredBuffer<float2> gProbe;
uint gTargetCount, gBatchBase, gBatchCount, gStage, gMode, gSlots;

float cleanWeight(float w) { return (isnan(w) || isinf(w)) ? 0.f : w; }
float h(float3 f) { return PathRISState::toScalar(f); }

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local, channel = id % 3;
    PathReservoir central = gCentral[id];
    float2 own = float2(h(central.integrand) * central.weight, central.integrand[channel] * central.weight);
    uint address = gStage * gTargetCount + id;
    if (gMode == 0)
    {
        gProbe[id] = own;
        gProbe[gTargetCount + id] = own; // T-off/reset passthrough; overwritten if T runs.
        gProbe[3 * gTargetCount + id] = 0.f; // S2 is absent in a two-round TSA chain.
        return;
    }
    if (gMode == 1)
    {
        if (gCandidates[local * 2].w == 0) { gProbe[address] = own; return; }
        PathReservoir history = gScratch[local], forward = gScratch[gBatchCount + local];
        float currentHat = h(central.integrand) * central.M;
        float reverseHat = asfloat(gCandidates[local * 2 + 1].y) * history.M;
        float currentMIS = currentHat + reverseHat > 0.f ? currentHat / (currentHat + reverseHat) : 0.f;
        float historyHat = h(history.integrand) * history.M;
        float J = forward.weight;
        float forwardHat = h(forward.integrand) * J * central.M;
        float historyMIS = historyHat + forwardHat > 0.f ? historyHat / (historyHat + forwardHat) : 0.f;
        float wc = cleanWeight(h(central.integrand) * 1.f * central.weight * currentMIS);
        float wh = cleanWeight(h(forward.integrand) * J * history.weight * historyMIS);
        float3 color = lfDecoupledContribution(central.integrand, h(central.integrand), wc);
        color += lfDecoupledContribution(forward.integrand, h(forward.integrand), wh);
        gProbe[address] = float2(wc + wh, color[channel]); // Temporal has no slot-count divisor.
        return;
    }
    uint count = 0;
    for (uint slot = 0; slot < gSlots; ++slot)
        count += uint(gCandidates[local * gSlots + slot].x != 0xffffffffu);
    if (count == 0) { gProbe[address] = own; return; }
    float centralMIS = 1.f, weight = 0.f;
    float3 color = 0.f;
    for (uint slot = 0; slot < gSlots; ++slot)
    {
        uint pair = local * gSlots + slot;
        uint4 candidate = gCandidates[pair];
        if (candidate.x == 0xffffffffu) continue;
        float correction = asfloat(candidate.y), reverseHat = asfloat(candidate.z);
        centralMIS += correction * lfPairReverseCompensation(h(central.integrand), reverseHat, count);
        PathReservoir source = gSources[candidate.x];
        LFProbeForward forward = gForward[pair];
        float mis = lfPairForwardMIS(h(source.integrand), h(forward.integrand) * forward.jacobian, count);
        float w = cleanWeight(h(forward.integrand) * forward.jacobian * source.weight * (correction * mis));
        color += lfDecoupledContribution(forward.integrand, h(forward.integrand), w);
        weight += w;
    }
    float wc = cleanWeight(h(central.integrand) * 1.f * central.weight * centralMIS);
    color += lfDecoupledContribution(central.integrand, h(central.integrand), wc);
    weight += wc;
    gProbe[address] = float2(weight / float(count + 1), (color / float(count + 1))[channel]);
}

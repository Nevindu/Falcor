// SPDX-License-Identifier: BSD-3-Clause
// Read-only fork diagnostics. Mirrors the conditional final estimator; never feeds history.
import PathReservoir;
import LFEstimator;
StructuredBuffer<PathReservoir> gCentral, gSources;
StructuredBuffer<uint4> gCandidates;
struct LFProbeForward { float3 integrand; float jacobian; float reconnectionJacobian; };
StructuredBuffer<LFProbeForward> gForward;
StructuredBuffer<float> gFinalColor;
RWStructuredBuffer<float4> gProbe, gSamples;
RWStructuredBuffer<uint> gStatus;
uint gTargetCount, gBatchBase, gBatchCount, gVariant, gSampleCount;
float cleanWeight(float w) { return isnan(w) || isinf(w) ? 0.f : w; }
float h(float3 f) { return PathRISState::toScalar(f); }
uint scramble(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local, channel = id % 3;
    uint pixel = id / 3, block = pixel / 450;
    uint blockSize = min(450u, gTargetCount / 3 - block * 450);
    bool sampled = pixel % 450 == scramble(block ^ 0xd53a9b21u) % blockSize;
    uint sampleBase = (gVariant * gSampleCount + block * 3 + channel) * 13;
    if (sampled) for (uint slot = 0; slot < 13; ++slot)
        gSamples[sampleBase + slot] = float4(0.f, 0.f, asfloat(0xffffffffu), asfloat(0xffffffffu));
    PathReservoir central = gCentral[id];
    uint count = 0;
    for (uint slot = 0; slot < 12; ++slot) count += uint(gCandidates[local * 12 + slot].x != 0xffffffffu);
    float centralMIS = 1.f, weight = 0.f, weight2 = 0.f;
    float3 color = 0.f;
    for (uint slot = 0; slot < 12; ++slot)
    {
        uint pair = local * 12 + slot;
        uint4 candidate = gCandidates[pair];
        if (candidate.x == 0xffffffffu) continue;
        float correction = asfloat(candidate.y), reverseHat = asfloat(candidate.z);
        centralMIS += correction * lfPairReverseCompensation(h(central.integrand), reverseHat, count);
        PathReservoir source = gSources[candidate.x];
        LFProbeForward forward = gForward[pair];
        float mis = lfPairForwardMIS(h(source.integrand), h(forward.integrand) * forward.jacobian, count);
        float w = cleanWeight(h(forward.integrand) * forward.jacobian * source.weight * (correction * mis));
        color += lfDecoupledContribution(forward.integrand, h(forward.integrand), w);
        weight += w; weight2 += w * w;
        if (sampled) gSamples[sampleBase + slot] = float4(w,
            h(forward.integrand) > 0.f ? forward.integrand[channel] / h(forward.integrand) : 0.f,
            asfloat(source.initRandomSeed), asfloat(candidate.x));
    }
    float wc = cleanWeight(h(central.integrand) * 1.f * central.weight * centralMIS);
    color += lfDecoupledContribution(central.integrand, h(central.integrand), wc);
    weight += wc; weight2 += wc * wc;
    float C = (color / float(count + 1))[channel];
    // Production directly copies its normalized reservoir if no neighbors exist.
    if (count == 0) C = central.integrand[channel] * central.weight;
    gProbe[gVariant * gTargetCount + id] = float4(weight / float(count + 1), C,
        float(count), weight2 > 0.f ? weight * weight / weight2 : 0.f);
    if (sampled) gSamples[sampleBase + 12] = float4(wc,
        h(central.integrand) > 0.f ? central.integrand[channel] / h(central.integrand) : 0.f,
        asfloat(central.initRandomSeed), asfloat(id));
    if (asuint(C) != asuint(gFinalColor[id])) InterlockedAdd(gStatus[gVariant * 4], 1);
}

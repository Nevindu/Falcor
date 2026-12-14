// SPDX-License-Identifier: BSD-3-Clause
import LFTemporal;
import LFTemporalLookup;
#if LF_QUILT_MOTION_VECTORS
import LFQuiltMotion;
#endif
import LFShift;
import LFStatistics;
import LightField;
import PathReservoir;
import ReSTIRPT;
import RetraceWorkQueue;
import Utils.Sampling.SampleGenerator;

LightField gLF;
ReSTIRPT gReSTIR;
ReSTIRPathTracingParams gParams;
StructuredBuffer<PathReservoir> gCentral, gHistory;
RWStructuredBuffer<PathReservoir> gOutput;
#if LF_TEMPORAL_COMPACT
// Fixed Point support with one snapped donor. Unchanged path fields stay in gHistory.
struct LFTemporalForwardResult
{
    float3 integrand;
    float jacobian;
    float reconnectionJacobian;
};
RWStructuredBuffer<uint> gDonors;
RWStructuredBuffer<LFTemporalForwardResult> gTemporalForward;
RWStructuredBuffer<float> gTemporalReverse;
#else
RWStructuredBuffer<PathReservoir> gScratch;
RWStructuredBuffer<uint4> gData;
RetraceWorkQueue gQueue;
#endif
uint gBatchBase, gBatchCount, gHistoryCap, gTemporalCap, gGather;
bool gValidateTransport;
float2 gTemporalSigma;
LFTemporalLatticeData gLFTemporalLattice;

#ifndef LF_TEMPORAL_PROFILE_SPLIT
#define LF_TEMPORAL_PROFILE_SPLIT 0
#endif
#ifndef LF_TEMPORAL_PROFILE_DIRECTION
#define LF_TEMPORAL_PROFILE_DIRECTION 2
#endif

#if LF_TEMPORAL_PROFILE_SPLIT
// Diagnostic decomposition only. Extra dispatches/storage perturb timing;
// compare against the original combined dispatch and verify image parity.
[numthreads(64, 1, 1)]
void localizeHistory(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    float3 query;
    bool valid = lfTemporalLocalize(gLF, gBatchBase + local, query);
    gData[local * 2] = uint4(asuint(query), uint(valid));
}

[numthreads(64, 1, 1)]
void lookupHistory(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local;
    float3 query = asfloat(gData[local * 2].xyz);
    uint selected = 0xffffffffu;
    if (gData[local * 2].w != 0)
    {
        float score; uint checks;
#if LF_TEMPORAL_LOOKUP == 6
        selected = lfTemporalReducedLattice(gLF, gLFTemporalLattice, gLF.channel(id), query, gTemporalSigma, score, checks);
#elif LF_TEMPORAL_LOOKUP == 1
        selected = lfTemporalArithmeticProfile(gLF, gLF.channel(id), query, score, checks);
#elif LF_TEMPORAL_LOOKUP == 4
        selected = lfTemporalArithmeticSAAllChannels(gLF, query, gTemporalSigma, score, checks);
#else
        selected = lfTemporalArithmeticSA(gLF, gLF.channel(id), query, gTemporalSigma, score, checks);
#endif
        if (selected != 0xffffffffu) query = gLF.center(selected);
    }
    gData[local * 2] = uint4(asuint(query), uint(selected != 0xffffffffu));
    gData[local * 2 + 1] = uint4(selected, 0, 0, 0);
}
#endif

uint temporalTargetChannel(uint id)
{
#if LF_INTERLACED_RGB_REUSE
    return 3; // Common luminance target through every temporal and spatial merge.
#else
    return gLF.channel(id);
#endif
}

// Diagnostics only: wave-reduced nonnegative sums, kept outside timed runs.
void temporalDiagnosticSum(uint offset, float value)
{
    float sum = WaveActiveSum(isfinite(value) && value > 0.f ? value : 0.f);
    if (WaveIsFirstLane() && sum > 0.f)
    {
        uint old = gReSTIR.lfStatistics.Load(offset), observed;
        do
        {
            gReSTIR.lfStatistics.InterlockedCompareExchange(offset, old, asuint(asfloat(old) + sum), observed);
            if (observed == old) break;
            old = observed;
        } while (true);
    }
}

[numthreads(64, 1, 1)]
void collectHistory(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local, channel = temporalTargetChannel(id);
    float3 query;
    LFTemporalDomains domains = {};
#if LF_TEMPORAL_PROFILE_SPLIT
    query = asfloat(gData[local * 2].xyz);
    domains.count = gData[local * 2].w;
    domains.ids[0] = gData[local * 2 + 1].x;
    domains.beta[0] = 1.f;
#else
#if LF_QUILT_MOTION_VECTORS
    bool localized = lfQuiltTemporalLocalize(gLF, id, gReSTIR.lfQuiltMotionVectors[gLF.pixel(id)], query);
#elif LF_TEMPORAL_PRIMARY_CACHE
    bool localized = lfTemporalLocalize(gLF, id, query, gReSTIR.lfPrimaryHitDistances[id], true);
#else
    bool localized = lfTemporalLocalize(gLF, id, query);
#endif
    if (localized)
    {
#if LF_TEMPORAL_LOOKUP != 0
        float score; uint checks, selected;
#if LF_TEMPORAL_LOOKUP == 6
        selected = lfTemporalReducedLattice(gLF, gLFTemporalLattice, gLF.channel(id), query, gTemporalSigma, score, checks);
#elif LF_TEMPORAL_LOOKUP == 1
        selected = lfTemporalArithmeticProfile(gLF, gLF.channel(id), query, score, checks);
#elif LF_TEMPORAL_LOOKUP == 2
        selected = lfTemporalArithmeticSA(gLF, gLF.channel(id), query, gTemporalSigma, score, checks);
#elif LF_TEMPORAL_LOOKUP == 4
        selected = lfTemporalArithmeticSAAllChannels(gLF, query, gTemporalSigma, score, checks);
#elif LF_TEMPORAL_LOOKUP == 5
        selected = lfTemporalExhaustiveSAAllChannels(gLF, query, gTemporalSigma, score, checks);
#else
        selected = lfTemporalExhaustiveLookup(gLF, gLF.channel(id), query, 1, gTemporalSigma, score, checks);
#endif
        if (selected != 0xffffffffu)
        {
            domains.ids[0] = selected; domains.count = 1; domains.beta[0] = 1.f;
#if !LF_TEMPORAL_COMPACT
            query = gLF.center(selected);
#endif
        }
#else
        domains = lfFindTemporalDomains(gLF, id, query, gTemporalCap, gGather);
#endif
    }
#endif
    uint donor = domains.count > 0 ? domains.ids[0] : 0xffffffffu;
#if LF_CAPTURE_SELECTED_NEIGHBORS
    gReSTIR.lfSelectedNeighbors[id] = donor;
#endif
#if LF_TEMPORAL_COMPACT
    gDonors[local] = donor;
    lfCountWave(gReSTIR.lfStatistics, 40, domains.count);
#else
    bool point = gLF.params.filter == 0;
    bool aligned = false;
    // Point mode already takes the direct history branch and has full support;
    // aligned only affects filtered reconstruction, so do not recalibrate here.
    [branch] if (!point) aligned = domains.count == 1 && all(query == gLF.center(domains.ids[0]));
    PathReservoir history = {};
    float confidence = 0.f;
    SampleGenerator rng = SampleGenerator(uint2(id, 0x48495354u), gParams.seed);
    if (aligned || point)
    {
        if (domains.count > 0) { history = gHistory[domains.ids[0]]; confidence = history.M; }
    }
    else
    {
        for (uint i = 0; i < domains.count; ++i)
        {
            PathReservoir source = gHistory[domains.ids[i]];
            confidence += domains.beta[i] * source.M; // Includes empty realizations.
            float3 center = gLF.center(domains.ids[i]);
            float3 z = source.lfSample.filterZ + gLF.standardOffset(center - query);
            float density = gLF.normalizedDensity(z);
            float mixture = lfTemporalDensity(gLF, domains, source.lfSample.filterZ, center);
            float mis = mixture > 0.f ? domains.beta[i] * density / mixture : 0.f;
            source.lfSample.filterZ = z;
            history.merge(source.integrand, 1.f, source, rng, mis, channel);
        }
        history.finalizeReservoirWeight(channel);
    }
    history.M = min(confidence, float(gHistoryCap));
    bool support = point || aligned || lfTemporalDensity(gLF, domains, gCentral[id].lfSample.filterZ, query) > 0.f;
    gScratch[local] = history;
    PathReservoir empty = {}; gScratch[gBatchCount + local] = empty;
    gData[local * 2] = uint4(asuint(query), domains.count);
    // The reverse shift uses the exact snapped donor ray in the cache variant.
    gData[local * 2 + 1] = uint4(donor, 0, 0, 0);
    // Two exact mappings, each used once. Source zero does not remove the
    // historical proposal or suppress the reverse support evaluation.
    bool forward = domains.count > 0 && history.weight > 0.f;
    bool reverse = domains.count > 0 && support && gCentral[id].weight > 0.f;
    uint first = gQueue.addCounter(uint(forward) + uint(reverse));
    if (forward) gQueue.retraceWorkItems.Store4(16 * first++, uint4(id, id, local, 0));
    if (reverse) gQueue.retraceWorkItems.Store4(16 * first, uint4(id, id, local, 1));
    lfCountWave(gReSTIR.lfStatistics, 40, domains.count);
    lfCountWave(gReSTIR.lfStatistics, 44, uint(forward));
    lfCountWave(gReSTIR.lfStatistics, 48, uint(reverse));
#endif
}

[numthreads(64, 1, 1)]
void shiftHistory(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x + 65536 * tid.y;
#if LF_TEMPORAL_COMPACT
    // Round the direction boundary up to a 64-thread group. Each wave must
    // use a uniform statistics counter, including in the final partial batch.
    uint directionStride = (gBatchCount + 63u) & ~63u;
    bool reverse = index >= directionStride;
    uint local = reverse ? index - directionStride : index;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local, donor = gDonors[local];
    PathReservoir source = {};
    if (donor != 0xffffffffu)
        source = reverse ? gCentral[id] : gHistory[donor];
    bool activeShift = donor != 0xffffffffu && source.weight > 0.f;
    lfCountWave(gReSTIR.lfStatistics, reverse ? 48u : 44u, uint(activeShift));
    LFTemporalForwardResult forward = {};
    if (activeShift)
    {
        uint primaryTarget = reverse ? donor : id;
        float J;
        PathReservoir shifted = shiftLFPathAt(gLF, gReSTIR, gParams, source, id,
            gLF.center(primaryTarget), 0.f, reverse, J, false, false, primaryTarget);
        forward = { shifted.integrand, J, shifted.reconnectionJacobian };
    }
    if (reverse)
        gTemporalReverse[local] = lfTarget(forward.integrand, temporalTargetChannel(id)) * forward.jacobian;
    else
        gTemporalForward[local] = forward;
#else
    if (index >= gQueue.counters.Load(0)) return;
    uint4 work = gQueue.retraceWorkItems.Load4(16 * index);
#if LF_TEMPORAL_PROFILE_DIRECTION != 2
    // Both diagnostic directions scan the same queue. The additional scan and
    // inactive lanes are part of the measured split overhead, not free work.
    if (work.w != LF_TEMPORAL_PROFILE_DIRECTION) return;
#endif
    uint id = work.y, local = work.z;
    PathReservoir source = work.w == 0 ? gScratch[local] : gCentral[id];
    float3 query = asfloat(gData[local * 2].xyz);
    float J;
    // Interlaced/filtered paths retain their original static-scene mapping.
    const bool dynamicTemporal = LF_QUILT_MOTION_VECTORS && gReSTIR.kTemporalUpdateForDynamicScene;
    uint primaryTarget = work.w == 0 ? id : gData[local * 2 + 1].x;
    PathReservoir shifted = shiftLFPathAt(gLF, gReSTIR, gParams, source, id,
        work.w == 0 ? gLF.center(id) : query, source.lfSample.filterZ, work.w != 0, J, false, dynamicTemporal, primaryTarget);
    if (gValidateTransport)
    {
        if (work.w == 0) lfCountWave(gReSTIR.lfStatistics, 96, uint(J > 0.f && any(shifted.integrand > 0.f)));
        else lfCountWave(gReSTIR.lfStatistics, 100, uint(J > 0.f && any(shifted.integrand > 0.f)));
    }
    if (work.w == 0) { shifted.weight = J; gScratch[gBatchCount + local] = shifted; }
    else
    {
        gData[local * 2 + 1].y = asuint(lfTarget(shifted.integrand, temporalTargetChannel(id)) * J);
    }
    uint ignored;
    if (gValidateTransport && J > 0.f)
    {
        float inverseJ;
        PathReservoir inverse = shiftLFPathAt(gLF, gReSTIR, gParams, shifted, id,
            work.w == 0 ? query : gLF.center(id), source.lfSample.filterZ, work.w == 0, inverseJ, false, dynamicTemporal);
        gReSTIR.lfStatistics.InterlockedAdd(52, 1, ignored);
        gReSTIR.lfStatistics.InterlockedAdd(104, 1, ignored);
        if (any(abs(inverse.integrand - source.integrand) > 1e-5f + 1e-3f * abs(source.integrand)) ||
            !all(isfinite(inverse.integrand)) || abs(inverseJ * J - 1.f) > 0.00101f)
        {
            gReSTIR.lfStatistics.InterlockedAdd(56, 1, ignored);
            // The first 32 replay failures share the existing diagnostic region
            // with spatial failures, using its global counter for unique slots.
            if (ignored < 32)
            {
                uint d = 256u + 8u * ignored;
                gReSTIR.lfDiagnostics[d] = float4(source.integrand, float(id));
                gReSTIR.lfDiagnostics[d+1] = float4(shifted.integrand, J);
                gReSTIR.lfDiagnostics[d+2] = float4(inverse.integrand, inverseJ);
                gReSTIR.lfDiagnostics[d+3] = float4(query, float(work.w));
                gReSTIR.lfDiagnostics[d+4] = float4(source.weight, source.M, float(source.pathFlags.rcVertexLength()), float(source.pathFlags.pathLength()));
                gReSTIR.lfDiagnostics[d+5] = float4(source.reconnectionWi, 0.f);
                gReSTIR.lfDiagnostics[d+6] = float4(source.reconnectionIncidentRadiance, 0.f);
                gReSTIR.lfDiagnostics[d+7] = float4(asfloat(source.pathFlags.flags), asfloat(source.initRandomSeed), -1.f, 0.f);
            }
            gReSTIR.lfStatistics.InterlockedAdd(108, 1, ignored);
            if (work.w == 0) gData[local * 2 + 1].z = 1;
            else gData[local * 2 + 1].w = 1;
        }
    }
#endif
}

[numthreads(64, 1, 1)]
void gatherHistory(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local, channel = temporalTargetChannel(id);
    PathReservoir current = gCentral[id];
#if LF_TEMPORAL_COMPACT
    uint donor = gDonors[local];
    if (donor == 0xffffffffu) { gOutput[id] = current; return; }
    PathReservoir history = gHistory[donor];
    history.M = min(history.M, float(gHistoryCap));
    LFTemporalForwardResult shifted = gTemporalForward[local];
    PathReservoir forward = history;
    forward.lfSample.targetID = id;
    forward.lfSample.filterZ = 0.f;
    forward.integrand = shifted.integrand;
    forward.reconnectionJacobian = shifted.reconnectionJacobian;
    forward.weight = shifted.jacobian;
    float reverseHat = gTemporalReverse[local] * history.M;
#else
    if (gData[local * 2].w == 0) { gOutput[id] = current; return; }
    PathReservoir history = gScratch[local], forward = gScratch[gBatchCount + local];
    float reverseHat = asfloat(gData[local * 2 + 1].y) * history.M;
#endif
    float currentHat = lfTarget(current.integrand, channel) * current.M;
    float currentMIS = currentHat + reverseHat > 0.f ? currentHat / (currentHat + reverseHat) : 0.f;
    float historyHat = lfTarget(history.integrand, channel) * history.M;
    float J = forward.weight;
    float forwardHat = lfTarget(forward.integrand, channel) * J * current.M;
    float historyMIS = historyHat + forwardHat > 0.f ? historyHat / (historyHat + forwardHat) : 0.f;
#if !LF_TEMPORAL_COMPACT
    if (gValidateTransport)
    {
        uint physicalChannel = gLF.channel(id);
        float c = lfTarget(current.integrand, physicalChannel) * current.weight * currentMIS;
        float h = lfTarget(forward.integrand, physicalChannel) * history.weight * J * historyMIS;
        uint2 failures = gData[local * 2 + 1].zw;
        float affected = (failures.x != 0 ? h : 0.f) + (failures.y != 0 ? c : 0.f);
        temporalDiagnosticSum(116, affected);
        temporalDiagnosticSum(120, c + h);
        uint ignored;
        if (isfinite(affected) && affected > 0.f) gReSTIR.lfStatistics.InterlockedMax(112, asuint(affected), ignored);
    }
#endif
    forward.weight = history.weight;
    PathReservoir result = {};
    SampleGenerator rng = SampleGenerator(uint2(id, 0x54454d50u), gParams.seed);
    result.merge(current.integrand, 1.f, current, rng, currentMIS, channel);
    result.merge(forward.integrand, J, forward, rng, historyMIS, channel);
    result.finalizeReservoirWeight(channel);
    result.M = min(current.M + history.M, float(gHistoryCap));
    gOutput[id] = result;
}

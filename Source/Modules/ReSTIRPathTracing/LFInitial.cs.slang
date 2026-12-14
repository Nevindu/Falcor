// SPDX-License-Identifier: BSD-3-Clause
import LFShift;
import LightField;
import Utils.Sampling.SampleGenerator;
import PathReservoir;
import ReSTIRPT;
import LFEstimator;
import LFStatistics;
import RetraceWorkQueue;

LightField gLF;
ReSTIRPT gReSTIR;
ReSTIRPathTracingParams gParams;
float3 gAnchorWeights;
uint gGroupCount;
StructuredBuffer<LFGroup> gGroups;
    StructuredBuffer<uint> gGroupViews;
StructuredBuffer<uint> gTargetGroups;
RWStructuredBuffer<uint> gAnchors;
StructuredBuffer<PathReservoir> gFresh;
RWStructuredBuffer<PathReservoir> gShifts;
RWStructuredBuffer<PathReservoir> gTargets;
RetraceWorkQueue gQueue;
uint gBatchBase;
uint gBatchCount;

// Each compact work item stores explicit source and destination target IDs.
// The remaining words identify the source bank and mapping (canonical,
// same-normalized-filter-coordinate for this stage). No 2D reciprocal LUT.
[numthreads(64, 1, 1)]
void queueAnchorShifts(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local;
    uint anchor = lfGroupIndex(gAnchors, lfGroupIndex(gTargetGroups, id));
    PathReservoir source = gFresh[anchor];
    bool enqueue = id != anchor && source.weight > 0.f;
    uint slot = gQueue.addCounter(enqueue ? 1 : 0);
    if (enqueue) gQueue.retraceWorkItems.Store4(16 * slot, uint4(anchor, id, 0, 0));
    else
    {
        source.weight = id == anchor ? 1.f : 0.f;
        source.lfSample.targetID = id;
        gShifts[id] = source;
    }
}

float anchorWeight(uint id) { return gLF.params.representation == 1 ? gAnchorWeights[id % 3] : 1.f; }
float groupWeight(LFGroup group)
{
    float sum = 0.f;
    for (uint i = 0; i < group.count; ++i) sum += anchorWeight(group.members[i]);
    return sum;
}

bool lfClose(float3 actual, float3 expected)
{
    return all(isfinite(actual)) && all(abs(actual - expected) <= 1e-5f + 1e-3f * abs(expected));
}

[numthreads(64, 1, 1)]
void validateTransport(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x + 65536 * tid.y;
    if (index >= gGroupCount) return;
    LFGroup group = lfLoadGroup(gGroups, gGroupViews, index);
    uint anchor = lfGroupIndex(gAnchors, index);
    PathReservoir source = gFresh[anchor];
    if (!(source.weight > 0.f)) return;
    uint ignored;
    float J;
    PathReservoir identity = shiftLFPath(gLF, gReSTIR, gParams, source, anchor, source.lfSample.filterZ, false, J);
    // Reconnection is a partial map: Falcor rejects a delta event on either
    // side of its connection, including at the same camera measurement.
    // Classify support from stored path flags before inspecting the result.
    // Test that this domain produces exact zero proposals; never substitute
    // copied radiance or count it as a successful identity/replay shift.
    bool rejectedDeltaConnection = gReSTIR.kShiftMapping == uint(ReSTIRPT::ShiftMapping::Reconnection) &&
        !source.pathFlags.isVeryDirectLight() && source.pathFlags.rcVertexLength() < gReSTIR.kMaximumRcLength &&
        (source.pathFlags.decodeIsDeltaEvent(true) || source.pathFlags.decodeIsDeltaEvent(false));
    if (rejectedDeltaConnection)
    {
        gReSTIR.lfStatistics.InterlockedAdd(64, 1, ignored);
        bool failed = J != 0.f || any(identity.integrand != 0.f);
        for (uint i = 0; i < group.count; ++i)
            if (group.members[i] != anchor)
                failed = failed || gShifts[group.members[i]].weight != 0.f || any(gShifts[group.members[i]].integrand != 0.f);
        if (failed) gReSTIR.lfStatistics.InterlockedAdd(68, 1, ignored);
        return;
    }
    gReSTIR.lfStatistics.InterlockedAdd(12, 1, ignored);
    if (!lfClose(identity.integrand, source.integrand) || abs(J - 1.f) > 0.00101f)
    {
        gReSTIR.lfStatistics.InterlockedAdd(16, 1, ignored);
        if (ignored < 32)
        {
            uint d = ignored * 8;
            gReSTIR.lfDiagnostics[d] = float4(source.integrand, float(anchor));
            gReSTIR.lfDiagnostics[d + 1] = float4(identity.integrand, J);
            gReSTIR.lfDiagnostics[d + 2] = float4(source.lfSample.filterZ, source.weight);
            gReSTIR.lfDiagnostics[d + 3] = float4(source.pathFlags.pathLength(), source.pathFlags.rcVertexLength(), source.pathFlags.lastVertexNEE() ? 1 : 0, source.pathFlags.isVeryDirectLight() ? 1 : 0);
            gReSTIR.lfDiagnostics[d + 4] = float4(source.reconnectionIncidentRadiance, source.reconnectionJacobian);
            gReSTIR.lfDiagnostics[d + 5] = float4(identity.reconnectionIncidentRadiance, identity.reconnectionJacobian);
            gReSTIR.lfDiagnostics[d + 6] = float4(source.reconnectionWi, float(source.initRandomSeed));
            gReSTIR.lfDiagnostics[d + 7] = float4(identity.reconnectionWi, float(source.rcNextVertexBounceSeed));
        }
    }
    PathReservoir repeated = shiftLFPath(gLF, gReSTIR, gParams, identity, anchor, source.lfSample.filterZ, false, J);
    if (!lfClose(repeated.integrand, source.integrand) || abs(J - 1.f) > 0.00101f)
        gReSTIR.lfStatistics.InterlockedAdd(28, 1, ignored);
    for (uint i = 0; i < group.count; ++i)
    {
        uint member = group.members[i];
        if (member == anchor) continue;
        PathReservoir forward = gShifts[member];
        float forwardJ = forward.weight;
        if (!(forwardJ > 0.f)) continue;
        forward.weight = source.weight;
        PathReservoir inverse = shiftLFPath(gLF, gReSTIR, gParams, forward, anchor, source.lfSample.filterZ, false, J);
        gReSTIR.lfStatistics.InterlockedAdd(20, 1, ignored);
        if (!lfClose(inverse.integrand, source.integrand) || abs(J * forwardJ - 1.f) > 0.00101f)
            gReSTIR.lfStatistics.InterlockedAdd(24, 1, ignored);
    }
}

[numthreads(256, 1, 1)]
void selectAnchors(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x + 65536 * tid.y;
    if (index >= gGroupCount) return;
    LFGroup group = lfLoadGroup(gGroups, gGroupViews, index);
    SampleGenerator rng = SampleGenerator(uint2(index, 0x414e4348u), gParams.seed);
    float threshold = sampleNext1D(rng) * groupWeight(group);
    uint selected = group.members[group.count - 1];
    for (uint i = 0; i < group.count; ++i)
    {
        threshold -= anchorWeight(group.members[i]);
        if (threshold < 0.f) { selected = group.members[i]; break; }
    }
    gAnchors[index] = selected;
}

[numthreads(64, 1, 1)]
void cacheAnchorShifts(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gQueue.counters.Load(0)) return;
    uint4 item = gQueue.retraceWorkItems.Load4(16 * local);
    uint anchor = item.x, id = item.y;
    PathReservoir source = gFresh[anchor];
    float J = 1.f;
    PathReservoir shifted = source;
    if (id != anchor)
        shifted = shiftLFPath(gLF, gReSTIR, gParams, source, id, source.lfSample.filterZ, false, J);
    // This is scratch, not a normalized reservoir. The source weight remains
    // in immutable gFresh. Both halves of the categorical estimator read this
    // exact cached shift, including failures.
    shifted.weight = J;
    gShifts[id] = shifted;
    lfCountWave(gReSTIR.lfStatistics, 4, 1);
    lfCountWave(gReSTIR.lfStatistics, 8, uint(J == 0.f));
}

[numthreads(256, 1, 1)]
void initializeTargets(uint3 tid : SV_DispatchThreadID)
{
    uint id = tid.x + 65536 * tid.y;
    if (id >= gLF.targetCount()) return;
    LFGroup group = lfLoadGroup(gGroups, gGroupViews, lfGroupIndex(gTargetGroups, id));
    uint anchor = lfGroupIndex(gAnchors, lfGroupIndex(gTargetGroups, id));
    PathReservoir source = gFresh[anchor];
    // The host bypasses the identity-shift scratch pass for this specialization.
    // Still run the original channel conversion, normalization and RNG sequence.
#if LF_IDENTITY_INITIALIZATION
    PathReservoir shifted = source;
    float J = 1.f;
#else
    PathReservoir shifted = gShifts[id];
    float J = shifted.weight;
#endif
    float sharedSource = lfTarget(source.integrand, PathRISState::initialTargetChannel(anchor));
    float mis = 0.f;
    if (J > 0.f)
    {
        if (anchor == id)
        {
            mis = 1.f;
            for (uint i = 0; i < group.count; ++i)
            {
                uint member = group.members[i];
                if (member == id) continue;
                PathReservoir reverse = gShifts[member];
                float p = lfTarget(reverse.integrand, PathRISState::initialTargetChannel(member)) * reverse.weight;
                mis += lfAnchorReverseCompensation(sharedSource, p, group.count);
            }
        }
        else
        {
            mis = lfAnchorForwardMIS(sharedSource, lfTarget(shifted.integrand, PathRISState::initialTargetChannel(id)) * J, group.count);
        }
    }
    float alpha = anchorWeight(anchor) / groupWeight(group);
    shifted.weight = source.weight;
    PathReservoir target = {};
    SampleGenerator rng = SampleGenerator(uint2(id, 0x494e4954u), gParams.seed);
#if LF_INTERLACED_RGB_REUSE
    uint targetChannel = 3u;
#else
    uint targetChannel = gLF.channel(id);
#endif
    target.merge(shifted.integrand, J, shifted, rng, mis * lfCategoricalCorrection(group.count, alpha), targetChannel);
    target.finalizeReservoirWeight(targetChannel);
    target.M = 1.f; // Even an empty realization remains a proposal.
    gTargets[id] = target;
}

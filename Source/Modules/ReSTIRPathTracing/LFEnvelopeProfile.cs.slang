// SPDX-License-Identifier: BSD-3-Clause
// Explicit diagnostic only. No storage or dispatch is added to rendering.
import LFNeighbors;
import LFSSAT;
import LFSSATEnvelope;

struct LFEnvelopeProfileState
{
    LFSSATQueries queries;
    LFSSATEnvelope envelope;
};

LFNeighborhood gNeighbors;
uint gBatchBase, gBatchCount;
RWStructuredBuffer<LFEnvelopeProfileState> gStateOutput;
StructuredBuffer<LFEnvelopeProfileState> gStateInput;
RWStructuredBuffer<uint> gSelected;
RWStructuredBuffer<uint4> gStatistics;
StructuredBuffer<uint> gExpected;
RWByteAddressBuffer gValidation;

LFEnvelopeProfileState initializeState(uint id)
{
    LFEnvelopeProfileState s;
    float2 guidance = gNeighbors.cachedGuidance[id].xy;
    s.queries.initialize(gNeighbors.lf, gNeighbors.coordinate(id), float2(guidance.x, 0.f), 1u,
        gNeighbors.ssatSpatialSigma, gNeighbors.ssatAngularSigma);
    s.envelope.initialize(gNeighbors.lf, s.queries, id, gNeighbors.cachedGuidance, true);
    return s;
}

void sampleState(uint local, inout LFEnvelopeProfileState s)
{
    uint selected[kLFSlots]; uint4 statistics;
    gNeighbors.drawSSATEnvelope(s.envelope, s.queries, gBatchBase + local, 0u, selected, statistics);
    for (uint i = 0; i < LF_REUSE_SLOTS; ++i) gSelected[local * LF_REUSE_SLOTS + i] = selected[i];
    gStatistics[local] = statistics;
}

[numthreads(64, 1, 1)]
void setupEnvelopeProfile(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536u * tid.y;
    if (local < gBatchCount) gStateOutput[local] = initializeState(gBatchBase + local);
}

[numthreads(64, 1, 1)]
void drawEnvelopeProfile(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536u * tid.y;
    if (local >= gBatchCount) return;
    LFEnvelopeProfileState s = gStateInput[local];
    sampleState(local, s);
}

[numthreads(64, 1, 1)]
void combinedEnvelopeProfile(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536u * tid.y;
    if (local >= gBatchCount) return;
    LFEnvelopeProfileState s = initializeState(gBatchBase + local);
    sampleState(local, s);
}

// Outside all timing windows. Verify both diagnostic routes reproduce the
// renderer's actual selected IDs for this frame and do not violate bounds.
[numthreads(64, 1, 1)]
void validateEnvelopeProfile(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536u * tid.y;
    if (local >= gBatchCount) return;
    uint mismatches = 0;
    for (uint i = 0; i < LF_REUSE_SLOTS; ++i)
        mismatches += gSelected[local * LF_REUSE_SLOTS + i] != gExpected[(gBatchBase + local) * LF_REUSE_SLOTS + i] ? 1u : 0u;
    uint4 stats = gStatistics[local];
    if (mismatches != 0) gValidation.InterlockedAdd(0, mismatches);
    if (stats.z != 0) gValidation.InterlockedAdd(4, stats.z);
}

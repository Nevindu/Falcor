// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFTemporalLookup;
import ReSTIRPathTracing.LightField;
LightField gLF;
LFTemporalLatticeData gLattice;
float2 gSigma;
StructuredBuffer<float4> queries;
RWStructuredBuffer<uint4> result;
RWStructuredBuffer<float2> scores;
uint gCount;
uint gWorkCount;
RWStructuredBuffer<uint> timedIDs;
#ifndef LOOKUP_PROFILE_MODE
#define LOOKUP_PROFILE_MODE 1
#endif
[numthreads(64,1,1)]
void profileLookup(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x+65536u*tid.y; if (i >= gWorkCount) return;
    float4 input = queries[i%gCount];
    float score; uint checks, id;
#if LOOKUP_PROFILE_MODE == 0
    id = lfTemporalReducedLatticeSeed(gLF,gLattice,uint(input.w),input.xyz,gSigma,score,checks);
#elif LOOKUP_PROFILE_MODE == 1
    id = lfTemporalReducedLattice(gLF,gLattice,uint(input.w),input.xyz,gSigma,score,checks);
#else
    id = lfTemporalExhaustiveLookup(gLF,uint(input.w),input.xyz,0,gSigma,score,checks);
#endif
    timedIDs[i] = id;
}
[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x; if (i >= gCount) return;
    float4 input = queries[i];
    uint code = uint(input.w), channel = code%3u;
    uint identityChannel = code >= 6u ? (channel+1u)%3u : channel;
    float3 q = input.xyz;
    if (code >= 3u) q = gLF.center(gLF.targetID(uint2(input.xy),identityChannel));
    if (code >= 9u) q += float3(.04f,.03f,.01f);
    float score; uint checks;
    uint id = lfTemporalReducedLattice(gLF,gLattice,channel,q,gSigma,score,checks);
    float referenceScore = 3.402823466e38f; uint referenceChecks = 0, reference = 0xffffffffu;
    // Invalid-query tests must not feed undefined float-to-int conversions to
    // the legacy reference routine.
    if (all(isfinite(q)) && all(abs(q.xy) < 20000.f) && abs(q.z) <= 2.f*gLF.params.viewCount)
    {
        if (gLattice.allChannels != 0)
        {
            LFTemporalWindow w = lfTemporalStripeWindow(gLF,q);
            for (int y=w.lo.y; y<=w.hi.y; ++y) for (int x=w.lo.x; x<=w.hi.x; ++x)
                lfTemporalConsiderStripe(gLF,w,q,int2(x,y),gSigma,reference,referenceScore,referenceChecks,0.0,gLattice.metric);
        }
        else reference = lfTemporalExhaustiveLookup(gLF,channel,q,gLattice.metric,gSigma,referenceScore,referenceChecks);
    }
    uint bad = 0;
    // Independent analytic checks against SSAT Quality's (6 stripes, 6 rows,
    // 1 view) distance, including the old horizontal-factor regression.
    if (gLattice.metric == 2)
    {
        float2 ssatSigma = float2(6.f,1.f);
        if (abs(lfTemporalScore(gLF,float3(6,0,0),2,ssatSigma)-1.f)>1e-6f ||
            abs(lfTemporalScore(gLF,float3(0,6,0),2,ssatSigma)-1.f)>1e-6f ||
            abs(lfTemporalScore(gLF,float3(0,0,1),2,ssatSigma)-1.f)>1e-6f ||
            abs(lfTemporalScore(gLF,float3(3,0,0),2,ssatSigma)-.25f)>1e-6f)
            bad |= 128;
    }
    if (gLattice.allChannels != 0)
    {
        // The receiver's output carrier must not constrain a common-RGB donor.
        for (uint c=0; c<3; ++c)
        {
            float otherScore; uint otherChecks;
            uint other = lfTemporalReducedLattice(gLF,gLattice,c,q,gSigma,otherScore,otherChecks);
            if (other != id || otherScore != score || otherChecks != checks) bad |= 64;
        }
    }
    if (id != 0xffffffffu)
    {
        LFTemporalWindow w = lfTemporalLatticeWindow(gLF,gLattice,channel,q);
        int2 p = int2(gLF.pixel(id));
        if (gLattice.allChannels != 0) p.x = p.x*3+int(id%3u);
        if (any(p < w.lo) || any(p > w.hi) || (gLattice.allChannels == 0 && id%3 != channel)) bad |= 1;
        float actual = lfTemporalScore(gLF,gLF.center(id)-q,gLattice.metric,gSigma);
        if (actual != score || !isfinite(actual)) bad |= 2;
        if (reference == 0xffffffffu || score+1e-5f < referenceScore) bad |= 4;
    }
    if (code >= 3u && code < 9u && (id != gLF.targetID(uint2(input.xy),identityChannel) || checks != 1 || score != 0)) bad |= 8;
    // Non-cardinal queries use a bounded approximate shortlist. Keep the old
    // metrics' identity regression checks, but the new metric can change that
    // shortlist (especially with a tighter angular sigma). Cardinal queries
    // above must still return their exact address for every metric.
    if (code >= 9u && (checks <= 1 || score <= 0 ||
        (gLattice.metric != 2 && id != gLF.targetID(uint2(input.xy),identityChannel)))) bad |= 8;
    if (checks > (gLattice.metric == 0 && gLattice.refineProfile != 0 ? 96 : 12)) bad |= 16;
    if (gLattice.metric == 0 && gLattice.refineProfile != 0 && id != reference) bad |= 32;
    result[i] = uint4(id,checks,reference,bad);
    scores[i] = float2(score,referenceScore);
}

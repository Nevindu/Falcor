// SPDX-License-Identifier: BSD-3-Clause
// Compact final-A diagnostics. The production gather remains the estimator.
import PathReservoir;
import LFEstimator;
import LFCompatibility;
import LFEPINominal;
StructuredBuffer<PathReservoir> gCentral, gSources;
StructuredBuffer<uint4> gCandidates;
struct LFProbeForward { float3 integrand; float jacobian; float reconnectionJacobian; };
StructuredBuffer<LFProbeForward> gForward;
StructuredBuffer<float> gFinalColor;
StructuredBuffer<uint> gRootIDs;
StructuredBuffer<LFCompatibilityHit> gHits;
StructuredBuffer<float4> gGuide;
RWStructuredBuffer<float4> gProbe, gSamples;
RWStructuredBuffer<uint> gStatus;
uint gTargetCount, gBatchBase, gBatchCount, gVariant, gSampleCount, gRequested;
float cleanWeight(float w) { return isnan(w) || isinf(w) ? 0.f : w; }
float h(float3 f) { return PathRISState::toScalar(f); }

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint local=tid.x+65536*tid.y;
    if(local>=gBatchCount)return;
    uint id=gBatchBase+local, channel=id%3;
    uint pixel=id/3, block=pixel/450;
    uint size=min(450u,gTargetCount/3-block*450);
    bool sampled=pixel%450==lfNominalHash(block^0xd53a9b21u)%size;
    uint record=gVariant*gSampleCount+block*3+channel, sampleBase=record*7*3;
    if(sampled)for(uint i=0;i<7*3;++i)gSamples[sampleBase+i]=0.f;
    if(sampled)for(uint i=0;i<7;++i)
        gSamples[sampleBase+i*3]=float4(0,0,asfloat(0xffffffffu),asfloat(0xffffffffu));
    PathReservoir central=gCentral[id];
    uint count=0,population=gCandidates[local*6].w;
    for(uint i=0;i<6;++i)count+=uint(gCandidates[local*6+i].x!=0xffffffffu);
    uint errors=uint(count!=min(gRequested,population));
    float centralMIS=1.f,weight=0.f;
    float3 color=0.f;
    for(uint slot=0;slot<6;++slot)
    {
        uint pair=local*6+slot;uint4 candidate=gCandidates[pair];
        if(candidate.x==0xffffffffu)continue;
        errors+=uint(candidate.x==id || candidate.x>=gTargetCount || slot>=gRequested);
        for(uint j=0;j<slot;++j)errors+=uint(candidate.x==gCandidates[local*6+j].x);
        float correction=asfloat(candidate.y),reverseHat=asfloat(candidate.z);
        centralMIS+=correction*lfPairReverseCompensation(h(central.integrand),reverseHat,count);
        PathReservoir source=gSources[candidate.x];LFProbeForward forward=gForward[pair];
        float mis=lfPairForwardMIS(h(source.integrand),h(forward.integrand)*forward.jacobian,count);
        float w=cleanWeight(h(forward.integrand)*forward.jacobian*source.weight*(correction*mis));
        color+=lfDecoupledContribution(forward.integrand,h(forward.integrand),w);weight+=w;
        uint root=gRootIDs[candidate.x];
        if(w>0.f && root==0xffffffffu)InterlockedAdd(gStatus[gVariant*4+3],1);
        if(sampled)
        {
            uint at=sampleBase+slot*3;
            gSamples[at]=float4(w,h(forward.integrand)>0.f?forward.integrand[channel]/h(forward.integrand):0.f,
                asfloat(root),asfloat(candidate.x));
            gSamples[at+1]=float4(gHits[candidate.x].positionW,forward.jacobian);
            gSamples[at+2]=float4(gHits[candidate.x].normalW,h(forward.integrand));
        }
    }
    float wc=cleanWeight(h(central.integrand)*1.f*central.weight*centralMIS);
    color+=lfDecoupledContribution(central.integrand,h(central.integrand),wc);weight+=wc;
    float C=(color/float(count+1))[channel];
    if(count==0)C=central.integrand[channel]*central.weight;
    if(asuint(C)!=asuint(gFinalColor[id]))InterlockedAdd(gStatus[gVariant*4],1);
    if(errors)InterlockedAdd(gStatus[gVariant*4+2],errors);
    if(wc>0.f && gRootIDs[id]==0xffffffffu)InterlockedAdd(gStatus[gVariant*4+3],1);
    if(sampled)
    {
        gProbe[record*4]=float4(weight/float(count+1),C,float(count),float(population));
        gProbe[record*4+1]=float4(gHits[id].positionW,asfloat(id));
        gProbe[record*4+2]=float4(gHits[id].normalW,gGuide[id].w);
        gProbe[record*4+3]=gGuide[id];
        gSamples[sampleBase+18]=float4(wc,h(central.integrand)>0.f?central.integrand[channel]/h(central.integrand):0.f,
            asfloat(gRootIDs[id]),asfloat(id));
        gSamples[sampleBase+19]=float4(gHits[id].positionW,1.f);
        gSamples[sampleBase+20]=float4(gHits[id].normalW,h(central.integrand));
    }
}

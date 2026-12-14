// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFCGNS;
import ReSTIRPathTracing.LightField;
import ReSTIRPathTracing.LFEPINominal;
import ReSTIRPathTracing.LFSameViewRect;
LightField gLF;
RWStructuredBuffer<LFCGNSGuide> guides;
RWStructuredBuffer<float4> values;
RWStructuredBuffer<uint4> draws;
uint gCount, gRequested, gCase;
LFEPINominal nominal;
LFSameViewRect rect;
RWStructuredBuffer<uint> proposalIDs;

#if LF_NOMINAL_SELECTION_CAPACITY == 32
[numthreads(64,1,1)]
void proposals(uint3 tid : SV_DispatchThreadID)
{
    uint target=tid.x;if(target>=gCount)return;
    uint ids[32],population;
    if(gCase!=0u)population=rect.selectCandidates(gLF,target,32u,734u,1u,ids);
    else population=nominal.select(gLF,float4(float(target%(3u*gLF.params.frameDim.x)),0,0,.125f),
        target,734u,1u,32u,4u,1u,64.f,ids);
    for(uint i=0u;i<32u;++i)proposalIDs[target*32u+i]=ids[i];
    draws[target]=uint4(population,0,0,0);
}
#endif

[numthreads(64,1,1)]
void weights(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x; if (i >= gCount) return;
    LFCGNSGuide a = guides[0], b = guides[i]; bool zero;
    float logWeight = lfCGNSLogWeight(a,b,1.f,8.f,true,float(i),66u,0.7f,zero);
    values[i] = float4(
        lfCGNSAngularLogWeight(.2f,0u,float(i),66u,.7f),
        lfCGNSAngularLogWeight(.2f,1u,float(i),66u,.7f),
        lfCGNSAngularLogWeight(0.f,1u,float(i),66u,.7f),
        zero ? -1.f : exp(logWeight));
}

[numthreads(64,1,1)]
void distribution(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gCount) return;
    uint candidates[32];
    for(uint i=0u;i<32u;++i) candidates[i] = i<8u ? i+1u : 0xffffffffu;
    uint selected[16];
    lfCGNSSelect(gLF,guides,0u,candidates,8u,gRequested,tid.x,2u,
        3.14159265358979323846f/4.f,8.f,false,selected);
    uint mask=0u, failures=0u;
    for(uint i=0u;i<gRequested;++i)
    {
        uint id=selected[i];
        if(id<1u || id>8u) { ++failures; continue; }
        uint bit=1u<<(id-1u); failures+=uint((mask&bit)!=0u); mask|=bit;
        if(i>0u) failures+=uint(selected[i-1u]>=id);
    }
    for(uint i=gRequested;i<16u;++i) failures+=uint(selected[i]!=0xffffffffu);
    draws[tid.x]=uint4(mask,failures,0,0);
}

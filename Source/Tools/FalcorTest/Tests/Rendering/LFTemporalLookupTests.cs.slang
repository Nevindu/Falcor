// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LFTemporalLookup;
import ReSTIRPathTracing.LightField;
LightField gLF;
StructuredBuffer<uint4> queries;
RWStructuredBuffer<uint4> results;
uint gCount,gWorkCount;
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+65536*tid.y;if(i>=gWorkCount)return;
    uint4 p=queries[i%gCount];float3 q=asfloat(p.xyz);float score;uint checks,id;
#if TEMPORAL_LOOKUP_MODE == 0
    id=lfTemporalExhaustiveLookup(gLF,p.w,q,0,float2(3,.5),score,checks);
#elif TEMPORAL_LOOKUP_MODE == 1 || TEMPORAL_LOOKUP_MODE == 4
    id=lfTemporalArithmeticProfile(gLF,p.w,q,score,checks);
#elif TEMPORAL_LOOKUP_MODE == 2
    id=lfTemporalExhaustiveLookup(gLF,p.w,q,1,float2(3,.5),score,checks);
#else
    id=lfTemporalArithmeticSA(gLF,p.w,q,float2(3,.5),score,checks);
#endif
    results[i]=uint4(id,checks,asuint(score),0);
}

[numthreads(64,1,1)]
void calibration(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+65536*tid.y;if(i>=gWorkCount)return;
    uint2 p=gLF.pixel(i);uint c=gLF.channel(i);
    float3 a=gLF.center(i),b=lfTemporalFastCenter(gLF,p,c,1.0/double(gLF.params.lineCount));
    if(any(asuint(a)!=asuint(b)))
    {
        InterlockedAdd(results[0].x,1u);
        InterlockedExchange(results[0].y,i);
    }
}

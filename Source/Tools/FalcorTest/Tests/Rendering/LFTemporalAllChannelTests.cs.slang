import LFTemporalLookup;
import LightField;
LightField gLF;
StructuredBuffer<uint4> queries;
RWStructuredBuffer<uint4> results;
uint gCount;
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+65536u*tid.y;if(i>=gCount)return;
    uint4 p=queries[i];float3 q=asfloat(p.xyz);float score;uint checks,id;
#if ALL_CHANNEL_TEST_MODE == 0
    id=lfTemporalArithmeticSA(gLF,p.w,q,float2(3,.5),score,checks);
#elif ALL_CHANNEL_TEST_MODE == 1
    id=lfTemporalArithmeticSAAllChannels(gLF,q,float2(3,.5),score,checks);
#else
    id=lfTemporalExhaustiveSAAllChannels(gLF,q,float2(3,.5),score,checks);
#endif
    results[i]=uint4(id,checks,asuint(score),0);
}

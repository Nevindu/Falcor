// Compile-only harness; does not dispatch GPU work.
import LFProximitySelect;
import LFEPINominal;
import LightField;
import LFCompatibility;
LightField gLF;
LFEPINominal gNominal;
RWStructuredBuffer<LFCompatibilityHit> gHits;
StructuredBuffer<float4> gGuide;
RWStructuredBuffer<uint> gResult;
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint selected[16], errors;
    uint count=lfProximitySelect(gLF,gNominal,gGuide[tid.x],gHits,tid.x,6u,2.f,100u,2u,selected,errors);
    for(uint k=0;k<6;++k)gResult[tid.x*8+k]=selected[k];
    gResult[tid.x*8+6]=count;gResult[tid.x*8+7]=errors;
}

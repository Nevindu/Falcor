// SPDX-License-Identifier: BSD-3-Clause
// Diagnostic ONLY: gate the entire exact nominal population before uniform sampling.
// This deliberately enumerates candidates. It is not a replacement for rank tiles.
import LFEPINominal;
import LightField;
import LFCompatibility;

bool lfProximitySampled(uint id, uint targets)
{
    uint pixel=id/3u, block=pixel/450u;
    uint size=min(450u, targets/3u-block*450u);
    return pixel%450u == lfNominalHash(block ^ 0xd53a9b21u)%size;
}

uint lfProximitySelect(LightField lf, LFEPINominal nominal, float4 guide,
    RWStructuredBuffer<LFCompatibilityHit> hits, uint target, uint requested,
    float residualPixels, uint seed, uint round, out uint selected[16], out uint supportErrors)
{
    for(uint i=0;i<16;++i)selected[i]=0xffffffffu;
    supportErrors=0;
    precise float radius=3.f*residualPixels;
    LFNominalRanges ranges=nominal.ranges(lf,guide,target,4u,1u,radius);
    uint stride=3u*lf.params.frameDim.x, population=0;
    uint rng=lfNominalHash(seed ^ lfNominalHash(target ^ 0x50524f58u) ^ lfNominalHash(round));
    for(uint k=0;k<ranges.groups;++k)
    {
        uint row=ranges.firstRow+k/ranges.views;
        uint first=row*stride+(ranges.spans[k]&65535u), count=ranges.spans[k]>>16;
        for(uint q=0;q<count;++q)
        {
            uint id=row*stride+nominal.address(first+q);
            if(id==target || !lfSingleViewGeometry(hits[target],hits[id],lf.camera.origin))continue;
            ++population;
            uint slot=population<=requested ? population-1u : lfNominalBelow(rng,population);
            if(slot<requested)selected[slot]=id;
        }
    }
    for(uint i=1;i<min(requested,population);++i)
    {uint v=selected[i],j=i;while(j>0&&selected[j-1]>v){selected[j]=selected[j-1];--j;}selected[j]=v;}
#if LF_PROXIMITY_ORACLE
    // Literal per-address oracle on the fixed diagnostic cohort. Compare membership,
    // not just population/hash, for every physical column in all three allowed rows.
    if(ranges.groups>0 && (target/3u/450u)%64u==0u && lfProximitySampled(target,lf.targetCount()))
    {
        uint j0=nominal.cameraID(target), firstView=uint(max(0,int(j0)-4));
        precise float h=3.f*guide.w;
        uint oraclePopulation=0;
        for(uint row=ranges.firstRow;row<ranges.firstRow+ranges.groups/ranges.views;++row)
        for(uint n=0;n<stride;++n)
        {
            uint id=row*stride+n, j=nominal.cameraID(id);
            bool viewOK=abs(int(j)-int(j0))<=4;
            precise float shift=h*float(int(j)-int(j0));
            bool oracle=viewOK && isfinite(shift) && abs(lfNominalResidual(n,guide.x,shift))<=radius;
            bool sliced=false;
            if(viewOK)
            {
                uint k=(row-ranges.firstRow)*ranges.views+j-firstView;
                uint count=ranges.spans[k]>>16, first=row*stride+(ranges.spans[k]&65535u);
                if(count>0)sliced=n>=nominal.address(first)&&n<=nominal.address(first+count-1u);
            }
            supportErrors+=uint(oracle!=sliced);
            if(oracle && id!=target && lfSingleViewGeometry(hits[target],hits[id],lf.camera.origin))++oraclePopulation;
        }
        supportErrors+=uint(oraclePopulation!=population);
    }
#endif
    return population;
}

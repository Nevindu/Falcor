// SPDX-License-Identifier: BSD-3-Clause
import ReSTIRPathTracing.LightField;
import Utils.Math.Ray;
import ReSTIRPathTracing.LFEPINominal;
import ReSTIRPathTracing.LFEPIDirect;
import ReSTIRPathTracing.LFNeighbors;
import Utils.Sampling.SampleGenerator;
LightField gLF;
LFEPINominal gNominal;
LFEPIDirect gDirect;
LFNeighborhood gNeighbors;
StructuredBuffer<float4> guides;
StructuredBuffer<uint4> keys; // target, seed, round, capacity
StructuredBuffer<float4> bands; // V, Ry, R in panel pixels, unused
RWStructuredBuffer<uint4> result;
RWStructuredBuffer<uint> selectedIDs;
uint gCount, gWorkCount, gBase;

#if LF_NOMINAL_PROJECTED_CELLS
[numthreads(64,1,1)]
void projectedValidate(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;if(i>=gCount)return;
    uint4 key=keys[i];float4 band=bands[i];uint ids[8],again[8];
    uint count=gNominal.select(gLF,guides[i],key.x,key.y,key.z,key.w,uint(band.x),uint(band.y),band.z,ids);
    // A second invocation also proves legacy exact-band parameters are ignored.
    uint repeated=gNominal.select(gLF,guides[i],key.x,key.y,key.z,key.w,0u,0u,0.f,again);
    uint fail=uint(count!=repeated);
    for(uint k=0;k<8;++k){selectedIDs[i*8+k]=ids[k];fail+=uint(ids[k]!=again[k]);}
    result[i]=uint4(fail,count,0,0);
}
#endif

#if LF_NOMINAL_REPRESENTATIVES
[numthreads(32,1,1)]
void representativeOracle(uint3 tid:SV_DispatchThreadID)
{
    uint i=gBase+tid.x;if(i>=gCount)return;
    uint4 key=keys[i];float4 band=bands[i],guide=guides[i];uint ids[8],again[8];
    uint total=gNominal.select(gLF,guide,key.x,key.y,key.z,key.w,uint(band.x),uint(band.y),band.z,ids);
    uint repeated=gNominal.select(gLF,guide,key.x,key.y,key.z,key.w,uint(band.x),uint(band.y),band.z,again);
    uint stride=3u*gLF.params.frameDim.x,row=key.x/stride,j0=gNominal.cameraID(key.x);
    precise float h=3.f*guide.w;
    bool good=all(isfinite(guide)) && isfinite(h);
    uint count=0,fail=uint(total!=repeated),fill=0;
    if(good)
    for(int y=max(0,int(row)-int(band.y));y<=min(int(gLF.params.frameDim.y)-1,int(row)+int(band.y));++y)
    for(uint n=0;n<stride;++n)
    {
        uint id=uint(y)*stride+n,j=gNominal.cameraID(id);
        if(id==key.x || abs(int(j)-int(j0))>int(band.x))continue;
        uint cell=(j*gNominal.cellRows+uint(y)/gNominal.cellSize)*gNominal.cellColumns+n/(3u*gNominal.cellSize);
        if(gNominal.cellRepresentatives[cell]!=id)continue;
        precise float shift=h*float(int(j)-int(j0));
        float residual=lfNominalResidual(n,guide.x,shift);
        if(isfinite(shift) && isfinite(residual) && abs(residual)<=3.f*band.z)++count;
    }
    for(uint k=0;k<8;++k)
    {
        selectedIDs[i*8+k]=ids[k];fail+=uint(ids[k]!=again[k]);
        if(ids[k]==0xffffffffu)continue;
        ++fill;uint id=ids[k],y=id/stride,n=id%stride,j=gNominal.cameraID(id);
        uint cell=(j*gNominal.cellRows+y/gNominal.cellSize)*gNominal.cellColumns+n/(3u*gNominal.cellSize);
        precise float shift=h*float(int(j)-int(j0));float residual=lfNominalResidual(n,guide.x,shift);
        fail+=uint(!good || id==key.x || id>=gLF.targetCount() || abs(int(y)-int(row))>int(band.y) ||
            abs(int(j)-int(j0))>int(band.x) || !isfinite(shift) || !isfinite(residual) || abs(residual)>3.f*band.z ||
            gNominal.cellRepresentatives[cell]!=id);
        if(k>0)fail+=uint(ids[k-1]>=ids[k]);
    }
    fail+=uint(fill!=min(key.w,count));fail+=uint(key.w>0 && total!=count);
    result[i]=uint4(fail,count,fill,total);
}
#endif

#if LF_NOMINAL_RANK_TILES
[numthreads(64,1,1)]
void rankOracle(uint3 tid:SV_DispatchThreadID)
{
    uint g=tid.x+65536u*tid.y,views=gLF.params.viewCount,stride=3u*gLF.params.frameDim.x;
    if(g>=views*gLF.params.frameDim.y) return;
    uint first=gNominal.rowOffsets[g],past=gNominal.rowOffsets[g+1],cursor=first,fail=0u;
    for(uint cut=0;cut<=stride;++cut)
    {
        while(cursor<past && gNominal.address(cursor)<cut) ++cursor;
        fail+=uint(gNominal.rankBefore(g/views,g%views,cut,stride,views)!=cursor-first);
    }
    result[g]=uint4(fail,stride+1u,0,0);
}
[numthreads(64,1,1)]
void cutOracle(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+65536u*tid.y;if(i>=gCount)return;
    uint a=lfNominalHash(i),b=lfNominalHash(a),c=lfNominalHash(b);
    float guide=float(a%4320u),shift=(float(b%400000u)-200000.f)/31.f,radius=float(c%129u)/3.f;
    if(i%4u==0u){guide=asfloat(a);shift=asfloat(b);radius=abs(asfloat(c));}
    if(i%4u==1u)guide=asfloat(asuint(guide)+(i%3u)-1u);
    uint fail=0;
    if(isfinite(guide)&&isfinite(shift)&&isfinite(radius))
    for(uint upper=0;upper<2;++upper)
    {
        uint lo=0,hi=4320;
        while(lo<hi){uint mid=lo+(hi-lo)/2u;if(lfNominalBefore(mid,guide,shift,radius,upper!=0u))lo=mid+1u;else hi=mid;}
        fail+=uint(lo!=lfNominalCut(4320u,guide,shift,radius,upper!=0u));
    }
    result[i]=uint4(fail,0,0,0);
}
#endif

[numthreads(64,1,1)]
void mapOracle(uint3 tid:SV_DispatchThreadID)
{
    uint id=tid.x+65536u*tid.y;
    if(id>=gLF.targetCount()) return;
    uint j=gNominal.cameraID(id);
    float expected=float(j)-0.5f*float(gLF.params.viewCount-1u);
    uint fail=uint(asuint(gLF.center(id).z)!=asuint(expected));
#if LF_NOMINAL_ROW_MASK_TILE
    uint stride=3u*gLF.params.frameDim.x,row=id/stride,n=id%stride;
    uint columns=(stride+LF_NOMINAL_ROW_MASK_TILE-1u)/LF_NOMINAL_ROW_MASK_TILE;
    fail+=uint((gNominal.rowMasks[((row/32u)*columns+n/LF_NOMINAL_ROW_MASK_TILE)*gLF.params.viewCount+j] & (1u<<(row%32u)))==0u);
#endif
    // Verify nominal ray creation uses that center, including physical film coordinates.
    Ray a=gLF.ray(id,0.f), b=gLF.rayAt(float3(id%(3u*gLF.params.frameDim.x),id/(3u*gLF.params.frameDim.x),expected),0.f);
    fail+=uint(any(asuint(a.origin)!=asuint(b.origin)) || any(asuint(a.dir)!=asuint(b.dir)));
    // Independently project a point on the real nominal ray into another actual
    // camera origin. Verify the renderer's signed pixel/view shear, including
    // near/far sides of the convergence plane and both camera directions.
    float3 forward=normalize(gLF.camera.w);
    float depth=gLF.params.convergenceDistance*(id%3u==0u ? .5f : id%3u==1u ? 1.f : 2.f);
    float3 point=a.origin+a.dir*(depth/dot(a.dir,forward));
    int other=clamp(int(j)+(id%2u==0u ? -4 : 4),0,int(gLF.params.viewCount)-1);
    Ray otherRay=gLF.rayAt(float3(id%(3u*gLF.params.frameDim.x),id/(3u*gLF.params.frameDim.x),float(other)-.5f*float(gLF.params.viewCount-1u)),0.f);
    float3 delta=point-otherRay.origin;
    float3 focal=otherRay.origin+delta*(gLF.params.convergenceDistance/dot(delta,forward))-gLF.camera.origin;
    float ndcX=length(gLF.camera.w)/gLF.params.convergenceDistance*dot(focal,gLF.camera.u)/dot(gLF.camera.u,gLF.camera.u);
    float projectedX=(ndcX*.5f+.5f)*float(gLF.params.frameDim.x);
    float shear=.5f*float(gLF.params.frameDim.x)*length(gLF.camera.w)/length(gLF.camera.u)*gLF.params.viewSpacing*
        (1.f/gLF.params.convergenceDistance-1.f/depth);
    float predictedX=gLF.imageCoordinate(gLF.center(id)).x+shear*float(other-int(j));
    fail+=uint(!isfinite(projectedX) || abs(projectedX-predictedX)>.003f);
    result[id]=uint4(fail,j,0,0);
}

[numthreads(64,1,1)]
void oracle(uint3 tid:SV_DispatchThreadID)
{
    uint i=gBase+tid.x+65536u*tid.y;
    if(i>=gCount) return;
    uint4 key=keys[i]; float4 guide=guides[i], band=bands[i];
    uint ids[8];
    uint total=gNominal.select(gLF,guide,key.x,key.y,key.z,key.w,uint(band.x),uint(band.y),band.z,ids);
#if LF_NOMINAL_STREAMED
    LFNominalStream ranges=gNominal.streamRanges(gLF,guide,key.x,uint(band.x),uint(band.y),3.f*band.z);
#else
    LFNominalRanges ranges=gNominal.ranges(gLF,guide,key.x,uint(band.x),uint(band.y),3.f*band.z);
#endif
    uint stride=3u*gLF.params.frameDim.x, targetRow=key.x/stride, j0=gNominal.cameraID(key.x);
    uint failures=0u, count=0u, fill=0u;
    precise float h=3.f*guide.w;
    bool good=all(isfinite(guide)) && isfinite(h);
    if(good)
    for(int y=max(0,int(targetRow)-int(band.y));y<=min(int(gLF.params.frameDim.y)-1,int(targetRow)+int(band.y));++y)
    for(uint n=0;n<stride;++n)
    {
        uint id=uint(y)*stride+n,j=gNominal.cameraID(id);
        if(abs(int(j)-int(j0))>int(band.x)) continue;
        precise float shift=h*float(int(j)-int(j0));
        float residual=lfNominalResidual(n,guide.x,shift);
        bool eligible=isfinite(shift) && isfinite(residual) && abs(residual)<=3.f*band.z;
        uint firstView=uint(max(0,int(j0)-int(band.x)));
        uint k=(uint(y)-ranges.firstRow)*ranges.views+j-firstView;
#if LF_NOMINAL_STREAMED
        uint2 span=gNominal.streamSpan(gLF,uint(y),j,ranges.cuts[k%ranges.views]);
        uint first=span.x,length=span.y-span.x;
#else
        uint span=ranges.spans[k], first=uint(y)*stride+(span&65535u), length=span>>16;
#endif
        // Each list is sorted and uniquely partitioned (exhaustively host-checked).
        bool inSlice=length>0u && n>=gNominal.address(first) && n<=gNominal.address(first+length-1u);
        failures+=uint(eligible!=inSlice);
        if(eligible && id!=key.x) ++count;
    }
    for(uint k=0;k<8u;++k)
    {
        selectedIDs[8u*i+k]=ids[k];
        if(ids[k]==0xffffffffu) continue;
        ++fill;
        uint y=ids[k]/stride,n=ids[k]%stride,j=gNominal.cameraID(ids[k]);
        precise float shift=h*float(int(j)-int(j0));
        float residual=lfNominalResidual(n,guide.x,shift);
        failures+=uint(ids[k]>=gLF.targetCount() || ids[k]==key.x || !good ||
            abs(int(y)-int(targetRow))>int(band.y) || abs(int(j)-int(j0))>int(band.x) ||
            !isfinite(shift) || !isfinite(residual) || abs(residual)>3.f*band.z);
        if(k>0u) failures+=uint(ids[k-1u]>=ids[k]);
    }
    failures+=uint(fill!=min(key.w,count));
    // requested==0 is a fast exit that deliberately does not count the pool.
    failures+=uint(key.w>0u && total!=count);
    result[i]=uint4(failures,count,fill,total);
}

[numthreads(64,1,1)]
void selectOnly(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+65536u*tid.y;
    if(i>=gCount) return;
    uint4 key=keys[i]; float4 band=bands[i]; uint ids[8];
    uint count=gNominal.select(gLF,guides[i],key.x,key.y,key.z,key.w,uint(band.x),uint(band.y),band.z,ids);
    for(uint k=0;k<8u;++k) selectedIDs[8u*i+k]=ids[k];
    result[i]=uint4(0,count,0,0);
}

#if LF_NOMINAL_ROW_MASK_TILE
[numthreads(64,1,1)]
void rowCullOracle(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;if(i>=gCount)return;
    float4 band=bands[i];
    LFNominalStream s=gNominal.streamSetup(gLF,guides[i],keys[i].x,uint(band.x),uint(band.y),3.f*band.z);
    uint missed=0u,survivors=0u,nonempty=0u;
    if(s.groups>0u)
    for(uint block=s.firstRow/32u;block<=(s.firstRow+s.groups/s.views-1u)/32u;++block)
    {
        uint rowViews[32],highRows;
        gNominal.buildRowViewMasks(gLF,s,block,rowViews,highRows);
        for(uint y=max(s.firstRow,block*32u);y<min(s.firstRow+s.groups/s.views,block*32u+32u);++y)
        for(uint v=0u;v<s.views;++v)
        {
            bool survives=v<32u?((rowViews[y%32u]>>v)&1u)!=0u:((highRows>>(y%32u))&1u)!=0u;
            uint2 span=gNominal.streamSpan(gLF,y,s.firstView+v,s.cuts[v]);bool has=span.y>span.x;
            survivors+=uint(survives);nonempty+=uint(has);missed+=uint(has && !survives);
        }
    }
    result[i]=uint4(missed,s.groups,survivors,nonempty);
}
#endif

[numthreads(64,1,1)]
void profile(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+65536u*tid.y;
    if(i>=gWorkCount) return;
    uint target=i%gLF.targetCount();
    uint ids[16];
#if LF_DIRECT_EPI
    uint direct[8];
    gDirect.select(gLF,guides[target],target,27182819u,0u,direct);
    for(uint k=0;k<8u;++k) ids[k]=direct[k];
#else
    LFNeighborhood neighbors=gNeighbors;
    neighbors.selectionSeed=27182819u;
    neighbors.useEPIPrimaryGuide=true;
    SampleGenerator rng=SampleGenerator(uint2(target,0),27182819u);
    neighbors.select(target,rng,ids);
#endif
    for(uint k=0;k<8u;++k) selectedIDs[8u*i+k]=ids[k];
}

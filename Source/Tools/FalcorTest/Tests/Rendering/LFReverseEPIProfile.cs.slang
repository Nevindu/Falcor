// SPDX-License-Identifier: BSD-3-Clause
// Standalone selector experiment. Never used by the production renderer.
#define LF_EPI_COMPATIBILITY 0
#define LF_EPI_ZERO_FALLBACK 0
#define LF_EPI_STRATIFIED 0
#define LF_EPI_OCCUPIED_PERIODS 1
#ifndef LF_PROFILE_OUTPUT_LAYOUT
#define LF_PROFILE_OUTPUT_LAYOUT 0
#endif
import ReSTIRPathTracing.LightField;
import ReSTIRPathTracing.LFEPISelector;

LightField gLF;
LFEPISelector gEPI;
StructuredBuffer<float4> guides;
StructuredBuffer<uint4> queryKeys;
StructuredBuffer<uint> runWords;
StructuredBuffer<uint> rowRunOffsets;
RWStructuredBuffer<uint> selectedIDs;
#if REVERSE_DIAGNOSTICS
RWStructuredBuffer<uint4> diagnostics;
#endif
uint gQueries, gWorkCount;
float gSlope, gRaceFloor;
static const float gamma32 = 0.000003814712f;

struct Run
{
    uint first, last;
    float x, u, dx, du;
    uint3 mask;
};
Run loadRun(uint i)
{
    uint b = i * 9;
    Run r;
    r.first = runWords[b]; r.last = runWords[b+1];
    r.x = asfloat(runWords[b+2]); r.u = asfloat(runWords[b+3]);
    r.dx = asfloat(runWords[b+4]); r.du = asfloat(runWords[b+5]);
    r.mask = uint3(runWords[b+6], runWords[b+7], runWords[b+8]);
    return r;
}

bool clipAffine(inout float2 interval, float a, float b, float2 band)
{
    // Bound FP32 evaluation, root division and cancellation in this test port.
    float margin = gamma32 * (abs(b) + abs(a) * (abs(interval.x)+abs(interval.y)+1.f) + max(abs(band.x),abs(band.y)) + 1.f);
    band += float2(-margin,margin);
    float2 endpoints = b + a * interval;
    if (max(endpoints.x,endpoints.y) < band.x || min(endpoints.x,endpoints.y) > band.y) return false;
    if (min(endpoints.x,endpoints.y) >= band.x && max(endpoints.x,endpoints.y) <= band.y) return true;
    if (a == 0.f) return b >= band.x && b <= band.y;
    float2 roots = (band-b)/a;
    float2 bounds = float2(min(roots.x,roots.y),max(roots.x,roots.y));
    bounds += float2(-1.f,1.f) * gamma32 * (abs(bounds)+1.f);
    interval = float2(max(interval.x,bounds.x),min(interval.y,bounds.y));
    return interval.x <= interval.y;
}

uint firstRun(uint row, int stripe)
{
    uint lo=rowRunOffsets[row],hi=rowRunOffsets[row+1];
    while(lo<hi) { uint m=(lo+hi)/2; if(int(runWords[m*9+1])<stripe) lo=m+1; else hi=m; }
    return lo;
}
uint afterRun(uint row, int stripe)
{
    uint lo=rowRunOffsets[row],hi=rowRunOffsets[row+1];
    while(lo<hi) { uint m=(lo+hi)/2; if(int(runWords[m*9])<=stripe) lo=m+1; else hi=m; }
    return lo;
}

void reversePass(float4 guide, uint target, uint seed, uint3 mask, float2 views,
                 float radius, float previousR2, inout LFEPIRounds pools, inout uint4 work)
{
    float x0=gEPI.nativePanelXY(guide.xyz).x, y0=guide.y+.5f, h=guide.w;
    float width=float(gLF.params.frameDim.x), n=float(gLF.params.viewCount);
    float r2Limit=radius*radius, expandedR2=r2Limit*(1.f+gamma32);
    float scoreMargin=gamma32*(2.f*width+abs(h)*(n+abs(guide.z))+1.f);
    float xGuard=gamma32*(width+1.f);
    int center=int(floor(y0));
    for(int row=max(0,center-1);row<=min(int(gLF.params.frameDim.y)-1,center+1);++row)
    {
        float ey=(float(row)+.5f-y0)/gEPI.sigmaY;
        if(ey*ey>expandedR2) continue;
        float rx=gEPI.sigmaX*sqrt(max(0.f,expandedR2-ey*ey));
        float2 projected=x0+h*(views-guide.z);
        float xl=min(projected.x,projected.y)-rx-scoreMargin-xGuard;
        float xh=max(projected.x,projected.y)+rx+scoreMargin+xGuard;
        int kl=max(0,int(ceil(clamp(3.f*xl-.5f,-1.f,3.f*width))));
        int kh=min(int(3.f*width)-1,int(floor(clamp(3.f*xh-.5f,-1.f,3.f*width))));
        if(kl>kh) continue;
        uint first=firstRun(uint(row),kl),end=afterRun(uint(row),kh);
        precise float tilted=float(double(3u*uint(row))*double(gLF.params.tanTilt));
        for(uint index=first;index<end;++index)
        {
            ++work.x;
            Run run=loadRun(index);
            if(!any((run.mask&mask)!=0)) continue;
            float2 interval=float2(max(0,kl-int(run.first)),min(int(run.last-run.first),kh-int(run.first)));
            if(!clipAffine(interval,gSlope,run.u,views+float2(-run.du,run.du))) continue;
            float e=run.x-x0-h*(run.u-guide.z),a=1.f/3.f-h*gSlope;
            float expanded=rx+run.dx+abs(h)*run.du+scoreMargin;
            if(!clipAffine(interval,a,e,float2(-expanded,expanded))) continue;
            int begin=max(kl,int(run.first)+int(ceil(interval.x)));
            int last=min(kh,int(run.first)+int(floor(interval.y)));
            for(int stripe=begin;stripe<=last;++stripe)
            {
                ++work.y;
                uint id=uint(row)*(3u*gLF.params.frameDim.x)+uint(stripe);
                if(id==target) continue;
                float phase=gEPI.phaseAtStripe(gLF,uint(stripe),tilted);
                uint raw=min(uint(phase*n),gLF.params.viewCount-1u);
                if((mask[raw/32u]&(1u<<(raw%32u)))==0) continue;
                precise float scaled=float(double(n)*double(phase));
                precise float value=float(double(scaled)-double(.5f*n));
                float u=gLF.params.reverseViews!=0?-value:value;
                float score;
                if(!gEPI.scoreCoordinate(float3(stripe,row,u),guide.xyz,h,score)) continue;
                float r2=-2.f*score;
                // Disjoint exact-score shells make the singleton unique-offer
                // implementation safe across expansion and finishing passes.
                if(r2<=previousR2 || r2>r2Limit) continue;
                ++work.z;
                pools.offer(6,seed,target,id,id,score);
            }
        }
    }
    ++work.w;
}

LFEPIRounds reverseSelect(float4 guide,uint target,uint seed,uint own,out uint4 work)
{
    LFEPIRounds pools={}; work=0;
    uint3 mask=0; uint queried=0,minRaw=gLF.params.viewCount,maxRaw=0;
    for(uint distance=0;distance<=4 && queried<8;++distance)
    for(uint side=0;side<(distance==0?1u:2u) && queried<8;++side)
    {
        int view=int(own)+(side==0?-int(distance):int(distance));
        if(view<0 || view>=int(gLF.params.viewCount)) continue;
        uint raw=gLF.params.reverseViews!=0?gLF.params.viewCount-1u-uint(view):uint(view);
        mask[raw/32]|=1u<<(raw%32); minRaw=min(minRaw,raw); maxRaw=max(maxRaw,raw); ++queried;
    }
    float sign=gLF.params.reverseViews!=0?-1.f:1.f;
    float2 endpoints=sign*(float2(minRaw,maxRaw+1u)-.5f*float(gLF.params.viewCount));
    float2 views=float2(min(endpoints.x,endpoints.y),max(endpoints.x,endpoints.y));
    float x0=gEPI.nativePanelXY(guide.xyz).x;
    float bx=(float(gLF.params.frameDim.x)+abs(x0)+abs(guide.w)*(float(gLF.params.viewCount)+abs(guide.z)))/gEPI.sigmaX;
    float by=2.f/gEPI.sigmaY;
    float full=sqrt(bx*bx+by*by)*(1.f+gamma32)+1.f;
    if(gEPI.distanceCutoff>0.f) full=min(full,gEPI.distanceCutoff*(1.f+gamma32));
    float radius=min(2.f,full),previousR2=-1.f;
    bool complete=false;
    for(;;)
    {
        reversePass(guide,target,seed,mask,views,radius,previousR2,pools,work);
        previousR2=radius*radius;
        complete=true;
        [unroll] for(uint r=0;r<LF_EPI_ROUNDS;++r) complete=complete && pools.pools[r].count==6;
        if(complete || radius>=full) break;
        radius=min(2.f*radius,full);
    }
    if(complete)
    {
        float theta=pools.pools[0].keys[0];
        [unroll] for(uint r=1;r<LF_EPI_ROUNDS;++r) theta=max(theta,pools.pools[r].keys[0]);
        float safe=sqrt(max(0.f,2.f*(theta-gRaceFloor+gamma32*(abs(theta)+abs(gRaceFloor)+1.f))))*(1.f+gamma32);
        safe=min(safe,full);
        if(safe>radius) reversePass(guide,target,seed,mask,views,safe,previousR2,pools,work);
    }
    return pools;
}

LFEPIRounds currentSelect(float4 guide,uint target,uint seed,uint own,out uint4 work)
{
    LFEPIRounds pools={}; work=0; uint queried=0;
    // Same loops, lookup, scoring, hash and pools as LFNeighbors.buildEPIPools.
    for(uint distance=0;distance<=4 && queried<8;++distance)
    for(uint side=0;side<(distance==0?1u:2u) && queried<8;++side)
    {
        int view=int(own)+(side==0?-int(distance):int(distance));
        if(view<0 || view>=int(gLF.params.viewCount)) continue;
        uint raw=gLF.params.reverseViews!=0?gLF.params.viewCount-1u-uint(view):uint(view); ++queried;
        float2 prediction=gEPI.projectGuide(guide.xyz,guide.w,gEPI.representativeCameraView(gLF,raw));
        int center=int(floor(prediction.y));
        for(int row=max(0,center-1);row<=min(int(gLF.params.frameDim.y)-1,center+1);++row)
        {
            float2 views; uint2 hits=gEPI.bracket(gLF,3.f*prediction.x-.5f,uint(row),raw,views);
            ++work.x;
            for(uint sideHit=0;sideHit<2;++sideHit)
            {
                if(hits[sideHit]==kLFEPIInvalid) continue;
                ++work.y;
                uint id=uint(row)*(3u*gLF.params.frameDim.x)+hits[sideHit]; float score;
                if(id==target || !gEPI.scoreCoordinate(float3(hits[sideHit],uint(row),views[sideHit]),guide.xyz,guide.w,score)) continue;
                ++work.z; pools.offer(6,seed,target,id,id,score);
            }
        }
    }
    work.w=1;
    return pools;
}

[numthreads(64,1,1)]
void selectNeighbors(uint3 tid:SV_DispatchThreadID)
{
    uint index=tid.x; if(index>=gWorkCount) return;
    uint query=index%gQueries,repeat=index/gQueries;
    float4 guide=guides[query]; uint4 key=queryKeys[query];
    uint seed=key.y+0x85ebca6bu*repeat; uint4 work;
#if REVERSE_MODE
    LFEPIRounds pools=reverseSelect(guide,key.x,seed,key.z,work);
#else
    LFEPIRounds pools=currentSelect(guide,key.x,seed,key.z,work);
#endif
    [unroll] for(uint r=0;r<LF_EPI_ROUNDS;++r)
    {
        uint ids[kLFEPIWidth]; pools.pools[r].sortedIDs(ids);
        [unroll] for(uint k=0;k<6;++k)
        {
#if LF_PROFILE_OUTPUT_LAYOUT == 2
            // Production preselection stores each round in its own slab.
            selectedIDs[(r*gWorkCount+index)*6u+k]=ids[k];
#elif LF_PROFILE_OUTPUT_LAYOUT == 1
            selectedIDs[index*(LF_EPI_ROUNDS*6u)+r*6u+k]=ids[k];
#else
            selectedIDs[index*18u+r*6u+k]=ids[k];
#endif
        }
    }
#if LF_EPI_ROUNDS == 2 && LF_PROFILE_OUTPUT_LAYOUT == 0
    [unroll] for(uint k=12;k<18;++k) selectedIDs[index*18u+k]=kLFEPIInvalid;
#endif
#if REVERSE_DIAGNOSTICS
    diagnostics[index]=work;
#endif
}

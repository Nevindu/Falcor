// SPDX-License-Identifier: BSD-3-Clause
import LightField;

// Point/full-sampling nominal cameras only. Static CSR lists are populated from
// the GPU camera map; they contain every physical address exactly once.
static const uint kLFNominalInvalid = 0xffffffffu;
#if LF_ANGULAR_COORDINATED
// SplitMix64 finalizer. Both endpoints use the same 48-bit unordered edge
// key and frame/round salt, even when their EPI populations differ.
uint64_t lfAngularMix(uint64_t z)
{
    z = (z ^ (z >> 30)) * ((uint64_t(0xbf58476du) << 32) | 0x1ce4e5b9u);
    z = (z ^ (z >> 27)) * ((uint64_t(0x94d049bbu) << 32) | 0x133111ebu);
    return z ^ (z >> 31);
}
#endif
#ifndef LF_NOMINAL_SELECTION_CAPACITY
#define LF_NOMINAL_SELECTION_CAPACITY 8
#endif
static const uint kLFNominalCapacity = LF_NOMINAL_SELECTION_CAPACITY;
struct LFNominalRanges
{
    uint spans[27]; // low16: row-local table offset; high16: raw population
    uint total, selfRank, firstRow, views, groups;
};
#if LF_NOMINAL_STREAMED
struct LFNominalStream
{
    uint cuts[33]; // Two packed uint16 column cuts per view; no per-row span array.
    uint total, selfRank, firstRow, firstView, views, groups;
};
#endif
uint lfNominalHash(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
uint lfNominalBelow(inout uint state, uint bound)
{
    uint threshold = (0u - bound) % bound;
    for (;;)
    {
        state += 0x9e3779b9u;
        uint64_t product = uint64_t(lfNominalHash(state)) * uint64_t(bound);
        if (uint(product) >= threshold) return uint(product >> 32);
    }
}
float lfNominalResidual(uint n, float guideN, float shift)
{
    precise float dx = float(n) - guideN;
    precise float residual = dx - shift;
    return residual;
}
bool lfNominalBefore(uint n, float guideN, float shift, float radius, bool upper)
{
    float r=lfNominalResidual(n,guideN,shift);
    return upper ? r<=radius : r < -radius;
}
bool lfNominalCertifyCut(uint c,uint stride,float guideN,float shift,float radius,bool upper)
{
    return (c==0u || lfNominalBefore(c-1u,guideN,shift,radius,upper)) &&
        (c==stride || !lfNominalBefore(c,guideN,shift,radius,upper));
}
// Exact scalar-column cut. Normal endpoints need at most a one-column correction;
// extreme cancellation falls back to this same monotone predicate, never truncation.
uint lfNominalCut(uint stride,float guideN,float shift,float radius,bool upper)
{
    precise float center=guideN+shift;
    precise float endpoint=upper ? center+radius : center-radius;
    float estimate=upper ? floor(endpoint)+1.f : ceil(endpoint);
    uint c=0u;
    if(!isnan(estimate))
    {
        c=estimate<=0.f ? 0u : estimate>=float(stride) ? stride : uint(estimate);
        if(lfNominalCertifyCut(c,stride,guideN,shift,radius,upper)) return c;
        if(c<stride && lfNominalBefore(c,guideN,shift,radius,upper)) ++c;
        else if(c>0u) --c;
        if(lfNominalCertifyCut(c,stride,guideN,shift,radius,upper)) return c;
    }
    uint lo=0u,hi=stride;
    while(lo<hi)
    {
        uint mid=lo+(hi-lo)/2u;
        if(lfNominalBefore(mid,guideN,shift,radius,upper)) lo=mid+1u; else hi=mid;
    }
    return lo;
}
struct LFEPINominal
{
#if LF_NOMINAL_REPRESENTATIVES || LF_NOMINAL_PROJECTED_CELLS
#include "LFEPICells.slangh"
#endif
    StructuredBuffer<uint> rowOffsets;
    StructuredBuffer<uint> packedAddresses; // two uint16 stripe addresses/word
    StructuredBuffer<uint> packedViews;     // four uint8 post-reversal cameras/word
#if LF_NOMINAL_ROW_MASK_TILE
    StructuredBuffer<uint> rowMasks; // [32-row block][4/8-column tile][nominal camera]
#endif
#if LF_NOMINAL_RANK_TILES
    StructuredBuffer<uint> rankTiles; // [row][128-column tile][nominal camera]
    uint rankWord(uint word,uint r)
    {
        return (word&255u)+uint(((word>>8)&255u)<r)+uint(((word>>16)&255u)<r)+uint((word>>24)<r);
    }
    uint rankBefore(uint row,uint view,uint cut,uint stride,uint views)
    {
        if(cut==0u) return 0u;
        uint group=row*views+view;
        if(cut==stride) return rowOffsets[group+1u]-rowOffsets[group];
        return rankWord(rankTiles[(row*((stride+127u)>>7)+(cut>>7))*views+view],cut&127u);
    }
    uint2 rankPair(uint row,uint view,uint a,uint b,uint stride,uint views)
    {
        if(a>0u && b<stride && (a>>7)==(b>>7))
        {
            uint word=rankTiles[(row*((stride+127u)>>7)+(a>>7))*views+view];
            return uint2(rankWord(word,a&127u),rankWord(word,b&127u));
        }
        return uint2(rankBefore(row,view,a,stride,views),rankBefore(row,view,b,stride,views));
    }
#endif
    uint cameraID(uint id) { return (packedViews[id >> 2] >> (8u * (id & 3u))) & 255u; }
    uint address(uint index) { return (packedAddresses[index >> 1] >> (16u * (index & 1u))) & 65535u; }
    uint bound(uint first, uint past, float guideN, float shift, float radius, bool upper)
    {
        while (first < past)
        {
            uint mid = first + (past - first) / 2u;
            float residual = lfNominalResidual(address(mid), guideN, shift);
            bool before = upper ? residual <= radius : residual < -radius;
            if (before) first = mid + 1u; else past = mid;
        }
        return first;
    }
#if LF_NOMINAL_SHARED_SEARCH
    // Validation/profile control for the earlier private shared-prefix experiment.
    uint2 rangeBounds(uint first,uint past,float guideN,float shift,float radius)
    {
        while(first<past)
        {
            uint mid=first+(past-first)/2u;
            float residual=lfNominalResidual(address(mid),guideN,shift);
            if(residual < -radius) first=mid+1u;
            else if(residual>radius) past=mid;
            else return uint2(bound(first,mid,guideN,shift,radius,false),bound(mid+1u,past,guideN,shift,radius,true));
        }
        return uint2(first,first);
    }
#endif
    LFNominalRanges ranges(LightField lf, float4 guide, uint target, uint viewRadius, uint rowRadius, float radius, uint stratum = 0u)
    {
        LFNominalRanges r = {};
        r.selfRank = kLFNominalInvalid;
        precise float h = 3.f * guide.w;
        if (!all(isfinite(guide)) || !isfinite(h)) return r;
        uint stride = 3u * lf.params.frameDim.x, row = target / stride, n = target % stride;
        uint j0 = cameraID(target);
        uint firstView = uint(max(0, int(j0) - int(viewRadius)));
        uint lastView = min(lf.params.viewCount - 1u, j0 + viewRadius);
        r.firstRow = uint(max(0, int(row) - int(rowRadius)));
        uint lastRow = min(lf.params.frameDim.y - 1u, row + rowRadius);
        r.views = lastView - firstView + 1u;
        r.groups = (lastRow - r.firstRow + 1u) * r.views;
        // Host validates the specialization. Do not silently truncate support.
#if LF_NOMINAL_RANK_TILES
        uint cuts[9]; // two uint16 column cuts, reused across all rows
#else
        float shifts[9];
#endif
        for (uint j = 0; j < r.views; ++j)
        {
            precise float shift = h * float(int(firstView + j) - int(j0));
#if LF_NOMINAL_RANK_TILES
            cuts[j]=isfinite(shift) ? lfNominalCut(stride,guide.x,shift,radius,false) |
                (lfNominalCut(stride,guide.x,shift,radius,true)<<16) : 0u;
#else
            shifts[j] = shift;
#endif
        }
        for (uint k = 0; k < r.groups; ++k)
        {
            uint y = r.firstRow + k / r.views, j = firstView + k % r.views;
            r.spans[k] = 0u;
            // Optional, disjoint geometry-only strata: adjacent cameras and
            // the rest of the original band (including the target camera).
            bool adjacent = abs(int(j) - int(j0)) == 1;
            if ((stratum == 1u && !adjacent) || (stratum == 2u && adjacent)) continue;
#if LF_NOMINAL_RANK_TILES
            uint cut=cuts[k%r.views],a=cut&65535u,b=cut>>16;
            if(a==b) continue;
            uint group=y*lf.params.viewCount+j;
            uint2 ranks=rankPair(y,j,a,b,stride,lf.params.viewCount);
            uint first=rowOffsets[group]+ranks.x,past=rowOffsets[group]+ranks.y;
#else
            float shift = shifts[k % r.views];
            if (!isfinite(shift)) continue;
            uint group = y * lf.params.viewCount + j;
#if LF_NOMINAL_SHARED_SEARCH
            uint2 endpoints=rangeBounds(rowOffsets[group],rowOffsets[group+1u],guide.x,shift,radius);
            uint first=endpoints.x,past=endpoints.y;
#else
            uint first = bound(rowOffsets[group], rowOffsets[group + 1u], guide.x, shift, radius, false);
            uint past = bound(first, rowOffsets[group + 1u], guide.x, shift, radius, true);
#endif
#endif
            r.spans[k] = (first - y * stride) | ((past - first) << 16);
            if (y == row && j == j0)
            {
#if LF_NOMINAL_RANK_TILES
                if(n>=a && n<b) r.selfRank=r.total+rankBefore(y,j,n,stride,lf.params.viewCount)-ranks.x;
#else
                uint lo = first, hi = past;
                while (lo < hi) { uint mid = lo + (hi-lo)/2u; if (address(mid) < n) lo=mid+1u; else hi=mid; }
                if (lo < past && address(lo) == n) r.selfRank = r.total + lo - first;
#endif
            }
            r.total += past - first;
        }
        if (r.selfRank != kLFNominalInvalid) --r.total;
        return r;
    }
#if LF_NOMINAL_STREAMED
    // Return the exact absolute CSR slice for one row/view group. Called in
    // count order and again during rank decoding; individual members are not scanned.
    uint2 streamSpan(LightField lf, uint y, uint j, uint cut)
    {
        uint a=cut&65535u,b=cut>>16;
        if(a==b) return uint2(0u);
        uint stride=3u*lf.params.frameDim.x;
        uint2 rank=rankPair(y,j,a,b,stride,lf.params.viewCount);
        return rowOffsets[y*lf.params.viewCount+j]+rank;
    }
#if LF_NOMINAL_ROW_MASK_TILE
    // A zero bit proves that the exact column slice is empty. Set bits may be
    // conservative positives from the two partially covered horizontal tiles.
    uint occupiedRows(LightField lf,uint block,uint view,uint cut,uint allowed)
    {
        uint a=cut&65535u,b=cut>>16;
        if(a==b)return 0u; // Do not underflow b-1.
        uint first=a/LF_NOMINAL_ROW_MASK_TILE,last=(b-1u)/LF_NOMINAL_ROW_MASK_TILE;
        // Broad slices/short row ranges are cheaper to query directly.
        if(last-first+1u>=countbits(allowed))return allowed;
        uint columns=(3u*lf.params.frameDim.x+LF_NOMINAL_ROW_MASK_TILE-1u)/LF_NOMINAL_ROW_MASK_TILE;
        uint rows=0u;
        for(uint t=first;t<=last;++t)
            rows|=rowMasks[(block*columns+t)*lf.params.viewCount+view];
        return rows&allowed;
    }
    // Transpose one block's occupancy into row-major view bitsets. Only 32
    // words are kept, not up to 1,353 spans or masks for every row block.
    // This ordering retains the old rank-to-address bijection and exact RNG IDs.
    uint buildRowViewMasks(LightField lf,LFNominalStream s,uint block,out uint rowViews[32],out uint highViewRows)
    {
        for(uint r=0u;r<32u;++r)rowViews[r]=0u;
        highViewRows=0u;
        uint lo=max(s.firstRow,block*32u)-block*32u;
        uint hi=min(s.firstRow+s.groups/s.views,block*32u+32u)-block*32u;
        uint allowed=(0xffffffffu<<lo)&(0xffffffffu>>(32u-hi));
        uint activeRows=0u;
        for(uint v=0u;v<s.views;++v)
        {
            uint rows=occupiedRows(lf,block,s.firstView+v,s.cuts[v],allowed);
            activeRows|=rows;
            if(v==32u){highViewRows=rows;continue;}
            while(rows!=0u)
            {uint r=firstbitlow(rows);rows&=rows-1u;rowViews[r]|=1u<<v;}
        }
        return activeRows;
    }
#endif
    LFNominalStream streamSetup(LightField lf,float4 guide,uint target,uint viewRadius,uint rowRadius,float radius)
    {
        LFNominalStream s={};s.selfRank=kLFNominalInvalid;
        precise float h=3.f*guide.w;
        if(!all(isfinite(guide)) || !isfinite(h)) return s;
        uint stride=3u*lf.params.frameDim.x,row=target/stride,n=target%stride,j0=cameraID(target);
        s.firstView=uint(max(0,int(j0)-int(viewRadius)));
        uint lastView=min(lf.params.viewCount-1u,j0+viewRadius);
        s.firstRow=uint(max(0,int(row)-int(rowRadius)));
        uint lastRow=min(lf.params.frameDim.y-1u,row+rowRadius);
        s.views=lastView-s.firstView+1u;s.groups=(lastRow-s.firstRow+1u)*s.views;
        // The host enforces V<=16 and Ry<=20; the small specialization stays unchanged.
        for(uint j=0u;j<s.views;++j)
        {
            precise float shift=h*float(int(s.firstView+j)-int(j0));
            s.cuts[j]=isfinite(shift) ? lfNominalCut(stride,guide.x,shift,radius,false) |
                (lfNominalCut(stride,guide.x,shift,radius,true)<<16) : 0u;
        }
        return s;
    }
    LFNominalStream streamRanges(LightField lf,float4 guide,uint target,uint viewRadius,uint rowRadius,float radius)
    {
        LFNominalStream s=streamSetup(lf,guide,target,viewRadius,rowRadius,radius);
        if(s.groups==0u)return s;
        uint stride=3u*lf.params.frameDim.x,row=target/stride,n=target%stride,j0=cameraID(target);
#if LF_NOMINAL_ROW_MASK_TILE
        uint lastBlock=(s.firstRow+s.groups/s.views-1u)/32u;
        for(uint block=s.firstRow/32u;block<=lastBlock;++block)
        {
            uint rowViews[32],highRows;
            uint rows=buildRowViewMasks(lf,s,block,rowViews,highRows);
            while(rows!=0u)
            {
                uint localRow=firstbitlow(rows);rows&=rows-1u;
                uint y=block*32u+localRow,low=rowViews[localRow],high=(highRows>>localRow)&1u;
                while(low!=0u || high!=0u)
                {
                    uint v=low!=0u?firstbitlow(low):32u;
                    if(low!=0u)low&=low-1u;else high=0u;
                    uint j=s.firstView+v,cut=s.cuts[v],a=cut&65535u,b=cut>>16;
                    uint2 rank=rankPair(y,j,a,b,stride,lf.params.viewCount);
                    if(y==row && j==j0 && n>=a && n<b)
                        s.selfRank=s.total+rankBefore(y,j,n,stride,lf.params.viewCount)-rank.x;
                    s.total+=rank.y-rank.x;
                }
            }
        }
#else
        for(uint k=0u;k<s.groups;++k)
        {
            uint y=s.firstRow+k/s.views,j=s.firstView+k%s.views;
            uint2 span=streamSpan(lf,y,j,s.cuts[k%s.views]);
            if(y==row && j==j0)
            {
                uint cut=s.cuts[k%s.views];
                if(n>=(cut&65535u) && n<(cut>>16))
                    s.selfRank=s.total+rowOffsets[y*lf.params.viewCount+j]+
                        rankBefore(y,j,n,stride,lf.params.viewCount)-span.x;
            }
            s.total+=span.y-span.x;
        }
#endif
        if(s.selfRank!=kLFNominalInvalid)--s.total;
        return s;
    }
    uint selectStreamed(LightField lf,float4 guide,uint target,uint seed,uint round,
        uint requested,uint viewRadius,uint rowRadius,float residualPixels,out uint selected[kLFNominalCapacity])
    {
        for(uint i=0u;i<kLFNominalCapacity;++i)selected[i]=kLFNominalInvalid;
        if(requested==0u)return 0u;
        precise float radius=3.f*residualPixels;
        LFNominalStream s=streamRanges(lf,guide,target,viewRadius,rowRadius,radius);
        uint take=min(requested,s.total),ranks[kLFNominalCapacity];
        uint rng=lfNominalHash(seed ^ lfNominalHash(target ^ 0x4e4f4d49u) ^ lfNominalHash(round ^ 0x524f554eu));
        for(uint i=0u;i<take;++i)
        {
            uint end=s.total-take+i,draw=s.total<=requested?i:lfNominalBelow(rng,end+1u);
            for(uint j=0u;j<i;++j)if(ranks[j]==draw){draw=end;break;}
            ranks[i]=draw;
        }
        for(uint i=1u;i<take;++i){uint v=ranks[i],j=i;while(j>0u&&ranks[j-1u]>v){ranks[j]=ranks[j-1u];--j;}ranks[j]=v;}
        for(uint i=0u;i<take;++i)if(s.selfRank!=kLFNominalInvalid&&ranks[i]>=s.selfRank)++ranks[i];
        uint next=0u,preceding=0u,stride=3u*lf.params.frameDim.x;
#if LF_NOMINAL_ROW_MASK_TILE
        if(take>0u)
        for(uint block=s.firstRow/32u;block<=(s.firstRow+s.groups/s.views-1u)/32u && next<take;++block)
        {
            uint rowViews[32],highRows;
            uint rows=buildRowViewMasks(lf,s,block,rowViews,highRows);
            while(rows!=0u && next<take)
            {
                uint localRow=firstbitlow(rows);rows&=rows-1u;
                uint row=block*32u+localRow,low=rowViews[localRow],high=(highRows>>localRow)&1u;
                while((low!=0u || high!=0u) && next<take)
                {
                    uint v=low!=0u?firstbitlow(low):32u;
                    if(low!=0u)low&=low-1u;else high=0u;
                    uint2 span=streamSpan(lf,row,s.firstView+v,s.cuts[v]);uint count=span.y-span.x;
                    while(next<take && ranks[next]<preceding+count)
                    {selected[next]=row*stride+address(span.x+ranks[next]-preceding);++next;}
                    preceding+=count;
                }
            }
        }
#else
        for(uint k=0u;k<s.groups && next<take;++k)
        {
            uint row=s.firstRow+k/s.views,j=s.firstView+k%s.views;
            uint2 span=streamSpan(lf,row,j,s.cuts[k%s.views]);uint count=span.y-span.x;
            while(next<take && ranks[next]<preceding+count)
            {selected[next]=row*stride+address(span.x+ranks[next]-preceding);++next;}
            preceding+=count;
        }
#endif
        for(uint i=1u;i<take;++i){uint v=selected[i],j=i;while(j>0u&&selected[j-1u]>v){selected[j]=selected[j-1u];--j;}selected[j]=v;}
        return s.total;
    }
#endif
    uint selectStratum(LightField lf, float4 guide, uint target, uint seed, uint round,
        uint requested, uint viewRadius, uint rowRadius, float residualPixels, uint stratum, out uint selected[kLFNominalCapacity])
    {
        for (uint i = 0u; i < kLFNominalCapacity; ++i) selected[i] = kLFNominalInvalid;
        LFNominalRanges r = ranges(lf, guide, target, viewRadius, rowRadius, 3.f * residualPixels, stratum);
        uint take = min(requested, r.total), ranks[kLFNominalCapacity];
        uint rng = lfNominalHash(seed ^ lfNominalHash(target ^ 0x4e4f4d49u) ^
            lfNominalHash(round ^ 0x524f554eu) ^ lfNominalHash(stratum ^ 0x53545241u));
        for (uint i = 0u; i < take; ++i)
        {
            uint end = r.total - take + i;
            uint draw = r.total <= requested ? i : lfNominalBelow(rng, end + 1u);
            for (uint j = 0u; j < i; ++j) if (ranks[j] == draw) { draw = end; break; }
            ranks[i] = draw;
        }
        for (uint i = 1u; i < take; ++i)
        { uint v = ranks[i], j = i; while (j > 0u && ranks[j-1u] > v) { ranks[j] = ranks[j-1u]; --j; } ranks[j] = v; }
        for (uint i = 0u; i < take; ++i) if (r.selfRank != kLFNominalInvalid && ranks[i] >= r.selfRank) ++ranks[i];
        uint next = 0u, preceding = 0u, stride = 3u * lf.params.frameDim.x;
        for (uint k = 0u; k < r.groups && next < take; ++k)
        {
            uint count = r.spans[k] >> 16, row = r.firstRow + k / r.views;
            uint first = row * stride + (r.spans[k] & 65535u);
            while (next < take && ranks[next] < preceding + count)
            { selected[next] = row * stride + address(first + ranks[next] - preceding); ++next; }
            preceding += count;
        }
        return r.total;
    }
#if LF_NOMINAL_SELECTION_CAPACITY == 32
    // Fixed-index bitonic network. Invalid padding sorts to the end, preserving
    // exactly the former ascending rank/address order, including underfill.
    void sort32(inout uint items[32])
    {
        [unroll] for(uint size=2u;size<=32u;size*=2u)
            [unroll] for(uint stride=size/2u;stride>0u;stride/=2u)
                [unroll] for(uint i=0u;i<32u;++i)
                {
                    uint j=i^stride;
                    if(j>i)
                    {
                        uint lo=min(items[i],items[j]),hi=max(items[i],items[j]);
                        bool up=(i&size)==0u;
                        items[i]=up?lo:hi;items[j]=up?hi:lo;
                    }
                }
    }
#endif
#if LF_ANGULAR_FUSED_SELECT
    static void sortPairA6(inout uint a, inout uint b)
    {
        uint lo=min(a,b), hi=max(a,b);
        a=lo; b=hi;
    }

    static bool priorityLess(uint2 a, uint2 b)
    {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    }

    // A6 consumes each exact rank interval immediately. Skip self directly
    // instead of constructing a self rank and a 27-entry span table.
    uint selectFusedA6(LightField lf, float4 guide, uint target, uint seed, uint round,
        uint viewRadius, uint rowRadius, float residualPixels, out uint selected[kLFNominalCapacity])
    {
        [unroll] for (uint i=0; i<kLFNominalCapacity; ++i) selected[i]=kLFNominalInvalid;
        precise float h = 3.f * guide.w;
        precise float radius = 3.f * residualPixels;
        if (!all(isfinite(guide)) || !isfinite(h)) return 0u;
        uint stride = 3u * lf.params.frameDim.x, row = target / stride, j0 = cameraID(target);
        uint firstRow = uint(max(0, int(row)-int(rowRadius)));
        uint lastRow = min(lf.params.frameDim.y-1u, row+rowRadius);
        uint firstView = uint(max(0, int(j0)-int(viewRadius)));
        uint lastView = min(lf.params.viewCount-1u, j0+viewRadius);
        uint frameSeed = seed - 0x9e3779b9u * round;
        uint64_t salt = lfAngularMix((uint64_t(frameSeed) << 32) | round);
        uint2 keys[6], worst = uint2(0u);
        uint replaceSlot = 0, total = 0;
        [unroll] for (uint i=0; i<6; ++i) keys[i]=uint2(0u);
        for (uint j=firstView; j<=lastView; ++j)
        {
            precise float shift = h * float(int(j)-int(j0));
            if (!isfinite(shift)) continue;
            uint a=lfNominalCut(stride,guide.x,shift,radius,false);
            uint b=lfNominalCut(stride,guide.x,shift,radius,true);
            if (a==b) continue;
            for (uint y=firstRow; y<=lastRow; ++y)
            {
                uint2 ranks=rankPair(y,j,a,b,stride,lf.params.viewCount);
                uint start=rowOffsets[y*lf.params.viewCount+j];
                for (uint n=ranks.x; n<ranks.y; ++n)
                {
                    uint donor=y*stride+address(start+n);
                    if (donor==target) continue;
                    uint64_t edge=(uint64_t(min(target,donor)) << 24) | max(target,donor);
                    uint64_t score=lfAngularMix(edge ^ salt);
                    uint2 key=uint2(uint(score >> 32),uint(score));
                    uint index=total++;
                    if (index>=6 && !priorityLess(key,worst)) continue;
                    uint dest=index<6 ? index : replaceSlot;
                    [unroll] for (uint k=0; k<6; ++k)
                    {
                        if (dest==k) { keys[k]=key; selected[k]=donor; }
                    }
                    if (index<5) continue;
                    worst=keys[0]; replaceSlot=0;
                    [unroll] for (uint k=1; k<6; ++k)
                    {
                        if (priorityLess(worst,keys[k])) { worst=keys[k]; replaceSlot=k; }
                    }
                }
            }
        }
        // Restore physical order before gating. Missing entries sort last.
        sortPairA6(selected[0],selected[5]);
        sortPairA6(selected[1],selected[3]);
        sortPairA6(selected[2],selected[4]);
        sortPairA6(selected[1],selected[2]);
        sortPairA6(selected[3],selected[4]);
        sortPairA6(selected[0],selected[3]);
        sortPairA6(selected[2],selected[5]);
        sortPairA6(selected[0],selected[1]);
        sortPairA6(selected[2],selected[3]);
        sortPairA6(selected[4],selected[5]);
        sortPairA6(selected[1],selected[2]);
        sortPairA6(selected[3],selected[4]);
        return total;
    }
#endif
    uint select(LightField lf, float4 guide, uint target, uint seed, uint round,
        uint requested, uint viewRadius, uint rowRadius, float residualPixels, out uint selected[kLFNominalCapacity])
    {
#if LF_ANGULAR_FUSED_SELECT
        return selectFusedA6(lf,guide,target,seed,round,viewRadius,rowRadius,residualPixels,selected);
#elif LF_NOMINAL_PROJECTED_CELLS
        return selectProjectedCells(lf,guide,target,seed,round,requested,selected);
#elif LF_NOMINAL_REPRESENTATIVES
        return selectCells(lf,guide,target,seed,round,requested,viewRadius,rowRadius,residualPixels,selected);
#elif LF_NOMINAL_STREAMED
        return selectStreamed(lf,guide,target,seed,round,requested,viewRadius,rowRadius,residualPixels,selected);
#else
        for (uint i=0u;i<kLFNominalCapacity;++i) selected[i]=kLFNominalInvalid;
        if (requested == 0u) return 0u;
        precise float radius = 3.f * residualPixels;
        LFNominalRanges r = ranges(lf,guide,target,viewRadius,rowRadius,radius);
        uint take=min(requested,r.total);
#if LF_ANGULAR_COORDINATED
        // Undo the per-round offset applied by bindLightFieldReuse. Match
        // the offline experiment's seed, support, and pre-gate top six.
        uint frameSeed = seed - 0x9e3779b9u * round;
        uint64_t salt = lfAngularMix((uint64_t(frameSeed) << 32) | round);
        uint64_t best[6];
        [unroll] for (uint i = 0; i < 6; ++i) best[i] = ~uint64_t(0);
        uint stride = 3u * lf.params.frameDim.x;
        for (uint k = 0; k < r.groups; ++k)
        {
            uint rowBase = (r.firstRow + k / r.views) * stride;
            uint first = rowBase + (r.spans[k] & 65535u);
            for (uint n = 0; n < (r.spans[k] >> 16); ++n)
            {
                uint donor = rowBase + address(first + n);
                if (donor == target) continue;
                uint64_t edge = (uint64_t(min(target, donor)) << 24) | max(target, donor);
                uint64_t score = lfAngularMix(edge ^ salt);
                if (score > best[5]) continue;
                [unroll] for (uint i = 0; i < 6; ++i)
                {
                    bool insert = score <= best[i];
                    uint old = selected[i];
                    uint64_t oldScore = best[i];
                    selected[i] = insert ? donor : old;
                    best[i] = insert ? score : oldScore;
                    donor = insert ? old : donor;
                    score = insert ? oldScore : score;
                }
            }
        }
#else
        uint ranks[kLFNominalCapacity];
        uint rng=lfNominalHash(seed ^ lfNominalHash(target ^ 0x4e4f4d49u) ^ lfNominalHash(round ^ 0x524f554eu));
#if LF_NOMINAL_SELECTION_CAPACITY == 32
        [unroll] for (uint i=0u;i<32u;++i) ranks[i]=kLFNominalInvalid;
        [unroll] for (uint i=0u;i<32u;++i)
        {
            if(i>=take)break;
            uint end=r.total-take+i;
            uint draw=r.total<=requested ? i : lfNominalBelow(rng,end+1u);
            [unroll] for (uint j=0u;j<i;++j) if (ranks[j]==draw) { draw=end; break; }
            ranks[i]=draw;
        }
#else
        for (uint i=0u;i<take;++i)
        {
            uint end=r.total-take+i;
            uint draw=r.total<=requested ? i : lfNominalBelow(rng,end+1u);
            for (uint j=0u;j<i;++j) if (ranks[j]==draw) { draw=end; break; }
            ranks[i]=draw;
        }
#endif
        // Sort ranks, lift past self, and decode ALL ranks in a single span walk.
#if LF_NOMINAL_SELECTION_CAPACITY == 32
        sort32(ranks);
#else
        for(uint i=1u;i<take;++i) { uint v=ranks[i],j=i; while(j>0u && ranks[j-1u]>v) {ranks[j]=ranks[j-1u];--j;} ranks[j]=v; }
#endif
        for(uint i=0u;i<take;++i) if(r.selfRank!=kLFNominalInvalid && ranks[i]>=r.selfRank) ++ranks[i];
        uint next=0u, preceding=0u, stride=3u*lf.params.frameDim.x;
        for(uint k=0u;k<r.groups && next<take;++k)
        {
            uint count=r.spans[k]>>16, row=r.firstRow+k/r.views;
            uint first=row*stride+(r.spans[k]&65535u);
            while(next<take && ranks[next]<preceding+count)
            { selected[next]=row*stride+address(first+ranks[next]-preceding); ++next; }
            preceding+=count;
        }
#endif
        // Neither priority order nor row/view rank order is physical-address order.
#if LF_NOMINAL_SELECTION_CAPACITY == 32
        sort32(selected);
#else
        for(uint i=1u;i<take;++i) { uint v=selected[i],j=i; while(j>0u && selected[j-1u]>v) {selected[j]=selected[j-1u];--j;} selected[j]=v; }
#endif
        return r.total;
#endif
    }
};

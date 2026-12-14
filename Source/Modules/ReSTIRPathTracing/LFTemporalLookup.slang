// SPDX-License-Identifier: BSD-3-Clause
// Point history address generation; arithmetic modes use Continuous native Go,
// while ReducedLattice uses DiscreteNominal cameras. Calibration only:
// never reads historical samples or uses radiance to choose a proposal.
import LightField;

#ifndef LF_TEMPORAL_FAST_SCORE
#define LF_TEMPORAL_FAST_SCORE 0
#endif

#ifndef LF_TEMPORAL_VIEW_CACHE
#define LF_TEMPORAL_VIEW_CACHE 0
#endif
#if LF_TEMPORAL_VIEW_CACHE
StructuredBuffer<float> gLFTemporalViews;
#endif

// Preserve the calibration's explicit rounding stages, but reuse a uniform
// reciprocal for the small double-precision quotient correction. Coordinates
// are already known; avoid converting them to an ID and decoding that ID again.
float3 lfTemporalFastCenter(LightField lf, uint2 p, uint channel, double inversePitch)
{
    precise float physicalX = float(3 * p.x + channel);
    precise float tiltedY = float(double(3 * p.y) * double(lf.params.tanTilt));
    precise float sum = float(double(physicalX) + double(tiltedY));
    precise float numerator = float(double(sum) - double(lf.params.offset));
#if FALCOR_D3D12
    precise float approximate = numerator / lf.params.lineCount;
    precise double residual = double(numerator) - double(approximate) * double(lf.params.lineCount);
    precise double quotient = double(approximate) + residual * inversePitch;
    precise float raw = float(quotient);
#else
    precise float raw = float(double(numerator) / double(lf.params.lineCount));
#endif
    precise float phase = raw - floor(raw);
    return float3(physicalX, p.y, lf.cameraViewFromPhase(phase));
}

struct LFTemporalWindow
{
    int2 lo, hi;
    bool valid() { return all(lo <= hi); }
};

LFTemporalWindow lfTemporalWindow(LightField lf, uint channel, float3 q)
{
    float2 p = float2((q.x-float(channel))/3.f, q.y);
    float2 e = float2(max(4.f,2.f*lf.params.lineCount/3.f),8.f);
    LFTemporalWindow w;
    w.lo = max(int2(ceil(p-e)),0);
    w.hi = min(int2(floor(p+e)),int2(lf.params.frameDim)-1);
    return w;
}

float lfTemporalScore(LightField lf, float3 delta, uint metric, float2 sigma)
{
    // SpatialAngular uses logical-pixel x; SSATSpatialAngular uses encoded-stripe
    // x and row y with the same scale, matching SSAT's RGB manifold tap distance.
    precise float3 z = metric == 0 ? lf.standardOffset(delta) : delta/float3((metric == 1 ? 3.f : 1.f)*sigma.x,sigma.x,sigma.y);
    return dot(z,z);
}

void lfTemporalConsider(LightField lf, LFTemporalWindow w, uint channel, float3 q,
    int2 p, uint metric, float2 sigma, inout uint best, inout float score, inout uint checks, double inversePitch = 0.0)
{
    if (any(p<w.lo) || any(p>w.hi)) return;
    ++checks;
    uint id=lf.targetID(uint2(p),channel);
#if LF_TEMPORAL_VIEW_CACHE
    // Only compiled for Point interlaced arithmetic lookup. The table stores
    // the old scoring helper's exact FP32 result, not a quantized view index.
    float3 center = float3(3 * p.x + int(channel), p.y, gLFTemporalViews[id]);
#elif LF_TEMPORAL_FAST_SCORE
    float3 center = inversePitch > 0.0 ? lfTemporalFastCenter(lf,uint2(p),channel,inversePitch) : lf.center(id);
#else
    float3 center = lf.center(id);
#endif
    float d=lfTemporalScore(lf,center-q,metric,sigma);
    if (d<score || (d==score && id<best)) { best=id; score=d; }
}

bool lfTemporalCardinal(LightField lf,uint channel,float3 q,out uint id)
{
    int2 p=int2(round(float2((q.x-float(channel))/3.f,q.y)));
    id=0xffffffffu;
    if(any(p<0)||any(p>=int2(lf.params.frameDim)))return false;
    id=lf.targetID(uint2(p),channel);
    // Interlaced centers have integer physical-stripe/row coordinates. A
    // mismatching position cannot be cardinal, regardless of calibrated view.
    // Keep the ID assignment above and the authoritative view comparison below.
    [branch] if (lf.params.representation == 1 && any(float2(3*p.x+int(channel),p.y) != q.xy)) return false;
    return all(lf.center(id)==q);
}

uint lfTemporalExhaustiveLookup(LightField lf,uint channel,float3 q,uint metric,float2 sigma,
    out float score,out uint checks)
{
    score=3.402823466e38f;checks=0;
    uint id;
    if(lfTemporalCardinal(lf,channel,q,id)){score=0;checks=1;return id;}
    uint best=0xffffffffu;
    LFTemporalWindow w=lfTemporalWindow(lf,channel,q);
    if(!w.valid())return best;
    for(int y=w.lo.y;y<=w.hi.y;++y)for(int x=w.lo.x;x<=w.hi.x;++x)
        lfTemporalConsider(lf,w,channel,q,int2(x,y),metric,sigma,best,score,checks);
    return best;
}

// ArithmeticProfile: 3 periods * 2 columns * 3 rows = 18 maximum addresses.
uint lfTemporalArithmeticProfile(LightField lf,uint channel,float3 q,out float score,out uint checks)
{
    score=3.402823466e38f;checks=0;uint id;
    if(lfTemporalCardinal(lf,channel,q,id)){score=0;checks=1;return id;}
    uint best=0xffffffffu;LFTemporalWindow w=lfTemporalWindow(lf,channel,q);
    if(!w.valid())return best;
    double P=double(lf.params.lineCount), B=3.0*double(lf.params.tanTilt), O=double(lf.params.offset);
    double sign=lf.params.reverseViews!=0 ? -1.0 : 1.0;
    double phi=sign*double(q.z)/double(lf.params.viewCount)+0.5;
    int kl=3*w.lo.x+int(channel), kh=3*w.hi.x+int(channel);
    int first=int(floor((double(kl)+B*double(w.lo.y)-O)/P));
    int last=int(floor((double(kh)+B*double(w.hi.y)-O)/P));
    int m0=clamp(int(round((double(q.x)+B*double(q.y)-O)/P-phi)),first,last);
    double k0=clamp(double(q.x),double(kl),double(kh));
    double y0=clamp(double(q.y),double(w.lo.y),double(w.hi.y));
    [unroll]for(int dm=-1;dm<=1;++dm)
    {
        double low=double(m0+dm)*P+O, high=low+P;
        double ph=k0+B*y0,edge=clamp(ph,low,high);
        bool inside=ph>=low&&ph<high;
        double yl=max(double(w.lo.y),(edge-double(kh))/B);
        double yh=min(double(w.hi.y),(edge-double(kl))/B);
        if(!inside&&yl>yh)continue;
        double yp=clamp((double(q.y)+B*(edge-double(q.x)))/(1.0+B*B),yl,yh);
        double kp=inside?k0:edge-B*yp;
        int xbase=int(floor((kp-double(channel))/3.0));
        [unroll]for(int dx=0;dx<2;++dx)
        {
            int x=clamp(xbase+dx,w.lo.x,w.hi.x),k=3*x+int(channel);
            int ymin=max(int(ceil((low-double(k))/B)),w.lo.y);
            int ymax=min(int(ceil((high-double(k))/B))-1,w.hi.y);
            int yc=min(max(int(round(q.y)),ymin),ymax);
            [unroll]for(int dy=-1;dy<=1;++dy)
                lfTemporalConsider(lf,w,channel,q,int2(x,yc+dy),0,float2(1),best,score,checks,1.0/P);
        }
    }
    return best;
}

// ArithmeticSpatialAngular: five rows * three local periods * two adjacent
// same-channel columns. A bounded approximate minimizer of the explicit metric,
// not a claim of exact nearest-neighbor search. No historical data is gathered.
uint lfTemporalArithmeticSA(LightField lf,uint channel,float3 q,float2 sigma,out float score,out uint checks)
{
    score=3.402823466e38f;checks=0;uint id;
    if(lfTemporalCardinal(lf,channel,q,id)){score=0;checks=1;return id;}
    uint best=0xffffffffu;LFTemporalWindow w=lfTemporalWindow(lf,channel,q);
    if(!w.valid())return best;
    double P=double(lf.params.lineCount),O=double(lf.params.offset);
    double sign=lf.params.reverseViews!=0?-1.0:1.0;
    double phi=clamp(sign*double(q.z)/double(lf.params.viewCount)+0.5,0.0,0.9999999999999999);
    [unroll]for(int dy=-2;dy<=2;++dy)
    {
        int y=clamp(int(round(q.y))+dy,w.lo.y,w.hi.y);
        precise float ty=float(double(3*y)*double(lf.params.tanTilt));
        int first=int(floor((double(3*w.lo.x+int(channel))+double(ty)-O)/P));
        int last=int(floor((double(3*w.hi.x+int(channel))+double(ty)-O)/P));
        int m=clamp(int(round((double(q.x)+double(ty)-O)/P-phi)),first,last);
        [unroll]for(int dm=-1;dm<=1;++dm)
        {
            double ideal=P*(double(m+dm)+phi)-double(ty)+O;
            int xbase=int(floor((ideal-double(channel))/3.0));
            [unroll]for(int dx=0;dx<2;++dx)
                lfTemporalConsider(lf,w,channel,q,int2(clamp(xbase+dx,w.lo.x,w.hi.x),y),1,sigma,best,score,checks,1.0/P);
        }
    }
    return best;
}

// All-channel variants use physical stripe coordinates throughout. A stripe
// identifies one stored RGB reservoir, not a component copied into the target.
LFTemporalWindow lfTemporalStripeWindow(LightField lf, float3 q)
{
    float2 e = float2(3.f * max(4.f, 2.f * lf.params.lineCount / 3.f), 8.f);
    LFTemporalWindow w;
    w.lo = max(int2(ceil(q.xy - e)), 0);
    w.hi = min(int2(floor(q.xy + e)), int2(3u * lf.params.frameDim.x, lf.params.frameDim.y) - 1);
    return w;
}

bool lfTemporalCardinalAllChannels(LightField lf, float3 q, out uint id)
{
    id = 0xffffffffu;
    int2 p = int2(round(q.xy));
    if (any(p < 0) || p.x >= int(3u * lf.params.frameDim.x) || p.y >= int(lf.params.frameDim.y) ||
        any(float2(p) != q.xy)) return false;
    id = uint(p.y) * (3u * lf.params.frameDim.x) + uint(p.x);
    return all(lf.center(id) == q);
}

void lfTemporalConsiderStripe(LightField lf, LFTemporalWindow w, float3 q, int2 p, float2 sigma,
    inout uint best, inout float score, inout uint checks, double inversePitch, uint metric = 1)
{
    if (any(p < w.lo) || any(p > w.hi)) return;
    ++checks;
    uint id = uint(p.y) * (3u * lf.params.frameDim.x) + uint(p.x);
#if LF_TEMPORAL_VIEW_CACHE
    float3 center = float3(p, gLFTemporalViews[id]);
#elif LF_TEMPORAL_FAST_SCORE
    float3 center = lfTemporalFastCenter(lf, uint2(uint(p.x) / 3u, uint(p.y)), uint(p.x) % 3u, inversePitch);
#else
    float3 center = lf.center(id);
#endif
    float d = lfTemporalScore(lf, center - q, metric, sigma);
    if (d < score || (d == score && id < best)) { best = id; score = d; }
}

// Same five rows, three local periods and two address checks per period as
// SA30. Adjacent PHYSICAL stripes may be R, G or B. This is a bounded shortlist,
// not an exact minimizer over the full window; no history reservoir is read here.
uint lfTemporalArithmeticSAAllChannels(LightField lf, float3 q, float2 sigma, out float score, out uint checks)
{
    score = 3.402823466e38f; checks = 0; uint id;
    if (lfTemporalCardinalAllChannels(lf, q, id)) { score = 0; checks = 1; return id; }
    uint best = 0xffffffffu;
    LFTemporalWindow w = lfTemporalStripeWindow(lf, q);
    if (!w.valid()) return best;
    double P = double(lf.params.lineCount), O = double(lf.params.offset);
    double sign = lf.params.reverseViews != 0 ? -1.0 : 1.0;
    double phi = clamp(sign * double(q.z) / double(lf.params.viewCount) + 0.5, 0.0, 0.9999999999999999);
    [unroll] for (int dy = -2; dy <= 2; ++dy)
    {
        int y = clamp(int(round(q.y)) + dy, w.lo.y, w.hi.y);
        precise float ty = float(double(3 * y) * double(lf.params.tanTilt));
        int first = int(floor((double(w.lo.x) + double(ty) - O) / P));
        int last = int(floor((double(w.hi.x) + double(ty) - O) / P));
        int m = clamp(int(round((double(q.x) + double(ty) - O) / P - phi)), first, last);
        [unroll] for (int dm = -1; dm <= 1; ++dm)
        {
            double ideal = P * (double(m + dm) + phi) - double(ty) + O;
            int kbase = int(floor(ideal));
            [unroll] for (int dk = 0; dk < 2; ++dk)
                lfTemporalConsiderStripe(lf, w, q, int2(clamp(kbase + dk, w.lo.x, w.hi.x), y),
                    sigma, best, score, checks, 1.0 / P);
        }
    }
    return best;
}

// Reference/diagnostic mode only: exhaustive all-channel window, same score,
// calibration arithmetic and deterministic lower-ID tie break as the shortlist.
uint lfTemporalExhaustiveSAAllChannels(LightField lf, float3 q, float2 sigma, out float score, out uint checks)
{
    score = 3.402823466e38f; checks = 0; uint id;
    if (lfTemporalCardinalAllChannels(lf, q, id)) { score = 0; checks = 1; return id; }
    uint best = 0xffffffffu;
    LFTemporalWindow w = lfTemporalStripeWindow(lf, q);
    if (!w.valid()) return best;
    for (int y = w.lo.y; y <= w.hi.y; ++y)
        for (int k = w.lo.x; k <= w.hi.x; ++k)
            lfTemporalConsiderStripe(lf, w, q, int2(k, y), sigma, best, score, checks, 1.0 / double(lf.params.lineCount));
    return best;
}

// Discrete cameras, continuous affine relaxation, four reduced-cell corners in
// each of three phase periods. Address generation never inspects reservoir data.
// This is a bounded approximate search, including after phase/image clipping.
// Common-RGB bases cover all physical stripes; owning-channel bases cover 3p+c.
LFTemporalWindow lfTemporalLatticeWindow(LightField lf, LFTemporalLatticeData data, uint channel, float3 q)
{
    return data.allChannels != 0 ? lfTemporalStripeWindow(lf,q) : lfTemporalWindow(lf,channel,q);
}

void lfTemporalLatticeConsider(LightField lf, LFTemporalLatticeData data, LFTemporalWindow w,
    uint channel, float3 q, int2 p, float2 sigma, inout uint best, inout float score, inout uint checks)
{
    if (data.allChannels != 0)
        lfTemporalConsiderStripe(lf,w,q,p,sigma,best,score,checks,0.0,data.metric);
    else
        lfTemporalConsider(lf,w,channel,q,p,data.metric,sigma,best,score,checks);
}

uint lfTemporalReducedLatticeSeed(LightField lf, LFTemporalLatticeData data, uint channel,
    float3 q, float2 sigma, out float score, out uint checks)
{
    score = 3.402823466e38f; checks = 0;
    uint best = 0xffffffffu;
    if (data.valid == 0 || (data.allChannels == 0 && channel >= 3) || !all(isfinite(q)) || any(lf.params.frameDim == 0)) return best;
    float2 extent = float2(3.f*max(4.f,2.f*lf.params.lineCount/3.f),8.f);
    // Bound conversions to integers, including huge but finite invalid queries.
    if (any(q.xy < -extent) || any(q.xy > float2(3u*lf.params.frameDim.x,lf.params.frameDim.y)+extent) ||
        abs(q.z) > 2.f*float(lf.params.viewCount)) return best;
    bool cardinal;
    if (data.allChannels != 0) cardinal = lfTemporalCardinalAllChannels(lf,q,best);
    else cardinal = lfTemporalCardinal(lf,channel,q,best);
    if (cardinal) { score = 0.f; checks = 1; return best; }
    best = 0xffffffffu;
    LFTemporalWindow window = lfTemporalLatticeWindow(lf,data,channel,q);
    if (!window.valid()) return best;
    float stride = data.allChannels != 0 ? 1.f : 3.f;
    float offset = data.allChannels != 0 ? 0.f : float(channel);
    float P = lf.params.lineCount, B = 3.f*lf.params.tanTilt;
    float sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
    float N = float(lf.params.viewCount);
    float a = lf.params.viewCount > 1 ? sign*N/P : 0.f;
    float phaseAtQuery = q.x+B*q.y-lf.params.offset;
    float phi = clamp(sign*q.z/N+.5f,0.f,1.f);
    float rawPeriod = phaseAtQuery/P-phi;
    if (!isfinite(rawPeriod) || abs(rawPeriod) >= 1073741824.f) return best;
    int period = int(round(rawPeriod));
    uint visited[12]; uint count = 0;
    [unroll] for (int dm = -1; dm <= 1; ++dm)
    {
        int m = period+dm;
        float relaxedView = lf.params.viewCount > 1 ? a*phaseAtQuery-sign*N*(float(m)+.5f) : 0.f;
        float2 n = float2((q.x-offset)/stride,q.y) + data.projection.xy*(q.z-relaxedView);
        // Q-metric projection onto this period's continuous strip. Finite-image
        // clamping seeds boundary candidates without an unbounded fallback scan.
        float phase = stride*n.x+offset+B*n.y-lf.params.offset;
        n += data.projection.zw*(clamp(phase,float(m)*P,float(m+1)*P)-phase);
        n = clamp(n,float2(window.lo),float2(window.hi));
        float2 coordinate = float2(dot(data.inverseBasis.xy,n),dot(data.inverseBasis.zw,n));
        if (!all(isfinite(coordinate)) || any(abs(coordinate) >= 1073741824.f)) continue;
        int2 base = int2(floor(coordinate));
        [unroll] for (uint corner = 0; corner < 4; ++corner)
        {
            int2 k = base+int2(corner&1u,corner>>1u);
            int64_t x = int64_t(data.basis.x)*k.x+int64_t(data.basis.z)*k.y;
            int64_t y = int64_t(data.basis.y)*k.x+int64_t(data.basis.w)*k.y;
            if (x < window.lo.x || x > window.hi.x || y < window.lo.y || y > window.hi.y) continue;
            int2 pixel = int2(int(x),int(y));
            uint id = data.allChannels != 0 ? uint(pixel.y)*(3u*lf.params.frameDim.x)+uint(pixel.x) : lf.targetID(uint2(pixel),channel);
            bool duplicate = false;
            for (uint i = 0; i < count; ++i) duplicate = duplicate || visited[i] == id;
            if (duplicate) continue;
            visited[count++] = id;
            // Evaluate the real quantized camera, not the affine surrogate.
            lfTemporalLatticeConsider(lf,data,window,channel,q,pixel,sigma,best,score,checks);
        }
    }
    return best;
}

// Refine the continuous seed using the uncertainty introduced by quantizing
// views. If the relaxed angular residual is r, the real residual lies in an
// interval around r. Its distance from zero lower-bounds the angular score.
// Combined with the spatial ellipse, this excludes entire periods/rows/columns
// before evaluating the authoritative discrete camera. Selection never reads
// reservoirs. A hard scoring budget keeps unusual calibrations bounded.
uint lfTemporalReducedLattice(LightField lf, LFTemporalLatticeData data, uint channel,
    float3 q, float2 sigma, out float score, out uint checks)
{
    uint best = lfTemporalReducedLatticeSeed(lf,data,channel,q,sigma,score,checks);
    if (data.metric != 0 || data.refineProfile == 0 || best == 0xffffffffu || score == 0.f) return best;
    LFTemporalWindow w = lfTemporalLatticeWindow(lf,data,channel,q);
    if (!w.valid() || any(w.hi-w.lo > 4095) || (w.hi.x-w.lo.x+1)*(w.hi.y-w.lo.y+1) > 4096) return best;

    float stride = data.allChannels != 0 ? 1.f : 3.f;
    float offset = data.allChannels != 0 ? 0.f : float(channel);

    float P = lf.params.lineCount, B = 3.f*lf.params.tanTilt, N = float(lf.params.viewCount);
    float a = lf.params.viewCount > 1 ? (lf.params.reverseViews != 0 ? -N/P : N/P) : 0.f;
    float phase = q.x+B*q.y-lf.params.offset;
    // Covers explicit binary32 rounding of tilt, sum, numerator, quotient,
    // scaled view and the branch/query arithmetic. Enlarge strip endpoints too
    // so a rounded phase wrap is considered in both neighboring branches.
    float phaseError = 9.5367431640625e-7f*(3.f*float(lf.params.frameDim.x)+
        abs(B)*float(lf.params.frameDim.y)+abs(lf.params.offset)+P);
    float viewError = lf.params.viewCount > 1 ? .5f+abs(a)*phaseError+2.384185791015625e-7f*N : 0.f;
    float2 maxDelta = max(abs(float2(stride*w.lo.x+offset,w.lo.y)-q.xy),
        abs(float2(stride*w.hi.x+offset,w.hi.y)-q.xy));
    float angularError = viewError*data.profileAngular.z+dot(abs(data.profileAngular.xy),maxDelta);
    float2 phaseRange = float2(stride*w.lo.x+offset+min(B*w.lo.y,B*w.hi.y)-lf.params.offset-phaseError,
        stride*w.hi.x+offset+max(B*w.lo.y,B*w.hi.y)-lf.params.offset+phaseError)/P;
    if (!all(isfinite(phaseRange)) || any(abs(phaseRange) >= 1073741824.f)) return best;
    int first = int(floor(phaseRange.x)), last = int(floor(phaseRange.y));
    if (last-first > 15) return best;
    float sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
    [loop] for (int m = first; m <= last; ++m)
    {
        float relaxed = lf.params.viewCount > 1 ? a*phase-sign*N*(float(m)+.5f) : 0.f;
        float residual = (relaxed-q.z)*data.profileAngular.z;
        float lower = max(0.f,abs(residual)-angularError);
        float angularLower = lower*lower;
        float budget = score+max(.001f,2e-5f*score)-angularLower;
        if (!(budget >= 0.f) || !isfinite(budget)) continue;
        float radiusY = sqrt(budget)*data.profileSpatial.x;
        int ylo = int(ceil(max(float(w.lo.y),q.y-radiusY-.001f)));
        int yhi = int(floor(min(float(w.hi.y),q.y+radiusY+.001f)));
        [loop] for (int y = ylo; y <= yhi; ++y)
        {
            float dy = float(y)-q.y;
            float normalizedY = dy/data.profileSpatial.x;
            float remaining = score+max(.001f,2e-5f*score)-angularLower-normalizedY*normalizedY;
            if (!(remaining >= 0.f)) continue;
            float centerX = q.x+data.profileSpatial.y*dy;
            float radiusX = data.profileSpatial.z*sqrt(remaining);
            float stripLo = float(m)*P+lf.params.offset-B*float(y)-phaseError;
            float stripHi = float(m+1)*P+lf.params.offset-B*float(y)+phaseError;
            float xlo = max(centerX-radiusX,stripLo), xhi = min(centerX+radiusX,stripHi);
            int begin = int(ceil(max(float(w.lo.x),(xlo-offset)/stride-.001f)));
            int end = int(floor(min(float(w.hi.x),(xhi-offset)/stride+.001f)));
            [loop] for (int x = begin; x <= end; ++x)
            {
                if (checks >= 96) return best;
                lfTemporalLatticeConsider(lf,data,w,channel,q,int2(x,y),sigma,best,score,checks);
            }
        }
    }
    return best;
}

// SPDX-License-Identifier: BSD-3-Clause
import LightField;
#if LF_SSAT_UNIFORM
import LFSSATUniform;
typedef LFSSATUniformQueries LFSSATQueries;
#else

#ifndef LF_SSAT_PRUNED_CUTOFF
#define LF_SSAT_PRUNED_CUTOFF 6
#endif

// 3x3 unit-pixel spatial offsets at seven unit-view offsets (-3..3).
// Only coordinates and geometry kernels live here, never reservoir contents.
struct LFSSATQueries
{
    float3 centers[7];
    int2 bases[7];
    uint validMask;
    uint radius;
    float spatialSigma, angularSigma;

    [mutating] void initialize(LightField lf, float3 q, float2 shear, uint gatherRadius, float sigmaX, float sigmaU)
    {
        validMask = 0; radius = gatherRadius; spatialSigma = sigmaX; angularSigma = sigmaU;
        for (uint i = 0; i < 7; ++i)
        {
            float du = float(int(i) - 3);
            centers[i] = float3(q.xy + shear * du, q.z + du);
            bases[i] = 0;
            float rawView = (lf.params.reverseViews != 0 ? -centers[i].z : centers[i].z) + 0.5f * lf.params.viewCount;
            // No angular wrapping or edge-query clamping. A gather can straddle
            // the panel edge, but visits only real in-panel physical subpixels.
            if (!all(isfinite(centers[i])) || rawView < 0.f || rawView >= float(lf.params.viewCount)) continue;
            float pad = float(radius + 2u);
            if (any(centers[i].xy < -pad) || any(centers[i].xy > float2(lf.params.frameDim) + pad)) continue;
            bases[i] = int2(floor(centers[i].xy));
            validMask |= 1u << i;
        }
    }
    bool contains(uint query, int2 pixel)
    {
        // Union of nine (2r+1)^2 pixel windows centered on floor(query)+(-1..1)^2.
        return (validMask & (1u << query)) != 0 && all(abs(pixel - bases[query]) <= int(radius + 1u));
    }
    bool firstVisit(uint query, int2 pixel)
    {
        for (uint previous = 0; previous < query; ++previous)
            if (contains(previous, pixel)) return false;
        return true;
    }
    // Calibrated inverse for the explicitly checked Go/radius-one configuration.
    // The 1/32-subpixel outward pad exceeds the complete native FP32 inverse
    // error; it also covers endpoint rounding. The raw-period guard covers a
    // rounded phase wrap. Keep both possible periods; never wrap angular U.
    int4 prunedRanges(LightField lf, uint query, int y)
    {
        int4 empty = int4(1, 0, 1, 0);
        if ((validMask & (1u << query)) == 0 || abs(y - bases[query].y) > 2) return empty;
        int lo = max(0, 3 * (bases[query].x - 2));
        int hi = min(int(3 * lf.params.frameDim.x) - 1, 3 * (bases[query].x + 2) + 2);
        if (lo > hi) return empty;
        float b = float(3 * y) * lf.params.tanTilt - lf.params.offset;
        float pitch = lf.params.lineCount, views = float(lf.params.viewCount);
        float sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
        float phase = 0.5f + sign * centers[query].z / views;
        // Six views prunes only FP32-zero Gaussian tails for sigma=0.5.
        // Two views intentionally narrows candidate enumeration, reproducing
        // the historical U2 preset. The full query-sum scoring is unchanged.
        float cutoff = float(LF_SSAT_PRUNED_CUTOFF);
        float2 support = saturate(float2(phase - cutoff / views, phase + cutoff / views));
        int first = int(floor((float(lo) + b) / pitch - 0.001f));
        int last = int(floor((float(hi) + b) / pitch + 0.001f));
        int4 ranges = empty;
        for (int part = 0; part < 2 && first + part <= last; ++part)
        {
            int m = first + part;
            int a = max(lo, int(ceil(pitch * (float(m) + support.x) - b - 0.03125f)));
            int z = min(hi, int(floor(pitch * (float(m) + support.y) - b + 0.03125f)));
            // The guarded intervals can touch across an actual rounded wrap.
            // Assign that integer to only one component; exact U scoring follows.
            if (part != 0) a = max(a, ranges.y + 1);
            if (part == 0) ranges.xy = int2(a, z); else ranges.zw = int2(a, z);
        }
        return ranges;
    }
    float familyWeight(uint i, float3 candidate, int2 pixel)
    {
        if (!contains(i, pixel)) return 0.f;
        float angular = (candidate.z - centers[i].z) / angularSigma;
        float wa = exp(-angular * angular);
        return familyWeightFromAngular(i, candidate.xy, pixel, wa);
    }
    float familyWeightFromAngular(uint i, float2 candidate, int2 pixel, float wa)
    {
        if (!(wa > 0.f)) return 0.f;
        float wx = 0.f, wy = 0.f;
        for (int d = -1; d <= 1; ++d)
        {
            if (abs(pixel.x - bases[i].x - d) <= int(radius))
            {
                float x = (candidate.x - (centers[i].x + float(d))) / spatialSigma;
                wx += exp(-x * x);
            }
            if (abs(pixel.y - bases[i].y - d) <= int(radius))
            {
                float y = (candidate.y - (centers[i].y + float(d))) / spatialSigma;
                wy += exp(-y * y);
            }
        }
        return wx * wy * wa;
    }
    // The optimized interlaced query path has horizontal shear only, so all
    // seven families have the same Y center. Evaluate this once per visited
    // row, with precisely the reference kernel's arithmetic and sum order.
    float horizontalShearRowWeight(int y)
    {
        float wy = 0.f;
        int baseY = int(floor(centers[3].y));
        for (int d = -1; d <= 1; ++d)
        {
            if (abs(y - baseY - d) <= int(radius))
            {
                float dy = (float(y) - (centers[3].y + float(d))) / spatialSigma;
                wy += exp(-dy * dy);
            }
        }
        return wy;
    }
    float weightUpperBound(float3 candidate, int2 pixel, float wy, out float angularWeights[7])
    {
        float total = 0.f;
        [unroll]
        for (uint i = 0; i < 7; ++i)
        {
            angularWeights[i] = 0.f;
            if (!contains(i, pixel)) continue;
            float angular = (candidate.z - centers[i].z) / angularSigma;
            float wa = exp(-angular * angular);
            angularWeights[i] = wa;
            // Each contributing horizontal exp(-x*x) is <= 1. Keep the
            // reference multiply and family-sum order for a monotone bound.
            // The PrunedRace configuration requires a radius-one gather.
            uint terms = uint(3 - abs(pixel.x - bases[i].x));
            total += float(terms) * wy * wa;
        }
        return total;
    }
    float weightFromAngularRow(float3 candidate, int2 pixel, float wy, float angularWeights[7])
    {
        float total = 0.f;
        [unroll]
        for (uint i = 0; i < 7; ++i)
        {
            float wa = angularWeights[i];
            if (!(wa > 0.f)) continue;
            float wx = 0.f;
            [unroll]
            for (int d = -1; d <= 1; ++d)
            {
                if (abs(pixel.x - bases[i].x - d) <= int(radius))
                {
                    float x = (candidate.x - (centers[i].x + float(d))) / spatialSigma;
                    wx += exp(-x * x);
                }
            }
            total += wx * wy * wa;
        }
        return total;
    }
    float weight(float3 candidate, int2 pixel)
    {
        float total = 0.f;
        for (uint i = 0; i < 7; ++i)
        {
            if (!contains(i, pixel)) continue;
            float angular = (candidate.z - centers[i].z) / angularSigma;
            float wa = exp(-angular * angular);
            if (!(wa > 0.f)) continue;
            float wx = 0.f, wy = 0.f;
            for (int d = -1; d <= 1; ++d)
            {
                // Separable sum of the nine local kernels. This is the full
                // raw-kernel sum, not nine separately normalized reconstructions.
                if (abs(pixel.x - bases[i].x - d) <= int(radius))
                {
                    float x = (candidate.x - (centers[i].x + float(d))) / spatialSigma;
                    wx += exp(-x * x);
                }
                if (abs(pixel.y - bases[i].y - d) <= int(radius))
                {
                    float y = (candidate.y - (centers[i].y + float(d))) / spatialSigma;
                    wy += exp(-y * y);
                }
            }
            total += wx * wy * wa;
        }
        return total;
    }
};

#endif // LF_SSAT_UNIFORM

// SPDX-License-Identifier: BSD-3-Clause
import LightField;

// Uniform over the guarded candidate union; offsets and cutoff are compile-time options.
static const int kLFSSATUniformExtent = LF_SSAT_UNIFORM_STEP + 1;
// Only coordinates and geometry kernels live here, never reservoir contents.
struct LFSSATUniformQueries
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
            float pad = float(radius + LF_SSAT_UNIFORM_STEP + 1u);
            if (any(centers[i].xy < -pad) || any(centers[i].xy > float2(lf.params.frameDim) + pad)) continue;
            bases[i] = int2(floor(centers[i].xy));
            validMask |= 1u << i;
        }
    }
    bool contains(uint query, int2 pixel)
    {
        // Radius-one windows at {-3,0,3} tile a contiguous nine-column/nine-row support.
        return (validMask & (1u << query)) != 0 && abs(pixel.x - bases[query].x) <= int(radius + LF_SSAT_UNIFORM_STEP) && abs(pixel.y - bases[query].y) <= int(radius + LF_SSAT_UNIFORM_STEP);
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
    // rounded phase wrap. Visit every intersected period; never wrap angular U.
    int4 prunedRanges(LightField lf, uint query, int y)
    {
        int4 empty = int4(1, 0, 1, 0);
        if ((validMask & (1u << query)) == 0 || abs(y - bases[query].y) > kLFSSATUniformExtent) return empty;
        int lo = max(0, 3 * (bases[query].x - kLFSSATUniformExtent));
        int hi = min(int(3 * lf.params.frameDim.x) - 1, 3 * (bases[query].x + kLFSSATUniformExtent) + 2);
        if (lo > hi) return empty;
        float b = float(3 * y) * lf.params.tanTilt - lf.params.offset;
        float pitch = lf.params.lineCount, views = float(lf.params.viewCount);
        float sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
        float phase = 0.5f + sign * centers[query].z / views;
        // Hard per-query support, independent of the unused Gaussian sigmas.
        float2 support = saturate(float2(phase - float(LF_SSAT_UNIFORM_CUTOFF) / views, phase + float(LF_SSAT_UNIFORM_CUTOFF) / views));
        int first = int(floor((float(lo) + b) / pitch - 0.001f));
        int last = int(floor((float(hi) + b) / pitch + 0.001f));
        int4 ranges = empty;
        int part = 0;
        for (int m = first; m <= last; ++m)
        {
            int a = max(lo, int(ceil(pitch * (float(m) + support.x) - b - 0.03125f)));
            int z = min(hi, int(floor(pitch * (float(m) + support.y) - b + 0.03125f)));
            if (part != 0) a = max(a, ranges.y + 1);
            if (a > z) continue;
            if (part == 0) ranges.xy = int2(a, z); else ranges.zw = int2(a, z);
            ++part;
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
            if (abs(pixel.x - bases[i].x - LF_SSAT_UNIFORM_STEP * d) <= int(radius))
            {
                float x = (candidate.x - (centers[i].x + float(LF_SSAT_UNIFORM_STEP * d))) / spatialSigma;
                wx += exp(-x * x);
            }
            if (abs(pixel.y - bases[i].y - LF_SSAT_UNIFORM_STEP * d) <= int(radius))
            {
                float y = (candidate.y - (centers[i].y + float(LF_SSAT_UNIFORM_STEP * d))) / spatialSigma;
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
        return 1.f; // Uniform over the admitted candidate union.
    }
    float weightUpperBound(float3 candidate, int2 pixel, float wy, out float angularWeights[7])
    {
        for (uint i = 0; i < 7; ++i) angularWeights[i] = 0.f;
        return 1.f; // Exact bound; a Gaussian bound would be unsafe here.
    }
    float weightFromAngularRow(float3 candidate, int2 pixel, float wy, float angularWeights[7])
    {
        return 1.f; // Uniform over the admitted candidate union.
    }

    bool cutoffFamilyAllows(LightField lf, uint i, int2 pixel, uint channel)
    {
        if (!contains(i, pixel)) return false;
        int address = 3 * pixel.x + int(channel);
        int lo = max(0, 3 * (bases[i].x - kLFSSATUniformExtent));
        int hi = min(3 * int(lf.params.frameDim.x) - 1, 3 * (bases[i].x + kLFSSATUniformExtent) + 2);
        float b = float(3 * pixel.y) * lf.params.tanTilt - lf.params.offset;
        float pitch = lf.params.lineCount;
        float views = float(lf.params.viewCount);
        float sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
        float phase = .5f + sign * centers[i].z / views;
        float lower = saturate(phase - float(LF_SSAT_UNIFORM_CUTOFF) / views);
        float upper = saturate(phase + float(LF_SSAT_UNIFORM_CUTOFF) / views);
        int first = int(floor((float(lo) + b) / pitch - .001f));
        int last = int(floor((float(hi) + b) / pitch + .001f));
        for (int period = first; period <= last; ++period)
        {
            int a = int(ceil(pitch * (float(period) + lower) - b - .03125f));
            int z = int(floor(pitch * (float(period) + upper) - b + .03125f));
            if (address >= a && address <= z) return true;
        }
        return false;
    }

    float weight(float3 candidate, int2 pixel)
    {
        return 1.f; // Uniform over the admitted candidate union.
    }
};

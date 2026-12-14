// SPDX-License-Identifier: BSD-3-Clause
__exported import LightFieldTypes;
import Utils.Math.Ray;
import Utils.Sampling.SampleGenerator;
import LFMath;
import Utils.Math.MathHelpers;
#include "Utils/Math/MathConstants.slangh"

// Shared by fresh tracing, replay, localization, and shader tests. No access
// to gScene.camera: previous measurements retain the entire rolled camera.
struct LightField
{
    LFParams params;
    LFCameraSnapshot camera;
    LFCameraSnapshot previousCamera;

    uint targetCount() { return params.frameDim.x * params.frameDim.y * (params.representation == 1 ? 3 : 1); }
    uint targetID(uint2 pixel, uint channel) { return (pixel.y * params.frameDim.x + pixel.x) * (params.representation == 1 ? 3 : 1) + channel; }
    uint channel(uint id) { return params.representation == 1 ? id % 3 : 3; }
    uint2 pixel(uint id)
    {
        uint linear = params.representation == 1 ? id / 3 : id;
        return uint2(linear % params.frameDim.x, linear / params.frameDim.x);
    }

    float phase(uint2 p, uint c)
    {
        // Preserve operation order at phase wraps (a wrap spans all views).
        precise float physicalX = float(3 * p.x + c);
        precise float tiltedY = float(double(3 * p.y) * double(params.tanTilt));
        precise float sum = float(double(physicalX) + double(tiltedY));
        precise float numerator = float(double(sum) - double(params.offset));
        // Round the calibrated quotient to binary32 once. Native shader float
        // division may use an approximate reciprocal, changing floor(raw) at
        // a phase wrap. Binary64 division avoids that ambiguity.
#if FALCOR_D3D12
        // D3D12 can lower the division to a rounded reciprocal multiply.
        // Correct its residual in FP64 before the final binary32 rounding.
        precise float approximate = numerator / params.lineCount;
        precise double residual = double(numerator) - double(approximate) * double(params.lineCount);
        precise double quotient = double(approximate) + residual / double(params.lineCount);
        precise float raw = float(quotient);
#else
        precise float raw = float(double(numerator) / double(params.lineCount));
#endif
        precise float result = raw - floor(raw);
        return result;
    }
    float cameraViewFromPhase(float calibratedPhase)
    {
        precise float scaled = float(double(params.viewCount) * double(calibratedPhase));
        if (params.interlacedViewMode == 1)
        {
            uint rawView = min(uint(scaled), params.viewCount - 1u);
            float nominal = float(rawView) - 0.5f * float(params.viewCount - 1u);
            return params.reverseViews != 0 ? -nominal : nominal;
        }
        precise float value = float(double(scaled) - double(0.5f * float(params.viewCount)));
        return params.reverseViews != 0 ? -value : value;
    }
    float view(uint2 p, uint c) { return cameraViewFromPhase(phase(p, c)); }
    uint2 tileDim() { return params.frameDim / params.quiltGrid; }
    uint quiltView(uint2 p)
    {
        uint2 tile = p / tileDim();
        return (params.quiltGrid.y - 1 - tile.y) * params.quiltGrid.x + tile.x;
    }
    float3 center(uint id)
    {
        uint2 p = pixel(id);
        if (params.representation == 1) return float3(3 * p.x + channel(id), p.y, view(p, channel(id)));
        uint2 local = p % tileDim();
        float v = float(quiltView(p)) - 0.5f * float(params.viewCount - 1);
        return float3(local, params.reverseViews != 0 ? -v : v);
    }

    float3 offset(float3 z)
    {
        float3 d = float3(dot(params.filterRow0, z), dot(params.filterRow1, z), dot(params.filterRow2, z));
        if (params.representation == 2)
        {
            if (params.quiltFilter == 0)
                d = float3(z.xy * (params.filter == 2 ? params.quiltGaussianSigma : 1.f), 0.f);
            else
                d *= float3(float2(tileDim()) / (float2(params.panelDim) * float2(3, 1)), params.reverseViews != 0 ? -1.f : 1.f);
        }
        return d;
    }

    float3 sampleFilter(inout SampleGenerator rng)
    {
        if (params.filter == 0) return 0.f;
        bool pixel2D = params.representation == 2 && params.quiltFilter == 0;
        if (params.filter == 1) return float3(sampleNext2D(rng) - 0.5f, pixel2D ? 0.f : sampleNext1D(rng) - 0.5f);
        while (true)
        {
            float2 a = max(sampleNext2D(rng), 1e-7f);
            float2 b = max(sampleNext2D(rng), 1e-7f);
            float r = sqrt(-2.f * log(a.x));
            float3 z = float3(r * cos(2.f * M_PI * a.y), r * sin(2.f * M_PI * a.y), sqrt(-2.f * log(b.x)) * cos(2.f * M_PI * b.y));
            if (pixel2D) z.z = 0.f;
            if (pixel2D ? all(abs(z.xy) <= params.truncation) : dot(z, z) <= params.truncation * params.truncation) return z;
        }
    }

    // A randomized Latin hypercube in the three *untruncated* normal CDFs.
    // Each coordinate visits all four equal-probability intervals. The eight
    // affine permutations modulo four are bijections; each indexed draw has
    // a uniform marginal after randomizing its shift independently per axis.
    float3 gaussianLHS4Proposal(inout SampleGenerator rng, inout SampleGenerator strataRng, uint sampleIndex)
    {
        float3 u;
        for (uint axis = 0; axis < 3; ++axis)
        {
            uint scramble = uint(sampleNext1D(strataRng) * 16777216.f);
            uint stratum = ((sampleIndex & 3u) * (1u + 2u * (scramble & 1u)) + ((scramble >> 1u) & 3u)) & 3u;
            u[axis] = clamp((float(stratum) + sampleNext1D(rng)) * .25f, 1e-7f, 1.f - 1e-7f);
        }
        return float3(erfinv(2.f * u.x - 1.f), erfinv(2.f * u.y - 1.f), erfinv(2.f * u.z - 1.f)) * M_SQRT2;
    }

    float3 samplePrimaryFilterLHS4(inout SampleGenerator rng, inout SampleGenerator strataRng, uint sampleIndex, uint sampleCount)
    {
        // PT and initial RIS use the same scheme. An incomplete final group
        // uses the unchanged independent sampler, including sampleCount < 4.
        if (params.representation != 1 || params.filter != 2 || sampleIndex >= (sampleCount & ~3u))
            return sampleFilter(rng);
        float3 z = gaussianLHS4Proposal(rng, strataRng, sampleIndex);
        if (dot(z, z) <= params.truncation * params.truncation) return z;
        // Do NOT retry inside the assigned stratum: different strata have
        // different sphere-acceptance probabilities, which would change the
        // filter density. An unconditional truncated-Gaussian fallback keeps
        // every indexed sample's marginal equal to normalizedDensity().
        // Rejection weakens stratification, but introduces no extra PDF term.
        return sampleFilter(rng);
    }

    // Density in normalized coordinates. Point has no continuous density;
    // callers must branch on filter == 0 instead of dividing by this result.
    float normalizedDensity(float3 z)
    {
        if (params.filter == 0) return 0.f;
        bool pixel2D = params.representation == 2 && params.quiltFilter == 0;
        if (pixel2D) z.z = 0.f;
        if (params.filter == 1) return all(abs(z) <= 0.5f) ? 1.f : 0.f;
        float r2 = dot(z, z);
        if (pixel2D ? any(abs(z.xy) > params.truncation) : r2 > params.truncation * params.truncation) return 0.f;
        float normalizer = pixel2D ? 2.f * M_PI * params.gaussianMass2D : pow(2.f * M_PI, 1.5f) * params.gaussianMass;
        return exp(-0.5f * r2) / normalizer;
    }

    Ray ray(uint id, float3 z, bool previous = false)
    {
        return rayAt(center(id), z, previous);
    }

    float3 standardOffset(float3 d)
    {
        if (params.representation == 2)
        {
            if (params.quiltFilter == 0)
                return float3(d.xy / (params.filter == 2 ? params.quiltGaussianSigma : 1.f), d.z);
            d /= float3(float2(tileDim()) / (float2(params.panelDim) * float2(3, 1)), params.reverseViews != 0 ? -1.f : 1.f);
        }
        float3 z;
        z.x = d.x / params.filterRow0.x;
        z.y = (d.y - params.filterRow1.x * z.x) / params.filterRow1.y;
        z.z = (d.z - dot(params.filterRow2.xy, z.xy)) / params.filterRow2.z;
        return z;
    }

    float3 halfExtent()
    {
        float3 e = params.filter == 1 ? 0.5f * float3(dot(abs(params.filterRow0), 1.f), dot(abs(params.filterRow1), 1.f), dot(abs(params.filterRow2), 1.f)) :
            params.truncation * float3(length(params.filterRow0), length(params.filterRow1), length(params.filterRow2));
        if (params.representation == 2)
        {
            if (params.quiltFilter == 0) return float3(float2(params.filter == 1 ? 0.5f : params.truncation * params.quiltGaussianSigma), 0.f);
            e *= float3(float2(tileDim()) / (float2(params.panelDim) * float2(3, 1)), 1.f);
        }
        return e;
    }

    // Resolve a measurement once for tracing and primary-hit EPI guidance.
    // Only center() quantizes physical nominal cameras. Filter displacements
    // and arbitrary temporal query centers remain continuous in both modes.
    float3 sampleCoordinate(float3 nominalCenter, float3 z)
    {
        // Share explicit FP32 operations between fresh RT and compute shifts.
        // Precise intermediates prevent specialization-dependent contraction.
        precise float3 displacement = 0.f;
        if (params.filter != 0)
        {
            displacement = float3(lfDot(params.filterRow0, z), lfDot(params.filterRow1, z), lfDot(params.filterRow2, z));
            if (params.representation == 2)
            {
                if (params.quiltFilter == 0)
                    displacement = float3(z.xy * (params.filter == 2 ? params.quiltGaussianSigma : 1.f), 0.f);
                else displacement *= float3(float2(tileDim()) / (float2(params.panelDim) * float2(3, 1)), params.reverseViews != 0 ? -1.f : 1.f);
            }
        }
        precise float3 sample = nominalCenter + displacement;
        return sample;
    }

    float2 imageCoordinate(float3 sample)
    {
        float2 size = params.representation == 1 ? float2(params.frameDim) : float2(tileDim());
        precise float2 image = params.representation == 1 ? float2((sample.x + 0.5f) / 3.f, sample.y + 0.5f) : sample.xy + 0.5f;
        if (params.representation == 1 && params.boundary == 0) image = clamp(image, float2(0.001f), size - 0.001f);
        return image;
    }

    float3 primaryGuideCoordinate(uint id, float3 z)
    {
        precise float3 q = sampleCoordinate(center(id), z);
        if (params.representation == 1 && params.boundary == 0)
        {
            precise float2 image = imageCoordinate(q);
            q.xy = float2(3.f * image.x - .5f, image.y - .5f);
        }
        return q;
    }

    uint2 nearestQuiltPixel(uint2 panelPixel)
    {
        uint2 sourceDim = params.interlacedQuiltDimensions / params.quiltGrid;
        // Match the converter's FP32 multiply, divide, subtract, clamp and
        // floor(s + .5), including exact ties. RGB share a panel pixel center;
        // only their calibrated view selection differs.
        precise float2 numerator = (float2(panelPixel) + .5f) * float2(sourceDim);
        precise float2 scaled = float2(float(double(numerator.x) / double(params.frameDim.x)),
                                      float(double(numerator.y) / double(params.frameDim.y)));
        precise float2 source = clamp(scaled - .5f, float2(0.f), float2(sourceDim - 1u));
        return uint2(floor(source + .5f));
    }

    Ray rayAt(float3 nominalCenter, float3 z, bool previous = false)
    {
        LFCameraSnapshot cam = previous ? previousCamera : camera;
        precise float3 sample = sampleCoordinate(nominalCenter, z);
        float2 size = params.representation == 1 ? float2(params.frameDim) : float2(tileDim());
        precise float2 image = imageCoordinate(sample);
        if (params.representation == 1 && params.interlacedSpatialMode == 1)
        {
            uint2 p = uint2(uint(nominalCenter.x) / 3u, uint(nominalCenter.y));
            size = float2(params.interlacedQuiltDimensions / params.quiltGrid);
            image = float2(nearestQuiltPixel(p)) + .5f;
        }
        precise float2 ndc = image / size * float2(2, -2) + float2(-1, 1);
        precise float3 centralDirection = (ndc.x * cam.u + ndc.y * cam.v) + cam.w;
        precise float3 origin = cam.origin + (sample.z * params.viewSpacing) * lfNormalize(cam.u);
        precise float focalScale = params.convergenceDistance / lfDot(centralDirection, lfNormalize(cam.w));
        precise float3 focal = cam.origin + centralDirection * focalScale;
        precise float3 direction = focal - origin;
        return Ray(origin, lfNormalize(direction), 0.f, 1e30f);
    }

    // Invert the continuous ray model, including rolled cameras. The residual
    // is zero only for origins on the horizontal camera baseline; temporal
    // localization must not claim arbitrary 6-DoF correspondence.
    bool rayToSample(Ray ray, bool previous, out float3 sample, out float residual)
    {
        LFCameraSnapshot cam = previous ? previousCamera : camera;
        float3 right = normalize(cam.u), forward = normalize(cam.w);
        float3 displacement = ray.origin - cam.origin;
        float baseline = dot(displacement, right);
        residual = length(displacement - baseline * right);
        float denom = dot(ray.dir, forward);
        sample = 0.f;
        if (!(denom > 1e-6f)) return false;
        float t = (params.convergenceDistance - dot(displacement, forward)) / denom;
        float3 focal = ray.origin + t * ray.dir - cam.origin;
        float2 ndc = length(cam.w) / params.convergenceDistance * float2(dot(focal, cam.u) / dot(cam.u, cam.u), dot(focal, cam.v) / dot(cam.v, cam.v));
        float2 size = params.representation == 1 ? float2(params.frameDim) : float2(tileDim());
        float2 image = (ndc * float2(0.5f, -0.5f) + 0.5f) * size;
        sample = float3(params.representation == 1 ? image * float2(3, 1) - 0.5f : image - 0.5f, baseline / params.viewSpacing);
        return all(isfinite(sample));
    }
};

// Exact singleton metadata. Views retain the original CPU calibration; no shader recomputation.
uint lfGroupIndex(StructuredBuffer<uint> table, uint id)
{
#if LF_SINGLETON_GROUPS
    return id;
#else
    return table[id];
#endif
}
uint lfGroupIndex(RWStructuredBuffer<uint> table, uint id)
{
#if LF_SINGLETON_GROUPS
    return id;
#else
    return table[id];
#endif
}
LFGroup lfLoadGroup(StructuredBuffer<LFGroup> table, StructuredBuffer<uint> views, uint id)
{
#if LF_SINGLETON_GROUPS
    LFGroup group;
    group.members = uint3(id, 0xffffffffu, 0xffffffffu);
    group.count = 1u;
#if LF_SINGLETON_BYTE_VIEWS
    group.view = (views[id / 4u] >> (8u * (id % 4u))) & 255u;
#else
    group.view = views[id];
#endif
    return group;
#else
    return table[id];
#endif
}

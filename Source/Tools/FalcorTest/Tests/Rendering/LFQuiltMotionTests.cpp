// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include <cmath>
#include <limits>

namespace Falcor
{
namespace
{
uint32_t quiltAddress(LFParams p, uint32_t view, uint2 local)
{
    uint2 pixel = uint2(view % p.quiltGrid.x, p.quiltGrid.y - 1 - view / p.quiltGrid.x) * (p.frameDim / p.quiltGrid) + local;
    return pixel.y * p.frameDim.x + pixel.x;
}
void dispatch(GPUUnitTestContext& ctx, LFParams p, LFCameraSnapshot camera,
    const std::vector<uint32_t>& ids, const std::vector<float4>& points)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFQuiltMotionTests.cs.slang", "main", sg->getDefines(), SlangCompilerFlags::FloatingPointModePrecise);
    ctx["gLF"]["params"].setBlob(p);
    ctx["gLF"]["previousCamera"].setBlob(camera);
    ctx["gIDs"] = ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t), uint32_t(ids.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, ids.data());
    ctx["gPoints"] = ctx.getDevice()->createStructuredBuffer(sizeof(float4), uint32_t(points.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, points.data());
    ctx["gCount"] = uint32_t(ids.size());
    ctx.allocateStructuredBuffer("result", uint32_t(ids.size()));
    ctx.allocateStructuredBuffer("donors", uint32_t(ids.size()));
    ctx.runProgram(uint3(uint32_t(ids.size()), 1, 1));
}
}

GPU_TEST(LightFieldQuiltMotionProjection)
{
    LFParams p; p.representation = 2; p.filter = 0; p.frameDim = uint2(352, 144); p.viewSpacing = .018f;
    const uint2 tile = p.frameDim / p.quiltGrid;
    const uint2 locals[] = {uint2(0), uint2(17, 11), tile - uint2(1)};
    // Independent off-axis pinhole projection oracle, including depth-changing
    // object motion, camera translation/rotation/FOV, both view orders, misses.
    for (uint32_t reverse : {0u, 1u}) for (uint32_t rotated : {0u, 1u}) for (uint32_t hit : {0u, 1u})
    {
        p.reverseViews = reverse;
        LFCameraSnapshot c = {};
        c.origin = rotated ? float3(.12f, -.05f, .03f) : float3(0);
        c.w = rotated ? normalize(float3(.1f, .04f, -1.f)) : float3(0, 0, -1);
        c.u = normalize(cross(c.w, float3(0, 1, 0))) * .8f;
        c.v = normalize(cross(c.u, c.w)) * .6f;
        std::vector<uint32_t> ids, expected;
        std::vector<float4> points;
        std::vector<float2> motions;
        for (uint32_t view = 0; view < 66; ++view) for (auto local : locals)
        {
            float baseline = (float(view) - 32.5f) * (reverse ? -p.viewSpacing : p.viewSpacing);
            float2 ndc = (float2(local) + .5f) / float2(tile) * float2(2, -2) + float2(-1, 1);
            float3 ray = float3(ndc.x * .8f - baseline / p.convergenceDistance, ndc.y * .6f, -1);
            float3 point = hit ? float3(baseline, 0, 0) + ray * (2.f + .01f * float(view)) + float3(.07f, -.025f, .08f) : ray;
            float3 d = hit ? point - c.origin - normalize(c.u) * baseline : point;
            float depth = dot(d, normalize(c.w));
            float2 uv = float2((dot(d, normalize(c.u)) / depth + baseline / p.convergenceDistance) / length(c.u),
                dot(d, normalize(c.v)) / depth / length(c.v)) * float2(.5f, -.5f) + .5f;
            float2 xy = uv * float2(tile) - .5f;
            ids.push_back(quiltAddress(p, view, local)); points.emplace_back(point, float(hit));
            motions.push_back(uv - (float2(local) + .5f) / float2(tile));
            int2 rounded(int(std::round(xy.x)), int(std::round(xy.y)));
            expected.push_back(all(xy >= -.5f) && all(xy < float2(tile) - .5f) && all(rounded >= 0) && all(rounded < int2(tile)) ?
                quiltAddress(p, view, uint2(rounded)) : ~0u);
        }
        dispatch(ctx, p, c, ids, points);
        auto results = ctx.readBuffer<float4>("result");
        auto donors = ctx.readBuffer<uint32_t>("donors");
        for (size_t i = 0; i < ids.size(); ++i)
        {
            EXPECT_LT(std::abs(results[i].x - motions[i].x), 2e-6f) << "sample " << i;
            EXPECT_LT(std::abs(results[i].y - motions[i].y), 2e-6f) << "sample " << i;
            EXPECT_EQ(donors[i], expected[i]) << "sample " << i;
        }
    }
}

GPU_TEST(LightFieldQuiltMotionInvalid)
{
    LFParams p; p.representation = 2; p.filter = 0; p.frameDim = uint2(352, 144);
    LFCameraSnapshot c = {}; c.u = float3(1, 0, 0); c.v = float3(0, 1, 0); c.w = float3(0, 0, -1);
    float baseline = -.5f * p.viewSpacing; // view 32
    float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float4> points = {float4(baseline, 0, 1, 1), float4(baseline, 0, 0, 1),
        float4(nan, 0, -1, 1), float4(0, 0, 0, 0), float4(0, 0, 1, 0), float4(100, 0, -1, 1)};
    std::vector<uint32_t> ids(points.size(), quiltAddress(p, 32, uint2(16, 12)));
    dispatch(ctx, p, c, ids, points);
    auto donors = ctx.readBuffer<uint32_t>("donors");
    for (size_t i = 0; i < donors.size(); ++i) EXPECT_EQ(donors[i], ~0u) << "sample " << i;
}
}

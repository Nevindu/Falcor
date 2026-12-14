// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include <cmath>
#include <limits>
#include <algorithm>

namespace Falcor
{
namespace
{
struct TemporalMotionInput { float4 originView, directionHit, point; };
void dispatchMotion(GPUUnitTestContext& ctx, LFParams p, LFCameraSnapshot previous, const std::vector<TemporalMotionInput>& inputs)
{
    auto sg = SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFTemporalMotionTests.cs.slang","main",sg->getDefines(),SlangCompilerFlags::FloatingPointModePrecise);
    sg->bindShaderData(ctx.vars().getRootVar());
    ctx["gLF"]["params"].setBlob(p); ctx["gLF"]["previousCamera"].setBlob(previous);
    ctx["gCount"] = uint32_t(inputs.size());
    ctx["inputs"] = ctx.getDevice()->createStructuredBuffer(sizeof(TemporalMotionInput),uint32_t(inputs.size()),ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,inputs.data());
    ctx.allocateStructuredBuffer("result",uint32_t(inputs.size()));
    ctx.runProgram(uint3(uint32_t(inputs.size()),1,1));
}
}

CPU_TEST(LightFieldTemporalGeneralCameraPolicy)
{
    LightField lf; LightField::Options o;
    o.representation = "DirectInterlaced"; o.interlacedViewMode = "DiscreteNominal";
    o.repurposing = false; o.temporalLookup = "ReducedLattice";
    auto camera = Camera::create();
    camera->setPosition(float3(0)); camera->setTarget(float3(0,0,-1));
    lf.setOptions(o); lf.beginFrame(uint2(320,240),*camera); lf.endFrame();
    camera->setPosition(float3(0,.1f,0)); camera->setTarget(float3(0,.1f,-1));
    lf.beginFrame(uint2(320,240),*camera); EXPECT_FALSE(lf.temporalCameraCompatible());
    o.temporalCameraMotion = "General"; lf.setOptions(o); lf.beginFrame(uint2(320,240),*camera); lf.endFrame();
    for (float3 position : {float3(.1f,.2f,.3f),float3(-.2f,-.1f,-.3f)})
    {
        camera->setPosition(position); camera->setTarget(position+float3(.2f,.1f,-1));
        camera->setUpVector(float3(.2f,1,0)); lf.beginFrame(uint2(320,240),*camera);
        EXPECT_TRUE(lf.temporalCameraCompatible()); EXPECT_FALSE(lf.horizontalMotion()); lf.endFrame();
    }
    camera->setFocalLength(camera->getFocalLength()*1.1f);
    lf.beginFrame(uint2(320,240),*camera); EXPECT_FALSE(lf.temporalCameraCompatible());
}

GPU_TEST(LightFieldTemporalGeneralProjection)
{
    LFParams p; p.representation = 1; p.interlacedViewMode = 1; p.frameDim = uint2(320,240); p.viewSpacing = .018f;
    for (uint32_t pose = 0; pose < 8; ++pose)
    {
        // Separate x/y/z translation and yaw/pitch/roll, then a combined pose.
        float yaw = pose == 4 || pose == 7 ? .13f : 0.f;
        float pitch = pose == 5 || pose == 7 ? -.09f : 0.f;
        float roll = pose == 6 || pose == 7 ? .17f : 0.f;
        LFCameraSnapshot c = {};
        c.origin = float3(pose == 1 || pose == 7 ? .08f : 0.f,pose == 2 || pose == 7 ? .06f : 0.f,pose == 3 || pose == 7 ? .12f : 0.f);
        float3 forward(std::sin(yaw)*std::cos(pitch),std::sin(pitch),-std::cos(yaw)*std::cos(pitch));
        float3 right = normalize(cross(forward,float3(0,1,0))), up = normalize(cross(right,forward));
        c.u = (right*std::cos(roll)+up*std::sin(roll))*.8f;
        c.v = (up*std::cos(roll)-right*std::sin(roll))*.6f; c.w = forward;
        right = normalize(c.u); up = normalize(c.v);
        std::vector<TemporalMotionInput> inputs; std::vector<float4> expected;
        for (bool hit : {false,true}) for (float distance : {.5f,2.f,10.f})
        for (float view : {-32.5f,0.f,32.5f}) for (float horizontal : {-.3f,0.f,.3f})
        {
            float3 origin(view*p.viewSpacing,0,0), direction = normalize(float3(horizontal,.12f,-1));
            float3 point = origin+distance*direction;
            inputs.push_back({float4(origin,view),float4(direction,hit ? 1.f : 0.f),float4(point,0)});
            // Independent camera-space off-axis pinhole oracle. Compute focal
            // plane coordinates directly, without calling rayToSample().
            double dx = dot(direction,right), dy = dot(direction,up), dz = dot(direction,forward);
            double px = dot(point-c.origin,right), py = dot(point-c.origin,up), pz = dot(point-c.origin,forward);
            double u = hit ? px-dx*pz/dz : double(view)*p.viewSpacing;
            u = std::clamp(u,-32.5*double(p.viewSpacing),32.5*double(p.viewSpacing));
            double fx = u+(hit ? (px-u)/pz : dx/dz)*p.convergenceDistance;
            double fy = (hit ? py/pz : dy/dz)*p.convergenceDistance;
            double nx = fx/p.convergenceDistance/length(c.u), ny = fy/p.convergenceDistance/length(c.v);
            float3 q(float((nx*.5+.5)*3*p.frameDim.x-.5),float((.5-ny*.5)*p.frameDim.y-.5),float(u/p.viewSpacing));
            bool valid = dz > 1e-6 && (!hit || pz > 1e-6) && q.x >= -.5f && q.y >= -.5f &&
                q.x < 3*p.frameDim.x-.5f && q.y < p.frameDim.y-.5f;
            expected.emplace_back(q,valid ? 1.f : 0.f);
        }
        dispatchMotion(ctx,p,c,inputs);
        auto results = ctx.readBuffer<float4>("result");
        for (size_t i = 0; i < results.size(); ++i)
        {
            EXPECT_EQ(results[i].w,expected[i].w) << "pose=" << pose << " input=" << i;
            if (expected[i].w != 0.f)
            {
                EXPECT_LT(length(float2(results[i].x,results[i].y)-float2(expected[i].x,expected[i].y)),5e-4f);
                EXPECT_LT(std::abs(results[i].z-expected[i].z),1e-4f);
            }
        }
    }
}

GPU_TEST(LightFieldTemporalGeneralInvalid)
{
    LFParams p; p.representation = 1; p.interlacedViewMode = 1; p.frameDim = uint2(320,240);
    LFCameraSnapshot c = {}; c.u = float3(.8f,0,0); c.v = float3(0,.6f,0); c.w = float3(0,0,-1);
    float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<TemporalMotionInput> inputs = {
        {float4(0),float4(0,0,0,0),float4(0)},
        {float4(0),float4(1,0,0,0),float4(0)},
        {float4(0),float4(0,0,1,0),float4(0)},
        {float4(0),float4(0,0,-1,1),float4(0,0,1,0)},
        {float4(0),float4(0,0,-1,1),float4(nan,0,-1,0)},
        {float4(0),float4(0,0,-1,1),float4(100,0,-1,0)},
        {float4(nan,0,0,0),float4(0,0,-1,0),float4(0)}
    };
    dispatchMotion(ctx,p,c,inputs);
    auto results = ctx.readBuffer<float4>("result");
    for (auto r : results) EXPECT_EQ(r.w,0.f);
    c.u = float3(0); dispatchMotion(ctx,p,c,inputs);
    results = ctx.readBuffer<float4>("result");
    for (auto r : results) EXPECT_EQ(r.w,0.f);
}
}

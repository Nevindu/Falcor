// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "ReSTIRPathTracing/ReSTIRPathTracing.h"
#include "Scene/SceneBuilder.h"
#include "Utils/Sampling/SampleGenerator.h"
#include "Core/API/QueryHeap.h"
#include "Core/API/GFXAPI.h"
#include <cmath>
#include <limits>
#include <random>
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>

namespace Falcor
{
static_assert(sizeof(LFTemporalLatticeData) == 96);
namespace
{
LightField::Options latticeOptions()
{
    LightField::Options o;
    o.representation = "DirectInterlaced"; o.interlacedViewMode = "DiscreteNominal";
    o.repurposing = false; o.temporalLookup = "ReducedLattice";
    return o;
}
}

CPU_TEST(LightFieldTemporalLatticeOptions)
{
    LightField lf;
    auto o = latticeOptions(); lf.setOptions(o);
    EXPECT_EQ(lf.getTemporalLattice().valid,1u);
    EXPECT_EQ(lf.getTemporalLattice().refineProfile,1u);
    EXPECT_EQ(lf.getTemporalLattice().allChannels,0u);
    o.temporalProfileRefinement = false; lf.setOptions(o);
    EXPECT_EQ(lf.getTemporalLattice().refineProfile,0u);
    o.temporalProfileRefinement = true; lf.setOptions(o);
    auto bad = o; bad.interlacedViewMode = "Continuous"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.repurposing = true; EXPECT_THROW(lf.setOptions(bad));
    o.interlacedReuseTarget = "LuminanceRGB"; o.reuseSchedule = "Direct"; lf.setOptions(o);
    EXPECT_EQ(lf.getOptions().interlacedReuseTarget,"LuminanceRGB");
    EXPECT_EQ(lf.getTemporalLattice().valid,1u);
    EXPECT_EQ(lf.getTemporalLattice().allChannels,1u);
    bad = o; bad.filter = "Gaussian"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.temporalLatticeMetric = "Invalid"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.temporalAngularSigma = 0.f; EXPECT_THROW(lf.setOptions(bad));
    o.temporalCameraMotion = "General"; lf.setOptions(o);
    o.temporalLookup = "Exhaustive"; lf.setOptions(o);
    o.temporalLookup = "ExhaustiveSpatialAngular"; lf.setOptions(o);
    bad = o; bad.repurposing = true; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.temporalCameraMotion = "Invalid"; EXPECT_THROW(lf.setOptions(bad));
    o = latticeOptions(); o.temporalLatticeMetric = "SSATSpatialAngular"; o.temporalCameraMotion = "General";
    o.temporalSpatialSigma = 6.f; o.temporalAngularSigma = 1.f;
    o.interlacedReuseTarget = "LuminanceRGB"; o.reuseSchedule = "Direct"; lf.setOptions(o);
    EXPECT_EQ(lf.getTemporalLattice().metric,2u);
    EXPECT_EQ(lf.getTemporalLattice().allChannels,1u);
    EXPECT_EQ(lf.getTemporalLattice().refineProfile,0u);
    const auto restored = deserializeFromProperties<LightField::Options>(serializeToProperties(o));
    EXPECT_EQ(restored.temporalLookup,o.temporalLookup);
    EXPECT_EQ(restored.temporalLatticeMetric,o.temporalLatticeMetric);
    EXPECT_EQ(restored.temporalCameraMotion,o.temporalCameraMotion);
    EXPECT_EQ(restored.temporalProfileRefinement,o.temporalProfileRefinement);
    EXPECT_EQ(restored.interlacedReuseTarget,o.interlacedReuseTarget);
    o.interlacedReuseTarget = "OwningChannel"; lf.setOptions(o);
    EXPECT_EQ(lf.getTemporalLattice().allChannels,0u);
    LightField::Options defaults;
    EXPECT_EQ(defaults.temporalLookup,"Exhaustive");
    EXPECT_EQ(defaults.temporalCameraMotion,"Horizontal");
}

CPU_TEST(LightFieldTemporalLatticePrecompute)
{
    for (uint32_t metric : {0u,1u,2u}) for (uint32_t reverse : {0u,1u})
    for (float tilt : {.150359f,-.18f,0.f}) for (float angular : {.25f,.5f,2.f})
    for (bool allChannels : {false,true})
    {
        LFParams p; p.reverseViews = reverse; p.tanTilt = tilt;
        p.filterRow2.x *= reverse ? -1.f : 1.f; p.filterRow2.y *= reverse ? -1.f : 1.f;
        auto data = LightField::buildTemporalLattice(p,metric,float2(3.f,angular),allChannels);
        EXPECT_EQ(data.allChannels,allChannels ? 1u : 0u);
        int2 b0(data.basis.x,data.basis.y), b1(data.basis.z,data.basis.w);
        EXPECT_EQ(std::abs(b0.x*b1.y-b0.y*b1.x),1);
        auto transformed = [&](int2 n) {
            double x = (allChannels ? 1. : 3.)*n.x, y = n.y;
            double v = (reverse ? -1. : 1.)*p.viewCount/p.lineCount*(x+3.*p.tanTilt*y);
            if (metric) { x /= metric == 1 ? 9. : 3.; y /= 3.; v /= angular; }
            else
            {
                x /= p.filterRow0.x;
                y = (y-p.filterRow1.x*x)/p.filterRow1.y;
                v = (v-p.filterRow2.x*x-p.filterRow2.y*y)/p.filterRow2.z;
            }
            return std::array<double,3>{x,y,v};
        };
        auto x = transformed(b0), y = transformed(b1);
        auto dot3 = [](auto a, auto b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; };
        EXPECT_LE(dot3(x,x),dot3(y,y)*(1.+1e-10));
        EXPECT_LE(std::abs(dot3(x,y)),.5*dot3(x,x)*(1.+1e-10));
        float2 n(13.f,19.f);
        float2 k(dot(float2(data.inverseBasis.x,data.inverseBasis.y),n),dot(float2(data.inverseBasis.z,data.inverseBasis.w),n));
        EXPECT_LT(length(float2(b0)*k.x+float2(b1)*k.y-n),1e-4f);
    }
    LightField lf; auto o = latticeOptions(); lf.setOptions(o);
    auto before = lf.getTemporalLattice();
    o.temporalLatticeMetric = "SpatialAngular"; lf.setOptions(o);
    EXPECT_EQ(lf.getTemporalLattice().metric,1u);
    EXPECT_TRUE(any(lf.getTemporalLattice().projection != before.projection));
    before = lf.getTemporalLattice(); o.temporalAngularSigma = 2.f; lf.setOptions(o);
    EXPECT_TRUE(any(lf.getTemporalLattice().projection != before.projection));
    // Exact Gauss half-integer tie: both choices are reduced, so terminate.
    LFParams tie; tie.viewCount = 1; tie.filterRow0 = float3(3,0,0);
    tie.filterRow1 = float3(-.5f,1,0); tie.filterRow2 = float3(0,0,1);
    EXPECT_EQ(LightField::buildTemporalLattice(tie,0,float2(1)).valid,1u);
}

GPU_TEST(LightFieldTemporalReducedLattice)
{
    auto sg = SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFTemporalLatticeTests.cs.slang","main",sg->getDefines(),SlangCompilerFlags::FloatingPointModePrecise);
    sg->bindShaderData(ctx.vars().getRootVar());
    for (uint32_t reverse : {0u,1u}) for (uint32_t metric : {0u,1u,2u}) for (float angular : {.5f,1.f,2.f})
    for (uint32_t refinement : {0u,1u})
    for (bool allChannels : {false,true})
    {
        if (metric != 0 && refinement == 1) continue;
        LFParams p; p.representation = 1; p.interlacedViewMode = 1; p.frameDim = uint2(1440,2560);
        p.reverseViews = reverse;
        p.filterRow2.x *= reverse ? -1.f : 1.f; p.filterRow2.y *= reverse ? -1.f : 1.f;
        const float2 sigma(metric == 2 ? 6.f : 3.f,angular);
        auto data = LightField::buildTemporalLattice(p,metric,sigma,allChannels);
        data.refineProfile = refinement;
        std::vector<float4> queries;
        // Cardinal corners/interior, then arbitrary queries and phase/view-bin seams.
        for (uint32_t c = 0; c < 3; ++c) for (auto xy : {float2(0),float2(1439,2559),float2(731,1193)})
            queries.emplace_back(xy.x,xy.y,0.f,float(c+3));
        if (allChannels) for (uint32_t c = 0; c < 3; ++c)
        {
            // Different physical carrier, exact and non-cardinal queries.
            queries.emplace_back(731.f,1193.f,0.f,float(c+6));
            queries.emplace_back(731.f,1193.f,0.f,float(c+9));
        }
        std::mt19937 rng(1977);
        std::uniform_real_distribution<float> unit(0.f,1.f);
        for (uint32_t i = 0; i < 2048; ++i)
        {
            float x = unit(rng)*4319.f, y = unit(rng)*2559.f, v = (unit(rng)-.5f)*65.f;
            if (i%4 == 0) x = i%8 == 0 ? .01f : 4318.99f;
            if (i%4 == 1) y = i%8 == 1 ? .01f : 2558.99f;
            if (i%4 == 2)
            {
                float phi = float(i%67)/66.f;
                float period = std::floor((x+3.f*p.tanTilt*y-p.offset)/p.lineCount);
                x = p.lineCount*(period+phi)-3.f*p.tanTilt*y+p.offset;
                x = std::nextafter(x,i%8 == 2 ? 0.f : 10000.f);
            }
            queries.emplace_back(x,y,v,float(i%3));
        }
        const size_t invalidStart = queries.size();
        queries.emplace_back(std::numeric_limits<float>::quiet_NaN(),0,0,0);
        queries.emplace_back(1e30f,0,0,1);
        queries.emplace_back(0,0,std::numeric_limits<float>::infinity(),2);
        ctx["gLF"]["params"].setBlob(p); ctx["gLattice"].setBlob(data); ctx["gSigma"] = sigma;
        ctx["gCount"] = uint32_t(queries.size());
        ctx["queries"] = ctx.getDevice()->createStructuredBuffer(sizeof(float4),uint32_t(queries.size()),ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,queries.data());
        ctx.allocateStructuredBuffer("result",uint32_t(queries.size()));
        ctx.allocateStructuredBuffer("scores",uint32_t(queries.size()));
        ctx.runProgram(uint3(uint32_t(queries.size()),1,1));
        auto result = ctx.readBuffer<uint4>("result"); auto scores = ctx.readBuffer<float2>("scores");
        uint32_t agree = 0, missing = 0, totalChecks = 0, maxChecks = 0; std::vector<float> regret;
        for (size_t i = 0; i < result.size(); ++i)
        {
            EXPECT_EQ(result[i].w,0u) << "query=" << i;
            if (i >= invalidStart) { EXPECT_EQ(result[i].x,~0u); continue; }
            totalChecks += result[i].y; maxChecks = std::max(maxChecks,result[i].y);
            if (result[i].x == result[i].z) ++agree;
            if (result[i].x == ~0u) ++missing;
            else regret.push_back(scores[i].x-scores[i].y);
        }
        std::sort(regret.begin(),regret.end());
        EXPECT_FALSE(regret.empty());
        if (!regret.empty()) fmt::print("ReducedLattice reverse={} metric={} sigmaU={} refine={} allChannels={}: {}/{} exact, {} empty, p95 excess score={}, checks mean={} max={}\n",
            reverse,metric,angular,refinement,allChannels,agree,invalidStart,missing,regret[size_t(.95*(regret.size()-1))],double(totalChecks)/invalidStart,maxChecks);
    }
}

GPU_TEST(LightFieldTemporalProfileRefinement)
{
    auto sg = SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFTemporalLatticeTests.cs.slang","main",sg->getDefines(),SlangCompilerFlags::FloatingPointModePrecise);
    sg->bindShaderData(ctx.vars().getRootVar());
    for (uint32_t variant = 0; variant < 6; ++variant)
    {
        LFParams p; p.representation = 1; p.interlacedViewMode = 1; p.frameDim = uint2(1440,2560);
        p.reverseViews = variant%2;
        if (variant == 2) p.frameDim = uint2(31,29);
        if (variant == 3) p.frameDim = uint2(3840,2160);
        if (variant == 4) p.tanTilt = -.18f;
        if (variant == 5) { p.viewCount = 48; p.lineCount = 21.7f; p.tanTilt = 0; p.offset = -3.25f; }
        const float slope = (p.reverseViews ? -1.f : 1.f)*float(p.viewCount)/p.lineCount;
        if (variant >= 4) p.filterRow2 = float3(slope*p.filterRow0.x,slope*3.f*p.tanTilt*p.filterRow1.y,p.filterRow2.z);
        else { p.filterRow2.x *= p.reverseViews ? -1.f : 1.f; p.filterRow2.y *= p.reverseViews ? -1.f : 1.f; }
        const float2 sigma(3,.5f);
        auto data = LightField::buildTemporalLattice(p,0,sigma);
        std::mt19937 rng(8191+variant); std::uniform_real_distribution<float> unit(0,1);
        std::vector<float4> queries;
        for (uint32_t i = 0; i < 32768; ++i)
        {
            float x = unit(rng)*(3.f*p.frameDim.x-1.f), y = unit(rng)*(p.frameDim.y-1.f);
            float v = (unit(rng)-.5f)*(p.viewCount-1.f);
            if (i%8 == 0) x = i%16 == 0 ? -.49f : 3.f*p.frameDim.x-.51f;
            if (i%8 == 1) y = i%16 == 1 ? -.49f : p.frameDim.y-.51f;
            if (i%8 == 2 || i%8 == 3)
            {
                float branch = std::floor((x+3.f*p.tanTilt*y-p.offset)/p.lineCount);
                float phase = i%8 == 2 ? 0.f : float(i%p.viewCount)/p.viewCount;
                x = p.lineCount*(branch+phase)-3.f*p.tanTilt*y+p.offset;
                x = std::clamp(std::nextafter(x,i%16 < 8 ? -10000.f : 100000.f),-.49f,3.f*p.frameDim.x-.51f);
            }
            queries.emplace_back(x,y,v,float(i%3));
        }
        ctx["gLF"]["params"].setBlob(p); ctx["gLattice"].setBlob(data); ctx["gSigma"] = sigma;
        ctx["gCount"] = uint32_t(queries.size());
        ctx["queries"] = ctx.getDevice()->createStructuredBuffer(sizeof(float4),uint32_t(queries.size()),ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,queries.data());
        ctx.allocateStructuredBuffer("result",uint32_t(queries.size())); ctx.allocateStructuredBuffer("scores",uint32_t(queries.size()));
        ctx.runProgram(uint3(uint32_t(queries.size()),1,1));
        auto result = ctx.readBuffer<uint4>("result"); uint32_t total = 0, maximum = 0, failures = 0;
        for (size_t i = 0; i < result.size(); ++i)
        {
            failures += uint32_t(result[i].w != 0 || result[i].x == ~0u);
            total += result[i].y; maximum = std::max(maximum,result[i].y);
            EXPECT_EQ(result[i].w,0u) << "variant=" << variant << " query=" << i;
            EXPECT_NE(result[i].x,~0u);
        }
        fmt::print("Profile refinement variant={} queries={} failures={} checks mean={} max={}\n",variant,result.size(),failures,double(total)/result.size(),maximum);
    }
}

// Isolated compute microbenchmark: no scene, tracing, reservoir IO, or rendering.
// Set LF_TEMPORAL_LOOKUP_PROFILE to an allocated benchmark directory on D:.
GPU_TEST(LightFieldTemporalLookupProfile)
{
    auto destination = getEnvironmentVariable("LF_TEMPORAL_LOOKUP_PROFILE");
    if (!destination) return;
    const std::filesystem::path folder(*destination);
    FALCOR_CHECK(std::filesystem::is_directory(folder),"Allocate the lookup profile output directory first");
    auto sg = SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM);
    LFParams p; p.representation = 1; p.interlacedViewMode = 1; p.frameDim = uint2(1440,2560);
    const float2 sigma(3,.5f); auto data = LightField::buildTemporalLattice(p,0,sigma);
    const uint32_t count = 65536, work = 1048576;
    auto render = ctx.getRenderContext();
    auto timestamps = QueryHeap::create(ctx.getDevice(),QueryHeap::Type::Timestamp,12);
    auto readback = ctx.getDevice()->createBuffer(12u*sizeof(uint64_t),ResourceBindFlags::None,MemoryType::ReadBack);
    std::ofstream timing(folder/"timing.csv"); timing << std::setprecision(12) << "workload,arm,queries,block,position,batch,ms\n";
    for (uint32_t workload = 0; workload < 2; ++workload)
    {
        const std::string label = workload == 0 ? "independent" : "near-center";
        std::mt19937 rng(6449); std::uniform_real_distribution<float> unit(0,1); std::vector<float4> input;
        for (uint32_t i = 0; i < count; ++i)
        {
            float x = unit(rng)*4319.f, y = unit(rng)*2559.f, v = (unit(rng)-.5f)*65.f;
            if (workload == 1)
            {
                uint32_t px = std::min(uint32_t(x)/3u,1439u), py = uint32_t(y), c = i%3;
                float tilt = float(double(3u*py)*double(p.tanTilt));
                float sum = float(double(3u*px+c)+double(tilt));
                float num = float(double(sum)-double(p.offset));
                float raw = float(double(num)/double(p.lineCount));
                v = std::floor(float(double(p.viewCount)*double(raw-std::floor(raw))))-32.5f;
                x = float(3u*px+c)+(unit(rng)-.5f)*3.f; y = float(py)+unit(rng)-.5f;
                v = std::clamp(v+(unit(rng)-.5f)*4.f,-32.5f,32.5f);
            }
            input.emplace_back(x,y,v,float(i%3));
        }
        std::ofstream fixture(folder/(label+".queries.f32"),std::ios::binary);
        fixture.write(reinterpret_cast<const char*>(input.data()),input.size()*sizeof(float4));
        FALCOR_CHECK(fixture.good(),"Cannot save lookup fixture");
        auto inputBuffer = ctx.getDevice()->createStructuredBuffer(sizeof(float4),count,ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,input.data());
        struct Kernel { const char* name; ref<ComputeState> state; ref<ProgramVars> vars; ref<Buffer> ids; };
        std::vector<Kernel> kernels;
        for (uint32_t mode = 0; mode < 3; ++mode)
        {
            auto defines = sg->getDefines(); defines.add("LOOKUP_PROFILE_MODE",std::to_string(mode));
            ctx.createProgram("Tests/Rendering/LFTemporalLatticeTests.cs.slang","profileLookup",defines);
            ctx["gLF"]["params"].setBlob(p); ctx["gLattice"].setBlob(data); ctx["gSigma"] = sigma;
            ctx["gCount"] = count; ctx["gWorkCount"] = work; ctx["queries"] = inputBuffer;
            auto ids = ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t),work,ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess);
            ctx["timedIDs"] = ids;
            auto state = ComputeState::create(ctx.getDevice()); state->setProgram(ref<Program>(ctx.getProgram()));
            kernels.push_back({mode == 0 ? "seed12" : mode == 1 ? "refined" : "exhaustive",state,ref<ProgramVars>(ctx.getVars()),ids});
        }
        auto dispatch = [&](Kernel& kernel) { render->dispatch(kernel.state.get(),kernel.vars.get(),uint3(1024,work/65536,1)); };
        auto start = std::chrono::steady_clock::now();
        do { for (auto& kernel : kernels) dispatch(kernel); render->submit(true); }
        while (std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count() < 1.);
        const uint32_t batch = 2;
        for (uint32_t block = 0; block < 12; ++block)
        {
            for (uint32_t pos = 0; pos < 6; ++pos)
            {
                uint32_t arm = ((pos < 3 ? pos : 5-pos)+block)%3;
                render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(timestamps->getGfxQueryPool(),2*pos);
                for (uint32_t b = 0; b < batch; ++b) dispatch(kernels[arm]);
                render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(timestamps->getGfxQueryPool(),2*pos+1);
            }
            render->getLowLevelData()->getResourceCommandEncoder()->resolveQuery(timestamps->getGfxQueryPool(),0,12,readback->getGfxBufferResource(),0);
            render->submit(true); uint64_t ticks[12]; readback->getBlob(ticks,0,sizeof(ticks));
            for (uint32_t pos = 0; pos < 6; ++pos)
            {
                uint32_t arm = ((pos < 3 ? pos : 5-pos)+block)%3;
                EXPECT_GT(ticks[2*pos+1],ticks[2*pos]);
                double ms = double(ticks[2*pos+1]-ticks[2*pos])*ctx.getDevice()->getGpuTimestampFrequency()/batch;
                timing << label << ',' << kernels[arm].name << ',' << work << ',' << block << ',' << pos << ',' << batch << ',' << ms << '\n';
            }
            timing.flush();
        }
        // Check outputs from the timed compilation, not just the precise-mode test.
        std::array<std::vector<uint32_t>,3> results;
        auto idReadback = ctx.getDevice()->createBuffer(work*sizeof(uint32_t),ResourceBindFlags::None,MemoryType::ReadBack);
        for (uint32_t arm = 0; arm < 3; ++arm)
        {
            results[arm].resize(work); render->copyBufferRegion(idReadback.get(),0,kernels[arm].ids.get(),0,work*sizeof(uint32_t));
            render->submit(true); idReadback->getBlob(results[arm].data(),0,work*sizeof(uint32_t));
            std::ofstream output(folder/(label+"-"+kernels[arm].name+".ids.u32"),std::ios::binary);
            output.write(reinterpret_cast<const char*>(results[arm].data()),count*sizeof(uint32_t));
            FALCOR_CHECK(output.good(),"Cannot save timed lookup IDs");
        }
        uint32_t seedMatch = 0, refinedMatch = 0;
        for (uint32_t i = 0; i < work; ++i)
        {
            seedMatch += uint32_t(results[0][i] == results[2][i]);
            refinedMatch += uint32_t(results[1][i] == results[2][i]);
        }
        fmt::print("Timed lookup {}: seed agreement={}/{} refined agreement={}/{}\n",label,seedMatch,work,refinedMatch,work);
        EXPECT_EQ(refinedMatch,work);
    }
    FALCOR_CHECK(timing.good(),"Cannot save lookup timings");
}

GPU_TEST(LightFieldTemporalPipelineCompile)
{
    // Compile the actual collect/shift/merge entries, including reflection and
    // GPU kernels. No scene rendering or temporal transport is dispatched here.
    auto scene = SceneBuilder(ctx.getDevice(),Settings{}).getScene();
    auto sg = SampleGenerator::create(ctx.getDevice(),SAMPLE_GENERATOR_TINY_UNIFORM);
    DefineList owner = sg->getDefines(); owner.add(scene->getSceneDefines());
    for (const char* name : {"USE_VIEW_DIR","ADJUST_SHADING_NORMALS","USE_NEE","USE_MIS","USE_RUSSIAN_ROULETTE",
        "USE_RTXDI","USE_ALPHA_TEST","USE_LIGHTS_IN_DIELECTRIC_VOLUMES","DISABLE_CAUSTICS","PRIMARY_LOD_MODE",
        "USE_NRD_DEMODULATION","COLOR_FORMAT","MIS_HEURISTIC","USE_LIGHT_TILE_RIS","OUTPUT_DELTA_MOTION_VECTORS",
        "USE_ENV_LIGHT","USE_ANALYTIC_LIGHTS","USE_EMISSIVE_LIGHTS","USE_CURVES","USE_SDF_GRIDS","USE_HAIR_MATERIAL",
        "OUTPUT_GUIDE_DATA","OUTPUT_NRD_DATA","OUTPUT_NRD_ADDITIONAL_DATA","USE_SER","HIT_INFO_USE_COMPRESSION",
        "LIGHT_SAMPLE_ENV_INDEX_BITS","LIGHT_SAMPLE_ENV_POSITION_BITS","LIGHT_SAMPLE_EMISSIVE_INDEX_BITS",
        "LIGHT_SAMPLE_EMISSIVE_POSITION_BITS","LIGHT_SAMPLE_ANALYTIC_INDEX_BITS","LIGHT_SAMPLE_ANALYTIC_POSITION_BITS",
        "USE_EMISSIVE_TEXTURE_FOR_SAMPLING","USE_EMISSIVE_TEXTURE_FOR_SHADING","USE_LOCAL_EMISSIVE_TRIANGLES",
        "LF_PRIMARY_GAUSSIAN_LHS4","LF_ANCHOR_RGB_COPY","GBUFFER_ADJUST_SHADING_NORMALS","LF_INITIAL_RIS_CHANNEL",
        "LF_SEPARATE_PRIMARY_EMISSION","_EMISSIVE_LIGHT_SAMPLER_TYPE"}) owner.add(name,"0");
    for (const char* name : {"USE_LIGHT_FIELD","USE_RESTIRPT","USE_BSDF_SAMPLING","SAMPLES_PER_PIXEL",
        "LIGHT_TILE_COUNT","LIGHT_TILE_SIZE","SCREEN_TILE_SIZE","INITIAL_LIGHT_SAMPLE_COUNT"}) owner.add(name,"1");
    for (const char* name : {"MAX_SURFACE_BOUNCES","MAX_DIFFUSE_BOUNCES","MAX_SPECULAR_BOUNCES","MAX_TRANSMISSON_BOUNCES"}) owner.add(name,"3");
    owner.add("MIS_POWER_EXPONENT","2.0"); owner.add("INTERIOR_LIST_SLOT_COUNT","4");
    LightField lf; auto options = latticeOptions();
    options.temporalLatticeMetric = "SSATSpatialAngular";
    options.temporalSpatialSigma = 6.f; options.temporalAngularSigma = 1.f;
    options.interlacedReuseTarget = "LuminanceRGB";
    options.temporalCameraMotion = "General";
    lf.setOptions(options);
    ReSTIRPathTracing::Options restirOptions; restirOptions.useTemporalResampling = true;
    restirOptions.useAreaReservoirs = false;
    ReSTIRPathTracing restir(scene,owner,restirOptions,&lf);
    TypeConformanceList conformances; scene->getTypeConformances(conformances);
    for (uint32_t rgb : {0u,1u}) for (uint32_t general : {0u,1u}) for (uint32_t split : {0u,1u})
    for (const char* entry : {"localizeHistory","lookupHistory","collectHistory","shiftHistory","gatherHistory"})
    {
        if (!split && (std::string(entry) == "localizeHistory" || std::string(entry) == "lookupHistory")) continue;
        auto defines = owner; defines.add(restir.getDefines());
        defines.add("LF_INTERLACED_RGB_REUSE",std::to_string(rgb));
        defines.add("LF_TEMPORAL_LOOKUP","6"); defines.add("LF_TEMPORAL_GENERAL_MOTION",std::to_string(general));
        defines.add("LF_TEMPORAL_PROFILE_SPLIT",std::to_string(split));
        defines.add("LF_TEMPORAL_PROFILE_DIRECTION",split ? "0" : "2");
        defines.add("LF_TEMPORAL_FAST_SCORE","1"); defines.add("LF_TEMPORAL_VIEW_CACHE","1");
        ProgramDesc desc; scene->getShaderModules(desc.shaderModules); desc.addTypeConformances(conformances);
        desc.addShaderLibrary("ReSTIRPathTracing/LFTemporal.cs.slang").csEntry(entry).setShaderModel(ShaderModel::SM6_5);
        ctx.createProgram(desc,defines);
        if (std::string(entry) == "lookupHistory" || (!split && std::string(entry) == "collectHistory"))
            ctx["gLFTemporalLattice"].setBlob(lf.getTemporalLattice());
        EXPECT_TRUE(ctx.getProgram()->getActiveVersion()->getKernels(ctx.getDevice().get(),ctx.getVars()) != nullptr);
        if (split && std::string(entry) == "shiftHistory")
        {
            defines.add("LF_TEMPORAL_PROFILE_DIRECTION","1");
            ctx.createProgram(desc,defines);
            EXPECT_TRUE(ctx.getProgram()->getActiveVersion()->getKernels(ctx.getDevice().get(),ctx.getVars()) != nullptr);
        }
    }
}
}

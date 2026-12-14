// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include "Core/API/QueryHeap.h"
#include "Core/API/GFXAPI.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace Falcor
{
namespace
{
const char* kDirectShader = "Tests/Rendering/LFEPIDirectTests.cs.slang";

LFParams directParams(uint2 dimensions)
{
    LightField lf;
    LightField::Options options;
    options.representation = "DirectInterlaced";
    options.repurposing = false;
    lf.setOptions(options);
    lf.beginFrame(dimensions, *Camera::create());
    return lf.getParams();
}

void directProgram(GPUUnitTestContext& ctx, const char* entry, bool occupied = false, bool enumeration = false, bool intervalRanks = false,
    bool cells = false, uint32_t randomMode = 0)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("LF_DIRECT_EPI_OCCUPIED_PERIODS", occupied ? "1" : "0");
    defines.add("LF_DIRECT_EPI_ENUMERATE", enumeration ? "1" : "0");
    defines.add("LF_DIRECT_EPI_INTERVAL_RANKS", intervalRanks ? "1" : "0");
    defines.add("LF_DIRECT_EPI_CELLS", cells ? "1" : "0");
    defines.add("LF_DIRECT_EPI_RANDOM_ORDER", randomMode > 0 ? "1" : "0");
    defines.add("LF_DIRECT_RANDOM_TEST_MODE", std::to_string(randomMode));
    ctx.createProgram(kDirectShader, entry, defines, SlangCompilerFlags::FloatingPointModePrecise);
}

void directOccupancy(GPUUnitTestContext& ctx, uint2 dimensions)
{
    LightField lf;
    LightField::Options options;
    options.representation = "DirectInterlaced"; options.repurposing = false;
    lf.setOptions(options); lf.beginFrame(dimensions, *Camera::create());
    std::vector<uint32_t> rows, masks;
    lf.buildEPIDirectOccupiedPeriods(1.f / 32.f, rows, masks);
    auto upload = [&](const std::vector<uint32_t>& data)
    {
        return ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t), uint32_t(data.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
    };
    ctx["gDirect"]["periodRowWords"] = upload(rows);
    ctx["gDirect"]["periodMasks"] = upload(masks);
}

void directOptions(GPUUnitTestContext& ctx, uint32_t capacity = 6)
{
    ctx["gDirect"]["neighborCount"] = capacity;
    ctx["gDirect"]["rowRadius"] = 1u;
    ctx["gDirect"]["maxTries"] = 8u;
    ctx["gDirect"]["stratifiedTries"] = 4u;
    ctx["gDirect"]["viewRadius"] = 8.f;
    ctx["gDirect"]["residualRadius"] = 1.f;
    // Covers native forward-map rounding. Tests still check exact acceptance,
    // so conservative interval padding cannot turn an invalid draw valid.
    ctx["gDirect"]["stripeGuard"] = 1.f / 32.f;
}
}

CPU_TEST(LightFieldEPIDirectOccupiedUnions)
{
    for (uint2 dimensions : {uint2(7, 9), uint2(65, 17), uint2(1440, 2560)})
    {
        LightField lf;
        LightField::Options options; options.representation = "DirectInterlaced";
        lf.setOptions(options); lf.beginFrame(dimensions, *Camera::create());
        std::vector<uint32_t> rawRows, raw, rows, masks;
        lf.buildEPIOccupiedPeriods(1.f / 32.f, rawRows, raw);
        lf.buildEPIDirectOccupiedPeriods(1.f / 32.f, rows, masks);
        const uint32_t n = lf.getParams().viewCount;
        for (uint32_t probe = 0; probe < 35; ++probe)
        {
            uint32_t row = probe == 0 ? 0 : probe == 1 ? dimensions.y / 2 : probe == 2 ? dimensions.y - 1 :
                (probe * 713u + 3u) % dimensions.y;
            uint32_t words = (rawRows[row + 1] - rawRows[row]) / n;
            for (uint32_t first = 0; first < n; ++first)
            for (uint32_t word = 0; word < words; ++word)
            {
                uint32_t expected = 0;
                for (uint32_t last = first; last < n; ++last)
                {
                    expected |= raw[rawRows[row] + last * words + word];
                    uint32_t level = 0;
                    for (uint32_t length = (last - first + 1u) >> 1; length; length >>= 1) ++level;
                    uint32_t a = rows[row] + (level * n + first) * words + word;
                    uint32_t b = rows[row] + (level * n + last + 1u - (1u << level)) * words + word;
                    EXPECT_EQ(masks[a] | masks[b], expected);
                }
            }
        }
    }
}

GPU_TEST(LightFieldEPIDirectIntervals)
{
    directProgram(ctx, "intervalOracle");
    directOptions(ctx);
    for (uint2 dimensions : {uint2(7, 9), uint2(65, 17), uint2(1440, 2560)})
    for (uint32_t calibration = 0; calibration < 3; ++calibration)
    for (uint32_t reverse = 0; reverse < 2; ++reverse)
    {
        auto p = directParams(dimensions);
        p.reverseViews = reverse;
        if (calibration == 1)
        {
            p.lineCount = 12.f; p.viewCount = 12;
            p.tanTilt = .25f; p.offset = 3.5f;
        }
        if (calibration == 2)
        {
            // Many empty periods, negative slant and negative raw periods.
            p.lineCount = .75f; p.viewCount = 5;
            p.tanTilt = -.5f; p.offset = 37.125f;
        }
        const uint32_t count = dimensions.x > 1000 ? 256u : 1024u;
        ctx["gLF"]["params"].setBlob(p);
        const double inversePitch = 1. / double(p.lineCount);
        ctx["gDirect"]["inversePitch"].setBlob(inversePitch);
        ctx["gCount"] = count;
        ctx.allocateStructuredBuffer("result", count);
        ctx.runProgram(uint3(count, 1, 1));
        uint32_t eligible = 0;
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u); // Missing period/stripe support.
            EXPECT_EQ(v.y, 0u); // Exact-forward acceptance disagreement.
            eligible += v.z;
        }
        EXPECT_GT(eligible, 0u);
    }
}

GPU_TEST(LightFieldEPIDirectSlabs)
{
    directProgram(ctx, "clipOracle");
    constexpr uint32_t count = 4096;
    ctx["gCount"] = count;
    ctx.allocateStructuredBuffer("result", count);
    ctx.runProgram(uint3(count, 1, 1));
    for (auto v : ctx.readBuffer<uint4>("result")) EXPECT_EQ(v.x, 0u);
}

GPU_TEST(LightFieldEPIDirectNativeBoundaries)
{
    directProgram(ctx, "nativeBoundaryOracle");
    directOptions(ctx);
    auto p = directParams(uint2(1440, 2560));
    const uint32_t count = 3u * p.frameDim.x * p.frameDim.y;
    const double inversePitch = 1. / double(p.lineCount);
    ctx["gDirect"]["inversePitch"].setBlob(inversePitch);
    ctx["gCount"] = count;
    for (uint32_t reverse = 0; reverse < 2; ++reverse)
    {
        p.reverseViews = reverse;
        ctx["gLF"]["params"].setBlob(p);
        const uint32_t zero = 0;
        auto errors = ctx.getDevice()->createBuffer(sizeof(uint32_t),
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
            MemoryType::DeviceLocal, &zero);
        ctx["errors"] = errors;
        ctx.runProgram(uint3(65536, div_round_up(count, 65536u), 1));
        uint32_t failures = 0;
        errors->getBlob(&failures, 0, sizeof(failures));
        EXPECT_EQ(failures, 0u);
    }
}

GPU_TEST(LightFieldEPIDirectSelection)
{
    directProgram(ctx, "selectionOracle");
    constexpr uint32_t count = 2048;
    ctx["gCount"] = count;
    ctx.allocateStructuredBuffer("result", count);
    for (uint2 dimensions : {uint2(1, 1), uint2(7, 9), uint2(65, 17), uint2(1440, 2560)})
    for (uint32_t reverse = 0; reverse < 2; ++reverse)
    for (uint32_t capacity : {0u, 1u, 3u, 6u, 8u})
    {
        auto p = directParams(dimensions); p.reverseViews = reverse;
        ctx["gLF"]["params"].setBlob(p);
        directOptions(ctx, capacity);
        const double inversePitch = 1. / double(p.lineCount);
        ctx["gDirect"]["inversePitch"].setBlob(inversePitch);
        ctx.runProgram(uint3(count, 1, 1));
        uint32_t selected = 0, changedRound = 0, changedSeed = 0;
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u);
            selected += v.y; changedRound += v.z; changedSeed += v.w;
        }
        if (capacity != 0u && dimensions.x >= 65u)
        {
            EXPECT_GT(selected, count / 4u);
            EXPECT_GT(changedRound, count / 4u);
            EXPECT_GT(changedSeed, count / 4u);
        }
    }
}

GPU_TEST(LightFieldEPIDirectOccupied)
{
    for (const char* entry : {"intervalOracle", "nativeBoundaryOracle", "selectionOracle"})
    {
        directProgram(ctx, entry, true);
        directOptions(ctx);
        const bool native = std::string(entry) == "nativeBoundaryOracle";
        for (uint2 dimensions : {uint2(7, 9), uint2(65, 17), uint2(1440, 2560)})
        {
            auto p = directParams(dimensions);
            directOccupancy(ctx, dimensions);
            const double inversePitch = 1. / double(p.lineCount);
            ctx["gDirect"]["inversePitch"].setBlob(inversePitch);
            const uint32_t count = native ? 3u * dimensions.x * dimensions.y : 2048u;
            ctx["gCount"] = count;
            if (!native) ctx.allocateStructuredBuffer("result", count);
            for (uint32_t reverse = 0; reverse < 2; ++reverse)
            {
                p.reverseViews = reverse;
                ctx["gLF"]["params"].setBlob(p);
                if (native)
                {
                    const uint32_t zero = 0;
                    auto errors = ctx.getDevice()->createBuffer(sizeof(uint32_t),
                        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
                        MemoryType::DeviceLocal, &zero);
                    ctx["errors"] = errors;
                    ctx.runProgram(uint3(65536, div_round_up(count, 65536u), 1));
                    uint32_t failures = 0;
                    errors->getBlob(&failures, 0, sizeof(failures));
                    EXPECT_EQ(failures, 0u);
                }
                else
                {
                    ctx.runProgram(uint3(count, 1, 1));
                    for (auto v : ctx.readBuffer<uint4>("result")) EXPECT_EQ(v.x, 0u);
                }
            }
        }
    }
}

GPU_TEST(LightFieldEPIDirectBitRanks)
{
    directProgram(ctx, "rankOracle");
    constexpr uint32_t count = 65536;
    ctx["gCount"] = count;
    ctx.allocateStructuredBuffer("result", count);
    ctx.runProgram(uint3(count, 1, 1));
    for (auto v : ctx.readBuffer<uint4>("result")) EXPECT_EQ(v.x, 0u);
}

GPU_TEST(LightFieldEPIDirectEnumeration)
{
    directProgram(ctx, "enumerationOracle", false, true);
    constexpr uint32_t count = 192u;
    ctx["gCount"] = count;
    ctx.allocateStructuredBuffer("result", count);
    uint32_t variations = 0;
    for (uint2 dimensions : {uint2(1, 1), uint2(7, 9), uint2(65, 17), uint2(1440, 2560)})
    for (uint32_t calibration = 0; calibration < 3; ++calibration)
    for (uint32_t reverse = 0; reverse < 2; ++reverse)
    for (uint32_t capacity : {0u, 1u, 3u, 6u, 8u})
    {
        auto p = directParams(dimensions); p.reverseViews = reverse;
        if (calibration == 1) { p.lineCount = 12.f; p.viewCount = 12u; p.tanTilt = .25f; p.offset = 3.5f; }
        if (calibration == 2) { p.lineCount = .75f; p.viewCount = 5u; p.tanTilt = -.5f; p.offset = 37.125f; }
        ctx["gLF"]["params"].setBlob(p);
        directOptions(ctx, capacity);
        ctx["gDirect"]["viewRadius"] = 4.f;
        const double inversePitch = 1. / double(p.lineCount);
        ctx["gDirect"]["inversePitch"].setBlob(inversePitch);
        ctx.runProgram(uint3(count, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u);
            variations += v.z;
        }
    }
    EXPECT_GT(variations, 0u);
}

// Optional untimed replay of captured point guides. It exports actual GPU
// attempt counters and IDs for both proposal modes; normal rendering has none.
GPU_TEST(LightFieldEPIDirectCapturedReplay)
{
    auto path = getEnvironmentVariable("LF_EPI_DIRECT_REPLAY");
    if (!path) return;
    std::ifstream file(*path, std::ios::binary);
    FALCOR_CHECK(file.good(), "Cannot open EPIDirect replay input");
    uint4 header;
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    FALCOR_CHECK(header.z > 0 && header.z <= 65536 && header.w <= 8, "Invalid EPIDirect replay header");
    std::vector<float4> guides(header.z);
    std::vector<uint4> keys(header.z);
    for (uint32_t i = 0; i < header.z; ++i)
    {
        file.read(reinterpret_cast<char*>(&guides[i]), sizeof(float4));
        file.read(reinterpret_cast<char*>(&keys[i]), sizeof(uint4));
    }
    FALCOR_CHECK(file.good(), "Truncated EPIDirect replay input");
    auto p = directParams(uint2(header.x, header.y));
    p.reverseViews = keys.front().w;
    for (uint32_t mode = 0; mode < 5; ++mode)
    {
        bool occupied = mode == 1;
        directProgram(ctx, "capturedReplay", occupied, mode == 2, mode == 3, mode == 4);
        directOptions(ctx, header.w);
        ctx["gDirect"]["maxTries"] = 4u; ctx["gDirect"]["stratifiedTries"] = 2u;
        ctx["gDirect"]["viewRadius"] = 4.f; ctx["gDirect"]["residualRadius"] = 8.f;
        if (occupied) directOccupancy(ctx, uint2(header.x, header.y));
        const double inversePitch = 1. / double(p.lineCount);
        ctx["gDirect"]["inversePitch"].setBlob(inversePitch);
        ctx["gLF"]["params"].setBlob(p);
        ctx["gCount"] = header.z;
        ctx["replayGuides"] = ctx.getDevice()->createStructuredBuffer(sizeof(float4), header.z,
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, guides.data());
        ctx["replayKeys"] = ctx.getDevice()->createStructuredBuffer(sizeof(uint4), header.z,
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, keys.data());
        ctx.allocateStructuredBuffer("result", 4u * header.z);
        ctx.runProgram(uint3(header.z, 1, 1));
        auto data = ctx.readBuffer<uint4>("result");
        std::ofstream output(*path + (mode == 4 ? ".cells.u32" : mode == 3 ? ".ranks.u32" : mode == 2 ? ".enum.u32" : occupied ? ".on.u32" : ".off.u32"), std::ios::binary);
        output.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(uint4));
        FALCOR_CHECK(output.good(), "Cannot write EPIDirect replay output");
    }
    // Literal per-address set proof for all unique saved target guides, not
    // just candidate count/hash or selected-subset agreement. Later fixture
    // blocks repeat these guides with other seed/round keys.
    directProgram(ctx, "capturedCellSupport", false, false, false, true);
    directOptions(ctx, header.w);
    ctx["gDirect"]["viewRadius"] = 4.f; ctx["gDirect"]["residualRadius"] = 8.f;
    const double supportInversePitch = 1. / double(p.lineCount);
    ctx["gDirect"]["inversePitch"].setBlob(supportInversePitch);
    ctx["gLF"]["params"].setBlob(p);
    const uint32_t uniqueCount = std::min(header.z, 4095u);
    ctx["gCount"] = uniqueCount;
    ctx["replayGuides"] = ctx.getDevice()->createStructuredBuffer(sizeof(float4), header.z,
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, guides.data());
    ctx["replayKeys"] = ctx.getDevice()->createStructuredBuffer(sizeof(uint4), header.z,
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, keys.data());
    ctx.allocateStructuredBuffer("result", uniqueCount);
    ctx.runProgram(uint3(uniqueCount, 1, 1));
    auto support = ctx.readBuffer<uint4>("result");
    for (auto v : support)
    {
        EXPECT_EQ(v.x, 0u); // Every physical address agrees on eligibility.
        EXPECT_EQ(v.y, v.z); // Redundant complete support population check.
        EXPECT_EQ(v.w, 0u); // No adjacent-period duplicate ownership.
    }
    std::ofstream supportOutput(*path + ".support.u32", std::ios::binary);
    supportOutput.write(reinterpret_cast<const char*>(support.data()), support.size() * sizeof(uint4));
    FALCOR_CHECK(supportOutput.good(), "Cannot write cell support proof");
}

GPU_TEST(LightFieldEPIDirectIntervalRanks)
{
    directProgram(ctx, "intervalRankOracle", false, false, true);
    constexpr uint32_t count = 192u;
    ctx["gCount"] = count;
    ctx.allocateStructuredBuffer("result", count);
    uint32_t varied = 0u, dense = 0u;
    for (uint2 dimensions : {uint2(1, 1), uint2(7, 9), uint2(65, 17), uint2(1440, 2560)})
    for (uint32_t calibration = 0u; calibration < 4u; ++calibration)
    for (uint32_t reverse = 0u; reverse < 2u; ++reverse)
    for (uint32_t capacity : {0u, 1u, 3u, 6u, 8u})
    {
        auto p = directParams(dimensions); p.reverseViews = reverse;
        if (calibration == 1) { p.lineCount = 12.f; p.viewCount = 12u; p.tanTilt = .25f; p.offset = 3.5f; }
        if (calibration == 2) { p.lineCount = .75f; p.viewCount = 5u; p.tanTilt = -.5f; p.offset = 37.125f; }
        if (calibration == 3) { p.lineCount = 64.f; p.viewCount = 66u; p.tanTilt = 0.f; p.offset = 0.f; }
        ctx["gLF"]["params"].setBlob(p);
        directOptions(ctx, capacity);
        ctx["gDirect"]["viewRadius"] = 32.f;
        const double inversePitch = 1. / double(p.lineCount);
        ctx["gDirect"]["inversePitch"].setBlob(inversePitch);
        ctx.runProgram(uint3(count, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u);
            varied += v.z; dense += v.w;
        }
    }
    EXPECT_GT(varied, 0u);
    EXPECT_GT(dense, 0u);
}

GPU_TEST(LightFieldEPIDirectCells)
{
    directProgram(ctx, "cellOracle", false, false, false, true);
    constexpr uint32_t count = 192u;
    ctx["gCount"] = count;
    ctx.allocateStructuredBuffer("result", count);
    uint32_t varied = 0u, certified = 0u;
    for (uint2 dimensions : {uint2(1, 1), uint2(7, 9), uint2(65, 17), uint2(1440, 2560)})
    for (uint32_t calibration = 0u; calibration < 4u; ++calibration)
    for (uint32_t reverse = 0u; reverse < 2u; ++reverse)
    for (uint32_t capacity : {0u, 1u, 3u, 6u, 8u})
    {
        auto p = directParams(dimensions); p.reverseViews = reverse;
        if (calibration == 1) { p.lineCount = 12.f; p.viewCount = 12u; p.tanTilt = .25f; p.offset = 3.5f; }
        if (calibration == 2) { p.lineCount = .75f; p.viewCount = 5u; p.tanTilt = -.5f; p.offset = 37.125f; }
        if (calibration == 3) { p.lineCount = 64.f; p.viewCount = 66u; p.tanTilt = 0.f; p.offset = 0.f; }
        ctx["gLF"]["params"].setBlob(p);
        directOptions(ctx, capacity);
        ctx["gDirect"]["viewRadius"] = 4.f;
        const double inversePitch = 1. / double(p.lineCount);
        ctx["gDirect"]["inversePitch"].setBlob(inversePitch);
        ctx.runProgram(uint3(count, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u);
            varied += v.z; certified += v.w;
        }
    }
    EXPECT_GT(varied, 0u);
    EXPECT_GT(certified, 0u);
}

// Counter-free selector microbenchmark. No scene, paths, reuse or rendering.
GPU_TEST(LightFieldEPIDirectRandomOrder)
{
    uint32_t intervalFallback = 0u, drawFallback = 0u;
    for (uint32_t mode = 1u; mode <= 4u; ++mode)
    {
        directProgram(ctx, "randomOrderOracle", false, false, false, false, mode);
        constexpr uint32_t count = 192u;
        ctx["gCount"] = count; ctx.allocateStructuredBuffer("result", count);
        for (uint2 dimensions : {uint2(1,1), uint2(7,9), uint2(65,17), uint2(1440,2560)})
        for (uint32_t calibration = 0u; calibration < 4u; ++calibration)
        for (uint32_t reverse = 0u; reverse < 2u; ++reverse)
        for (uint32_t capacity : {0u,1u,3u,6u,8u})
        {
            auto p=directParams(dimensions); p.reverseViews=reverse;
            if(calibration==1){p.lineCount=12.f;p.viewCount=12u;p.tanTilt=.25f;p.offset=3.5f;}
            if(calibration==2){p.lineCount=.75f;p.viewCount=5u;p.tanTilt=-.5f;p.offset=37.125f;}
            if(calibration==3){p.lineCount=64.f;p.viewCount=66u;p.tanTilt=0.f;p.offset=0.f;}
            ctx["gLF"]["params"].setBlob(p); directOptions(ctx,capacity);
            ctx["gDirect"]["viewRadius"]=4.f;
            const double inverse=1./double(p.lineCount); ctx["gDirect"]["inversePitch"].setBlob(inverse);
            ctx.runProgram(uint3(count,1,1));
            for(auto v:ctx.readBuffer<uint4>("result"))
            { EXPECT_EQ(v.x,0u); intervalFallback+=v.z; drawFallback+=v.w; }
        }
    }
    EXPECT_GT(intervalFallback,0u); EXPECT_GT(drawFallback,0u);
}

// Compute-only saved-guide validation of the wide Continuous band. Each chunk
// compares certified enumeration with original forward enumeration and a literal
// physical-address oracle. No scene, path tracing or image capture is involved.
GPU_TEST(LightFieldEPIDirectWide)
{
    auto folder=getEnvironmentVariable("LF_NOMINAL_OUT");
    FALCOR_CHECK(folder.has_value(),"LF_NOMINAL_OUT required");
    const auto root=std::filesystem::path(*folder);
    std::ifstream file(root/"continuous.bin",std::ios::binary);uint4 header;
    file.read((char*)&header,sizeof(header));
    FALCOR_CHECK(file.good() && header.x==1440u && header.y==2560u && header.z>0u && header.z<65536u && header.w==6u,
        "Invalid wide Continuous fixture");
    std::vector<float4> guides(header.z);std::vector<uint4> keys(header.z);
    for(uint32_t i=0;i<header.z;++i){file.read((char*)&guides[i],16);file.read((char*)&keys[i],16);}
    FALCOR_CHECK(file.good(),"Truncated wide Continuous fixture");
    for(uint32_t reverse=0;reverse<2;++reverse)
    {
        LightField lf;LightField::Options options;options.representation="DirectInterlaced";options.repurposing=false;
        options.calibrationProfile=(root/("calibration-"+std::to_string(reverse)+".json")).string();
        lf.setOptions(options);lf.beginFrame(uint2(header.x,header.y),*Camera::create());const auto p=lf.getParams();
        for(uint32_t mode=0;mode<3;++mode)
        {
            directProgram(ctx,mode==2?"capturedCellSupport":"capturedReplay",false,mode==0,false,mode!=0);
            directOptions(ctx,6u);ctx["gDirect"]["viewRadius"]=16.f;ctx["gDirect"]["rowRadius"]=20u;
            ctx["gDirect"]["residualRadius"]=1.f/3.f;const double inversePitch=1./double(p.lineCount);
            ctx["gDirect"]["inversePitch"].setBlob(inversePitch);ctx["gLF"]["params"].setBlob(p);
            auto path=root/("continuous-order"+std::to_string(reverse)+(mode==0?".enum.u32":mode==1?".cells.u32":".support.u32"));
            std::ofstream output(path,std::ios::binary);
            for(uint32_t base=0;base<header.z;base+=64u)
            {
                uint32_t count=std::min(64u,header.z-base);ctx["gCount"]=count;
                ctx["replayGuides"]=ctx.getDevice()->createStructuredBuffer(16u,count,ResourceBindFlags::ShaderResource,
                    MemoryType::DeviceLocal,guides.data()+base);
                ctx["replayKeys"]=ctx.getDevice()->createStructuredBuffer(16u,count,ResourceBindFlags::ShaderResource,
                    MemoryType::DeviceLocal,keys.data()+base);
                ctx.allocateStructuredBuffer("result",(mode==2?1u:4u)*count);ctx.runProgram(uint3(count,1,1));
                auto data=ctx.readBuffer<uint4>("result");
                if(mode==2)for(auto v:data){EXPECT_EQ(v.x,0u);EXPECT_EQ(v.y,v.z);EXPECT_EQ(v.w,0u);}
                output.write((char*)data.data(),data.size()*sizeof(uint4));
            }
            FALCOR_CHECK(output.good(),"Cannot write wide validation output");
        }
    }
}

GPU_TEST(LightFieldEPIDirectRandomReplay)
{
    auto path=getEnvironmentVariable("LF_EPI_RANDOM_REPLAY"); if(!path)return;
    std::ifstream file(*path,std::ios::binary); uint4 header;
    file.read(reinterpret_cast<char*>(&header),sizeof(header));
    FALCOR_CHECK(file.good() && header.z>0 && header.z<=65536 && header.w<=8,"Invalid random-order fixture");
    std::vector<float4> guides(header.z); std::vector<uint4> keys(header.z);
    for(uint32_t i=0;i<header.z;++i)
    { file.read(reinterpret_cast<char*>(&guides[i]),sizeof(float4)); file.read(reinterpret_cast<char*>(&keys[i]),sizeof(uint4)); }
    FALCOR_CHECK(file.good(),"Truncated random-order fixture");
    auto p=directParams(uint2(header.x,header.y));p.reverseViews=keys.front().w;
    auto upload=[&](const auto& data){return ctx.getDevice()->createStructuredBuffer(sizeof(data[0]),uint32_t(data.size()),
        ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,data.data());};
    auto gb=upload(guides),kb=upload(keys);
    auto bind=[&](uint32_t n){
        directOptions(ctx,header.w);ctx["gDirect"]["viewRadius"]=4.f;ctx["gDirect"]["residualRadius"]=8.f;
        const double inverse=1./double(p.lineCount);ctx["gDirect"]["inversePitch"].setBlob(inverse);
        ctx["gLF"]["params"].setBlob(p);ctx["gCount"]=n;ctx["replayGuides"]=gb;ctx["replayKeys"]=kb;
    };
    const char* suffixes[]={".cells.u32",".random-order.u32",".interval-fallback.u32",".draw0.u32",".draw2.u32"};
    for(uint32_t mode=0;mode<5;++mode)
    {
        directProgram(ctx,"capturedReplay",false,false,false,mode==0,mode);bind(header.z);
        ctx.allocateStructuredBuffer("result",4u*header.z);ctx.runProgram(uint3(header.z,1,1));
        auto data=ctx.readBuffer<uint4>("result");std::ofstream f(*path+suffixes[mode],std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(uint4));FALCOR_CHECK(f.good(),"Cannot save random replay");
    }
    if(getEnvironmentVariable("LF_EPI_RANDOM_EXPORT").has_value())
    {
        const uint32_t n=std::min(header.z,4095u);
        directProgram(ctx,"randomTicketExport");bind(n);ctx.allocateStructuredBuffer("result",256u*n);
        ctx.runProgram(uint3(n,1,1));auto data=ctx.readBuffer<uint4>("result");
        for(uint32_t i=0;i<n;++i)EXPECT_LE(data[i*256u].x,255u);
        std::ofstream f(*path+".tickets.u32",std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(uint4));FALCOR_CHECK(f.good(),"Cannot save random tickets");
        directProgram(ctx,"capturedCellSupport",false,false,false,true);bind(n);
        ctx.allocateStructuredBuffer("result",n);ctx.runProgram(uint3(n,1,1));auto support=ctx.readBuffer<uint4>("result");
        for(auto v:support){EXPECT_EQ(v.x,0u);EXPECT_EQ(v.y,v.z);EXPECT_EQ(v.w,0u);}
        std::ofstream sf(*path+".support.u32",std::ios::binary);
        sf.write(reinterpret_cast<const char*>(support.data()),support.size()*sizeof(uint4));
    }
}

// Counter-free selector microbenchmark. No scene, paths, reuse or rendering.
// Direct timestamp-to-readback avoids the legacy GpuTimer resolve-state issue.
GPU_TEST(LightFieldEPIDirectSelectorProfile)
{
    auto path = getEnvironmentVariable("LF_EPI_DIRECT_PROFILE");
    if (!path) return;
    std::ifstream file(*path, std::ios::binary);
    FALCOR_CHECK(file.good(), "Cannot read cell selector profile fixture");
    uint4 header; file.read(reinterpret_cast<char*>(&header), sizeof(header));
    FALCOR_CHECK(header.z > 0 && header.z <= 65536 && header.w > 0 && header.w <= 8, "Invalid cell selector profile header");
    std::vector<float4> guides(header.z); std::vector<uint4> keys(header.z);
    for (uint32_t i = 0; i < header.z; ++i)
    {
        file.read(reinterpret_cast<char*>(&guides[i]), sizeof(float4));
        file.read(reinterpret_cast<char*>(&keys[i]), sizeof(uint4));
    }
    FALCOR_CHECK(file.good(), "Truncated cell selector profile fixture");
    auto p = directParams(uint2(header.x, header.y)); p.reverseViews = keys.front().w;
    auto upload = [&](const auto& data) {
        return ctx.getDevice()->createStructuredBuffer(sizeof(data[0]), uint32_t(data.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
    };
    auto guideBuffer = upload(guides), keyBuffer = upload(keys);
    const uint32_t native = 3u * header.x * header.y;
    auto workOverride = getEnvironmentVariable("LF_EPI_DIRECT_PROFILE_WORK");
    const uint32_t work = workOverride ? uint32_t(std::stoul(*workOverride)) : native;
    FALCOR_CHECK(work >= header.z && work <= native, "Profile work must lie between fixture and native target counts");
    struct Kernel { const char* name; ref<ComputeState> state; ref<ProgramVars> vars; ref<Buffer> output; };
    std::vector<Kernel> kernels;
    const bool randomProfile = getEnvironmentVariable("LF_EPI_RANDOM_PROFILE").has_value();
    const uint32_t armCount = randomProfile ? 2u : 3u;
    for (uint32_t mode = 0; mode < armCount; ++mode)
    {
        directProgram(ctx, "selectorProfile", false, !randomProfile && mode == 0, !randomProfile && mode == 1,
            randomProfile ? mode == 0 : mode == 2, randomProfile && mode == 1 ? 1u : 0u);
        directOptions(ctx, header.w);
        ctx["gDirect"]["viewRadius"] = 4.f; ctx["gDirect"]["residualRadius"] = 8.f;
        const double inversePitch = 1. / double(p.lineCount);
        ctx["gDirect"]["inversePitch"].setBlob(inversePitch);
        ctx["gLF"]["params"].setBlob(p);
        ctx["gCount"] = header.z; ctx["gWorkCount"] = work;
        ctx["replayGuides"] = guideBuffer; ctx["replayKeys"] = keyBuffer;
        // allocateStructuredBuffer() binds only inside ctx.runProgram(), which
        // this retained-kernel profile deliberately does not call. Bind the
        // output explicitly before retaining vars or dispatching directly.
        auto profileOutput = ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t), 8u * work,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal);
        ctx["profileIDs"] = profileOutput;
        auto state = ComputeState::create(ctx.getDevice()); state->setProgram(ref<Program>(ctx.getProgram()));
        kernels.push_back({randomProfile ? (mode == 0 ? "cells" : "random-order") :
            mode == 0 ? "enumeration" : mode == 1 ? "interval-ranks" : "cells",
            state, ref<ProgramVars>(ctx.getVars()), profileOutput});
    }
    auto render = ctx.getRenderContext();
    const uint32_t queryCount = 4u * armCount;
    auto queries = QueryHeap::create(ctx.getDevice(), QueryHeap::Type::Timestamp, queryCount);
    auto readback = ctx.getDevice()->createBuffer(queryCount * sizeof(uint64_t), ResourceBindFlags::None, MemoryType::ReadBack);
    auto dispatch = [&](Kernel& kernel) { render->dispatch(kernel.state.get(), kernel.vars.get(), uint3(1024, div_round_up(work, 65536u), 1)); };
    auto start = std::chrono::steady_clock::now();
    do
    {
        for (auto& kernel : kernels) dispatch(kernel);
        render->submit(true);
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < 1.);
    auto folder = std::filesystem::path(*path).parent_path();
    std::ofstream output(folder / ("selector-profile-k" + std::to_string(header.w) + ".csv"));
    output << "arm,targetRounds,block,position,batch,msPerDispatch\n" << std::setprecision(12);
    // Rotated forward/reverse pairs reduce bias from clocks and ordering.
    constexpr uint32_t batch = 2u;
    for (uint32_t block = 0; block < 12u; ++block)
    {
        for (uint32_t pos = 0; pos < 2u * armCount; ++pos)
        {
            const uint32_t arm = ((pos < armCount ? pos : 2u * armCount - 1u - pos) + block) % armCount;
            auto encoder = render->getLowLevelData()->getResourceCommandEncoder();
            encoder->writeTimestamp(queries->getGfxQueryPool(), 2u * pos);
            for (uint32_t b = 0; b < batch; ++b) dispatch(kernels[arm]);
            render->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(queries->getGfxQueryPool(), 2u * pos + 1u);
        }
        render->getLowLevelData()->getResourceCommandEncoder()->resolveQuery(queries->getGfxQueryPool(), 0, queryCount,
            readback->getGfxBufferResource(), 0);
        render->submit(true);
        uint64_t ticks[12]; readback->getBlob(ticks, 0, queryCount * sizeof(uint64_t));
        for (uint32_t pos = 0; pos < 2u * armCount; ++pos)
        {
            const uint32_t arm = ((pos < armCount ? pos : 2u * armCount - 1u - pos) + block) % armCount;
            EXPECT_GT(ticks[2u * pos + 1u], ticks[2u * pos]);
            double ms = double(ticks[2u * pos + 1u] - ticks[2u * pos]) * ctx.getDevice()->getGpuTimestampFrequency() / double(batch);
            output << kernels[arm].name << ',' << work << ',' << block << ',' << pos << ',' << batch << ',' << ms << '\n';
        }
        output.flush();
    }
    // Verify IDs from the actual counter-free timed kernels, not merely a
    // separately compiled diagnostic dispatch. First fixture-sized block is
    // unchanged; later repeats use independent seeds.
    for (auto& kernel : kernels)
    {
        std::vector<uint32_t> ids(size_t(header.z) * 8u);
        FALCOR_CHECK(kernel.output != nullptr, "Timed selector output was not bound");
        const size_t bytes = ids.size() * sizeof(uint32_t);
        auto idReadback = ctx.getDevice()->createBuffer(bytes, ResourceBindFlags::None, MemoryType::ReadBack);
        render->copyBufferRegion(idReadback.get(), 0, kernel.output.get(), 0, bytes);
        render->submit(true);
        idReadback->getBlob(ids.data(), 0, bytes);
        std::ofstream f(folder / (std::string(kernel.name) + "-k" + std::to_string(header.w) + ".timed.u32"), std::ios::binary);
        f.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint32_t));
        FALCOR_CHECK(f.good(), "Cannot save timed selector IDs");
    }
    FALCOR_CHECK(output.good(), "Cannot save selector timings");
}
}

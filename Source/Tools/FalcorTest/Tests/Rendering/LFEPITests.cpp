// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include "Scene/SceneBuilder.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <limits>

namespace Falcor
{
namespace
{
const char* kEPIShader = "Tests/Rendering/LFEPITests.cs.slang";
void epiProgram(GPUUnitTestContext& ctx, const char* entry, bool occupied = false)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines(); defines.add("LF_EPI_OCCUPIED_PERIODS", occupied ? "1" : "0");
    ctx.createProgram(kEPIShader, entry, defines, SlangCompilerFlags::FloatingPointModePrecise);
}
LightField epiField(uint2 dimensions)
{
    LightField lf;
    LightField::Options o; o.representation = "DirectInterlaced";
    o.neighbors = "JointSpatioAngular"; o.jointPoolBuilder = "EPI"; o.jointNeighborSelection = "Weighted";
    lf.setOptions(o);
    lf.beginFrame(dimensions, *Camera::create());
    return lf;
}
}

CPU_TEST(LightFieldEPIOptions)
{
    auto lf = epiField(uint2(64, 32));
    auto valid = lf.getOptions();
    for (uint32_t which = 0; which < 24; ++which)
    {
        auto o = valid;
        if (which == 0) o.epiSigmaX = 0.f;
        if (which == 1) o.epiSigmaY = std::numeric_limits<float>::quiet_NaN();
        if (which == 2) o.epiSourceViewBudget = 65;
        if (which == 3) o.epiRowRadius = 9;
        if (which == 4) o.epiNeighbors = 9;
        if (which == 5) o.rounds = 0;
        if (which == 6) o.neighbors = "CombinedSpatioAngular";
        if (which == 7) o.angularRefill = true;
        if (which == 8) o.epiGuided = false;
        if (which == 9) o.epiDistanceCutoff = -1.f;
        if (which == 10) o.jointNeighborSelection = "RankedPool";
        if (which == 11) o.neighbors = "AngularOnly";
        if (which == 12) o.rounds = 9;
        if (which == 13) o.epiLookup = "Invalid";
        if (which == 14) o.epiGuidance = "Invalid";
        if (which == 15) o.epiGuidance = "PrimaryHit"; // Repurposed groups do not trace each target.
        if (which == 16) o.epiCompatibilityAlpha = -0.1f;
        if (which == 17) o.epiCompatibilityAlpha = 1.1f;
        if (which == 18) o.epiCompatibilityAlpha = std::numeric_limits<float>::quiet_NaN();
        if (which == 19) o.epiCompatibilitySolidAngle = 0.f;
        if (which == 20) o.epiCompatibilityNormalPower = -1.f;
        if (which == 21) { o.epiCompatibilityAlpha = 0.5f; o.repurposing = false; } // Gaussian is not the uniform blend.
        if (which == 22) { o.epiCompatibilityAlpha = 0.5f; o.epiScoreMode = "Uniform"; } // Grouped targets unsupported.
        if (which == 23) { o.epiCompatibilityAlpha = 0.5f; o.epiScoreMode = "Uniform"; o.repurposing = false; o.jointPoolBuilder = "Analytic"; }
        EXPECT_THROW(lf.setOptions(o));
    }
    for (uint32_t rounds : {1u, 3u, 8u}) { valid.rounds = rounds; lf.setOptions(valid); }
    valid.spatialNeighbors = valid.angularNeighbors = 0; lf.setOptions(valid);
    valid.epiNeighbors = 0; lf.setOptions(valid);
    valid.epiScoreMode = "Uniform"; lf.setOptions(valid);
    valid.repurposing = false;
    for (float alpha : {0.f, 0.5f, 0.75f, 1.f}) { valid.epiCompatibilityAlpha = alpha; lf.setOptions(valid); }
    valid.epiCompatibilityAlpha = 0.f;
    valid.jointPoolBuilder = "Analytic"; valid.rounds = 3; lf.setOptions(valid);
}

GPU_TEST(LightFieldEPIStratified)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    for (const char* flag : {"LF_EPI_MULTIROUND", "LF_SINGLETON_INTERLACED", "LF_EPI_UNIFORM_FAST", "LF_EPI_STRATIFIED"}) defines.add(flag, "1");
    defines.add("LF_EPI_ROUNDS", "3"); defines.add("LF_REUSE_SLOTS", "6");
    const char* shader = "Tests/Rendering/LFEPIStratifiedTests.cs.slang";
    ctx.createProgram(shader, "oracle", defines, SlangCompilerFlags::FloatingPointModePrecise);
    ctx["gCount"] = 4096u; ctx.allocateStructuredBuffer("result", 4096);
    ctx.runProgram(uint3(4096, 1, 1));
    for (auto v : ctx.readBuffer<uint4>("result")) EXPECT_EQ(v.x, 0u);
    ctx.createProgram(shader, "rates", defines, SlangCompilerFlags::FloatingPointModePrecise);
    const uint32_t trials = 65536;
    ctx["gCount"] = trials; ctx.allocateStructuredBuffer("result", trials);
    ctx.runProgram(uint3(trials, 1, 1));
    uint32_t counts[3][24] = {}, overlap = 0;
    for (auto v : ctx.readBuffer<uint4>("result"))
    {
        EXPECT_EQ(v.w, 0u);
        for (uint32_t id = 0; id < 24; ++id)
        {
            for (uint32_t r = 0; r < 3; ++r) counts[r][id] += (v[r] >> id) & 1u;
            overlap += ((v.x & v.y) >> id) & 1u;
        }
    }
    for (auto& round : counts) for (auto n : round)
        EXPECT_LE(std::abs(double(n) - trials / 4.), 7. * std::sqrt(trials * .25 * .75));
    EXPECT_LE(std::abs(double(overlap) / trials - 1.5), .03);
}

GPU_TEST(LightFieldEPILookup)
{
    for (bool occupied : {false, true})
    for (uint2 dimensions : {uint2(1, 1), uint2(7, 9), uint2(65, 17), uint2(1440, 2560)})
    {
    auto lf = epiField(dimensions);
    const uint32_t width = 3u * dimensions.x;
    std::vector<uint32_t> offsets, stripes;
    lf.buildEPIRowIndex(offsets, stripes);
    EXPECT_EQ(stripes.size(), size_t(lf.targetCount()));
    auto buffer = [&](const std::vector<uint32_t>& data) {
        return ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t), uint32_t(data.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
    };
    auto offsetBuffer = buffer(offsets), stripeBuffer = buffer(stripes);
    auto inverse = lf.certifyEPIInverse();
    std::vector<uint32_t> rowWords, masks;
    lf.buildEPIOccupiedPeriods(inverse.stripeGuard, rowWords, masks);
    auto wordBuffer = buffer(rowWords), maskBuffer = buffer(masks);
    // Independently enumerate rows with the production forward map.
    std::vector<float4> queries;
    std::vector<uint2> expected;
    std::mt19937 random(712390);
    for (uint32_t row : {0u, dimensions.y / 2u, dimensions.y - 1u})
    for (uint32_t view = 0; view < 66; ++view)
    {
        std::vector<uint32_t> exhaustive;
        for (uint32_t s = 0; s < width; ++s)
            if (lf.discreteView(uint2(s / 3, row), s % 3) == view) exhaustive.push_back(s);
        const uint32_t bin = row * 66 + view;
        EXPECT_EQ(offsets[bin + 1] - offsets[bin], exhaustive.size());
        EXPECT(std::equal(exhaustive.begin(), exhaustive.end(), stripes.begin() + offsets[bin]));
        for (uint32_t trial = 0; trial < 32; ++trial)
        {
            float x = trial == 0 ? -1e6f : trial == 1 ? 1e6f : trial == 2 ? 0.f : trial == 3 ? float(width - 1u) :
                trial == 4 && !exhaustive.empty() ? float(exhaustive.front()) :
                float(int(random() % (4u * width + 720u)) - 360) / 4.f;
            uint2 result(UINT32_MAX);
            auto right = std::lower_bound(exhaustive.begin(), exhaustive.end(), x);
            if (right != exhaustive.end() && float(*right) == x) result.x = *right;
            else
            {
                if (right != exhaustive.begin()) result.x = *(right - 1);
                if (right != exhaustive.end()) result.y = *right;
            }
            queries.emplace_back(x, float(row), float(view), 0.f); expected.push_back(result);
        }
    }
    epiProgram(ctx, "lookup", occupied);
    ctx["gLF"]["params"].setBlob(lf.getParams());
    ctx["gEPI"]["rowOffsets"] = offsetBuffer; ctx["gEPI"]["stripes"] = stripeBuffer;
    ctx["gEPI"]["periodRowWords"] = wordBuffer; ctx["gEPI"]["periodMasks"] = maskBuffer;
    ctx["gEPI"]["arithmeticLookup"] = true;
    ctx["gEPI"]["stripeGuard"] = inverse.stripeGuard; ctx["gEPI"]["periodSteps"] = inverse.periodSteps;
    ctx["gEPI"]["inversePitch"].setBlob(inverse.inversePitch);
    ctx["queries"] = ctx.getDevice()->createStructuredBuffer(sizeof(float4), uint32_t(queries.size()),
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, queries.data());
    ctx["gCount"] = uint32_t(queries.size()); ctx.allocateStructuredBuffer("result", uint32_t(queries.size()));
    ctx.runProgram(uint3(uint32_t(queries.size()), 1, 1));
    auto result = ctx.readBuffer<uint4>("result");
    for (size_t i = 0; i < expected.size(); ++i) { EXPECT_EQ(result[i].x, expected[i].x); EXPECT_EQ(result[i].y, expected[i].y); }
    epiProgram(ctx, "mappingParity", occupied);
    ctx["gEPI"]["rowOffsets"] = offsetBuffer; ctx["gEPI"]["stripes"] = stripeBuffer;
    ctx["gEPI"]["periodRowWords"] = wordBuffer; ctx["gEPI"]["periodMasks"] = maskBuffer;
    ctx["gEPI"]["arithmeticLookup"] = true;
    ctx["gEPI"]["stripeGuard"] = inverse.stripeGuard; ctx["gEPI"]["periodSteps"] = inverse.periodSteps;
    ctx["gEPI"]["inversePitch"].setBlob(inverse.inversePitch);
    const uint32_t zero = 0;
    auto errors = ctx.getDevice()->createBuffer(4, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
        MemoryType::DeviceLocal, &zero);
    ctx["errors"] = errors;
    auto params = lf.getParams();
    for (uint32_t viewMode : {0u, 1u}) for (uint32_t reverse : {0u, 1u})
    {
        params.interlacedViewMode = viewMode;
        params.reverseViews = reverse; ctx["gLF"]["params"].setBlob(params);
        ctx.runProgram(uint3(65536, div_round_up(lf.targetCount(), 65536u), 1));
    }
    uint32_t failures; errors->getBlob(&failures, 0, 4); EXPECT_EQ(failures, 0u);
    }
}

GPU_TEST(LightFieldUniformSelection)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines()); defines.add("USE_ALPHA_TEST", "0");
    defines.add("LF_WEIGHTED_JOINT", "1"); defines.add("LF_WEIGHTED_MULTIROUND", "1");
    defines.add("LF_WEIGHTED_ROUNDS", "3"); defines.add("LF_REUSE_SLOTS", "2");
    defines.add("LF_EPI_ROUNDS", "3"); defines.add("LF_SINGLETON_INTERLACED", "1");
    constexpr uint32_t trials = 65536;
    for (uint32_t fast : {0u, 1u})
    {
        defines.add("LF_EPI_UNIFORM_FAST", std::to_string(fast));
        defines.add("LF_SSAT_UNIFORM_FAST", std::to_string(fast));
        ctx.createProgram("Tests/Rendering/LFUniformSelectionTests.cs.slang", "main", defines,
            SlangCompilerFlags::FloatingPointModePrecise);
        ctx["gCount"] = trials; ctx.allocateStructuredBuffer("result", 3 * trials);
        ctx.runProgram(uint3(trials, 1, 1));
        auto result = ctx.readBuffer<uint4>("result");
        uint32_t counts[2][3][5] = {}, changed[2] = {};
        for (uint32_t i = 0; i < trials; ++i) for (uint32_t r = 0; r < 3; ++r)
        {
            auto v = result[3 * i + r];
            EXPECT_LT(v.x, 5u); EXPECT_LT(v.y, 5u); EXPECT_NE(v.x, v.y);
            EXPECT_LT(v.z, 5u); EXPECT_LT(v.w, 5u); EXPECT_NE(v.z, v.w);
            if (v.x < 5 && v.y < 5) { ++counts[0][r][v.x]; ++counts[0][r][v.y]; }
            if (v.z < 5 && v.w < 5) { ++counts[1][r][v.z]; ++counts[1][r][v.w]; }
            if (r == 1) { auto a = result[3 * i]; changed[0] += a.x != v.x || a.y != v.y; changed[1] += a.z != v.z || a.w != v.w; }
        }
        for (uint32_t method = 0; method < 2; ++method)
        {
            EXPECT_GT(changed[method], trials / 2u);
            for (uint32_t r = 0; r < 3; ++r) for (uint32_t id = 0; id < 5; ++id)
                EXPECT_LE(std::abs(double(counts[method][r][id]) / trials - .4), 6. * std::sqrt(.4 * .6 / trials));
        }
    }
}

CPU_TEST(LightFieldUniformOptions)
{
    LightField lf; LightField::Options o;
    o.representation = "DirectInterlaced"; o.repurposing = false;
    o.neighbors = "JointSpatioAngular"; o.jointNeighborSelection = "Weighted";
    o.jointPoolBuilder = "SSAT"; o.ssatSampler = "PrunedRace"; o.ssatScoreMode = "Uniform";
    o.ssatSpatialSigma = 6.f; o.ssatAngularSigma = 2.f;
    for (uint32_t step : {1u, 3u}) for (uint32_t cutoff : {2u, 6u})
    { o.ssatUniformSpatialStep = step; o.ssatUniformAngularCutoff = cutoff; lf.setOptions(o); }
    auto bad = o; bad.ssatUniformSpatialStep = 2; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.ssatUniformAngularCutoff = 3; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.ssatSampler = "Envelope"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.ssatCompatibility = "PositionNormal"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.jointPoolBuilder = "EPI"; EXPECT_THROW(lf.setOptions(bad));
}

GPU_TEST(LightFieldEPIFixedSlots)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    const char* shader = "Tests/Rendering/LFEPIFixedSlotTests.cs.slang";
    // Guard routing, all supported reuse depths, short/empty pools, tied keys,
    // invalid scores and reversed input order. General capacities stay general.
    for (uint32_t slots : {0u, 1u, 2u, 3u, 4u, 6u, 8u})
    for (uint32_t rounds : {1u, 3u, 8u})
    for (uint32_t route : {0u, 1u, 2u, 3u, 4u, 5u})
    {
        if (slots != 3u && slots != 6u && (route != 0u || rounds != 3u)) continue;
        auto defines = sg->getDefines();
        defines.add("LF_REUSE_SLOTS", std::to_string(slots));
        defines.add("LF_EPI_ROUNDS", std::to_string(rounds));
        defines.add("LF_EPI_MULTIROUND", route == 1u ? "0" : "1");
        defines.add("LF_SINGLETON_INTERLACED", route == 2u ? "0" : "1");
        defines.add("LF_EPI_UNIFORM_FAST", route == 3u ? "0" : "1");
        defines.add("LF_EPI_COMPATIBILITY", route == 4u ? "1" : "0");
        defines.add("LF_EPI_ZERO_FALLBACK", route == 5u ? "1" : "0");
        ctx.createProgram(shader, "oracle", defines, SlangCompilerFlags::FloatingPointModePrecise);
        constexpr uint32_t trials = 1024;
        ctx["gCount"] = trials; ctx.allocateStructuredBuffer("result", trials * rounds);
        ctx.runProgram(uint3(trials, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u);
            EXPECT_EQ(v.y, route == 0u && (slots == 3u || slots == 6u) ? slots : 0u);
        }
        if (route != 0u || rounds != 3u || (slots != 3u && slots != 6u)) continue;
        ctx.createProgram(shader, "rates", defines, SlangCompilerFlags::FloatingPointModePrecise);
        constexpr uint32_t samples = 65536;
        ctx["gCount"] = samples; ctx.allocateStructuredBuffer("result", samples * rounds);
        ctx.runProgram(uint3(samples, 1, 1));
        auto result = ctx.readBuffer<uint4>("result");
        uint32_t counts[3][12] = {}, changed = 0;
        for (uint32_t i = 0; i < samples; ++i)
        {
            changed += result[i * rounds].x != result[i * rounds + 1u].x;
            for (uint32_t r = 0; r < rounds; ++r)
            {
                auto v = result[i * rounds + r];
                EXPECT_EQ(v.y, 0u); EXPECT_EQ(v.z, slots); EXPECT_EQ(v.w, slots);
                for (uint32_t id = 0; id < 12; ++id) counts[r][id] += (v.x >> id) & 1u;
            }
        }
        const double p = double(slots) / 12.;
        EXPECT_GT(changed, samples / 2u);
        for (uint32_t r = 0; r < rounds; ++r) for (uint32_t id = 0; id < 12; ++id)
            EXPECT_LE(std::abs(double(counts[r][id]) - samples * p), 6. * std::sqrt(samples * p * (1. - p)) + 2.);
    }
}

GPU_TEST(LightFieldEPIReservoir)
{
    epiProgram(ctx, "singletonHeapOracle");
    ctx["gCount"] = 4096u; ctx.allocateStructuredBuffer("result", 4096);
    ctx.runProgram(uint3(4096, 1, 1));
    for (auto v : ctx.readBuffer<uint4>("result")) EXPECT_EQ(v.x, 0u);
    epiProgram(ctx, "reservoirOracle");
    ctx["gCount"] = 4096u; ctx.allocateStructuredBuffer("result", 4096);
    ctx.runProgram(uint3(4096, 1, 1));
    for (auto v : ctx.readBuffer<uint4>("result")) EXPECT_EQ(v.x, 0u);
    epiProgram(ctx, "reservoirRates");
    const uint32_t trials = 65536;
    ctx["gCount"] = trials; ctx.allocateStructuredBuffer("result", trials);
    ctx.runProgram(uint3(trials, 1, 1));
    uint32_t counts[3] = {}, pairs[3][3] = {};
    for (auto v : ctx.readBuffer<uint4>("result"))
    {
        EXPECT_LT(v.x, 3u); EXPECT_LT(v.y, 3u); EXPECT_NE(v.x, v.y); EXPECT_EQ(v.z, 3u);
        if (v.x < 3 && v.y < 3) { ++counts[v.x]; ++pairs[v.x][v.y]; }
    }
    const double weights[3] = {1., 2., 7.};
    for (uint32_t i = 0; i < 3; ++i)
    {
        double p = weights[i] / 10.;
        EXPECT_LE(std::abs(double(counts[i]) / trials - p), 6. * std::sqrt(p * (1. - p) / trials));
        for (uint32_t j = 0; j < 3; ++j) if (i != j)
        {
            double joint = p * weights[j] / (10. - weights[i]);
            EXPECT_LE(std::abs(double(pairs[i][j]) / trials - joint), 6. * std::sqrt(joint * (1. - joint) / trials));
        }
    }
}

GPU_TEST(LightFieldEPIProjection)
{
    auto lf = epiField(uint2(1440, 2560));
    epiProgram(ctx, "projectionOracle");
    LFCameraSnapshot camera = {};
    camera.origin = float3(3, -1, 2); camera.u = float3(.96f, .72f, 0);
    camera.v = float3(-.42f, .56f, 0); camera.w = float3(0, 0, -2);
    ctx["gLF"]["camera"].setBlob(camera); ctx["gLF"]["previousCamera"].setBlob(camera);
    ctx["gEPI"]["sigmaX"] = 1.f; ctx["gEPI"]["sigmaY"] = 1.f;
    ctx["gEPI"]["distanceCutoff"] = 0.f; ctx["gEPI"]["uniformScore"] = false;
    ctx["gCount"] = 4096u; ctx.allocateStructuredBuffer("result", 4096);
    for (uint32_t reverse : {0u, 1u})
    {
        auto p = lf.getParams(); p.reverseViews = reverse;
        ctx["gLF"]["params"].setBlob(p); ctx.runProgram(uint3(4096, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result")) EXPECT_EQ(v.x, 0u);
    }
}

GPU_TEST(LightFieldEPICompatibilityDistribution)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("LF_EPI_ROUNDS", "3"); defines.add("LF_SINGLETON_INTERLACED", "1");
    defines.add("LF_EPI_ZERO_FALLBACK", "1");
    ctx.createProgram("Tests/Rendering/LFEPICompatibilityTests.cs.slang", "main", defines,
        SlangCompilerFlags::FloatingPointModePrecise);
    constexpr uint32_t count = 131072;
    ctx["gCount"] = count; ctx.allocateStructuredBuffer("result", count);
    for (float alpha : {0.f, 0.5f, 0.75f, 1.f}) for (uint32_t testCase : {0u, 1u, 2u, 3u, 4u, 5u})
    {
        if (testCase == 3 && alpha != 1.f) continue;
        ctx["gAlpha"] = alpha; ctx["gCase"] = testCase;
        ctx.runProgram(uint3(count, 1, 1));
        double h[4] = {1., .5, .25, 0.};
        if (testCase == 1) for (auto& v : h) v = 0.;
        if (testCase == 2) { h[1] = h[2] = 0.; }
        if (testCase == 4) { h[1] = 1. / 16.; h[2] = 1. / 256.; }
        if (testCase == 5) { h[1] = 1.; h[2] = 0.; }
        double weights[4], expected[4] = {}, total = 0.;
        for (uint32_t j = 0; j < 4; ++j) { weights[j] = 1. - alpha + alpha * h[j]; total += weights[j]; }
        if (testCase == 3) { expected[0] = expected[1] = 1.; } // exp(-1000) is positive in the log race.
        else if (total == 0.) for (auto& v : expected) v = .5; // Uniform fallback: two of four.
        else if (testCase == 2 && alpha == 1.f)
        { expected[0] = 1.; expected[1] = expected[2] = expected[3] = 1. / 3.; }
        else for (uint32_t j = 0; j < 4; ++j)
        {
            // Exact inclusion probability for two sequential weighted draws
            // without replacement; independent of the implementation's race.
            expected[j] = weights[j] / total;
            for (uint32_t first = 0; first < 4; ++first)
                if (first != j && weights[first] > 0.)
                    expected[j] += weights[first] / total * weights[j] / (total - weights[first]);
        }
        uint32_t observed[3][4] = {}, differentRounds = 0;
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.w, 0u);
            differentRounds += v.x != v.y;
            for (uint32_t round = 0; round < 3; ++round) for (uint32_t j = 0; j < 4; ++j)
                observed[round][j] += (v[round] >> j) & 1u;
        }
        for (uint32_t round = 0; round < 3; ++round) for (uint32_t j = 0; j < 4; ++j)
            EXPECT_LE(std::abs(double(observed[round][j]) - count * expected[j]),
                8. * std::sqrt(count * expected[j] * (1. - expected[j])) + 2.);
        if (testCase != 3 && !(testCase == 5 && alpha == 1.f)) EXPECT_GT(differentRounds, count / 20);
    }
}

GPU_TEST(LightFieldEPISelection)
{
    auto lf = epiField(uint2(65, 17));
    std::vector<LFGroup> groups;
    std::vector<uint32_t> owners, offsets, stripes;
    lf.buildGroups(groups, owners); lf.buildEPIRowIndex(offsets, stripes);
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines(); defines.add("USE_ALPHA_TEST", "0"); defines.add("LF_ANALYTIC_EPI", "1");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene(); defines.add(scene->getSceneDefines());
    ctx.createProgram("Tests/Rendering/LFEPISelectionTests.cs.slang", "main", defines, SlangCompilerFlags::FloatingPointModePrecise);
    auto buffer = [&](const std::vector<uint32_t>& data) {
        return ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t), uint32_t(data.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
    };
    auto n = ctx["gNeighbors"];
    n["targetGroups"] = buffer(owners); n["epi"]["rowOffsets"] = buffer(offsets); n["epi"]["stripes"] = buffer(stripes);
    auto inverse = lf.certifyEPIInverse();
    n["epi"]["arithmeticLookup"] = true;
    n["epi"]["stripeGuard"] = inverse.stripeGuard; n["epi"]["periodSteps"] = inverse.periodSteps;
    n["epi"]["inversePitch"].setBlob(inverse.inversePitch);
    n["useEPIPrimaryGuide"] = false;
    n["epi"]["sigmaX"] = 1.f; n["epi"]["sigmaY"] = 1.f; n["epi"]["rowRadius"] = 1u;
    n["angularRadius"] = 4u; n["selectionSeed"] = 713u;
    n["mode"] = 4u; n["useCachedCoordinates"] = true;
    std::vector<float3> guidance(lf.targetCount());
    for (uint32_t id = 0; id < lf.targetCount(); ++id) guidance[id] = float3(float(int(id % 5u) - 2) * 7.5f, 0, 0);
    n["cachedGuidance"] = ctx.getDevice()->createStructuredBuffer(sizeof(float3), uint32_t(guidance.size()),
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, guidance.data());
    const uint32_t count = std::min(128u, uint32_t(groups.size()));
    ctx["gCount"] = count; ctx.allocateStructuredBuffer("result", count);
    for (uint32_t reverse = 0; reverse < 2; ++reverse)
    {
        auto p = lf.getParams(); p.reverseViews = reverse;
        n["lf"]["params"].setBlob(p);
        if (reverse) for (auto& group : groups) group.view = p.viewCount - 1u - group.view;
        n["groups"] = ctx.getDevice()->createStructuredBuffer(sizeof(LFGroup), uint32_t(groups.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, groups.data());
        for (uint32_t capacity : {0u, 1u, 4u, 8u}) for (bool uniform : {false, true})
        for (uint32_t viewBudget : {1u, 8u}) for (uint32_t legacyCount : {0u, 8u})
        for (uint32_t round = 0; round < 3; ++round)
        {
            n["selectionSeed"] = 713u + 0x9e3779b9u * round;
            n["freshSources"] = round == 0;
            n["epi"]["neighborCount"] = capacity; n["epi"]["uniformScore"] = uniform;
            n["epi"]["viewBudget"] = viewBudget;
            n["spatialCount"] = legacyCount; n["angularCount"] = legacyCount;
            n["epi"]["distanceCutoff"] = uniform ? 2.f : 0.f;
            ctx.runProgram(uint3(count, 1, 1));
            uint32_t selectedCount = 0;
            for (auto v : ctx.readBuffer<uint4>("result")) { EXPECT_EQ(v.x, 0u); selectedCount += v.y; }
            if (capacity > 0 && !uniform) EXPECT_GT(selectedCount, 0u);
        }
    }
}
}

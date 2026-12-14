#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include <random>
#include <set>

namespace Falcor
{
namespace
{
LightField::Options sameViewOptions()
{
    LightField::Options o;
    o.representation = "DirectInterlaced"; o.repurposing = false;
    o.neighbors = "RandomScreenDisk"; o.randomDiskSampling = "SameViewTableR10";
    o.angularNeighbors = 0; o.spatialNeighbors = 6; o.reuseSchedule = "Direct";
    return o;
}
}
CPU_TEST(LightFieldSameViewTableOptions)
{
    LightField lf;
    auto o = sameViewOptions();
    for (auto mode : {"Continuous", "DiscreteNominal"})
    for (auto gate : {"None", "SingleView"})
    for (uint32_t count : {0u, 3u, 6u})
    {
        o.interlacedViewMode = mode; o.randomDiskGeometry = gate; o.spatialNeighbors = count;
        o.rounds = 3; lf.setOptions(o); lf.beginFrame({1440, 2560}, *Camera::create());
    }
    auto bad = o; bad.spatialNeighbors = 7; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.filter = "Gaussian"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.repurposing = true; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.randomDiskGuiding = "PositionNormal"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.neighbors = "SpatialOnly"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.angularNeighbors = 1; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.reuseSchedule = "Compact"; EXPECT_THROW(lf.setOptions(bad));
    lf.setOptions(o); EXPECT_THROW(lf.beginFrame({1441, 2560}, *Camera::create()));
}

CPU_TEST(LightFieldSameViewSSAOptions)
{
    LightField lf;
    auto o = sameViewOptions();
    o.neighbors = "JointSpatioAngular"; o.jointPoolBuilder = "EPIDirect";
    o.jointNeighborSelection = "Weighted"; o.epiDirectCellEnumeration = true;
    o.rounds = 3; o.epiNeighbors = 6; o.randomDiskGeometry = "SingleView";
    for (uint32_t prefix : {1u, 2u, 3u})
    {
        o.epiDirectSpatialRounds = prefix; lf.setOptions(o);
        EXPECT_EQ(lf.getOptions().epiDirectSpatialRounds, prefix);
    }
    auto bad = o; bad.epiDirectSpatialRounds = 4; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.epiDirectSpatialRounds = 0; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.epiNeighbors = 3; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.epiDirectCellEnumeration = false; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.randomDiskSampling = "Distinct"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.interlacedViewMode = "DiscreteNominal"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.repurposing = true; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.filter = "Gaussian"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.randomDiskGeometry = "None"; lf.setOptions(bad);
    bad.epiGeometryGate = true; lf.setOptions(bad); // Angular gate is independently controlled.
}

CPU_TEST(LightFieldEPIDirectGeometryGateOptions)
{
    LightField lf;
    auto o = sameViewOptions();
    o.neighbors = "JointSpatioAngular"; o.jointPoolBuilder = "EPIDirect";
    o.jointNeighborSelection = "Weighted"; o.epiDirectCellEnumeration = true;
    o.randomDiskSampling = "Distinct"; o.epiGeometryGate = true; o.rounds = 3;
    lf.setOptions(o); EXPECT(lf.getOptions().epiGeometryGate);
    auto bad = o; bad.filter = "Gaussian"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.repurposing = true; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.epiCompatibilityAlpha = .5f; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.epiSparseCoverage = true; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.epiGeometryGate = false; lf.setOptions(bad);
}

GPU_TEST(LightFieldSameViewTableSampling)
{
    LightField lf;
    lf.setOptions(sameViewOptions()); lf.beginFrame({1440, 2560}, *Camera::create());
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFSameViewTableTests.cs.slang", "samples", sg->getDefines(), SlangCompilerFlags::FloatingPointModePrecise);
    ctx["gLF"]["params"].setBlob(lf.getParams());
    sg->bindShaderData(ctx.vars().getRootVar());
    std::mt19937 random(731);
    std::vector<uint4> cases;
    for (uint32_t i = 0; i < 8192; ++i)
    {
        uint32_t n = random() % 4320u, y = random() % 2560u;
        if (i % 8u == 0u) n = (i % 16u == 0u ? 0u : 4319u);
        if (i % 9u == 0u) y = (i % 18u == 0u ? 0u : 2559u);
        for (uint32_t flags = 0; flags < 4; ++flags)
            cases.emplace_back(y * 4320u + n, i * 1000003u + 100000u, i % 5u == 0u ? 3u : 6u, flags);
    }
    ctx["gCount"] = uint32_t(cases.size());
    ctx.allocateStructuredBuffer("gCases", uint32_t(cases.size()), cases.data());
    ctx.allocateStructuredBuffer("result", uint32_t(cases.size()) * 22u);
    ctx.runProgram(uint3(uint32_t(cases.size()), 1, 1));
    auto result = ctx.readBuffer<uint32_t>("result");
    uint64_t accepted = 0, requested = 0, differentRounds = 0, interiorAccepted = 0, interiorRequested = 0;
    for (size_t c = 0; c < cases.size(); ++c)
    {
        EXPECT_EQ(result[22*c+18], 0u) << "Case " << c;
        const auto input = cases[c];
        const uint32_t n = input.x % 4320, y = input.x / 4320;
        const bool interior = n >= 116u && n < 4320u-116u && y >= 38u && y < 2560u-38u;
        int64_t phase = (int64_t(n)*1000000 + int64_t(y)*451077 - 5487600) % 18449000;
        if (phase < 0) phase += 18449000;
        EXPECT_EQ(result[22*c+19], uint32_t(66*phase/18449000));
        EXPECT_EQ(result[22*c+20], uint32_t(66*phase%18449000));
        bool changed = false;
        for (uint32_t i = 0; i < input.z; ++i)
        {
            changed |= result[22*c+i] != result[22*c+6+i];
            for (uint32_t r = 0; r < 3; ++r)
            {
                bool valid = result[22*c+6*r+i] != ~0u;
                accepted += valid; ++requested;
                if (interior) { interiorAccepted += valid; ++interiorRequested; }
            }
        }
        differentRounds += changed;
        if (c % 4u != 0u)
            for (uint32_t i = 0; i < 18; ++i) EXPECT_EQ(result[22*c+i], result[22*(c-c%4u)+i]);
    }
    EXPECT_GT(differentRounds, cases.size()*9/10);
    EXPECT_GT(interiorAccepted, interiorRequested*98/100);
    logInfo("SameViewTableR10: {} cases, accepted {}/{}, interior {}/{}, changed rounds {}", cases.size(), accepted, requested,
        interiorAccepted, interiorRequested, differentRounds);
}
}

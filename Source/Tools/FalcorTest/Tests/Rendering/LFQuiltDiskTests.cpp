// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

namespace Falcor
{
namespace
{
const float2 kOffsets[] = {{0, 0}, {.25f, 0}, {-.25f, .5f}, {-1, 0}, {0, -1}, {1, 0}, {0, 1}, {.5f, -.5f}};
LFParams quiltParams(uint2 tile)
{
    LightField lf;
    LightField::Options o;
    o.representation = "Quilt"; o.repurposing = false; o.neighbors = "QuiltEPIDisk";
    lf.setOptions(o); lf.beginFrame(tile * uint2(11, 6), *Camera::create());
    return lf.getParams();
}
uint32_t address(LFParams p, uint32_t view, uint2 local)
{
    const uint2 tile = p.frameDim / p.quiltGrid;
    uint2 pixel = uint2(view % p.quiltGrid.x, p.quiltGrid.y - 1u - view / p.quiltGrid.x) * tile + local;
    return pixel.y * p.frameDim.x + pixel.x;
}
void setupQuilt(GPUUnitTestContext& ctx, const char* entry, LFParams p)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFQuiltDiskTests.cs.slang", entry, sg->getDefines(), SlangCompilerFlags::FloatingPointModePrecise);
    ctx["gLF"]["params"].setBlob(p);
    ctx["gDisk"]["offsets"] = ctx.getDevice()->createTexture1D(8, ResourceFormat::RG32Float, 1, 1, kOffsets);
    ctx["gDisk"]["offsetCount"] = 8u;
    ctx["gDisk"]["pureEPI"] = false;
    sg->bindShaderData(ctx.vars().getRootVar());
}
}

CPU_TEST(LightFieldQuiltDiskOptions)
{
    LightField lf;
    LightField::Options o;
    o.neighbors = "QuiltEPIDisk";
    EXPECT_THROW(lf.setOptions(o));
    o.representation = "DirectInterlaced"; o.repurposing = false;
    EXPECT_THROW(lf.setOptions(o));
    o.representation = "Quilt";
    for (uint32_t count : {0u, 1u, 2u, 65u, 66u})
    {
        o.quiltViewCount = count;
        lf.setOptions(o);
        EXPECT_EQ(lf.getOptions().quiltViewCount, count);
    }
    auto bad = o; bad.quiltViewCount = 67u; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.spatialRadius = 0.f; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.spatialRadius = std::numeric_limits<float>::infinity(); EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.epiGuided = false; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.angularRefill = true; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.repurposing = true; EXPECT_THROW(lf.setOptions(bad));
    for (uint32_t rounds : {1u, 2u, 3u, 8u})
    {
        auto multiRound = o; multiRound.rounds = rounds;
        lf.setOptions(multiRound);
        EXPECT_EQ(lf.getOptions().rounds, rounds);
    }
    bad = o; bad.rounds = 0; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.rounds = 9; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.neighbors = "SpatialOnly"; bad.rounds = 2; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.jointPoolBuilder = "EPI"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.quiltPureEPI = true; lf.setOptions(bad);
    EXPECT(lf.getOptions().quiltPureEPI);
    bad.quiltViewCount = 1; lf.setOptions(bad); // Ignored by Pure EPI, like the disk radius.
    bad.quiltViewCount = 0; lf.setOptions(bad);
    bad.representation = "DirectInterlaced"; bad.neighbors = "SpatialOnly";
    EXPECT_THROW(lf.setOptions(bad));
    // The new view-window control has no effect on the interlaced option contract.
    o.representation = "DirectInterlaced"; o.neighbors = "SpatialOnly"; o.quiltViewCount = 0;
    lf.setOptions(o);
    EXPECT_EQ(lf.getOptions().neighbors, "SpatialOnly");
}

CPU_TEST(LightFieldQuiltCombinedSAOptions)
{
    LightField lf;
    LightField::Options o;
    o.representation = "Quilt"; o.repurposing = false; o.neighbors = "QuiltEPIDisk";
    o.quiltCombinedSA = true;
    for (uint32_t s : {0u, 3u, 8u})
    for (uint32_t a : {0u, 3u, 8u})
    for (uint32_t views : {0u, 1u, 8u, 65u})
    {
        o.spatialNeighbors = s; o.angularNeighbors = a; o.quiltAngularViewCount = views;
        lf.setOptions(o);
        EXPECT(lf.getOptions().quiltCombinedSA);
        EXPECT_EQ(lf.getOptions().spatialNeighbors, s);
        EXPECT_EQ(lf.getOptions().angularNeighbors, a);
        EXPECT_EQ(lf.getOptions().quiltAngularViewCount, views);
    }
    auto bad = o; bad.quiltPureEPI = true; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.quiltAngularViewCount = 66; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.spatialNeighbors = 9; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.angularNeighbors = 9; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.representation = "DirectInterlaced"; bad.neighbors = "SpatialOnly";
    EXPECT_THROW(lf.setOptions(bad));
    bad.quiltCombinedSA = false; lf.setOptions(bad);
    EXPECT_EQ(lf.getOptions().neighbors, "SpatialOnly");
}

GPU_TEST(LightFieldQuiltCombinedSA)
{
    const uint2 tile(32, 24);
    const auto p = quiltParams(tile);
    std::vector<uint4> cases;
    for (uint32_t own : {0u, 12u, 32u, 54u, 65u})
    for (uint2 local : {uint2(0), tile / 2u, tile - uint2(1)})
    for (uint32_t reverse : {0u, 1u})
    for (uint2 counts : {uint2(3, 3), uint2(4, 2), uint2(2, 4), uint2(6, 0), uint2(0, 6), uint2(8, 8), uint2(0)})
    for (uint32_t cap : {0u, 1u, 8u, 32u, 65u})
    for (float shear : {-2.375f, 0.f, 2.375f, 100.f, std::numeric_limits<float>::quiet_NaN()})
    for (uint32_t seed = 0; seed < 4; ++seed)
    {
        uint32_t bits; std::memcpy(&bits, &shear, sizeof(bits));
        cases.emplace_back(address(p, own, local), bits, reverse, counts.x | (counts.y << 4u) | (cap << 8u));
    }
    setupQuilt(ctx, "combinedCases", p);
    ctx["gDisk"]["radius"] = 10.f;
    ctx["gCaseCount"] = uint32_t(cases.size());
    ctx.allocateStructuredBuffer("gCases", uint32_t(cases.size()), cases.data());
    ctx.allocateStructuredBuffer("result", uint32_t(cases.size()) * 17u);
    ctx.runProgram(uint3(uint32_t(cases.size()), 1, 1));
    auto result = ctx.readBuffer<uint32_t>("result");
    for (size_t c = 0; c < cases.size(); ++c)
    {
        const auto input = cases[c];
        const uint2 pixel(input.x % p.frameDim.x, input.x / p.frameDim.x), local = pixel % tile;
        const uint32_t own = (5u - pixel.y / tile.y) * 11u + pixel.x / tile.x;
        const uint32_t s = input.w & 15u, a = (input.w >> 4u) & 15u, cap = input.w >> 8u;
        float shear; std::memcpy(&shear, &input.y, sizeof(shear));
        // Spatial slots must be one unmodified contiguous run of the disk table,
        // including self hits and empty boundary slots, even with NaN EPI guidance.
        bool matchesDisk = false;
        for (uint32_t start = 0; start < 8; ++start)
        {
            bool matches = true;
            for (uint32_t i = 0; i < s; ++i)
            {
                const auto offset = kOffsets[(start + i) % 8u];
                const int x = int(local.x) + int(offset.x * 10.f), y = int(local.y) + int(offset.y * 10.f);
                const uint32_t expected = x < 0 || y < 0 || x >= int(tile.x) || y >= int(tile.y) ? ~0u : address(p, own, uint2(x, y));
                matches = matches && result[17u * c + i] == expected;
            }
            matchesDisk = matchesDisk || matches;
        }
        EXPECT(matchesDisk) << "Case " << c;
        // Independently enumerate exact EPI addresses, then apply the capped
        // centered support. Angular donors must be distinct and have no disk offset.
        std::vector<uint32_t> validViews;
        std::vector<uint32_t> ids(66, ~0u);
        for (uint32_t v = 0; v < 66; ++v)
        {
            const float x = std::floor(float(local.x) + shear * float(int(v) - int(own)) * (input.z ? -1.f : 1.f) + .5f);
            if (std::isfinite(x) && x >= 0.f && x < float(tile.x))
            {
                ids[v] = address(p, v, uint2(uint32_t(x), local.y)); validViews.push_back(v);
            }
        }
        if (!validViews.empty() && cap != 0u && validViews.size() > cap + 1u)
        {
            const uint32_t width = cap + 1u;
            const uint32_t first = std::clamp(own > width / 2 ? own - width / 2 : 0u,
                validViews.front(), validViews.back() + 1u - width);
            validViews.erase(std::remove_if(validViews.begin(), validViews.end(),
                [&](uint32_t v) { return v < first || v >= first + width; }), validViews.end());
        }
        validViews.erase(std::remove(validViews.begin(), validViews.end(), own), validViews.end());
        std::set<uint32_t> allowed, selected;
        for (auto v : validViews) allowed.insert(ids[v]);
        const uint32_t draws = std::min(a, uint32_t(allowed.size()));
        for (uint32_t i = s; i < 16; ++i)
        {
            const uint32_t id = result[17u * c + i];
            if (i >= s + draws) { EXPECT_EQ(id, ~0u); continue; }
            EXPECT(allowed.count(id) != 0) << "Case " << c;
            EXPECT(selected.insert(id).second) << "Case " << c;
        }
        EXPECT_EQ(result[17u * c + 16u], 0u) << "S/A endpoint differs in case " << c;
    }
}

GPU_TEST(LightFieldQuiltDiskAddressing)
{
    const uint2 tile(32, 24);
    for (uint32_t reverse : {0u, 1u})
    for (uint32_t own : {0u, 31u, 65u})
    for (uint2 local : {uint2(0), uint2(7, 6), tile - uint2(1)})
    {
        auto p = quiltParams(tile); p.reverseViews = reverse;
        setupQuilt(ctx, "addresses", p);
        ctx["gTarget"] = address(p, own, local);
        ctx["gDisk"]["radius"] = 2.4f;
        for (float shear : {-2.375f, 0.f, 1.25f})
        {
            ctx["gShear"] = shear;
            ctx.allocateStructuredBuffer("result", 66 * 8);
            ctx.runProgram(uint3(66 * 8, 1, 1));
            const auto result = ctx.readBuffer<uint32_t>("result");
            for (uint32_t view = 0; view < 66; ++view)
            for (uint32_t i = 0; i < 8; ++i)
            {
                float dv = float(int(view) - int(own)) * (reverse ? -1.f : 1.f);
                int x = int(std::floor(float(local.x) + shear * dv + .5f)) + int(kOffsets[i].x * 2.4f);
                int y = int(local.y) + int(kOffsets[i].y * 2.4f);
                uint32_t expected = x < 0 || y < 0 || x >= int(tile.x) || y >= int(tile.y) ? ~0u : address(p, view, uint2(x, y));
                EXPECT_EQ(result[view * 8 + i], expected);
            }
        }
    }
}

GPU_TEST(LightFieldQuiltPureEPI)
{
    const uint32_t trials = 4096;
    const auto p = quiltParams(uint2(64));
    setupQuilt(ctx, "samples", p);
    ctx["gDisk"]["pureEPI"] = true;
    ctx["gDisk"]["radius"] = 1000.f; // Must have no effect on angular-only addresses.
    ctx["gShear"] = 0.f;
    for (uint32_t own : {0u, 12u, 54u, 65u})
    for (uint32_t requested : {0u, 1u, 2u, 8u, 32u, 66u})
    {
        ctx["gTarget"] = address(p, own, uint2(32));
        ctx["gDisk"]["viewCount"] = requested;
        ctx.allocateStructuredBuffer("result", trials * 16);
        ctx.runProgram(uint3(trials, 1, 1));
        const auto result = ctx.readBuffer<uint32_t>("result");
        // Pure EPI always considers the full array, regardless of the disk setting.
        uint32_t count = 66, first = 0;
        const uint32_t draws = std::min(6u, count - 1u);
        std::vector<uint32_t> histogram(66, 0);
        std::vector<std::vector<uint32_t>> slotHistogram(6, std::vector<uint32_t>(66, 0));
        for (uint32_t trial = 0; trial < trials; ++trial)
        {
            std::set<uint32_t> views;
            for (uint32_t slot = 0; slot < 16; ++slot)
            {
                const uint32_t id = result[trial * 16 + slot];
                if (slot >= draws) { EXPECT_EQ(id, ~0u); continue; }
                EXPECT_LT(id, p.frameDim.x * p.frameDim.y);
                uint2 pixel(id % p.frameDim.x, id / p.frameDim.x);
                uint32_t view = (5u - pixel.y / 64u) * 11u + pixel.x / 64u;
                EXPECT(view >= first && view < first + count && view != own);
                EXPECT_EQ(pixel.x % 64u, 32u); EXPECT_EQ(pixel.y % 64u, 32u);
                EXPECT(views.insert(view).second);
                ++histogram[view]; ++slotHistogram[slot][view];
            }
            EXPECT_EQ(views.size(), size_t(draws));
        }
        for (uint32_t view = first; view < first + count; ++view)
        {
            if (view == own) { EXPECT_EQ(histogram[view], 0u); continue; }
            double expected = double(trials) * draws / (count - 1);
            EXPECT(std::abs(double(histogram[view]) - expected) < 7 * std::sqrt(expected) + 2);
            expected = double(trials) / (count - 1);
            for (uint32_t slot = 0; slot < draws; ++slot)
                EXPECT(std::abs(double(slotHistogram[slot][view]) - expected) < 7 * std::sqrt(expected) + 2);
        }
    }
    // Check signed fractional EPI projection and tile bounds, including reverse views.
    for (uint32_t reverse : {0u, 1u})
    {
        auto q = p; q.reverseViews = reverse;
        setupQuilt(ctx, "addresses", q);
        ctx["gDisk"]["pureEPI"] = true; ctx["gDisk"]["radius"] = 1000.f;
        ctx["gTarget"] = address(q, 32, uint2(7, 6)); ctx["gShear"] = 2.375f;
        ctx.allocateStructuredBuffer("result", 66 * 8); ctx.runProgram(uint3(66 * 8, 1, 1));
        auto result = ctx.readBuffer<uint32_t>("result");
        for (uint32_t view = 0; view < 66; ++view)
        for (uint32_t i = 0; i < 8; ++i)
        {
            const int x = int(std::floor(7.f + 2.375f * (int(view) - 32) * (reverse ? -1.f : 1.f) + .5f));
            EXPECT_EQ(result[view * 8 + i], x < 0 || x >= 64 ? ~0u : address(q, view, uint2(x, 6)));
        }
    }
    // No other view contains an address: all six slots stay null.
    setupQuilt(ctx, "samples", p);
    ctx["gDisk"]["pureEPI"] = true; ctx["gDisk"]["radius"] = 10.f;
    ctx["gDisk"]["viewCount"] = 0u; ctx["gTarget"] = address(p, 32, uint2(32));
    ctx["gShear"] = 100.f;
    ctx.allocateStructuredBuffer("result", 64 * 16); ctx.runProgram(uint3(64, 1, 1));
    for (auto id : ctx.readBuffer<uint32_t>("result")) EXPECT_EQ(id, ~0u);
}

GPU_TEST(LightFieldQuiltPureEPIInBounds)
{
    const uint32_t trials = 4096;
    const auto p = quiltParams(uint2(64));
    setupQuilt(ctx, "samples", p);
    ctx["gDisk"]["pureEPI"] = true;
    ctx["gDisk"]["radius"] = 1000.f;
    ctx["gDisk"]["viewCount"] = 2u; // Must not restrict the valid angular domain.
    ctx["gTarget"] = address(p, 0, uint2(0, 32));
    for (uint32_t eligible = 0; eligible <= 65; ++eligible)
    {
        // Views 1..eligible project inside this tile; all later views are outside.
        const float shear = eligible ? 63.25f / (float(eligible) + .25f) : 100.f;
        ctx["gShear"] = shear;
        ctx.allocateStructuredBuffer("result", trials * 16);
        ctx.runProgram(uint3(trials, 1, 1));
        const auto result = ctx.readBuffer<uint32_t>("result");
        const uint32_t draws = std::min(6u, eligible);
        std::vector<uint32_t> histogram(66, 0);
        std::vector<std::vector<uint32_t>> slots(6, std::vector<uint32_t>(66, 0));
        for (uint32_t trial = 0; trial < trials; ++trial)
        {
            std::set<uint32_t> views;
            for (uint32_t slot = 0; slot < 16; ++slot)
            {
                const uint32_t id = result[trial * 16 + slot];
                if (slot >= draws) { EXPECT_EQ(id, ~0u); continue; }
                EXPECT_LT(id, p.frameDim.x * p.frameDim.y);
                if (id >= p.frameDim.x * p.frameDim.y) continue;
                const uint2 pixel(id % p.frameDim.x, id / p.frameDim.x);
                const uint32_t view = (5u - pixel.y / 64u) * 11u + pixel.x / 64u;
                EXPECT(view > 0 && view <= eligible);
                EXPECT_EQ(pixel.x % 64u, uint32_t(std::floor(shear * float(view) + .5f)));
                EXPECT_EQ(pixel.y % 64u, 32u);
                EXPECT(views.insert(view).second);
                ++histogram[view]; ++slots[slot][view];
            }
            EXPECT_EQ(views.size(), size_t(draws));
        }
        for (uint32_t view = 1; view <= eligible; ++view)
        {
            double expected = double(trials) * draws / eligible;
            EXPECT(std::abs(double(histogram[view]) - expected) < 7 * std::sqrt(expected) + 2);
            expected = double(trials) / eligible;
            for (uint32_t slot = 0; slot < draws; ++slot)
                EXPECT(std::abs(double(slots[slot][view]) - expected) < 7 * std::sqrt(expected) + 2);
        }
    }
}

GPU_TEST(LightFieldQuiltPureEPIIntervals)
{
    for (uint2 tile : {uint2(1), uint2(32, 24), uint2(372, 682)})
    {
        const auto p = quiltParams(tile);
        std::vector<uint4> cases;
        auto add = [&](uint32_t own, uint2 local, float shear)
        {
            uint32_t bits; std::memcpy(&bits, &shear, sizeof(bits));
            for (uint32_t reverse : {0u, 1u})
                cases.emplace_back(address(p, own, local), bits, reverse, 1u);
        };
        for (uint32_t own = 0; own < 66; ++own)
        for (uint2 local : {uint2(0), tile / 2u, tile - uint2(1)})
        {
            for (float shear : {0.f, -.0f, .5f, -.5f, 1.f, -1.f, 12.f, -12.f, 1e-30f, -1e-30f,
                std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::quiet_NaN()}) add(own, local, shear);
            // Exercise each half-pixel boundary and both adjacent FP32 values.
            for (int dv : {-65, -32, -2, -1, 1, 2, 32, 65})
            {
                if (int(own) + dv < 0 || int(own) + dv >= 66) continue;
                for (float edge : {-.5f, float(tile.x) - .5f})
                {
                    const float shear = (edge - float(local.x)) / float(dv);
                    add(own, local, shear);
                    add(own, local, std::nextafter(shear, -std::numeric_limits<float>::infinity()));
                    add(own, local, std::nextafter(shear, std::numeric_limits<float>::infinity()));
                }
            }
        }
        setupQuilt(ctx, "intervals", p);
        ctx["gDisk"]["pureEPI"] = true; ctx["gDisk"]["radius"] = 1000.f;
        ctx["gCaseCount"] = uint32_t(cases.size());
        ctx.allocateStructuredBuffer("gCases", uint32_t(cases.size()), cases.data());
        ctx.allocateStructuredBuffer("result", uint32_t(cases.size()) * 4u);
        ctx.runProgram(uint3(uint32_t(cases.size()), 1, 1));
        const auto result = ctx.readBuffer<uint32_t>("result");
        for (size_t i = 0; i < cases.size(); ++i)
        {
            EXPECT_EQ(result[4 * i], 0u) << "Case " << i << " tile width " << tile.x;
            EXPECT_EQ(result[4 * i + 2], std::min(6u, result[4 * i + 1]));
        }
    }
}

GPU_TEST(LightFieldQuiltDiskSampling)
{
    const uint32_t trials = 4096;
    auto p = quiltParams(uint2(64));
    setupQuilt(ctx, "samples", p);
    ctx["gShear"] = 0.f;
    ctx["gDisk"]["radius"] = 7.f;
    for (uint32_t own : {0u, 32u, 65u})
    for (uint32_t requested : {0u, 1u, 2u, 7u, 13u, 66u})
    {
        ctx["gTarget"] = address(p, own, uint2(32));
        ctx["gDisk"]["viewCount"] = requested;
        ctx.allocateStructuredBuffer("result", trials * 16);
        ctx.runProgram(uint3(trials, 1, 1));
        auto result = ctx.readBuffer<uint32_t>("result");
        uint32_t count = requested ? requested : 66;
        uint32_t first = std::min(own > count / 2 ? own - count / 2 : 0u, 66u - count);
        std::vector<uint32_t> histogram(66, 0), firstSlot(66, 0);
        for (uint32_t trial = 0; trial < trials; ++trial)
        {
            std::set<uint32_t> strata;
            for (uint32_t slot = 0; slot < 16; ++slot)
            {
                uint32_t id = result[trial * 16 + slot];
                if (slot >= 6) { EXPECT_EQ(id, ~0u); continue; }
                EXPECT_LT(id, p.frameDim.x * p.frameDim.y);
                uint2 pixel(id % p.frameDim.x, id / p.frameDim.x);
                uint32_t view = (5u - pixel.y / 64u) * 11u + pixel.x / 64u;
                EXPECT(view >= first && view < first + count);
                ++histogram[view]; if (slot == 0) ++firstSlot[view];
                int dx = int(pixel.x % 64u) - 32, dy = int(pixel.y % 64u) - 32;
                EXPECT_LE(dx * dx + dy * dy, 49);
                if (count == 66) strata.insert(view / 11u);
            }
            if (count == 66) EXPECT_EQ(strata.size(), size_t(6));
        }
        for (uint32_t view = first; view < first + count; ++view)
        {
            double expected = double(trials) * 6 / count;
            EXPECT(std::abs(double(histogram[view]) - expected) < 7 * std::sqrt(expected) + 2);
            expected = double(trials) / count;
            EXPECT(std::abs(double(firstSlot[view]) - expected) < 7 * std::sqrt(expected) + 2);
        }
    }
    // No retries or clamping into another tile, even when every proposal is outside.
    p = quiltParams(uint2(1));
    setupQuilt(ctx, "samples", p);
    const float2 outside(1, 0);
    ctx["gDisk"]["offsets"] = ctx.getDevice()->createTexture1D(1, ResourceFormat::RG32Float, 1, 1, &outside);
    ctx["gDisk"]["offsetCount"] = 1u; ctx["gDisk"]["radius"] = 2.f; ctx["gDisk"]["viewCount"] = 0u;
    ctx["gTarget"] = 0u; ctx["gShear"] = 0.f;
    ctx.allocateStructuredBuffer("result", 64 * 16); ctx.runProgram(uint3(64, 1, 1));
    for (auto id : ctx.readBuffer<uint32_t>("result")) EXPECT_EQ(id, ~0u);
}
}

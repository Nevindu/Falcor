// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "ReSTIRPathTracing/LFSameViewRect.h"
#include "Utils/Sampling/SampleGenerator.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <random>

namespace Falcor
{
namespace
{
LightField::Options rectOptions()
{
    LightField::Options o;
    o.representation = "DirectInterlaced"; o.interlacedViewMode = "DiscreteNominal";
    o.filter = "Point"; o.repurposing = false; o.neighbors = "RandomScreenDisk";
    o.randomDiskSampling = "SameViewRect"; o.spatialNeighbors = 6; o.angularNeighbors = 0;
    o.reuseSchedule = "Direct";
    return o;
}
uint32_t hash32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
uint32_t below(uint32_t& state, uint32_t bound)
{
    const uint32_t threshold = (0u - bound) % bound;
    for (;;)
    {
        state += 0x9e3779b9u;
        const uint64_t product = uint64_t(hash32(state)) * bound;
        if (uint32_t(product) >= threshold) return uint32_t(product >> 32);
    }
}
std::array<uint32_t, 16> cpuSelect(const std::vector<uint32_t>& pool, uint4 key)
{
    std::array<uint32_t, 16> result; result.fill(~0u);
    const uint32_t count = uint32_t(pool.size()), take = std::min(key.w, count);
    std::vector<uint32_t> ranks;
    uint32_t state = hash32(key.y ^ hash32(key.x ^ 0x53565243u) ^ hash32(key.z ^ 0x524f554eu));
    if (count <= key.w) for (uint32_t i = 0; i < take; ++i) ranks.push_back(i);
    else for (uint32_t end = count - take; end < count; ++end)
    {
        uint32_t t = below(state, end + 1u);
        ranks.push_back(std::find(ranks.begin(), ranks.end(), t) == ranks.end() ? t : end);
    }
    for (uint32_t i = 0; i < take; ++i) result[i] = pool[ranks[i]];
    std::sort(result.begin(), result.end());
    return result;
}
std::vector<uint32_t> literalPool(const std::vector<uint32_t>& map, uint32_t stride, uint32_t height,
    uint32_t target, uint32_t rx, uint32_t ry)
{
    auto camera = [&](uint32_t id) { return (map[id / 4u] >> (8u * (id % 4u))) & 255u; };
    const uint32_t n0 = target % stride, y0 = target / stride, j = camera(target);
    std::vector<uint32_t> pool;
    for (int y = std::max(0, int(y0) - int(ry)); y <= std::min(int(height) - 1, int(y0) + int(ry)); ++y)
    for (int n = std::max(0, int(n0) - int(rx)); n <= std::min(int(stride) - 1, int(n0) + int(rx)); ++n)
    {
        const uint32_t id = uint32_t(y) * stride + uint32_t(n);
        if (id != target && camera(id) == j) pool.push_back(id);
    }
    return pool;
}
ref<Buffer> upload(GPUUnitTestContext& ctx, const std::vector<uint32_t>& data)
{
    const uint32_t zero = 0;
    return ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t), uint32_t(std::max(size_t(1), data.size())),
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.empty() ? &zero : data.data());
}
void program(GPUUnitTestContext& ctx, const char* entry)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFSameViewRectTests.cs.slang", entry, sg->getDefines(), SlangCompilerFlags::FloatingPointModePrecise);
}
}

CPU_TEST(LightFieldSameViewRectOptions)
{
    LightField lf; auto o = rectOptions();
    for (uint32_t slots : {0u, 1u, 3u, 6u})
    for (const auto* gate : {"None", "SingleView"})
    {
        o.spatialNeighbors = slots; o.randomDiskGeometry = gate;
        lf.setOptions(o); EXPECT_EQ(lf.getOptions().sameViewRectRadiusN, 116u); EXPECT_EQ(lf.getOptions().sameViewRectRadiusY, 37u);
    }
    for (uint32_t invalid = 0; invalid < 7; ++invalid)
    {
        auto bad = o;
        if (invalid == 0) bad.interlacedViewMode = "Continuous";
        if (invalid == 1) bad.filter = "Gaussian";
        if (invalid == 2) bad.repurposing = true;
        if (invalid == 3) bad.spatialNeighbors = 7;
        if (invalid == 4) bad.sameViewRectRadiusN = 32768;
        if (invalid == 5) { bad.sameViewRectRadiusN = 300; bad.sameViewRectRadiusY = 200; }
        if (invalid == 6) bad.randomDiskGuiding = "PositionNormal";
        EXPECT_THROW(lf.setOptions(bad));
    }
    o.sameViewRectRadiusN = 0; o.sameViewRectRadiusY = 0; lf.setOptions(o);
    o = rectOptions(); o.neighbors = "JointSpatioAngular"; o.jointPoolBuilder = "EPIDirect";
    o.jointNeighborSelection = "Weighted"; o.epiDirectNominal = true; o.epiDirectNominalRankTiles = true;
    o.epiDirectSpatialRounds = 2; o.rounds = 3; o.epiNeighbors = 6; o.randomDiskGeometry = "SingleView";
    lf.setOptions(o);
}

GPU_TEST(LightFieldSameViewRectValidate)
{
    const auto env = getEnvironmentVariable("LF_RECT_OUT");
    FALCOR_CHECK(env.has_value(), "LF_RECT_OUT is required for compute-only validation output");
    const auto out = std::filesystem::path(*env);
    const bool small = getEnvironmentVariable("LF_RECT_SMALL").has_value();
    const uint2 dim = small ? uint2(48, 32) : uint2(1440, 2560);
    const uint32_t stride = 3u * dim.x, total = stride * dim.y;
    nlohmann::json report = {{"rendering", false}, {"timingBenchmark", false}, {"dimensions", {dim.x, dim.y}},
        {"radiusN", 116}, {"radiusY", 37}, {"orders", nlohmann::json::array()}};
    std::vector<uint32_t> priorPatterns, priorRanges, priorOffsets;
    for (uint32_t reverse = 0; reverse < 2; ++reverse)
    {
        LightField lf; auto o = rectOptions();
        o.calibrationProfile = (out / ("calibration-" + std::to_string(reverse) + ".json")).string();
        lf.setOptions(o); lf.beginFrame(dim, *Camera::create());
        std::vector<uint32_t> offsets, addresses, views;
        lf.buildEPINominalIndex(ctx.getDevice(), offsets, addresses, views);
        const auto start = std::chrono::steady_clock::now();
        auto tables = buildLFSameViewRectTables(stride, dim.y, lf.getParams().viewCount, offsets, addresses, views, 116u, 37u);
        const double buildSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (reverse == 0)
        { priorPatterns = tables.targetPatterns; priorRanges = tables.patternRanges; priorOffsets = tables.packedOffsets; }
        else
        {
            EXPECT(tables.targetPatterns == priorPatterns); EXPECT(tables.patternRanges == priorRanges);
            EXPECT(tables.packedOffsets == priorOffsets); // Reversal relabels cameras; membership must not change.
        }
        const auto patterns = upload(ctx, tables.targetPatterns), ranges = upload(ctx, tables.patternRanges), codes = upload(ctx, tables.packedOffsets);
        const auto map = upload(ctx, views);
        auto bind = [&](bool oracle)
        {
            ctx["gLF"]["params"].setBlob(lf.getParams()); ctx["gLF"]["camera"].setBlob(lf.getCameraSnapshot());
            ctx["gRect"]["targetPatterns"] = patterns; ctx["gRect"]["patternRanges"] = ranges; ctx["gRect"]["packedOffsets"] = codes;
            ctx["gRect"]["radiusN"] = 116u; ctx["gRect"]["radiusY"] = 37u;
            if (oracle) ctx["packedViews"] = map;
        };
        std::mt19937 rng(7612);
        std::vector<uint4> cases;
        for (uint32_t i = 0; i < 4096u; ++i)
        {
            uint32_t n = rng() % stride, y = rng() % dim.y;
            if (i % 4u == 0u) n = i % 8u == 0u ? 0u : stride - 1u;
            if (i % 5u == 0u) y = i % 10u == 0u ? 0u : dim.y - 1u;
            for (uint32_t cap : {0u, 1u, 3u, 6u}) cases.emplace_back(y * stride + n, 100000u + i, i % 3u, cap);
        }
        program(ctx, "oracle"); bind(true); ctx["gCount"] = uint32_t(cases.size());
        ctx.allocateStructuredBuffer("keys", uint32_t(cases.size()), cases.data());
        ctx.allocateStructuredBuffer("result", uint32_t(cases.size()));
        ctx.allocateStructuredBuffer("selectedIDs", uint32_t(cases.size()) * 16u);
        for (uint32_t first = 0; first < cases.size(); first += 128u)
        { ctx["gBase"] = first; ctx.runProgram(uint3(std::min(128u, uint32_t(cases.size()) - first), 1, 1)); ctx.getDevice()->getRenderContext()->submit(true); }
        const auto results = ctx.readBuffer<uint4>("result"); const auto selected = ctx.readBuffer<uint32_t>("selectedIDs");
        uint64_t failures = 0, idMismatches = 0;
        for (size_t c = 0; c < cases.size(); c += 4)
        {
            const auto pool = literalPool(views, stride, dim.y, cases[c].x, 116, 37);
            for (size_t k = 0; k < 4; ++k)
            {
                failures += results[c + k].x;
                const auto expected = cpuSelect(pool, cases[c + k]);
                for (uint32_t slot = 0; slot < 16; ++slot) idMismatches += expected[slot] != selected[16 * (c + k) + slot];
            }
        }
        EXPECT_EQ(failures, 0ull); EXPECT_EQ(idMismatches, 0ull);
        // Same inputs must be deterministic, while frame/round keyed draws differ.
        const std::array<uint32_t, 4> targets = {0u, total - 1u, (dim.y / 2u) * stride + stride / 2u, (dim.y / 3u) * stride + stride / 3u};
        constexpr uint32_t trials = 16384u;
        std::vector<uint4> freq;
        for (auto target : targets) for (uint32_t i = 0; i < trials; ++i) freq.emplace_back(target, 200000u + i, i % 3u, 6u);
        const size_t duplicatesAt = freq.size();
        for (size_t i = 0; i < 128; ++i) freq.push_back(freq[i]);
        const size_t roundsAt = freq.size();
        for (size_t i = 0; i < 128; ++i) { auto key = freq[i]; ++key.z; freq.push_back(key); }
        program(ctx, "samples"); bind(false); ctx["gCount"] = uint32_t(freq.size());
        ctx.allocateStructuredBuffer("keys", uint32_t(freq.size()), freq.data());
        ctx.allocateStructuredBuffer("selectedIDs", uint32_t(freq.size()) * 16u);
        ctx.runProgram(uint3(65536u, div_round_up(uint32_t(freq.size()), 65536u), 1));
        const auto draws = ctx.readBuffer<uint32_t>("selectedIDs");
        uint64_t frequencyMismatches = 0, repeatedMismatches = 0; uint32_t changedRounds = 0; double maxMarginalZ = 0;
        for (size_t t = 0; t < targets.size(); ++t)
        {
            const auto pool = literalPool(views, stride, dim.y, targets[t], 116, 37);
            std::vector<uint32_t> counts(pool.size(), 0u);
            for (uint32_t i = 0; i < trials; ++i)
            {
                const size_t c = t * trials + i;
                const auto expected = cpuSelect(pool, freq[c]);
                for (uint32_t slot = 0; slot < 16u; ++slot)
                {
                    const uint32_t id = draws[16 * c + slot]; frequencyMismatches += id != expected[slot];
                    if (id == ~0u) continue;
                    auto it = std::lower_bound(pool.begin(), pool.end(), id);
                    if (it == pool.end() || *it != id) ++frequencyMismatches;
                    else ++counts[size_t(it - pool.begin())];
                }
            }
            if (pool.size() > 6)
            {
                const double p = 6. / pool.size(), mean = trials * p, sd = std::sqrt(trials * p * (1. - p));
                for (auto n : counts) maxMarginalZ = std::max(maxMarginalZ, std::abs(n - mean) / sd);
            }
        }
        for (size_t i = 0; i < 128; ++i)
        {
            bool changed = false;
            for (uint32_t k = 0; k < 16; ++k)
            {
                repeatedMismatches += draws[16 * i + k] != draws[16 * (duplicatesAt + i) + k];
                changed |= draws[16 * i + k] != draws[16 * (roundsAt + i) + k];
            }
            changedRounds += changed;
        }
        EXPECT_EQ(frequencyMismatches, 0ull); EXPECT_EQ(repeatedMismatches, 0ull);
        EXPECT_GT(changedRounds, 120u); EXPECT_LT(maxMarginalZ, 7.);
        report["orders"].push_back({{"reverseViews", reverse != 0}, {"targetsPrecomputed", total},
            {"patterns", tables.patternRanges.size() / 2}, {"persistentBytes", 4ull * (tables.targetPatterns.size() + tables.patternRanges.size() + tables.packedOffsets.size())},
            {"cpuBuildSeconds", buildSeconds}, {"gpuLiteralSupportCases", cases.size()}, {"supportFailures", failures},
            {"selectedIDMismatches", idMismatches}, {"frequencyCases", targets.size() * trials},
            {"frequencyIDMismatches", frequencyMismatches}, {"maxMarginalZ", maxMarginalZ},
            {"determinismMismatches", repeatedMismatches}, {"changedRoundsOf128", changedRounds}});
        logInfo("SameViewRect order {}: {} patterns, {} support cases, failures {}, RNG mismatches {}, frequency z {}",
            reverse, tables.patternRanges.size() / 2, cases.size(), failures, idMismatches + frequencyMismatches, maxMarginalZ);
    }
    std::ofstream file(out / (small ? "validation-small.json" : "validation-native.json"));
    file << report.dump(2) << '\n'; FALCOR_CHECK(file.good(), "Failed writing SameViewRect validation report");
}
}

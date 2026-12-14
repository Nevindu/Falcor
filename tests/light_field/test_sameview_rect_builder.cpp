// Standalone C++17 test; no Falcor, GPU or scene dependencies.
#include "../../Source/Modules/ReSTIRPathTracing/LFSameViewRect.h"
#include <iostream>
#include <random>
#include <string>

namespace
{
void check(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
struct Inputs
{
    std::vector<uint32_t> offsets, addresses, cameras;
};
Inputs makeInputs(uint32_t w, uint32_t h, uint32_t views, const std::vector<uint8_t>& map)
{
    Inputs in;
    in.offsets.assign(size_t(h) * views + 1u, 0);
    in.addresses.assign((map.size() + 1u) / 2u, 0);
    in.cameras.assign((map.size() + 3u) / 4u, 0);
    for (uint32_t id = 0; id < map.size(); ++id)
    {
        ++in.offsets[(id / w) * views + map[id] + 1u];
        in.cameras[id / 4u] |= uint32_t(map[id]) << (8u * (id % 4u));
    }
    for (size_t i = 1; i < in.offsets.size(); ++i) in.offsets[i] += in.offsets[i - 1u];
    auto cursor = in.offsets;
    for (uint32_t id = 0; id < map.size(); ++id)
    {
        const uint32_t at = cursor[(id / w) * views + map[id]]++;
        in.addresses[at / 2u] |= (id % w) << (16u * (at % 2u));
    }
    return in;
}
void verify(uint32_t w, uint32_t h, uint32_t views, const std::vector<uint8_t>& map, uint32_t rx, uint32_t ry)
{
    const auto in = makeInputs(w, h, views, map);
    const auto t = Falcor::buildLFSameViewRectTables(w, h, views, in.offsets, in.addresses, in.cameras, rx, ry);
    check(t.targetPatterns.size() == map.size(), "wrong target count");
    for (uint32_t id = 0; id < map.size(); ++id)
    {
        const uint32_t y = id / w, x = id % w;
        std::vector<uint32_t> expected;
        // Literal independent full-panel predicate: no CSR lookup or interval search.
        for (uint32_t q = 0; q < map.size(); ++q)
        {
            const int64_t dx = int64_t(q % w) - x, dy = int64_t(q / w) - y;
            if (q != id && map[q] == map[id] && std::abs(dx) <= rx && std::abs(dy) <= ry)
                expected.push_back(q);
        }
        const size_t p = t.targetPatterns[id];
        check(2 * p + 1 < t.patternRanges.size(), "pattern ID out of bounds");
        const uint32_t first = t.patternRanges[2 * p], count = t.patternRanges[2 * p + 1];
        check(count == expected.size(), "population count differs from literal oracle");
        for (uint32_t i = 0; i < count; ++i)
        {
            const uint32_t at = first + i;
            const uint32_t code = (t.packedOffsets.at(at / 2u) >> (16u * (at % 2u))) & 65535u;
            const int64_t dx = int64_t(code % (2u * rx + 1u)) - rx;
            const int64_t dy = int64_t(code / (2u * rx + 1u)) - ry;
            const int64_t q = int64_t(id) + dy * w + dx;
            check(q == expected[i], "decoded member differs from literal oracle");
        }
    }
}
template<typename F> void rejects(F f)
{
    bool caught = false;
    try { f(); } catch (const std::runtime_error&) { caught = true; }
    check(caught, "invalid input was accepted");
}
}

int main()
{
    try
    {
        std::mt19937 rng(0x53414d45u);
        uint32_t cases = 0;
        for (auto dim : {std::pair<uint32_t, uint32_t>{1, 1}, {3, 2}, {13, 9}, {31, 17}})
        for (uint32_t views : {1u, 3u, 7u, 256u})
        {
            const auto [w, h] = dim;
            std::vector<uint8_t> map(size_t(w) * h);
            for (auto& j : map) j = uint8_t(rng() % views);
            for (uint32_t reverse = 0; reverse < 2; ++reverse)
            {
                for (auto radii : {std::pair<uint32_t, uint32_t>{0, 0}, {0, 4}, {5, 0}, {2, 3}, {116, 37}})
                {
                    verify(w, h, views, map, radii.first, radii.second);
                    ++cases;
                }
                for (auto& j : map) j = uint8_t(views - 1u - j);
            }
        }
        // Different targets sharing the same relative population share storage.
        std::vector<uint8_t> flat(15 * 11, 0);
        auto in = makeInputs(15, 11, 1, flat);
        auto t = Falcor::buildLFSameViewRectTables(15, 11, 1, in.offsets, in.addresses, in.cameras, 2, 2);
        check(t.targetPatterns[5 * 15 + 5] == t.targetPatterns[5 * 15 + 6], "identical populations were not deduplicated");
        auto build = [&](const Inputs& a, uint32_t rx = 2, uint32_t ry = 2)
        { return Falcor::buildLFSameViewRectTables(15, 11, 1, a.offsets, a.addresses, a.cameras, rx, ry); };
        rejects([&] { build(in, 116, 1000); });
        rejects([&] { build(in, UINT32_MAX, UINT32_MAX); });
        auto bad = in; bad.offsets[1] = UINT32_MAX; rejects([&] { build(bad); });
        bad = in; bad.offsets.pop_back(); rejects([&] { build(bad); });
        bad = in; bad.addresses[0] = 0; rejects([&] { build(bad); }); // duplicate n=0
        bad = in; bad.cameras[0] = 1; rejects([&] { build(bad); });
        bad = in; bad.addresses.pop_back(); rejects([&] { build(bad); });
        bad = in; bad.cameras.pop_back(); rejects([&] { build(bad); });
        auto twoViews = makeInputs(15, 11, 2, flat);
        twoViews.cameras[0] = 1; // In range, but contradicts its CSR group.
        rejects([&] { Falcor::buildLFSameViewRectTables(15, 11, 2,
            twoViews.offsets, twoViews.addresses, twoViews.cameras, 2, 2); });
        rejects([&] { Falcor::buildLFSameViewRectTables(0, 11, 1,
            in.offsets, in.addresses, in.cameras, 2, 2); });
        rejects([&] { Falcor::buildLFSameViewRectTables(65535, 65535, 1,
            in.offsets, in.addresses, in.cameras, 2, 2); });
        std::cout << "PASS: " << cases << " exhaustive small-map cases; exact decoding, deduplication and invalid-input checks\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}

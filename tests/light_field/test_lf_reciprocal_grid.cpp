// Standalone C++17 regression test for the interlaced same-view grid.
#include "../../Source/Modules/ReSTIRPathTracing/LFReciprocalGrid.h"
#include <iostream>

using namespace Falcor;

static void check(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

int main()
{
    // Nonuniform populations, padding, an empty view and a partial last band.
    constexpr uint32_t stride = 33, height = 13, views = 5, count = stride * height;
    auto camera = [=](uint32_t id) { return (id * id + id / stride) % 4u; };
    std::vector<uint32_t> cameras((count + 3) / 4);
    for (uint32_t id = 0; id < count; ++id) cameras[id / 4] |= camera(id) << (8 * (id % 4));
    auto grid = buildLFReciprocalGrid(stride, height, views, cameras, count);
    check(grid.height == 3 && grid.ids.size() == grid.width * grid.height * views, "bad extent");
    std::vector<int> seen(count);
    for (uint32_t row = 0; row < views * grid.height; ++row)
    {
        uint32_t last = 0;
        for (uint32_t x = 0; x < grid.width; ++x)
        {
            uint32_t id = grid.ids[row * grid.width + x];
            if (id == UINT32_MAX) continue;
            check(id < count && ++seen[id] == 1, "duplicate or invalid ID");
            check(camera(id) == row / grid.height && id / stride / 5 == row % grid.height, "wrong view or band");
            check(id % stride >= last, "unordered stripes");
            last = id % stride;
        }
    }
    check(std::count(seen.begin(), seen.end(), 1) == count, "missing targets");
    bool rejected = false;
    try { buildLFReciprocalGrid(stride, height, views, cameras, grid.width * grid.height - 1); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "over-capacity grid");

    for (uint32_t height2 : {height, 1u, 21u, 45u})
    {
        uint32_t n = stride * height2;
        std::vector<uint32_t> packed((n + 3) / 4);
        std::vector<uint32_t> populations(views);
        for (uint32_t id = 0; id < n; ++id)
        {
            packed[id / 4] |= camera(id) << (8 * (id % 4));
            ++populations[camera(id)];
        }
        auto dense = buildLFReciprocalGrid(stride, height2, views, packed, n, true);
        auto largest = *std::max_element(populations.begin(), populations.end());
        check(dense.width == (largest + dense.height - 1) / dense.height, "dense padding");
        std::vector<int> hits(n);
        for (uint32_t i = 0; i < dense.ids.size(); ++i)
        {
            uint32_t id = dense.ids[i];
            if (id == UINT32_MAX) continue;
            check(id < n && camera(id) == i / dense.width / dense.height, "wrong dense view");
            check(++hits[id] == 1, "duplicate dense ID");
        }
        check(std::count(hits.begin(), hits.end(), 1) == n, "missing dense IDs");
    }

    auto patterns = buildLFReciprocalPatterns();
    check(patterns.size() == 6 * 128 * 128 && patterns == buildLFReciprocalPatterns(), "unstable pattern");
    // Decode exactly as in gridPartner, including crossings of the tile boundary.
    auto offset = [&](int x, int y, int slot) {
        return patterns[(slot * 128 + (y & 127)) * 128 + (x & 127)];
    };
    for (int y = 0; y < 128; ++y)
        for (int x = 0; x < 128; ++x)
            for (int i = 0; i < 6; ++i)
            {
                uint32_t d = offset(x, y, i);
                int dx = int(d & 255) - 128, dy = int(d >> 8) - 128;
                check((dx || dy) && std::abs(dx) <= 6 && std::abs(dy) <= 6, "invalid displacement");
                for (int j = 0; j < i; ++j) check(d != offset(x, y, j), "repeated partner");
                uint32_t back = offset(x + dx, y + dy, i);
                check(int(back & 255) - 128 == -dx && int(back >> 8) - 128 == -dy, "missing inverse");
            }
    patterns = buildLFReciprocalPatterns(true);
    check(patterns.size() == 12 * 128 * 128 && patterns == buildLFReciprocalPatterns(true), "dense patterns");
    for (int y = 0; y < 128; ++y)
        for (int x = 0; x < 128; ++x)
            for (int i = 0; i < 12; ++i)
            {
                uint32_t d = offset(x, y, i);
                int dx = int(d & 255) - 128, dy = int(d >> 8) - 128;
                int radius = std::max(std::abs(dx), std::abs(dy));
                check(radius >= 1 && radius <= 5 && ((radius <= 2) == (i < 6)), "dense ring");
                for (int j = 0; j < i; ++j) check(d != offset(x, y, j), "duplicate dense partner");
                uint32_t back = offset(x + dx, y + dy, i);
                check(int(back & 255) - 128 == -dx && int(back >> 8) - 128 == -dy, "dense inverse");
            }
    std::cout << "Grid coverage, capacity, deterministic matchings and 294912 reciprocal links passed.\n";
}

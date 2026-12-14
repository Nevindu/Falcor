// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace Falcor
{
struct LFReciprocalGrid
{
    uint32_t width = 0, height = 0;
    std::vector<uint32_t> ids;
};

// Each nominal view becomes a batch. Interleave the five rows in each band
// in physical stripe order. Distribute padding holes evenly across short bands.
inline LFReciprocalGrid buildLFReciprocalGrid(uint32_t stride, uint32_t height, uint32_t views,
    const std::vector<uint32_t>& cameras, uint32_t capacity, bool dense = false)
{
    constexpr uint32_t band = 5;
    LFReciprocalGrid grid;
    grid.height = (height + band - 1) / band;
    const auto camera = [&](uint32_t id) { return (cameras[id / 4] >> (8 * (id % 4))) & 255u; };
    std::vector<uint32_t> counts(views * grid.height);
    for (uint32_t id = 0; id < stride * height; ++id)
    {
        uint32_t v = camera(id);
        if (v >= views) throw std::runtime_error("LF reciprocal camera out of range");
        ++counts[v * grid.height + id / stride / band];
    }
    if (dense)
    {
        // Equalize occupancy across each view, then recover locality. A block
        // spans four virtual rows. Sort its targets by physical stripe, then
        // by physical row within each short column. Pad only at the right.
        std::vector<uint32_t> ends(views), offsets(views);
        for (size_t i = 0; i < counts.size(); ++i) ends[i / grid.height] += counts[i];
        grid.width = (*std::max_element(ends.begin(), ends.end()) + grid.height - 1) / grid.height;
        if (uint64_t(grid.width) * grid.height > capacity)
            throw std::runtime_error("Dense LF reciprocal view exceeds the current shift batch capacity");
        for (uint32_t v = 1; v < views; ++v) offsets[v] = offsets[v - 1] + ends[v - 1];
        std::vector<uint32_t> sorted(stride * height);
        auto cursor = offsets;
        for (uint32_t id = 0; id < sorted.size(); ++id) sorted[cursor[camera(id)]++] = id;
        grid.ids.resize(counts.size() * grid.width, UINT32_MAX);
        for (uint32_t v = 0; v < views; ++v)
        {
            auto boundary = [&](uint32_t row) { return offsets[v] + uint32_t(uint64_t(row) * ends[v] / grid.height); };
            for (uint32_t row = 0; row < grid.height; row += 4)
            {
                const uint32_t rows = std::min(4u, grid.height - row);
                const uint32_t first = boundary(row), last = boundary(row + rows);
                std::sort(sorted.begin() + first, sorted.begin() + last, [stride](uint32_t a, uint32_t b) {
                    return a % stride == b % stride ? a < b : a % stride < b % stride;
                });
                for (uint32_t c = first; c < last; c += rows)
                {
                    const uint32_t end = std::min(last, c + rows);
                    std::sort(sorted.begin() + c, sorted.begin() + end);
                    for (uint32_t i = c; i < end; ++i)
                        grid.ids[(v * grid.height + row + i - c) * grid.width + (c - first) / rows] = sorted[i];
                }
            }
        }
        return grid;
    }
    grid.width = *std::max_element(counts.begin(), counts.end());
    if (uint64_t(grid.width) * grid.height > capacity)
        throw std::runtime_error("LF reciprocal view exceeds the current shift batch capacity");
    grid.ids.resize(counts.size() * grid.width, UINT32_MAX);
    std::vector<uint32_t> ranks(counts.size());
    for (uint32_t row = 0; row < grid.height; ++row)
        for (uint32_t n = 0; n < stride; ++n)
            for (uint32_t y = row * band; y < std::min(height, (row + 1) * band); ++y)
            {
                const uint32_t id = y * stride + n;
                const uint32_t key = camera(id) * grid.height + row;
                const uint32_t x = uint32_t((2ull * ranks[key]++ + 1) * grid.width / (2ull * counts[key]));
                grid.ids[key * grid.width + x] = id;
            }
    return grid;
}

// Independent of band populations. Six disjoint perfect matchings on a
// periodic 128-square lattice. Seed with parity matchings, then perform
// bounded edge switches, rejecting self links and repeated slot partners.
// A common translation/reflection retains the inverse in the same slot.
inline void appendLFReciprocalPatterns(std::vector<uint32_t>& packed, bool dense, bool wide)
{
    constexpr int side = 128, size = side * side, slots = 6;
    const int radius = dense ? (wide ? 5 : 2) : 6;
    std::vector<int> partners(slots * size, -1);
    auto address = [](int x, int y) { return (x & 127) + ((y & 127) << 7); };
    auto delta = [](int a, int b) { return ((b - a + 64) & 127) - 64; };
    auto link = [&](int i, int a, int b)
    {
        partners[i * size + a] = b;
        partners[i * size + b] = a;
    };
    auto admissible = [&](int a, int b)
    {
        const int distance = std::max(std::abs(delta(a % side, b % side)), std::abs(delta(a / side, b / side)));
        if (!distance || distance > radius || (wide && distance <= 2))
            return false;
        for (int i = 0; i < slots; ++i)
            if (partners[i * size + a] == b) return false;
        return true;
    };
    for (int i = 0; i < slots; ++i)
        for (int a = 0; a < size; a += 2)
        {
            // Odd horizontal offsets make the even-to-odd seeds bijective.
            int dx = wide ? 3 : (dense && i == 5 ? -1 : 1);
            int dy = wide ? 2 * i - 5 : (dense ? (i == 5 ? 0 : i - 2) : i - 3);
            link(i, a, address(a % side + dx, a / side + dy));
        }

    // Discourage nearby partners at each endpoint. After initial mixing,
    // accept only switches which do not increase total crowding.
    auto penalty = [&](int i, int a, int b) {
        int total = 0;
        for (int j = 0; j < slots; ++j)
        {
            if (j == i) continue;
            int p = partners[j * size + a];
            int dx = delta(p % side, b % side), dy = delta(p / side, b / side);
            total += std::max(0, (wide ? 10 : 3) - dx * dx - dy * dy);
        }
        return total;
    };
    std::mt19937 random(wide ? 0x57494445u : 0x4c465647u);
    for (int k = 0; k < 12 * slots * size; ++k)
    {
        const int i = int(random() % slots);
        const int a = int(random() % size);
        const int dx = int(random() % (2 * radius + 1)) - radius;
        const int dy = int(random() % (2 * radius + 1)) - radius;
        const int b = address(a % side + dx, a / side + dy);
        const int c = partners[i * size + a], d = partners[i * size + b];
        if (!admissible(a, b) || !admissible(c, d)) continue;
        if (dense && k >= 4 * slots * size &&
            penalty(i, a, b) + penalty(i, b, a) + penalty(i, c, d) + penalty(i, d, c) >
            penalty(i, a, c) + penalty(i, c, a) + penalty(i, b, d) + penalty(i, d, b)) continue;
        link(i, a, b);
        link(i, c, d);
    }
    for (int i = 0; i < slots; ++i)
        for (int a = 0; a < size; ++a)
        {
            const int b = partners[i * size + a];
            if (a == b || partners[i * size + b] != a)
                throw std::runtime_error("Broken LF reciprocal matching");
            for (int j = 0; j < i; ++j)
                if (partners[j * size + a] == b) throw std::runtime_error("Duplicate LF reciprocal pair");
            const int dx = delta(a % side, b % side), dy = delta(a / side, b / side);
            packed.push_back(uint32_t(dx + 128) | (uint32_t(dy + 128) << 8));
        }
}

inline std::vector<uint32_t> buildLFReciprocalPatterns(bool dense = false)
{
    std::vector<uint32_t> packed;
    packed.reserve((dense ? 2 : 1) * 128 * 128 * 6);
    appendLFReciprocalPatterns(packed, dense, false);
    if (dense) appendLFReciprocalPatterns(packed, dense, true);
    return packed;
}
} // namespace Falcor

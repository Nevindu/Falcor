// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace Falcor
{
// Static, depth-independent donor lattice. Physical addresses and camera IDs come
// from the authoritative nominal GPU map, not a second calibration implementation.
struct LFEPICells
{
    uint32_t size = 0, columns = 0, rows = 0, words = 0;
    std::vector<uint32_t> representatives; // [view][cell row][cell column]
    std::vector<uint32_t> rowPrefixes; // [view][cell row][local y cut 0..size][32-column word]

    static LFEPICells build(uint32_t width, uint32_t height, uint32_t views, uint32_t requestedSize,
        const std::vector<uint32_t>& packedViews, bool buildRowPrefixes = true)
    {
        LFEPICells c;
        c.size = requestedSize ? requestedSize : uint32_t(std::ceil(std::sqrt(double(views) / 3.0)));
        const uint64_t count = 3ull * width * height;
        if (!width || !height || !views || views > 256 || c.size < 1 || c.size > 32 ||
            count >= UINT32_MAX || packedViews.size() != (count + 3) / 4)
            throw std::invalid_argument("Invalid representative-cell dimensions or nominal map");
        const uint32_t stride = 3 * width, cellWidth = 3 * c.size;
        c.columns = (stride + cellWidth - 1) / cellWidth;
        c.rows = (height + c.size - 1) / c.size;
        c.words = (c.columns + 31) / 32;
        const uint64_t cells = uint64_t(views) * c.rows * c.columns;
        const uint64_t masks = uint64_t(views) * c.rows * (c.size + 1) * c.words;
        if (cells >= UINT32_MAX || masks >= UINT32_MAX)
            throw std::invalid_argument("Representative-cell buffers exceed uint32 indexing");
        c.representatives.assign(size_t(cells), UINT32_MAX);
        if (buildRowPrefixes) c.rowPrefixes.assign(size_t(masks), 0);
        std::vector<uint32_t> distances(size_t(cells), UINT32_MAX);
        for (uint32_t id = 0; id < count; ++id)
        {
            const uint32_t view = (packedViews[id / 4] >> (8 * (id % 4))) & 255;
            if (view >= views) throw std::invalid_argument("Nominal camera ID outside range");
            const uint32_t x = id % stride, y = id / stride;
            const uint32_t index = (view * c.rows + y / c.size) * c.columns + x / cellWidth;
            // Exact integer squared distance to the full cell's center, in units
            // of 1/6 logical pixel. Ties retain the lowest physical address.
            const int32_t dx = int32_t(2 * (x % cellWidth) + 1) - int32_t(cellWidth);
            const int32_t dy = int32_t(2 * (y % c.size) + 1) - int32_t(c.size);
            const uint32_t distance = uint32_t(dx * dx + 9 * dy * dy);
            if (distance < distances[index])
            {
                distances[index] = distance;
                c.representatives[index] = id;
            }
        }
        for (uint32_t index = 0; buildRowPrefixes && index < cells; ++index)
        {
            const uint32_t id = c.representatives[index];
            if (id == UINT32_MAX) continue;
            const uint32_t col = index % c.columns, rowView = index / c.columns;
            for (uint32_t cut = (id / stride) % c.size + 1; cut <= c.size; ++cut)
                c.rowPrefixes[(rowView * (c.size + 1) + cut) * c.words + col / 32] |= 1u << (col % 32);
        }
        return c;
    }
};
}

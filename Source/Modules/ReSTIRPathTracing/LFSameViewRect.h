// SPDX-License-Identifier: BSD-3-Clause
#pragma once

// CPU-only construction of exact, shared same-camera rectangular populations.
// Camera labels and CSR members must come from the authoritative renderer map.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace Falcor
{
struct LFSameViewRectTables
{
    std::vector<uint32_t> targetPatterns;
    // One (first uint16 offset index, member count) pair per distinct population.
    std::vector<uint32_t> patternRanges;
    // Two uint16 codes per word. code=(dy+radiusY)*(2*radiusN+1)+(dx+radiusN).
    std::vector<uint32_t> packedOffsets;
};

inline LFSameViewRectTables buildLFSameViewRectTables(
    uint32_t stride, uint32_t height, uint32_t views,
    const std::vector<uint32_t>& rowOffsets,
    const std::vector<uint32_t>& packedAddresses,
    const std::vector<uint32_t>& packedViews,
    uint32_t radiusN, uint32_t radiusY)
{
    auto require = [](bool condition, const char* message)
    {
        if (!condition) throw std::runtime_error(message);
    };
    const uint64_t targetCount64 = uint64_t(stride) * height;
    const uint64_t groups64 = uint64_t(height) * views;
    require(stride > 0 && stride <= 65535 && height > 0 && views > 0 && views <= 256 &&
        targetCount64 <= INT32_MAX && groups64 < UINT32_MAX,
        "SameViewRect: unsupported dimensions or camera count");
    require(radiusN <= 32767 && radiusY <= 32767,
        "SameViewRect: rectangle exceeds uint16 offset coding");
    const uint32_t codeWidth = 2u * radiusN + 1u;
    const uint64_t codeArea = uint64_t(codeWidth) * (2u * radiusY + 1u);
    require(codeArea <= 65535u, "SameViewRect: rectangle exceeds uint16 offset coding");
    const uint32_t targetCount = uint32_t(targetCount64);
    const size_t groups = size_t(groups64);
    require(rowOffsets.size() == groups + 1u && rowOffsets.front() == 0u &&
        rowOffsets.back() == targetCount &&
        packedAddresses.size() == (size_t(targetCount) + 1u) / 2u &&
        packedViews.size() == (size_t(targetCount) + 3u) / 4u,
        "SameViewRect: inconsistent CSR or camera-map sizes");
    auto camera = [&](uint32_t id)
    {
        return (packedViews[id / 4u] >> (8u * (id % 4u))) & 255u;
    };
    auto address = [&](uint32_t at)
    {
        return (packedAddresses[at / 2u] >> (16u * (at % 2u))) & 65535u;
    };
    // Together these checks establish a partition: strict ordering prevents a
    // duplicate within a group; camera equality prevents one across its groups.
    for (uint32_t id = 0; id < targetCount; ++id)
        require(camera(id) < views, "SameViewRect: camera ID outside configured range");
    for (size_t group = 0; group < groups; ++group)
    {
        const uint32_t first = rowOffsets[group], past = rowOffsets[group + 1u];
        require(first <= past && past <= targetCount, "SameViewRect: invalid CSR offsets");
        uint32_t previous = 0;
        for (uint32_t at = first; at < past; ++at)
        {
            const uint32_t n = address(at);
            require(n < stride && (at == first || previous < n),
                "SameViewRect: unsorted, duplicate or out-of-panel CSR member");
            require(camera(uint32_t(group / views) * stride + n) == uint32_t(group % views),
                "SameViewRect: CSR and authoritative camera map disagree");
            previous = n;
        }
    }

    LFSameViewRectTables result;
    result.targetPatterns.resize(targetCount);
    std::unordered_map<uint64_t, uint32_t> heads;
    std::vector<uint32_t> next;
    std::vector<uint16_t> population;
    population.reserve(size_t(std::min<uint64_t>(codeArea, 1024u)));
    uint32_t storedCodes = 0;
    constexpr uint32_t invalid = UINT32_MAX;
    auto storedCode = [&](uint32_t at)
    {
        return uint16_t(result.packedOffsets[at / 2u] >> (16u * (at % 2u)));
    };
    for (uint32_t y = 0; y < height; ++y)
    {
        const uint32_t rowLo = y > radiusY ? y - radiusY : 0u;
        const uint32_t rowHi = uint32_t(std::min<uint64_t>(height - 1u, uint64_t(y) + radiusY));
        for (uint32_t n = 0; n < stride; ++n)
        {
            const uint32_t id = y * stride + n, view = camera(id);
            const uint32_t nLo = n > radiusN ? n - radiusN : 0u;
            const uint32_t nHi = std::min(stride - 1u, n + radiusN);
            population.clear();
            uint64_t hash = 14695981039346656037ull;
            for (uint32_t row = rowLo; row <= rowHi; ++row)
            {
                const size_t group = size_t(row) * views + view;
                uint32_t lo = rowOffsets[group], hi = rowOffsets[group + 1u];
                const uint32_t past = hi;
                while (lo < hi)
                {
                    const uint32_t mid = lo + (hi - lo) / 2u;
                    if (address(mid) < nLo) lo = mid + 1u;
                    else hi = mid;
                }
                // Only preprocessing enumerates members. Runtime samples the
                // immutable, shared population directly by a uniform rank.
                for (uint32_t at = lo; at < past; ++at)
                {
                    const uint32_t q = address(at);
                    if (q > nHi) break;
                    if (row == y && q == n) continue;
                    const uint32_t code = uint32_t((int64_t(row) - y + radiusY) * codeWidth +
                        int64_t(q) - n + radiusN);
                    population.push_back(uint16_t(code));
                    hash = (hash ^ uint64_t(code)) * 1099511628211ull;
                }
            }
            // Hash only selects a collision chain. Every reuse is certified by
            // exact full-population equality; no probabilistic membership claim.
            auto entry = heads.find(hash);
            uint32_t pattern = entry == heads.end() ? invalid : entry->second;
            for (; pattern != invalid; pattern = next[pattern])
            {
                const uint32_t first = result.patternRanges[2u * size_t(pattern)];
                const uint32_t count = result.patternRanges[2u * size_t(pattern) + 1u];
                if (count != population.size()) continue;
                uint32_t i = 0;
                while (i < count && storedCode(first + i) == population[i]) ++i;
                if (i == count) break;
            }
            if (pattern == invalid)
            {
                require(next.size() < UINT32_MAX && uint64_t(storedCodes) + population.size() <= UINT32_MAX,
                    "SameViewRect: population storage exceeds uint32 addressing");
                pattern = uint32_t(next.size());
                next.push_back(entry == heads.end() ? invalid : entry->second);
                result.patternRanges.push_back(storedCodes);
                result.patternRanges.push_back(uint32_t(population.size()));
                for (uint16_t code : population)
                {
                    if ((storedCodes & 1u) == 0u) result.packedOffsets.push_back(code);
                    else result.packedOffsets.back() |= uint32_t(code) << 16u;
                    ++storedCodes;
                }
                heads[hash] = pattern;
            }
            result.targetPatterns[id] = pattern;
        }
    }
    return result;
}
} // namespace Falcor

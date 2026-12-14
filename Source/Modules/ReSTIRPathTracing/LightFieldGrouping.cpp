// SPDX-License-Identifier: BSD-3-Clause
// Same-view physical-subpixel partition adapted from the read-only
// Reservoir-Splatting AreaReSTIRLF::prepareRepurposeGroups implementation.
#include "LightField.h"
#include <array>
#include <cmath>
#include <unordered_map>
#include "Core/Pass/ComputePass.h"
#include "Utils/Sampling/SampleGeneratorType.slangh"

namespace Falcor
{
float LightField::phase(uint2 p, uint32_t channel) const
{
    // Match the explicitly rounded binary32 operations in LightField.slang.
    volatile float x = float(3 * p.x + channel);
    volatile float y = (3.f * float(p.y)) * mParams.tanTilt;
    volatile float sum = x + y;
    volatile float numerator = sum - mParams.offset;
    volatile float raw = numerator / mParams.lineCount;
    return raw - std::floor(raw);
}

uint32_t LightField::discreteView(uint2 p, uint32_t channel) const
{
    const uint32_t view = std::min(uint32_t(phase(p, channel) * float(mParams.viewCount)), mParams.viewCount - 1);
    return mParams.reverseViews ? mParams.viewCount - 1 - view : view;
}

void LightField::buildGroups(std::vector<LFGroup>& groups, std::vector<uint32_t>& targetGroups) const
{
    constexpr uint32_t invalid = ~0u;
    groups.clear();
    targetGroups.assign(targetCount(), invalid);
    const uint32_t width = mParams.frameDim.x, height = mParams.frameDim.y;
    const uint32_t areaWidth = std::max(1u, uint32_t(std::ceil(float(mOptions.repurposeGratingUnits) * mParams.lineCount / 3.f)));
    groups.reserve(targetCount() / (interlaced() && mOptions.repurposing ? 2 : 1));
    auto viewAt = [&](uint32_t id) { return discreteView(uint2(id / 3 % width, id / 3 / width), id % 3); };
    auto create = [&](uint32_t id, uint32_t view)
    {
        uint32_t index = uint32_t(groups.size());
        groups.push_back({uint3(invalid), 0u, view});
        return index;
    };
    auto add = [&](uint32_t group, uint32_t id)
    {
        auto& g = groups[group];
        FALCOR_CHECK(g.count < 3, "LF group exceeded three members");
        for (uint32_t i = 0; i < g.count; ++i)
            FALCOR_CHECK(g.members[i] % 3 != id % 3, "LF group contains duplicate channel");
        g.members[g.count++] = id;
        targetGroups[id] = group;
    };
    if (!interlaced() || !mOptions.repurposing)
    {
        for (uint32_t id = 0; id < targetCount(); ++id)
        {
            const uint2 tileDim = mParams.frameDim / mParams.quiltGrid;
            const uint2 pixel = uint2(id % width, id / width);
            uint32_t view = interlaced() ? viewAt(id) :
                (mParams.quiltGrid.y - 1 - pixel.y / tileDim.y) * mParams.quiltGrid.x + pixel.x / tileDim.x;
            uint32_t group = create(id, view);
            add(group, id);
        }
        return;
    }
    for (uint32_t begin = 0; begin < width; begin += areaWidth)
    {
        const uint32_t end = std::min(begin + areaWidth, width);
        // The slots refer to the root group, with one unused slot per channel.
        std::vector<std::array<uint32_t, 3>> slots(mParams.viewCount, {invalid, invalid, invalid});
        for (uint32_t y = 0; y < height; ++y) for (uint32_t x = begin; x < end; ++x) for (uint32_t c = 0; c < 3; ++c)
        {
            uint32_t id = 3 * (y * width + x) + c;
            if (targetGroups[id] != invalid) continue;
            uint32_t view = viewAt(id), currentX = x, currentY = y;
            while (true)
            {
                uint32_t channel = id % 3;
                auto& slot = slots[view][channel];
                if (slot != invalid) { add(slot, id); slot = invalid; }
                else
                {
                    uint32_t group = create(id, view);
                    add(group, id);
                    for (uint32_t d = 1; d < 3; ++d) slots[view][(channel + d) % 3] = group;
                }
                uint32_t lowY = std::min(currentY + 2, height - 1);
                uint32_t highY = std::min(uint32_t(std::floor(float(currentY) + 2.f * (float(mParams.viewCount) / mParams.lineCount) + float(mParams.viewCount) / (2.f * mParams.lineCount))), height - 1);
                uint32_t lowX = uint32_t(std::max(int32_t(std::ceil(float(currentX) - float(mParams.viewCount) / (3.f * mParams.lineCount))), int32_t(begin)));
                uint32_t highX = std::min(currentX, end - 1), next = invalid;
                for (uint32_t yy = lowY; yy <= highY && next == invalid; ++yy)
                    for (uint32_t xx = lowX; xx <= highX && next == invalid; ++xx)
                        for (uint32_t cc = 0; cc < 3; ++cc)
                        {
                            uint32_t candidate = 3 * (yy * width + xx) + cc;
                            if (targetGroups[candidate] == invalid && viewAt(candidate) == view) { next = candidate; break; }
                        }
                if (next == invalid) break;
                id = next; currentX = id / 3 % width; currentY = id / 3 / width;
            }
            slots[view] = {invalid, invalid, invalid};
        }
    }
    for (uint32_t id = 0; id < targetCount(); ++id)
    {
        FALCOR_CHECK(targetGroups[id] != invalid, "LF grouping omitted target {}", id);
        FALCOR_CHECK(groups[targetGroups[id]].view == viewAt(id), "LF group mixes calibrated views");
    }
    for (auto& group : groups) std::sort(&group.members.x, &group.members.x + group.count);
}

void LightField::buildEPIRowIndex(std::vector<uint32_t>& offsets, std::vector<uint32_t>& stripes) const
{
    FALCOR_CHECK(interlaced(), "EPI row lookup requires DirectInterlaced");
    const uint64_t bins = uint64_t(mParams.frameDim.y) * mParams.viewCount;
    const uint64_t count = uint64_t(mParams.frameDim.x) * mParams.frameDim.y * 3u;
    FALCOR_CHECK(bins < UINT32_MAX && count <= UINT32_MAX, "EPI row index exceeds 32-bit addressing");
    offsets.assign(size_t(bins) + 1, 0);
    // Index the authoritative rounded forward map, not the decimal rational
    // oracle. Labels are raw phase bins, explicitly independent of reversal.
    auto bin = [&](uint32_t s, uint32_t y) {
        uint32_t view = discreteView(uint2(s / 3u, y), s % 3u);
        if (mParams.reverseViews) view = mParams.viewCount - 1u - view;
        return y * mParams.viewCount + view;
    };
    for (uint32_t y = 0; y < mParams.frameDim.y; ++y)
        for (uint32_t s = 0; s < 3u * mParams.frameDim.x; ++s) ++offsets[bin(s, y) + 1u];
    for (size_t i = 1; i < offsets.size(); ++i) offsets[i] += offsets[i - 1];
    stripes.resize(size_t(count));
    auto cursor = offsets;
    for (uint32_t y = 0; y < mParams.frameDim.y; ++y)
        for (uint32_t s = 0; s < 3u * mParams.frameDim.x; ++s) stripes[cursor[bin(s, y)]++] = s;
}

void LightField::buildEPINominalIndex(ref<Device> device, std::vector<uint32_t>& offsets,
    std::vector<uint32_t>& packedAddresses, std::vector<uint32_t>& packedViews) const
{
    const uint64_t stride = 3ull * mParams.frameDim.x, count = stride * mParams.frameDim.y;
    FALCOR_CHECK(interlaced() && mParams.interlacedViewMode == 1 && mParams.viewCount <= 256 &&
        stride <= 65535 && count > 0 && count < UINT32_MAX, "Nominal CSR dimensions exceed packed address limits");
    ProgramDesc desc;
    desc.addShaderLibrary("ReSTIRPathTracing/LFNominalViewMap.cs.slang").csEntry("main");
    desc.setCompilerFlags(SlangCompilerFlags::FloatingPointModePrecise);
    // LightField imports ray/filter helpers whose signatures use SampleGenerator,
    // even though the map entry point itself draws no random numbers.
    DefineList defines;
    defines.add("SAMPLE_GENERATOR_TYPE", std::to_string(SAMPLE_GENERATOR_TINY_UNIFORM));
    auto pass = ComputePass::create(device, desc, defines);
    auto map = device->createStructuredBuffer(sizeof(uint32_t), uint32_t(count),
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    auto root = pass->getRootVar();
    root["gLF"]["params"].setBlob(mParams);
    root["cameraIDs"] = map;
    auto context = device->getRenderContext();
    pass->execute(context, 65536u, uint32_t((count + 65535u) / 65536u));
    context->submit(true);
    std::vector<uint32_t> ids(size_t(count), 0u);
    map->getBlob(ids.data(), 0, ids.size() * sizeof(uint32_t));
    offsets.assign(size_t(mParams.frameDim.y) * mParams.viewCount + 1u, 0u);
    packedViews.assign((size_t(count) + 3u) / 4u, 0u);
    for (uint32_t id=0; id<count; ++id)
    {
        FALCOR_CHECK(ids[id] < mParams.viewCount, "GPU nominal camera ID outside range");
        ++offsets[(id / uint32_t(stride)) * mParams.viewCount + ids[id] + 1u];
        packedViews[id / 4u] |= ids[id] << (8u * (id % 4u));
    }
    for (size_t i=1; i<offsets.size(); ++i) offsets[i] += offsets[i-1u];
    auto cursor = offsets;
    packedAddresses.assign((size_t(count) + 1u) / 2u, 0u);
    // Stable row-major insertion guarantees ascending stripe order in each list.
    for (uint32_t id=0; id<count; ++id)
    {
        uint32_t at=cursor[(id / uint32_t(stride)) * mParams.viewCount + ids[id]]++;
        packedAddresses[at / 2u] |= (id % uint32_t(stride)) << (16u * (at % 2u));
    }
}

void LightField::buildEPINominalRankTiles(const std::vector<uint32_t>& offsets,
    const std::vector<uint32_t>& packedAddresses, std::vector<uint32_t>& tiles) const
{
    const uint32_t stride=3u*mParams.frameDim.x, tileCount=(stride+127u)/128u, views=mParams.viewCount;
    FALCOR_CHECK(stride>0 && stride<=65535 && offsets.size()==size_t(mParams.frameDim.y)*views+1u,
        "Invalid nominal rank-tile dimensions");
    tiles.assign(size_t(mParams.frameDim.y)*tileCount*views,0u);
    auto address=[&](uint32_t at){return (packedAddresses.at(at/2u)>>(16u*(at%2u)))&65535u;};
    for(uint32_t y=0;y<mParams.frameDim.y;++y)
    for(uint32_t j=0;j<views;++j)
    {
        const uint32_t first=offsets[y*views+j],past=offsets[y*views+j+1u];
        FALCOR_CHECK(past>=first && past-first<=255u,"Nominal rank tiles require at most 255 addresses per row/view");
        uint32_t at=first;
        for(uint32_t tile=0;tile<tileCount;++tile)
        {
            uint32_t word=(at-first)|0xffffff00u,count=0u;
            while(at<past && address(at)<128u*(tile+1u))
            {
                uint32_t n=address(at);
                FALCOR_CHECK(count<3u && n>=128u*tile && n<stride && (at==first || address(at-1u)<n),
                    "Nominal rank tiles require sorted lists and at most three entries per 128-address tile; use CSR for this calibration");
                uint32_t shift=8u*(++count);
                word=(word&~(255u<<shift))|((n-128u*tile)<<shift); ++at;
            }
            tiles[(size_t(y)*tileCount+tile)*views+j]=word;
        }
        FALCOR_CHECK(at==past,"Nominal rank-tile address outside panel");
    }
}

void LightField::buildEPINominalRowMasks(const std::vector<uint32_t>& packedViews, uint32_t tileWidth,
    std::vector<uint32_t>& masks) const
{
    const uint32_t stride = 3u * mParams.frameDim.x, height = mParams.frameDim.y, views = mParams.viewCount;
    FALCOR_CHECK(tileWidth == 4u || tileWidth == 8u, "Nominal row-mask tile width must be 4 or 8");
    FALCOR_CHECK(stride > 0u && height > 0u && views > 0u &&
        packedViews.size() == (size_t(stride) * height + 3u) / 4u, "Invalid nominal row-mask map dimensions");
    const size_t columns = (size_t(stride) + tileWidth - 1u) / tileWidth;
    const size_t words = ((size_t(height) + 31u) / 32u) * columns * views;
    FALCOR_CHECK(words <= UINT32_MAX, "Nominal row-mask table too large");
    masks.assign(words, 0u);
    for (uint32_t y = 0; y < height; ++y)
    for (uint32_t n = 0; n < stride; ++n)
    {
        const size_t id = size_t(y) * stride + n;
        const uint32_t j = (packedViews[id / 4u] >> (8u * (id % 4u))) & 255u;
        FALCOR_CHECK(j < views, "Invalid camera ID in nominal row-mask map");
        masks[((y / 32u) * columns + n / tileWidth) * views + j] |= 1u << (y % 32u);
    }
}

void LightField::buildEPIOccupiedPeriods(float guard, std::vector<uint32_t>& rowWords, std::vector<uint32_t>& masks) const
{
    const auto p = getParams();
    std::vector<uint32_t> offsets, stripes;
    buildEPIRowIndex(offsets, stripes); // Temporary host oracle, never uploaded for arithmetic lookup.
    const uint32_t width = 3u * p.frameDim.x;
    rowWords.clear(); masks.clear();
    for (uint32_t row = 0; row < p.frameDim.y; ++row)
    {
        volatile float tilted = float(3u * row) * p.tanTilt;
        volatile float b = tilted - p.offset;
        volatile float endPlusB = float(width - 1u) + b;
        const int first = int(std::floor(b / p.lineCount)) - 1;
        const int last = int(std::floor(endPlusB / p.lineCount)) + 1;
        const uint32_t words = (uint32_t(last - first + 1) + 31u) / 32u;
        FALCOR_CHECK(masks.size() + uint64_t(p.viewCount) * words <= UINT32_MAX, "EPI occupancy exceeds 32-bit addressing");
        const uint32_t base = uint32_t(masks.size());
        rowWords.push_back(base);
        masks.resize(masks.size() + size_t(p.viewCount) * words, 0);
        for (uint32_t view = 0; view < p.viewCount; ++view)
        {
            const uint32_t bin = row * p.viewCount + view;
            auto begin = stripes.begin() + offsets[bin], end = stripes.begin() + offsets[bin + 1u];
            for (int period = first; period <= last; ++period)
            {
                // Preserve all FP32 operations of intervalEndpoint. In
                // particular include guard-overlap intervals at phase wraps.
                volatile float v0 = float(view) / float(p.viewCount), v1 = float(view + 1u) / float(p.viewCount);
                volatile float phase0 = float(period) + v0, phase1 = float(period) + v1;
                volatile float prod0 = p.lineCount * phase0, prod1 = p.lineCount * phase1;
                volatile float x0 = prod0 - b, x1 = prod1 - b;
                volatile float lo = x0 - guard, hi = x1 + guard;
                const int left = std::max(0, int(std::ceil(lo))), right = std::min(int(width) - 1, int(std::floor(hi)));
                auto found = std::lower_bound(begin, end, uint32_t(left));
                if (left <= right && found != end && int(*found) <= right)
                {
                    const uint32_t bit = uint32_t(period - first);
                    masks[base + view * words + bit / 32u] |= 1u << (bit % 32u);
                }
            }
        }
    }
    rowWords.push_back(uint32_t(masks.size()));
}

void LightField::buildEPIDirectOccupiedPeriods(float guard, std::vector<uint32_t>& rowWords, std::vector<uint32_t>& masks) const
{
    // Sparse table of OR unions over power-of-two view ranges. Any contiguous
    // query is the OR of two overlapping entries at one level. This preserves
    // the original masks exactly while replacing a runtime bin loop by 2 reads.
    std::vector<uint32_t> rawRows, rawMasks;
    buildEPIOccupiedPeriods(guard, rawRows, rawMasks);
    const uint32_t n = mParams.viewCount;
    uint32_t levels = 0;
    for (uint32_t span = n; span; span >>= 1u) ++levels;
    FALCOR_CHECK(uint64_t(rawMasks.size()) * levels <= UINT32_MAX, "EPIDirect occupancy exceeds 32-bit addressing");
    rowWords.clear(); masks.resize(rawMasks.size() * levels);
    for (uint32_t row = 0; row < mParams.frameDim.y; ++row)
    {
        const uint32_t base = rawRows[row] * levels;
        const uint32_t words = (rawRows[row + 1u] - rawRows[row]) / n;
        rowWords.push_back(base);
        std::copy(rawMasks.begin() + rawRows[row], rawMasks.begin() + rawRows[row + 1u], masks.begin() + base);
        for (uint32_t level = 1; level < levels; ++level)
        for (uint32_t bin = 0; bin < n; ++bin)
        for (uint32_t word = 0; word < words; ++word)
        {
            const uint32_t previous = base + (level - 1u) * n * words;
            const uint32_t next = std::min(bin + (1u << (level - 1u)), n - 1u);
            masks[base + (level * n + bin) * words + word] =
                masks[previous + bin * words + word] | masks[previous + next * words + word];
        }
    }
    rowWords.push_back(uint32_t(masks.size()));
}

LightField::EPIInverseParameters LightField::certifyEPIInverse() const
{
    // One layout-time certificate, no address lists uploaded for arithmetic lookup.
    // Invert calibrated phase intervals, then validate their integer endpoints
    // with the authoritative rounded forward map. A guard < 1/4 stripe means
    // at most one extra integer at either end; no pixel-window search is needed.
    const uint32_t width = 3u * mParams.frameDim.x, height = mParams.frameDim.y, views = mParams.viewCount;
    const float pitch = mParams.lineCount;
    const double inversePitch = 1. / double(pitch);
    FALCOR_CHECK(interlaced() && width > 0 && views > 0 && pitch > 0.f, "Invalid EPI inverse layout");
    const double magnitude = double(width) + std::abs(3. * double(height) * mParams.tanTilt) +
        std::abs(double(mParams.offset)) + pitch;
    // Includes rounded row tilt, addition/subtraction, division, phase scaling,
    // and the FP32 inverse endpoint arithmetic, with outward headroom.
    float guard = std::max(1.f / 32.f, float(16. * std::ldexp(1., -24) * magnitude));
    guard = std::exp2(std::ceil(std::log2(guard)));
    FALCOR_CHECK(guard < .25f && width < (1u << 23), "EPI arithmetic inverse exceeds certified precision range");
    uint32_t steps = 1;
    for (uint32_t y = 0; y < height; ++y)
    {
        volatile float tilted = float(3u * y) * mParams.tanTilt;
        volatile float b = tilted - mParams.offset;
        const int first = int(std::floor((0.f + b) / pitch)) - 1;
        const int last = int(std::floor((float(width - 1) + b) / pitch)) + 1;
        std::vector<int> previous(views, first);
        std::vector<bool> present(views, false);
        for (uint32_t s = 0; s < width; ++s)
        {
            volatile float sum = float(s) + tilted;
            volatile float numerator = sum - mParams.offset;
            volatile float raw = numerator / pitch;
            volatile float reciprocalRaw = float(double(numerator) * inversePitch);
            FALCOR_CHECK(reciprocalRaw == raw, "EPI reciprocal changed calibrated quotient at stripe {}, row {}", s, y);
            const int period = int(std::floor(raw));
            const uint32_t view = std::min(uint32_t((raw - float(period)) * float(views)), views - 1);
            volatile float loPhase = float(period) + float(view) / float(views);
            volatile float hiPhase = float(period) + float(view + 1u) / float(views);
            volatile float loProduct = pitch * loPhase, hiProduct = pitch * hiPhase;
            volatile float lo = (loProduct - b) - guard, hi = (hiProduct - b) + guard;
            FALCOR_CHECK(double(s) >= std::ceil(double(lo)) && double(s) <= std::floor(double(hi)),
                "EPI inverse interval omitted stripe {}, row {}, raw bin {}", s, y, view);
            steps = std::max(steps, uint32_t(std::max(0, period - previous[view])) + 3u);
            previous[view] = period; present[view] = true;
        }
        for (uint32_t v = 0; v < views; ++v)
            steps = std::max(steps, uint32_t(std::max(0, last - (present[v] ? previous[v] : first))) + 3u);
    }
    FALCOR_CHECK(steps <= 64u, "EPI arithmetic inverse requires more than 64 certified period steps");
    return {guard, steps, inversePitch};
}

void LightField::buildGroupIndex(const std::vector<LFGroup>& groups, uint2& cells,
    std::vector<uint32_t>& offsets, std::vector<uint32_t>& indices) const
{
    // Index every member, not just a centroid: a group's physical members can
    // straddle cell boundaries. Queries deduplicate group IDs before ranking.
    const uint2 domain = interlaced() ? mParams.frameDim : mParams.frameDim / mParams.quiltGrid;
    cells = (domain + 15u) / 16u;
    const uint32_t bins = cells.x * cells.y * mParams.viewCount;
    offsets.assign(size_t(bins) + 1, 0);
    auto bin = [&](uint32_t id, uint32_t view)
    {
        uint32_t linear = interlaced() ? id / 3 : id;
        uint2 p = uint2(linear % mParams.frameDim.x, linear / mParams.frameDim.x);
        if (!interlaced()) p %= domain;
        p /= 16u;
        return (view * cells.y + p.y) * cells.x + p.x;
    };
    for (const auto& group : groups)
        for (uint32_t j = 0; j < group.count; ++j) ++offsets[bin(group.members[j], group.view) + 1];
    for (uint32_t i = 1; i <= bins; ++i) offsets[i] += offsets[i - 1];
    indices.resize(offsets.back());
    auto cursor = offsets;
    for (uint32_t i = 0; i < groups.size(); ++i)
        for (uint32_t j = 0; j < groups[i].count; ++j) indices[cursor[bin(groups[i].members[j], groups[i].view)]++] = i;
}
}

// SPDX-License-Identifier: BSD-3-Clause
import LightField;
import LFEPINominal;

// Exact static populations from the authoritative nominal-camera map. The host
// shares identical relative-offset lists between targets, including edge cases.
// No guide, calibration, row scan, geometric rejection or reservoir reads here.
struct LFSameViewRect
{
    StructuredBuffer<uint> targetPatterns;
    StructuredBuffer<uint> patternRanges; // pairs: first uint16 offset, count
    StructuredBuffer<uint> packedOffsets;
    uint radiusN, radiusY;

    // Bounded CGNS proposal pool, independent of paths. Existing select() is
    // retained verbatim so guiding=None preserves its original RNG and IDs.
    uint selectCandidates(LightField lf, uint target, uint requested, uint frameSeed, uint round, out uint selected[32])
    {
        [unroll] for (uint i = 0u; i < 32u; ++i) selected[i] = 0xffffffffu;
        uint pattern = targetPatterns[target];
        uint first = patternRanges[2u * pattern], total = patternRanges[2u * pattern + 1u];
        uint take = min(requested, total), ranks[32];
        uint rng = lfNominalHash(frameSeed ^ lfNominalHash(target ^ 0x53565243u) ^ lfNominalHash(round ^ 0x524f554eu));
        [unroll]
        for (uint i = 0u; i < 32u; ++i)
        {
            if (i >= take) break;
            uint end = total - take + i;
            uint draw = total <= requested ? i : lfNominalBelow(rng, end + 1u);
            [unroll] for (uint j = 0u; j < i; ++j) if (ranks[j] == draw) { draw = end; break; }
            ranks[i] = draw;
        }
        uint stride = 3u * lf.params.frameDim.x, columns = 2u * radiusN + 1u;
        [unroll]
        for (uint i = 0u; i < 32u; ++i)
        {
            if (i >= take) break;
            uint at = first + ranks[i];
            uint code = (packedOffsets[at >> 1u] >> (16u * (at & 1u))) & 65535u;
            selected[i] = uint(int(target) + (int(code / columns) - int(radiusY)) * int(stride) +
                int(code % columns) - int(radiusN));
        }
        return total;
    }

    uint select(LightField lf, uint target, uint requested, uint frameSeed, uint round, out uint selected[16])
    {
        for (uint i = 0u; i < 16u; ++i) selected[i] = 0xffffffffu;
        uint pattern = targetPatterns[target];
        uint first = patternRanges[2u * pattern], total = patternRanges[2u * pattern + 1u];
        uint take = min(requested, total), ranks[6]; // Host enforces requested <= 6.
        uint rng = lfNominalHash(frameSeed ^ lfNominalHash(target ^ 0x53565243u) ^ lfNominalHash(round ^ 0x524f554eu));
        // Floyd: a uniform subset without replacement; no retry-budget underfill.
        for (uint i = 0u; i < take; ++i)
        {
            uint end = total - take + i;
            uint draw = total <= requested ? i : lfNominalBelow(rng, end + 1u);
            for (uint j = 0u; j < i; ++j) if (ranks[j] == draw) { draw = end; break; }
            ranks[i] = draw;
        }
        uint stride = 3u * lf.params.frameDim.x, columns = 2u * radiusN + 1u;
        for (uint i = 0u; i < take; ++i)
        {
            uint at = first + ranks[i];
            uint code = (packedOffsets[at >> 1u] >> (16u * (at & 1u))) & 65535u;
            int dx = int(code % columns) - int(radiusN);
            int dy = int(code / columns) - int(radiusY);
            selected[i] = uint(int(target) + dy * int(stride) + dx);
        }
        // Stable physical-address merge order; the selected set is still random.
        for (uint i = 1u; i < take; ++i)
        {
            uint value = selected[i], j = i;
            while (j > 0u && selected[j - 1u] > value) { selected[j] = selected[j - 1u]; --j; }
            selected[j] = value;
        }
        return total;
    }
};

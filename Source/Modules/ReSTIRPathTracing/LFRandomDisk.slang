// SPDX-License-Identifier: BSD-3-Clause
import Utils.Sampling.SampleGenerator;
import LFCompatibility;

// Uniform bounded integer without float quantization or modulo bias.
uint lfDiskInteger(inout SampleGenerator rng, uint n)
{
    uint threshold = (0u - n) % n;
    uint value;
    do
    {
        value = rng.next();
        // Bijective integer mixing avoids exposing the LCG's low-bit patterns
        // when a disk happens to contain an even/power-of-two number of offsets.
        value ^= value >> 16; value *= 0x7feb352du;
        value ^= value >> 15; value *= 0x846ca68bu;
        value ^= value >> 16;
    } while (value < threshold);
    return value % n;
}

struct LFRandomDisk
{
    StructuredBuffer<int2> offsets;
    uint count;
    uint2 dimensions;
    StructuredBuffer<LFCompatibilityHit> compatibilityHits;
    uint candidateCount;
    bool earlyStop;
    float normalPower;
    Texture1D<float2> singleViewOffsets;
    uint singleViewOffsetCount;
    float singleViewRadius;

    uint singleViewTarget(uint id, uint index)
    {
        // Match getNextNeighborPixel's truncation and table traversal, extending
        // horizontal addressing to the physical subpixel lattice (1/3 panel px).
        int2 delta = int2(singleViewOffsets[index] * float2(3.f, 1.f) * singleViewRadius);
        uint width = 3u * dimensions.x;
        int2 p = int2(id % width, id / width) + delta;
        if (any(p < 0) || p.x >= int(width) || p.y >= int(dimensions.y)) return 0xffffffffu;
        return uint(p.y) * width + uint(p.x);
    }
    void selectSingleView(uint id, uint requested, inout SampleGenerator rng, out uint selected[16])
    {
        uint start = uint(sampleNext1D(rng) * singleViewOffsetCount);
        for (uint i = 0; i < 16; ++i)
            selected[i] = i < requested ? singleViewTarget(id, (start + i) & (singleViewOffsetCount - 1u)) : 0xffffffffu;
        // Exactly requested proposals: retain duplicates/self hits and invalid
        // slots, just like the single-view offset sampler. Never refill.
    }

    uint target(uint id, uint offsetIndex)
    {
        uint width = 3u * dimensions.x;
        int2 p = int2(id % width, id / width) + offsets[offsetIndex];
        if (any(p < 0) || p.x >= int(width) || p.y >= int(dimensions.y)) return 0xffffffffu;
        return uint(p.y) * width + uint(p.x);
    }
    bool available(uint candidate, uint written, uint selected[16])
    {
        if (candidate == 0xffffffffu) return false;
        for (uint i = 0; i < written; ++i) if (selected[i] == candidate) return false;
        return true;
    }
    void select(uint id, uint requested, inout SampleGenerator rng, out uint selected[16])
    {
        for (uint i = 0; i < 16; ++i) selected[i] = 0xffffffffu;
        if (count == 0) return;
        uint written = 0;
        // Geometry-only rejection gives uniform distinct in-panel subpixels.
        for (uint attempt = 0; attempt < 64 && written < requested; ++attempt)
        {
            uint candidate = target(id, lfDiskInteger(rng, count));
            if (available(candidate, written, selected)) selected[written++] = candidate;
        }
        // Bounded completion for tiny panels / disks with fewer than K targets.
        // Each scan samples one remaining target uniformly, preserving the ordered
        // without-replacement distribution. No radiance or shift outcome is read.
        while (written < requested)
        {
            uint seen = 0, chosen = 0xffffffffu;
            for (uint i = 0; i < count; ++i)
            {
                uint candidate = target(id, i);
                if (available(candidate, written, selected))
                {
                    ++seen;
                    if (lfDiskInteger(rng, seen) == 0) chosen = candidate;
                }
            }
            if (seen == 0) break;
            selected[written++] = chosen;
        }
    }

    bool proposedContains(uint candidate, uint written, uint proposed[32])
    {
        if (candidate == 0xffffffffu) return true;
        for (uint i = 0; i < written; ++i) if (proposed[i] == candidate) return true;
        return false;
    }

    // Paper-style bounded candidate pool followed by A-ES weighted sampling
    // without replacement. The disk population, hit cache, and early stop use
    // only nominal geometry; no path/reservoir outcome affects proposal IDs.
    void selectGuided(uint id, uint requested, float targetRadius,
        inout SampleGenerator rng, out uint selected[16])
    {
        for (uint i = 0; i < 16; ++i) selected[i] = 0xffffffffu;
        if (count == 0 || requested == 0) return;
        uint proposed[32];
        float weights[32], keys[32];
        uint sampled = 0, highQuality = 0;
        LFCompatibilityHit targetHit = compatibilityHits[id];
        // Rejection is fast for ordinary disks. The bounded scan below handles
        // clipped panels and disks with fewer unique targets than K.
        for (uint attempt = 0; attempt < 256 && sampled < candidateCount; ++attempt)
        {
            uint candidate = target(id, lfDiskInteger(rng, count));
            if (proposedContains(candidate, sampled, proposed)) continue;
            float w = lfCompatibilityWeight(targetHit, compatibilityHits[candidate],
                targetRadius, normalPower);
            proposed[sampled] = candidate;
            weights[sampled] = w;
            keys[sampled] = -log(max(sampleNext1D(rng), 1e-7f)) / max(w, 1e-30f);
            ++sampled;
            highQuality += uint(w > 0.5f);
            if (earlyStop && highQuality > requested) break;
        }
        while (sampled < candidateCount && (!earlyStop || highQuality <= requested))
        {
            uint seen = 0, chosen = 0xffffffffu;
            for (uint i = 0; i < count; ++i)
            {
                uint candidate = target(id, i);
                if (!proposedContains(candidate, sampled, proposed))
                {
                    ++seen;
                    if (lfDiskInteger(rng, seen) == 0) chosen = candidate;
                }
            }
            if (seen == 0) break;
            float w = lfCompatibilityWeight(targetHit, compatibilityHits[chosen],
                targetRadius, normalPower);
            proposed[sampled] = chosen;
            weights[sampled] = w;
            keys[sampled] = -log(max(sampleNext1D(rng), 1e-7f)) / max(w, 1e-30f);
            ++sampled;
            highQuality += uint(w > 0.5f);
        }
        // Positive weights always precede zero-weight fallback. The latter
        // keeps M distinct proposals available even across geometry edges.
        for (uint slot = 0; slot < requested && slot < sampled; ++slot)
        {
            uint best = 0xffffffffu;
            float bestKey = 0.f;
            bool bestPositive = false;
            for (uint i = 0; i < sampled; ++i)
            {
                if (proposed[i] == 0xffffffffu) continue;
                bool positive = weights[i] > 0.f;
                if (best == 0xffffffffu || (positive && !bestPositive) ||
                    (positive == bestPositive && keys[i] < bestKey))
                {
                    best = i;
                    bestKey = keys[i];
                    bestPositive = positive;
                }
            }
            if (best == 0xffffffffu) break;
            selected[slot] = proposed[best];
            proposed[best] = 0xffffffffu;
        }
    }

};

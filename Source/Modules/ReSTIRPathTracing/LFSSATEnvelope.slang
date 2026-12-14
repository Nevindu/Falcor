// SPDX-License-Identifier: BSD-3-Clause
import LFSSAT;
import LightField;
import Utils.Sampling.SampleGenerator;

#ifndef LF_SSAT_ENVELOPE_FIXED
#define LF_SSAT_ENVELOPE_FIXED 0
#endif

// A Go row/period interval has at most four integer addresses. Store offsets
// and availability masks instead of four full labels and a separate count.
struct LFSSATEnvelopePiece
{
    uint base, packed;
    float a, b, tail;

    uint size() { return packed & 7u; }
    uint firstOffset() { return (packed >> 3u) & 7u; } // 7 = absent
    uint secondOffset() { return (packed >> 6u) & 7u; }
    uint live() { return (packed >> 9u) & 15u; }
    uint end() { return base + size() - 1u; } // empty pieces have base=1
    bool contains(uint id) { return id - base < size(); }
    uint tailMask() { return live() & ~((1u << firstOffset()) | (1u << secondOffset())); }
    float height(uint id)
    {
        uint offset = id - base;
        if (offset >= size()) return 0.f;
        return offset == firstOffset() ? a : offset == secondOffset() ? b : tail;
    }
    float mass()
    {
        uint mask = live();
        // Reconstruct from surviving atoms, not repeated subtraction.
        return ((mask & (1u << firstOffset())) != 0 ? a : 0.f) +
            ((mask & (1u << secondOffset())) != 0 ? b : 0.f) + float(countbits(tailMask())) * tail;
    }
    [mutating] void setLayout(uint lo, uint count, uint first, uint second, uint self)
    {
        base = lo;
        uint mask = (1u << count) - 1u;
        if (self - lo < count) mask &= ~(1u << (self - lo));
        uint f = first == 0xffffffffu ? 7u : first - lo;
        uint s = second == 0xffffffffu ? 7u : second - lo;
        packed = count | (f << 3u) | (s << 6u) | (mask << 9u) | (mask << 13u);
    }
    [mutating] void reset() { packed = (packed & ~(15u << 9u)) | (((packed >> 13u) & 15u) << 9u); }
    [mutating] bool remove(uint id)
    {
        uint offset = id - base;
        if (offset >= size() || (live() & (1u << offset)) == 0) return false;
        packed &= ~(1u << (9u + offset));
        return true;
    }
};

float3 lfSSATCoordinate(LightField lf, StructuredBuffer<float3> guidance, bool cached, uint id)
{
    uint2 pixel = lf.pixel(id);
    return float3(float(3u * pixel.x + lf.channel(id)) / 3.f, float(pixel.y),
        cached ? guidance[id].z : lf.view(pixel, lf.channel(id)));
}

struct LFSSATEnvelope
{
    // Go/radius-one: a row window spans 14 address units. Adjacent guarded
    // angular intervals have a gap > 15.03, so at most one can intersect it.
    LFSSATEnvelopePiece pieces[35]; // family * five rows
    float componentMass[35];
    float familyMass[7];
    float totalMass;
    bool needsReset;
    bool validLayout;

    [mutating] void initialize(LightField lf, LFSSATQueries queries, uint id,
        StructuredBuffer<float3> guidance, bool cached)
    {
        totalMass = 0.f;
        needsReset = false;
        validLayout = true;
        for (uint k = 0; k < 7; ++k)
        {
            float familyTotal = 0.f;
            for (uint row = 0; row < 5; ++row)
            {
                int y = queries.bases[k].y - 2 + int(row);
                int4 ranges = int4(1, 0, 1, 0);
                if (y >= 0 && y < int(lf.params.frameDim.y)) ranges = queries.prunedRanges(lf, k, y);
                {
                    uint index = k * 5u + row;
                    LFSSATEnvelopePiece p = {};
                    p.setLayout(1u, 0u, 0xffffffffu, 0xffffffffu, id);
                    bool firstValid = ranges.x <= ranges.y, secondValid = ranges.z <= ranges.w;
                    validLayout = validLayout && !(firstValid && secondValid);
                    int2 range = firstValid ? ranges.xy : ranges.zw;
                    if (range.x <= range.y)
                    {
                        uint lo = uint(y) * lf.params.frameDim.x * 3u + uint(range.x);
                        uint hi = uint(y) * lf.params.frameDim.x * 3u + uint(range.y);
                        uint first = 0xffffffffu, second = 0xffffffffu;
                        float largest = 0.f, next = 0.f, tailMax = 0.f;
                        for (uint candidate = lo; candidate <= hi; ++candidate)
                        {
                            if (candidate == id) continue;
                            float u = lfSSATCoordinate(lf, guidance, cached, candidate).z;
                            float angular = (u - queries.centers[k].z) / queries.angularSigma;
                            float wa = exp(-angular * angular);
                            if (wa > largest)
                            {
                                tailMax = max(tailMax, next); next = largest; largest = wa;
                                second = first; first = candidate;
                            }
                            else if (wa > next)
                            { tailMax = max(tailMax, next); next = wa; second = candidate; }
                            else tailMax = max(tailMax, wa);
                        }
                        // Reuse the exact angular values computed above. No second
                        // calibrated-U load or angular exponential for the main atoms.
                        if (first != 0xffffffffu)
                        {
                            uint2 pixel = lf.pixel(first);
                            float2 xy = float2(float(first % (3u * lf.params.frameDim.x)) / 3.f, float(pixel.y));
                            p.a = queries.familyWeightFromAngular(k, xy, int2(pixel), largest);
                        }
                        if (second != 0xffffffffu)
                        {
                            uint2 pixel = lf.pixel(second);
                            float2 xy = float2(float(second % (3u * lf.params.frameDim.x)) / 3.f, float(pixel.y));
                            p.b = queries.familyWeightFromAngular(k, xy, int2(pixel), next);
                        }
                        p.tail = 9.f * tailMax;
                        p.setLayout(lo, hi - lo + 1u, first, second, id);
                    }
                    pieces[index] = p;
                    float mass = p.mass();
                    componentMass[index] = mass;
                    familyTotal += mass;
                }
            }
            familyMass[k] = familyTotal;
            totalMass += familyTotal;
        }
    }
    [mutating] void reset()
    {
        // Initialization already produces the first round's hierarchy.
        if (!needsReset) return;
        totalMass = 0.f;
        for (uint k = 0; k < 7; ++k)
        {
            float familyTotal = 0.f;
            for (uint part = 0; part < 5; ++part)
            {
                uint j = k * 5u + part;
                pieces[j].reset();
                float mass = pieces[j].mass();
                componentMass[j] = mass;
                familyTotal += mass;
            }
            familyMass[k] = familyTotal;
            totalMass += familyTotal;
        }
        needsReset = false;
    }
    float height(LightField lf, LFSSATQueries queries, uint candidate)
    {
        int y = int(lf.pixel(candidate).y);
        float total = 0.f;
        for (uint k = 0; k < 7; ++k)
        {
            int row = y - queries.bases[k].y + 2;
            if (row < 0 || row >= 5) continue;
            uint j = k * 5u + uint(row);
            total += pieces[j].height(candidate);
        }
        return total;
    }
    [mutating] void remove(LightField lf, LFSSATQueries queries, uint candidate)
    {
        int y = int(lf.pixel(candidate).y);
        for (uint k = 0; k < 7; ++k)
        {
            int row = y - queries.bases[k].y + 2;
            if (row < 0 || row >= 5) continue;
            uint j = k * 5u + uint(row);
            if (!pieces[j].remove(candidate)) continue;
            needsReset = true;
            componentMass[j] = pieces[j].mass();
            float familyTotal = 0.f;
            for (uint part = 0; part < 5; ++part) familyTotal += componentMass[k * 5u + part];
            familyMass[k] = familyTotal;
        }
        totalMass = 0.f;
        for (uint k = 0; k < 7; ++k) totalMass += familyMass[k];
    }
    // Hierarchical CDF: at most seven family and five component mass visits.
    // Reuse the residual draw within the selected family (one mixture uniform).
    uint propose(inout SampleGenerator rng)
    {
        // Unexpected layout goes to the independent complete-race fallback;
        // never silently discard a second interval. Diagnostics flag it.
        if (!validLayout || !(totalMass > 0.f) || !isfinite(totalMass)) return 0xffffffffu;
        float r = sampleNext1D(rng) * totalMass;
        uint family = 0xffffffffu;
        for (uint k = 0; k < 7; ++k)
        {
            if (!(familyMass[k] > 0.f)) continue;
            family = k;
            if (r < familyMass[k]) break;
            r -= familyMass[k];
        }
        if (family == 0xffffffffu) return family;
        uint j = 0xffffffffu;
        for (uint part = 0; part < 5; ++part)
        {
            uint index = family * 5u + part;
            float mass = componentMass[index];
            if (!(mass > 0.f)) continue;
            j = index;
            if (r < mass) break;
            r -= mass;
        }
        if (j == 0xffffffffu) return j;
        LFSSATEnvelopePiece p = pieces[j];
        r = sampleNext1D(rng) * componentMass[j];
        uint mask = p.live();
        if ((mask & (1u << p.firstOffset())) != 0)
        { if (r < p.a) return p.base + p.firstOffset(); r -= p.a; }
        if ((mask & (1u << p.secondOffset())) != 0)
        { if (r < p.b) return p.base + p.secondOffset(); r -= p.b; }
        uint tail = p.tailMask();
        uint count = countbits(tail);
        if (count == 0)
            return p.base + ((mask & (1u << p.secondOffset())) != 0 ? p.secondOffset() : p.firstOffset());
        uint rank = min(uint(sampleNext1D(rng) * float(count)), count - 1u);
        for (uint i = 0; i < rank; ++i) tail &= tail - 1u;
        return p.base + firstbitlow(tail);
    }
};

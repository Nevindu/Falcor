// SPDX-License-Identifier: BSD-3-Clause
// CGNS geometry times SSAT's material-class/roughness angular factor.
// No path, radiance, reservoir, or shift-outcome inputs.
import LightField;
import LFCompatibility;
import LFEPINominal;

struct LFCGNSGuide
{
    LFCompatibilityHit geometry;
    float roughness;
    uint responsive; // Bit 0: glossy/delta/transmission. Bits 8+: exact nominal view.
    // Packing preserves the 32-byte guide stride; no extra guide buffer.
};

// SSAT's view-index Gaussian, including its one-view minimum width. The
// configured angular span is derived from the endpoints of the LF camera line.
// This is deliberately NOT a reflection-axis overlap or diffuse/specular blend.
float lfCGNSAngularLogWeight(float roughness, uint responsive, float deltaView,
    uint viewCount, float angularSpan)
{
    if (responsive == 0u || viewCount <= 1u || !(angularSpan > 0.f)) return 0.f;
    float sigma = max(1.f, roughness * roughness * float(viewCount - 1u) / angularSpan);
    float d = deltaView / sigma;
    return -0.5f * d * d;
}

float lfCGNSLogWeight(LFCGNSGuide target, LFCGNSGuide donor, float radius, float normalPower,
    bool angular, float deltaView, uint viewCount, float angularSpan, out bool zeroWeight)
{
    float w = lfCompatibilityBlendLogWeight(target.geometry, donor.geometry, radius, normalPower, 1.f, zeroWeight);
    if (!zeroWeight && angular)
        w += lfCGNSAngularLogWeight(target.roughness, target.responsive & 1u, deltaView, viewCount, angularSpan);
    return w;
}

// Exponential race in log space. Every positive weight outranks exact zero;
// insufficient positive candidates are filled uniformly from the zero tier.
// Candidates must be distinct; the nominal/rectangle Floyd proposals ensure it.
void lfCGNSSelect(LightField lf, RWStructuredBuffer<LFCGNSGuide> guides,
    uint target, uint candidates[32], uint candidateCount, uint requested,
    uint seed, uint round, float solidAngle, float normalPower, bool angular,
    out uint selected[16])
{
    [unroll] for (uint i = 0u; i < 16u; ++i) selected[i] = 0xffffffffu;
    float keys[6]; bool zeros[6]; uint count = 0u;
    [unroll] for (uint k = 0u; k < 6u; ++k) { keys[k] = 0.f; zeros[k] = false; }
    LFCGNSGuide center = guides[target];
    float radius = max(length(center.geometry.positionW - lf.ray(target, 0.f).origin) *
        sqrt(solidAngle / 3.14159265358979323846f), 1e-6f);
    float span = 2.f * atan(0.5f * float(lf.params.viewCount - 1u) * lf.params.viewSpacing / lf.params.convergenceDistance);
    float ownView = float(center.responsive >> 8u);
    uint epoch = lfNominalHash(seed ^ lfNominalHash(round ^ 0x43474e53u));
    for (uint j = 0u; j < candidateCount; ++j)
    {
        uint donor = candidates[j];
        if (donor == 0xffffffffu) continue;
        LFCGNSGuide donorGuide = guides[donor];
        bool zero;
        float score = lfCGNSLogWeight(center, donorGuide, radius, normalPower, angular,
            float(donorGuide.responsive >> 8u) - ownView, lf.params.viewCount, span, zero);
        uint h = lfNominalHash(epoch ^ lfNominalHash(target) ^ lfNominalHash(donor ^ 0x52414345u));
        float u = (float(h >> 9u) + 0.5f) / 8388608.f;
        float key = log(-log(u)) - score;
        // Fixed-slot insertion preserves the original first-better position and
        // unconditional displacement of the remaining suffix. It avoids dynamic
        // array indexing, divergent while loops, and dynamically indexed copies.
        bool inserted = false;
        [unroll]
        for (uint k = 0u; k < 6u; ++k)
        {
            if (k >= requested) continue;
            bool better = k >= count || (zero != zeros[k] ? !zero :
                (key < keys[k] || (key == keys[k] && donor < selected[k])));
            inserted = inserted || better;
            if (inserted)
            {
                uint oldID = selected[k]; float oldKey = keys[k]; bool oldZero = zeros[k];
                selected[k] = donor; keys[k] = key; zeros[k] = zero;
                donor = oldID; key = oldKey; zero = oldZero;
            }
        }
        count = min(count + 1u, requested);
    }
    // The remaining slots are INVALID (largest uint), so sorting all six
    // slots also preserves underfilled populations and the requested=3 case.
    // Constant indices let the compiler keep the selection in registers.
    [unroll]
    for (uint i = 0u; i < 5u; ++i)
        [unroll]
        for (uint j = 0u; j < 5u - i; ++j)
            if (selected[j] > selected[j + 1u])
            { uint id = selected[j]; selected[j] = selected[j + 1u]; selected[j + 1u] = id; }
}

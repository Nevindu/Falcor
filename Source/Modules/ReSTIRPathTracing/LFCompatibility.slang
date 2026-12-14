// SPDX-License-Identifier: BSD-3-Clause
// Nominal primary-hit geometry only. Selection never reads path samples,
// reservoir weights, or transport outcomes.
struct LFCompatibilityHit
{
    float3 positionW;
    float3 normalW; // Zero marks a nominal primary-ray miss.
};

// Same directional geometry gate as normal unpaired single-view reuse.
// Distances use the common camera centre; normals are PRIMARY SHADING normals.
bool lfSingleViewGeometry(LFCompatibilityHit central, LFCompatibilityHit neighbor, float3 cameraPosition)
{
    if (!(dot(central.normalW, central.normalW) > 0.f) || !(dot(neighbor.normalW, neighbor.normalW) > 0.f)) return false;
    float centralDistance = distance(cameraPosition, central.positionW);
    float neighborDistance = distance(cameraPosition, neighbor.positionW);
    return dot(central.normalW, neighbor.normalW) >= 0.5f &&
        abs(centralDistance - neighborDistance) < 0.1f * centralDistance;
}

float lfCompatibilityWeight(LFCompatibilityHit target, LFCompatibilityHit candidate,
    float targetRadius, float normalPower)
{
    bool targetHit = dot(target.normalW, target.normalW) > 0.f;
    bool candidateHit = dot(candidate.normalW, candidate.normalW) > 0.f;
    if (!targetHit || !candidateHit) return targetHit == candidateHit ? 1.f : 0.f;
    // Clamp FP32-normalized normals so h <= 1 and the SSAT bound stays valid.
    float cosine = saturate(dot(target.normalW, candidate.normalW));
    if (normalPower > 0.f && !(cosine > 0.f)) return 0.f;
    float distanceW = length(target.positionW - candidate.positionW);
    return exp(-distanceW / targetRadius) * (normalPower > 0.f ? pow(cosine, normalPower) : 1.f);
}

// Geometry-only blend for the EPI log race. Keep pure compatibility in log
// space: small positive weights must not underflow into the zero-weight tier.
// The caller uses a uniform fallback tier only for exactly zero compatibility.
float lfCompatibilityBlendLogWeight(LFCompatibilityHit target, LFCompatibilityHit candidate,
    float targetRadius, float normalPower, float alpha, out bool zeroWeight)
{
    zeroWeight = false;
    if (alpha == 0.f) return 0.f;
    bool targetHit = dot(target.normalW, target.normalW) > 0.f;
    bool candidateHit = dot(candidate.normalW, candidate.normalW) > 0.f;
    float logCompatibility = 0.f;
    bool incompatible = targetHit != candidateHit;
    if (targetHit && candidateHit)
    {
        float cosine = saturate(dot(target.normalW, candidate.normalW));
        incompatible = normalPower > 0.f && !(cosine > 0.f);
        if (!incompatible)
            logCompatibility = -length(target.positionW - candidate.positionW) / targetRadius +
                (normalPower > 0.f ? normalPower * log(cosine) : 0.f);
    }
    if (alpha == 1.f)
    {
        zeroWeight = incompatible;
        return incompatible ? 0.f : logCompatibility;
    }
    return log((1.f - alpha) + alpha * (incompatible ? 0.f : exp(logCompatibility)));
}

// Normal remains full precision, including zero-normal miss records. The camera
// is the common LF camera centre, not a displaced view origin or camera-space Z.
float4 lfMakeGeometryGate(float3 positionW, float3 normalW, float3 cameraPosition)
{
    return float4(normalW, distance(cameraPosition, positionW));
}
bool lfSingleViewGeometryGate(float4 central, float4 neighbor)
{
    if (!(dot(central.xyz, central.xyz) > 0.f) || !(dot(neighbor.xyz, neighbor.xyz) > 0.f)) return false;
    return dot(central.xyz, neighbor.xyz) >= 0.5f && abs(central.w - neighbor.w) < 0.1f * central.w;
}

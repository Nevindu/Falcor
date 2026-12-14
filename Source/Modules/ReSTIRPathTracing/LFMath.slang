// SPDX-License-Identifier: BSD-3-Clause
// Identical FP32 operation order in RT and compute specializations.
float lfDot(float3 a, float3 b)
{
    precise float3 p = a * b;
    precise float xy = p.x + p.y;
    precise float xyz = xy + p.z;
    return xyz;
}

float3 lfNormalize(float3 v)
{
    precise float lengthSquared = lfDot(v, v);
    precise float inverseLength = 1.f / sqrt(lengthSquared);
    precise float3 result = v * inverseLength;
    return result;
}

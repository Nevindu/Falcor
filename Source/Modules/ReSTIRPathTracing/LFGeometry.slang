// SPDX-License-Identifier: BSD-3-Clause
import Scene.Scene;
import LFMath;

// Evaluate the stored area/solid-angle conversion from identical endpoints in
// fresh tracing, replay, and reconnection, including at grazing intersections.
float lfGeometryFactor(float3 from, float3 to, float3 normal)
{
    float3 d = from - to;
    float d2 = lfDot(d, d);
    return abs(lfDot(normal, d)) / (d2 * sqrt(d2));
}

// Shared FP32 reconstruction for RT and compute. Grazing recursive-glass paths
// can exceed the existing identity tolerance; this performance tradeoff is
// intentional. Keep validation counters and tolerances unchanged.
float3 lfTrianglePosition(TriangleHit hit, StaticVertexData vertices[3], bool previous)
{
    float2 b = hit.barycentrics;
    float3 p = vertices[0].position * (1.f - b.x - b.y)
        + vertices[1].position * b.x + vertices[2].position * b.y;
    float4x4 transform = previous ? gScene.getPrevWorldMatrix(hit.instanceID) : gScene.getWorldMatrix(hit.instanceID);
    return mul(transform, float4(p, 1.f)).xyz;
}

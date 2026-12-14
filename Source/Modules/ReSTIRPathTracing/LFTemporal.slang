// SPDX-License-Identifier: BSD-3-Clause
import LightField;
import Scene.RaytracingInline;
import LFTemporalGeometry;

#ifndef LF_TEMPORAL_GENERAL_MOTION
#define LF_TEMPORAL_GENERAL_MOTION 0
#endif

__exported import LFTemporalDomains;

bool lfSameCamera(LFCameraSnapshot a, LFCameraSnapshot b)
{
    return all(a.origin == b.origin) && all(a.u == b.u) && all(a.v == b.v) && all(a.w == b.w);
}

// Deterministic nominal geometry, independent of current or historical atoms.
// Scene transport changes invalidate history on the host.
bool lfTemporalLocalize(LightField lf, uint id, out float3 query, float cachedDistance = -1.f, bool useCachedDistance = false)
{
    query = lf.center(id);
    if (lfSameCamera(lf.camera, lf.previousCamera)) return true;
    Ray ray = lf.ray(id, 0.f);
    float t = cachedDistance;
    bool hit = t >= 0.f;
    if (!useCachedDistance)
    {
        SceneRayQuery<USE_ALPHA_TEST != 0> tracer;
        hit = tracer.traceRay(ray, t).isValid();
    }
#if LF_TEMPORAL_GENERAL_MOTION
    float nominalView = query.z;
    return lfTemporalProjectGeneral(lf,nominalView,ray,hit,hit ? ray.origin+t*ray.dir : float3(0),query);
#else
    float3 right = normalize(lf.previousCamera.u), forward = normalize(lf.previousCamera.w);
    Ray previous = ray;
    if (!hit || lf.params.representation == 2)
    {
        previous.origin = lf.previousCamera.origin + query.z * lf.params.viewSpacing * right;
        if (hit) previous.dir = normalize(ray.origin + t * ray.dir - previous.origin);
    }
    else
    {
        float3 point = ray.origin + t * ray.dir;
        float denom = dot(ray.dir, forward), depth = dot(point - lf.previousCamera.origin, forward);
        if (denom <= 1e-6f || depth <= 1e-6f) return false;
        float3 planeOffset = point - ray.dir * (depth / denom) - lf.previousCamera.origin;
        previous.origin = lf.previousCamera.origin + dot(planeOffset, right) * right;
        previous.dir = normalize(point - previous.origin);
    }
    float residual;
    bool valid = lf.rayToSample(previous, true, query, residual) && residual < 1e-4f;
    if (lf.params.representation == 2) query.z = lf.center(id).z;
    return valid;
#endif
}


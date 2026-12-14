// SPDX-License-Identifier: BSD-3-Clause
import LightField;
import Utils.Math.Ray;

// Geometry-only static-scene reprojection. The ideal previous ray can miss the
// 1D aperture after a general pose change. Project its aperture-plane intercept
// onto the legal horizontal segment and re-aim at the same world-space surface.
// This supplies a proposal location, not an exact correspondence guarantee.
bool lfTemporalProjectGeneral(LightField lf, float nominalView, Ray currentRay,
    bool hit, float3 worldPoint, out float3 query)
{
    query = 0.f;
    LFCameraSnapshot camera = lf.previousCamera;
    if (!all(isfinite(camera.origin)) || !all(isfinite(camera.u)) || !all(isfinite(camera.v)) ||
        !all(isfinite(camera.w)) || !all(isfinite(currentRay.origin)) || !all(isfinite(currentRay.dir)) ||
        !isfinite(nominalView) || any(lf.params.frameDim == 0) || !(lf.params.viewSpacing > 0.f) ||
        !isfinite(lf.params.viewSpacing) || !(lf.params.convergenceDistance > 0.f) ||
        !isfinite(lf.params.convergenceDistance) || lf.params.viewCount == 0) return false;
    if (dot(camera.u,camera.u) <= 1e-12f || dot(camera.v,camera.v) <= 1e-12f ||
        dot(camera.w,camera.w) <= 1e-12f || dot(currentRay.dir,currentRay.dir) <= 1e-12f) return false;
    float3 right = normalize(camera.u), forward = normalize(camera.w);
    float3 direction = normalize(currentRay.dir);
    float denominator = dot(direction,forward);
    if (!(denominator > 1e-6f)) return false;
    float baseline = nominalView*lf.params.viewSpacing;
    if (hit)
    {
        if (!all(isfinite(worldPoint))) return false;
        float depth = dot(worldPoint-camera.origin,forward);
        if (!(depth > 1e-6f)) return false;
        float3 planeOffset = worldPoint-camera.origin-direction*(depth/denominator);
        baseline = dot(planeOffset,right);
    }
    float halfAperture = .5f*float(lf.params.viewCount-1u)*lf.params.viewSpacing;
    if (!isfinite(baseline) || !isfinite(halfAperture)) return false;
    baseline = clamp(baseline,-halfAperture,halfAperture);
    Ray previous;
    previous.origin = camera.origin+baseline*right;
    float3 delta = hit ? worldPoint-previous.origin : direction;
    if (!all(isfinite(delta)) || dot(delta,delta) <= 1e-12f) return false;
    previous.dir = normalize(delta);
    float residual;
    if (!lf.rayToSample(previous,true,query,residual) || residual >= 1e-4f) return false;
    // Reject off-image queries rather than snapping a distant surface to an edge.
    return all(isfinite(query)) && all(query.xy >= -.5f) &&
        all(query.xy < float2(3u*lf.params.frameDim.x,lf.params.frameDim.y)-.5f);
}

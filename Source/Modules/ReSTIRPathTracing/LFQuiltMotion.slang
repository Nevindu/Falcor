// SPDX-License-Identifier: BSD-3-Clause
import LightField;
import Utils.Math.Ray;

// Current-to-previous displacement in normalized VIEW-local UVs, y down.
// The atlas is only storage: temporal reprojection never changes the view ID.
// For a hit, previousPositionOrDirection is the previous material point in world
// space (Scene.getPrevPosW). For a miss it is the previous environment direction.
float2 lfQuiltMotionVector(LightField lf, uint id, float3 previousPositionOrDirection, bool hit)
{
    float3 center = lf.center(id);
    Ray previous;
    previous.origin = lf.previousCamera.origin + center.z * lf.params.viewSpacing * normalize(lf.previousCamera.u);
    float3 direction = hit ? previousPositionOrDirection - previous.origin : previousPositionOrDirection;
    float2 invalid = float2(asfloat(0x7fc00000u));
    if (!all(isfinite(direction)) || !(dot(direction, direction) > 1e-20f)) return invalid;
    previous.dir = normalize(direction);
    float3 sample;
    float residual;
    if (!lf.rayToSample(previous, true, sample, residual) || !all(isfinite(sample.xy))) return invalid;
    return (sample.xy - center.xy) / float2(lf.tileDim());
}

bool lfQuiltTemporalLocalize(LightField lf, uint id, float2 motion, out float3 query)
{
    query = lf.center(id);
    if (!all(isfinite(motion))) return false;
    query.xy += motion * float2(lf.tileDim());
    // Check before float-to-int conversion and reject tile-edge excursions.
    // Half-open pixel support also avoids round-to-even at the upper boundary.
    return all(isfinite(query.xy)) && all(query.xy >= -.5f) && all(query.xy < float2(lf.tileDim()) - .5f);
}

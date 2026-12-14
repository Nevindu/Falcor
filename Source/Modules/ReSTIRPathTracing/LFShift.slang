// SPDX-License-Identifier: BSD-3-Clause
// LF measurement adapter for Falcor 9's mixed-measure shift. Transport,
// material classification, visibility, roulette, and invertibility remain in
// Shift.slang / TraceReplayedPath. No old-tracer connection-PDF ratios.
import LightField;
import Shift;
import Scene.Scene;
import Scene.RaytracingInline;
import LoadShadingDataDynamic;

float lfTarget(float3 f, uint channel)
{
    return channel < 3 ? f[min(channel, 2u)] : PathRISState::toScalar(f);
}

PathReservoir shiftLFPathAt(LightField lf, ReSTIRPT restirpt, ReSTIRPathTracingParams params,
    PathReservoir source, uint destination, float3 destinationCenter, float3 destinationZ, bool previousCamera, out float jacobian,
    bool usePointPrimaryHitCache = false, bool temporalUpdate = false, uint temporalPointTarget = 0xffffffffu)
{
    PathReservoir shifted = source;
    shifted.lfSample.targetID = destination;
    shifted.lfSample.filterZ = lf.params.filter == 0 ? float3(0) : destinationZ;
    shifted.integrand = 0.f;
    jacobian = 0.f;
    if (!(source.weight > 0.f)) return shifted;

    Ray ray = lf.rayAt(destinationCenter, shifted.lfSample.filterZ, previousCamera);
    bool previousScene = temporalUpdate && previousCamera && restirpt.kUsePrevFrameSceneData;
    HitInfo hit;
#if LF_TEMPORAL_PRIMARY_CACHE
    if (temporalPointTarget != 0xffffffffu)
    {
        uint hitIndex = restirpt.lfPrimaryHitIndex(temporalPointTarget);
        hit = HitInfo(previousCamera ? restirpt.lfPreviousPointPrimaryHits[hitIndex] : restirpt.lfPointPrimaryHits[hitIndex]);
    }
    else
#endif
#if LF_CACHE_POINT_PRIMARY_HITS
    // Only the nominal-center wrapper may opt in. Arbitrary-center and
    // previous-camera queries retain their original intersection semantics.
    if (usePointPrimaryHitCache && !previousCamera)
        hit = HitInfo(restirpt.lfPointPrimaryHits[restirpt.lfPrimaryHitIndex(destination)]);
    else
#endif
    {
        SceneRayQuery<kUseAlphaTest> query;
        float hitT;
        hit = query.traceRay(ray, hitT, RAY_FLAG_NONE, 0xff, previousScene);
    }
    ReconnectionData rc = ReconnectionData(hit, -ray.dir, hit.isValid() ? float3(1) : float3(0), 0.f);
    float footprint = 0.f;
    ShadingData preparedSd = {};
    bool hasPreparedSd = false;
    // Pure Reconnection needs neither a primary footprint nor prefix replay.
    // shiftPath() prepares this hit once; avoid duplicating its geometry and
    // material work here. Hybrid still needs both footprint and replay state.
    if (hit.isValid() && restirpt.kShiftMapping != uint(ReSTIRPT::ShiftMapping::Reconnection))
    {
        ShadingData sd = loadShadingData(hit, ray.origin, ray.dir, previousScene);
        footprint = restirpt.computePrimaryRayFootprint(sd.faceN, ray.origin, ray.dir, sd.posW);
        // With no prefix replay, the reconnection starts at this same primary
        // hit. Triangle vertex loading ignores rayOrigin, so sd is identical
        // to shiftPath()'s second preparation with origin=0 and the same rayDir.
        // Keep other geometry, filtered rays and history on the general path.
        if (usePointPrimaryHitCache && lf.params.filter == 0 && !previousCamera &&
            restirpt.kShiftMapping == uint(ReSTIRPT::ShiftMapping::Hybrid) &&
            source.pathFlags.rcVertexLength() == 1 && hit.getType() == HitType::Triangle)
        {
            preparedSd = sd;
            hasPreparedSd = true;
        }
        if (source.pathFlags.rcVertexLength() > 1)
        {
            // Match Falcor's retrace contract: only a replay that reaches a
            // connection writes rcPrevHit. A fully replayed delta path (the
            // maximum-rc sentinel) must not reconnect again at the primary.
            rc.rcPrevHit = HitInfo();
            rc.rcPrevWo = 0.f;
            rc.pathThroughput = TraceReplayedPath(hit, sd, source.pathFlags, source.initRandomSeed,
                rc.rcPrevHit, rc.rcPrevWo, rc.rcFootprintFactor, previousScene, ray.origin, true);
        }
    }
    jacobian = 1.f;
    shifted.integrand = shiftPathWithPreparedShading(restirpt, params, jacobian, shifted, rc,
        footprint, preparedSd, hasPreparedSd, previousScene, temporalUpdate);
    if (isJacobianInvalid(jacobian) || isIntegrandInvalid(shifted.integrand))
    {
        jacobian = 0.f;
        shifted.integrand = 0.f;
    }
    return shifted;
}

PathReservoir shiftLFPath(LightField lf, ReSTIRPT restirpt, ReSTIRPathTracingParams params,
    PathReservoir source, uint destination, float3 destinationZ, bool previousCamera, out float jacobian)
{
    return shiftLFPathAt(lf, restirpt, params, source, destination, lf.center(destination), destinationZ, previousCamera, jacobian, true);
}

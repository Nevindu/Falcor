// SPDX-License-Identifier: BSD-3-Clause
import LFShift;
#ifndef LF_CONFIDENCE_WEIGHTING
#define LF_CONFIDENCE_WEIGHTING 0
#endif
#ifndef LF_GRID_PAIR
#define LF_GRID_PAIR 0
#endif
#ifndef LF_FUSE_POINT_INIT
#define LF_FUSE_POINT_INIT 0
#endif
#ifndef LF_COLOR_ONLY_FINAL
#define LF_COLOR_ONLY_FINAL 0
#endif
#if LF_GRID_PAIR || LF_STOCHASTIC_REVERSE_SAMPLES
import LFEPINominal;
#if !LF_DIRECT_REUSE || !LF_SINGLETON_INTERLACED || LF_CONFIDENCE_WEIGHTING || LF_PROXIMITY_FORK
#error Reciprocal and stochastic reverse MIS require singleton Direct reuse and ordinary pairwise weights
#endif
#endif
import LFNeighbors;
import LFEPISelector;
import LFCompatibility;
#if LF_NOMINAL_GUIDING
import LFCGNS;
RWStructuredBuffer<LFCGNSGuide> gCGNSGuides;
uint gCGNSCandidates;
float gCGNSSolidAngle, gCGNSNormalPower;
#endif
import LoadShadingDataDynamic;
import Scene.RaytracingInline;
import LFSSAT;
#if LF_SSAT_ENVELOPE
import LFSSATEnvelope;
#endif
import LFRandomDisk;
import LFSameViewTable;
#if LF_SAMEVIEW_RECT
import LFSameViewRect;
LFSameViewRect gSameViewRect;
#endif
import LFEstimator;
import LFStatistics;
import RetraceWorkQueue;
import LightField;
import PathReservoir;
import ReSTIRPT;
import Utils.Sampling.SampleGenerator;
#if LF_QUILT_DISK
import LFQuiltDisk;
LFQuiltDisk gQuiltDisk;
#endif

LightField gLF;
LFNeighborhood gNeighbors;
ReSTIRPT gReSTIR;
ReSTIRPathTracingParams gParams;
StructuredBuffer<PathReservoir> gCentral;
StructuredBuffer<PathReservoir> gSources;
RWStructuredBuffer<PathReservoir> gOutput;
#if LF_DECOUPLED_SHADING
#if LF_INTERLACED_RGB_REUSE
RWStructuredBuffer<float> gConditionalColor;
#else
RWTexture2D<float4> gDecoupledColor;
#endif
bool gShadeFinalRound;
#endif
StructuredBuffer<uint> gAnchors;
RWStructuredBuffer<uint4> gCandidates; // source target, categorical correction, reverse pHat, optional reverse mask in slot 0
#if LF_ANGULAR_PACKED
RWStructuredBuffer<uint2> gAngularLookup;
RWStructuredBuffer<uint> gAngularPeers;
#if LF_ANGULAR_BATCH
RWByteAddressBuffer gAngularArgs;
#endif
#endif
// All other path fields remain in the immutable source bank. Same-frame LF
// shifts do not refresh the suffix or change the transport RNG/path flags.
struct LFForwardResult
{
    float3 integrand;
    float jacobian;
    float reconnectionJacobian;
};
RWStructuredBuffer<LFForwardResult> gForward;
RetraceWorkQueue gQueue;
uint gBatchBase, gBatchCount, gRound, gHistoryCap;
#if LF_SPLIT_ANGULAR_PROFILE
bool gProfileReverse;
#endif
uint gRandomRound; // Stage address remains gRound; only stateless RNG uses this override.
bool gFreshSources;
#if LF_TRACE_ROOT_IDS
StructuredBuffer<uint> gRootIDs;
RWStructuredBuffer<uint> gNextRootIDs;
#endif
#if LF_PROXIMITY_FORK
import LFEPINominal;
import LFProximitySelect;
RWStructuredBuffer<uint> gProximityStatus;
uint gProximityVariant;
#endif
bool gValidateTransport;
RWStructuredBuffer<float3> gJointGuidance; // horizontal shear, nominal-miss flag, calibrated view
RWStructuredBuffer<LFCompatibilityHit> gCompatibilityHits;
StructuredBuffer<float4> gGeometryGate;
RWStructuredBuffer<uint> gJointPool;
RWStructuredBuffer<uint> gWeightedNeighbors; // Round-major IDs, invalid slots explicitly stored every frame.
RWStructuredBuffer<uint> gNeighborDiagnostic; // Opt-in sampled final source IDs, round-major.
RWStructuredBuffer<uint> gNeighborPoolDiagnostic; // Opt-in cached top-25 IDs plus count.
uint gNeighborDiagnosticStride, gNeighborDiagnosticCount;
LFRandomDisk gDisk;
float gDiskSolidAngle;
uint gJointVariant;
bool gUseJointCache;
bool gAllowJointGuidanceReuse;
uint gJointVariants;
RWByteAddressBuffer gJointBuildCounters;
static const uint kLFJointDirty = 0x80000000u;
// Compile only the requested slots. Empty proposals within those slots remain
// represented, including quilt's fixed-slot normalization.
static const uint kLFCandidateSlots = LF_REUSE_SLOTS;
#if LF_GRID_PAIR
StructuredBuffer<uint> gGridIDs;
StructuredBuffer<uint> gGridPatterns;
uint2 gGridDim, gGridRadius;
bool gGridShared;

// One complete nominal view per batch. The same rigid transform applies
// to all six disjoint matchings, so slot i is its own inverse everywhere.
uint gridPartner(uint local, uint id, uint slot, out uint peerPair)
{
    peerPair = kLFInvalid;
    uint seed = lfNominalHash(gParams.seed ^ lfNominalHash(gRandomRound + 0x47524944u) ^ lfNominalHash(gBatchBase));
    int2 p = int2(local % gGridDim.x, local / gGridDim.x);
    int2 signXY = int2((seed & 1u) ? -1 : 1, (seed & 2u) ? -1 : 1);
    int2 t = p * signXY + int2((seed >> 2) & 127u, (seed >> 9) & 127u);
    if (seed & 65536u) t = t.yx;
    uint at = (slot * 128u + (uint(t.y) & 127u)) * 128u + (uint(t.x) & 127u);
#if LF_GRID_DENSE
    // The two displacement sets are invariant under axis swaps and signs.
    // Consecutive rounds therefore cannot reuse the same undirected edge.
    at += (gRound & 1u) * (6u * 128u * 128u);
#endif
    uint packed = gGridPatterns[at];
    int2 d = int2(packed & 255u, packed >> 8) - 128;
    if (seed & 65536u) d = d.yx;
    int2 q = p + d * signXY;
    if (any(q < 0) || any(uint2(q) >= gGridDim)) return kLFInvalid;
    uint other = uint(q.y) * gGridDim.x + uint(q.x);
    uint peer = gGridIDs[gBatchBase + other];
    if (peer == kLFInvalid) return kLFInvalid;
    uint stride = gLF.params.frameDim.x * 3u;
    int2 offset = int2(peer % stride, peer / stride) - int2(id % stride, id / stride);
    if (any(uint2(abs(offset)) > gGridRadius)) return kLFInvalid;
    peerPair = other * kLFCandidateSlots + slot;
    return peer;
}
#endif
#if LF_STOCHASTIC_REVERSE_SAMPLES
static const uint kLFReverseSlots = min(kLFCandidateSlots, uint(LF_STOCHASTIC_REVERSE_SAMPLES));

// Uniform subset without replacement from the *post-gate* slots. Use a dedicated
// stream, independent of the neighbor and reservoir draws. Slot order can be sorted.
uint lfReverseMask(uint valid, uint count, uint id)
{
    if (count <= kLFReverseSlots) return valid;
    uint rng = lfNominalHash(gParams.seed ^ lfNominalHash(id ^ 0x524d4953u) ^ lfNominalHash(gRandomRound ^ 0x53554253u));
    uint remaining = valid;
    [unroll]
    for (uint i = 0; i < kLFReverseSlots; ++i)
    {
        uint rank = lfNominalBelow(rng, count - i);
        uint bits = remaining;
        for (uint j = 0; j < rank; ++j) bits &= bits - 1u;
        remaining ^= bits & (0u - bits);
    }
    return valid ^ remaining;
}
#endif

uint reusePhysicalTarget(uint storageID)
{
#if LF_ANCHOR_RGB_REUSE
    return lfGroupIndex(gAnchors, storageID);
#else
    return storageID;
#endif
}
uint reuseTargetChannel(uint storageID)
{
#if LF_ANCHOR_RGB_REUSE || LF_INTERLACED_RGB_REUSE
    return 3u; // One luminance-target RGB estimator, throughout every reuse round.
#else
    return gLF.channel(storageID);
#endif
}

#if LF_DECOUPLED_SHADING
void writeConditionalColor(uint id, float3 color)
{
#if LF_INTERLACED_RGB_REUSE
    gConditionalColor[id] = color[gLF.channel(id)];
#else
    gDecoupledColor[gLF.pixel(id)] = float4(color, 1.f);
#endif
}
#endif

void validateReuseShift(PathReservoir source, PathReservoir shifted, uint from, uint to, float J)
{
#if LF_VALIDATE_TRANSPORT
    uint ignored;
    if (gValidateTransport && J > 0.f)
    {
        float inverseJ;
        PathReservoir inverse = shiftLFPath(gLF, gReSTIR, gParams, shifted, from, source.lfSample.filterZ, false, inverseJ);
        gReSTIR.lfStatistics.InterlockedAdd(52, 1, ignored);
        if (any(abs(inverse.integrand - source.integrand) > 1e-5f + 1e-3f * abs(source.integrand)) ||
            !all(isfinite(inverse.integrand)) || abs(inverseJ * J - 1.f) > 0.00101f)
        {
            gReSTIR.lfStatistics.InterlockedAdd(56, 1, ignored);
            if (ignored < 32u)
            {
                // Keep reuse failures separate from initial identity records.
                uint d = 256u + 8u * ignored;
                gReSTIR.lfDiagnostics[d] = float4(source.integrand, float(from));
                gReSTIR.lfDiagnostics[d + 1u] = float4(shifted.integrand, J);
                gReSTIR.lfDiagnostics[d + 2u] = float4(inverse.integrand, inverseJ);
                gReSTIR.lfDiagnostics[d + 3u] = float4(float(to), float(gRound), float(source.pathFlags.rcVertexLength()), float(source.pathFlags.pathLength()));
                gReSTIR.lfDiagnostics[d + 4u] = float4(source.reconnectionJacobian, shifted.reconnectionJacobian, inverse.reconnectionJacobian, 0.f);
                gReSTIR.lfDiagnostics[d + 5u] = float4(source.reconnectionWi, 0.f);
                gReSTIR.lfDiagnostics[d + 6u] = float4(source.reconnectionIncidentRadiance, 0.f);
                gReSTIR.lfDiagnostics[d + 7u] = float4(asfloat(source.pathFlags.flags), asfloat(source.initRandomSeed), 0.f, 0.f);
            }
        }
        PathReservoir identity = shiftLFPath(gLF, gReSTIR, gParams, shifted, to, source.lfSample.filterZ, false, inverseJ);
        if (any(abs(identity.integrand - shifted.integrand) > 1e-5f + 1e-3f * abs(shifted.integrand)) ||
            !all(isfinite(identity.integrand)) || abs(inverseJ - 1.f) > 0.00101f)
            gReSTIR.lfStatistics.InterlockedAdd(60, 1, ignored);
    }
#endif
}

// These are geometry-only caches. Never store anchors, selected subsets, or
// transport outcomes here. Round/frame RNG remains in selectNeighbors().
[numthreads(64, 1, 1)]
void buildJointGuidance(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local;
#if LF_COMPATIBILITY_HITS || LF_NOMINAL_GUIDING
    Ray ray = gLF.ray(id, 0.f);
    SceneRayQuery<USE_ALPHA_TEST != 0> query;
    float hitT;
    HitInfo hit = query.traceRay(ray, hitT);
    float depth = hitT * dot(ray.dir, normalize(gLF.camera.w));
    float inverseDepth = hit.isValid() && depth > 1e-6f ? 1.f / depth : 0.f;
    float shear = 0.5f * float(gLF.params.frameDim.x) * length(gLF.camera.w) / length(gLF.camera.u) *
        gLF.params.viewSpacing * (1.f / gLF.params.convergenceDistance - inverseDepth);
    float3 current = float3(shear, hit.isValid() ? 0.f : 1.f, gLF.center(id).z);
    LFCompatibilityHit geometry = {};
    if (hit.isValid())
    {
        uint materialID;
        VertexData vertex = loadVertexData(hit, ray.origin, ray.dir, materialID, false);
        float3 normal = vertex.faceNormalW;
        float normalLength = length(normal);
        if (all(isfinite(vertex.posW)) && all(isfinite(normal)) && normalLength > 0.f)
        {
            geometry.positionW = vertex.posW;
            geometry.normalW = normal / normalLength;
        }
    }
#if LF_COMPATIBILITY_HITS
    gCompatibilityHits[id] = geometry;
#endif
#if LF_NOMINAL_GUIDING
    LFCGNSGuide materialGuide = {};
    materialGuide.geometry = geometry;
#if LF_NOMINAL_SSAT_ANGULAR
    if (hit.isValid())
    {
        ShadingData sd = loadShadingData(hit, ray.origin, ray.dir, false);
        let mi = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), getMaterialInstanceHints(hit, true));
        let properties = mi.getProperties(sd);
        // StandardBSDF advertises a specular lobe even at F0=0. Require a
        // nonzero enabled response so the diffuse benchmark stays diffuse.
        uint lobes = mi.getLobeTypes(sd) & sd.mtl.getActiveLobes();
        bool reflection = (lobes & uint(LobeType::SpecularReflection | LobeType::DeltaReflection)) != 0u &&
            any(properties.specularReflectance > 0.f);
        bool transmission = (lobes & uint(LobeType::Transmission)) != 0u && properties.isTransmissive;
        materialGuide.responsive = uint(reflection || transmission);
        materialGuide.roughness = isfinite(properties.roughness) ? saturate(properties.roughness) : 1.f;
    }
#endif
    // Nominal coordinates are centered (half-integral for even view counts).
    // Add the exact common half-span before packing; differences are unchanged.
    uint viewIndex = uint(current.z + 0.5f * float(gLF.params.viewCount - 1u));
    materialGuide.responsive |= viewIndex << 8u;
    gCGNSGuides[id] = materialGuide;
#endif
#else
    float3 current = float3(gNeighbors.depthGuidance(id), gLF.center(id).z);
#endif
    bool unchanged = false;
    if (gAllowJointGuidanceReuse) unchanged = lfSameJointGuidance(gJointGuidance[id], current);
    gJointGuidance[id] = current;
    if (!unchanged)
        for (uint variant = 0; variant < gJointVariants; ++variant)
            gJointPool[(variant * gLF.targetCount() + id) * (kLFPool + 1) + kLFPool] = kLFJointDirty;
    lfCountWave(gJointBuildCounters, 0, uint(!unchanged));
    lfCountWave(gJointBuildCounters, 4, uint(unchanged));
    lfCountWave(gJointBuildCounters, 8, uint(unchanged && current.y != 0.f));
}

#if LF_WEIGHTED_MULTIROUND || LF_EPI_MULTIROUND
[numthreads(64, 1, 1)]
void preselectWeightedNeighbors(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local;
#if LF_EPI_MULTIROUND
    LFEPIRounds epi = gNeighbors.buildEPIPools(id);
    [unroll] for (uint round = 0; round < LF_EPI_ROUNDS; ++round)
    {
        uint selected[kLFEPIWidth]; epi.pools[round].sortedIDs(selected);
        uint base = (round * gLF.targetCount() + id) * kLFCandidateSlots;
        for (uint i = 0; i < kLFCandidateSlots; ++i) gWeightedNeighbors[base + i] = selected[i];
    }
#else
    float2 guidance = gNeighbors.useCachedCoordinates ? gNeighbors.cachedGuidance[id].xy : gNeighbors.depthGuidance(id);
#if LF_SSAT_ENVELOPE
    LFSSATQueries queries;
    queries.initialize(gLF, gNeighbors.coordinate(id), float2(guidance.x, 0.f), 1u,
        gNeighbors.ssatSpatialSigma, gNeighbors.ssatAngularSigma);
    LFSSATEnvelope envelope;
    envelope.initialize(gLF, queries, id, gNeighbors.cachedGuidance, gNeighbors.useCachedCoordinates);
#else
    LFJointPool pool = gNeighbors.buildJointPool(id, float2(guidance.x, 0.f), guidance.y != 0.f);
#if LF_CAPTURE_NEIGHBORS && LF_SSAT_JOINT && !LF_SSAT_PRUNED
    if (id % gNeighborDiagnosticStride == 0u)
    {
        uint sample = id / gNeighborDiagnosticStride;
        if (sample < gNeighborDiagnosticCount)
        {
            // The existing sampled-pool diagnostic has 26 words per target.
            gNeighborPoolDiagnostic[sample * 26u] = pool.diagnosticVisits;
            gNeighborPoolDiagnostic[sample * 26u + 1u] = pool.diagnosticPositive;
        }
    }
#endif
#endif
#if LF_SSAT_ENVELOPE
    // Keep the large component state in one loop body; duplicating it for each
    // round increases compiler pressure and does not expose useful parallelism.
    [loop]
#else
    [unroll]
#endif
    for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
    {
        uint selected[kLFSlots];
        for (uint i = 0; i < kLFSlots; ++i) selected[i] = kLFInvalid;
        SampleGenerator rng = SampleGenerator(uint2(id, 0x4e454947u), gParams.seed + 0x9e3779b9u * (round + LF_WEIGHTED_FIRST_ROUND));
#if LF_SSAT_ENVELOPE
        uint4 statistics;
        gNeighbors.drawSSATEnvelope(envelope, queries, id, round, selected, statistics);
#if LF_MEASURE_REUSE_SUCCESS
        lfCountWave(gJointBuildCounters, 0, statistics.x);
        lfCountWave(gJointBuildCounters, 4, statistics.y);
        lfCountWave(gJointBuildCounters, 8, statistics.z);
        lfCountWave(gJointBuildCounters, 12, statistics.w);
#endif
#else
        gNeighbors.drawPool(pool.rounds[round], kLFCandidateSlots, rng, selected);
#endif
        uint base = (round * gLF.targetCount() + id) * kLFCandidateSlots;
        for (uint i = 0; i < kLFCandidateSlots; ++i) gWeightedNeighbors[base + i] = selected[i];
    }
#endif
}
#else
[numthreads(64, 1, 1)]
void buildJointPool(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local;
    uint base = (gJointVariant * gLF.targetCount() + id) * (kLFPool + 1);
    if ((gJointPool[base + kLFPool] & kLFJointDirty) == 0u) return;
    // Read through the same SRV as coordinate(), so this dispatch never binds
    // the guidance resource for both UAV and SRV access.
    float2 guidance = gNeighbors.cachedGuidance[id].xy;
    LFNeighborPool pool = gNeighbors.buildJointPool(id, float2(guidance.x, 0.f), guidance.y != 0.f);
    for (uint i = 0; i < kLFPool; ++i)
        gJointPool[base + i] = i < pool.count ? pool.groups[i] : kLFInvalid;
    gJointPool[base + kLFPool] = pool.count;
}

[numthreads(64, 1, 1)]
void selectNeighbors(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
#if LF_GRID_PAIR
    uint id = gGridIDs[gBatchBase + local];
    if (id == kLFInvalid)
    {
        for (uint i = 0; i < kLFCandidateSlots; ++i)
            gCandidates[local * kLFCandidateSlots + i] = uint4(kLFInvalid, 0, 0, kLFInvalid);
        return;
    }
#else
    uint id = gBatchBase + local;
#endif
    SampleGenerator rng = SampleGenerator(uint2(id, 0x4e454947u), gParams.seed + 0x9e3779b9u * gRandomRound);
    uint forwardCount = 0, reverseCount = 0;
    bool centralActive = gCentral[id].weight > 0.f;
    uint groups[kLFSlots];
#if LF_GRID_PAIR
    uint peerPairs[kLFCandidateSlots];
    for (uint i = 0; i < kLFCandidateSlots; ++i)
        groups[i] = gridPartner(local, id, i, peerPairs[i]);
#elif LF_NOMINAL_GUIDING
    uint proposals[32];
#if LF_EPIDIRECT_SPATIAL_ROUNDS > 0
    if (gRound < LF_EPIDIRECT_SPATIAL_ROUNDS)
        gSameViewRect.selectCandidates(gLF, id, gCGNSCandidates, gParams.seed, gRandomRound, proposals);
    else
#endif
        gNeighbors.epiDirect.nominal.select(gLF, gNeighbors.epiPrimaryGuide[id], id, gParams.seed,
            gRandomRound, gCGNSCandidates, uint(gNeighbors.epiDirect.viewRadius),
            gNeighbors.epiDirect.rowRadius, gNeighbors.epiDirect.residualRadius, proposals);
    lfCGNSSelect(gLF, gCGNSGuides, id, proposals, gCGNSCandidates, gNeighbors.requestedCount(),
        gParams.seed, gRandomRound, gCGNSSolidAngle, gCGNSNormalPower, bool(LF_NOMINAL_SSAT_ANGULAR), groups);
#elif LF_PROXIMITY_FORK
    uint supportErrors;
    uint population = lfProximitySelect(gLF, gNeighbors.epiDirect.nominal, gNeighbors.epiPrimaryGuide[id],
        gCompatibilityHits, id, gNeighbors.requestedCount(), gNeighbors.epiDirect.residualRadius,
        gParams.seed, gRandomRound, groups, supportErrors);
    if (supportErrors) InterlockedAdd(gProximityStatus[gProximityVariant * 4 + 1], supportErrors);
#else
#if LF_EPIDIRECT_SPATIAL_ROUNDS > 0
    if (gRound < LF_EPIDIRECT_SPATIAL_ROUNDS)
    {
        SampleGenerator diskRng = SampleGenerator(uint2(id, 0x4449534bu), gParams.seed + 0x9e3779b9u * gRandomRound);
#if LF_SAMEVIEW_RECT
        gSameViewRect.select(gLF, id, gNeighbors.requestedCount(), gParams.seed, gRandomRound, groups);
#else
        lfSameViewSelect(gLF, id, gNeighbors.requestedCount(), diskRng, groups);
#endif
    }
    else
#endif
    {
#if LF_QUILT_DISK
    SampleGenerator quiltRng = SampleGenerator(uint2(id, 0x5155494cu), gParams.seed + 0x9e3779b9u * gRandomRound);
#if LF_QUILT_COMBINED_SA
    gQuiltDisk.selectCombined(gLF, id, gNeighbors.depthGuidance(id).x, quiltRng,
        gNeighbors.spatialCount, gNeighbors.angularCount, groups);
#else
    gQuiltDisk.select(gLF, id, gNeighbors.depthGuidance(id).x, quiltRng, groups);
#endif
#elif LF_RANDOM_DISK
    // Dedicated stream: selection never advances transport or reservoir merge RNG.
    SampleGenerator diskRng = SampleGenerator(uint2(id, 0x4449534bu), gParams.seed + 0x9e3779b9u * gRandomRound);
#if LF_SAMEVIEW_RECT
    gSameViewRect.select(gLF, id, kLFCandidateSlots, gParams.seed, gRandomRound, groups);
#elif LF_SAMEVIEW_TABLE
    lfSameViewSelect(gLF, id, kLFCandidateSlots, diskRng, groups);
#elif LF_SINGLEVIEW_DISK
    gDisk.selectSingleView(reusePhysicalTarget(id), kLFCandidateSlots, diskRng, groups);
#elif LF_GUIDED_DISK
    Ray diskRay = gLF.ray(id, 0.f);
    LFCompatibilityHit targetHit = gCompatibilityHits[id];
    float targetRadius = max(length(targetHit.positionW - diskRay.origin) *
        sqrt(gDiskSolidAngle / 3.14159265358979323846f), 1e-6f);
    gDisk.selectGuided(id, kLFCandidateSlots, targetRadius, diskRng, groups);
#else
    gDisk.select(id, kLFCandidateSlots, diskRng, groups);
#endif
#elif LF_WEIGHTED_PRESELECTED
    for (uint i = 0; i < kLFSlots; ++i) groups[i] = kLFInvalid;
    uint selectionBase = ((gRound - LF_WEIGHTED_FIRST_ROUND) * gLF.targetCount() + id) * kLFCandidateSlots;
    for (uint i = 0; i < kLFCandidateSlots; ++i) groups[i] = gWeightedNeighbors[selectionBase + i];
#else
    if (gUseJointCache)
    {
        LFNeighborPool pool = {};
        uint base = (gJointVariant * gLF.targetCount() + id) * (kLFPool + 1);
#if LF_CAPTURE_NEIGHBORS
        if (gRound == 0u && id % gNeighborDiagnosticStride == 0u)
        {
            uint sample = id / gNeighborDiagnosticStride;
            if (sample < gNeighborDiagnosticCount)
                for (uint i = 0; i < kLFPool + 1u; ++i)
                    gNeighborPoolDiagnostic[sample * (kLFPool + 1u) + i] = gJointPool[base + i];
        }
#endif
        pool.count = gJointPool[base + kLFPool];
        for (uint i = 0; i < pool.count; ++i) pool.groups[i] = gJointPool[base + i];
        for (uint i = 0; i < kLFSlots; ++i) groups[i] = kLFInvalid;
        gNeighbors.drawPool(pool, gNeighbors.requestedCount(), rng, groups);
    }
    else gNeighbors.select(id, rng, groups);
#endif
    }
#endif
    uint acceptedSlots = 0, rejectedGeometry = 0, outsideSlots = 0;
#if LF_ANGULAR_PACKED
    // Three nine-bit horizontal displacements per word. The sorted physical
    // IDs allow two boundaries to encode all row offsets, even with gate holes.
    uint width = 3u * gLF.params.frameDim.x;
    uint row = id / width;
    uint2 lookup = uint2(uint(centralActive) << 30, 0u);
    uint2 ends = uint2(0u);
#if LF_ANGULAR_BATCH
    if (local == 0)
    {
        gQueue.counters.Store(0, 0u);
        gAngularArgs.Store3(0, uint3(0, 1, 1));
    }
#endif
#endif
#if LF_STOCHASTIC_REVERSE_SAMPLES
    uint validSlots = 0;
#endif
    for (uint i = 0; i < kLFCandidateSlots; ++i)
    {
        uint source = kLFInvalid;
        float correction = 1.f;
#if LF_ANCHOR_RGB_REUSE
        if (groups[i] != kLFInvalid)
        {
            // A panel-space proposal names a group through its physical member.
            // Commit its actual active anchor before gating; never read an
            // untraced member's geometry. Repeated/self groups remain proposals.
            uint group = lfGroupIndex(gReSTIR.lfTargetGroups, groups[i]);
            float2 a = gLF.center(lfGroupIndex(gAnchors, id)).xy;
            float2 b = gLF.center(lfGroupIndex(gAnchors, group)).xy;
            float2 d = (b - a) * float2(1.f / 3.f, 1.f);
            groups[i] = dot(d, d) <= gDisk.singleViewRadius * gDisk.singleViewRadius ? group : kLFInvalid;
        }
#endif
        outsideSlots += uint(groups[i] == kLFInvalid);
        // The specialized angular suffix has zero spatial rounds. A spatial
        // gate alone must not turn geometry rejection on for angular slots.
#if LF_EPI_GEOMETRY_GATE || (LF_SINGLEVIEW_GEOMETRY && (LF_RANDOM_DISK || LF_EPIDIRECT_SPATIAL_ROUNDS > 0))
        // Rejection only: preserve the original EPI race, slot order and proposal
        // count. Rejected proposals stay invalid and are never refilled.
        if (groups[i] != kLFInvalid &&
#if LF_EPIDIRECT_SPATIAL_ROUNDS > 0
            (gRound < LF_EPIDIRECT_SPATIAL_ROUNDS ? bool(LF_SINGLEVIEW_GEOMETRY) : bool(LF_EPI_GEOMETRY_GATE)) &&
#endif
#if LF_COMPACT_GEOMETRY_GATE
            !lfSingleViewGeometryGate(gGeometryGate[id], gGeometryGate[groups[i]]))
#else
            !lfSingleViewGeometry(gCompatibilityHits[id], gCompatibilityHits[groups[i]], gLF.camera.origin))
#endif
        {
            groups[i] = kLFInvalid;
            ++rejectedGeometry;
        }
#endif
        if (groups[i] != kLFInvalid)
        {
#if LF_RANDOM_DISK && !LF_SINGLETON_INTERLACED
            // ON disk reuse reads the initialized physical-target bank.
            source = groups[i];
#elif LF_SINGLETON_INTERLACED
            // buildGroups() emits singleton group i containing target i.
            // Positive anchor weights cancel exactly, so the correction is one.
            source = groups[i];
            if (!gFreshSources) sampleNext1D(rng); // Preserve the member-draw stream.
#else
            LFGroup group = gNeighbors.groups[groups[i]];
            if (gFreshSources)
            {
                source = lfGroupIndex(gAnchors, groups[i]);
                float mass = 0.f;
                for (uint j = 0; j < group.count; ++j) mass += gNeighbors.memberWeight(group.members[j]);
                correction = lfCategoricalCorrection(group.count, gNeighbors.memberWeight(source) / mass);
            }
            else source = group.members[min(uint(sampleNext1D(rng) * group.count), group.count - 1)];
#endif
        }
        uint pair = local * kLFCandidateSlots + i;
#if LF_ANGULAR_PACKED
        uint code = 511u;
        if (source != kLFInvalid)
        {
            uint y = source / width;
            if (y < row) ends.x = i + 1u;
            if (y <= row) ends.y = i + 1u;
            int dx = int(source % width) - int(id % width);
            if (abs(dx) <= 255) code = uint(dx + 255);
            else lookup.y |= 1u << 30; // Use full IDs for out-of-range slots.
        }
        lookup[i / 3u] |= code << ((i % 3u) * 9u);
#endif
#if LF_GRID_PAIR
        // Keep the ungated peer address even on one-sided rejection.
        gCandidates[pair] = uint4(source, asuint(correction), 0, peerPairs[i]);
#else
        gCandidates[pair] = uint4(source, asuint(correction), 0, 0);
#endif
#if LF_CAPTURE_SELECTED_NEIGHBORS
        gReSTIR.lfSelectedNeighbors[(1u + gRound * kLFCandidateSlots + i) * gLF.targetCount() + id] = source;
#endif
#if LF_PROXIMITY_FORK
        gCandidates[pair].w = population;
#endif
        acceptedSlots += uint(source != kLFInvalid);
#if LF_STOCHASTIC_REVERSE_SAMPLES
        validSlots |= uint(source != kLFInvalid) << i;
#endif
#if LF_CAPTURE_NEIGHBORS
        if (id % gNeighborDiagnosticStride == 0u)
        {
            uint sample = id / gNeighborDiagnosticStride;
            if (sample < gNeighborDiagnosticCount)
                gNeighborDiagnostic[(gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + i] = source;
        }
#endif
#if !LF_DIRECT_REUSE
        bool reverse = source != kLFInvalid && centralActive;
#if LF_FUSED_REUSE
        // Commit candidates and queue only the reverse mapping in this pass.
        // Forward shifts are evaluated and merged locally by gatherReuse.
        uint first = gQueue.addCounter(uint(reverse));
        if (reverse) gQueue.retraceWorkItems.Store(4 * first, (pair << 1) | 1u);
#else
        bool forward = source != kLFInvalid && gSources[source].weight > 0.f;
        uint first = gQueue.addCounter(uint(forward) + uint(reverse));
        if (forward) gQueue.retraceWorkItems.Store(4 * first++, pair << 1);
        else { LFForwardResult empty = {}; gForward[pair] = empty; }
        if (reverse) gQueue.retraceWorkItems.Store(4 * first, (pair << 1) | 1u);
        forwardCount += uint(forward);
#endif
        reverseCount += uint(reverse);
#endif
    }
#if LF_ANGULAR_PACKED
    gAngularLookup[local] = lookup | (ends << 27);
#endif
#if LF_STOCHASTIC_REVERSE_SAMPLES
    gCandidates[local * kLFCandidateSlots].w = lfReverseMask(validSlots, acceptedSlots, id);
#endif
#if LF_MEASURE_REUSE_SUCCESS
    lfCountWave(gReSTIR.lfStatistics, 80, kLFCandidateSlots);
    lfCountWave(gReSTIR.lfStatistics, 84, acceptedSlots);
    lfCountWave(gReSTIR.lfStatistics, 88, rejectedGeometry);
    lfCountWave(gReSTIR.lfStatistics, 92, outsideSlots);
#endif
#if !LF_DIRECT_REUSE
#if !LF_FUSED_REUSE
    lfCountWave(gReSTIR.lfStatistics, 32, forwardCount);
#endif
    lfCountWave(gReSTIR.lfStatistics, 36, reverseCount);
#endif
}
#endif // !LF_WEIGHTED_MULTIROUND

#if LF_ANGULAR_SHARE
// The donor list is immutable after selection. A cross-batch or one-sided
// link must retain its independent reverse evaluation.
uint lfAngularPeer(uint centralID, uint neighborID)
{
    uint peer = kLFInvalid;
    uint donor = neighborID - gBatchBase;
    if (donor < gBatchCount)
    {
        uint base = donor * kLFCandidateSlots;
        [unroll] for (uint slot = 0; slot < kLFCandidateSlots; ++slot)
            if (gCandidates[base + slot].x == centralID) peer = base + slot;
    }
    return peer;
}
#endif

#if LF_ANGULAR_PRECOMPUTE
#if LF_ANGULAR_COMPACT
static const uint kLFTileSlots = LF_ANGULAR_TILE * kLFCandidateSlots;
groupshared uint sReverseCount;
#if LF_ANGULAR_BATCH
groupshared uint sBatchOffset;
#endif
#endif

#if LF_ANGULAR_PACKED
// The query is in the donor's coordinate system. The return code is
// one-based so zero can represent an unmatched or cross-batch candidate.
uint lfPackedPeer(uint donorLocal, uint code, int dy)
{
    if (donorLocal >= gBatchCount) return 0u;
    uint2 packed = gAngularLookup[donorLocal];
    uint2 ends = (packed >> 27) & 7u;
    uint lo = dy > 0 ? 0u : (dy == 0 ? ends.x : ends.y);
    uint hi = dy > 0 ? ends.x : (dy == 0 ? ends.y : 6u);
    uint rows = (1u << hi) - (1u << lo);
    uint found = 0;
    [unroll] for (uint j = 0; j < 6; ++j)
        if (((packed[j / 3] >> (9 * (j % 3))) & 511u) == 510u - code)
            found |= 1u << j;
    return uint(firstbitlow(found & rows)) + 1u;
}
#endif

[numthreads(LF_ANGULAR_TILE, 1, 1)]
void matchAngular(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    uint local = tid.x + 65536u * tid.y;
    uint first = local - lane;
    if (first >= gBatchCount) return; // Uniform, including dispatch padding.
    uint id = gBatchBase + local;
    uint base = local * kLFCandidateSlots;
#if LF_ANGULAR_COMPACT
    if (lane == 0) sReverseCount = 0;
    uint mask = 0;
#endif
    if (local < gBatchCount)
    {
#if LF_ANGULAR_PACKED
        uint2 packed = gAngularLookup[local];
        uint2 ends = (packed >> 27) & 7u;
        uint peers = 0;
        [unroll] for (uint slot = 0; slot < 6; ++slot)
        {
            uint code = (packed[slot / 3] >> (9 * (slot % 3))) & 511u;
            uint peer = 0u;
            if (code != 511u)
            {
                int dy = slot < ends.x ? -1 : (slot < ends.y ? 0 : 1);
                uint offset = uint(dy * int(3u * gLF.params.frameDim.x) + int(code) - 255);
                peer = lfPackedPeer(local + offset, code, dy);
            }
            else
            {
                if (!(packed.y & (1u << 30))) continue;
                uint donor = gCandidates[base + slot].x;
                if (donor == kLFInvalid) continue;
                uint other = lfAngularPeer(id, donor);
                if (other != kLFInvalid) peer = 1u + other % 6u;
            }
            peers |= peer << (3u * slot);
            if (!peer) mask |= 1u << slot;
        }
        gAngularPeers[local] = peers;
        if (!(packed.x & (1u << 30))) mask = 0;
#else
        [unroll] for (uint slot = 0; slot < kLFCandidateSlots; ++slot)
        {
            uint donor = gCandidates[base + slot].x;
            uint peer = lfAngularPeer(id, donor);
            gCandidates[base + slot].w = peer;
#if LF_ANGULAR_COMPACT
            if (donor != kLFInvalid && peer == kLFInvalid) mask |= 1u << slot;
#endif
        }
#if LF_ANGULAR_COMPACT
        // A zero-weight central reservoir owes no reverse contributions.
        if (!(gCentral[id].weight > 0.f)) mask = 0;
#endif
#endif
    }
#if LF_ANGULAR_COMPACT
    // A tile always has space for all six slots. Reserve a range per wave,
    // never across tiles. Queue order cannot change the slot order in gather.
    uint jobs = countbits(mask);
    uint waveJobs = WaveActiveSum(jobs);
    uint prefix = WavePrefixSum(jobs);
    GroupMemoryBarrierWithGroupSync();
    uint offset = 0;
    if (WaveIsFirstLane()) InterlockedAdd(sReverseCount, waveJobs, offset);
    uint rank = WaveReadLaneFirst(offset) + prefix;
#if LF_ANGULAR_BATCH
    // One batch reservation per tile. The greatest end offset determines
    // the indirect launch size, independent of tile scheduling order.
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        uint start;
        gQueue.counters.InterlockedAdd(0, sReverseCount, start);
        sBatchOffset = start;
        uint threads = start + sReverseCount;
#if !LF_SPLIT_ANGULAR_PROFILE
        threads += gBatchCount * kLFCandidateSlots;
#endif
        uint unused;
        gAngularArgs.InterlockedMax(0, (threads + 63u) / 64u, unused);
    }
    GroupMemoryBarrierWithGroupSync();
    rank += sBatchOffset;
#else
    uint header = (first / LF_ANGULAR_TILE) * (1u + kLFTileSlots);
    rank += header + 1u;
#endif
    while (mask != 0u)
    {
        gQueue.retraceWorkItems.Store(4u * rank, base + uint(firstbitlow(mask)));
        mask &= mask - 1u;
        ++rank;
    }
#if !LF_ANGULAR_BATCH
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) gQueue.retraceWorkItems.Store(4u * header, sReverseCount);
#endif
#endif
}
#endif

#if LF_FUSE_POINT_INIT
// LFInitial.initializeTargets for an identity singleton. J, MIS and the
// categorical correction are one. Preserve the merge and FP32 normalization
// even though the raw donor already uses luminance.
PathReservoir lfInitializeSingleton(uint id, PathReservoir source)
{
    PathReservoir target = {};
    SampleGenerator rng = SampleGenerator(uint2(id, 0x494e4954u), gParams.seed);
    target.merge(source.integrand, 1.f, source, rng, 1.f, 3u);
    target.finalizeReservoirWeight(3u);
    target.M = 1.f;
    return target;
}
#endif

[numthreads(64, 1, 1)]
void shiftReuse(uint3 tid : SV_DispatchThreadID)
{
    uint index = tid.x + 65536 * tid.y;
#if LF_SPLIT_ANGULAR_PROFILE
    uint profilePairs = gBatchCount * kLFCandidateSlots;
    if (gProfileReverse) index += profilePairs;
    else if (index >= profilePairs) return;
#endif
#if LF_GRID_PAIR
    uint n = gBatchCount * kLFCandidateSlots;
    if (index >= (gGridShared ? n : 2u * n)) return;
    uint token = index < n ? index << 1 : ((index - n) << 1) | 1u;
#elif LF_ANGULAR_COMPACT
    uint pairCount = gBatchCount * kLFCandidateSlots;
    if (index >= 2u * pairCount) return;
    uint token = index << 1;
    if (index >= pairCount)
    {
        uint reverseIndex = index - pairCount;
#if LF_ANGULAR_BATCH
        if (reverseIndex >= gQueue.counters.Load(0)) return;
        token = (gQueue.retraceWorkItems.Load(4u * reverseIndex) << 1) | 1u;
#else
        uint header = (reverseIndex / kLFTileSlots) * (1u + kLFTileSlots);
        uint rank = reverseIndex % kLFTileSlots;
        if (rank >= gQueue.retraceWorkItems.Load(4u * header)) return;
        token = (gQueue.retraceWorkItems.Load(4u * (header + 1u + rank)) << 1) | 1u;
#endif
    }
#elif LF_STOCHASTIC_REVERSE_SAMPLES
    // Every forward slot retains its old address. Only dispatch the sampled
    // reverse lanes, including the last partial batch. Empty ranks do no work.
    uint pairCount = gBatchCount * kLFCandidateSlots;
    if (index >= pairCount + gBatchCount * kLFReverseSlots) return;
    uint token = index << 1;
    if (index >= pairCount)
    {
        uint reverseIndex = index - pairCount;
        uint base = (reverseIndex / kLFReverseSlots) * kLFCandidateSlots;
        uint mask = gCandidates[base].w;
        if (reverseIndex % kLFReverseSlots != 0u) mask &= mask - 1u; // Budget 2, second rank.
        if (!mask) return;
        token = ((base + uint(firstbitlow(mask))) << 1) | 1u;
    }
#elif LF_DIRECT_REUSE
    if (index >= gBatchCount * kLFCandidateSlots * 2u) return;
#if LF_CACHE_POINT_VIEW
    // Eligible Point/full-sampling shifts use direction-homogeneous warps.
    // Pair IDs and candidate order are unchanged; no extra dispatch or storage.
    // The subtraction form also covers a final partial batch exactly.
    uint pairCount = gBatchCount * kLFCandidateSlots;
    uint token = index < pairCount ? index << 1 : ((index - pairCount) << 1) | 1u;
#else
    uint token = index;
#endif
#else
    if (index >= gQueue.counters.Load(0)) return;
    // Resolve exact source/destination IDs from the committed candidate list.
    // That list and the batch offset remain immutable until this batch gathers.
    uint token = gQueue.retraceWorkItems.Load(4 * index);
#endif
    uint pair = token >> 1;
    bool reverse = (token & 1u) != 0;
    uint neighborID = gCandidates[pair].x;
#if LF_ANGULAR_PACKED
    uint angularPeer = kLFInvalid;
    if (!reverse)
    {
        uint code = (gAngularPeers[pair / 6u] >> (3u * (pair % 6u))) & 7u;
        if (code) angularPeer = (neighborID - gBatchBase) * 6u + code - 1u;
    }
#elif LF_ANGULAR_PRECOMPUTE
    uint angularPeer = gCandidates[pair].w;
#if !LF_ANGULAR_COMPACT
    if (reverse && angularPeer != kLFInvalid) return;
#endif
#endif
#if LF_GRID_PAIR
    uint centralID = gGridIDs[gBatchBase + pair / kLFCandidateSlots];
    bool reverseOnly = false;
    if (gGridShared && neighborID == kLFInvalid)
    {
        uint peer = gCandidates[pair].w;
        if (peer == kLFInvalid) return;
        if (gCandidates[peer].x == kLFInvalid) return;
        // This lane still owes the other receiver its reverse evaluation.
        neighborID = gGridIDs[gBatchBase + peer / kLFCandidateSlots];
        reverseOnly = true;
    }
#else
    uint centralID = gBatchBase + pair / kLFCandidateSlots;
#endif
    uint sourceID = reverse ? centralID : neighborID;
    uint destinationID = reverse ? neighborID : centralID;
#if LF_DIRECT_REUSE
    PathReservoir source = {};
    bool useCentral = reverse;
#if LF_GRID_PAIR
    useCentral = useCentral || reverseOnly;
#endif
    if (neighborID != kLFInvalid) source = useCentral ? gCentral[sourceID] : gSources[sourceID];
#if LF_FUSE_POINT_INIT
    // Only a reverse (including an unpaired reverse-only lane) uses a center.
    if (gFreshSources && useCentral && neighborID != kLFInvalid)
        source = lfInitializeSingleton(sourceID, source);
#endif
    bool active = neighborID != kLFInvalid && source.weight > 0.f;
#if LF_ANGULAR_SHARE && !LF_ANGULAR_PRECOMPUTE
    // gSources and gCentral alias in the paired angular suffix.
    uint angularPeer = active ? lfAngularPeer(centralID, neighborID) : kLFInvalid;
    if (reverse && angularPeer != kLFInvalid) active = false;
#endif
    lfCountWave(gReSTIR.lfStatistics, 32, uint(active && !useCentral));
    lfCountWave(gReSTIR.lfStatistics, 36, uint(active && useCentral));
    if (!active)
    {
        if (!reverse) { LFForwardResult empty = {}; gForward[pair] = empty; }
        return;
    }
#elif LF_FUSED_REUSE
    PathReservoir source = gCentral[sourceID];
#else
    PathReservoir source = reverse ? gCentral[sourceID] : gSources[sourceID];
#endif
#if LF_CACHE_POINT_VIEW
    uint dest = reusePhysicalTarget(destinationID);
    float3 center;
    // This guide is written by initial tracing, including misses, before reuse.
    // Keep the uniform validity check and the original calibration fallback.
    // Removing the fallback changed FP32 ray rounding in the D3D12 shader;
    // the cached and recomputed view bits themselves were identical.
    if (gReSTIR.lfCaptureEPIPrimaryGuide && gLF.params.filter == 0 && gLF.params.representation == 1)
    {
        uint2 pixel = gLF.pixel(dest);
        center = float3(3u * pixel.x + gLF.channel(dest), pixel.y, gReSTIR.lfEPIPrimaryGuide[dest].z);
    }
    else center = gLF.center(dest);
    float J;
    PathReservoir shifted = shiftLFPathAt(gLF, gReSTIR, gParams, source, dest, center, source.lfSample.filterZ, false, J, true);
#else
    float J;
    PathReservoir shifted = shiftLFPath(gLF, gReSTIR, gParams, source, reusePhysicalTarget(destinationID), source.lfSample.filterZ, false, J);
#endif
    validateReuseShift(source, shifted, reusePhysicalTarget(sourceID), reusePhysicalTarget(destinationID), J);
#if LF_MEASURE_REUSE_SUCCESS
    bool countAsReverse = reverse;
#if LF_GRID_PAIR
    countAsReverse = useCentral; // Includes a one-sided reverse stored in a forward slot.
#endif
    bool positive = J > 0.f && lfTarget(shifted.integrand, countAsReverse && gFreshSources ? PathRISState::initialTargetChannel(destinationID) : reuseTargetChannel(destinationID)) > 0.f;
    lfCountWave(gReSTIR.lfStatistics, 72, uint(!countAsReverse && positive));
    lfCountWave(gReSTIR.lfStatistics, 76, uint(countAsReverse && positive));
#endif
#if !LF_FUSED_REUSE
    if (!reverse)
    {
        LFForwardResult result = {shifted.integrand, J, shifted.reconnectionJacobian};
        gForward[pair] = result;
#if LF_ANGULAR_SHARE
        // Unique donor slots make this the only writer. Selection cleared
        // .z for inactive sources. Gather runs after the shift UAV barrier.
        if (angularPeer != kLFInvalid)
            gCandidates[angularPeer].z = asuint(lfTarget(shifted.integrand, reuseTargetChannel(destinationID)) * J);
#endif
#if LF_GRID_PAIR && LF_GRID_SCATTER
        if (gGridShared)
        {
            // One writer per reciprocal slot, including one-sided gates.
            // Selection cleared .z, so an inactive shift already contributes 0.
            // During this dispatch .x and .w are read-only, .z is write-only.
            uint target = gFreshSources ? PathRISState::initialTargetChannel(destinationID) : reuseTargetChannel(destinationID);
            gCandidates[gCandidates[pair].w].z = asuint(lfTarget(shifted.integrand, target) * J);
        }
#endif
    }
    else
#endif
    {
        gCandidates[pair].z = asuint(lfTarget(shifted.integrand, gFreshSources ? PathRISState::initialTargetChannel(destinationID) : reuseTargetChannel(destinationID)) * J);
    }
}

[numthreads(64, 1, 1)]
void gatherReuse(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
#if LF_GRID_PAIR
    uint id = gGridIDs[gBatchBase + local];
    if (id == kLFInvalid) return;
    uint channel = reuseTargetChannel(id);
#else
    uint id = gBatchBase + local, channel = reuseTargetChannel(id);
#endif
    PathReservoir central = gCentral[id];
#if LF_FUSE_POINT_INIT
    if (gFreshSources) central = lfInitializeSingleton(id, central);
#endif
    uint count = 0;
    for (uint slot = 0; slot < kLFCandidateSlots; ++slot) count += gCandidates[local * kLFCandidateSlots + slot].x != kLFInvalid ? 1 : 0;
    // Quilt uses fixed proposal slots, including unavailable boundary slots.
    if (gLF.params.representation == 2) count = gNeighbors.requestedCount();
    if (count == 0)
    {
#if !LF_COLOR_ONLY_FINAL
        gOutput[id] = central;
#endif
#if LF_TRACE_ROOT_IDS
        gNextRootIDs[id] = gFreshSources ? id : gRootIDs[id];
#endif
#if LF_DECOUPLED_SHADING
        if (gShadeFinalRound) writeConditionalColor(id, central.integrand * central.weight);
#endif
        return;
    }
    float centralHat = lfTarget(central.integrand, channel) / float(count);
    float centralMIS = 1.f;
#if LF_STOCHASTIC_REVERSE_SAMPLES
    uint reverseMask = gCandidates[local * kLFCandidateSlots].w;
    float reverseScale = float(count) / float(min(count, kLFReverseSlots));
#endif
#if LF_CONFIDENCE_WEIGHTING
    // Opt-in comparison with stock spatial pairwise confidence weighting.
    // Candidate selection is geometry/RNG-only, never weighted by radiance.
    float totalConfidence = central.M;
    bool unequalConfidence = false;
    for (uint slot = 0; slot < gNeighbors.requestedCount(); ++slot)
    {
        uint sourceID = gCandidates[local * kLFCandidateSlots + slot].x;
        if (sourceID == kLFInvalid) continue;
        float sourceConfidence = gSources[sourceID].M;
        totalConfidence += sourceConfidence;
        unequalConfidence = unequalConfidence || sourceConfidence != central.M;
    }
    float donorConfidence = totalConfidence - central.M;
    // Preserve the existing arithmetic exactly when all confidences agree.
    if (unequalConfidence) centralMIS = float(count + 1u) * central.M / totalConfidence;
#endif
#if LF_DECOUPLED_SHADING
    float3 colorSum = 0.f;
#endif
#if !LF_COLOR_ONLY_FINAL
    // A final decoupled color has no consumer for the sampled path or its confidence.
    float confidence = central.M;
#if LF_DEFER_GATHER_PAYLOAD
    uint winner = kLFInvalid;
#endif
    PathReservoir result = {};
    SampleGenerator rng = SampleGenerator(uint2(id, 0x47415448u), gParams.seed + 0x9e3779b9u * gRandomRound);
#endif
    uint forwardCount = 0, reverseCount = 0;
    uint forwardPositive = 0;
    for (uint slot = 0; slot < gNeighbors.requestedCount(); ++slot)
    {
        uint pair = local * kLFCandidateSlots + slot;
        uint4 candidate = gCandidates[pair];
        if (candidate.x == kLFInvalid) { if (gLF.params.representation == 2) centralMIS += 1.f; continue; }
        float correction = asfloat(candidate.y), reverseHat = asfloat(candidate.z);
#if LF_GRID_PAIR
        // For a singleton Point target initialization preserves the fresh
        // transport payload when active. Weights and activity stay local.
#if LF_GRID_SCATTER
        if (!(central.weight > 0.f)) reverseHat = 0.f;
#else
        if (gGridShared && central.weight > 0.f)
        {
            LFForwardResult back = gForward[candidate.w];
            uint target = gFreshSources ? PathRISState::initialTargetChannel(candidate.x) : reuseTargetChannel(candidate.x);
            reverseHat = lfTarget(back.integrand, target) * back.jacobian;
        }
#endif
#endif
#if LF_CONFIDENCE_WEIGHTING
        if (unequalConfidence)
        {
            float denominator = reverseHat * donorConfidence + lfTarget(central.integrand, channel) * central.M;
            float reverseMIS = denominator > 0.f ? 1.f - reverseHat * donorConfidence / denominator : 1.f;
            centralMIS += correction * float(count + 1u) * gSources[candidate.x].M / totalConfidence * reverseMIS;
        }
        else
#endif
#if LF_STOCHASTIC_REVERSE_SAMPLES
        // Estimate the sum of completed compensation terms, never the
        // argument of the nonlinear ratio. An omitted shift is not a zero hit.
        if ((reverseMask & (1u << slot)) != 0u)
            centralMIS += reverseScale * correction * lfPairReverseCompensation(lfTarget(central.integrand, channel), reverseHat, count);
#else
        centralMIS += correction * lfPairReverseCompensation(lfTarget(central.integrand, channel), reverseHat, count);
#endif
        PathReservoir source = gSources[candidate.x], shifted = source;
        float J = 0.f;
#if LF_FUSED_REUSE
        shifted.integrand = 0.f;
        if (source.weight > 0.f)
        {
            shifted = shiftLFPath(gLF, gReSTIR, gParams, source, reusePhysicalTarget(id), source.lfSample.filterZ, false, J);
            validateReuseShift(source, shifted, reusePhysicalTarget(candidate.x), reusePhysicalTarget(id), J);
            ++forwardCount;
#if LF_MEASURE_REUSE_SUCCESS
            forwardPositive += uint(J > 0.f && lfTarget(shifted.integrand, channel) > 0.f);
#endif
        }
#else
        LFForwardResult forward = gForward[pair];
        shifted.integrand = forward.integrand;
        shifted.reconnectionJacobian = forward.reconnectionJacobian;
        shifted.lfSample.targetID = reusePhysicalTarget(id);
        shifted.lfSample.filterZ = gLF.params.filter == 0 ? float3(0) : source.lfSample.filterZ;
        J = forward.jacobian;
#endif
        float sourceHat = lfTarget(source.integrand, gFreshSources ? PathRISState::initialTargetChannel(candidate.x) : reuseTargetChannel(candidate.x));
        float destinationHat = lfTarget(shifted.integrand, channel) * J / float(count);
        float mis = lfPairForwardMIS(sourceHat, lfTarget(shifted.integrand, channel) * J, count);
#if LF_CONFIDENCE_WEIGHTING
        if (unequalConfidence)
        {
            float numerator = sourceHat * donorConfidence;
            float denominator = numerator + lfTarget(shifted.integrand, channel) * J * central.M;
            mis = float(count + 1u) * source.M / totalConfidence * (denominator > 0.f ? numerator / denominator : 0.f);
        }
#endif
        shifted.weight = source.weight;
#if LF_DECOUPLED_SHADING
        if (gShadeFinalRound)
        {
            float h = lfTarget(shifted.integrand, channel);
            colorSum += lfDecoupledContribution(shifted.integrand, h, h * J * source.weight * (correction * mis));
        }
#endif
#if !LF_COLOR_ONLY_FINAL
#if LF_DEFER_GATHER_PAYLOAD
        float w = lfTarget(shifted.integrand, channel) * J * source.weight * (correction * mis);
        w = (isnan(w) || isinf(w)) ? 0.f : w;
        result.weight += w;
        if (sampleNext1D(rng) * result.weight < w) winner = pair;
#else
        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);
#endif
        confidence += source.M; // Confidence never divides the estimator.
#endif
    }
#if LF_DECOUPLED_SHADING
    if (gShadeFinalRound)
    {
        float h = lfTarget(central.integrand, channel);
        colorSum += lfDecoupledContribution(central.integrand, h, h * 1.f * central.weight * centralMIS);
        // Resolve adds retained emission/separate DI exactly once.
        writeConditionalColor(id, colorSum / float(count + 1));
    }
#endif
#if !LF_COLOR_ONLY_FINAL
#if LF_DEFER_GATHER_PAYLOAD
    float w = lfTarget(central.integrand, channel) * 1.f * central.weight * centralMIS;
    w = (isnan(w) || isinf(w)) ? 0.f : w;
    result.weight += w;
    bool own = sampleNext1D(rng) * result.weight < w;
    float sumWeight = result.weight;
    if (own) result = central;
    else if (winner != kLFInvalid)
    {
        result = gSources[gCandidates[winner].x];
        LFForwardResult forward = gForward[winner];
        result.integrand = forward.integrand;
        result.reconnectionJacobian = forward.reconnectionJacobian;
        result.lfSample.targetID = reusePhysicalTarget(id);
        result.lfSample.filterZ = gLF.params.filter == 0 ? float3(0) : result.lfSample.filterZ;
    }
    result.weight = sumWeight;
#if LF_TRACE_ROOT_IDS
    // Observe the existing choice. Do not draw another random number or modify transport.
    gNextRootIDs[id] = own ? (gFreshSources ? id : gRootIDs[id]) :
        winner != kLFInvalid ? (gFreshSources ? gCandidates[winner].x : gRootIDs[gCandidates[winner].x]) : kLFInvalid;
#endif
#else
    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);
#endif
    result.weight /= float(count + 1);
    result.finalizeReservoirWeight(channel);
    result.M = min(confidence, float(gHistoryCap));
    gOutput[id] = result;
#endif
#if LF_FUSED_REUSE
    lfCountWave(gReSTIR.lfStatistics, 32, forwardCount);
#if LF_MEASURE_REUSE_SUCCESS
    lfCountWave(gReSTIR.lfStatistics, 72, forwardPositive);
#endif
#endif
}

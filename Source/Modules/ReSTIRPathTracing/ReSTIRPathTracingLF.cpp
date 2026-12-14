// SPDX-License-Identifier: BSD-3-Clause
#include "ReSTIRPathTracing.h"
#include "LFSameViewRect.h"
#include "LFReciprocalGrid.h"
#include "LFEPICells.h"
#include "Core/API/GpuTimer.h"
#include "Core/Platform/OS.h"
#include <fstream>
#include <cstring>
#include <chrono>

namespace Falcor
{
namespace
{
constexpr uint32_t kLFBatchSize = 262144;
// Fixed scratch budget independent of panel/quilt resolution: at most 112 MiB
// for candidate/shift pairs and 32 MiB for two queued directions per pair.
constexpr uint32_t kLFReusePairCapacity = 1048576;
constexpr uint32_t kLFMaxBatchTargets = 262144;
constexpr uint32_t kLFAngularTileTargets = 128;
bool lfPackedAngular(const std::string& mode)
{
    return mode == "CoordinatedPacked" || mode == "CoordinatedFused" || mode == "CoordinatedBatch";
}
bool lfSplitAngularProfile(const LightField::Options& o)
{
    return o.profileReuseStages && o.sameViewPairing != "Off" && o.jointPoolBuilder == "EPIDirect" &&
        o.epiDirectSpatialRounds > 0 && o.rounds == o.epiDirectSpatialRounds + 1 && o.epiNeighbors == 6;
}
constexpr uint32_t kLFJointPoolSize = 25;
constexpr uint32_t kLFJointCacheStride = kLFJointPoolSize + 1; // Ranked IDs, then valid count.
bool lfPreselectWeighted(const LightField& lf)
{
    const auto& o = lf.getOptions();
    return lf.interlaced() && o.jointNeighborSelection == "Weighted" && o.jointPoolBuilder != "EPIDirect" &&
        (o.jointPoolBuilder == "EPI" ? o.epiSharedCandidates : !o.repurposing);
}
// Full-sampling Point targets have identity initialization. Keep the general
// path for filtered/repurposed targets and transport-validation diagnostics.
bool lfPointIdentityInitialization(const LightField& lf)
{
    const auto& o = lf.getOptions();
    return lf.interlaced() && !o.repurposing && o.filter == "Point" && !o.validateTransport;
}
bool lfDirectReuse(const LightField& lf)
{
    const auto& options = lf.getOptions();
    return options.reuseSchedule == "Direct" ||
        (options.reuseSchedule == "Auto" && lf.interlaced() && !options.repurposing);
}
uint3 lfDispatch(uint32_t count) { return uint3(std::min(count, 65536u), div_round_up(count, 65536u), 1u); }
uint32_t lfReuseSlots(const LightField::Options& options)
{
    if (options.neighbors == "QuiltEPIDisk") return options.quiltCombinedSA ? options.spatialNeighbors + options.angularNeighbors : 6;
    if (options.jointPoolBuilder == "EPIDirect") return std::max(options.epiNeighbors, options.epiDirectFinalNeighbors);
    if (options.jointPoolBuilder == "EPI") return options.epiNeighbors;
    if (options.neighbors == "None") return 0;
    if (options.neighbors == "SpatialOnly" || options.neighbors == "RandomScreenDisk") return options.spatialNeighbors;
    if (options.neighbors == "AngularOnly") return options.angularNeighbors;
    const uint32_t sum = options.spatialNeighbors + options.angularNeighbors;
    return options.neighbors == "JointSpatioAngular" ? std::min(8u, sum) : sum;
}
uint32_t lfPrefixSlots(const LightField::Options& o)
{
    // The sampled-ID diagnostic has a fixed maximum stride; retain its general path.
    const bool split = o.epiDirectFinalNeighbors > o.epiNeighbors && o.jointPoolBuilder == "EPIDirect" &&
        o.reuseSchedule == "Direct" && o.neighborDiagnosticSamples == 0 &&
        getEnvironmentVariable("LF_FINAL_SLOT_SPECIALIZATION").value_or("1") != "0";
    return split ? o.epiNeighbors : lfReuseSlots(o);
}
}

bool ReSTIRPathTracing::useLFCompactGeometryGate() const
{
    if (!mpLightField) return false;
    const auto& o = mpLightField->getOptions();
    // Preserve full positions for weighted compatibility and diagnostic exports.
    return o.compactGeometryGate && !o.repurposing &&
        (o.randomDiskGeometry == "SingleView" || o.epiGeometryGate) &&
        o.ssatCompatibility != "PositionNormal" && o.randomDiskGuiding != "PositionNormal" &&
        o.epiCompatibilityAlpha == 0.f && o.neighborDiagnosticSamples == 0 &&
        getEnvironmentVariable("LF_NOMINAL_PROXIMITY_FORK").value_or("0") != "1";
}

bool ReSTIRPathTracing::useLFTemporalPointFastPath(uint32_t bit) const
{
    if (!mpLightField || !lfPointIdentityInitialization(*mpLightField)) return false;
    // Process-level controls for isolated parity/timing experiments. Keep fixed
    // for the process lifetime: host allocation and shader defines must agree.
    static const auto mode = getEnvironmentVariable("LF_TEMPORAL_POINT_FAST_PATHS").value_or("auto");
    const auto& o = mpLightField->getOptions();
    const bool validatedContinuous = o.interlacedViewMode == "Continuous" && o.interlacedReuseTarget == "LuminanceRGB" &&
        (o.temporalLookup == "ArithmeticProfile" || o.temporalLookup == "ArithmeticSpatialAngular" ||
         o.temporalLookup == "ArithmeticSpatialAngularAllChannels" || o.temporalLookup == "ExhaustiveSpatialAngularAllChannels");
    // Native discrete-camera TS3A3/general-motion parity covers this path.
    // These caches hold current-frame data; temporal shifts still opt out of
    // the primary-hit cache, including their previous-camera queries.
    const bool validatedDiscrete = o.interlacedViewMode == "DiscreteNominal" && o.interlacedReuseTarget == "OwningChannel" &&
        o.temporalLookup == "ReducedLattice" && o.temporalLatticeMetric == "SpatialAngular" && o.temporalCameraMotion == "General" &&
        mOptions.shiftMapping == ReSTIRPT::ShiftMapping::Hybrid && lfDirectReuse(*mpLightField) &&
        o.neighbors == "JointSpatioAngular" && o.jointPoolBuilder == "EPIDirect";
    // Bits: identity initialization, deferred payload, cached view, primary hits.
    const uint32_t mask = mode == "auto" ? (validatedContinuous || validatedDiscrete ? 15u : 0u) : mode == "all" ? 15u : mode == "reuse" ? 7u : mode == "identity" ? 1u :
        mode == "defer" ? 2u : mode == "view" ? 4u : mode == "primary" ? 8u : 0u;
    return (mask & bit) != 0;
}

bool ReSTIRPathTracing::supportsLFPointTemporalOptimization() const
{
    if (!mpLightField || !mOptions.useTemporalResampling || mOptions.temporalUpdateForDynamicScene ||
        !lfPointIdentityInitialization(*mpLightField)) return false;
    const auto& options = mpLightField->getOptions();
    return options.interlacedViewMode == "DiscreteNominal" && options.temporalLookup == "ReducedLattice" &&
        options.temporalCameraMotion == "General" && options.temporalCandidates == 1 &&
        getEnvironmentVariable("LF_TEMPORAL_PROFILE_SPLIT").value_or("0") != "1";
}

bool ReSTIRPathTracing::useLFCompactTemporal() const
{
    static const bool enabled = getEnvironmentVariable("LF_TEMPORAL_COMPACT").value_or("1") == "1";
    return enabled && supportsLFPointTemporalOptimization() &&
        getEnvironmentVariable("LF_TEMPORAL_VARIANCE_DIAGNOSTICS").value_or("0") != "1";
}

bool ReSTIRPathTracing::useLFTemporalPrimaryCache() const
{
    static const bool enabled = getEnvironmentVariable("LF_TEMPORAL_PRIMARY_CACHE").value_or("0") == "1";
    return enabled && supportsLFPointTemporalOptimization() && useLFPointPrimaryHitCache() &&
        mStaticParams.samplesPerPixel == 1;
}

bool ReSTIRPathTracing::useLFTemporalViewCache() const
{
    if (!mpLightField || !mOptions.useTemporalResampling) return false;
    const auto& o = mpLightField->getOptions();
    return o.cacheTemporalViews && mpLightField->interlaced() && o.filter == "Point" &&
        (o.temporalLookup == "ArithmeticProfile" || o.temporalLookup == "ArithmeticSpatialAngular" ||
         o.temporalLookup == "ArithmeticSpatialAngularAllChannels" || o.temporalLookup == "ExhaustiveSpatialAngularAllChannels" ||
         (o.temporalLookup == "ReducedLattice" && o.interlacedViewMode == "DiscreteNominal" &&
          (o.temporalLatticeMetric == "SpatialAngular" || o.temporalLatticeMetric == "SSATSpatialAngular")));
}

void ReSTIRPathTracing::prepareLFTemporalViews(RenderContext* context)
{
    if (!useLFTemporalViewCache()) return;
    const auto& p = mpLightField->getParams();
    const auto bits = [](float v) { uint32_t u; std::memcpy(&u, &v, sizeof(u)); return u; };
    // Calibration, address layout, and scoring arithmetic only. Camera motion,
    // seeds and reservoir-history resets do not change calibrated view values.
    const std::array<uint32_t, 10> key = {p.frameDim.x, p.frameDim.y, p.representation,
        p.viewCount, p.reverseViews, p.interlacedViewMode, bits(p.lineCount), bits(p.tanTilt),
        bits(p.offset), uint32_t(mLFTemporalViewFastScore)};
    if (mLFTemporalViewValid && mLFTemporalViewKey == key) return;
    FALCOR_PROFILE(context, "LF temporal view cache build");
    const uint32_t count = mpLightField->targetCount();
    if (!mpLFTemporalViews || mpLFTemporalViews->getElementCount() != count)
        mpLFTemporalViews = mpDevice->createStructuredBuffer(sizeof(float), count,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    auto root = mpLFBuildTemporalViews->getRootVar();
    mpLightField->bindShaderData(root["gLF"]);
    root["gOutputViews"] = mpLFTemporalViews;
    mpLFBuildTemporalViews->execute(context, lfDispatch(count));
    mLFTemporalViewKey = key;
    mLFTemporalViewValid = true;
    ++mLFTemporalViewBuilds;
}

void ReSTIRPathTracing::prepareLFSameViewRect()
{
    const auto& o = mpLightField->getOptions();
    const bool reciprocal = o.sameViewPairing != "Off";
    if (o.randomDiskSampling != "SameViewRect" || mLFReuseSlots == 0)
    {
        mpLFSameViewRectPatterns = nullptr; mpLFSameViewRectRanges = nullptr; mpLFSameViewRectOffsets = nullptr;
        mLFSameViewRectValid = false;
        mpLFGridIDs = nullptr;
        mpLFGridPatterns = nullptr;
        mLFGridDim = uint2(0);
        return;
    }
    const auto& p = mpLightField->getParams();
    const auto bits = [](float v) { uint32_t u; std::memcpy(&u, &v, sizeof(u)); return u; };
    const bool dense = o.sameViewPattern == "Dense";
    const std::array<uint32_t, 12> key = {p.frameDim.x, p.frameDim.y, p.representation, p.viewCount,
        p.reverseViews, p.interlacedViewMode, bits(p.lineCount), bits(p.tanTilt), bits(p.offset),
        o.sameViewRectRadiusN, o.sameViewRectRadiusY, uint32_t(dense)};
    if (mLFSameViewRectValid && key == mLFSameViewRectKey && reciprocal == (mpLFGridIDs != nullptr))
    {
        FALCOR_CHECK(!reciprocal || mLFGridDim.x * mLFGridDim.y <= mLFPrefixBatch, "LF grid exceeds slot capacity");
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint32_t> offsets, addresses, views;
    mpLightField->buildEPINominalIndex(mpDevice, offsets, addresses, views);
    auto upload = [&](std::vector<uint32_t>& data) {
        if (data.empty()) data.push_back(0u); // Valid empty-population resource.
        return mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(data.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
    };
    if (reciprocal)
    {
        auto grid = buildLFReciprocalGrid(3u * p.frameDim.x, p.frameDim.y, p.viewCount, views, mLFPrefixBatch, dense);
        auto patterns = buildLFReciprocalPatterns(dense);
        mpLFGridIDs = upload(grid.ids);
        mpLFGridPatterns = upload(patterns);
        mLFGridDim = uint2(grid.width, grid.height);
        mpLFSameViewRectPatterns = nullptr;
        mpLFSameViewRectRanges = nullptr;
        mpLFSameViewRectOffsets = nullptr;
    }
    else
    {
        auto table = buildLFSameViewRectTables(3u * p.frameDim.x, p.frameDim.y, p.viewCount,
            offsets, addresses, views, o.sameViewRectRadiusN, o.sameViewRectRadiusY);
        mpLFSameViewRectPatterns = upload(table.targetPatterns);
        mpLFSameViewRectRanges = upload(table.patternRanges);
        mpLFSameViewRectOffsets = upload(table.packedOffsets);
        mpLFGridIDs = nullptr;
        mpLFGridPatterns = nullptr;
        mLFGridDim = uint2(0);
    }
    mLFSameViewRectKey = key;
    mLFSameViewRectValid = true;
    ++mLFSameViewRectBuilds;
    mLFSameViewRectBuildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    logInfo("LF SameViewRect ({} pairing) precomputed in {:.1f} ms", o.sameViewPairing, mLFSameViewRectBuildMs);
}

void ReSTIRPathTracing::prepareLightFieldGroups()
{
    const uint32_t count = mpLightField->targetCount();
    if ((useLFSingletonGroups() ? !mpLFSingletonViews : !mpLFGroups) || any(mLFGroupDimensions != mFrameDim))
    {
        std::vector<LFGroup> groups;
        std::vector<uint32_t> targetGroups;
        mpLightField->buildGroups(groups, targetGroups);
        mLFGroupCount = uint32_t(groups.size());
        const auto flags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
        if (useLFSingletonGroups())
        {
            // Preserve the CPU-calibrated integer view exactly; membership and anchors are identity maps.
            const bool bytes = mpLightField->getParams().viewCount <= 256u;
            std::vector<uint32_t> views(bytes ? (count + 3u) / 4u : count, 0u);
            for (uint32_t id = 0; id < count; ++id)
                if (bytes) views[id / 4u] |= groups[id].view << (8u * (id % 4u));
                else views[id] = groups[id].view;
            mpLFSingletonViews = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(views.size()), flags,
                MemoryType::DeviceLocal, views.data());
            mpLFGroups = nullptr; mpLFTargetGroups = nullptr; mpLFAnchors = nullptr;
        }
        else
        {
            mpLFSingletonViews = nullptr;
            mpLFGroups = mpDevice->createStructuredBuffer(sizeof(LFGroup), mLFGroupCount, flags, MemoryType::DeviceLocal, groups.data());
            mpLFTargetGroups = mpDevice->createStructuredBuffer(sizeof(uint32_t), count, flags, MemoryType::DeviceLocal, targetGroups.data());
            mpLFAnchors = mpDevice->createStructuredBuffer(sizeof(uint32_t), mLFGroupCount, flags);
        }
        if (!useLFAnchorRGBReuse() && mpLightField->getOptions().neighbors != "QuiltEPIDisk" &&
            mpLightField->getOptions().jointPoolBuilder != "SSAT" &&
            mpLightField->getOptions().jointPoolBuilder != "EPI" && mpLightField->getOptions().jointPoolBuilder != "EPIDirect")
        {
            std::vector<uint32_t> offsets, indices;
            mpLightField->buildGroupIndex(groups, mLFIndexCells, offsets, indices);
            mpLFGroupOffsets = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(offsets.size()), flags, MemoryType::DeviceLocal, offsets.data());
            mpLFGroupIndices = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(indices.size()), flags, MemoryType::DeviceLocal, indices.data());
        }
        else { mpLFGroupOffsets = nullptr; mpLFGroupIndices = nullptr; mLFIndexCells = uint2(0); }
        mpLFEPIOccupiedRows = nullptr; mpLFEPIOccupiedMasks = nullptr;
        mpLFEPINominalViews = nullptr;
        mpLFEPINominalRankTiles = nullptr;
        mpLFEPINominalRowMasks = nullptr;
        mpLFEPICellRepresentatives = nullptr;
        mpLFEPICellRowPrefixes = nullptr;
        mLFEPICellSize = mLFEPICellColumns = mLFEPICellRows = mLFEPICellWords = 0;
        mLFEPIInverse = {};
        if ((mpLightField->getOptions().jointPoolBuilder == "EPI" || mpLightField->getOptions().jointPoolBuilder == "EPIDirect") &&
            mLFReuseSlots > 0 && !mpLightField->getOptions().epiDirectNominal)
            mLFEPIInverse = mpLightField->certifyEPIInverse();
        if (mpLightField->getOptions().jointPoolBuilder == "EPI" && mLFReuseSlots > 0)
        {
            if (mpLightField->getOptions().epiLookup == "Indexed")
            {
                std::vector<uint32_t> offsets, stripes;
                mpLightField->buildEPIRowIndex(offsets, stripes);
                mpLFEPIOffsets = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(offsets.size()), flags,
                    MemoryType::DeviceLocal, offsets.data());
                mpLFEPIStripes = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(stripes.size()), flags,
                    MemoryType::DeviceLocal, stripes.data());
            }
            else { mpLFEPIOffsets = nullptr; mpLFEPIStripes = nullptr; }
            if (mpLightField->getOptions().epiLookup == "Arithmetic" && mpLightField->getOptions().epiOccupiedPeriods)
            {
                std::vector<uint32_t> rows, masks;
                mpLightField->buildEPIOccupiedPeriods(mLFEPIInverse.stripeGuard, rows, masks);
                mpLFEPIOccupiedRows = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(rows.size()), flags,
                    MemoryType::DeviceLocal, rows.data());
                mpLFEPIOccupiedMasks = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(masks.size()), flags,
                    MemoryType::DeviceLocal, masks.data());
            }
        }
        else { mpLFEPIOffsets = nullptr; mpLFEPIStripes = nullptr; }
        if (mpLightField->getOptions().epiDirectNominal && mLFReuseSlots > 0)
        {
            std::vector<uint32_t> offsets, packedAddresses, packedViews;
            mpLightField->buildEPINominalIndex(mpDevice, offsets, packedAddresses, packedViews);
            auto upload = [&](const std::vector<uint32_t>& data) {
                return mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(data.size()), flags,
                    MemoryType::DeviceLocal, data.data());
            };
            mpLFEPIOffsets = upload(offsets); mpLFEPIStripes = upload(packedAddresses);
            mpLFEPINominalViews = upload(packedViews);
            if (mpLightField->getOptions().epiDirectRepresentativeCells || mpLightField->getOptions().epiDirectProjectedCells)
            {
                const auto& p = mpLightField->getParams();
                auto cells = LFEPICells::build(p.frameDim.x, p.frameDim.y, p.viewCount,
                    mpLightField->getOptions().epiDirectRepresentativeCellSize, packedViews,
                    !mpLightField->getOptions().epiDirectProjectedCells);
                mpLFEPICellRepresentatives = upload(cells.representatives);
                if (!cells.rowPrefixes.empty()) mpLFEPICellRowPrefixes = upload(cells.rowPrefixes);
                mLFEPICellSize = cells.size; mLFEPICellColumns = cells.columns;
                mLFEPICellRows = cells.rows; mLFEPICellWords = cells.words;
            }
            else if (mpLightField->getOptions().epiDirectNominalRankTiles)
            {
                std::vector<uint32_t> tiles;
                mpLightField->buildEPINominalRankTiles(offsets, packedAddresses, tiles);
                mpLFEPINominalRankTiles = upload(tiles);
                if (mpLightField->getOptions().epiDirectNominalRowMaskTile)
                {
                    std::vector<uint32_t> masks;
                    mpLightField->buildEPINominalRowMasks(packedViews, mpLightField->getOptions().epiDirectNominalRowMaskTile, masks);
                    mpLFEPINominalRowMasks = upload(masks);
                }
            }
        }
        if (mpLightField->getOptions().jointPoolBuilder == "EPIDirect" && mLFReuseSlots > 0 &&
            mpLightField->getOptions().epiDirectOccupiedPeriods && !mpLightField->getOptions().epiDirectEnumeration &&
            !mpLightField->getOptions().epiDirectIntervalRanks && !mpLightField->getOptions().epiDirectCellEnumeration &&
            !mpLightField->getOptions().epiDirectNominal)
        {
            std::vector<uint32_t> rows, masks;
            mpLightField->buildEPIDirectOccupiedPeriods(mLFEPIInverse.stripeGuard, rows, masks);
            mpLFEPIOccupiedRows = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(rows.size()), flags,
                MemoryType::DeviceLocal, rows.data());
            mpLFEPIOccupiedMasks = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(masks.size()), flags,
                MemoryType::DeviceLocal, masks.data());
        }
        mLFGroupDimensions = mFrameDim;
        mResetTemporalReservoirs = true;
        mLFJointCacheValid = false;
    }
}

void ReSTIRPathTracing::prepareLightFieldResources()
{
    if (!useLFTemporalViewCache())
    {
        mpLFTemporalViews = nullptr;
        mLFTemporalViewValid = false;
    }
    const auto& temporalOptions = mpLightField->getOptions();
    const bool nominalTemporal = mpLightField->interlaced() && temporalOptions.interlacedViewMode == "DiscreteNominal" &&
        temporalOptions.epiDirectNominal && temporalOptions.filter == "Point" && !temporalOptions.repurposing;
    FALCOR_CHECK(temporalOptions.jointPoolBuilder != "EPIDirect" || !mOptions.useTemporalResampling || nominalTemporal ||
        (useLFInterlacedRGBReuse() && temporalOptions.interlacedViewMode == "Continuous"),
        "LF EPIDirect temporal reuse requires full-sampling Point Continuous LuminanceRGB or DiscreteNominal");
    const uint32_t count = mpLightField->targetCount();
    // Group preparation allocates EPI inverse metadata based on this frame's slots.
    mLFReuseSlots = lfReuseSlots(mpLightField->getOptions());
    if (temporalOptions.colorOnlyFinalGather || temporalOptions.fusePointInitialization)
    {
        FALCOR_CHECK(!mOptions.useTemporalResampling && lfPointIdentityInitialization(*mpLightField) &&
            useLFInterlacedRGBReuse() && useLFDecoupledShading(),
            "LF colorOnlyFinalGather and fusePointInitialization require temporal off and full-sampling interlaced Point LuminanceRGB reuse");
    }
    prepareLightFieldGroups();
    const uint32_t activeCount = getLightFieldReuseTargetCount();
    // Align full batches to waves; the final partial batch remains bounds-checked.
    mLFReuseBatch = std::min(activeCount, std::min(kLFMaxBatchTargets,
        (kLFReusePairCapacity / std::max(1u, mLFReuseSlots) / 64u) * 64u));
    // Production S6 must not dispatch twelve slots merely because final A requests twelve.
    mLFPrefixSlots = lfPrefixSlots(mpLightField->getOptions());
    mLFPrefixBatch = std::min(activeCount, std::min(kLFMaxBatchTargets,
        (kLFReusePairCapacity / std::max(1u, mLFPrefixSlots) / 64u) * 64u));
    prepareLFSameViewRect();
    const uint32_t pairSlots = std::max(mLFReuseBatch * mLFReuseSlots, mLFPrefixBatch * mLFPrefixSlots);
    mLFTemporalBatch = std::min(count, kLFMaxBatchTargets);
    const bool compactTemporal = useLFCompactTemporal();
    const uint32_t temporalSlots = mOptions.useTemporalResampling && !compactTemporal ? mLFTemporalBatch * 2 : 0;
    const uint32_t scratchSlots = std::max(1u, std::max(pairSlots, temporalSlots));
    const bool fused = mpLightField->getOptions().reuseSchedule == "Fused";
    const bool direct = lfDirectReuse(*mpLightField);
    mLFQueueCapacity = std::max(kLFBatchSize, std::max(direct ? 0u : mLFReuseBatch * mLFReuseSlots * (fused ? 1u : 2u), temporalSlots));
    createOrDestroyBuffer(mpReservoirs, "pathReservoirs", activeCount);
    createOrDestroyBuffer(mpPrevReservoirs, "pathReservoirs", activeCount);
    createOrDestroyBuffer(mpLFFresh, "pathReservoirs", activeCount, !temporalOptions.fusePointInitialization);
    createOrDestroyBuffer(mpLFInitialShifts, "pathReservoirs", activeCount);
    // Reuse encodes an immutable candidate-pair index and direction in one word.
    // Anchor and temporal passes still require their original 16-byte records.
    const uint32_t reuseQueueBytes = direct ? 0u : mLFReuseBatch * mLFReuseSlots * (fused ? 1u : 2u) * sizeof(uint32_t);
    // Direct A6 owns the existing retrace scratch after initialization and temporal reuse.
    // Reserve one count and up to six reverse pair IDs per target, also for the last tile.
    const auto& angularMode = mpLightField->getOptions().angularPairing;
    const bool packedAngular = lfPackedAngular(angularMode);
    const uint32_t angularBytes = angularMode == "CoordinatedCompacted" || packedAngular
        ? div_round_up(mLFPrefixBatch, kLFAngularTileTargets) * (1u + kLFAngularTileTargets * mLFPrefixSlots) * sizeof(uint32_t) : 0u;
    createOrDestroyRawBuffer(mpRetraceWorkItems, std::max({kLFBatchSize * 16u, reuseQueueBytes, temporalSlots * 16u, angularBytes}), true);
    createOrDestroyRawBuffer(mpCounters, sizeof(uint32_t), true);
    createOrDestroyRawBuffer(mpLFStatistics, 128, true);
    createOrDestroyRawBuffer(mpLFJointBuildCounters, 16, true);
    // Independent banks for initial identity and spatial/angular inverse failures.
    if (!mpLFDiagnostics) mpLFDiagnostics = mpDevice->createStructuredBuffer(sizeof(float4), 2 * 32 * 8,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    // The general temporal path supports filtered mixtures and uses full reservoirs.
    createOrDestroyBuffer(mpLFReuseShifts, "pathReservoirs", std::max(1u, temporalSlots));
    const auto allocateStructured = [&](ref<Buffer>& buffer, uint32_t stride, uint32_t elements) {
        if (elements == 0) buffer = nullptr;
        else if (!buffer || buffer->getElementCount() != elements)
            buffer = mpDevice->createStructuredBuffer(stride, elements,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    };
    const uint32_t compactTargets = compactTemporal ? mLFTemporalBatch : 0;
    allocateStructured(mpLFAngularLookup, sizeof(uint2), packedAngular ? mLFPrefixBatch : 0);
    allocateStructured(mpLFAngularPeers, sizeof(uint32_t), packedAngular ? mLFPrefixBatch : 0);
    if (angularMode != "CoordinatedBatch") mpLFAngularArgs = nullptr;
    else if (!mpLFAngularArgs)
        mpLFAngularArgs = mpDevice->createBuffer(3 * sizeof(uint32_t), ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
    allocateStructured(mpLFTemporalDonors, sizeof(uint32_t), compactTargets);
    allocateStructured(mpLFTemporalForward, 5 * sizeof(float), compactTargets);
    allocateStructured(mpLFTemporalReverse, sizeof(float), compactTargets);
    const uint32_t forwardSlots = fused ? 1u : std::max(1u, pairSlots);
    if (!mpLFForwardResults || mpLFForwardResults->getElementCount() != forwardSlots)
        mpLFForwardResults = mpDevice->createStructuredBuffer(5 * sizeof(float), forwardSlots,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    if (!mpLFCandidates || mpLFCandidates->getElementCount() != scratchSlots)
        mpLFCandidates = mpDevice->createStructuredBuffer(sizeof(uint4), scratchSlots,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    const auto& options = mpLightField->getOptions();
    if (options.captureSelectedNeighbors)
    {
        FALCOR_CHECK(options.reuseSchedule == "Direct" && options.jointPoolBuilder == "EPIDirect" &&
            !options.repurposing && options.temporalCandidates == 1 && mLFPrefixSlots == mLFReuseSlots,
            "Full selected-neighbor capture requires full-sampling EPIDirect and one temporal candidate");
        const uint32_t elements = count * (1u + options.rounds * mLFReuseSlots);
        if (!mpLFSelectedNeighbors || mpLFSelectedNeighbors->getElementCount() != elements)
            mpLFSelectedNeighbors = mpDevice->createStructuredBuffer(sizeof(uint32_t), elements,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFSelectedNeighbors = nullptr;
    // LF disables HitInfo compression: retain the same binary32 barycentrics
    // as its original primary query. Every singleton target, including misses,
    // overwrites its entry during initial tracing before any spatial reuse.
    if (useLFPointPrimaryHitCache())
    {
        const uint32_t hitCount = useLFAnchorRGBShift() ? count : activeCount;
        if (!mpLFPointPrimaryHits || mpLFPointPrimaryHits->getElementCount() != hitCount)
            mpLFPointPrimaryHits = mpDevice->createStructuredBuffer(sizeof(uint4), hitCount,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFPointPrimaryHits = nullptr;
    const uint32_t temporalPrimaryTargets = useLFTemporalPrimaryCache() ? count : 0;
    allocateStructured(mpLFPreviousPointPrimaryHits, sizeof(uint4), temporalPrimaryTargets);
    allocateStructured(mpLFPrimaryHitDistances, sizeof(float), temporalPrimaryTargets);
    if (useLFQuiltMotionVectors())
    {
        const auto dim = mpLightField->getParams().frameDim;
        if (!mpLFQuiltMotionVectors || mpLFQuiltMotionVectors->getWidth() != dim.x || mpLFQuiltMotionVectors->getHeight() != dim.y)
            mpLFQuiltMotionVectors = mpDevice->createTexture2D(dim.x, dim.y, ResourceFormat::RG32Float, 1, 1, nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFQuiltMotionVectors = nullptr;
    if (useLFAnchorRGBShift())
    {
        const auto flags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
        if (!mpLFFinalIndirect || mpLFFinalIndirect->getElementCount() != count)
            mpLFFinalIndirect = mpDevice->createStructuredBuffer(sizeof(float), count, flags);
        if (options.neighborDiagnosticSamples != 0)
        {
            if (!mpLFExpansionDiagnostic || mpLFExpansionDiagnostic->getElementCount() != count)
                mpLFExpansionDiagnostic = mpDevice->createStructuredBuffer(sizeof(float4), count, flags);
        }
        else mpLFExpansionDiagnostic = nullptr;
    }
    else { mpLFFinalIndirect = nullptr; mpLFExpansionDiagnostic = nullptr; }
    if (useLFInterlacedRGBReuse() && useLFDecoupledShading())
    {
        // One writer per physical subpixel. Never race three RGB threads on a float4 texture.
        if (!mpLFConditionalColor || mpLFConditionalColor->getElementCount() != count)
            mpLFConditionalColor = mpDevice->createStructuredBuffer(sizeof(float), count,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFConditionalColor = nullptr;
    if (getEnvironmentVariable("LF_TEMPORAL_VARIANCE_DIAGNOSTICS").value_or("0") == "1")
    {
        const auto& probeOptions = mpLightField->getOptions();
        FALCOR_CHECK(useLFInterlacedRGBReuse() && probeOptions.initialRISTarget == "Luminance" &&
            probeOptions.filter == "Point" && !probeOptions.repurposing &&
            (probeOptions.rounds == 2 || probeOptions.rounds == 3) && probeOptions.reuseSchedule != "Fused",
            "Variance ladder requires full-sampling Point LuminanceRGB, luminance initial RIS and two/three unfused rounds");
        if (!mpLFVariance || mpLFVariance->getElementCount() != count * 5)
            mpLFVariance = mpDevice->createStructuredBuffer(sizeof(float2), count * 5,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFVariance = nullptr;
    mLFProximityFork = getEnvironmentVariable("LF_NOMINAL_PROXIMITY_FORK").value_or("0") == "1";
    if (mLFProximityFork)
    {
        const auto& o = mpLightField->getOptions();
        FALCOR_CHECK(useLFInterlacedRGBReuse() && useLFDecoupledShading() && o.initialRISTarget == "Luminance" &&
            o.filter == "Point" && !o.repurposing && o.jointPoolBuilder == "EPIDirect" && o.epiDirectNominal &&
            o.epiDirectNominalRankTiles && !o.epiDirectRepresentativeCells && !o.epiDirectProjectedCells && o.interlacedViewMode == "DiscreteNominal" &&
            o.rounds == 3 && o.epiDirectSpatialRounds == 2 && o.reuseSchedule == "Direct" &&
            o.epiDirectFinalNeighbors == 0 && o.epiNeighbors == 6 && o.epiDirectViewRadius == 4.f &&
            o.epiRowRadius == 1 && o.epiDirectNominalRowMaskTile == 0 && o.epiGeometryGate &&
            o.spatialNeighbors == 6 && o.randomDiskSampling == "SameViewRect" && o.randomDiskGeometry == "SingleView" &&
            o.separatePrimaryEmission && mOptions.sampleDI &&
            !mOptions.useTemporalResampling && mStaticParams.samplesPerPixel == 1 && lfPointIdentityInitialization(*mpLightField),
            "Proximity fork requires one-tree, no-temporal, Point Nominal rank-tile S6/S6/A6, V4/Y1, geometry gate");
        const auto flags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
        const uint32_t samples = div_round_up(count / 3, 450u) * 3;
        if (!mpLFFinalFork || mpLFFinalFork->getElementCount() != samples * 6 * 4)
        {
            mpLFFinalFork = mpDevice->createStructuredBuffer(sizeof(float4), samples * 6 * 4, flags);
            mpLFFinalForkSamples = mpDevice->createStructuredBuffer(sizeof(float4), samples * 6 * 7 * 3, flags);
            mpLFFinalForkStatus = mpDevice->createStructuredBuffer(sizeof(uint32_t), 24, flags);
            mpLFRootIDs = mpDevice->createStructuredBuffer(sizeof(uint32_t), count, flags);
            mpLFNextRootIDs = mpDevice->createStructuredBuffer(sizeof(uint32_t), count, flags);
        }
    }
    else if (getEnvironmentVariable("LF_FINAL_A_FORK").value_or("0") == "1")
    {
        const auto& o = mpLightField->getOptions();
        FALCOR_CHECK(useLFInterlacedRGBReuse() && o.initialRISTarget == "Luminance" && o.filter == "Point" &&
            !o.repurposing && o.jointPoolBuilder == "EPIDirect" && o.epiDirectCellEnumeration &&
            o.rounds == 3 && o.epiDirectSpatialRounds == 2 && o.reuseSchedule == "Direct" && o.epiDirectFinalNeighbors == 0,
            "Final-A fork requires the baseline Point S6/S6/A6 optimized EPIDirect chain");
        const auto flags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
        const uint32_t samples = div_round_up(count / 3, 450u) * 3;
        if (!mpLFFinalFork || mpLFFinalFork->getElementCount() != count * 5)
        {
            mpLFFinalFork = mpDevice->createStructuredBuffer(sizeof(float4), count * 5, flags);
            mpLFFinalForkSamples = mpDevice->createStructuredBuffer(sizeof(float4), samples * 5 * 13, flags);
            mpLFFinalForkStatus = mpDevice->createStructuredBuffer(sizeof(uint32_t), 20, flags);
        }
    }
    else { mpLFFinalFork = nullptr; mpLFFinalForkSamples = nullptr; mpLFFinalForkStatus = nullptr; }
    if (!mLFProximityFork) { mpLFRootIDs = nullptr; mpLFNextRootIDs = nullptr; }
    if (mpLightField->useEPIPrimaryHit())
    {
        if (!mpLFEPIPrimaryGuide || mpLFEPIPrimaryGuide->getElementCount() != count)
            mpLFEPIPrimaryGuide = mpDevice->createStructuredBuffer(sizeof(float4), count,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFEPIPrimaryGuide = nullptr;
    if (options.neighborDiagnosticSamples != 0 && mLFReuseSlots > 0)
    {
        mLFNeighborDiagnosticStride = std::max(1u, div_round_up(activeCount, options.neighborDiagnosticSamples));
        // At the native resolution an exact 8192-way stride is divisible by
        // three and would inspect only one RGB channel.
        if (mLFNeighborDiagnosticStride % 3u == 0u) ++mLFNeighborDiagnosticStride;
        mLFNeighborDiagnosticCount = div_round_up(activeCount, mLFNeighborDiagnosticStride);
        const uint64_t elements = uint64_t(mLFNeighborDiagnosticCount) * mLFReuseSlots * options.rounds;
        FALCOR_CHECK(elements <= UINT32_MAX, "LF neighbor diagnostic exceeds 32-bit addressing");
        if (!mpLFNeighborDiagnostic || mpLFNeighborDiagnostic->getElementCount() != elements)
            mpLFNeighborDiagnostic = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(elements),
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        const uint32_t poolElements = mLFNeighborDiagnosticCount * kLFJointCacheStride;
        if (!mpLFNeighborPoolDiagnostic || mpLFNeighborPoolDiagnostic->getElementCount() != poolElements)
            mpLFNeighborPoolDiagnostic = mpDevice->createStructuredBuffer(sizeof(uint32_t), poolElements,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else
    {
        mpLFNeighborDiagnostic = nullptr;
        mpLFNeighborPoolDiagnostic = nullptr;
        mLFNeighborDiagnosticStride = mLFNeighborDiagnosticCount = 0;
    }
    const bool weighted = options.jointNeighborSelection == "Weighted";
    const bool compatibility = options.ssatCompatibility == "PositionNormal";
    const bool epiCompatibility = options.epiCompatibilityAlpha > 0.f;
    const bool guidedDisk = options.neighbors == "RandomScreenDisk" && options.randomDiskGuiding == "PositionNormal";
    const bool nominalGuiding = options.nominalGuiding != "None";
    if (nominalGuiding)
    {
        if (!mpLFCGNSGuides || mpLFCGNSGuides->getElementCount() != activeCount)
            mpLFCGNSGuides = mpDevice->createStructuredBuffer(32u, activeCount,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFCGNSGuides = nullptr;
    const bool compactGate = useLFCompactGeometryGate();
    if (compactGate)
    {
        if (!mpLFGeometryGate || mpLFGeometryGate->getElementCount() != activeCount)
            mpLFGeometryGate = mpDevice->createStructuredBuffer(sizeof(float4), activeCount,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFGeometryGate = nullptr;
    if (!compactGate && (compatibility || guidedDisk || epiCompatibility || options.randomDiskGeometry == "SingleView" || options.epiGeometryGate))
    {
        if (!mpLFCompatibilityHits || mpLFCompatibilityHits->getElementCount() != activeCount)
            mpLFCompatibilityHits = mpDevice->createStructuredBuffer(sizeof(float3) * 2, activeCount,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFCompatibilityHits = nullptr;
    if (options.neighbors == "RandomScreenDisk" && options.randomDiskSampling != "SameViewTableR10" &&
        options.randomDiskSampling != "SameViewRect" && !mpLFDiskOffsets)
    {
        auto offsets = LightField::buildScreenDiskOffsets(options.spatialRadius);
        mLFDiskOffsetCount = uint32_t(offsets.size());
        if (offsets.empty()) offsets.emplace_back(0, 0);
        mpLFDiskOffsets = mpDevice->createStructuredBuffer(sizeof(int2), uint32_t(offsets.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, offsets.data());
    }
    if (lfPreselectWeighted(*mpLightField) && mLFReuseSlots > 0)
    {
        const uint64_t elements = uint64_t(count) * mLFReuseSlots * (options.rounds - options.epiDirectSpatialRounds);
        FALCOR_CHECK(elements <= UINT32_MAX, "LF weighted round selections exceed 32-bit addressing");
        if (!mpLFWeightedNeighbors || mpLFWeightedNeighbors->getElementCount() != elements)
            mpLFWeightedNeighbors = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(elements),
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    }
    else mpLFWeightedNeighbors = nullptr;
    if (((weighted && !mpLightField->useEPIPrimaryHit() && (options.cacheJointNeighbors || compatibility)) || guidedDisk || epiCompatibility || nominalGuiding) && mLFReuseSlots > 0)
    {
        // Cache deterministic geometry only. Weighted choices are independently
        // resampled in selectNeighbors for every frame and reuse round.
        if (!mpLFJointGuidance || mpLFJointGuidance->getElementCount() != count)
        {
            mpLFJointGuidance = mpDevice->createStructuredBuffer(sizeof(float3), count,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
            mLFJointCacheValid = false;
        }
        mpLFJointPool = nullptr;
        mLFJointVariants = 0;
    }
    else if (!weighted && options.neighbors == "JointSpatioAngular" && options.cacheJointNeighbors && mLFReuseSlots > 0)
    {
        // With unit anchor weights the fresh/later scores are bit-identical.
        // Otherwise preserve both policies, including singleton roundoff.
        const uint32_t variants = options.rounds > 1 && any(options.anchorWeights != float3(1.f)) ? 2u : 1u;
        const uint64_t elements = uint64_t(count) * kLFJointCacheStride * variants;
        FALCOR_CHECK(elements <= UINT32_MAX, "LF joint candidate cache exceeds 32-bit addressing");
        if (!mpLFJointPool || mpLFJointPool->getElementCount() != elements)
        {
            const auto flags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
            mpLFJointPool = mpDevice->createStructuredBuffer(sizeof(uint32_t), uint32_t(elements), flags);
            mpLFJointGuidance = mpDevice->createStructuredBuffer(sizeof(float3), count, flags);
            mLFJointCacheValid = false;
        }
        mLFJointVariants = variants;
    }
    else
    {
        mpLFJointPool = nullptr;
        mpLFJointGuidance = nullptr;
        mLFJointVariants = 0;
        mLFJointCacheValid = false;
    }
    if (mReallocate) mRecompile = true;
    mReallocate = false;
}

void ReSTIRPathTracing::compileLightFieldPasses(const DefineList& defines, const ProgramDesc& baseDesc)
{
    ProgramDesc desc = baseDesc;
    desc.setCompilerFlags(SlangCompilerFlags::FloatingPointModePrecise);
    if (mpLFVariance)
        createComputePass(mpLFVarianceProbe, "ReSTIRPathTracing/LFVarianceProbe.cs.slang", defines, desc, "main");
    else mpLFVarianceProbe = nullptr;
    const std::string file = "ReSTIRPathTracing/LFInitial.cs.slang";
    DefineList initialDefines = defines;
    initialDefines.add("LF_IDENTITY_INITIALIZATION", lfPointIdentityInitialization(*mpLightField) &&
        (!mOptions.useTemporalResampling || useLFTemporalPointFastPath(1)) ? "1" : "0");
    createComputePass(mpLFSelectAnchors, file, initialDefines, desc, "selectAnchors");
    createComputePass(mpLFQueueAnchorShifts, file, initialDefines, desc, "queueAnchorShifts");
    createComputePass(mpLFCacheAnchorShifts, file, initialDefines, desc, "cacheAnchorShifts");
    createComputePass(mpLFInitializeTargets, file, initialDefines, desc, "initializeTargets");
    createComputePass(mpLFValidateTransport, file, initialDefines, desc, "validateTransport");
    if (useLFAnchorRGBShift())
    {
        DefineList finalDefines = defines;
        finalDefines.add("LF_VALIDATE_TRANSPORT", mpLightField->getOptions().validateTransport ? "1" : "0");
        finalDefines.add("LF_CAPTURE_EXPANSION", mpLightField->getOptions().neighborDiagnosticSamples != 0 ? "1" : "0");
        createComputePass(mpLFFinalAnchorShift, "ReSTIRPathTracing/LFFinalAnchorShift.cs.slang", finalDefines, desc, "main");
    }
    else mpLFFinalAnchorShift = nullptr;
    const std::string reuse = "ReSTIRPathTracing/LFReuse.cs.slang";
    DefineList reuseDefines = defines;
    reuseDefines.add("LF_TRACE_ROOT_IDS", mLFProximityFork ? "1" : "0");
    reuseDefines.add("LF_PROXIMITY_FORK", "0");
    // Keep the interlaced shader variants and selection RNG untouched.
    if (mpLightField->getOptions().neighbors == "QuiltEPIDisk") reuseDefines.add("LF_QUILT_DISK", "1");
    if (mpLightField->getOptions().quiltCombinedSA) reuseDefines.add("LF_QUILT_COMBINED_SA", "1");
    // Reuse the current frame's EPI view only for the validated Point/full-sampling path.
    reuseDefines.add("LF_CACHE_POINT_VIEW", lfDirectReuse(*mpLightField) && lfPointIdentityInitialization(*mpLightField) &&
        (!mOptions.useTemporalResampling || useLFTemporalPointFastPath(4)) && mpLightField->useEPIPrimaryHit() ? "1" : "0");
    reuseDefines.add("LF_DEFER_GATHER_PAYLOAD", lfDirectReuse(*mpLightField) && lfPointIdentityInitialization(*mpLightField) &&
        (!mOptions.useTemporalResampling || useLFTemporalPointFastPath(2)) ? "1" : "0");
    // Zero-neighbor reuse is skipped on the host; keep unused entry points valid.
    const uint32_t prefixSlots = lfPrefixSlots(mpLightField->getOptions());
    const uint32_t finalSlots = lfReuseSlots(mpLightField->getOptions());
    reuseDefines.add("LF_REUSE_SLOTS", std::to_string(std::max(1u, prefixSlots)));
    reuseDefines.add("LF_FUSED_REUSE", mpLightField->getOptions().reuseSchedule == "Fused" ? "1" : "0");
    reuseDefines.add("LF_DIRECT_REUSE", lfDirectReuse(*mpLightField) ? "1" : "0");
    reuseDefines.add("LF_VALIDATE_TRANSPORT", mpLightField->getOptions().validateTransport ? "1" : "0");
    reuseDefines.add("LF_SINGLETON_INTERLACED", mpLightField->interlaced() && !mpLightField->getOptions().repurposing ? "1" : "0");
    reuseDefines.add("LF_ANALYTIC_JOINT", mpLightField->getOptions().jointPoolBuilder == "Analytic" ? "1" : "0");
    reuseDefines.add("LF_ANALYTIC_EPI", mpLightField->getOptions().jointPoolBuilder == "EPI" ? "1" : "0");
    reuseDefines.add("LF_DIRECT_EPI", mpLightField->getOptions().jointPoolBuilder == "EPIDirect" ? "1" : "0");
    reuseDefines.add("LF_DIRECT_EPI_CAPACITY", std::to_string(std::max(8u,
        prefixSlots < finalSlots ? mpLightField->getOptions().epiNeighbors : mpLightField->getOptions().epiDirectFinalNeighbors)));
    reuseDefines.add("LF_DIRECT_EPI_OCCUPIED_PERIODS", mpLightField->getOptions().epiDirectOccupiedPeriods &&
        !mpLightField->getOptions().epiDirectCellEnumeration ? "1" : "0");
    reuseDefines.add("LF_DIRECT_EPI_ENUMERATE", mpLightField->getOptions().epiDirectEnumeration ? "1" : "0");
    reuseDefines.add("LF_DIRECT_EPI_INTERVAL_RANKS", mpLightField->getOptions().epiDirectIntervalRanks ? "1" : "0");
    reuseDefines.add("LF_DIRECT_EPI_CELLS", mpLightField->getOptions().epiDirectCellEnumeration ? "1" : "0");
    reuseDefines.add("LF_DIRECT_EPI_RANDOM_ORDER", mpLightField->getOptions().epiDirectRandomOrder ? "1" : "0");
    reuseDefines.add("LF_DIRECT_EPI_NOMINAL", mpLightField->getOptions().epiDirectNominal ? "1" : "0");
    reuseDefines.add("LF_NOMINAL_REPRESENTATIVES", mpLightField->getOptions().epiDirectRepresentativeCells ? "1" : "0");
    reuseDefines.add("LF_NOMINAL_PROJECTED_CELLS", mpLightField->getOptions().epiDirectProjectedCells ? "1" : "0");
    reuseDefines.add("LF_PROJECTED_VIEW_RADIUS", std::to_string(mpLightField->getOptions().epiDirectProjectedViewRadius));
    reuseDefines.add("LF_NOMINAL_RANK_TILES", mpLightField->getOptions().epiDirectNominalRankTiles &&
        !mpLightField->getOptions().epiDirectRepresentativeCells && !mpLightField->getOptions().epiDirectProjectedCells ? "1" : "0");
    reuseDefines.add("LF_NOMINAL_ROW_MASK_TILE", std::to_string(mpLightField->getOptions().epiDirectNominalRowMaskTile));
    reuseDefines.add("LF_NOMINAL_STREAMED", !mpLightField->getOptions().epiDirectRepresentativeCells &&
        !mpLightField->getOptions().epiDirectProjectedCells && mpLightField->getOptions().epiDirectNominalRankTiles &&
        (mpLightField->getOptions().epiDirectViewRadius > 4.f || mpLightField->getOptions().epiRowRadius > 1u ||
         mpLightField->getOptions().epiDirectNominalRowMaskTile != 0u) ? "1" : "0");
    const auto& selectorOptions = mpLightField->getOptions();
    FALCOR_CHECK(!selectorOptions.stochasticReverseSamples || (!mpLFFinalFork && !mpLFVariance),
        "Stochastic reverse MIS does not support final-fork or variance diagnostics");
    const uint32_t stochasticRound = selectorOptions.stochasticReverseRound;
    reuseDefines.add("LF_STOCHASTIC_REVERSE_SAMPLES",
        std::to_string(stochasticRound == 0 ? selectorOptions.stochasticReverseSamples : 0));
    reuseDefines.add("LF_NOMINAL_GUIDING", selectorOptions.nominalGuiding != "None" ? "1" : "0");
    reuseDefines.add("LF_NOMINAL_SSAT_ANGULAR", selectorOptions.nominalGuiding == "PositionNormalSSAT" ? "1" : "0");
    reuseDefines.add("LF_NOMINAL_SELECTION_CAPACITY", selectorOptions.nominalGuiding != "None" ? "32" : "8");
    reuseDefines.add("LF_EPI_STRATIFIED", selectorOptions.epiStratified ? "1" : "0");
    reuseDefines.add("LF_EPI_SPARSE_COVERAGE", selectorOptions.epiSparseCoverage ? "1" : "0");
    reuseDefines.add("LF_EPI_OCCUPIED_PERIODS", selectorOptions.epiOccupiedPeriods && selectorOptions.epiLookup == "Arithmetic" ? "1" : "0");
    reuseDefines.add("LF_EPI_UNIFORM_FAST", selectorOptions.uniformNeighborFastPath &&
        selectorOptions.epiScoreMode == "Uniform" && selectorOptions.epiCompatibilityAlpha == 0.f && !selectorOptions.repurposing ? "1" : "0");
    reuseDefines.add("LF_SSAT_UNIFORM", selectorOptions.ssatScoreMode == "Uniform" ? "1" : "0");
    reuseDefines.add("LF_SSAT_UNIFORM_FAST", selectorOptions.ssatScoreMode == "Uniform" && selectorOptions.uniformNeighborFastPath ? "1" : "0");
    reuseDefines.add("LF_SSAT_UNIFORM_STEP", std::to_string(selectorOptions.ssatUniformSpatialStep));
    reuseDefines.add("LF_SSAT_UNIFORM_CUTOFF", std::to_string(selectorOptions.ssatUniformAngularCutoff));
    reuseDefines.add("LF_SSAT_PRUNED_CUTOFF", std::to_string(selectorOptions.ssatPrunedViewCutoff));
    reuseDefines.add("LF_EPI_COMPATIBILITY", mpLightField->getOptions().epiCompatibilityAlpha > 0.f ? "1" : "0");
    reuseDefines.add("LF_EPI_ZERO_FALLBACK", mpLightField->getOptions().epiCompatibilityAlpha == 1.f ? "1" : "0");
    reuseDefines.add("LF_SSAT_JOINT", mpLightField->getOptions().jointPoolBuilder == "SSAT" ? "1" : "0");
    reuseDefines.add("LF_SSAT_PRUNED", mpLightField->getOptions().ssatSampler != "Race" ? "1" : "0");
    reuseDefines.add("LF_COMPATIBILITY_PRUNED", mpLightField->getOptions().ssatCompatibility == "PositionNormal" ? "1" : "0");
    reuseDefines.add("LF_GUIDED_DISK", mpLightField->getOptions().randomDiskGuiding == "PositionNormal" ? "1" : "0");
    reuseDefines.add("LF_SINGLEVIEW_DISK", selectorOptions.randomDiskSampling == "SingleView" ? "1" : "0");
    reuseDefines.add("LF_SAMEVIEW_TABLE", selectorOptions.randomDiskSampling == "SameViewTableR10" ? "1" : "0");
    reuseDefines.add("LF_SAMEVIEW_RECT", selectorOptions.randomDiskSampling == "SameViewRect" ? "1" : "0");
    reuseDefines.add("LF_EPIDIRECT_SPATIAL_ROUNDS", std::to_string(selectorOptions.epiDirectSpatialRounds));
    reuseDefines.add("LF_WEIGHTED_FIRST_ROUND", std::to_string(selectorOptions.epiDirectSpatialRounds));
    reuseDefines.add("LF_SINGLEVIEW_GEOMETRY", selectorOptions.randomDiskGeometry == "SingleView" ? "1" : "0");
    reuseDefines.add("LF_EPI_GEOMETRY_GATE", selectorOptions.epiGeometryGate ? "1" : "0");
    reuseDefines.add("LF_COMPATIBILITY_HITS", mpLightField->getOptions().ssatCompatibility == "PositionNormal" ||
        mpLightField->getOptions().randomDiskGuiding == "PositionNormal" || mpLightField->getOptions().epiCompatibilityAlpha > 0.f ? "1" : "0");
    reuseDefines.add("LF_SSAT_ENVELOPE", mpLightField->getOptions().ssatSampler == "Envelope" ? "1" : "0");
    reuseDefines.add("LF_SSAT_ENVELOPE_FIXED", mpLightField->getOptions().ssatEnvelopeFixedProposal ? "1" : "0");
    reuseDefines.add("LF_WEIGHTED_JOINT", mpLightField->getOptions().jointNeighborSelection == "Weighted" &&
        mpLightField->getOptions().jointPoolBuilder != "EPI" && mpLightField->getOptions().jointPoolBuilder != "EPIDirect" ? "1" : "0");
    reuseDefines.add("LF_WEIGHTED_PRESELECTED", lfPreselectWeighted(*mpLightField) ? "1" : "0");
    reuseDefines.add("LF_RANDOM_DISK", mpLightField->getOptions().neighbors == "RandomScreenDisk" ? "1" : "0");
    reuseDefines.add("LF_CAPTURE_NEIGHBORS", mpLightField->getOptions().neighborDiagnosticSamples != 0 ? "1" : "0");
    reuseDefines.add("LF_MEASURE_REUSE_SUCCESS", mpLightField->getOptions().measureReuseSuccess ? "1" : "0");
    reuseDefines.add("LF_GRID_PAIR", "0");
    mpLFMatchAngular = nullptr;
    if (selectorOptions.sameViewPairing != "Off")
    {
        FALCOR_CHECK(!mpLFVariance && !mpLFFinalFork, "Reciprocal LF does not support fork or variance probes");
        auto gridDefines = reuseDefines;
        gridDefines.add("LF_GRID_PAIR", "1");
        if (selectorOptions.fusePointInitialization) gridDefines.add("LF_FUSE_POINT_INIT", "1");
        gridDefines.add("LF_GRID_SCATTER", selectorOptions.sameViewGather == "Scatter" ? "1" : "0");
        gridDefines.add("LF_GRID_DENSE", selectorOptions.sameViewPattern == "Dense" ? "1" : "0");
        createComputePass(mpLFGridSelect, reuse, gridDefines, desc, "selectNeighbors");
        createComputePass(mpLFGridShift, reuse, gridDefines, desc, "shiftReuse");
        createComputePass(mpLFGridGather, reuse, gridDefines, desc, "gatherReuse");
        // The remaining kernels serve only the angular suffix.
        reuseDefines.add("LF_EPIDIRECT_SPATIAL_ROUNDS", "0");
        if (selectorOptions.colorOnlyFinalGather) reuseDefines.add("LF_COLOR_ONLY_FINAL", "1");
        const auto& pairing = selectorOptions.angularPairing;
        const bool packed = lfPackedAngular(pairing);
        const bool compact = pairing == "CoordinatedCompacted" || packed;
        const bool precompute = compact || pairing == "CoordinatedPrecomputed";
        if (lfSplitAngularProfile(selectorOptions)) reuseDefines.add("LF_SPLIT_ANGULAR_PROFILE", "1");
        if (pairing == "CoordinatedReference" || pairing == "CoordinatedShared" || precompute)
        {
            FALCOR_CHECK(mpLightField->targetCount() <= (1u << 24), "Coordinated LF priorities require 24-bit target IDs");
            reuseDefines.add("LF_ANGULAR_COORDINATED", "1");
        }
        if (pairing == "Opportunistic" || pairing == "CoordinatedShared" || precompute)
            reuseDefines.add("LF_ANGULAR_SHARE", "1");
        if (precompute)
        {
            if (packed) reuseDefines.add("LF_ANGULAR_PACKED", "1");
            if (pairing == "CoordinatedFused" || pairing == "CoordinatedBatch")
                reuseDefines.add("LF_ANGULAR_FUSED_SELECT", "1");
            if (pairing == "CoordinatedBatch") reuseDefines.add("LF_ANGULAR_BATCH", "1");
            reuseDefines.add("LF_ANGULAR_PRECOMPUTE", "1");
            reuseDefines.add("LF_ANGULAR_TILE", std::to_string(kLFAngularTileTargets));
            reuseDefines.add("LF_ANGULAR_COMPACT", compact ? "1" : "0");
            createComputePass(mpLFMatchAngular, reuse, reuseDefines, desc, "matchAngular");
        }
    }
    else
    {
        mpLFGridSelect = nullptr;
        mpLFGridShift = nullptr;
        mpLFGridGather = nullptr;
    }
    createComputePass(mpLFSelectNeighbors, reuse, reuseDefines, desc, "selectNeighbors");
    createComputePass(mpLFShiftReuse, reuse, reuseDefines, desc, "shiftReuse");
    createComputePass(mpLFGatherReuse, reuse, reuseDefines, desc, "gatherReuse");
    if (prefixSlots < finalSlots)
    {
        auto finalDefines = reuseDefines;
        finalDefines.add("LF_REUSE_SLOTS", std::to_string(finalSlots));
        finalDefines.add("LF_DIRECT_EPI_CAPACITY", std::to_string(std::max(8u, finalSlots)));
        createComputePass(mpLFFinalSelectNeighbors, reuse, finalDefines, desc, "selectNeighbors");
        createComputePass(mpLFFinalShiftReuse, reuse, finalDefines, desc, "shiftReuse");
        createComputePass(mpLFFinalGatherReuse, reuse, finalDefines, desc, "gatherReuse");
    }
    else { mpLFFinalSelectNeighbors = nullptr; mpLFFinalShiftReuse = nullptr; mpLFFinalGatherReuse = nullptr; }
    if (stochasticRound != 0)
    {
        auto stochasticDefines = reuseDefines;
        stochasticDefines.add("LF_STOCHASTIC_REVERSE_SAMPLES", std::to_string(selectorOptions.stochasticReverseSamples));
        if (stochasticRound == selectorOptions.rounds && prefixSlots < finalSlots)
        {
            stochasticDefines.add("LF_REUSE_SLOTS", std::to_string(finalSlots));
            stochasticDefines.add("LF_DIRECT_EPI_CAPACITY", std::to_string(std::max(8u, finalSlots)));
        }
        createComputePass(mpLFStochasticSelectNeighbors, reuse, stochasticDefines, desc, "selectNeighbors");
        createComputePass(mpLFStochasticShiftReuse, reuse, stochasticDefines, desc, "shiftReuse");
        createComputePass(mpLFStochasticGatherReuse, reuse, stochasticDefines, desc, "gatherReuse");
    }
    else
    {
        mpLFStochasticSelectNeighbors = nullptr;
        mpLFStochasticShiftReuse = nullptr;
        mpLFStochasticGatherReuse = nullptr;
    }
    if (mpLFFinalFork)
    {
        auto forkDefines = reuseDefines;
        forkDefines.add("LF_REUSE_SLOTS", mLFProximityFork ? "6" : "12");
        forkDefines.add("LF_DIRECT_EPI_CAPACITY", mLFProximityFork ? "8" : "12");
        forkDefines.add("LF_PROXIMITY_FORK", mLFProximityFork ? "1" : "0");
        forkDefines.add("LF_PROXIMITY_ORACLE", getEnvironmentVariable("LF_PROXIMITY_ORACLE").value_or("0"));
        forkDefines.add("LF_CAPTURE_NEIGHBORS", "0");
        forkDefines.add("LF_MEASURE_REUSE_SUCCESS", "0");
        createComputePass(mpLFFinalForkSelect, reuse, forkDefines, desc, "selectNeighbors");
        createComputePass(mpLFFinalForkShift, reuse, forkDefines, desc, "shiftReuse");
        createComputePass(mpLFFinalForkGather, reuse, forkDefines, desc, "gatherReuse");
        createComputePass(mpLFFinalForkProbe, mLFProximityFork ? "ReSTIRPathTracing/LFProximityProbe.cs.slang" :
            "ReSTIRPathTracing/LFFinalPoolProbe.cs.slang", forkDefines, desc, "main");
    }
    createComputePass(mpLFBuildJointGuidance, reuse, reuseDefines, desc, "buildJointGuidance");
    createComputePass(mpLFBuildJointPool, reuse, reuseDefines, desc, "buildJointPool");
    if (lfPreselectWeighted(*mpLightField))
    {
        auto roundDefines = reuseDefines;
        if (mpLightField->getOptions().jointPoolBuilder == "EPI")
        {
            roundDefines.add("LF_EPI_MULTIROUND", "1");
            roundDefines.add("LF_EPI_ROUNDS", std::to_string(mpLightField->getOptions().rounds));
        }
        else
        {
            roundDefines.add("LF_WEIGHTED_MULTIROUND", "1");
            roundDefines.add("LF_WEIGHTED_ROUNDS", std::to_string(selectorOptions.rounds - selectorOptions.epiDirectSpatialRounds));
        }
        createComputePass(mpLFPreselectWeighted, reuse, roundDefines, desc, "preselectWeightedNeighbors");
    }
    else mpLFPreselectWeighted = nullptr;
    mLFJointCacheValid = false;
    const std::string temporal = "ReSTIRPathTracing/LFTemporal.cs.slang";
    auto temporalDefines = defines;
    // ReducedLattice scores with canonical center(), without the arithmetic
    // modes' reciprocal helper. Build its cache with that exact same rounding.
    mLFTemporalViewFastScore = mpLightField->getOptions().temporalLookup != "ReducedLattice" &&
        getEnvironmentVariable("LF_TEMPORAL_FAST_SCORE").value_or("1") != "0";
    temporalDefines.add("LF_TEMPORAL_FAST_SCORE", mLFTemporalViewFastScore ? "1" : "0");
    // Builder never reads its own table. This is a scoring cache; winning-ray
    // calibration and all path shifts still follow the existing implementation.
    temporalDefines.add("LF_TEMPORAL_VIEW_CACHE", "0");
    if (useLFTemporalViewCache())
        createComputePass(mpLFBuildTemporalViews, "ReSTIRPathTracing/LFTemporalViewCache.cs.slang",
            temporalDefines, desc, "buildViews");
    else mpLFBuildTemporalViews = nullptr;
    temporalDefines.add("LF_TEMPORAL_VIEW_CACHE", useLFTemporalViewCache() ? "1" : "0");
    const auto& lookup = mpLightField->getOptions().temporalLookup;
    temporalDefines.add("LF_TEMPORAL_GENERAL_MOTION", mpLightField->getOptions().temporalCameraMotion == "General" ? "1" : "0");
    temporalDefines.add("LF_TEMPORAL_LOOKUP", lookup == "ArithmeticProfile" ? "1" :
        lookup == "ArithmeticSpatialAngular" ? "2" : lookup == "ExhaustiveSpatialAngular" ? "3" :
        lookup == "ArithmeticSpatialAngularAllChannels" ? "4" : lookup == "ExhaustiveSpatialAngularAllChannels" ? "5" :
        lookup == "ReducedLattice" ? "6" : "0");
    mLFTemporalProfileSplit = getEnvironmentVariable("LF_TEMPORAL_PROFILE_SPLIT").value_or("0") == "1";
    FALCOR_CHECK(!mLFTemporalProfileSplit || (mpLightField->getOptions().profileReuseStages &&
        mpLightField->interlaced() && mpLightField->getOptions().filter == "Point" &&
        (lookup == "ArithmeticProfile" || lookup == "ArithmeticSpatialAngular" || lookup == "ArithmeticSpatialAngularAllChannels" || lookup == "ReducedLattice")),
        "Temporal split profiling requires Point interlaced arithmetic lookup and profileReuseStages");
    temporalDefines.add("LF_TEMPORAL_PROFILE_SPLIT", mLFTemporalProfileSplit ? "1" : "0");
    temporalDefines.add("LF_TEMPORAL_COMPACT", useLFCompactTemporal() ? "1" : "0");
    createComputePass(mpLFCollectHistory, temporal, temporalDefines, desc, "collectHistory");
    createComputePass(mpLFShiftHistory, temporal, temporalDefines, desc, "shiftHistory");
    createComputePass(mpLFGatherHistory, temporal, temporalDefines, desc, "gatherHistory");
    mpLFLocalizeHistory = mpLFLookupHistory = mpLFShiftHistoryReverse = nullptr;
    if (mLFTemporalProfileSplit)
    {
        createComputePass(mpLFLocalizeHistory, temporal, temporalDefines, desc, "localizeHistory");
        createComputePass(mpLFLookupHistory, temporal, temporalDefines, desc, "lookupHistory");
        temporalDefines.add("LF_TEMPORAL_PROFILE_DIRECTION", "0");
        createComputePass(mpLFShiftHistory, temporal, temporalDefines, desc, "shiftHistory");
        temporalDefines.add("LF_TEMPORAL_PROFILE_DIRECTION", "1");
        createComputePass(mpLFShiftHistoryReverse, temporal, temporalDefines, desc, "shiftHistory");
    }
}

ShaderVar ReSTIRPathTracing::bindLightFieldPass(RenderContext* context, const ref<ComputePass>& pass)
{
    auto root = pass->getRootVar();
    mpScene->bindShaderData(root["gScene"]);
    mpScene->bindShaderDataForRaytracing(context, root["gScene"]);
    root["gPathTracer"] = mpPathTracerBlock;
    mpLightField->bindShaderData(root["gLF"]);
    setShaderData(root["gReSTIR"]);
    root["gParams"].setBlob(mPathTracerParams);
    root["gAnchorWeights"] = mpLightField->getOptions().anchorWeights;
    root["gGroupCount"] = mLFGroupCount;
    root["gGroups"] = mpLFGroups;
    root["gGroupViews"] = mpLFSingletonViews;
    root["gTargetGroups"] = mpLFTargetGroups;
    root["gAnchors"] = mpLFAnchors;
    root["gFresh"] = mpReservoirs;
    root["gShifts"] = mpLFInitialShifts;
    root["gTargets"] = mpLFFresh;
    root["gQueue"]["counters"] = mpCounters;
    root["gQueue"]["retraceWorkItems"] = mpRetraceWorkItems;
    return root;
}

void ReSTIRPathTracing::selectLightFieldAnchors(RenderContext* context)
{
    mLFReuseDispatches = mLFTemporalDispatches = 0;
    prepareLightFieldJointCache(context);
    FALCOR_PROFILE(context, "LF select anchors");
    context->clearUAV(mpLFStatistics->getUAV().get(), uint4(0));
    context->clearUAV(mpLFDiagnostics->getUAV().get(), float4(0));
    if (mpLFSelectedNeighbors) context->clearUAV(mpLFSelectedNeighbors->getUAV().get(), uint4(0xffffffffu));
    if (useLFSingletonGroups()) return; // Statistics and diagnostics are still reset above.
    bindLightFieldPass(context, mpLFSelectAnchors);
    mpLFSelectAnchors->execute(context, lfDispatch(mLFGroupCount));
}

bool ReSTIRPathTracing::useLFDecoupledShading() const
{
    // With no spatial/angular proposals, resolve the retained reservoir normally.
    return mpLightField && lfReuseSlots(mpLightField->getOptions()) > 0 &&
        (useLFInterlacedRGBReuse() ||
            (mpLightField->getOptions().representation == "Quilt" && mOptions.useDecoupledShading));
}

void ReSTIRPathTracing::updateLightField(RenderContext* context, const ref<Texture>& pColorBuffer)
{
    FALCOR_PROFILE(context, "LF reservoir pipeline");
    if (useLFAnchorRGBReuse())
    {
        // Keep every reuse round in the compact RGB anchor domain.
        reuseLightField(context, pColorBuffer);
        if (useLFAnchorRGBShift())
        {
            FALCOR_PROFILE(context, "LF final anchor shifts");
            auto root = mpLFFinalAnchorShift->getRootVar();
            mpScene->bindShaderData(root["gScene"]);
            mpScene->bindShaderDataForRaytracing(context, root["gScene"]);
            root["gPathTracer"] = mpPathTracerBlock;
            mpLightField->bindShaderData(root["gLF"]);
            setShaderData(root["gReSTIR"]);
            root["gParams"].setBlob(mPathTracerParams);
            root["gAnchorWeights"] = mpLightField->getOptions().anchorWeights;
            root["gGroupCount"] = mLFGroupCount;
            root["gGroups"] = mpLFGroups;
    root["gGroupViews"] = mpLFSingletonViews;
            root["gAnchors"] = mpLFAnchors;
            root["gSources"] = mpReservoirs;
            root["gIndirect"] = mpLFFinalIndirect;
            if (mpLFExpansionDiagnostic) root["gExpansionRecords"] = mpLFExpansionDiagnostic;
            mpLFFinalAnchorShift->execute(context, lfDispatch(mLFGroupCount));
        }
        mResetTemporalReservoirs = false;
        return;
    }
    if (!mpLightField->getOptions().fusePointInitialization)
    {
    FALCOR_PROFILE(context, "LF initialize targets");
    // Avoid writing and rereading an unchanged full reservoir for each singleton.
    if (!(lfPointIdentityInitialization(*mpLightField) && (!mOptions.useTemporalResampling || useLFTemporalPointFastPath(1))))
    for (uint32_t base = 0; base < mpLightField->targetCount(); base += kLFBatchSize)
    {
        const uint32_t count = std::min(kLFBatchSize, mpLightField->targetCount() - base);
        context->clearUAV(mpCounters->getUAV().get(), uint4(0));
        auto var = bindLightFieldPass(context, mpLFQueueAnchorShifts);
        var["gBatchBase"] = base;
        var["gBatchCount"] = count;
        {
            FALCOR_PROFILE(context, "LF queue anchor shifts");
            mpLFQueueAnchorShifts->execute(context, lfDispatch(count));
        }
        bindLightFieldPass(context, mpLFCacheAnchorShifts);
        {
            FALCOR_PROFILE(context, "LF execute anchor shifts");
            mpLFCacheAnchorShifts->execute(context, lfDispatch(count));
        }
    }
    bindLightFieldPass(context, mpLFInitializeTargets);
    if (mpLightField->getOptions().validateTransport)
    {
        bindLightFieldPass(context, mpLFValidateTransport);
        mpLFValidateTransport->execute(context, lfDispatch(mLFGroupCount));
    }
    {
        FALCOR_PROFILE(context, "LF merge initialized targets");
        mpLFInitializeTargets->execute(context, lfDispatch(mpLightField->targetCount()));
    }
    // Round-one sources retain immutable initial estimators (luminance or
    // owning-channel targets). RGB transport data is retained in either mode.
    // Current targets use their owning channel and normalized Falcor weights.
    std::swap(mpReservoirs, mpLFFresh);
    }
    probeLightFieldVariance(context, 0, 0, 0, mpLightField->targetCount());
    temporalLightField(context);
    reuseLightField(context, pColorBuffer);
    mResetTemporalReservoirs = false;
}

ShaderVar ReSTIRPathTracing::bindLightFieldTemporal(RenderContext* context, const ref<ComputePass>& pass, uint32_t base, uint32_t count)
{
    auto root = pass->getRootVar();
    if (useLFTemporalViewCache() && (pass == mpLFLookupHistory || (pass == mpLFCollectHistory && !mLFTemporalProfileSplit)))
        root["gLFTemporalViews"] = mpLFTemporalViews;
    mpScene->bindShaderData(root["gScene"]);
    mpScene->bindShaderDataForRaytracing(context, root["gScene"]);
    root["gPathTracer"] = mpPathTracerBlock;
    mpLightField->bindShaderData(root["gLF"]);
    setShaderData(root["gReSTIR"]);
    root["gParams"].setBlob(mPathTracerParams);
    root["gCentral"] = mpReservoirs;
    root["gHistory"] = mpPrevReservoirs;
    root["gOutput"] = mpLFInitialShifts;
    if (useLFCompactTemporal())
    {
        root["gDonors"] = mpLFTemporalDonors;
        root["gTemporalForward"] = mpLFTemporalForward;
        root["gTemporalReverse"] = mpLFTemporalReverse;
    }
    else
    {
        root["gScratch"] = mpLFReuseShifts;
        root["gData"] = mpLFCandidates;
        root["gQueue"]["counters"] = mpCounters;
        root["gQueue"]["retraceWorkItems"] = mpRetraceWorkItems;
    }
    root["gBatchBase"] = base; root["gBatchCount"] = count;
    root["gHistoryCap"] = std::max(1u, mOptions.maxHistoryLength);
    root["gTemporalCap"] = mpLightField->getOptions().temporalCandidates;
    root["gValidateTransport"] = mpLightField->getOptions().validateTransport;
    root["gTemporalSigma"] = float2(mpLightField->getOptions().temporalSpatialSigma, mpLightField->getOptions().temporalAngularSigma);
    if (mpLightField->getOptions().temporalLookup == "ReducedLattice" &&
        (pass == mpLFLookupHistory || (pass == mpLFCollectHistory && !mLFTemporalProfileSplit)))
        root["gLFTemporalLattice"].setBlob(mpLightField->getTemporalLattice());
    const auto& gather = mpLightField->getOptions().temporalGather;
    root["gGather"] = gather == "Nearest" ? 0u : gather == "Clamped" ? 1u : 2u;
    return root;
}

void ReSTIRPathTracing::temporalLightField(RenderContext* context)
{
    if (!mOptions.useTemporalResampling || mResetTemporalReservoirs ||
        (!useLFQuiltMotionVectors() && !mpLightField->temporalCameraCompatible())) return;
    prepareLFTemporalViews(context);
    FALCOR_PROFILE(context, "LF temporal reuse");
    bindLightFieldTemporal(context, mpLFCollectHistory, 0, 0);
    bindLightFieldTemporal(context, mpLFShiftHistory, 0, 0);
    bindLightFieldTemporal(context, mpLFGatherHistory, 0, 0);
    if (mLFTemporalProfileSplit)
    {
        bindLightFieldTemporal(context, mpLFLocalizeHistory, 0, 0);
        bindLightFieldTemporal(context, mpLFLookupHistory, 0, 0);
        bindLightFieldTemporal(context, mpLFShiftHistoryReverse, 0, 0);
    }
    for (uint32_t base = 0; base < mpLightField->targetCount(); base += mLFTemporalBatch)
    {
        uint32_t count = std::min(mLFTemporalBatch, mpLightField->targetCount() - base);
        if (!useLFCompactTemporal()) context->clearUAV(mpCounters->getUAV().get(), uint4(0));
        const auto dispatch = [&](const char* name, const ref<ComputePass>& pass, uint32_t threads) {
            const auto run = [&]() {
                auto root = pass->getRootVar();
                root["gBatchBase"] = base; root["gBatchCount"] = count;
                pass->execute(context, lfDispatch(threads));
                ++mLFTemporalDispatches;
            };
            if (mpLightField->getOptions().profileReuseStages) { FALCOR_PROFILE(context, name); run(); }
            else run();
        };
        if (mLFTemporalProfileSplit)
        {
            dispatch("LF temporal primary localization", mpLFLocalizeHistory, count);
            dispatch("LF temporal address lookup", mpLFLookupHistory, count);
        }
        dispatch(mLFTemporalProfileSplit ? "LF temporal load and queue" : "LF temporal collect history", mpLFCollectHistory, count);
        const uint32_t shiftThreads = useLFCompactTemporal() ? div_round_up(count, 64u) * 128u : count * 2u;
        dispatch(mLFTemporalProfileSplit ? "LF temporal forward shifts" : "LF temporal path shifts", mpLFShiftHistory, shiftThreads);
        if (mLFTemporalProfileSplit) dispatch("LF temporal reverse shifts", mpLFShiftHistoryReverse, count * 2);
        dispatch("LF temporal reservoir merge", mpLFGatherHistory, count);
        probeLightFieldVariance(context, 1, 1, base, count);
    }
    context->submit(false);
    std::swap(mpReservoirs, mpLFInitialShifts);
}

ShaderVar ReSTIRPathTracing::bindLightFieldReuse(RenderContext* context, const ref<ComputePass>& pass,
    uint32_t round, uint32_t base, uint32_t count)
{
    const auto& options = mpLightField->getOptions();
    // Repurposed disk sources are the fully initialized physical targets.
    // Full-sampling temporal reuse produces owning-channel or RGB estimators
    // for every target. The first spatial round must read that temporal bank
    // on both sides; fresh anchors would silently bypass T for its donors.
    // Other interlaced round-one modes retain their canonical anchor bank.
    const bool diskTargets = options.neighbors == "RandomScreenDisk" && options.repurposing;
    const bool fresh = round == 0 && mpLightField->interlaced() && !diskTargets &&
        !(!options.repurposing && mLFTemporalDispatches > 0);
    auto root = pass->getRootVar();
    mpScene->bindShaderData(root["gScene"]);
    mpScene->bindShaderDataForRaytracing(context, root["gScene"]);
    root["gPathTracer"] = mpPathTracerBlock;
    mpLightField->bindShaderData(root["gLF"]);
    setShaderData(root["gReSTIR"]);
    root["gParams"].setBlob(mPathTracerParams);
    root["gCentral"] = mpReservoirs;
    // With fusion the first grid pass reads raw donors and normalizes centers on demand.
    root["gSources"] = fresh && !options.fusePointInitialization ? mpLFFresh : mpReservoirs;
    root["gOutput"] = mpLFInitialShifts;
    root["gAnchors"] = mpLFAnchors;
    root["gCandidates"] = mpLFCandidates;
    if (mpLFAngularLookup)
    {
        if (pass == mpLFSelectNeighbors || pass == mpLFMatchAngular)
        {
            root["gAngularLookup"] = mpLFAngularLookup;
            if (mpLFAngularArgs) root["gAngularArgs"] = mpLFAngularArgs;
        }
        if (pass == mpLFMatchAngular || pass == mpLFShiftReuse) root["gAngularPeers"] = mpLFAngularPeers;
    }
    root["gForward"] = mpLFForwardResults;
    root["gQueue"]["counters"] = mpCounters;
    root["gQueue"]["retraceWorkItems"] = mpRetraceWorkItems;
    root["gBatchBase"] = base; root["gBatchCount"] = count; root["gRound"] = round;
    const uint32_t randomRound = round + 1 == options.rounds && options.epiDirectFinalSeedRound >= 0 ?
        uint32_t(options.epiDirectFinalSeedRound) : round;
    root["gRandomRound"] = randomRound;
    root["gHistoryCap"] = std::max(1u, mOptions.maxHistoryLength);
    root["gFreshSources"] = fresh;
    if (mLFProximityFork) { root["gRootIDs"] = mpLFRootIDs; root["gNextRootIDs"] = mpLFNextRootIDs; }
    root["gValidateTransport"] = options.validateTransport;
    root["gJointGuidance"] = mpLFJointGuidance;
    root["gCompatibilityHits"] = mpLFCompatibilityHits;
    if (options.nominalGuiding != "None")
    {
        root["gCGNSGuides"] = mpLFCGNSGuides;
        root["gCGNSCandidates"] = options.nominalGuidingCandidates;
        root["gCGNSSolidAngle"] = options.nominalGuidingSolidAngle;
        root["gCGNSNormalPower"] = options.nominalGuidingNormalPower;
    }
    root["gGeometryGate"] = mpLFGeometryGate;
    root["gJointPool"] = mpLFJointPool;
    root["gWeightedNeighbors"] = mpLFWeightedNeighbors;
    if (mpLFNeighborDiagnostic)
    {
        root["gNeighborDiagnostic"] = mpLFNeighborDiagnostic;
        root["gNeighborPoolDiagnostic"] = mpLFNeighborPoolDiagnostic;
        root["gNeighborDiagnosticStride"] = mLFNeighborDiagnosticStride;
        root["gNeighborDiagnosticCount"] = mLFNeighborDiagnosticCount;
    }
    root["gDisk"]["offsets"] = mpLFDiskOffsets;
    root["gDisk"]["count"] = mLFDiskOffsetCount;
    root["gDisk"]["dimensions"] = mFrameDim;
    if (pass == mpLFGridSelect || pass == mpLFGridShift || pass == mpLFGridGather)
    {
        root["gGridIDs"] = mpLFGridIDs;
        root["gGridPatterns"] = mpLFGridPatterns;
        root["gGridDim"] = mLFGridDim;
        root["gGridRadius"] = uint2(options.sameViewRectRadiusN, options.sameViewRectRadiusY);
        root["gGridShared"] = options.sameViewPairing == "Shared";
    }
    else if (mpLFSameViewRectPatterns)
    {
        auto rect = root["gSameViewRect"];
        rect["targetPatterns"] = mpLFSameViewRectPatterns;
        rect["patternRanges"] = mpLFSameViewRectRanges;
        rect["packedOffsets"] = mpLFSameViewRectOffsets;
        rect["radiusN"] = options.sameViewRectRadiusN;
        rect["radiusY"] = options.sameViewRectRadiusY;
    }
    if (options.neighbors == "QuiltEPIDisk")
    {
        root["gQuiltDisk"]["offsets"] = mpNeighborOffsets;
        root["gQuiltDisk"]["offsetCount"] = mpNeighborOffsets->getWidth();
        root["gQuiltDisk"]["radius"] = options.spatialRadius;
        root["gQuiltDisk"]["viewCount"] = options.quiltViewCount;
        root["gQuiltDisk"]["pureEPI"] = options.quiltPureEPI;
        root["gQuiltDisk"]["angularViewCount"] = options.quiltAngularViewCount;
    }
    if (options.randomDiskSampling == "SingleView")
    {
        root["gDisk"]["singleViewOffsets"] = mpNeighborOffsets;
        root["gDisk"]["singleViewOffsetCount"] = mpNeighborOffsets->getWidth();
        root["gDisk"]["singleViewRadius"] = options.spatialRadius;
    }
    if (options.randomDiskGuiding == "PositionNormal")
    {
        root["gDisk"]["compatibilityHits"] = mpLFCompatibilityHits;
        root["gDisk"]["candidateCount"] = options.randomDiskCandidates;
        root["gDisk"]["earlyStop"] = options.randomDiskEarlyStop;
        root["gDisk"]["normalPower"] = options.ssatCompatibilityNormalPower;
        root["gDiskSolidAngle"] = options.ssatCompatibilitySolidAngle;
    }
    root["gAllowJointGuidanceReuse"] = mLFJointCacheValid;
    root["gJointVariants"] = mLFJointVariants;
    root["gJointBuildCounters"] = mpLFJointBuildCounters;
    root["gJointVariant"] = round > 0 && mLFJointVariants > 1 ? 1u : 0u;
    root["gUseJointCache"] = options.jointNeighborSelection == "RankedPool" && options.neighbors == "JointSpatioAngular" && options.cacheJointNeighbors;
    auto neighbors = root["gNeighbors"];
    mpLightField->bindShaderData(neighbors["lf"]);
    neighbors["groups"] = mpLFGroups;
    neighbors["groupViews"] = mpLFSingletonViews;
    neighbors["targetGroups"] = mpLFTargetGroups;
    neighbors["offsets"] = mpLFGroupOffsets;
    neighbors["indices"] = mpLFGroupIndices;
    neighbors["cachedGuidance"] = mpLFJointGuidance;
    neighbors["compatibilityHits"] = mpLFCompatibilityHits;
    neighbors["useCachedCoordinates"] = mpLFJointGuidance != nullptr && pass != mpLFBuildJointGuidance;
    neighbors["cells"] = mLFIndexCells;
    neighbors["anchorWeights"] = options.anchorWeights;
    const uint32_t mode = options.neighbors == "None" ? 0 : options.neighbors == "SpatialOnly" ? 1 :
        options.neighbors == "AngularOnly" ? 2 : options.neighbors == "CombinedSpatioAngular" ? 3 :
        options.neighbors == "RandomScreenDisk" ? 5 : options.neighbors == "QuiltEPIDisk" ? 6 : 4;
    neighbors["mode"] = mode;
    neighbors["spatialCount"] = options.spatialNeighbors;
    neighbors["angularCount"] = options.angularNeighbors;
    neighbors["spatialRadius"] = options.spatialRadius;
    neighbors["angularRadius"] = options.angularRadius;
    neighbors["epiGuided"] = options.epiGuided;
    neighbors["angularRefill"] = options.angularRefill;
    if (options.jointPoolBuilder == "EPIDirect")
    {
        neighbors["epiPrimaryGuide"] = mpLFEPIPrimaryGuide;
        neighbors["useEPIPrimaryGuide"] = mpLightField->useEPIPrimaryHit();
        neighbors["selectionRound"] = randomRound;
        auto direct = neighbors["epiDirect"];
        direct["neighborCount"] = round + 1 == options.rounds && options.epiDirectFinalNeighbors > 0 ?
            options.epiDirectFinalNeighbors : options.epiNeighbors;
        direct["rowRadius"] = options.epiRowRadius;
        direct["viewRadius"] = options.epiDirectViewRadius;
        direct["residualRadius"] = options.epiDirectResidualRadius;
        if (options.epiDirectNominal)
        {
            direct["nominal"]["rowOffsets"] = mpLFEPIOffsets;
            direct["nominal"]["packedAddresses"] = mpLFEPIStripes;
            direct["nominal"]["packedViews"] = mpLFEPINominalViews;
            if (options.epiDirectRepresentativeCells || options.epiDirectProjectedCells)
            {
                auto nominal = direct["nominal"];
                nominal["cellRepresentatives"] = mpLFEPICellRepresentatives;
                if (options.epiDirectProjectedCells)
                {
                    const float inverseSide = 1.f / float(mLFEPICellSize);
                    nominal["cellInverseSide"] = inverseSide;
                    nominal["cellInverseWidth"] = inverseSide / 3.f;
                }
                else
                {
                    nominal["cellRowPrefixes"] = mpLFEPICellRowPrefixes;
                    nominal["cellWords"] = mLFEPICellWords;
                }
                nominal["cellSize"] = mLFEPICellSize; nominal["cellColumns"] = mLFEPICellColumns;
                nominal["cellRows"] = mLFEPICellRows;
            }
            else if (options.epiDirectNominalRankTiles) direct["nominal"]["rankTiles"] = mpLFEPINominalRankTiles;
            if (options.epiDirectNominalRowMaskTile) direct["nominal"]["rowMasks"] = mpLFEPINominalRowMasks;
        }
        direct["maxTries"] = options.epiDirectMaxTries;
        direct["stratifiedTries"] = options.epiDirectStratifiedTries;
        direct["stripeGuard"] = mLFEPIInverse.stripeGuard;
        direct["inversePitch"].setBlob(mLFEPIInverse.inversePitch);
        direct["periodRowWords"] = mpLFEPIOccupiedRows;
        direct["periodMasks"] = mpLFEPIOccupiedMasks;
    }
    if (options.jointPoolBuilder == "EPI")
    {
        auto epi = neighbors["epi"];
        neighbors["epiPrimaryGuide"] = mpLFEPIPrimaryGuide;
        neighbors["useEPIPrimaryGuide"] = mpLightField->useEPIPrimaryHit();
        epi["rowOffsets"] = mpLFEPIOffsets;
        epi["stripes"] = mpLFEPIStripes;
        epi["periodRowWords"] = mpLFEPIOccupiedRows;
        epi["periodMasks"] = mpLFEPIOccupiedMasks;
        epi["arithmeticLookup"] = options.epiLookup == "Arithmetic";
        epi["stripeGuard"] = mLFEPIInverse.stripeGuard;
        epi["periodSteps"] = mLFEPIInverse.periodSteps;
        epi["inversePitch"].setBlob(mLFEPIInverse.inversePitch);
        epi["neighborCount"] = options.epiNeighbors;
        epi["viewBudget"] = options.epiSourceViewBudget;
        epi["rowRadius"] = options.epiRowRadius;
        epi["sigmaX"] = options.epiSigmaX;
        epi["sigmaY"] = options.epiSigmaY;
        epi["distanceCutoff"] = options.epiDistanceCutoff;
        epi["uniformScore"] = options.epiScoreMode == "Uniform";
        if (options.epiCompatibilityAlpha > 0.f)
        {
            neighbors["epiCompatibilityAlpha"] = options.epiCompatibilityAlpha;
            neighbors["epiCompatibilitySolidAngle"] = options.epiCompatibilitySolidAngle;
            neighbors["epiCompatibilityNormalPower"] = options.epiCompatibilityNormalPower;
        }
    }
    neighbors["freshSources"] = fresh;
    neighbors["selectionSeed"] = mPathTracerParams.seed + 0x9e3779b9u * round;
    neighbors["ssatGatherRadius"] = options.ssatGatherRadius;
    neighbors["ssatSpatialSigma"] = options.ssatSpatialSigma;
    neighbors["ssatAngularSigma"] = options.ssatAngularSigma;
    neighbors["compatibilitySolidAngle"] = options.ssatCompatibilitySolidAngle;
    neighbors["compatibilityNormalPower"] = options.ssatCompatibilityNormalPower;
    return root;
}

Properties ReSTIRPathTracing::profileLightFieldEnvelope()
{
    FALCOR_CHECK(mpLightField && mpLFPreselectWeighted && mpLFJointGuidance && mpLFWeightedNeighbors &&
        mpLightField->getOptions().ssatSampler == "Envelope" && mpLightField->getOptions().rounds == 1,
        "Envelope profiling requires a completed single-round LF Envelope frame");
    auto context = mpDevice->getRenderContext();
    ProgramDesc desc;
    mpScene->getShaderModules(desc.shaderModules);
    TypeConformanceList conformances;
    mpScene->getTypeConformances(conformances);
    desc.addTypeConformances(conformances);
    desc.setCompilerFlags(SlangCompilerFlags::FloatingPointModePrecise);
    auto defines = mpLFPreselectWeighted->getProgram()->getDefines();
    defines.add("LF_MEASURE_REUSE_SUCCESS", "0");
    ref<ComputePass> setup, sample, combined, validate;
    const std::string file = "ReSTIRPathTracing/LFEnvelopeProfile.cs.slang";
    createComputePass(setup, file, defines, desc, "setupEnvelopeProfile");
    createComputePass(sample, file, defines, desc, "drawEnvelopeProfile");
    createComputePass(combined, file, defines, desc, "combinedEnvelopeProfile");
    createComputePass(validate, file, defines, desc, "validateEnvelopeProfile");
    constexpr uint32_t capacity = 65536;
    auto state = mpDevice->createStructuredBuffer(setup->getRootVar()["gStateOutput"], capacity);
    auto selected = mpDevice->createStructuredBuffer(sizeof(uint32_t), capacity * mLFReuseSlots);
    auto statistics = mpDevice->createStructuredBuffer(sizeof(uint4), capacity);
    auto validation = mpDevice->createBuffer(16, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    const auto& options = mpLightField->getOptions();
    for (auto pass : {setup, sample, combined, validate})
    {
        auto root = pass->getRootVar();
        auto n = root["gNeighbors"];
        mpLightField->bindShaderData(n["lf"]);
        n["cachedGuidance"] = mpLFJointGuidance;
        n["useCachedCoordinates"] = true;
        n["selectionSeed"] = mPathTracerParams.seed;
        n["ssatGatherRadius"] = 1u;
        n["ssatSpatialSigma"] = options.ssatSpatialSigma;
        n["ssatAngularSigma"] = options.ssatAngularSigma;
        if (pass == setup) root["gStateOutput"] = state;
        if (pass == sample) root["gStateInput"] = state;
        root["gSelected"] = selected;
        root["gStatistics"] = statistics;
        root["gExpected"] = mpLFWeightedNeighbors;
        root["gValidation"] = validation;
    }
    const auto bindBatch = [&](uint32_t base, uint32_t count) {
        for (auto pass : {setup, sample, combined, validate})
        {
            auto root = pass->getRootVar();
            root["gBatchBase"] = base; root["gBatchCount"] = count;
        }
    };
    const uint32_t targets = mpLightField->targetCount();
    bindBatch(0, std::min(capacity, targets));
    // Force compilation/resource initialization before timestamps.
    setup->execute(context, lfDispatch(std::min(capacity, targets)));
    sample->execute(context, lfDispatch(std::min(capacity, targets)));
    combined->execute(context, lfDispatch(std::min(capacity, targets)));
    context->submit(true);
    context->clearUAV(validation->getUAV().get(), uint4(0));
    auto setupTimer = GpuTimer::create(mpDevice), sampleTimer = GpuTimer::create(mpDevice), combinedTimer = GpuTimer::create(mpDevice);
    Properties result;
    result["batchTargets"] = capacity;
    result["stateStrideBytes"] = uint32_t(state->getStructSize());
    result["scratchBytes"] = uint64_t(state->getSize() + selected->getSize() + statistics->getSize() + validation->getSize());
    for (uint32_t repeat = 0; repeat < 3; ++repeat)
    {
        double setupMs = 0., sampleMs = 0., combinedMs = 0.;
        for (uint32_t base = 0; base < targets; base += capacity)
        {
            uint32_t count = std::min(capacity, targets - base);
            bindBatch(base, count);
            setupTimer->begin(); setup->execute(context, lfDispatch(count)); setupTimer->end(); setupTimer->resolve();
            sampleTimer->begin(); sample->execute(context, lfDispatch(count)); sampleTimer->end(); sampleTimer->resolve();
            validate->execute(context, lfDispatch(count));
            combinedTimer->begin(); combined->execute(context, lfDispatch(count)); combinedTimer->end(); combinedTimer->resolve();
            validate->execute(context, lfDispatch(count));
            // Diagnostic-only readback. These CPU waits are outside GPU timing.
            context->submit(true);
            setupMs += setupTimer->getElapsedTime(); sampleMs += sampleTimer->getElapsedTime(); combinedMs += combinedTimer->getElapsedTime();
        }
        result["setupMs" + std::to_string(repeat)] = setupMs;
        result["sampleMs" + std::to_string(repeat)] = sampleMs;
        result["combinedMs" + std::to_string(repeat)] = combinedMs;
    }
    uint32_t errors[4]; validation->getBlob(errors, 0, sizeof(errors));
    result["selectedIDMismatches"] = errors[0]; result["boundViolations"] = errors[1];
    result["includesStateStoreLoad"] = true;
    result["fixedProposal"] = options.ssatEnvelopeFixedProposal;
    FALCOR_CHECK(errors[0] == 0 && errors[1] == 0, "Envelope split diagnostic differs from rendering");
    return result;
}

void ReSTIRPathTracing::prepareLightFieldJointCache(RenderContext* context)
{
    mLFJointCacheBuildsThisFrame = 0;
    if (!mpLFJointGuidance) return;
    const auto& camera = mpLightField->getCameraSnapshot();
    const bool sameCamera = all(camera.origin == mLFJointCamera.origin) && all(camera.u == mLFJointCamera.u) &&
        all(camera.v == mLFJointCamera.v) && all(camera.w == mLFJointCamera.w);
    // Nominal-hit geometry may change with scene animation even for a static camera.
    if (mLFJointCacheValid && sameCamera && !mpLFCompatibilityHits && !mpLFCGNSGuides) return;
    FALCOR_PROFILE(context, "LF joint cache build");
    context->clearUAV(mpLFJointBuildCounters->getUAV().get(), uint4(0));
    {
        FALCOR_PROFILE(context, "LF joint guidance");
        bindLightFieldReuse(context, mpLFBuildJointGuidance, 0, 0, mpLightField->targetCount());
        mpLFBuildJointGuidance->execute(context, lfDispatch(mpLightField->targetCount()));
    }
    if (mpLFJointPool)
    {
        FALCOR_PROFILE(context, "LF joint candidate search");
        for (uint32_t variant = 0; variant < mLFJointVariants; ++variant)
            for (uint32_t base = 0; base < mpLightField->targetCount(); base += kLFBatchSize)
            {
                const uint32_t count = std::min(kLFBatchSize, mpLightField->targetCount() - base);
                bindLightFieldReuse(context, mpLFBuildJointPool, variant, base, count);
                mpLFBuildJointPool->execute(context, lfDispatch(count));
                // Submit bounded cold-build commands without a CPU wait.
                context->submit(false);
            }
    }
    mLFJointCamera = camera;
    mLFJointCacheValid = true;
    ++mLFJointCacheBuilds;
    mLFJointCacheBuildsThisFrame = 1;
}

void ReSTIRPathTracing::reuseLightField(RenderContext* context, const ref<Texture>& pColorBuffer)
{
    const auto& options = mpLightField->getOptions();
    if (mLFReuseSlots == 0) return;
    const bool fused = options.reuseSchedule == "Fused";
    FALCOR_PROFILE(context, "LF spatial angular reuse");
    if (mpLFWeightedNeighbors)
    {
        if (options.ssatSampler == "Envelope" && options.measureReuseSuccess)
            context->clearUAV(mpLFJointBuildCounters->getUAV().get(), uint4(0));
        FALCOR_PROFILE(context, "LF weighted neighbor preselection");
        for (uint32_t base = 0; base < getLightFieldReuseTargetCount(); base += kLFBatchSize)
        {
            const uint32_t count = std::min(kLFBatchSize, getLightFieldReuseTargetCount() - base);
            bindLightFieldReuse(context, mpLFPreselectWeighted, 0, base, count);
            mpLFPreselectWeighted->execute(context, lfDispatch(count));
            ++mLFReuseDispatches;
            context->submit(false);
        }
    }
    for (uint32_t round = 0; round < options.rounds; ++round)
    {
        // Diagnostic-only round scope; headline frame timing leaves this disabled.
        std::unique_ptr<ScopedProfilerEvent> roundProfile;
        if (options.profileReuseStages)
            roundProfile = std::make_unique<ScopedProfilerEvent>(context, "LF reuse round " + std::to_string(round + 1u));
        if (round + 1 == options.rounds) forkLightFieldFinalRound(context, round);
        const bool specializedFinal = round + 1 == options.rounds && mpLFFinalSelectNeighbors != nullptr;
        const bool scopedStochastic = round + 1 == options.stochasticReverseRound;
        const bool grid = mpLFGridIDs && (options.neighbors == "RandomScreenDisk" || round < options.epiDirectSpatialRounds);
        const auto& selectPass = grid ? mpLFGridSelect : scopedStochastic ? mpLFStochasticSelectNeighbors : (specializedFinal ? mpLFFinalSelectNeighbors : mpLFSelectNeighbors);
        const auto& shiftPass = grid ? mpLFGridShift : scopedStochastic ? mpLFStochasticShiftReuse : (specializedFinal ? mpLFFinalShiftReuse : mpLFShiftReuse);
        const auto& gatherPass = grid ? mpLFGridGather : scopedStochastic ? mpLFStochasticGatherReuse : (specializedFinal ? mpLFFinalGatherReuse : mpLFGatherReuse);
        const uint32_t slots = specializedFinal ? mLFReuseSlots : mLFPrefixSlots;
        const uint32_t batchSize = grid ? mLFGridDim.x * mLFGridDim.y : (specializedFinal ? mLFReuseBatch : mLFPrefixBatch);
        const uint32_t targets = grid ? batchSize * mpLightField->getParams().viewCount : getLightFieldReuseTargetCount();
        const bool stochastic = options.stochasticReverseSamples != 0 && (options.stochasticReverseRound == 0 || scopedStochastic);
        const uint32_t reverseSlots = grid && options.sameViewPairing == "Shared" ? 0u :
            (stochastic ? std::min(slots, options.stochasticReverseSamples) : slots);
        // Immutable bindings are shared by all batches in this round. Only
        // batch offsets change; Falcor inserts the GPU resource barriers.
        bindLightFieldReuse(context, selectPass, round, 0, 0);
        const bool matchAngular = !grid && mpLFMatchAngular != nullptr;
        if (matchAngular) bindLightFieldReuse(context, mpLFMatchAngular, round, 0, 0);
        bindLightFieldReuse(context, shiftPass, round, 0, 0);
        bindLightFieldReuse(context, gatherPass, round, 0, 0);
        if (useLFDecoupledShading())
        {
            auto gather = gatherPass->getRootVar();
            if (useLFInterlacedRGBReuse()) gather["gConditionalColor"] = mpLFConditionalColor;
            else
            {
                FALCOR_CHECK(pColorBuffer, "Quilt decoupled shading requires a color output");
                gather["gDecoupledColor"] = pColorBuffer;
            }
            gather["gShadeFinalRound"] = round + 1 == options.rounds;
        }
        for (uint32_t base = 0; base < targets; base += batchSize)
        {
            uint32_t count = std::min(batchSize, targets - base);
            if (!lfDirectReuse(*mpLightField)) context->clearUAV(mpCounters->getUAV().get(), uint4(0));
            const bool indirect = matchAngular && mpLFAngularArgs != nullptr;
            const auto dispatch = [&](const char* name, const ref<ComputePass>& pass, uint32_t threads, bool useArgs = false)
            {
                const auto run = [&]() {
                    auto root = pass->getRootVar();
                    root["gBatchBase"] = base; root["gBatchCount"] = count;
                    if (useArgs) pass->executeIndirect(context, mpLFAngularArgs.get());
                    else pass->execute(context, lfDispatch(threads));
                    ++mLFReuseDispatches;
                };
                if (options.profileReuseStages) { FALCOR_PROFILE(context, name); run(); }
                else run();
            };
            dispatch("LF neighbor selection", selectPass, count);
            if (matchAngular)
                dispatch(options.angularPairing == "CoordinatedPrecomputed" ? "LF angular match" : "LF angular match and pack",
                    mpLFMatchAngular, count);
            if (!grid && lfSplitAngularProfile(options))
            {
                // Split only the profiling run. The benchmark's ordinary dispatch is unchanged.
                FALCOR_PROFILE(context, "LF path shifts");
                shiftPass->getRootVar()["gProfileReverse"] = false;
                dispatch("LF forward shifts", shiftPass, count * slots);
                shiftPass->getRootVar()["gProfileReverse"] = true;
                dispatch("LF reverse shifts", shiftPass, count * reverseSlots, indirect);
            }
            else dispatch(fused ? "LF reverse shifts" : "LF path shifts", shiftPass, count * (fused ? slots : slots + reverseSlots), indirect);
            dispatch(fused ? "LF fused shifts gather" : "LF reservoir gather", gatherPass, count);
            probeLightFieldVariance(context, 2, round + 1 == options.rounds ? 4 : 2 + round, base, count, slots);
        }
        // Queue the next round while the GPU finishes this one. Scratch reuse
        // and immutable source/output banks remain ordered on the GPU queue.
        context->submit(false);
        if (!options.colorOnlyFinalGather || round + 1u != options.rounds)
            std::swap(mpReservoirs, mpLFInitialShifts);
        if (mLFProximityFork) std::swap(mpLFRootIDs, mpLFNextRootIDs);
    }
}

void ReSTIRPathTracing::forkLightFieldFinalRound(RenderContext* context, uint32_t round)
{
    if (!mLFFinalForkCapture || !mpLFFinalFork) return;
    const uint32_t targets = mpLightField->targetCount();
    const uint32_t variants = mLFProximityFork ? 6u : 5u, slots = mLFProximityFork ? 6u : 12u;
    const uint32_t batchSize = (kLFReusePairCapacity / slots / 64u) * 64u;
    const uint32_t batches = div_round_up(targets, batchSize);
    if (mLFFinalForkTimers.size() != variants * batches)
    {
        mLFFinalForkTimers.resize(variants * batches);
        for (auto& timer : mLFFinalForkTimers) timer = GpuTimer::create(mpDevice);
    }
    context->clearUAV(mpLFFinalForkStatus->getUAV().get(), uint4(0));
    // Rotate execution order between seeds; neither alternate bank is swapped into history.
    for (uint32_t order = 0; order < variants; ++order)
    {
        const uint32_t variant = (order + mPathTracerParams.seed % variants) % variants;
        const uint32_t requested = mLFProximityFork ? (variant < 3 ? 3u : 6u) :
            variant == 0 ? 3u : (variant == 1 || variant == 3 ? 6u : 12u);
        for (const auto& pass : {mpLFFinalForkSelect, mpLFFinalForkShift, mpLFFinalForkGather})
        {
            auto root = bindLightFieldReuse(context, pass, round, 0, 0);
            auto direct = root["gNeighbors"]["epiDirect"];
            direct["neighborCount"] = requested;
            direct["viewRadius"] = mLFProximityFork ? 4.f : variant >= 3 ? 66.f : mpLightField->getOptions().epiDirectViewRadius;
            direct["rowRadius"] = mLFProximityFork ? 1u : variant >= 3 ? 3u : mpLightField->getOptions().epiRowRadius;
            direct["residualRadius"] = mLFProximityFork ? float(2u << (variant % 3)) :
                variant >= 3 ? 1.f : mpLightField->getOptions().epiDirectResidualRadius;
            if (mLFProximityFork)
            { root["gProximityStatus"] = mpLFFinalForkStatus; root["gProximityVariant"] = variant; }
        }
        auto gather = mpLFFinalForkGather->getRootVar();
        gather["gConditionalColor"] = mpLFConditionalColor;
        gather["gShadeFinalRound"] = true;
        auto probe = mpLFFinalForkProbe->getRootVar();
        probe["gCentral"] = mpReservoirs; probe["gSources"] = mpReservoirs;
        probe["gCandidates"] = mpLFCandidates; probe["gForward"] = mpLFForwardResults;
        probe["gFinalColor"] = mpLFConditionalColor;
        probe["gProbe"] = mpLFFinalFork; probe["gSamples"] = mpLFFinalForkSamples;
        probe["gStatus"] = mpLFFinalForkStatus;
        probe["gTargetCount"] = targets; probe["gVariant"] = variant;
        probe["gSampleCount"] = div_round_up(targets / 3, 450u) * 3;
        if (mLFProximityFork)
        {
            probe["gRootIDs"] = mpLFRootIDs; probe["gHits"] = mpLFCompatibilityHits;
            probe["gGuide"] = mpLFEPIPrimaryGuide; probe["gRequested"] = requested;
        }
        for (uint32_t base = 0, batch = 0; base < targets; base += batchSize, ++batch)
        {
            uint32_t count = std::min(batchSize, targets - base);
            for (const auto& pass : {mpLFFinalForkSelect, mpLFFinalForkShift, mpLFFinalForkGather})
            {
                auto root = pass->getRootVar(); root["gBatchBase"] = base; root["gBatchCount"] = count;
            }
            auto timer = mLFFinalForkTimers[variant * batches + batch];
            timer->begin();
            mpLFFinalForkSelect->execute(context, lfDispatch(count));
            mpLFFinalForkShift->execute(context, lfDispatch(count * slots * 2));
            mpLFFinalForkGather->execute(context, lfDispatch(count));
            timer->end(); timer->resolve();
            probe["gBatchBase"] = base; probe["gBatchCount"] = count;
            mpLFFinalForkProbe->execute(context, lfDispatch(count));
        }
        context->submit(false);
    }
}

Properties ReSTIRPathTracing::writeLightFieldFinalFork(const std::string& path) const
{
    FALCOR_CHECK(mpLFFinalFork && mLFFinalForkCapture, "Enable final-A fork capture before rendering");
    const auto write = [&](const ref<Buffer>& buffer, const std::string& suffix)
    {
        std::vector<uint8_t> bytes(buffer->getSize());
        buffer->getBlob(bytes.data(), 0, bytes.size());
        std::ofstream stream(path + suffix, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        FALCOR_CHECK(stream.good(), "Cannot write final-A fork: {}", path + suffix);
    };
    write(mpLFFinalFork, ""); write(mpLFFinalForkSamples, ".samples.f32");
    if (mLFProximityFork)
    {
        uint32_t status[24]; mpLFFinalForkStatus->getBlob(status, 0, sizeof(status));
        // One authoritative nominal camera byte per physical address; shared by all seeds.
        const auto mapPath = std::filesystem::path(path).parent_path() / "nominal-views.u8";
        if (!std::filesystem::exists(mapPath))
        {
            std::vector<uint8_t> bytes(mpLFEPINominalViews->getSize());
            mpLFEPINominalViews->getBlob(bytes.data(), 0, bytes.size());
            std::ofstream stream(mapPath, std::ios::binary);
            stream.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
            FALCOR_CHECK(stream.good(), "Cannot write nominal camera map");
        }
        Properties result;
        result["mode"] = "nominal-proximity";
        result["targetCount"] = mpLightField->targetCount();
        result["sampleCount"] = mpLFFinalFork->getElementCount() / (6 * 4);
        result["nominalMap"] = mapPath.string();
        result["variants"] = "K3-R2,K3-R4,K3-R8,K6-R2,K6-R4,K6-R8";
        result["oracleEnabled"] = getEnvironmentVariable("LF_PROXIMITY_ORACLE").value_or("0") == "1";
        result["layout"] = "float4[6][sample][4]: (amplitude, reflected channel, count, population), (target pos, target ID bits), (target normal, shear px/view), saved EPI guide";
        result["sampleLayout"] = "float4[6][sample][7][3]: (weight, channel ratio, root ID bits, source ID bits), (source pos, J), (source normal, shifted h); canonical slot=6";
        for (uint32_t v=0; v<6; ++v)
        {
            result["probeMismatches"+std::to_string(v)] = status[4*v];
            result["supportMismatches"+std::to_string(v)] = status[4*v+1];
            result["selectionErrors"+std::to_string(v)] = status[4*v+2];
            result["invalidRoots"+std::to_string(v)] = status[4*v+3];
        }
        return result;
    }
    write(mpLFConditionalColor, ".conditional.f32");
    uint32_t status[20]; mpLFFinalForkStatus->getBlob(status, 0, sizeof(status));
    Properties result;
    result["targetCount"] = mpLightField->targetCount();
    result["sampleCount"] = mpLFFinalForkSamples->getElementCount() / (5 * 13);
    result["variants"] = "band3,band6,band12,wide6,wide12";
    result["layout"] = "float4 [variant][target]: amplitude, conditional channel, available neighbors, weight concentration equivalent count";
    result["sampleLayout"] = "float4 [variant][sample][13 slots, canonical at 12]: weight, channel ratio, init-seed bits, source-ID bits; one hashed pixel per 450-pixel block, all RGB channels";
    for (uint32_t variant = 0; variant < 5; ++variant)
    {
        result["probeMismatches" + std::to_string(variant)] = status[variant * 4];
        double ms = 0.;
        uint32_t batches = uint32_t(mLFFinalForkTimers.size()) / 5;
        for (uint32_t i = 0; i < batches; ++i) ms += mLFFinalForkTimers[variant * batches + i]->getElapsedTime();
        result["gpuMs" + std::to_string(variant)] = ms;
    }
    return result;
}

void ReSTIRPathTracing::probeLightFieldVariance(RenderContext* context, uint32_t mode, uint32_t stage, uint32_t base, uint32_t count, uint32_t slots)
{
    if (!mLFVarianceCapture || !mpLFVarianceProbe) return;
    auto root = mpLFVarianceProbe->getRootVar();
    root["gCentral"] = mpReservoirs;
    // Match bindLightFieldReuse()'s immutable source bank in this supported full-sampling mode.
    root["gSources"] = stage == 2 && mLFTemporalDispatches == 0 ? mpLFFresh : mpReservoirs;
    root["gScratch"] = mpLFReuseShifts;
    root["gCandidates"] = mpLFCandidates;
    root["gForward"] = mpLFForwardResults;
    root["gProbe"] = mpLFVariance;
    root["gTargetCount"] = mpLightField->targetCount();
    root["gBatchBase"] = base; root["gBatchCount"] = count;
    root["gStage"] = stage; root["gMode"] = mode; root["gSlots"] = slots ? slots : mLFReuseSlots;
    mpLFVarianceProbe->execute(context, lfDispatch(count));
}

Properties ReSTIRPathTracing::writeLightFieldVariance(const std::string& path) const
{
    FALCOR_CHECK(mpLFVariance && mLFVarianceCapture, "Enable variance capture before rendering this frame");
    const uint32_t count = mpLightField->targetCount();
    std::vector<float2> stage(count);
    std::ofstream data(path, std::ios::binary);
    for (uint32_t i = 0; i < 5; ++i)
    {
        mpLFVariance->getBlob(stage.data(), size_t(i) * count * sizeof(float2), size_t(count) * sizeof(float2));
        data.write(reinterpret_cast<const char*>(stage.data()), std::streamsize(count * sizeof(float2)));
    }
    FALCOR_CHECK(data.good(), "Cannot write LF variance ladder");
    std::vector<float> finalColor(count);
    mpLFConditionalColor->getBlob(finalColor.data(), 0, size_t(count) * sizeof(float));
    std::ofstream finalData(path + ".conditional.f32", std::ios::binary);
    finalData.write(reinterpret_cast<const char*>(finalColor.data()), std::streamsize(count * sizeof(float)));
    FALCOR_CHECK(finalData.good(), "Cannot write LF conditional verification output");
    Properties result;
    result["targetCount"] = count;
    result["layout"] = "float32 [5 stages: fresh,T,S1,S2,A][physical target][amplitude,conditional channel]";
    result["path"] = path;
    return result;
}

Properties ReSTIRPathTracing::writeLightFieldMotionVectors(const std::string& path) const
{
    FALCOR_CHECK(mpLFQuiltMotionVectors, "Render a Point quilt frame with temporal reuse before capturing motion vectors");
    const auto bytes = mpDevice->getRenderContext()->readTextureSubresource(mpLFQuiltMotionVectors.get(), 0);
    std::ofstream stream(path, std::ios::binary);
    FALCOR_CHECK(stream.is_open(), "Cannot open quilt motion output: {}", path);
    stream.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    FALCOR_CHECK(stream.good(), "Cannot write quilt motion output: {}", path);
    Properties result;
    result["path"] = path;
    result["width"] = mpLFQuiltMotionVectors->getWidth();
    result["height"] = mpLFQuiltMotionVectors->getHeight();
    result["bytes"] = uint64_t(bytes.size());
    result["layout"] = "float32 little-endian [atlasY][atlasX][xy]; current-to-previous view-local UV, y down; NaN=invalid";
    return result;
}

Properties ReSTIRPathTracing::readLightFieldNeighborSelections(std::vector<uint32_t>& selected) const
{
    FALCOR_CHECK(mpLightField && mpLFNeighborDiagnostic && mLFNeighborDiagnosticStride > 0 &&
        mLFNeighborDiagnosticCount > 0, "LF neighbor diagnostic capture is not enabled");
    const size_t elements = size_t(mLFNeighborDiagnosticCount) * mLFReuseSlots * mpLightField->getOptions().rounds;
    selected.resize(elements);
    mpLFNeighborDiagnostic->getBlob(selected.data(), 0, elements * sizeof(uint32_t));
    Properties result;
    result["sampleStride"] = mLFNeighborDiagnosticStride;
    result["sampleCount"] = mLFNeighborDiagnosticCount;
    result["rounds"] = mpLightField->getOptions().rounds;
    result["slots"] = mLFReuseSlots;
    return result;
}

Properties ReSTIRPathTracing::writeLightFieldNeighborSelections(const std::string& path) const
{
    if (mpLFSelectedNeighbors)
    {
        std::vector<uint32_t> selected(mpLFSelectedNeighbors->getElementCount());
        mpLFSelectedNeighbors->getBlob(selected.data(), 0, selected.size() * sizeof(uint32_t));
        std::ofstream stream(path, std::ios::binary);
        FALCOR_CHECK(stream.is_open(), "Cannot open full neighbor capture: {}", path);
        stream.write(reinterpret_cast<const char*>(selected.data()), std::streamsize(selected.size() * sizeof(uint32_t)));
        FALCOR_CHECK(stream.good(), "Cannot write full neighbor capture: {}", path);
        Properties result;
        result["targetCount"] = mpLightField->targetCount();
        result["rounds"] = mpLightField->getOptions().rounds;
        result["slots"] = mLFReuseSlots;
        result["layout"] = "uint32 [1+rounds*slots][target]: temporal plane, then round-major spatial/angular slot planes; invalid=0xffffffff";
        return result;
    }
    FALCOR_CHECK(mpLightField && mpLFNeighborDiagnostic && mLFNeighborDiagnosticStride > 0 &&
        mLFNeighborDiagnosticCount > 0, "LF neighbor diagnostic capture is not enabled");
    const size_t elements = size_t(mLFNeighborDiagnosticCount) * mLFReuseSlots * mpLightField->getOptions().rounds;
    std::vector<uint32_t> selected(elements);
    mpLFNeighborDiagnostic->getBlob(selected.data(), 0, elements * sizeof(uint32_t));
    std::ofstream stream(path, std::ios::binary);
    FALCOR_CHECK(stream.is_open(), "Cannot open LF neighbor diagnostic output: {}", path);
    stream.write(reinterpret_cast<const char*>(selected.data()), std::streamsize(elements * sizeof(uint32_t)));
    FALCOR_CHECK(stream.good(), "Cannot write LF neighbor diagnostic output: {}", path);
    Properties result;
    result["path"] = path;
    result["targetCount"] = mpLightField->targetCount();
    result["sampleStride"] = mLFNeighborDiagnosticStride;
    result["sampleCount"] = mLFNeighborDiagnosticCount;
    result["rounds"] = mpLightField->getOptions().rounds;
    result["slots"] = mLFReuseSlots;
    result["invalidId"] = uint32_t(-1);
    result["layout"] = "uint32 little-endian [round][sample][slot]; targetID=sample*sampleStride";
    if (mpLFConditionalColor)
    {
        std::vector<float> color(mpLightField->targetCount());
        mpLFConditionalColor->getBlob(color.data(), 0, color.size() * sizeof(float));
        std::ofstream data(path + ".conditional-channel.f32", std::ios::binary);
        data.write(reinterpret_cast<const char*>(color.data()), std::streamsize(color.size() * sizeof(float)));
        FALCOR_CHECK(data.good(), "Cannot write LF conditional channel diagnostic");
        result["conditionalChannelLayout"] = "float32 little-endian [panelY][panelX][RGB]; conditional reflected contribution";
    }
    if (!useLFAnchorRGBReuse() && mpLightField->getOptions().separatePrimaryEmission)
    {
        // Explicit diagnostic readback only. endFrame() keeps the resolved bank here.
        // Together with retained primary emission this permits a CPU resolve oracle.
        std::vector<uint8_t> bytes(mpPrevReservoirs->getSize());
        mpPrevReservoirs->getBlob(bytes.data(), 0, bytes.size());
        std::ofstream data(path + ".reservoirs.bin", std::ios::binary);
        data.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        FALCOR_CHECK(data.good(), "Cannot write LF primary-emission reservoir diagnostic");
        result["reservoirStride"] = uint64_t(mpPrevReservoirs->getSize() / mpLightField->targetCount());
        const bool compact = mpLightField->getOptions().compactPointReservoirs && mpLightField->getOptions().filter == "Point";
        result["reservoirSampleBytes"] = compact ? 4u : 16u;
        result["reservoirHeadLayout"] = compact ? "uint32 targetID followed by float32 M, weight, integrand.r, integrand.g, integrand.b; filterZ is implicit zero" :
            "16-byte LFSample followed by float32 M, weight, integrand.r, integrand.g, integrand.b";
    }
    if (useLFAnchorRGBReuse())
    {
        result["targetCount"] = mLFGroupCount;
        result["layout"] = "uint32 little-endian [round][sample][slot]; destinationGroup=sample*sampleStride; sourceGroup=stored ID";
        // Explicit diagnostics only. These buffers establish active-anchor
        // addressing and permit an independent CPU reconstruction oracle.
        for (const auto& item : {std::pair{std::string(".anchors.u32"), mpLFAnchors},
            std::pair{std::string(".target-groups.u32"), mpLFTargetGroups},
            std::pair{std::string(".shift-diagnostics.f32"), mpLFDiagnostics},
            // endFrame() moves the just-resolved bank into mpPrevReservoirs.
            std::pair{std::string(".reservoirs.bin"), mpPrevReservoirs}})
        {
            std::vector<uint8_t> bytes(item.second->getSize());
            item.second->getBlob(bytes.data(), 0, bytes.size());
            std::ofstream data(path + item.first, std::ios::binary);
            data.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
            FALCOR_CHECK(data.good(), "Cannot write LF anchor RGB diagnostic");
        }
        result["reservoirStride"] = uint64_t(mpReservoirs->getSize() / mLFGroupCount);
        const bool compact = mpLightField->getOptions().compactPointReservoirs && mpLightField->getOptions().filter == "Point";
        result["reservoirSampleBytes"] = compact ? 4u : 16u;
        result["reservoirHeadLayout"] = compact ? "uint32 targetID followed by float32 M, weight, integrand.r, integrand.g, integrand.b; filterZ is implicit zero" :
            "16-byte LFSample followed by float32 M, weight, integrand.r, integrand.g, integrand.b";
    }
    if (useLFAnchorRGBShift())
    {
        for (const auto& item : {std::pair{std::string(".final-indirect.f32"), mpLFFinalIndirect},
            std::pair{std::string(".expansion.f32"), mpLFExpansionDiagnostic}})
        {
            std::vector<uint8_t> bytes(item.second->getSize());
            item.second->getBlob(bytes.data(), 0, bytes.size());
            std::ofstream data(path + item.first, std::ios::binary);
            data.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
            FALCOR_CHECK(data.good(), "Cannot write LF final-shift diagnostic");
        }
    }
    if (mpLFEPIPrimaryGuide)
    {
        std::vector<float4> all(mpLightField->targetCount()), sampled(mLFNeighborDiagnosticCount);
        mpLFEPIPrimaryGuide->getBlob(all.data(), 0, all.size() * sizeof(float4));
        for (uint32_t i = 0; i < mLFNeighborDiagnosticCount; ++i) sampled[i] = all[size_t(i) * mLFNeighborDiagnosticStride];
        std::ofstream primary(path + ".epi-guide.f32", std::ios::binary);
        primary.write(reinterpret_cast<const char*>(sampled.data()), std::streamsize(sampled.size() * sizeof(float4)));
        FALCOR_CHECK(primary.good(), "Cannot write EPI primary guide diagnostic");
        result["epiPrimaryGuideLayout"] = "float32 [sample][sampleStripe, sampleRow, continuousView, shear]";
    }
    if (mpLFCompatibilityHits)
    {
        // Opt-in diagnostics only. Record target/selected geometry without
        // writing the full native hit buffer to disk.
        struct Hit { float3 position, normal; };
        static_assert(sizeof(Hit) == 24);
        std::vector<Hit> hits(getLightFieldReuseTargetCount()), targets(mLFNeighborDiagnosticCount), sources(elements);
        mpLFCompatibilityHits->getBlob(hits.data(), 0, hits.size() * sizeof(Hit));
        for (uint32_t i = 0; i < mLFNeighborDiagnosticCount; ++i) targets[i] = hits[size_t(i) * mLFNeighborDiagnosticStride];
        for (size_t i = 0; i < elements; ++i) if (selected[i] < hits.size()) sources[i] = hits[selected[i]];
        for (const auto& item : {std::pair{std::string(".compat-target.f32"), &targets},
                                 std::pair{std::string(".compat-source.f32"), &sources}})
        {
            std::ofstream geometry(path + item.first, std::ios::binary);
            geometry.write(reinterpret_cast<const char*>(item.second->data()), std::streamsize(item.second->size() * sizeof(Hit)));
            FALCOR_CHECK(geometry.good(), "Cannot write LF compatibility diagnostic");
        }
        result["compatibilityTargetLayout"] = "float32 [sample][positionW.xyz,normalW.xyz]";
        result["compatibilitySourceLayout"] = "float32 [round][sample][slot][positionW.xyz,normalW.xyz]";
        result["compatibilityGeometry"] = mpLightField->getOptions().randomDiskGeometry == "SingleView" ||
            mpLightField->getOptions().epiGeometryGate ? "InitialPrimaryHit" : "NominalPerFrame";
    }
    if (mpLFJointGuidance)
    {
        // Explicit diagnostic readback only; never performed in the frame loop.
        // Preserve native shear/view values for EPI-residual and support analysis.
        std::vector<float3> guidance(mpLightField->targetCount());
        mpLFJointGuidance->getBlob(guidance.data(), 0, guidance.size() * sizeof(float3));
        std::vector<float3> sampled(mLFNeighborDiagnosticCount);
        for (uint32_t i = 0; i < mLFNeighborDiagnosticCount; ++i)
            sampled[i] = guidance[size_t(i) * mLFNeighborDiagnosticStride];
        const std::string guidancePath = path + ".guidance.f32";
        std::ofstream guidanceStream(guidancePath, std::ios::binary);
        FALCOR_CHECK(guidanceStream.is_open(), "Cannot open LF guidance diagnostic output: {}", guidancePath);
        guidanceStream.write(reinterpret_cast<const char*>(sampled.data()), std::streamsize(sampled.size() * sizeof(float3)));
        FALCOR_CHECK(guidanceStream.good(), "Cannot write LF guidance diagnostic output: {}", guidancePath);
        result["guidancePath"] = guidancePath;
        result["guidanceLayout"] = "float32 little-endian [sample][shearX, nominalMiss, calibratedView]";
    }
    const bool raceCounts = lfPreselectWeighted(*mpLightField) &&
        mpLightField->getOptions().jointPoolBuilder == "SSAT" && mpLightField->getOptions().ssatSampler == "Race";
    if (mpLFJointPool || raceCounts)
    {
        const size_t poolElements = size_t(mLFNeighborDiagnosticCount) * kLFJointCacheStride;
        std::vector<uint32_t> pool(poolElements);
        mpLFNeighborPoolDiagnostic->getBlob(pool.data(), 0, poolElements * sizeof(uint32_t));
        std::string poolPath = path + ".pool.u32";
        std::ofstream poolStream(poolPath, std::ios::binary);
        FALCOR_CHECK(poolStream.is_open(), "Cannot open LF neighbor pool diagnostic output: {}", poolPath);
        poolStream.write(reinterpret_cast<const char*>(pool.data()), std::streamsize(poolElements * sizeof(uint32_t)));
        FALCOR_CHECK(poolStream.good(), "Cannot write LF neighbor pool diagnostic output: {}", poolPath);
        result["poolPath"] = poolPath;
        result["poolStride"] = kLFJointCacheStride;
        if (raceCounts) result["poolLayout"] = "uint32 [sample][26 words]: word0 enumerated nonself addresses, word1 positive finite Gaussian weights; remaining words unspecified";
    }
    return result;
}

Properties ReSTIRPathTracing::readLightFieldStatistics() const
{
    Properties result;
    if (!mpLightField || !mpLFStatistics) return result;
    uint32_t counters[32] = {};
    mpLFStatistics->getBlob(counters, 0, sizeof(counters));
    result["targets"] = mpLightField->targetCount();
    result["reuseTargets"] = getLightFieldReuseTargetCount();
    result["repurposingMode"] = mpLightField->getOptions().repurposingMode;
    result["reuseTargetFunction"] = useLFAnchorRGBReuse() || useLFInterlacedRGBReuse() ||
        mpLightField->getOptions().representation == "Quilt" ? "LuminanceRGB" : "OwningChannel";
    result["conditionalPhysicalChannelShading"] = useLFInterlacedRGBReuse() && useLFDecoupledShading();
    result["conditionalColorBytes"] = mpLFConditionalColor ? uint64_t(mpLFConditionalColor->getSize()) : uint64_t(0);
    result["radianceReconstruction"] = useLFAnchorRGBShift() ? "FinalShiftPlusPerTargetDI" :
        (useLFAnchorRGBReuse() ? "AnchorRGBPlusSeparateDI" : "PerTarget");
    result["finalIndirectBytes"] = mpLFFinalIndirect ? uint64_t(mpLFFinalIndirect->getSize()) : uint64_t(0);
    result["destinationDITargets"] = useLFAnchorRGBShift() ? mpLightField->targetCount() - mLFGroupCount : 0u;
    result["groups"] = mLFGroupCount;
    result["proceduralSingletonGroups"] = useLFSingletonGroups();
    result["groupStorageBytes"] = uint64_t((mpLFGroups ? mpLFGroups->getSize() : 0) +
        (mpLFTargetGroups ? mpLFTargetGroups->getSize() : 0) + (mpLFAnchors ? mpLFAnchors->getSize() : 0) +
        (mpLFSingletonViews ? mpLFSingletonViews->getSize() : 0));
    result["jointCacheBuilds"] = mLFJointCacheBuilds;
    result["jointCacheBuildsThisFrame"] = mLFJointCacheBuildsThisFrame;
    result["jointCacheVariants"] = mLFJointVariants;
    const bool weighted = mpLightField->getOptions().jointNeighborSelection == "Weighted";
    result["jointNeighborSelection"] = mpLightField->getOptions().jointNeighborSelection;
    result["jointPoolBuilder"] = mpLightField->getOptions().jointPoolBuilder;
    result["epiNeighbors"] = mpLightField->getOptions().epiNeighbors;
    const bool epiDirect = mpLightField->getOptions().jointPoolBuilder == "EPIDirect";
    result["epiLookup"] = epiDirect ? (mpLightField->getOptions().epiDirectProjectedCells ? "NominalProjectedCells2x2" :
        mpLightField->getOptions().epiDirectRepresentativeCells ? "NominalRepresentativeCells" :
        mpLightField->getOptions().epiDirectNominal ? "NominalCSR" :
        mpLightField->getOptions().epiDirectRandomOrder ? "VerifiedRandomOrder" :
        mpLightField->getOptions().epiDirectCellEnumeration ? "VerifiedCellEnumeration" :
        mpLightField->getOptions().epiDirectIntervalRanks ? "VerifiedIntervalRanks" :
        mpLightField->getOptions().epiDirectEnumeration ? "VerifiedEnumeration" : "DirectArithmetic") : mpLightField->getOptions().epiLookup;
    result["epiGuidance"] = mpLightField->useEPIPrimaryHit() ? "PrimaryHit" : "Nominal";
    result["epiSharedCandidates"] = !epiDirect && mpLightField->getOptions().epiSharedCandidates;
    result["epiDirectViewRadius"] = mpLightField->getOptions().epiDirectViewRadius;
    result["epiDirectResidualRadius"] = mpLightField->getOptions().epiDirectResidualRadius;
    result["epiDirectMaxTries"] = mpLightField->getOptions().epiDirectMaxTries;
    result["epiDirectStratifiedTries"] = mpLightField->getOptions().epiDirectStratifiedTries;
    result["epiDirectOccupiedPeriods"] = epiDirect && mpLightField->getOptions().epiDirectOccupiedPeriods &&
        !mpLightField->getOptions().epiDirectEnumeration && !mpLightField->getOptions().epiDirectIntervalRanks &&
        !mpLightField->getOptions().epiDirectCellEnumeration && !mpLightField->getOptions().epiDirectNominal;
    result["epiDirectEnumeration"] = epiDirect && mpLightField->getOptions().epiDirectEnumeration;
    result["epiDirectIntervalRanks"] = epiDirect && mpLightField->getOptions().epiDirectIntervalRanks;
    result["epiDirectCellEnumeration"] = epiDirect && mpLightField->getOptions().epiDirectCellEnumeration;
    result["epiDirectRandomOrder"] = epiDirect && mpLightField->getOptions().epiDirectRandomOrder;
    result["epiDirectNominal"] = epiDirect && mpLightField->getOptions().epiDirectNominal;
    result["epiDirectNominalRankTiles"] = epiDirect && mpLightField->getOptions().epiDirectNominalRankTiles;
    result["epiDirectRepresentativeCells"] = epiDirect && mpLightField->getOptions().epiDirectRepresentativeCells;
    result["epiDirectProjectedCells"] = epiDirect && mpLightField->getOptions().epiDirectProjectedCells;
    result["epiDirectProjectedViewRadius"] = mpLightField->getOptions().epiDirectProjectedViewRadius;
    const uint32_t projectedRadius = mpLightField->getOptions().epiDirectProjectedViewRadius;
    const bool includeCurrentView = projectedRadius >= 3u;
    result["epiProjectedIncludesCurrentView"] = mpLightField->getOptions().epiDirectProjectedCells && includeCurrentView;
    result["epiProjectedCandidateCapacity"] = mpLightField->getOptions().epiDirectProjectedCells ?
        4u * (2u * projectedRadius + uint32_t(includeCurrentView)) : 0u;
    result["epiUsesExactBand"] = epiDirect && !mpLightField->getOptions().epiDirectProjectedCells;
    result["epiDirectRepresentativeCellSize"] = mpLightField->getOptions().epiDirectRepresentativeCellSize;
    result["epiRepresentativeCellSizeResolved"] = mLFEPICellSize;
    result["epiRepresentativeBytes"] = mpLFEPICellRepresentatives ? mpLFEPICellRepresentatives->getSize() : 0ull;
    result["epiRepresentativeMaskBytes"] = mpLFEPICellRowPrefixes ? mpLFEPICellRowPrefixes->getSize() : 0ull;
    result["epiNominalStreamed"] = epiDirect && !mpLightField->getOptions().epiDirectRepresentativeCells &&
        !mpLightField->getOptions().epiDirectProjectedCells && mpLightField->getOptions().epiDirectNominalRankTiles &&
        (mpLightField->getOptions().epiDirectViewRadius > 4.f || mpLightField->getOptions().epiRowRadius > 1u ||
         mpLightField->getOptions().epiDirectNominalRowMaskTile != 0u);
    result["epiDirectNominalRowMaskTile"] = mpLightField->getOptions().epiDirectNominalRowMaskTile;
    result["epiNominalRowMaskBytes"] = mpLFEPINominalRowMasks ? mpLFEPINominalRowMasks->getSize() : 0ull;
    result["epiNominalRankTileBytes"] = mpLFEPINominalRankTiles ? mpLFEPINominalRankTiles->getSize() : 0ull;
    result["epiNominalViewBytes"] = mpLFEPINominalViews ? uint64_t(mpLFEPINominalViews->getSize()) : uint64_t(0);
    result["epiDirectSpatialRounds"] = mpLightField->getOptions().epiDirectSpatialRounds;
    result["stochasticReverseSamples"] = mpLightField->getOptions().stochasticReverseSamples;
    result["stochasticReverseRound"] = mpLightField->getOptions().stochasticReverseRound;
    result["epiCompatibilityAlpha"] = mpLightField->getOptions().epiCompatibilityAlpha;
    result["nominalGuiding"] = mpLightField->getOptions().nominalGuiding;
    result["nominalGuidingCandidates"] = mpLightField->getOptions().nominalGuidingCandidates;
    result["nominalGuidingSolidAngle"] = mpLightField->getOptions().nominalGuidingSolidAngle;
    result["nominalGuidingNormalPower"] = mpLightField->getOptions().nominalGuidingNormalPower;
    result["nominalGuidingBytes"] = mpLFCGNSGuides ? uint64_t(mpLFCGNSGuides->getSize()) : uint64_t(0);
    result["nominalGuidingAngularRule"] = mpLightField->getOptions().nominalGuiding == "PositionNormalSSAT" ?
        "SSATViewIndexGaussian_RoughnessSquared_OneViewFloor_NoBlend" : "Disabled";
    result["epiCompatibilitySolidAngle"] = mpLightField->getOptions().epiCompatibilitySolidAngle;
    result["epiCompatibilityNormalPower"] = mpLightField->getOptions().epiCompatibilityNormalPower;
    result["epiCompatibilityGeometry"] = mpLightField->getOptions().epiCompatibilityAlpha > 0.f ? "NominalPerFrame" : "Disabled";
    result["epiGeometryGate"] = mpLightField->getOptions().epiGeometryGate;
    result["epiSparseCoverage"] = mpLightField->getOptions().epiSparseCoverage;
    result["epiGateGeometry"] = mpLightField->getOptions().epiGeometryGate ? "InitialPrimaryHit" : "Disabled";
    result["epiPrimaryGuideBytes"] = mpLFEPIPrimaryGuide ? uint64_t(mpLFEPIPrimaryGuide->getSize()) : uint64_t(0);
    result["epiInversePeriodSteps"] = epiDirect ? 0u : mLFEPIInverse.periodSteps;
    result["epiInverseStripeGuard"] = mLFEPIInverse.stripeGuard;
    result["epiOccupiedPeriodBytes"] = uint64_t((mpLFEPIOccupiedRows ? mpLFEPIOccupiedRows->getSize() : 0) +
        (mpLFEPIOccupiedMasks ? mpLFEPIOccupiedMasks->getSize() : 0));
    result["uniformNeighborFastPath"] = mpLightField->getOptions().uniformNeighborFastPath;
    result["ssatScoreMode"] = mpLightField->getOptions().ssatScoreMode;
    result["ssatUniformSpatialStep"] = mpLightField->getOptions().ssatUniformSpatialStep;
    result["ssatUniformAngularCutoff"] = mpLightField->getOptions().ssatUniformAngularCutoff;
    result["ssatPrunedViewCutoff"] = mpLightField->getOptions().ssatPrunedViewCutoff;
    result["epiRowIndexBytes"] = uint64_t((mpLFEPIOffsets ? mpLFEPIOffsets->getSize() : 0) +
        (mpLFEPIStripes ? mpLFEPIStripes->getSize() : 0));
    result["ssatCompatibility"] = mpLightField->getOptions().ssatCompatibility;
    result["ssatCompatibilitySolidAngle"] = mpLightField->getOptions().ssatCompatibilitySolidAngle;
    result["ssatCompatibilityNormalPower"] = mpLightField->getOptions().ssatCompatibilityNormalPower;
    result["randomDiskGuiding"] = mpLightField->getOptions().randomDiskGuiding;
    result["randomDiskSampling"] = mpLightField->getOptions().randomDiskSampling;
    result["sameViewRectRadiusN"] = mpLightField->getOptions().sameViewRectRadiusN;
    result["sameViewRectRadiusY"] = mpLightField->getOptions().sameViewRectRadiusY;
    result["sameViewRectPatterns"] = mpLFSameViewRectRanges ? mpLFSameViewRectRanges->getElementCount() / 2u : 0u;
    result["sameViewRectBytes"] = mpLFSameViewRectPatterns ? mpLFSameViewRectPatterns->getSize() +
        mpLFSameViewRectRanges->getSize() + mpLFSameViewRectOffsets->getSize() : 0ull;
    result["sameViewRectBuilds"] = mLFSameViewRectBuilds;
    result["sameViewPairing"] = mpLightField->getOptions().sameViewPairing;
    result["angularPairing"] = mpLightField->getOptions().angularPairing;
    result["colorOnlyFinalGather"] = mpLightField->getOptions().colorOnlyFinalGather;
    result["fusePointInitialization"] = mpLightField->getOptions().fusePointInitialization;
    result["angularTileTargets"] = (mpLightField->getOptions().angularPairing == "CoordinatedCompacted" || mpLFAngularLookup) ? kLFAngularTileTargets : 0u;
    result["angularPackedBytes"] = mpLFAngularLookup ? uint64_t(mpLFAngularLookup->getSize() + mpLFAngularPeers->getSize()) : 0ull;
    result["angularIndirect"] = mpLFAngularArgs != nullptr;
    result["sameViewPattern"] = mpLightField->getOptions().sameViewPattern;
    result["sameViewGather"] = mpLightField->getOptions().sameViewGather;
    result["gridWidth"] = mLFGridDim.x;
    result["gridHeight"] = mLFGridDim.y;
    result["gridBytes"] = mpLFGridIDs ? uint64_t(mpLFGridIDs->getSize() + mpLFGridPatterns->getSize()) : 0ull;
    result["sameViewRectBuildMs"] = mLFSameViewRectBuildMs;
    result["randomDiskGeometry"] = mpLightField->getOptions().randomDiskGeometry;
    result["diskPrimaryGeometry"] = mpLightField->getOptions().randomDiskGeometry == "SingleView" ? "InitialPrimaryHit" : "Disabled";
    result["neighborProposalSlots"] = counters[20];
    result["neighborAcceptedSlots"] = counters[21];
    result["neighborGeometryRejected"] = counters[22];
    result["neighborOutOfBounds"] = counters[23];
    result["randomDiskCandidates"] = mpLightField->getOptions().randomDiskCandidates;
    result["randomDiskEarlyStop"] = mpLightField->getOptions().randomDiskEarlyStop;
    result["compactGeometryGateEnabled"] = useLFCompactGeometryGate();
    result["geometryGateBytes"] = mpLFGeometryGate ? uint64_t(mpLFGeometryGate->getSize()) : uint64_t(0);
    result["compatibilityHitBytes"] = mpLFCompatibilityHits ? uint64_t(mpLFCompatibilityHits->getSize()) : uint64_t(0);
    result["pointPrimaryHitCacheEnabled"] = useLFPointPrimaryHitCache();
    result["pointPrimaryHitCacheBytes"] = mpLFPointPrimaryHits ? uint64_t(mpLFPointPrimaryHits->getSize()) : uint64_t(0);
    if (useLFQuiltMotionVectors())
    {
        result["quiltMotionVectorBytes"] = uint64_t(mpLightField->targetCount()) * 2 * sizeof(float);
        result["quiltMotionVectorFormat"] = "RG32Float";
        result["quiltDynamicTemporal"] = mOptions.temporalUpdateForDynamicScene;
    }
    result["weightedSelectionBytes"] = mpLFWeightedNeighbors ? uint64_t(mpLFWeightedNeighbors->getSize()) : uint64_t(0);
    // Read back only on an explicit statistics request, never in the frame loop.
    uint32_t jointCounters[3] = {};
    const bool envelopeMeasured = mpLightField->getOptions().ssatSampler == "Envelope" && mpLightField->getOptions().measureReuseSuccess;
    if (mLFJointCacheBuildsThisFrame && mpLFJointBuildCounters && !envelopeMeasured)
        mpLFJointBuildCounters->getBlob(jointCounters, 0, sizeof(jointCounters));
    result["jointTargetsRebuiltThisFrame"] = weighted ? 0u : jointCounters[0];
    result["jointTargetsRetainedThisFrame"] = weighted ? 0u : jointCounters[1];
    result["jointMissTargetsRetainedThisFrame"] = weighted ? 0u : jointCounters[2];
    result["weightedGuidanceChangedThisFrame"] = weighted ? jointCounters[0] : 0u;
    result["weightedGuidanceUnchangedThisFrame"] = weighted ? jointCounters[1] : 0u;
    result["jointCacheBytes"] = uint64_t((mpLFJointPool ? mpLFJointPool->getSize() : 0) +
        (mpLFJointGuidance ? mpLFJointGuidance->getSize() : 0));
    result["freshPaths"] = counters[0];
    result["anchorShifts"] = counters[1];
    result["failedAnchorShifts"] = counters[2];
    result["identityTests"] = counters[3];
    result["identityFailures"] = counters[4];
    result["inverseTests"] = counters[5];
    result["inverseFailures"] = counters[6];
    result["repeatedIdentityFailures"] = counters[7];
    result["reuseForwardShifts"] = counters[8];
    result["reuseReverseShifts"] = counters[9];
    result["reuseSuccessMeasured"] = mpLightField->getOptions().measureReuseSuccess;
    result["reuseForwardPositive"] = counters[18];
    result["reuseReversePositive"] = counters[19];
    result["screenDiskOffsets"] = mLFDiskOffsetCount;
    result["neighborIndexBytes"] = uint64_t((mpLFGroupOffsets ? mpLFGroupOffsets->getSize() : 0) +
        (mpLFGroupIndices ? mpLFGroupIndices->getSize() : 0));
    result["ssatQueriesPerInteriorTarget"] = mpLightField->getOptions().jointPoolBuilder == "SSAT" ? 63u : 0u;
    result["ssatSampler"] = mpLightField->getOptions().ssatSampler;
    result["ssatEnvelopeMeasured"] = envelopeMeasured;
    if (envelopeMeasured)
    {
        uint32_t envelope[4] = {};
        mpLFJointBuildCounters->getBlob(envelope, 0, sizeof(envelope));
        result["ssatEnvelopeAttempts"] = envelope[0];
        result["ssatEnvelopeFallbacks"] = envelope[1];
        result["ssatEnvelopeBoundViolations"] = envelope[2];
        result["ssatEnvelopeSelected"] = envelope[3];
    }
    result["temporalDomains"] = counters[10];
    result["temporalForwardShifts"] = counters[11];
    result["temporalReverseShifts"] = counters[12];
    result["temporalLookup"] = mpLightField->getOptions().temporalLookup;
    result["temporalLatticeMetric"] = mpLightField->getOptions().temporalLatticeMetric;
    result["temporalLatticeAllChannels"] = mpLightField->getTemporalLattice().allChannels != 0;
    result["temporalProfileRefinement"] = mpLightField->getOptions().temporalProfileRefinement;
    result["temporalCameraMotion"] = mpLightField->getOptions().temporalCameraMotion;
    result["temporalSpatialSigma"] = mpLightField->getOptions().temporalSpatialSigma;
    result["temporalAngularSigma"] = mpLightField->getOptions().temporalAngularSigma;
    result["temporalForwardPositive"] = counters[24];
    result["temporalReversePositive"] = counters[25];
    result["temporalInverseTests"] = counters[26];
    result["temporalInverseFailures"] = counters[27];
    float contribution[3] = {};
    std::memcpy(contribution, counters + 28, sizeof(contribution));
    result["temporalFailureMaxContribution"] = contribution[0];
    result["temporalFailureContributionSum"] = contribution[1];
    result["temporalContributionSum"] = contribution[2];
    result["reuseInverseTests"] = counters[13];
    result["reuseInverseFailures"] = counters[14];
    result["reuseIdentityFailures"] = counters[15];
    result["rejectedDeltaConnectionTests"] = counters[16];
    result["rejectedDeltaConnectionFailures"] = counters[17];
    if (counters[4] > 0)
    {
        std::vector<float4> diagnostics(std::min(32u, counters[4]) * 8);
        mpLFDiagnostics->getBlob(diagnostics.data(), 0, diagnostics.size() * sizeof(float4));
        Properties records;
        for (uint32_t i = 0; i < diagnostics.size(); ++i) records[std::to_string(i)] = diagnostics[i];
        result["initialIdentityDiagnostics"] = records;
    }
    if (counters[14] > 0)
    {
        std::vector<float4> diagnostics(std::min(32u, counters[14]) * 8);
        mpLFDiagnostics->getBlob(diagnostics.data(), 256 * sizeof(float4), diagnostics.size() * sizeof(float4));
        Properties records;
        for (uint32_t i = 0; i < diagnostics.size(); ++i) records[std::to_string(i)] = diagnostics[i];
        // Temporal failures share this counter but currently leave empty records.
        result["reuseInverseDiagnostics"] = records;
    }
    result["reuseScratchBytes"] = uint64_t(mpLFReuseShifts->getSize() + mpLFCandidates->getSize() + mpLFForwardResults->getSize());
    result["forwardResultBytes"] = uint64_t(mpLFForwardResults->getSize());
    result["queueCapacity"] = mLFQueueCapacity;
    result["reuseBatchTargets"] = mLFReuseBatch;
    result["temporalBatchTargets"] = mLFTemporalBatch;
    result["compactTemporalEnabled"] = useLFCompactTemporal();
    result["temporalPrimaryCacheEnabled"] = useLFTemporalPrimaryCache();
    result["compactTemporalBytes"] = mpLFTemporalDonors ?
        uint64_t(mpLFTemporalDonors->getSize() + mpLFTemporalForward->getSize() + mpLFTemporalReverse->getSize()) : 0;
    result["temporalPrimaryCacheBytes"] = mpLFPreviousPointPrimaryHits ?
        uint64_t(mpLFPreviousPointPrimaryHits->getSize() + mpLFPrimaryHitDistances->getSize()) : 0;
    result["reuseCandidateSlots"] = mLFReuseSlots;
    result["reuseDispatchesThisFrame"] = mLFReuseDispatches;
    result["temporalDispatchesThisFrame"] = mLFTemporalDispatches;
    result["firstSpatialRoundUsesTemporalSources"] = mpLightField->interlaced() &&
        !mpLightField->getOptions().repurposing && mLFTemporalDispatches > 0 && mpLightField->getOptions().rounds > 0;
    result["temporalViewCacheEnabled"] = useLFTemporalViewCache();
    result["temporalViewCacheValid"] = mLFTemporalViewValid;
    result["temporalViewCacheBytes"] = uint64_t(mpLFTemporalViews ? mpLFTemporalViews->getSize() : 0);
    result["temporalViewCacheBuilds"] = mLFTemporalViewBuilds;
    result["queueBytes"] = uint64_t(mpRetraceWorkItems->getSize() + mpCounters->getSize());
    result["reservoirBankBytes"] = uint64_t(mpReservoirs->getSize() + mpPrevReservoirs->getSize() +
        (mpLFFresh ? mpLFFresh->getSize() : 0u) + mpLFInitialShifts->getSize());
    result["reservoirStrideBytes"] = uint64_t(mpReservoirs->getSize() / mpReservoirs->getElementCount());
    result["compactPointReservoirsEnabled"] = mpLightField->getOptions().compactPointReservoirs && mpLightField->getOptions().filter == "Point";
    result["selectedNeighborCaptureBytes"] = mpLFSelectedNeighbors ? uint64_t(mpLFSelectedNeighbors->getSize()) : uint64_t(0);
    return result;
}
}

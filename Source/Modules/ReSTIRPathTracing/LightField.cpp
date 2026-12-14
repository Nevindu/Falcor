// SPDX-License-Identifier: BSD-3-Clause
#include "LightField.h"
#include "Core/AssetResolver.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <cmath>
#include <array>

namespace Falcor
{
static_assert(sizeof(LFCameraSnapshot) == 64 && offsetof(LFCameraSnapshot, u) == 16 &&
    offsetof(LFCameraSnapshot, v) == 32 && offsetof(LFCameraSnapshot, w) == 48);
static_assert(sizeof(LFParams) == 144 && offsetof(LFParams, filterRow0) == 84 &&
    offsetof(LFParams, filterRow1) == 96 && offsetof(LFParams, interlacedViewMode) == 108 && offsetof(LFParams, filterRow2) == 112 &&
    offsetof(LFParams, interlacedQuiltDimensions) == 128 && offsetof(LFParams, interlacedSpatialMode) == 136);
namespace
{
uint32_t choice(const std::string& name, const std::string& value, std::initializer_list<const char*> choices)
{
    uint32_t index = 0;
    for (const auto* candidate : choices) { if (value == candidate) return index; ++index; }
    FALCOR_THROW("PathTracer lightFieldOptions.{}: unsupported value '{}'", name, value);
}
float3 row(const nlohmann::json& rows, size_t i) { return float3(rows.at(i).at(0).get<float>(), rows.at(i).at(1).get<float>(), rows.at(i).at(2).get<float>()); }
}

void LightField::setNominalEPIBand(float viewRadius, uint32_t rowRadius, float residualRadius)
{
    FALCOR_CHECK(interlaced() && mParams.interlacedViewMode == 1 && mParams.filter == 0 &&
        !mOptions.repurposing && mOptions.jointPoolBuilder == "EPIDirect" &&
        mOptions.epiDirectNominal && mOptions.epiDirectNominalRankTiles && !mOptions.epiDirectProjectedCells,
        "Band-only updates require full-sampling Point DiscreteNominal EPIDirect rank tiles and do not apply to projected cells");
    FALCOR_CHECK(std::isfinite(viewRadius) && viewRadius >= 0.f && viewRadius <= 16.f &&
        viewRadius == std::floor(viewRadius) && rowRadius <= 20u &&
        std::isfinite(residualRadius) && residualRadius >= 0.f && residualRadius <= 256.f,
        "Invalid nominal band: integer views 0..16, rows 0..20, residual 0..256 logical pixels");
    const auto streamed = [&](float v, uint32_t r) {
        return !mOptions.epiDirectRepresentativeCells && (v > 4.f || r > 1u || mOptions.epiDirectNominalRowMaskTile != 0u);
    };
    FALCOR_CHECK(streamed(viewRadius, rowRadius) == streamed(mOptions.epiDirectViewRadius, mOptions.epiRowRadius),
        "Band-only update would change LF_NOMINAL_STREAMED; initialize a separate shader-variant batch");
    // All validation precedes mutation. In particular, do not call setOptions(): it
    // reloads calibration and replaces LFParams, including the current frame dimensions.
    mOptions.epiDirectViewRadius = viewRadius;
    mOptions.epiRowRadius = rowRadius;
    mOptions.epiDirectResidualRadius = residualRadius;
}

void LightField::setOptions(const Options& options)
{
    LFParams p;
    p.representation = choice("representation", options.representation, {"Disabled", "DirectInterlaced", "Quilt"});
    p.interlacedViewMode = choice("interlacedViewMode", options.interlacedViewMode, {"Continuous", "DiscreteNominal"});
    FALCOR_CHECK(p.interlacedViewMode == 0 || p.representation == 1, "DiscreteNominal requires DirectInterlaced");
    // These optimized inverse bounds assume affine continuous nominal views.
    // Joint EPI has a discrete-bin inverse and supports either camera model.
    FALCOR_CHECK(p.interlacedViewMode == 0 || options.jointPoolBuilder != "EPIDirect" || options.epiDirectNominal,
        "DiscreteNominal EPIDirect requires epiDirectNominal=true; continuous inverse bounds are unsupported");
    FALCOR_CHECK(p.interlacedViewMode == 0 || options.jointPoolBuilder != "SSAT" || options.ssatSampler == "Race",
        "DiscreteNominal SSAT requires ssatSampler=Race; optimized inverse bounds require Continuous");
    p.filter = choice("filter", options.filter, {"Point", "Box", "Gaussian"});
    p.interlacedSpatialMode = choice("interlacedSpatialMode", options.interlacedSpatialMode, {"Native", "QuiltNearest"});
    p.interlacedQuiltDimensions = options.interlacedQuiltDimensions;
    FALCOR_CHECK(p.interlacedSpatialMode == 0 ||
        (p.representation == 1 && p.interlacedViewMode == 1 && p.filter == 0 && !options.repurposing),
        "LF QuiltNearest requires DirectInterlaced, DiscreteNominal, Point and repurposing=false");
    p.boundary = choice("boundary", options.boundary, {"LegacyClamp", "Extend"});
    p.quiltFilter = choice("quiltFilter", options.quiltFilter, {"Pixel2D", "DisplaySpatioAngular"});
    choice("initialRISTarget", options.initialRISTarget, {"Luminance", "Channel"});
    choice("interlacedReuseTarget", options.interlacedReuseTarget, {"OwningChannel", "LuminanceRGB"});
    FALCOR_CHECK(options.stochasticReverseSamples == 0 ||
        (options.stochasticReverseSamples <= 2 && p.representation == 1 && p.filter == 0 && !options.repurposing &&
         options.neighbors == "JointSpatioAngular" && options.jointPoolBuilder == "EPIDirect" &&
         options.reuseSchedule == "Direct" && !options.validateTransport),
        "stochasticReverseSamples must be 0 (exact), or 1 or 2 for full-sampling interlaced Point Direct EPIDirect reuse without transport validation");
    FALCOR_CHECK(options.stochasticReverseRound == 0 ||
        (options.stochasticReverseSamples != 0 && options.stochasticReverseRound <= options.rounds),
        "stochasticReverseRound must be 0 (all rounds), or a one-based reuse round with stochasticReverseSamples enabled");
    FALCOR_CHECK(options.interlacedReuseTarget == "OwningChannel" ||
        (p.representation == 1 && p.filter == 0 && !options.repurposing &&
            options.initialRISTarget == "Luminance" && options.reuseSchedule == "Direct"),
        "LF LuminanceRGB reuse requires full-sampling Point interlaced, luminance initial RIS and Direct reuse");
    choice("repurposingMode", options.repurposingMode, {"Shift", "AnchorRGBCopy", "AnchorRGBShift"});
    choice("primarySampling", options.primarySampling, {"Independent", "GaussianLHS4"});
    FALCOR_CHECK(options.primarySampling == "Independent" || (p.representation == 1 && p.filter == 2 && !options.repurposing),
        "LF GaussianLHS4 primary sampling requires DirectInterlaced Gaussian filtering and repurposing=false");
    FALCOR_CHECK(!options.separatePrimaryEmission || (p.representation != 0 && !options.repurposing),
        "LF separate primary emission requires an enabled LF representation and repurposing=false");
    const bool anchorRGB = options.repurposingMode == "AnchorRGBCopy" || options.repurposingMode == "AnchorRGBShift";
    if (anchorRGB)
        FALCOR_CHECK(p.representation == 1 && options.repurposing && options.compactAnchorTracing && p.filter == 0 &&
            options.initialRISTarget == "Luminance" && options.neighbors == "RandomScreenDisk" &&
            options.randomDiskSampling == "SingleView" && options.randomDiskGuiding == "None" &&
            options.reuseSchedule == "Direct" && options.jointPoolBuilder == "Analytic" &&
            options.jointNeighborSelection == "RankedPool",
            "LF anchor RGB reuse requires compact repurposed Point interlaced RGB, luminance RIS, Direct SingleView disk and Analytic/RankedPool");
    FALCOR_CHECK(options.initialRISTarget != "Channel" || (p.representation == 1 && !options.repurposing),
        "LF Channel initial RIS requires DirectInterlaced and repurposing=false");
    choice("neighbors", options.neighbors, {"None", "SpatialOnly", "AngularOnly", "CombinedSpatioAngular", "JointSpatioAngular", "RandomScreenDisk", "QuiltEPIDisk"});
    if (options.neighbors == "QuiltEPIDisk")
    {
        FALCOR_CHECK(p.representation == 2, "LF QuiltEPIDisk requires Quilt");
        FALCOR_CHECK(options.epiGuided && !options.angularRefill,
            "LF QuiltEPIDisk requires EPI guidance and fixed proposals (angularRefill=false)");
        FALCOR_CHECK(options.jointPoolBuilder == "Analytic" && options.jointNeighborSelection == "RankedPool",
            "LF QuiltEPIDisk uses direct disk lookup; retain the default jointPoolBuilder/jointNeighborSelection options");
    }
    FALCOR_CHECK(!options.quiltPureEPI || (p.representation == 2 && options.neighbors == "QuiltEPIDisk"),
        "LF quiltPureEPI requires Quilt and neighbors=QuiltEPIDisk");
    FALCOR_CHECK(!options.quiltCombinedSA || (p.representation == 2 && options.neighbors == "QuiltEPIDisk" && !options.quiltPureEPI),
        "LF quiltCombinedSA requires Quilt, neighbors=QuiltEPIDisk and quiltPureEPI=false");
    choice("randomDiskGuiding", options.randomDiskGuiding, {"None", "PositionNormal"});
    choice("nominalGuiding", options.nominalGuiding, {"None", "PositionNormal", "PositionNormalSSAT"});
    FALCOR_CHECK(options.nominalGuidingCandidates >= 1 && options.nominalGuidingCandidates <= 32,
        "LF nominalGuidingCandidates must be in [1,32]");
    FALCOR_CHECK(std::isfinite(options.nominalGuidingSolidAngle) && options.nominalGuidingSolidAngle > 0.f &&
        std::isfinite(options.nominalGuidingNormalPower) && options.nominalGuidingNormalPower >= 0.f,
        "LF nominal guiding requires finite positive solid angle and finite nonnegative normal power");
    if (options.nominalGuiding != "None")
        FALCOR_CHECK(options.epiDirectNominal && options.epiDirectNominalRankTiles &&
            options.jointPoolBuilder == "EPIDirect" && options.reuseSchedule == "Direct" &&
            (options.epiNeighbors == 3 || options.epiNeighbors == 6) &&
            options.nominalGuidingCandidates >= options.epiNeighbors &&
            (options.epiDirectSpatialRounds == 0 || options.randomDiskSampling == "SameViewRect"),
            "LF nominal guiding requires nominal rank-tile EPIDirect, Direct reuse, 3/6 neighbors, K>=M, and SameViewRect for any spatial prefix");
    choice("randomDiskSampling", options.randomDiskSampling, {"Distinct", "SingleView", "SameViewTableR10", "SameViewRect"});
    const bool sameViewTable = options.randomDiskSampling == "SameViewTableR10";
    const bool sameViewRect = options.randomDiskSampling == "SameViewRect";
    const bool sameViewSpatial = sameViewTable || sameViewRect;
    if (sameViewRect)
    {
        FALCOR_CHECK(p.representation == 1 && p.interlacedViewMode == 1 && p.filter == 0 && !options.repurposing,
            "LF SameViewRect requires full-sampling Point DiscreteNominal interlaced cameras");
        FALCOR_CHECK(options.sameViewRectRadiusN <= 32767u && options.sameViewRectRadiusY <= 32767u &&
            (2ull * options.sameViewRectRadiusN + 1ull) * (2ull * options.sameViewRectRadiusY + 1ull) <= 65535ull,
            "LF SameViewRect rectangle must fit uint16 relative-offset packing");
    }
    const bool mixedSpatial = options.epiDirectSpatialRounds > 0;
    choice("sameViewPairing", options.sameViewPairing, {"Off", "Reference", "Shared"});
    choice("sameViewPattern", options.sameViewPattern, {"Classic", "Dense"});
    choice("sameViewGather", options.sameViewGather, {"Pull", "Scatter"});
    choice("angularPairing", options.angularPairing, {"Off", "Opportunistic", "CoordinatedReference", "CoordinatedShared",
        "CoordinatedPrecomputed", "CoordinatedCompacted", "CoordinatedPacked", "CoordinatedFused", "CoordinatedBatch"});
    if (options.colorOnlyFinalGather || options.fusePointInitialization)
    {
        FALCOR_CHECK(options.sameViewPairing != "Off" && mixedSpatial && options.neighbors == "JointSpatioAngular" &&
            options.jointPoolBuilder == "EPIDirect" && options.rounds == options.epiDirectSpatialRounds + 1u &&
            options.neighborDiagnosticSamples == 0,
            "LF colorOnlyFinalGather and fusePointInitialization require reciprocal spatial rounds followed by exactly one EPIDirect round, without neighbor capture");
    }
    if (options.angularPairing != "Off")
    {
        // The angular pass reads one common reservoir bank after the spatial prefix.
        // Require exact, non-streamed spans and six unique physical donor IDs.
        FALCOR_CHECK(options.sameViewPairing != "Off" && mixedSpatial && options.rounds == options.epiDirectSpatialRounds + 1u &&
            options.neighbors == "JointSpatioAngular" && options.jointPoolBuilder == "EPIDirect" &&
            options.epiDirectNominal && options.epiDirectNominalRankTiles && options.epiNeighbors == 6u &&
            !options.epiDirectRepresentativeCells && !options.epiDirectProjectedCells && !options.epiDirectNominalRowMaskTile &&
            options.epiDirectViewRadius <= 4.f && options.epiRowRadius <= 1u && options.epiDirectFinalSeedRound == -1 &&
            options.epiScoreMode == "Uniform" && options.epiGeometryGate && !options.epiStratified,
            "LF angularPairing requires reciprocal spatial rounds followed by one uniform, gated nominal EPIDirect A6 rank-tile pass (view radius <=4, row radius <=1)");
    }
    FALCOR_CHECK(options.sameViewPairing != "Off" || (options.sameViewPattern == "Classic" && options.sameViewGather == "Pull"),
        "Dense patterns and Scatter gather require reciprocal sameViewPairing");
    if (options.sameViewPairing != "Off")
    {
        // A stochastic budget may only target a disjoint, independently selected angular pass.
        const bool angularOnlyMIS = mixedSpatial && options.angularPairing == "Off" &&
            options.jointPoolBuilder == "EPIDirect" && options.stochasticReverseRound > options.epiDirectSpatialRounds;
        FALCOR_CHECK(sameViewRect && (mixedSpatial || options.neighbors == "RandomScreenDisk") &&
            options.spatialNeighbors > 0 && options.nominalGuiding == "None" && !options.validateTransport &&
            options.initialRISTarget == "Luminance" && options.interlacedReuseTarget == "LuminanceRGB" &&
            (!options.stochasticReverseSamples || angularOnlyMIS) && !options.epiDirectFinalNeighbors,
            "Reciprocal LF requires unguided SameViewRect spatial reuse, LuminanceRGB, full reverse MIS on paired rounds, no final slot override or transport validation");
    }
    FALCOR_CHECK(options.epiDirectFinalNeighbors <= 16 && options.epiDirectFinalSeedRound >= -1,
        "LF final angular override supports at most 16 neighbours and a nonnegative logical RNG round");
    FALCOR_CHECK((options.epiDirectFinalNeighbors == 0 && options.epiDirectFinalSeedRound == -1) ||
        (options.jointPoolBuilder == "EPIDirect" && options.epiDirectCellEnumeration &&
        options.epiDirectSpatialRounds < options.rounds && !options.repurposing && options.filter == "Point"),
        "Final angular overrides require full-sampling Point optimized EPIDirect with a final angular round");
    if (mixedSpatial)
        FALCOR_CHECK(((options.jointPoolBuilder == "EPIDirect" && (options.epiDirectCellEnumeration || options.epiDirectNominal)) ||
            (options.jointPoolBuilder == "SSAT" && options.ssatSampler == "Race" &&
             options.jointNeighborSelection == "Weighted" && options.angularNeighbors == 0 &&
             options.neighbors == "JointSpatioAngular" && options.epiDirectSpatialRounds < options.rounds)) && sameViewSpatial &&
            options.epiDirectSpatialRounds <= options.rounds && options.epiNeighbors == options.spatialNeighbors &&
            (options.epiNeighbors == 6 || (options.epiNeighbors == 3 && options.jointPoolBuilder == "EPIDirect" &&
                options.epiDirectNominal && options.epiDirectNominalRankTiles)) &&
            options.reuseSchedule == "Direct",
            "LF spatial prefix requires optimized EPIDirect or SSAT Race, SameViewTableR10/SameViewRect, matching six slots (or three for nominal rank tiles) and Direct reuse; prefix must fit rounds");
    choice("randomDiskGeometry", options.randomDiskGeometry, {"None", "SingleView"});
    if (options.randomDiskSampling == "SingleView" || sameViewSpatial || options.randomDiskGeometry == "SingleView")
    {
        FALCOR_CHECK((options.neighbors == "RandomScreenDisk" || mixedSpatial) && options.randomDiskGuiding == "None" && (!options.repurposing || anchorRGB),
            "LF disk geometry requires RandomScreenDisk or an EPIDirect spatial prefix, guiding=None and repurposing=false");
        FALCOR_CHECK(options.randomDiskSampling == "SingleView" || sameViewSpatial,
            "LF single-view geometry requires SingleView, SameViewTableR10 or SameViewRect proposals");
        FALCOR_CHECK(p.filter == 0, "LF single-view disk currently requires Point primary sampling");
    }
    if (sameViewSpatial)
        FALCOR_CHECK(!options.repurposing && options.spatialNeighbors <= 6 && options.reuseSchedule == "Direct" &&
            ((options.jointPoolBuilder == "Analytic" && options.jointNeighborSelection == "RankedPool") || mixedSpatial),
            "LF same-view spatial sampling requires full sampling, up to six neighbors, Direct reuse and Analytic/RankedPool or an EPIDirect spatial prefix");
    FALCOR_CHECK(options.randomDiskGuiding == "None" || options.neighbors == "RandomScreenDisk",
        "LF randomDiskGuiding requires neighbors=RandomScreenDisk");
    FALCOR_CHECK(options.randomDiskCandidates >= 1 && options.randomDiskCandidates <= 32,
        "LF randomDiskCandidates must be in [1,32]");
    if (options.neighbors == "RandomScreenDisk")
    {
        FALCOR_CHECK(p.representation == 1,
            "LF RandomScreenDisk requires DirectInterlaced");
        FALCOR_CHECK(options.spatialRadius <= 256.f, "LF RandomScreenDisk supports spatialRadius up to 256 panel pixels");
        FALCOR_CHECK(options.angularNeighbors == 0, "LF RandomScreenDisk uses spatialNeighbors only; set angularNeighbors=0");
        if (options.randomDiskGuiding != "None")
            FALCOR_CHECK(options.randomDiskCandidates >= options.spatialNeighbors,
                "LF guided RandomScreenDisk requires at least as many candidates as requested neighbors");
    }
    choice("temporalGather", options.temporalGather, {"Nearest", "Clamped", "Fast"});
    choice("temporalLookup", options.temporalLookup, {"Exhaustive", "ArithmeticProfile", "ArithmeticSpatialAngular", "ExhaustiveSpatialAngular",
        "ArithmeticSpatialAngularAllChannels", "ExhaustiveSpatialAngularAllChannels", "ReducedLattice"});
    const bool reducedLattice = options.temporalLookup == "ReducedLattice";
    const uint32_t latticeMetric = choice("temporalLatticeMetric", options.temporalLatticeMetric, {"Profile", "SpatialAngular", "SSATSpatialAngular"});
    choice("temporalCameraMotion", options.temporalCameraMotion, {"Horizontal", "General"});
    const bool discreteTemporal = p.representation == 1 && p.filter == 0 && p.interlacedViewMode == 1 &&
        p.interlacedSpatialMode == 0 && !options.repurposing;
    FALCOR_CHECK(!reducedLattice || discreteTemporal,
        "LF ReducedLattice requires full-sampling native Point DiscreteNominal");
    FALCOR_CHECK(options.temporalCameraMotion != "General" || (discreteTemporal &&
        (reducedLattice || options.temporalLookup == "Exhaustive" || options.temporalLookup == "ExhaustiveSpatialAngular")),
        "LF General camera motion requires native Point DiscreteNominal, full sampling and a discrete temporal lookup");
    if (options.temporalLookup == "ArithmeticSpatialAngularAllChannels" || options.temporalLookup == "ExhaustiveSpatialAngularAllChannels")
        FALCOR_CHECK(options.interlacedReuseTarget == "LuminanceRGB",
            "LF all-channel temporal lookup requires the common LuminanceRGB reservoir target");
    FALCOR_CHECK(std::isfinite(options.temporalSpatialSigma) && options.temporalSpatialSigma > 0.f &&
        std::isfinite(options.temporalAngularSigma) && options.temporalAngularSigma > 0.f,
        "LF temporal metric sigmas must be finite and positive");
    FALCOR_CHECK(options.temporalLookup == "Exhaustive" || reducedLattice ||
        (options.temporalLookup == "ExhaustiveSpatialAngular" && discreteTemporal) ||
        (p.representation == 1 && p.filter == 0 && p.interlacedViewMode == 0 && !options.repurposing),
        "LF arithmetic temporal lookup requires full-sampling Continuous Point interlaced");
    FALCOR_CHECK(options.epiNeighbors <= 8, "LF epiNeighbors must be in [0,8]");
    choice("epiScoreMode", options.epiScoreMode, {"Gaussian", "Uniform"});
    choice("epiLookup", options.epiLookup, {"Arithmetic", "Indexed"});
    choice("epiGuidance", options.epiGuidance, {"Auto", "PrimaryHit", "Nominal"});
    FALCOR_CHECK(options.epiSourceViewBudget >= 1 && options.epiSourceViewBudget <= 64, "LF epiSourceViewBudget must be in [1,64]");
    const bool wideDirect = options.jointPoolBuilder == "EPIDirect" &&
        ((options.epiDirectCellEnumeration && !options.epiDirectRandomOrder) ||
         (options.epiDirectNominal && options.epiDirectNominalRankTiles));
    FALCOR_CHECK(options.epiRowRadius <= (wideDirect ? 20u : 8u),
        "LF epiRowRadius supports 0..20 for optimized EPIDirect/rank tiles, otherwise 0..8");
    FALCOR_CHECK(std::isfinite(options.epiDirectViewRadius) && (options.epiDirectViewRadius > 0.f ||
        (options.epiDirectNominal && options.epiDirectViewRadius == 0.f)) &&
        options.epiDirectViewRadius <= 64.f, "LF epiDirectViewRadius must be in (0,64]");
    FALCOR_CHECK(std::isfinite(options.epiDirectResidualRadius) && options.epiDirectResidualRadius >= 0.f &&
        options.epiDirectResidualRadius <= 256.f, "LF epiDirectResidualRadius must be in [0,256] panel pixels");
    FALCOR_CHECK(options.epiDirectMaxTries >= 1 && options.epiDirectMaxTries <= 32,
        "LF epiDirectMaxTries must be in [1,32]");
    FALCOR_CHECK(options.epiDirectStratifiedTries <= options.epiDirectMaxTries,
        "LF epiDirectStratifiedTries must not exceed epiDirectMaxTries");
    FALCOR_CHECK(!options.epiDirectIntervalRanks ||
        (options.jointPoolBuilder == "EPIDirect" && !options.epiDirectEnumeration),
        "LF epiDirectIntervalRanks requires EPIDirect and epiDirectEnumeration=false");
    FALCOR_CHECK(!options.epiDirectCellEnumeration ||
        (options.jointPoolBuilder == "EPIDirect" && !options.epiDirectEnumeration && !options.epiDirectIntervalRanks),
        "LF epiDirectCellEnumeration requires EPIDirect, epiDirectEnumeration=false and epiDirectIntervalRanks=false");
    FALCOR_CHECK(!options.epiDirectRandomOrder || options.epiDirectCellEnumeration,
        "LF epiDirectRandomOrder requires epiDirectCellEnumeration=true");
    FALCOR_CHECK(!options.epiDirectNominalRankTiles || options.epiDirectNominal,
        "LF epiDirectNominalRankTiles requires epiDirectNominal=true");
    FALCOR_CHECK(options.epiDirectRepresentativeCellSize <= 32u,
        "LF epiDirectRepresentativeCellSize must be 0 (automatic) or 1..32 logical pixels");
    FALCOR_CHECK(options.epiDirectProjectedViewRadius >= 1u && options.epiDirectProjectedViewRadius <= 4u,
        "LF epiDirectProjectedViewRadius must be 1..4 (3 and 4 include the current view)");
    FALCOR_CHECK(!options.epiDirectProjectedCells ||
        (options.epiDirectNominal && options.epiDirectNominalRankTiles && !options.epiDirectRepresentativeCells &&
         options.epiDirectNominalRowMaskTile == 0u && options.nominalGuiding == "None"),
        "LF projected cells require nominal rank-tile EPIDirect, no exact representative selector, no nominal guiding and no row-mask override");
    FALCOR_CHECK(!options.epiDirectRepresentativeCells ||
        (options.epiDirectNominal && options.epiDirectNominalRankTiles && options.epiDirectNominalRowMaskTile == 0u &&
         options.nominalGuiding == "None"),
        "LF representative cells require nominal rank-tile EPIDirect, no nominal guiding and no nominal row-mask override");
    FALCOR_CHECK(options.epiDirectNominalRowMaskTile == 0u ||
        (options.epiDirectNominalRankTiles && (options.epiDirectNominalRowMaskTile == 4u || options.epiDirectNominalRowMaskTile == 8u)),
        "LF epiDirectNominalRowMaskTile requires nominal rank tiles and must be 0, 4 or 8");
    FALCOR_CHECK(!options.epiDirectNominal || (options.jointPoolBuilder == "EPIDirect" && p.interlacedViewMode == 1 &&
        p.filter == 0 && !options.epiDirectEnumeration && !options.epiDirectIntervalRanks &&
        !options.epiDirectCellEnumeration && !options.epiDirectRandomOrder && options.epiDirectFinalNeighbors == 0 &&
        options.epiDirectFinalSeedRound == -1 && options.epiDirectViewRadius <= (options.epiDirectNominalRankTiles ? 16.f : 4.f) &&
        options.epiDirectViewRadius == std::floor(options.epiDirectViewRadius) &&
        options.epiRowRadius <= (options.epiDirectNominalRankTiles ? 20u : 1u)),
        "LF epiDirectNominal requires Point DiscreteNominal EPIDirect with no other selector or final overrides; "
        "CSR supports integer view radius 0..4 and row radius 0..1; rank tiles supports 0..16 and 0..20");
    FALCOR_CHECK(!options.epiStratified || (options.jointPoolBuilder == "EPI" && !options.repurposing &&
        options.epiNeighbors == 6 && options.epiRowRadius == 1 && options.epiSourceViewBudget == 8 &&
        options.epiScoreMode == "Uniform" && options.epiCompatibilityAlpha == 0.f &&
        options.epiSharedCandidates && options.uniformNeighborFastPath),
        "LF epiStratified requires singleton uniform EPI, six neighbors, eight bins, three rows and shared fast selection");
    FALCOR_CHECK(std::isfinite(options.epiSigmaX) && options.epiSigmaX > 0.f &&
        std::isfinite(options.epiSigmaY) && options.epiSigmaY > 0.f, "LF EPI sigmas must be finite and positive");
    FALCOR_CHECK(std::isfinite(options.epiDistanceCutoff) && options.epiDistanceCutoff >= 0.f,
        "LF epiDistanceCutoff must be finite and nonnegative (zero disables it)");
    if (options.jointPoolBuilder == "EPI")
    {
        FALCOR_CHECK(p.representation == 1 && options.neighbors == "JointSpatioAngular" && options.jointNeighborSelection == "Weighted",
            "LF EPI requires DirectInterlaced, JointSpatioAngular and Weighted");
        FALCOR_CHECK(options.epiGuided && !options.angularRefill, "LF EPI uses EPI guidance and no refill");
        FALCOR_CHECK(options.epiGuidance != "PrimaryHit" || !options.repurposing,
            "LF EPI PrimaryHit guidance requires repurposing=false; Auto uses nominal geometry for repurposed targets");
    }
    if (options.jointPoolBuilder == "EPIDirect")
    {
        FALCOR_CHECK(p.representation == 1 && p.filter == 0 && !options.repurposing &&
            options.neighbors == "JointSpatioAngular" && options.jointNeighborSelection == "Weighted",
            "LF EPIDirect requires DirectInterlaced Point, repurposing=false, JointSpatioAngular and Weighted");
        FALCOR_CHECK(options.epiGuided && options.epiGuidance != "Nominal" && !options.angularRefill,
            "LF EPIDirect requires initial PrimaryHit guidance (Auto or PrimaryHit) and no angular refill");
        FALCOR_CHECK(options.epiCompatibilityAlpha == 0.f && options.ssatCompatibility == "None" &&
            options.randomDiskGuiding == "None" && (options.randomDiskGeometry == "None" || mixedSpatial),
            "LF EPIDirect uses epiGeometryGate for angular gating; randomDiskGeometry is allowed only on spatial-prefix rounds");
        FALCOR_CHECK(options.rounds - options.epiDirectSpatialRounds <= 3, "LF EPIDirect supports up to three angular rounds");
    }
    FALCOR_CHECK(std::isfinite(options.epiCompatibilityAlpha) && options.epiCompatibilityAlpha >= 0.f &&
        options.epiCompatibilityAlpha <= 1.f, "LF epiCompatibilityAlpha must be in [0,1]");
    FALCOR_CHECK(std::isfinite(options.epiCompatibilitySolidAngle) && options.epiCompatibilitySolidAngle > 0.f,
        "LF epiCompatibilitySolidAngle must be finite and positive");
    FALCOR_CHECK(std::isfinite(options.epiCompatibilityNormalPower) && options.epiCompatibilityNormalPower >= 0.f,
        "LF epiCompatibilityNormalPower must be finite and nonnegative");
    if (options.epiCompatibilityAlpha > 0.f)
        FALCOR_CHECK(options.jointPoolBuilder == "EPI" && options.epiScoreMode == "Uniform" && !options.repurposing,
            "LF EPI compatibility requires EPI, Uniform score and repurposing=false");
    if (options.epiGeometryGate)
        FALCOR_CHECK((options.jointPoolBuilder == "EPI" || options.jointPoolBuilder == "EPIDirect") && p.representation == 1 && p.filter == 0 &&
            !options.repurposing && options.epiCompatibilityAlpha == 0.f,
            "LF epiGeometryGate requires Point DirectInterlaced EPI/EPIDirect, repurposing=false and compatibility weighting disabled");
    if (options.epiSparseCoverage)
        FALCOR_CHECK(options.jointPoolBuilder == "EPI" && options.epiGeometryGate && options.epiScoreMode == "Uniform" &&
            options.epiSharedCandidates && options.uniformNeighborFastPath && !options.epiStratified &&
            options.epiNeighbors == 6 && options.epiSourceViewBudget == 8 && options.epiDistanceCutoff == 0.f,
            "LF epiSparseCoverage requires gated uniform EPI, shared fast selection, six slots, no cutoff/slot stratification; "
            "epiSourceViewBudget must remain 8 (legacy default, unused here); budget is fixed at 24 row/view queries");
    choice("reuseSchedule", options.reuseSchedule, {"Auto", "Compact", "Fused", "Direct"});
    choice("jointPoolBuilder", options.jointPoolBuilder, {"Indexed", "Analytic", "SSAT", "EPI", "EPIDirect"});
    choice("jointNeighborSelection", options.jointNeighborSelection, {"RankedPool", "Weighted"});
    choice("ssatSampler", options.ssatSampler, {"Race", "PrunedRace", "Envelope"});
    choice("ssatScoreMode", options.ssatScoreMode, {"Gaussian", "Uniform"});
    FALCOR_CHECK(options.ssatPrunedViewCutoff == 2 || options.ssatPrunedViewCutoff == 6,
        "LF ssatPrunedViewCutoff must be 2 or 6");
    FALCOR_CHECK(options.ssatPrunedViewCutoff == 6 || (options.jointPoolBuilder == "SSAT" &&
        options.ssatSampler == "PrunedRace" && options.ssatScoreMode == "Gaussian"),
        "LF ssatPrunedViewCutoff=2 requires Gaussian SSAT PrunedRace");
    FALCOR_CHECK(options.ssatUniformSpatialStep == 1 || options.ssatUniformSpatialStep == 3,
        "LF ssatUniformSpatialStep must be 1 or 3");
    FALCOR_CHECK(options.ssatUniformAngularCutoff == 2 || options.ssatUniformAngularCutoff == 6,
        "LF ssatUniformAngularCutoff must be 2 or 6");
    if (options.ssatScoreMode == "Uniform")
        FALCOR_CHECK(options.jointPoolBuilder == "SSAT" && options.ssatSampler == "PrunedRace" && options.ssatCompatibility == "None",
            "LF uniform SSAT requires SSAT, PrunedRace and no compatibility weighting");
    choice("ssatCompatibility", options.ssatCompatibility, {"None", "PositionNormal"});
    FALCOR_CHECK(options.ssatCompatibility == "None" || options.ssatSampler == "PrunedRace",
        "LF SSAT compatibility requires ssatSampler=PrunedRace");
    FALCOR_CHECK(std::isfinite(options.ssatCompatibilitySolidAngle) && options.ssatCompatibilitySolidAngle > 0.f,
        "LF ssatCompatibilitySolidAngle must be finite and positive");
    FALCOR_CHECK(std::isfinite(options.ssatCompatibilityNormalPower) && options.ssatCompatibilityNormalPower >= 0.f,
        "LF ssatCompatibilityNormalPower must be finite and nonnegative");
    FALCOR_CHECK(!options.ssatEnvelopeFixedProposal || options.ssatSampler == "Envelope",
        "ssatEnvelopeFixedProposal requires ssatSampler=Envelope");
    if (options.ssatSampler != "Race")
        FALCOR_CHECK(options.jointPoolBuilder == "SSAT" && options.ssatGatherRadius == 1 &&
            (options.ssatScoreMode == "Uniform" || options.ssatAngularSigma == 0.5f),
            "LF optimized SSAT requires SSAT, radius-one gathers and angular sigma 0.5 for Gaussian weights");
    if (options.jointNeighborSelection == "Weighted")
        FALCOR_CHECK(p.representation == 1 && options.neighbors == "JointSpatioAngular",
            "LF Weighted neighbor selection requires DirectInterlaced and JointSpatioAngular");
    if (options.jointPoolBuilder == "SSAT")
    {
        FALCOR_CHECK(p.representation == 1 && !options.repurposing && options.neighbors == "JointSpatioAngular" &&
            options.jointNeighborSelection == "Weighted", "LF SSAT requires DirectInterlaced, repurposing=false, JointSpatioAngular and Weighted");
        FALCOR_CHECK(options.epiGuided && !options.angularRefill, "LF SSAT uses depth-guided queries and no angular refill");
    }
    FALCOR_CHECK(options.ssatGatherRadius <= 7, "LF ssatGatherRadius must be in [0,7]");
    FALCOR_CHECK(std::isfinite(options.ssatSpatialSigma) && options.ssatSpatialSigma >= 0.01f && options.ssatSpatialSigma <= 32.f,
        "LF ssatSpatialSigma must be in [0.01,32]");
    FALCOR_CHECK(std::isfinite(options.ssatAngularSigma) && options.ssatAngularSigma >= 0.01f && options.ssatAngularSigma <= 32.f,
        "LF ssatAngularSigma must be in [0.01,32]");
    FALCOR_CHECK(options.rounds >= 1 && options.rounds <= 8, "LF rounds must be in [1,8]");
    FALCOR_CHECK(options.neighborDiagnosticSamples <= 65536,
        "LF neighborDiagnosticSamples supports at most 65536 targets");
    if (options.neighborDiagnosticSamples != 0)
        FALCOR_CHECK((p.representation == 1 && (!options.repurposing || anchorRGB) &&
            (options.neighbors == "JointSpatioAngular" || options.neighbors == "RandomScreenDisk")) ||
            (p.representation == 2 && options.neighbors == "QuiltEPIDisk"),
            "LF neighbor diagnostics require interlaced joint/disk reuse or QuiltEPIDisk");
    FALCOR_CHECK(options.repurposeGratingUnits >= 1 && options.repurposeGratingUnits <= 16, "LF repurposeGratingUnits must be in [1,16]");
    FALCOR_CHECK(options.temporalCandidates >= 1 && options.temporalCandidates <= 16, "LF temporalCandidates must be in [1,16]");
    FALCOR_CHECK(all(isfinite(options.anchorWeights)) && all(options.anchorWeights > 0.f), "LF anchorWeights must be finite and positive");
    FALCOR_CHECK(std::isfinite(options.spatialRadius) && options.spatialRadius > 0.f, "LF spatialRadius must be finite and positive");
    FALCOR_CHECK(options.spatialNeighbors <= 8 && options.angularNeighbors <= 8, "LF supports up to 8 spatial and 8 angular candidates");
    FALCOR_CHECK(options.angularRadius >= 1 && options.angularRadius <= 32, "LF angularRadius must be in [1,32]");
    FALCOR_CHECK(std::isfinite(options.convergenceDistance) && options.convergenceDistance >= 0.f, "LF convergenceDistance must be zero (profile) or positive");
    if (p.representation == 2)
    {
        FALCOR_CHECK(!options.repurposing, "Quilt does not support repurposing; set lightFieldOptions.repurposing=false");
        FALCOR_CHECK(options.neighbors == "QuiltEPIDisk" || (options.rounds == 1 && options.neighbors != "JointSpatioAngular"),
            "Quilt multiple reuse rounds require QuiltEPIDisk; other quilt neighborhoods support one union round");
    }
    if (p.filter == 1)
    {
        p.filterRow0 = {1.f, 0.f, 0.f}; p.filterRow1 = {0.f, 1.f, 0.f}; p.filterRow2 = {3.57742967098f, 1.6136962437f, 1.f};
    }
    if (!options.calibrationProfile.empty())
    {
        auto path = getRuntimeDirectory() / "data" / options.calibrationProfile;
        if (!std::filesystem::exists(path)) path = AssetResolver::getDefaultResolver().resolvePath(options.calibrationProfile);
        FALCOR_CHECK(!path.empty(), "LF calibration profile not found: {}", options.calibrationProfile);
        std::ifstream stream(path);
        const auto j = nlohmann::json::parse(stream);
        FALCOR_CHECK(j.at("schema") == "area_restir_lf.display_profile" && j.at("schemaVersion") == 1, "Unsupported LF calibration schema");
        const auto& panel = j.at("panel");
        FALCOR_CHECK(panel.at("subpixelLayout") == "horizontalRGB" && panel.at("origin") == "topLeft", "LF requires top-left horizontalRGB calibration");
        FALCOR_CHECK(panel.at("subpixelOrder") == nlohmann::json({"R", "G", "B"}), "LF requires RGB channel order");
        p.panelDim = {panel.at("width"), panel.at("height")};
        const auto& optics = j.at("optics");
        p.viewCount = optics.at("viewCount"); p.lineCount = optics.at("lineCount"); p.tanTilt = optics.at("tanTilt");
        p.offset = optics.at("offset"); p.reverseViews = optics.at("reverseViews").get<bool>();
        p.viewSpacing = j.at("camera").at("viewSpacing");
        p.convergenceDistance = j.at("camera").at("convergenceDistance");
        // Point localization still uses the profile's Gaussian metric; it
        // never samples this filter or divides by its density.
        {
            const auto& variant = j.at("filter").at("variants").at(p.filter == 1 ? "box" : "truncatedAnisotropicGaussian");
            const auto& rows = variant.at(p.filter == 1 ? "sourceToFilter" : "choleskyL");
            p.filterRow0 = row(rows, 0); p.filterRow1 = row(rows, 1); p.filterRow2 = row(rows, 2);
            if (p.filter == 2) p.truncation = variant.at("truncationMahalanobisRadius");
        }
    }
    if (options.convergenceDistance > 0.f) p.convergenceDistance = options.convergenceDistance;
    if (options.temporalLookup != "Exhaustive" && !reducedLattice &&
        !(options.temporalLookup == "ExhaustiveSpatialAngular" && discreteTemporal))
        FALCOR_CHECK(all(p.panelDim == uint2(1440, 2560)) && p.viewCount == 66 && p.lineCount == 18.449f &&
            p.tanTilt == 0.150359f && p.offset == 5.4876f,
            "LF arithmetic temporal lookup currently supports native Go optical calibration only");
    if (options.temporalLookup == "ArithmeticProfile")
    {
        LFParams native = {};
        native.filterRow2.x *= p.reverseViews ? -1.f : 1.f;
        native.filterRow2.y *= p.reverseViews ? -1.f : 1.f;
        FALCOR_CHECK(all(p.filterRow0 == native.filterRow0) && all(p.filterRow1 == native.filterRow1) &&
            all(p.filterRow2 == native.filterRow2),
            "LF ArithmeticProfile requires the validated native Go Gaussian localization metric");
    }
    if (sameViewTable)
        FALCOR_CHECK(all(p.panelDim == uint2(1440, 2560)) && p.viewCount == 66 && p.lineCount == 18.449f &&
            p.tanTilt == 0.150359f && p.offset == 5.4876f,
            "LF SameViewTableR10 requires the native Looking Glass Go optical calibration (either view order)");
    if (options.ssatSampler != "Race")
        FALCOR_CHECK(p.viewCount == 66 && p.lineCount == 18.449f && p.tanTilt == 0.150359f && p.offset == 5.4876f,
            "LF optimized SSAT samplers currently support the Looking Glass Go calibration only (either view order)");
    p.quiltGrid = options.quiltGrid;
    FALCOR_CHECK(options.neighbors != "QuiltEPIDisk" || options.quiltViewCount <= p.viewCount,
        "LF quiltViewCount must be zero (all views) or at most the calibrated view count");
    FALCOR_CHECK(!options.quiltPureEPI || p.viewCount > 1,
        "LF quiltPureEPI requires at least two calibrated views");
    FALCOR_CHECK(!options.quiltCombinedSA || options.quiltAngularViewCount == 0 || options.quiltAngularViewCount < p.viewCount,
        "LF quiltAngularViewCount counts other views: use zero for all, or less than the calibrated view count");
    FALCOR_CHECK(std::isfinite(options.quiltAspectRatio) && options.quiltAspectRatio >= 0.f, "LF quiltAspectRatio must be zero or positive");
    FALCOR_CHECK(std::isfinite(options.quiltGaussianSigma) && options.quiltGaussianSigma > 0.f, "LF quiltGaussianSigma must be positive");
    p.quiltGaussianSigma = options.quiltGaussianSigma;
    FALCOR_CHECK(all(p.panelDim > 0u) && all(p.quiltGrid > 0u) && p.viewCount > 0, "LF dimensions and view count must be positive");
    FALCOR_CHECK(p.representation != 2 || p.quiltGrid.x * p.quiltGrid.y == p.viewCount, "Quilt grid must contain exactly the calibrated view count");
    if (p.interlacedSpatialMode == 1)
    {
        FALCOR_CHECK(p.quiltGrid.x * p.quiltGrid.y == p.viewCount,
            "LF QuiltNearest grid must contain exactly the calibrated view count");
        FALCOR_CHECK(all(p.interlacedQuiltDimensions > 0u) && all(p.interlacedQuiltDimensions % p.quiltGrid == 0u),
            "LF QuiltNearest source dimensions must be positive and divisible by quiltGrid");
    }
    FALCOR_CHECK(std::isfinite(p.lineCount) && p.lineCount > 0.f && std::isfinite(p.tanTilt) && std::isfinite(p.offset), "Invalid LF optical calibration");
    FALCOR_CHECK(std::isfinite(p.viewSpacing) && p.viewSpacing > 0.f && std::isfinite(p.convergenceDistance) && p.convergenceDistance > 0.f, "Invalid LF camera calibration");
    FALCOR_CHECK(std::isfinite(p.truncation) && p.truncation >= 0.5f && p.truncation <= 10.f, "LF Gaussian truncation must be in [0.5,10]");
    FALCOR_CHECK(all(isfinite(p.filterRow0)) && all(isfinite(p.filterRow1)) && all(isfinite(p.filterRow2)), "Nonfinite LF filter transform");
    FALCOR_CHECK(p.filterRow0.x > 0.f && p.filterRow1.y > 0.f && p.filterRow2.z > 0.f && p.filterRow0.y == 0.f && p.filterRow0.z == 0.f && p.filterRow1.z == 0.f, "LF filter transform must be nonsingular lower triangular");
    p.gaussianMass = std::erf(p.truncation / std::sqrt(2.f)) - std::sqrt(2.f / 3.14159265358979323846f) * p.truncation * std::exp(-0.5f * p.truncation * p.truncation);
    p.gaussianMass2D = std::pow(std::erf(p.truncation / std::sqrt(2.f)), 2.f);
    auto lattice = reducedLattice ? buildTemporalLattice(p, latticeMetric,
        float2(options.temporalSpatialSigma, options.temporalAngularSigma),
        options.interlacedReuseTarget == "LuminanceRGB") : LFTemporalLatticeData{};
    lattice.refineProfile = reducedLattice && latticeMetric == 0 && options.temporalProfileRefinement ? 1u : 0u;
    mOptions = options;
    mTemporalLattice = lattice;
    mParams = p;
    mHaveCamera = false;
}

void LightField::beginFrame(uint2 dimensions, const Camera& camera)
{
    FALCOR_CHECK(camera.getApertureRadius() == 0.f, "LF does not support thin-lens depth of field");
    FALCOR_CHECK(all(dimensions > 0u), "LF dimensions must be positive");
    FALCOR_CHECK(mOptions.randomDiskSampling != "SameViewTableR10" || all(dimensions <= uint2(1440, 2560)),
        "LF SameViewTableR10 supports dimensions up to 1440x2560");
    FALCOR_CHECK(mOptions.ssatSampler == "Race" || all(dimensions <= uint2(1440, 2560)),
        "LF optimized SSAT samplers support dimensions up to 1440x2560");
    FALCOR_CHECK(mParams.representation != 2 || all(dimensions % mParams.quiltGrid == 0u), "LF quilt dimensions must be divisible by quiltGrid");
    mParams.frameDim = dimensions;
    const auto& c = camera.getData();
    mCamera.origin = c.posW;
    mCamera.u = c.cameraU;
    mCamera.v = c.cameraV;
    mCamera.w = c.cameraW;
    if (mParams.interlacedSpatialMode == 1)
    {
        // Rebuild the source-atlas camera before normalizing U. Normalizing the
        // panel-aspect U can otherwise differ by an ULP for rotated cameras.
        // Like the quilt, the virtual source preserves the vertical field of view.
        auto sourceCamera = Camera::create();
        sourceCamera->setPosition(c.posW);
        sourceCamera->setTarget(c.target);
        sourceCamera->setUpVector(c.up);
        sourceCamera->setFocalLength(c.focalLength);
        sourceCamera->setFocalDistance(c.focalDistance);
        sourceCamera->setFrameHeight(c.frameHeight);
        sourceCamera->setAspectRatio(float(mParams.interlacedQuiltDimensions.x) / float(mParams.interlacedQuiltDimensions.y));
        const auto& source = sourceCamera->getData();
        mCamera.u = source.cameraU;
        mCamera.v = source.cameraV;
        mCamera.w = source.cameraW;
    }
    if (mParams.representation == 2 || mParams.interlacedSpatialMode == 1)
    {
        const uint2 viewDim = (mParams.interlacedSpatialMode == 1 ? mParams.interlacedQuiltDimensions : dimensions) / mParams.quiltGrid;
        const float aspect = mOptions.quiltAspectRatio > 0.f ? mOptions.quiltAspectRatio : float(viewDim.x) / float(viewDim.y);
        mCamera.u = normalize(mCamera.u) * length(mCamera.v) * aspect;
    }
    if (!mHaveCamera) mPreviousCamera = mCamera;
    mHaveCamera = true;
}

std::vector<int2> LightField::buildScreenDiskOffsets(float radius)
{
    FALCOR_CHECK(std::isfinite(radius) && radius > 0.f && radius <= 256.f, "Invalid RandomScreenDisk radius");
    std::vector<int2> result;
    // Horizontal coordinate is in physical subpixel units; vertical in panel pixels.
    // An integer test avoids rounding 1/3-pixel boundary locations differently.
    const double bound = 9.0 * double(radius) * double(radius);
    for (int y = -int(std::floor(radius)); y <= int(std::floor(radius)); ++y)
        for (int x = -int(std::floor(3.0 * radius)); x <= int(std::floor(3.0 * radius)); ++x)
            if ((x != 0 || y != 0) && double(x * x + 9 * y * y) <= bound) result.emplace_back(x, y);
    return result;
}

LFTemporalLatticeData LightField::buildTemporalLattice(const LFParams& p, uint32_t metric, float2 sigma, bool allChannels)
{
    // Minimize ||T(A n + b_m - q)||^2 on each continuous phase branch.
    // n=(physical stripe,row) for common RGB, otherwise (logical pixel,row).
    // Keep the scoring metric in physical units; only candidate eligibility changes.
    const double stride = allChannels ? 1. : 3.;
    FALCOR_CHECK(metric <= 2 && p.lineCount > 0.f && p.viewCount > 0 &&
        std::isfinite(p.lineCount) && std::isfinite(p.tanTilt) &&
        all(isfinite(sigma)) && all(sigma > 0.f), "Invalid temporal lattice calibration");
    const double a = p.viewCount > 1 ? (p.reverseViews ? -1. : 1.) * double(p.viewCount) / p.lineCount : 0.;
    const double B = 3. * double(p.tanTilt), b = a * B;
    using V = std::array<double, 3>;
    auto transform = [&](V v) {
        if (metric != 0) return V{v[0] / ((metric == 1 ? 3. : 1.) * sigma.x), v[1] / sigma.x, v[2] / sigma.y};
        v[0] /= p.filterRow0.x;
        v[1] = (v[1] - p.filterRow1.x * v[0]) / p.filterRow1.y;
        v[2] = (v[2] - p.filterRow2.x * v[0] - p.filterRow2.y * v[1]) / p.filterRow2.z;
        return v;
    };
    auto inner = [](V x, V y) { return x[0]*y[0] + x[1]*y[1] + x[2]*y[2]; };
    const V x = transform({stride, 0., stride*a}), y = transform({0., 1., b}), z = transform({0., 0., 1.});
    const double h00 = inner(x,x), h01 = inner(x,y), h11 = inner(y,y);
    const double det = h00*h11 - h01*h01;
    FALCOR_CHECK(std::isfinite(det) && det > 1e-14*h00*h11, "Ill-conditioned temporal lattice metric");
    const double kx = (h11*inner(x,z) - h01*inner(y,z))/det;
    const double ky = (h00*inner(y,z) - h01*inner(x,z))/det;
    const double gx = (h11*stride - h01*B)/det, gy = (h00*B - h01*stride)/det;
    const double norm = stride*gx + B*gy;
    int2 b0(1,0), b1(0,1);
    auto product = [&](int2 u, int2 v) {
        return double(u.x)*(h00*v.x+h01*v.y) + double(u.y)*(h01*v.x+h11*v.y);
    };
    bool reduced = false;
    for (uint32_t i = 0; i < 64; ++i)
    {
        if (product(b1,b1) < product(b0,b0)) std::swap(b0,b1);
        const double coefficient = product(b0,b1)/product(b0,b0);
        // A half-integer tie is already reduced. Rounding it away from zero
        // would alternate between two equally good bases indefinitely.
        if (std::abs(coefficient) <= .5) { reduced = true; break; }
        const double mu = std::round(coefficient);
        const double nx = double(b1.x)-mu*b0.x, ny = double(b1.y)-mu*b0.y;
        FALCOR_CHECK(std::isfinite(nx) && std::isfinite(ny) && std::abs(nx) <= 4096 && std::abs(ny) <= 4096,
            "Temporal lattice basis exceeds supported integer range");
        b1 = int2(int(nx),int(ny));
    }
    const int determinant = b0.x*b1.y-b0.y*b1.x;
    FALCOR_CHECK(reduced && std::abs(determinant) == 1, "Temporal lattice reduction failed");
    LFTemporalLatticeData result;
    result.basis = int4(b0.x,b0.y,b1.x,b1.y);
    result.inverseBasis = float4(float(b1.y),float(-b1.x),float(-b0.y),float(b0.x))/float(determinant);
    result.projection = float4(float(kx),float(ky),float(gx/norm),float(gy/norm));
    FALCOR_CHECK(all(isfinite(result.projection)), "Invalid temporal lattice projection");
    result.metric = metric;
    result.valid = 1;
    result.allChannels = allChannels ? 1u : 0u;
    if (metric == 0)
    {
        // Angular residual of the relaxed branch after profile whitening.
        // It is nearly constant for a calibration-matched filter, but retain
        // both slopes so nonzero spatial shear and other profiles remain valid.
        const double l00 = p.filterRow0.x, l10 = p.filterRow1.x, l11 = p.filterRow1.y;
        const double rowVariance = l10*l10 + l11*l11;
        const double rowScale = std::sqrt(rowVariance);
        result.profileAngular = float4(float((a - p.filterRow2.x/l00 + p.filterRow2.y*l10/(l00*l11))/p.filterRow2.z),
            float((b - p.filterRow2.y/l11)/p.filterRow2.z), 1.f/p.filterRow2.z, 0.f);
        result.profileSpatial = float4(float(rowScale),float(l00*l10/rowVariance),float(l00*l11/rowScale),0.f);
        FALCOR_CHECK(all(isfinite(result.profileAngular)) && all(isfinite(result.profileSpatial)), "Invalid Profile refinement constants");
        result.refineProfile = 1;
    }
    return result;
}

bool LightField::temporalCameraCompatible() const
{
    if (mOptions.temporalCameraMotion != "General") return horizontalMotion();
    // Pose changes are allowed; intrinsics changes require fresh history.
    auto valid = [](const LFCameraSnapshot& c) {
        if (!all(isfinite(c.origin)) || !all(isfinite(c.u)) || !all(isfinite(c.v)) || !all(isfinite(c.w))) return false;
        if (length(c.u) <= 1e-6f || length(c.v) <= 1e-6f || length(c.w) <= 1e-6f) return false;
        return std::abs(dot(normalize(c.u),normalize(c.v))) < 1e-4f &&
            std::abs(dot(normalize(c.u),normalize(c.w))) < 1e-4f && std::abs(dot(normalize(c.v),normalize(c.w))) < 1e-4f;
    };
    if (!valid(mCamera) || !valid(mPreviousCamera)) return false;
    const float2 current(length(mCamera.u)/length(mCamera.w),length(mCamera.v)/length(mCamera.w));
    const float2 previous(length(mPreviousCamera.u)/length(mPreviousCamera.w),length(mPreviousCamera.v)/length(mPreviousCamera.w));
    return all(abs(current-previous) <= 1e-5f*max(previous,float2(1e-6f)));
}

bool LightField::horizontalMotion() const
{
    const float3 delta = mCamera.origin - mPreviousCamera.origin;
    const float3 right = normalize(mPreviousCamera.u);
    return length(mCamera.u - mPreviousCamera.u) < 1e-6f && length(mCamera.v - mPreviousCamera.v) < 1e-6f &&
        length(mCamera.w - mPreviousCamera.w) < 1e-6f && length(delta - dot(delta, right) * right) < 1e-5f;
}

void LightField::bindShaderData(const ShaderVar& var) const
{
    var["params"].setBlob(mParams);
    var["camera"].setBlob(mCamera);
    var["previousCamera"].setBlob(mPreviousCamera);
}
}

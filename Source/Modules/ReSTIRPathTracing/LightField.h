// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "Falcor.h"
#include "LightFieldTypes.slang"

namespace Falcor
{
class LightField
{
public:
    struct Options
    {
        std::string representation = "Disabled";
        std::string interlacedViewMode = "Continuous"; // DiscreteNominal fixes only the nominal camera; filter jitter stays continuous.
        std::string interlacedSpatialMode = "Native"; // QuiltNearest: PT-only rays at the nearest source-quilt pixel centers.
        uint2 interlacedQuiltDimensions = {4092, 4092}; // Source atlas dimensions for QuiltNearest; quiltGrid/aspect describe its views.
        std::string calibrationProfile;
        std::string filter = "Point";
        std::string boundary = "LegacyClamp";
        std::string quiltFilter = "DisplaySpatioAngular";
        uint2 quiltGrid = {11, 6};
        float quiltAspectRatio = 0.f; // Zero uses per-view dimensions, never atlas aspect.
        float quiltGaussianSigma = 0.288675134595f;
        uint32_t quiltViewCount = 0; // QuiltEPIDisk disk mode: centered view window including own view; zero means all.
        bool quiltPureEPI = false; // QuiltEPIDisk: sample all in-bounds other views; ignore view window and disk radius.
        bool quiltCombinedSA = false; // QuiltEPIDisk: same-view disk + pure EPI in one round, using spatialNeighbors/angularNeighbors.
        uint32_t quiltAngularViewCount = 0; // Combined SA only: maximum eligible OTHER views, centered within the in-bounds interval; 0 = all.
        float convergenceDistance = 0.f; // Zero uses calibration.
        bool repurposing = true;
        std::string repurposingMode = "Shift"; // AnchorRGBCopy/AnchorRGBShift: reuse compact RGB anchors, then expand only the output.
        std::string initialRISTarget = "Luminance"; // Channel: scalar initial RIS for singleton interlaced targets; keep RGB transport.
        std::string interlacedReuseTarget = "OwningChannel"; // LuminanceRGB: common reuse target and conditional final physical-channel shading.
        bool separatePrimaryEmission = false; // Retain camera-visible emission/environment per target; sampleDI still controls one-bounce DI.
        std::string primarySampling = "Independent"; // GaussianLHS4: randomized four-sample Gaussian strata; incomplete groups use independent samples.
        bool compactAnchorTracing = true; // Launch fresh RT once per group when repurposing is enabled.
        uint32_t repurposeGratingUnits = 2;
        float3 anchorWeights = {1.f, 1.f, 1.f};
        std::string neighbors = "SpatialOnly";
        uint32_t spatialNeighbors = 3;
        uint32_t angularNeighbors = 3;
        float spatialRadius = 30.f;
        std::string randomDiskGuiding = "None"; // None or PositionNormal.
        std::string randomDiskSampling = "Distinct"; // SingleView: disk LUT. SameViewTableR10: six-sector Go nominal-bin table (fixed tile radius 10, ignores spatialRadius).
        std::string sameViewPairing = "Off"; // Off, Reference or Shared for reciprocal nominal-view spatial passes.
        std::string sameViewPattern = "Classic"; // Dense alternates compact and wide matchings.
        std::string sameViewGather = "Pull"; // Scatter publishes the reverse target during shift.
        std::string angularPairing = "Off"; // See CONFIGURATION.md for reciprocal A6 execution modes.
        bool colorOnlyFinalGather = false; // Decoupled final color, no history reservoir.
        bool fusePointInitialization = false; // Normalize singleton centers in the first spatial pass.
        uint32_t sameViewRectRadiusN = 116; // SameViewRect: horizontal PHYSICAL subpixel-address radius, independent of spatialRadius.
        uint32_t sameViewRectRadiusY = 37; // SameViewRect: vertical panel-row radius; fixed support is precomputed.
        std::string randomDiskGeometry = "None"; // SingleView: primary shading-normal and radial-depth rejection.
        uint32_t randomDiskCandidates = 32; // Unique disk candidates scored before selecting neighbors.
        bool randomDiskEarlyStop = true; // Stop after more than M candidates score above 0.5.
        uint32_t angularRadius = 2;
        bool epiGuided = true;
        bool angularRefill = false;
        uint32_t epiNeighbors = 6; // One joint budget; spatialNeighbors/angularNeighbors are ignored by EPI/EPIDirect.
        uint32_t epiSourceViewBudget = 8;
        uint32_t epiRowRadius = 1;
        float epiSigmaX = 1.f, epiSigmaY = 1.f; // Native logical-panel pixels; independent of the measurement filter.
        std::string epiScoreMode = "Gaussian"; // Uniform is a selection diagnostic.
        float epiDistanceCutoff = 0.f; // Zero disables the optional normalized-distance cutoff.
        std::string epiLookup = "Arithmetic"; // Indexed is an exact diagnostic oracle.
        bool epiOccupiedPeriods = true; // Skip certified empty inverse periods; immutable calibration metadata.
        bool uniformNeighborFastPath = true; // Random priorities instead of logarithms for pure uniform EPI/SSAT.
        std::string epiGuidance = "Auto"; // Auto: first primary hit for singleton targets, nominal for repurposing.
        bool epiSharedCandidates = true; // Enumerate/score once, independent race per round.
        bool epiStratified = false; // Experimental six strata: two angular regions by three EPI-relative rows.
        float epiDirectViewRadius = 4.f; // EPIDirect: continuous calibrated view units around the primary guide.
        float epiDirectResidualRadius = 8.f; // EPIDirect: horizontal EPI residual in logical panel pixels.
        uint32_t epiDirectMaxTries = 4; // Bounded attempts per requested neighbor; underfilled slots stay invalid.
        uint32_t epiDirectStratifiedTries = 2; // First attempts stay in the slot's view stratum; later attempts use the full range.
        bool epiDirectOccupiedPeriods = true; // Sample calibration-occupied periods; false retains the original proposal distribution.
        bool epiDirectEnumeration = false; // Verify every discrete address in the band, then sample without replacement. Ignores retry/occupancy controls.
        bool epiDirectIntervalRanks = false; // Count verified intervals, then sample distinct global ranks; mutually exclusive with enumeration.
        bool epiDirectCellEnumeration = false; // Certify cell interiors and verify ambiguous boundaries; preserve enumeration's uniform subset.
        bool epiDirectNominal = false; // Optional Point/DiscreteNominal CSR slice/rank selector; uniform, at most eight neighbours.
        bool epiDirectNominalRankTiles = false; // Exact packed rank queries instead of CSR address-list searches.
        bool epiDirectRepresentativeCells = false; // Coarse donor population; analytic cell-band culling, one representative per view/cell.
        bool epiDirectProjectedCells = false; // Fixed 2x2 projected-cell gather; mutually exclusive with exact representative-band selection.
        uint32_t epiDirectProjectedViewRadius = 1; // 1/2 exclude the current view (8/16 taps), 3/4 include it (28/36). Never select self.
        uint32_t epiDirectRepresentativeCellSize = 0; // Logical pixels, 1..32; 0 = ceil(sqrt(viewCount/3)), five on Go.
        std::string nominalGuiding = "None"; // None, PositionNormal, or PositionNormalSSAT. Nominal EPI and SameViewRect only.
        uint32_t nominalGuidingCandidates = 32; // Uniform distinct proposals, then weighted selection of the existing 3/6 slots.
        float nominalGuidingSolidAngle = 0.05f;
        float nominalGuidingNormalPower = 8.f;
        uint32_t epiDirectNominalRowMaskTile = 0; // Optional exact empty-row culling: 0=off, 4/8=horizontal tile width in subpixels.
        bool epiDirectRandomOrder = false; // Experimental early stopping over conservative tickets; requires cell enumeration, changes seeded IDs.
        uint32_t epiDirectSpatialRounds = 0; // Leading SameViewTableR10 rounds before optimized EPIDirect or SSAT Race; disk gate applies only to the prefix.
        uint32_t epiDirectFinalNeighbors = 0; // Zero retains epiNeighbors; otherwise override only the last angular round (up to 16).
        uint32_t stochasticReverseSamples = 0; // 0 = exact; 1 or 2 uniformly sampled reverse MIS terms per target per round.
        uint32_t stochasticReverseRound = 0; // 0 = all reuse rounds; otherwise a one-based round number.
        int32_t epiDirectFinalSeedRound = -1; // Optional logical RNG round for controlled removal of spatial passes.
        float epiCompatibilityAlpha = 0.f; // Uniform floor: (1-alpha)+alpha*positionNormal. Zero disables extra work.
        float epiCompatibilitySolidAngle = 0.05f;
        float epiCompatibilityNormalPower = 8.f;
        bool compactGeometryGate = true; // FP32 normal + camera distance for gate-only consumers.
        bool compactPointReservoirs = false; // Opt-in VRAM saving; 84-byte layout regressed Cornell frame time.
        bool captureSelectedNeighbors = false; // Full T/S/A ID capture for parity checks; never enable for timing.
        bool epiGeometryGate = false; // Point EPI/EPIDirect: normal/depth gate after selection, no refill; excludes any spatial prefix.
        bool epiSparseCoverage = false; // Experimental: 24 distinct row/view queries over rowRadius and angularRadius; up to 48 addresses.
        uint32_t rounds = 1;
        std::string temporalGather = "Fast";
        // Point Go: ArithmeticProfile (18) or ArithmeticSpatialAngular (30).
        // ArithmeticSpatialAngularAllChannels retains 30 checks but permits R/G/B
        // history addresses; requires full-sampling Continuous Point + LuminanceRGB.
        std::string temporalLookup = "Exhaustive";
        std::string temporalLatticeMetric = "Profile"; // ReducedLattice: Profile, SpatialAngular, or SSATSpatialAngular.
        bool temporalProfileRefinement = true; // Quantization-bounded Profile refinement; false retains the original 12-candidate shortlist.
        std::string temporalCameraMotion = "Horizontal"; // General: static-scene Point DiscreteNominal, fixed intrinsics.
        bool cacheTemporalViews = true; // Exact per-address scoring calibration for Point interlaced arithmetic lookup.
        float temporalSpatialSigma = 3.f; // SpatialAngular: logical pixels. SSATSpatialAngular: encoded stripes/rows (Quality: 6).
        float temporalAngularSigma = 0.5f; // Continuous views.
        uint32_t temporalCandidates = 8;
        bool validateTransport = false;
        bool cacheJointNeighbors = true; // Disable only for cache-equivalence diagnostics.
        bool cachePointPrimaryHits = true; // Exact per-frame V-buffer for singleton Point spatial reuse; temporal reuse falls back.
        std::string jointPoolBuilder = "Analytic"; // Indexed, Analytic, SSAT, EPI, or experimental EPIDirect.
        std::string jointNeighborSelection = "RankedPool"; // Weighted streams distinct geometry-weighted choices per round.
        uint32_t ssatGatherRadius = 1; // Pixel radius per continuous query; one means a 3x3 physical-pixel gather.
        float ssatSpatialSigma = 3.f;
        float ssatAngularSigma = 0.5f; // Continuous view units, not physical viewing-plane coordinates.
        std::string ssatSampler = "Race"; // Race, PrunedRace, or experimental Envelope.
        std::string ssatScoreMode = "Gaussian"; // Uniform gives each distinct admitted address weight one.
        uint32_t ssatPrunedViewCutoff = 6; // Gaussian PrunedRace inverse-enumeration envelope; 2 reproduces the original U2 experiment.
        uint32_t ssatUniformSpatialStep = 3; // Uniform-only query offsets {-step,0,+step}; 1 or 3.
        uint32_t ssatUniformAngularCutoff = 2; // Uniform-only guarded per-query cutoff; 2 or 6 views.
        std::string ssatCompatibility = "None"; // None or PositionNormal for PrunedRace.
        float ssatCompatibilitySolidAngle = 0.05f;
        float ssatCompatibilityNormalPower = 8.f;
        bool ssatEnvelopeFixedProposal = false; // Experimental duplicate rejection instead of mass updates.
        bool profileReuseStages = false; // Per-dispatch timers add profiling overhead.
        bool measureReuseSuccess = false; // Diagnostic positive-target shift counters; exclude from headline timings.
        uint32_t neighborDiagnosticSamples = 0; // Zero disables selected-source capture; diagnostic only.
        std::string reuseSchedule = "Direct"; // Candidate dispatch without a same-frame reuse queue.
        template<typename Archive> void serialize(Archive& ar)
        {
            ar("representation", representation);
            ar("interlacedViewMode", interlacedViewMode);
            ar("interlacedSpatialMode", interlacedSpatialMode);
            ar("interlacedQuiltDimensions", interlacedQuiltDimensions);
            ar("calibrationProfile", calibrationProfile);
            ar("filter", filter);
            ar("boundary", boundary);
            ar("quiltFilter", quiltFilter);
            ar("quiltGrid", quiltGrid);
            ar("quiltAspectRatio", quiltAspectRatio);
            ar("quiltGaussianSigma", quiltGaussianSigma);
            ar("quiltViewCount", quiltViewCount);
            ar("quiltPureEPI", quiltPureEPI);
            ar("quiltCombinedSA", quiltCombinedSA);
            ar("quiltAngularViewCount", quiltAngularViewCount);
            ar("convergenceDistance", convergenceDistance);
            ar("repurposing", repurposing);
            ar("repurposingMode", repurposingMode);
            ar("initialRISTarget", initialRISTarget);
            ar("interlacedReuseTarget", interlacedReuseTarget);
            ar("separatePrimaryEmission", separatePrimaryEmission);
            ar("primarySampling", primarySampling);
            ar("compactAnchorTracing", compactAnchorTracing);
            ar("repurposeGratingUnits", repurposeGratingUnits);
            ar("anchorWeights", anchorWeights);
            ar("neighbors", neighbors);
            ar("spatialNeighbors", spatialNeighbors);
            ar("angularNeighbors", angularNeighbors);
            ar("spatialRadius", spatialRadius);
            ar("randomDiskGuiding", randomDiskGuiding);
            ar("randomDiskSampling", randomDiskSampling);
            ar("sameViewPairing", sameViewPairing);
            ar("sameViewPattern", sameViewPattern);
            ar("sameViewGather", sameViewGather);
            ar("angularPairing", angularPairing);
            ar("colorOnlyFinalGather", colorOnlyFinalGather);
            ar("fusePointInitialization", fusePointInitialization);
            ar("sameViewRectRadiusN", sameViewRectRadiusN);
            ar("sameViewRectRadiusY", sameViewRectRadiusY);
            ar("randomDiskGeometry", randomDiskGeometry);
            ar("randomDiskCandidates", randomDiskCandidates);
            ar("randomDiskEarlyStop", randomDiskEarlyStop);
            ar("angularRadius", angularRadius);
            ar("epiGuided", epiGuided);
            ar("angularRefill", angularRefill);
            ar("epiNeighbors", epiNeighbors);
            ar("epiSourceViewBudget", epiSourceViewBudget);
            ar("epiRowRadius", epiRowRadius);
            ar("epiSigmaX", epiSigmaX);
            ar("epiSigmaY", epiSigmaY);
            ar("epiScoreMode", epiScoreMode);
            ar("epiDistanceCutoff", epiDistanceCutoff);
            ar("epiLookup", epiLookup);
            ar("epiOccupiedPeriods", epiOccupiedPeriods);
            ar("uniformNeighborFastPath", uniformNeighborFastPath);
            ar("epiGuidance", epiGuidance);
            ar("epiSharedCandidates", epiSharedCandidates);
            ar("epiStratified", epiStratified);
            ar("epiDirectViewRadius", epiDirectViewRadius);
            ar("epiDirectResidualRadius", epiDirectResidualRadius);
            ar("epiDirectMaxTries", epiDirectMaxTries);
            ar("epiDirectStratifiedTries", epiDirectStratifiedTries);
            ar("epiDirectOccupiedPeriods", epiDirectOccupiedPeriods);
            ar("epiDirectEnumeration", epiDirectEnumeration);
            ar("epiDirectIntervalRanks", epiDirectIntervalRanks);
            ar("epiDirectCellEnumeration", epiDirectCellEnumeration);
            ar("epiDirectNominal", epiDirectNominal);
            ar("epiDirectNominalRankTiles", epiDirectNominalRankTiles);
            ar("epiDirectRepresentativeCells", epiDirectRepresentativeCells);
            ar("epiDirectProjectedCells", epiDirectProjectedCells);
            ar("epiDirectProjectedViewRadius", epiDirectProjectedViewRadius);
            ar("epiDirectRepresentativeCellSize", epiDirectRepresentativeCellSize);
            ar("nominalGuiding", nominalGuiding);
            ar("nominalGuidingCandidates", nominalGuidingCandidates);
            ar("nominalGuidingSolidAngle", nominalGuidingSolidAngle);
            ar("nominalGuidingNormalPower", nominalGuidingNormalPower);
            ar("epiDirectNominalRowMaskTile", epiDirectNominalRowMaskTile);
            ar("epiDirectRandomOrder", epiDirectRandomOrder);
            ar("epiDirectSpatialRounds", epiDirectSpatialRounds);
            ar("epiDirectFinalNeighbors", epiDirectFinalNeighbors);
            ar("stochasticReverseSamples", stochasticReverseSamples);
            ar("stochasticReverseRound", stochasticReverseRound);
            ar("epiDirectFinalSeedRound", epiDirectFinalSeedRound);
            ar("epiCompatibilityAlpha", epiCompatibilityAlpha);
            ar("epiCompatibilitySolidAngle", epiCompatibilitySolidAngle);
            ar("epiCompatibilityNormalPower", epiCompatibilityNormalPower);
            ar("epiGeometryGate", epiGeometryGate);
            ar("compactGeometryGate", compactGeometryGate);
            ar("compactPointReservoirs", compactPointReservoirs);
            ar("captureSelectedNeighbors", captureSelectedNeighbors);
            ar("epiSparseCoverage", epiSparseCoverage);
            ar("rounds", rounds);
            ar("temporalGather", temporalGather);
            ar("temporalLookup", temporalLookup);
            ar("temporalLatticeMetric", temporalLatticeMetric);
            ar("temporalProfileRefinement", temporalProfileRefinement);
            ar("temporalCameraMotion", temporalCameraMotion);
            ar("cacheTemporalViews", cacheTemporalViews);
            ar("temporalSpatialSigma", temporalSpatialSigma);
            ar("temporalAngularSigma", temporalAngularSigma);
            ar("temporalCandidates", temporalCandidates);
            ar("validateTransport", validateTransport);
            ar("cacheJointNeighbors", cacheJointNeighbors);
            ar("cachePointPrimaryHits", cachePointPrimaryHits);
            ar("jointPoolBuilder", jointPoolBuilder);
            ar("jointNeighborSelection", jointNeighborSelection);
            ar("ssatGatherRadius", ssatGatherRadius);
            ar("ssatSpatialSigma", ssatSpatialSigma);
            ar("ssatAngularSigma", ssatAngularSigma);
            ar("ssatSampler", ssatSampler);
            ar("ssatScoreMode", ssatScoreMode);
            ar("ssatPrunedViewCutoff", ssatPrunedViewCutoff);
            ar("ssatUniformSpatialStep", ssatUniformSpatialStep);
            ar("ssatUniformAngularCutoff", ssatUniformAngularCutoff);
            ar("ssatCompatibility", ssatCompatibility);
            ar("ssatCompatibilitySolidAngle", ssatCompatibilitySolidAngle);
            ar("ssatCompatibilityNormalPower", ssatCompatibilityNormalPower);
            ar("ssatEnvelopeFixedProposal", ssatEnvelopeFixedProposal);
            ar("profileReuseStages", profileReuseStages);
            ar("measureReuseSuccess", measureReuseSuccess);
            ar("neighborDiagnosticSamples", neighborDiagnosticSamples);
            ar("reuseSchedule", reuseSchedule);
        }
    };

    void setOptions(const Options& options);
    // Band-only update. Preserves calibration/camera state and the compiled selector variant.
    void setNominalEPIBand(float viewRadius, uint32_t rowRadius, float residualRadius);
    const Options& getOptions() const { return mOptions; }
    bool enabled() const { return mParams.representation != 0; }
    bool interlaced() const { return mParams.representation == 1; }
    uint32_t targetCount() const { return mParams.frameDim.x * mParams.frameDim.y * (interlaced() ? 3 : 1); }
    void beginFrame(uint2 dimensions, const Camera& camera);
    void endFrame() { mPreviousCamera = mCamera; }
    bool horizontalMotion() const;
    bool temporalCameraCompatible() const;
    static LFTemporalLatticeData buildTemporalLattice(const LFParams& params, uint32_t metric, float2 sigma, bool allChannels = false);
    const LFTemporalLatticeData& getTemporalLattice() const { return mTemporalLattice; }
    void bindShaderData(const ShaderVar& var) const;
    const LFParams& getParams() const { return mParams; }
    const LFCameraSnapshot& getCameraSnapshot() const { return mCamera; }
    float phase(uint2 pixel, uint32_t channel) const;
    uint32_t discreteView(uint2 pixel, uint32_t channel) const;
    void buildGroups(std::vector<LFGroup>& groups, std::vector<uint32_t>& targetGroups) const;
    void buildGroupIndex(const std::vector<LFGroup>& groups, uint2& cells, std::vector<uint32_t>& offsets, std::vector<uint32_t>& indices) const;
    void buildEPIRowIndex(std::vector<uint32_t>& offsets, std::vector<uint32_t>& stripes) const;
    void buildEPINominalIndex(ref<Device> device, std::vector<uint32_t>& offsets,
        std::vector<uint32_t>& packedAddresses, std::vector<uint32_t>& packedViews) const;
    void buildEPINominalRankTiles(const std::vector<uint32_t>& offsets,
        const std::vector<uint32_t>& packedAddresses, std::vector<uint32_t>& tiles) const;
    void buildEPINominalRowMasks(const std::vector<uint32_t>& packedViews, uint32_t tileWidth,
        std::vector<uint32_t>& masks) const;
    struct EPIInverseParameters { float stripeGuard = 0.f; uint32_t periodSteps = 0; double inversePitch = 0.; };
    EPIInverseParameters certifyEPIInverse() const;
    void buildEPIOccupiedPeriods(float guard, std::vector<uint32_t>& rowWords, std::vector<uint32_t>& masks) const;
    void buildEPIDirectOccupiedPeriods(float guard, std::vector<uint32_t>& rowWords, std::vector<uint32_t>& masks) const;
    bool useEPIPrimaryHit() const
    {
        return (mOptions.jointPoolBuilder == "EPI" || mOptions.jointPoolBuilder == "EPIDirect") && mOptions.epiNeighbors > 0 &&
            (mOptions.epiGuidance == "PrimaryHit" || (mOptions.epiGuidance == "Auto" && !mOptions.repurposing));
    }
    static std::vector<int2> buildScreenDiskOffsets(float radius);

private:
    Options mOptions;
    LFParams mParams;
    LFTemporalLatticeData mTemporalLattice;
    LFCameraSnapshot mCamera = {}, mPreviousCamera = {};
    bool mHaveCamera = false;
};
}

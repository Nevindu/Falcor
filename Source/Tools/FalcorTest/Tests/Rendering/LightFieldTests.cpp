// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include "Scene/SceneBuilder.h"
#include <numeric>
#include <map>
#include <set>
#include <cmath>
#include <limits>
#include <cstring>

namespace Falcor
{
namespace
{
const char* kShader = "Tests/Rendering/LightFieldTests.cs.slang";
void setup(GPUUnitTestContext& ctx, const char* entry, LFParams p)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram(kShader, entry, sg->getDefines(), SlangCompilerFlags::FloatingPointModePrecise);
    LFCameraSnapshot camera = {};
    camera.origin = float3(3, -1, 2);
    camera.u = float3(0.96f, 0.72f, 0);
    camera.v = float3(-0.42f, 0.56f, 0);
    camera.w = float3(0, 0, -2);
    ctx["gLF"]["params"].setBlob(p);
    ctx["gLF"]["camera"].setBlob(camera);
    ctx["gLF"]["previousCamera"].setBlob(camera);
    sg->bindShaderData(ctx.vars().getRootVar());
}
}

CPU_TEST(LightFieldNominalBandUpdate)
{
    LightField lf;
    EXPECT_THROW(lf.setNominalEPIBand(4.f, 1u, 8.f));
    LightField::Options o;
    o.representation = "DirectInterlaced"; o.interlacedViewMode = "DiscreteNominal";
    o.repurposing = false; o.neighbors = "JointSpatioAngular";
    o.jointPoolBuilder = "EPIDirect"; o.jointNeighborSelection = "Weighted";
    o.epiDirectNominal = true; o.epiDirectNominalRankTiles = true;
    o.epiDirectViewRadius = 4.f; o.epiRowRadius = 1u;
    lf.setOptions(o);
    auto camera = Camera::create();
    lf.beginFrame(uint2(1440, 2560), *camera);
    const auto params = lf.getParams();
    const auto snapshot = lf.getCameraSnapshot();
    lf.setNominalEPIBand(0.f, 0u, 1.f / 3.f);
    EXPECT_EQ(lf.targetCount(), 11059200u);
    EXPECT_EQ(lf.getOptions().epiDirectViewRadius, 0.f);
    EXPECT_EQ(lf.getOptions().epiRowRadius, 0u);
    EXPECT_EQ(lf.getOptions().epiDirectResidualRadius, 1.f / 3.f);
    EXPECT_EQ(std::memcmp(&params, &lf.getParams(), sizeof(params)), 0);
    EXPECT_EQ(std::memcmp(&snapshot, &lf.getCameraSnapshot(), sizeof(snapshot)), 0);
    // Reject invalid values and shader-variant transitions before mutating anything.
    EXPECT_THROW(lf.setNominalEPIBand(8.f, 0u, 1.f));
    EXPECT_THROW(lf.setNominalEPIBand(4.f, 2u, 1.f));
    EXPECT_THROW(lf.setNominalEPIBand(1.5f, 0u, 1.f));
    EXPECT_THROW(lf.setNominalEPIBand(-1.f, 0u, 1.f));
    EXPECT_THROW(lf.setNominalEPIBand(0.f, 21u, 1.f));
    EXPECT_THROW(lf.setNominalEPIBand(0.f, 0u, -1.f));
    EXPECT_THROW(lf.setNominalEPIBand(0.f, 0u, std::numeric_limits<float>::quiet_NaN()));
    EXPECT_THROW(lf.setNominalEPIBand(std::numeric_limits<float>::infinity(), 0u, 1.f));
    EXPECT_EQ(lf.getOptions().epiDirectViewRadius, 0.f);
    EXPECT_EQ(lf.getOptions().epiDirectResidualRadius, 1.f / 3.f);
    for (uint32_t tile : {0u, 4u, 8u})
    {
        o.epiDirectNominalRowMaskTile = tile; o.epiRowRadius = 20u;
        lf.setOptions(o); lf.beginFrame(uint2(1440, 2560), *camera);
        lf.setNominalEPIBand(16.f, 20u, 256.f);
        EXPECT_EQ(lf.getOptions().epiDirectViewRadius, 16.f);
        if (tile) lf.setNominalEPIBand(0.f, 0u, 0.f);
        else EXPECT_THROW(lf.setNominalEPIBand(4.f, 1u, 8.f));
        EXPECT_EQ(lf.targetCount(), 11059200u);
    }
}

CPU_TEST(LightFieldInterlacedRGBReuseOptions)
{
    LightField lf;
    LightField::Options o;
    o.representation = "DirectInterlaced";
    o.repurposing = false;
    o.reuseSchedule = "Direct";
    lf.setOptions(o);
    EXPECT_EQ(lf.getOptions().interlacedReuseTarget, std::string("OwningChannel"));
    o.interlacedReuseTarget = "LuminanceRGB";
    lf.setOptions(o);
    EXPECT_EQ(lf.getOptions().interlacedReuseTarget, std::string("LuminanceRGB"));
    auto bad = o; bad.initialRISTarget = "Channel"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.repurposing = true; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.filter = "Gaussian"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.representation = "Quilt"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.reuseSchedule = "Fused"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.interlacedReuseTarget = "invalid"; EXPECT_THROW(lf.setOptions(bad));
}

CPU_TEST(LightFieldSeparatePrimaryEmissionOptions)
{
    LightField lf;
    LightField::Options options;
    options.representation = "DirectInterlaced";
    options.separatePrimaryEmission = true;
    EXPECT_THROW(lf.setOptions(options)); // A shared anchor cannot supply every target's primary emission.
    options.repurposing = false;
    lf.setOptions(options);
    EXPECT(lf.getOptions().separatePrimaryEmission);
    options.representation = "Quilt";
    lf.setOptions(options);
    options.representation = "Disabled";
    EXPECT_THROW(lf.setOptions(options));
}

CPU_TEST(LightFieldDiscreteNominalOptions)
{
    LightField lf;
    LightField::Options o;
    EXPECT_EQ(o.interlacedViewMode, "Continuous");
    EXPECT_EQ(lf.getParams().interlacedViewMode, 0u);
    o.interlacedViewMode = "DiscreteNominal";
    EXPECT_THROW(lf.setOptions(o));
    o.representation = "Quilt";
    EXPECT_THROW(lf.setOptions(o));
    o.representation = "DirectInterlaced";
    for (const char* filter : {"Point", "Box", "Gaussian"})
    {
        o.filter = filter; lf.setOptions(o);
        EXPECT_EQ(lf.getParams().interlacedViewMode, 1u);
        EXPECT_EQ(lf.getOptions().interlacedViewMode, "DiscreteNominal");
    }
    o.neighbors = "JointSpatioAngular"; o.jointNeighborSelection = "Weighted";
    o.repurposing = false; o.jointPoolBuilder = "EPI";
    lf.setOptions(o);
    EXPECT(lf.useEPIPrimaryHit());
    auto bad = o; bad.interlacedViewMode = "Invalid"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.jointPoolBuilder = "EPIDirect"; bad.filter = "Point"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.jointPoolBuilder = "SSAT"; bad.ssatSampler = "PrunedRace"; EXPECT_THROW(lf.setOptions(bad));
    o.interlacedViewMode = "Continuous"; lf.setOptions(o);
    EXPECT_EQ(lf.getParams().interlacedViewMode, 0u);
}

GPU_TEST(LightFieldDiscreteNominal)
{
    for (uint32_t views : {5u, 66u}) for (uint32_t reverse : {0u, 1u})
    for (uint32_t filter : {0u, 1u, 2u}) for (uint32_t boundary : {0u, 1u})
    {
        LFParams p;
        p.representation = 1; p.interlacedViewMode = 1;
        p.frameDim = uint2(1440, 2560); p.viewCount = views;
        p.reverseViews = reverse; p.filter = filter; p.boundary = boundary;
        p.viewSpacing = .018409167f;
        if (filter == 1)
        {
            p.filterRow0 = float3(1, 0, 0); p.filterRow1 = float3(0, 1, 0);
            p.filterRow2 = float3(3.57742967098f, 1.6136962437f, 1);
        }
        if (reverse) { p.filterRow2.x *= -1.f; p.filterRow2.y *= -1.f; }
        setup(ctx, "discreteNominal", p);
        ctx.allocateStructuredBuffer("errors", 8192);
        ctx.runProgram(uint3(8192, 1, 1));
        const auto errors = ctx.readBuffer<uint32_t>("errors");
        for (uint32_t i = 0; i < errors.size(); ++i)
            EXPECT_EQ(errors[i], 0u) << "views=" << views << " reverse=" << reverse << " filter=" << filter
                << " boundary=" << boundary << " sample=" << i;
    }
}

GPU_TEST(LightFieldDiscreteNominalTemporal)
{
    for (uint32_t reverse : {0u, 1u}) for (uint32_t filter : {0u, 1u, 2u})
    {
        LFParams p;
        p.representation = 1; p.interlacedViewMode = 1; p.reverseViews = reverse;
        p.filter = filter; p.frameDim = uint2(1440, 2560);
        setup(ctx, "temporal", p);
        ctx.allocateStructuredBuffer("errors", 8192);
        ctx.runProgram(uint3(8192, 1, 1));
        const auto errors = ctx.readBuffer<uint32_t>("errors");
        EXPECT_EQ(std::accumulate(errors.begin(), errors.end(), 0u), 0u) << "reverse=" << reverse << " filter=" << filter;
    }
}

CPU_TEST(LightFieldQuiltNearestOptions)
{
    LightField lf;
    LightField::Options o;
    EXPECT_EQ(o.interlacedSpatialMode, "Native");
    EXPECT_EQ(lf.getParams().interlacedSpatialMode, 0u);
    o.interlacedSpatialMode = "QuiltNearest";
    EXPECT_THROW(lf.setOptions(o));
    o.representation = "DirectInterlaced";
    EXPECT_THROW(lf.setOptions(o)); // Requires a nominal camera and singleton targets.
    o.interlacedViewMode = "DiscreteNominal";
    EXPECT_THROW(lf.setOptions(o));
    o.repurposing = false;
    lf.setOptions(o);
    EXPECT_EQ(lf.getParams().interlacedSpatialMode, 1u);
    EXPECT(all(lf.getParams().interlacedQuiltDimensions == uint2(4092)));
    auto bad = o; bad.filter = "Box"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.filter = "Gaussian"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.representation = "Quilt"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.interlacedViewMode = "Continuous"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.interlacedSpatialMode = "Invalid"; EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.interlacedQuiltDimensions = uint2(0, 4092); EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.interlacedQuiltDimensions = uint2(4093, 4092); EXPECT_THROW(lf.setOptions(bad));
    bad = o; bad.quiltGrid = uint2(10, 6); EXPECT_THROW(lf.setOptions(bad));
    o.interlacedQuiltDimensions = o.quiltGrid; // One source pixel per view is valid.
    lf.setOptions(o);
    o.interlacedSpatialMode = "Native";
    o.interlacedViewMode = "Continuous";
    o.repurposing = true;
    o.filter = "Gaussian";
    lf.setOptions(o);
    EXPECT_EQ(lf.getParams().interlacedSpatialMode, 0u);
}

namespace
{
ref<Camera> quiltNearestCamera(uint2 dimensions, bool moved)
{
    auto camera = Camera::create();
    camera->setFocalLength(35.f);
    camera->setFrameHeight(24.f);
    camera->setFocalDistance(2.3f);
    camera->setAspectRatio(float(dimensions.x) / float(dimensions.y));
    camera->setPosition(moved ? float3(3.12f, -.98f, 2.03f) : float3(3, -1, 2));
    camera->setTarget(moved ? float3(3.25f, -1.17f, .02f) : float3(3.3f, -1.2f, 0));
    camera->setUpVector(float3(.2f, 1.f, .1f));
    return camera;
}

uint32_t quiltNearestOracleCoordinate(uint32_t pixel, uint32_t tileSize, uint32_t panelSize)
{
    // Match the offline converter's separate NumPy binary32 operations.
    // FP64 arithmetic followed by a volatile binary32 store makes the CPU
    // reference independent of shader reciprocal/FMA contraction choices.
    volatile float centered = float(double(pixel) + .5);
    volatile float product = float(double(centered) * double(tileSize));
    volatile float quotient = float(double(product) / double(panelSize));
    volatile float shifted = float(double(quotient) - .5);
    const float clamped = std::clamp(float(shifted), 0.f, float(tileSize - 1));
    volatile float rounded = float(double(clamped) + .5);
    return std::min(uint32_t(std::floor(rounded)), tileSize - 1);
}

std::vector<uint32_t> quiltNearestOracleAddresses(const LFParams& p)
{
    const uint2 tile = p.interlacedQuiltDimensions / p.quiltGrid;
    std::vector<uint32_t> xs(p.frameDim.x), ys(p.frameDim.y);
    for (uint32_t x = 0; x < p.frameDim.x; ++x) xs[x] = quiltNearestOracleCoordinate(x, tile.x, p.frameDim.x);
    for (uint32_t y = 0; y < p.frameDim.y; ++y) ys[y] = quiltNearestOracleCoordinate(y, tile.y, p.frameDim.y);
    std::vector<uint32_t> ids(size_t(p.frameDim.x) * p.frameDim.y * 3);
    for (uint32_t y = 0; y < p.frameDim.y; ++y)
    {
        volatile float tilted = float(double(3 * y) * double(p.tanTilt));
        for (uint32_t x = 0; x < p.frameDim.x; ++x) for (uint32_t channel = 0; channel < 3; ++channel)
        {
            volatile float sum = float(double(3 * x + channel) + double(tilted));
            volatile float numerator = float(double(sum) - double(p.offset));
            volatile float raw = float(double(numerator) / double(p.lineCount));
            volatile float phase = float(double(raw) - std::floor(double(raw)));
            volatile float scaled = float(double(phase) * double(p.viewCount));
            uint32_t view = std::min(uint32_t(scaled), p.viewCount - 1);
            if (p.reverseViews) view = p.viewCount - 1 - view;
            const uint32_t qx = (view % p.quiltGrid.x) * tile.x + xs[x];
            const uint32_t qy = (p.quiltGrid.y - 1 - view / p.quiltGrid.x) * tile.y + ys[y];
            ids[(size_t(y) * p.frameDim.x + x) * 3 + channel] = qy * p.interlacedQuiltDimensions.x + qx;
        }
    }
    return ids;
}
}

CPU_TEST(LightFieldQuiltNearestCamera)
{
    for (float aspect : {0.f, .8f})
    {
        LightField direct, quilt, native;
        LightField::Options o;
        o.representation = "DirectInterlaced";
        o.interlacedViewMode = "DiscreteNominal";
        o.interlacedSpatialMode = "QuiltNearest";
        o.repurposing = false;
        o.quiltAspectRatio = aspect;
        direct.setOptions(o);
        o.interlacedSpatialMode = "Native";
        native.setOptions(o);
        o.representation = "Quilt";
        o.interlacedViewMode = "Continuous";
        quilt.setOptions(o);
        for (bool moved : {false, true})
        {
            auto panelCamera = quiltNearestCamera(uint2(1440, 2560), moved);
            auto atlasCamera = quiltNearestCamera(uint2(4092), moved);
            direct.beginFrame(uint2(1440, 2560), *panelCamera);
            native.beginFrame(uint2(1440, 2560), *panelCamera);
            quilt.beginFrame(uint2(4092), *atlasCamera);
            EXPECT_EQ(std::memcmp(&direct.getCameraSnapshot(), &quilt.getCameraSnapshot(), sizeof(LFCameraSnapshot)), 0);
            EXPECT(all(native.getCameraSnapshot().u == panelCamera->getData().cameraU));
            direct.endFrame(); native.endFrame(); quilt.endFrame();
        }
    }
}

GPU_TEST(LightFieldQuiltNearestRays)
{
    // The native panel case visits all 11,059,200 channel targets, including
    // every phase bin and boundary. Small odd dimensions exercise different
    // nearest rounding/clamping, including a one-pixel source tile.
    const uint2 panels[] = {uint2(1440, 2560), uint2(17, 19), uint2(13, 17)};
    const uint2 quilts[] = {uint2(4092), uint2(55, 42), uint2(11, 6)};
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    for (uint32_t dimensions = 0; dimensions < 3; ++dimensions) for (uint32_t reverse : {0u, 1u})
    {
        LightField direct, quilt;
        LightField::Options o;
        o.representation = "DirectInterlaced";
        o.interlacedViewMode = "DiscreteNominal";
        o.interlacedSpatialMode = "QuiltNearest";
        o.interlacedQuiltDimensions = quilts[dimensions];
        o.quiltAspectRatio = dimensions == 1 ? .8f : 0.f;
        o.repurposing = false;
        direct.setOptions(o);
        o.representation = "Quilt";
        o.interlacedViewMode = "Continuous";
        o.interlacedSpatialMode = "Native";
        quilt.setOptions(o);
        for (bool moved : {false, true})
        {
            auto panelCamera = quiltNearestCamera(panels[dimensions], moved);
            auto atlasCamera = quiltNearestCamera(quilts[dimensions], moved);
            direct.beginFrame(panels[dimensions], *panelCamera);
            quilt.beginFrame(quilts[dimensions], *atlasCamera);
            if (!moved) { direct.endFrame(); quilt.endFrame(); }
        }
        ctx.createProgram(kShader, "quiltNearestRays", sg->getDefines(), SlangCompilerFlags::FloatingPointModePrecise);
        direct.bindShaderData(ctx["gLF"]);
        quilt.bindShaderData(ctx["gQuilt"]);
        LFParams p = direct.getParams();
        p.reverseViews = reverse;
        ctx["gLF"]["params"].setBlob(p);
        const auto sourceIDs = quiltNearestOracleAddresses(p);
        ctx["quiltNearestSourceIDs"] = ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t), uint32_t(sourceIDs.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, sourceIDs.data());
        // The saved source quilt uses ordinary view order. Only the converter
        // reverses its selected camera index, not the source quilt itself.
        sg->bindShaderData(ctx.vars().getRootVar());
        ctx.allocateStructuredBuffer("errors", 8192);
        ctx.allocateStructuredBuffer("quiltNearestFirstFailure", 8192);
        ctx.runProgram(uint3(8192, 1, 1));
        const auto errors = ctx.readBuffer<uint32_t>("errors");
        const auto firstFailures = ctx.readBuffer<uint32_t>("quiltNearestFirstFailure");
        for (uint32_t i = 0; i < errors.size(); ++i)
            EXPECT_EQ(errors[i], 0u) << "dimensions=" << dimensions << " reverse=" << reverse << " lane=" << i
                << " first target=" << firstFailures[i];
    }
}

CPU_TEST(LightFieldPrimarySamplingOptions)
{
    LightField lf;
    LightField::Options options;
    EXPECT_EQ(options.primarySampling, "Independent");
    options.primarySampling = "GaussianLHS4";
    EXPECT_THROW(lf.setOptions(options));
    options.representation = "DirectInterlaced";
    options.filter = "Gaussian";
    options.repurposing = false;
    lf.setOptions(options);
    EXPECT_EQ(lf.getOptions().primarySampling, "GaussianLHS4");
    auto bad = options; bad.filter = "Point";
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.repurposing = true;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.primarySampling = "Unknown";
    EXPECT_THROW(lf.setOptions(bad));
}

CPU_TEST(LightFieldEPIDirectOptions)
{
    LightField lf;
    LightField::Options options;
    EXPECT_EQ(options.jointPoolBuilder, "Analytic");
    options.representation = "DirectInterlaced";
    options.repurposing = false;
    options.neighbors = "JointSpatioAngular";
    options.jointNeighborSelection = "Weighted";
    options.jointPoolBuilder = "EPIDirect";
    for (uint32_t rounds : {1u, 2u, 3u})
    for (uint32_t neighbors : {3u, 6u})
    {
        options.rounds = rounds;
        options.epiNeighbors = neighbors;
        lf.setOptions(options);
        EXPECT(lf.useEPIPrimaryHit());
        EXPECT_EQ(lf.getOptions().epiNeighbors, neighbors);
    }
    EXPECT_EQ(lf.getOptions().epiDirectViewRadius, 4.f);
    EXPECT_EQ(lf.getOptions().epiDirectResidualRadius, 8.f);
    EXPECT_EQ(lf.getOptions().epiDirectMaxTries, 4u);
    EXPECT_EQ(lf.getOptions().epiDirectStratifiedTries, 2u);
    EXPECT(lf.getOptions().epiDirectOccupiedPeriods);
    options.epiDirectOccupiedPeriods = false;
    lf.setOptions(options);
    EXPECT(!lf.getOptions().epiDirectOccupiedPeriods);
    EXPECT(!lf.getOptions().epiDirectEnumeration);
    options.epiDirectEnumeration = true;
    lf.setOptions(options);
    EXPECT(lf.getOptions().epiDirectEnumeration);
    EXPECT(!lf.getOptions().epiDirectIntervalRanks);
    auto ranked = options; ranked.epiDirectIntervalRanks = true;
    EXPECT_THROW(lf.setOptions(ranked));
    ranked.epiDirectEnumeration = false;
    lf.setOptions(ranked);
    EXPECT(lf.getOptions().epiDirectIntervalRanks);
    auto wrongBuilder = ranked; wrongBuilder.jointPoolBuilder = "EPI";
    EXPECT_THROW(lf.setOptions(wrongBuilder));
    EXPECT(!lf.getOptions().epiDirectCellEnumeration);
    auto cells = options; cells.epiDirectCellEnumeration = true;
    EXPECT_THROW(lf.setOptions(cells)); // Enumeration and cells are mutually exclusive.
    cells.epiDirectEnumeration = false;
    lf.setOptions(cells);
    EXPECT(lf.getOptions().epiDirectCellEnumeration);
    {
        auto wide=cells;wide.epiDirectViewRadius=16.f;wide.epiRowRadius=20u;wide.epiDirectResidualRadius=1.f/3.f;
        wide.rounds=3;wide.epiDirectSpatialRounds=2;wide.randomDiskSampling="SameViewTableR10";
        wide.spatialNeighbors=6;wide.epiNeighbors=6;wide.reuseSchedule="Direct";
        lf.setOptions(wide);
        wide.epiRowRadius=21;EXPECT_THROW(lf.setOptions(wide));
        wide.epiRowRadius=20;wide.epiDirectRandomOrder=true;EXPECT_THROW(lf.setOptions(wide));
        wide.epiDirectRandomOrder=false;wide.epiDirectCellEnumeration=false;EXPECT_THROW(lf.setOptions(wide));
        lf.setOptions(cells);
    }
    EXPECT(!lf.getOptions().epiDirectRandomOrder);
    auto randomOrder = cells; randomOrder.epiDirectRandomOrder = true;
    lf.setOptions(randomOrder);
    EXPECT(lf.getOptions().epiDirectRandomOrder);
    randomOrder.epiDirectCellEnumeration = false;
    EXPECT_THROW(lf.setOptions(randomOrder));
    lf.setOptions(cells);
    cells.epiDirectIntervalRanks = true;
    EXPECT_THROW(lf.setOptions(cells));
    cells.epiDirectIntervalRanks = false;
    cells.jointPoolBuilder = "EPI";
    EXPECT_THROW(lf.setOptions(cells));
    auto bad = options; bad.filter = "Gaussian";
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.filter = "Box";
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.repurposing = true;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.epiGuidance = "Nominal";
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.epiCompatibilityAlpha = 0.5f;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.ssatCompatibility = "PositionNormal";
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.rounds = 4;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.epiDirectMaxTries = 0;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.epiDirectMaxTries = 33;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.epiDirectStratifiedTries = options.epiDirectMaxTries + 1;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.epiDirectViewRadius = 0.f;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.epiDirectViewRadius = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.epiDirectResidualRadius = -1.f;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.epiDirectResidualRadius = std::numeric_limits<float>::infinity();
    EXPECT_THROW(lf.setOptions(bad));
    options.epiGuidance = "PrimaryHit";
    options.epiDirectStratifiedTries = 0;
    options.epiDirectResidualRadius = 0.f;
    lf.setOptions(options);
    EXPECT(lf.useEPIPrimaryHit());
    options.epiNeighbors = 0;
    lf.setOptions(options);
    EXPECT(!lf.useEPIPrimaryHit());
}

CPU_TEST(LightFieldAnchorRGBCopyOptions)
{
    LightField lf;
    LightField::Options options;
    options.representation = "DirectInterlaced";
    options.repurposingMode = "AnchorRGBCopy";
    options.neighbors = "RandomScreenDisk";
    options.angularNeighbors = 0;
    options.randomDiskSampling = "SingleView";
    options.randomDiskGeometry = "SingleView";
    options.rounds = 3;
    lf.setOptions(options);
    auto bad = options; bad.filter = "Gaussian";
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.repurposing = false;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.compactAnchorTracing = false;
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.initialRISTarget = "Channel";
    EXPECT_THROW(lf.setOptions(bad));
    bad = options; bad.representation = "Quilt";
    EXPECT_THROW(lf.setOptions(bad));
    options.repurposingMode = "AnchorRGBShift";
    lf.setOptions(options);
    bad = options; bad.filter = "Box";
    EXPECT_THROW(lf.setOptions(bad));
}

CPU_TEST(LightFieldOptions)
{
    LightField lf;
    EXPECT(!lf.enabled());
    LightField::Options opts;
    opts.representation = "DirectInterlaced";
    lf.setOptions(opts);
    EXPECT(lf.enabled());
    EXPECT_EQ(lf.getParams().filter, 0u);
    EXPECT_EQ(lf.getOptions().initialRISTarget, "Luminance");
    auto channelRIS = opts;
    channelRIS.initialRISTarget = "Channel";
    EXPECT_THROW(lf.setOptions(channelRIS)); // Shared anchors are not part of this mode.
    channelRIS.repurposing = false;
    lf.setOptions(channelRIS);
    EXPECT_EQ(lf.getOptions().initialRISTarget, "Channel");
    channelRIS.representation = "Quilt";
    EXPECT_THROW(lf.setOptions(channelRIS));
    channelRIS = opts;
    channelRIS.initialRISTarget = "Unknown";
    EXPECT_THROW(lf.setOptions(channelRIS));
    auto weighted = opts;
    weighted.jointNeighborSelection = "Weighted";
    EXPECT_THROW(lf.setOptions(weighted)); // No silent effect on non-joint neighborhoods.
    weighted.neighbors = "JointSpatioAngular";
    weighted.repurposing = false;
    lf.setOptions(weighted);
    EXPECT_EQ(lf.getOptions().jointNeighborSelection, "Weighted");
    auto ssat = weighted;
    ssat.jointPoolBuilder = "SSAT";
    lf.setOptions(ssat);
    EXPECT_EQ(lf.getOptions().ssatGatherRadius, 1u);
    auto u2 = ssat;
    u2.ssatSampler = "PrunedRace";
    u2.ssatPrunedViewCutoff = 2;
    lf.setOptions(u2);
    EXPECT_EQ(lf.getOptions().ssatPrunedViewCutoff, 2u);
    u2.ssatPrunedViewCutoff = 3;
    EXPECT_THROW(lf.setOptions(u2));
    u2.ssatPrunedViewCutoff = 2;
    u2.ssatSampler = "Envelope";
    EXPECT_THROW(lf.setOptions(u2));
    for (const char* sampler : {"PrunedRace", "Envelope"})
    {
        auto optimized = ssat; optimized.ssatSampler = sampler;
        lf.setOptions(optimized);
        EXPECT_EQ(lf.getOptions().ssatSampler, sampler);
        optimized.ssatGatherRadius = 2;
        EXPECT_THROW(lf.setOptions(optimized));
        optimized = ssat; optimized.ssatSampler = sampler; optimized.ssatAngularSigma = 1.f;
        EXPECT_THROW(lf.setOptions(optimized));
        optimized = ssat; optimized.ssatSampler = sampler; optimized.jointPoolBuilder = "Indexed";
        EXPECT_THROW(lf.setOptions(optimized));
    }
    ssat.repurposing = true;
    EXPECT_THROW(lf.setOptions(ssat));
    ssat.repurposing = false;
    ssat.jointNeighborSelection = "RankedPool";
    EXPECT_THROW(lf.setOptions(ssat));
    ssat.jointNeighborSelection = "Weighted";
    ssat.ssatGatherRadius = 8;
    EXPECT_THROW(lf.setOptions(ssat));
    ssat.ssatGatherRadius = 1;
    ssat.ssatSpatialSigma = 0.f;
    EXPECT_THROW(lf.setOptions(ssat));
    ssat.ssatSpatialSigma = 3.f;
    ssat.epiGuided = false;
    EXPECT_THROW(lf.setOptions(ssat));
    weighted.jointNeighborSelection = "Unknown";
    EXPECT_THROW(lf.setOptions(weighted));
    auto disk = opts;
    disk.neighbors = "RandomScreenDisk";
    EXPECT_THROW(lf.setOptions(disk));
    disk.repurposing = false;
    EXPECT_THROW(lf.setOptions(disk)); // Explicitly separate from angular settings.
    disk.angularNeighbors = 0;
    disk.spatialNeighbors = 6;
    lf.setOptions(disk);
    disk.randomDiskGuiding = "PositionNormal";
    lf.setOptions(disk);
    disk.randomDiskCandidates = 5;
    EXPECT_THROW(lf.setOptions(disk));
    disk.randomDiskCandidates = 33;
    EXPECT_THROW(lf.setOptions(disk));
    disk.randomDiskCandidates = 32;
    lf.setOptions(disk);
    disk.neighbors = "SpatialOnly";
    EXPECT_THROW(lf.setOptions(disk));
    disk.neighbors = "RandomScreenDisk";
    disk.repurposing = true;
    lf.setOptions(disk);
    disk.repurposing = false;
    disk.spatialRadius = 257.f;
    EXPECT_THROW(lf.setOptions(disk));
    disk.spatialRadius = 4.f;
    auto singleView = disk;
    singleView.randomDiskGuiding = "None";
    singleView.randomDiskSampling = "SingleView";
    singleView.randomDiskGeometry = "SingleView";
    lf.setOptions(singleView);
    singleView.neighborDiagnosticSamples = 6435;
    lf.setOptions(singleView);
    singleView.filter = "Gaussian";
    EXPECT_THROW(lf.setOptions(singleView));
    singleView.filter = "Point";
    singleView.repurposing = true;
    EXPECT_THROW(lf.setOptions(singleView));
    singleView.repurposing = false;
    singleView.randomDiskSampling = "Distinct";
    EXPECT_THROW(lf.setOptions(singleView));
    disk.representation = "Quilt";
    EXPECT_THROW(lf.setOptions(disk));
    opts.representation = "Quilt";
    EXPECT_THROW(lf.setOptions(opts));
    opts.repurposing = false;
    lf.setOptions(opts);
    opts.rounds = 2;
    EXPECT_THROW(lf.setOptions(opts));
    opts.rounds = 1;
    opts.filter = "Unknown";
    EXPECT_THROW(lf.setOptions(opts));
}

GPU_TEST(LightFieldJointNeighborDraw)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0");
    // LFNeighborhood also declares geometry search methods. Supply a real
    // empty scene's definitions while the draw-only entry uses no scene data.
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines());
    ctx.createProgram("Tests/Rendering/LFNeighborDrawTests.cs.slang", "main", defines, SlangCompilerFlags::FloatingPointModePrecise);
    ctx.allocateStructuredBuffer("result", 4096);
    ctx.runProgram(uint3(4096, 1, 1));
    const auto data = ctx.readBuffer<uint4>("result");
    uint32_t changed = 0;
    uint32_t histogram[25] = {};
    for (auto value : data)
    {
        EXPECT_EQ(value.x, 0u);
        EXPECT_EQ(value.w, 19u);
        changed += value.y > 0;
        if (value.z < 25) ++histogram[value.z];
    }
    EXPECT_GT(changed, 4000u);
    for (auto count : histogram) { EXPECT_GT(count, 90u); EXPECT_LT(count, 240u); }
}

GPU_TEST(LightFieldRandomScreenDisk)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFRandomDiskTests.cs.slang", "main", sg->getDefines());
    struct Case { uint2 dimensions; uint destination; float radius; uint trials; };
    const Case cases[] = {
        {{15, 9}, (4 * 15 + 7) * 3 + 1, 1.f, 65536},
        {{15, 9}, 0, 4.f, 32768},
        {{1, 1}, 1, 16.f, 4096}, // Exhausted disk; bounded completion is exercised.
        {{5, 2}, 29, 2.5f, 8192},
        {{1440, 2560}, 3 * (1439 + 2559 * 1440) + 2, 16.f, 8192},
        {{15, 9}, 5, .1f, 64},
    };
    for (const auto& c : cases)
    {
        auto offsets = LightField::buildScreenDiskOffsets(c.radius);
        const uint32_t offsetCount = uint32_t(offsets.size());
        std::set<uint32_t> eligible;
        for (auto offset : offsets)
        {
            const int width = int(c.dimensions.x * 3);
            const int x = int(c.destination % width) + offset.x;
            const int y = int(c.destination / width) + offset.y;
            if (x >= 0 && x < width && y >= 0 && y < int(c.dimensions.y)) eligible.insert(uint32_t(y * width + x));
            EXPECT(double(offset.x * offset.x + 9 * offset.y * offset.y) <= 9.0 * c.radius * c.radius);
        }
        EXPECT(!(eligible.count(c.destination) != 0));
        if (offsets.empty()) offsets.emplace_back(0, 0);
        auto buffer = ctx.getDevice()->createStructuredBuffer(sizeof(int2), uint32_t(offsets.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, offsets.data());
        ctx.vars().getRootVar()["disk"]["offsets"] = buffer;
        ctx.vars().getRootVar()["disk"]["count"] = offsetCount;
        ctx.vars().getRootVar()["disk"]["dimensions"] = c.dimensions;
        ctx.vars().getRootVar()["destination"] = c.destination;
        ctx.vars().getRootVar()["requested"] = 6u;
        ctx.vars().getRootVar()["guided"] = 0u;
        ctx.allocateStructuredBuffer("result", 16 * c.trials);
        ctx.runProgram(uint3(c.trials, 1, 1));
        const auto values = ctx.readBuffer<uint32_t>("result");
        std::map<uint32_t, uint32_t> first;
        std::map<uint64_t, uint32_t> pairs;
        const size_t count = std::min<size_t>(6, eligible.size());
        for (uint32_t trial = 0; trial < c.trials; ++trial)
        {
            std::set<uint32_t> chosen;
            for (uint32_t i = 0; i < 16; ++i)
            {
                const uint32_t id = values[16 * trial + i];
                if (i < count) { EXPECT((eligible.count(id) != 0)); EXPECT(chosen.insert(id).second); }
                else EXPECT_EQ(id, ~0u);
            }
            if (count > 0) ++first[values[16 * trial]];
            if (count > 1) ++pairs[(uint64_t(values[16 * trial]) << 32) | values[16 * trial + 1]];
        }
        // Distribution oracle over all eligible choices, including ordered pairs
        // on the small full disk and on the exhausted two-choice panel.
        if (!eligible.empty())
        {
            const double expected = double(c.trials) / eligible.size();
            const double tolerance = 7.0 * std::sqrt(expected) + 2.0;
            for (auto id : eligible) EXPECT(std::abs(double(first[id]) - expected) < tolerance);
        }
        if (count > 1 && eligible.size() <= 8)
        {
            const double expected = double(c.trials) / (eligible.size() * (eligible.size() - 1));
            for (auto a : eligible) for (auto b : eligible) if (a != b)
                EXPECT(std::abs(double(pairs[(uint64_t(a) << 32) | b]) - expected) < 7.0 * std::sqrt(expected) + 2.0);
        }
    }
}

GPU_TEST(LightFieldSingleViewDisk)
{
    const float2 offsets[] = {{0,0}, {.25f,0}, {.25f,0}, {-1,0}, {0,-1}, {1,0}, {0,1}, {-.25f,.5f}};
    auto texture = ctx.getDevice()->createTexture1D(8, ResourceFormat::RG32Float, 1, 1, offsets);
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    const auto expected = [](uint id, float2 delta) {
        int x = int(id % 9) + int(delta.x * 3.f * 2.f);
        int y = int(id / 9) + int(delta.y * 2.f);
        return x < 0 || x >= 9 || y < 0 || y >= 3 ? ~0u : uint(y * 9 + x);
    };
    for (uint destination : {0u, 13u, 26u})
    {
        ctx.createProgram("Tests/Rendering/LFRandomDiskTests.cs.slang", "singleViewChecks", sg->getDefines());
        auto root = ctx.vars().getRootVar();
        root["disk"]["singleViewOffsets"] = texture;
        root["disk"]["dimensions"] = uint2(3, 3);
        root["disk"]["singleViewRadius"] = 2.f;
        root["destination"] = destination;
        ctx.allocateStructuredBuffer("result", 16);
        ctx.runProgram(uint3(1, 1, 1));
        auto values = ctx.readBuffer<uint32_t>("result");
        for (uint i = 0; i < 8; ++i) EXPECT_EQ(values[i], expected(destination, offsets[i]));
        const uint gates[] = {1,1,0,1,0,0,0,1};
        for (uint i = 0; i < 8; ++i) EXPECT_EQ(values[8+i], gates[i]);
        ctx.createProgram("Tests/Rendering/LFRandomDiskTests.cs.slang", "singleViewProposals", sg->getDefines());
        root = ctx.vars().getRootVar();
        root["disk"]["singleViewOffsets"] = texture;
        root["disk"]["singleViewOffsetCount"] = 8u;
        root["disk"]["dimensions"] = uint2(3, 3);
        root["disk"]["singleViewRadius"] = 2.f;
        root["destination"] = destination;
        root["requested"] = 6u;
        ctx.allocateStructuredBuffer("result", 17 * 2048);
        ctx.runProgram(uint3(2048, 1, 1));
        values = ctx.readBuffer<uint32_t>("result");
        for (uint n = 0; n < 2048; ++n)
            for (uint i = 0; i < 16; ++i)
                EXPECT_EQ(values[17*n+i+1], i < 6 ? expected(destination, offsets[(values[17*n]+i)&7u]) : ~0u);
    }
}

GPU_TEST(LightFieldGuidedRandomScreenDisk)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    ctx.createProgram("Tests/Rendering/LFRandomDiskTests.cs.slang", "main", sg->getDefines(),
        SlangCompilerFlags::FloatingPointModePrecise);
    auto offsets = LightField::buildScreenDiskOffsets(1.f);
    auto offsetBuffer = ctx.getDevice()->createStructuredBuffer(sizeof(int2), uint32_t(offsets.size()),
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, offsets.data());
    struct Hit { float3 positionW; float3 normalW; };
    const Hit hits[3] = {
        {{0.f, 0.f, 0.f}, {0.f, 0.f, 1.f}},
        {{0.f, 0.f, 0.f}, {0.f, 0.f, 1.f}},
        {{0.5f, 0.f, 0.f}, {0.f, 0.f, 1.f}},
    };
    auto hitBuffer = ctx.getDevice()->createStructuredBuffer(sizeof(Hit), 3,
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, hits);
    auto root = ctx.vars().getRootVar();
    root["disk"]["offsets"] = offsetBuffer;
    root["disk"]["count"] = uint32_t(offsets.size());
    root["disk"]["dimensions"] = uint2(1, 1);
    root["disk"]["compatibilityHits"] = hitBuffer;
    root["disk"]["candidateCount"] = 2u;
    root["disk"]["earlyStop"] = false;
    root["disk"]["normalPower"] = 8.f;
    root["destination"] = 1u;
    root["requested"] = 1u;
    root["guided"] = 1u;
    root["targetRadius"] = 1.f;
    constexpr uint32_t trials = 8192;
    ctx.allocateStructuredBuffer("result", 16 * trials);
    ctx.runProgram(uint3(trials, 1, 1));
    const auto values = ctx.readBuffer<uint32_t>("result");
    uint32_t selectedZero = 0;
    for (uint32_t trial = 0; trial < trials; ++trial)
    {
        const uint32_t chosen = values[16 * trial];
        EXPECT(chosen == 0u || chosen == 2u);
        selectedZero += uint32_t(chosen == 0u);
        for (uint32_t slot = 1; slot < 16; ++slot) EXPECT_EQ(values[16 * trial + slot], ~0u);
    }
    // A-ES over weights 1 and exp(-0.5) selects target 0 with probability 0.62246.
    EXPECT_GT(selectedZero, 0.59 * trials);
    EXPECT_LT(selectedZero, 0.66 * trials);
    root["requested"] = 2u;
    ctx.runProgram(uint3(1024, 1, 1));
    const auto pairs = ctx.readBuffer<uint32_t>("result");
    for (uint32_t trial = 0; trial < 1024; ++trial)
    {
        EXPECT(pairs[16 * trial] == 0u || pairs[16 * trial] == 2u);
        EXPECT_EQ(pairs[16 * trial] + pairs[16 * trial + 1], 2u);
        for (uint32_t slot = 2; slot < 16; ++slot) EXPECT_EQ(pairs[16 * trial + slot], ~0u);
    }
    const Hit edgeHits[3] = {
        hits[0], hits[1], {{0.5f, 0.f, 0.f}, {0.f, 0.f, -1.f}},
    };
    auto edgeBuffer = ctx.getDevice()->createStructuredBuffer(sizeof(Hit), 3,
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, edgeHits);
    root["disk"]["compatibilityHits"] = edgeBuffer;
    root["disk"]["earlyStop"] = true;
    root["requested"] = 1u;
    ctx.runProgram(uint3(1024, 1, 1));
    const auto edgeSingles = ctx.readBuffer<uint32_t>("result");
    for (uint32_t trial = 0; trial < 1024; ++trial) EXPECT_EQ(edgeSingles[16 * trial], 0u);
    root["requested"] = 2u;
    ctx.runProgram(uint3(1024, 1, 1));
    const auto edgePairs = ctx.readBuffer<uint32_t>("result");
    for (uint32_t trial = 0; trial < 1024; ++trial)
    {
        EXPECT_EQ(edgePairs[16 * trial], 0u);
        EXPECT_EQ(edgePairs[16 * trial + 1], 2u);
    }
}

GPU_TEST(LightFieldNativeAddressing)
{
    for (uint32_t mode : {1u, 2u})
    {
        LFParams p;
        p.representation = mode;
        p.frameDim = mode == 1 ? uint2(1440, 2560) : uint2(4092, 4092);
        setup(ctx, "addressing", p);
        ctx.allocateStructuredBuffer("errors", 8192);
        ctx.runProgram(uint3(8192, 1, 1));
        auto errors = ctx.readBuffer<uint32_t>("errors");
        EXPECT_EQ(std::accumulate(errors.begin(), errors.end(), 0u), 0u);
    }
}

void testLightFieldAnalyticJointPool(GPUUnitTestContext& ctx, bool weighted)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0");
    defines.add("LF_WEIGHTED_JOINT", weighted ? "1" : "0");
    defines.add("LF_REUSE_SLOTS", "6");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines());
    auto camera = Camera::create();
    uint32_t nonempty = 0;
    for (auto dim : {uint2(65, 17), uint2(1440, 3), uint2(13, 2560)})
    for (bool repurpose : {false, true}) for (bool reverse : {false, true})
    {
        LightField lf;
        LightField::Options options;
        options.representation = "DirectInterlaced";
        options.repurposing = repurpose;
        lf.setOptions(options);
        lf.beginFrame(dim, *camera);
        std::vector<LFGroup> groups;
        std::vector<uint32_t> targets, offsets, indices;
        lf.buildGroups(groups, targets);
        auto p = lf.getParams();
        p.reverseViews = reverse;
        if (reverse) for (auto& group : groups) group.view = p.viewCount - 1 - group.view;
        uint2 cells;
        lf.buildGroupIndex(groups, cells, offsets, indices);
        auto cachedCoordinates = ctx.getDevice()->createStructuredBuffer(sizeof(float3), lf.targetCount(),
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        ctx.createProgram("Tests/Rendering/LFAnalyticNeighborTests.cs.slang", "initializeCoordinates", defines,
            SlangCompilerFlags::FloatingPointModePrecise);
        ctx["gNeighbors"]["lf"]["params"].setBlob(p);
        ctx["gTargetCount"] = lf.targetCount();
        ctx["coordinateOutput"] = cachedCoordinates;
        ctx.runProgram(uint3(lf.targetCount(), 1, 1));
        ctx.createProgram("Tests/Rendering/LFAnalyticNeighborTests.cs.slang", "main", defines,
            SlangCompilerFlags::FloatingPointModePrecise);
        auto var = ctx["gNeighbors"];
        var["lf"]["params"].setBlob(p);
        var["groups"] = ctx.getDevice()->createStructuredBuffer(sizeof(LFGroup), uint32_t(groups.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, groups.data());
        auto buffer = [&](const std::vector<uint32_t>& data) {
            return ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t), uint32_t(data.size()),
                ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
        };
        var["targetGroups"] = buffer(targets);
        var["offsets"] = buffer(offsets);
        var["indices"] = buffer(indices);
        var["cachedGuidance"] = cachedCoordinates;
        var["useCachedCoordinates"] = false; // Independent direct-calibration reference.
        var["cells"] = cells;
        var["anchorWeights"] = float3(1.f, 3.f, 7.f);
        ctx["gGroupCount"] = uint32_t(groups.size());
        ctx["gTargetCount"] = lf.targetCount();
        ctx.allocateStructuredBuffer("result", 128);
        ctx.runProgram(uint3(128, 1, 1));
        for (auto value : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(value.x, 0u); // Exhaustive complete-group score oracle.
            EXPECT_EQ(value.y, 0u); // Existing indexed traversal, independently.
            EXPECT_EQ(value.z, 0u); // Selected slots and RNG advancement.
            nonempty += value.w > 0;
        }
    }
    EXPECT_GT(nonempty, 256u);
}

GPU_TEST(LightFieldAnalyticJointPool) { testLightFieldAnalyticJointPool(ctx, false); }
GPU_TEST(LightFieldWeightedJointPool) { testLightFieldAnalyticJointPool(ctx, true); }

GPU_TEST(LightFieldSSATQueries)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0");
    defines.add("LF_WEIGHTED_JOINT", "1");
    defines.add("LF_SSAT_JOINT", "1");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines());
    auto camera = Camera::create();
    uint32_t selected = 0;
    const uint2 dimensions[] = {uint2(23, 11), uint2(65, 3), uint2(1, 1), uint2(13, 17)};
    for (uint32_t config = 0; config < 4; ++config) for (bool reverse : {false, true})
    {
        LightField lf;
        LightField::Options options;
        options.representation = "DirectInterlaced";
        options.repurposing = false;
        lf.setOptions(options); lf.beginFrame(dimensions[config], *camera);
        auto p = lf.getParams(); p.reverseViews = reverse;
        defines.add("LF_REUSE_SLOTS", config == 0 ? "1" : "6");
        defines.add("LF_WEIGHTED_ROUNDS", config == 0 ? "1" : "3");
        defines.add("LF_WEIGHTED_MULTIROUND", config == 0 ? "0" : "1");
        ctx.createProgram("Tests/Rendering/LFSSATTests.cs.slang", "main", defines, SlangCompilerFlags::FloatingPointModePrecise);
        auto n = ctx["gNeighbors"];
        n["lf"]["params"].setBlob(p);
        n["useCachedCoordinates"] = false;
        n["ssatGatherRadius"] = config == 2 ? 0u : config == 3 ? 7u : 1u;
        n["ssatSpatialSigma"] = 3.f; n["ssatAngularSigma"] = .5f;
        // Deliberately no index, group or guidance buffers: SSAT has no lookup dependency.
        ctx["gTargetCount"] = lf.targetCount();
        ctx.allocateStructuredBuffer("result", 48);
        ctx.runProgram(uint3(48, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u) << "window/dedup config=" << config;
            EXPECT_EQ(v.y, 0u) << "kernel config=" << config;
            EXPECT_EQ(v.z, 0u) << "selected IDs config=" << config;
            selected += v.w;
        }
    }
    EXPECT_GT(selected, 100u);
}

GPU_TEST(LightFieldSSATPruned)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0"); defines.add("LF_WEIGHTED_JOINT", "1");
    defines.add("LF_SSAT_JOINT", "1"); defines.add("LF_WEIGHTED_MULTIROUND", "1");
    defines.add("LF_REUSE_SLOTS", "6");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines());
    const char* file = "Tests/Rendering/LFSSATOptimizedTests.cs.slang";
    auto camera = Camera::create();
    const float sigmas[] = {3.f, 3.f, 3.f, 3.f, .01f, .25f, 32.f, 1.f};
    for (uint32_t config = 0; config < 8; ++config)
    {
        LightField lf;
        LightField::Options options; options.representation = "DirectInterlaced"; options.repurposing = false;
        lf.setOptions(options);
        lf.beginFrame(config < 2 || config >= 4 ? uint2(1440, 2560) : config == 2 ? uint2(65, 33) : uint2(1, 1), *camera);
        auto p = lf.getParams(); p.reverseViews = config & 1u;
        defines.add("LF_WEIGHTED_ROUNDS", config == 7 ? "8" : config & 1u ? "3" : "1");
        defines.add("LF_REUSE_SLOTS", config == 5 ? "1" : config == 6 ? "16" : "6");
        ctx.createProgram(file, "pruned", defines, SlangCompilerFlags::FloatingPointModePrecise);
        auto n = ctx["gNeighbors"];
        n["lf"]["params"].setBlob(p); n["useCachedCoordinates"] = false;
        n["ssatGatherRadius"] = 1u; n["ssatSpatialSigma"] = sigmas[config]; n["ssatAngularSigma"] = .5f;
        ctx["gTargetCount"] = lf.targetCount();
        ctx.allocateStructuredBuffer("result", 1024);
        ctx.runProgram(uint3(1024, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u) << "lost positive component, config=" << config;
            EXPECT_EQ(v.y, 0u) << "ordered selected IDs, config=" << config;
            EXPECT_EQ(v.w, 0u) << "weight/upper-bound arithmetic, config=" << config;
        }
        if (config < 2)
        {
            ctx.createProgram(file, "calibrationCertificate", defines, SlangCompilerFlags::FloatingPointModePrecise);
            ctx["gNeighbors"]["lf"]["params"].setBlob(p); ctx["gTargetCount"] = lf.targetCount();
            const uint32_t zeros[4] = {};
            auto certificate = ctx.getDevice()->createBuffer(16, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
                MemoryType::DeviceLocal, zeros);
            ctx["certificate"] = certificate;
            ctx.runProgram(uint3(65536, div_round_up(lf.targetCount(), 65536u), 1));
            uint32_t values[4]; certificate->getBlob(values, 0, sizeof(values));
            EXPECT_EQ(values[1], 0u); EXPECT_EQ(values[2], 0u);
            float error; std::memcpy(&error, values, sizeof(float));
            logInfo("SSAT native inverse maximum error: {} subpixels", error);
        }
    }
}

GPU_TEST(LightFieldSSATUniformPruned)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0"); defines.add("LF_WEIGHTED_JOINT", "1");
    defines.add("LF_SSAT_JOINT", "1"); defines.add("LF_WEIGHTED_MULTIROUND", "1");
    defines.add("LF_REUSE_SLOTS", "6");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines());
    const char* file = "Tests/Rendering/LFSSATOptimizedTests.cs.slang";
    auto camera = Camera::create();
    const float sigmas[] = {3.f, 3.f, 3.f, 3.f, .01f, .25f, 32.f, 1.f};
    defines.add("LF_SSAT_UNIFORM", "1");
    for (uint32_t step : {1u, 3u}) for (uint32_t cutoff : {2u, 6u}) for (uint32_t fast : {0u, 1u})
    for (uint32_t config = 0; config < 8; ++config)
    {
        LightField lf;
        LightField::Options options; options.representation = "DirectInterlaced"; options.repurposing = false;
        lf.setOptions(options);
        lf.beginFrame(config < 2 || config >= 4 ? uint2(1440, 2560) : config == 2 ? uint2(65, 33) : uint2(1, 1), *camera);
        auto p = lf.getParams(); p.reverseViews = config & 1u;
        defines.add("LF_WEIGHTED_ROUNDS", config == 7 ? "8" : config & 1u ? "3" : "1");
        defines.add("LF_REUSE_SLOTS", config == 5 ? "1" : config == 6 ? "16" : "6");
        defines.add("LF_SSAT_UNIFORM_STEP", std::to_string(step));
        defines.add("LF_SSAT_UNIFORM_CUTOFF", std::to_string(cutoff));
        defines.add("LF_SSAT_UNIFORM_FAST", std::to_string(fast));
        ctx.createProgram(file, "pruned", defines, SlangCompilerFlags::FloatingPointModePrecise);
        auto n = ctx["gNeighbors"];
        n["lf"]["params"].setBlob(p); n["useCachedCoordinates"] = false;
        n["ssatGatherRadius"] = 1u; n["ssatSpatialSigma"] = sigmas[config]; n["ssatAngularSigma"] = .5f;
        ctx["gTargetCount"] = lf.targetCount();
        ctx.allocateStructuredBuffer("result", 1024);
        ctx.runProgram(uint3(1024, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u) << "lost positive component, config=" << config;
            EXPECT_EQ(v.y, 0u) << "ordered selected IDs, config=" << config;
            EXPECT_EQ(v.w, 0u) << "weight/upper-bound arithmetic, config=" << config;
        }

    }
}

GPU_TEST(LightFieldSSATCompatibilityPruned)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0"); defines.add("LF_WEIGHTED_JOINT", "1");
    defines.add("LF_SSAT_JOINT", "1"); defines.add("LF_SSAT_PRUNED", "1");
    defines.add("LF_WEIGHTED_MULTIROUND", "1"); defines.add("LF_WEIGHTED_ROUNDS", "3");
    defines.add("LF_REUSE_SLOTS", "6"); defines.add("LF_COMPATIBILITY_PRUNED", "1");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines());
    const char* file = "Tests/Rendering/LFSSATOptimizedTests.cs.slang";
    auto camera = Camera::create();
    LightField lf;
    LightField::Options options; options.representation = "DirectInterlaced"; options.repurposing = false;
    lf.setOptions(options); lf.beginFrame(uint2(65, 33), *camera);
    struct CompatibilityHit { float3 positionW; float3 normalW; };
    static_assert(sizeof(CompatibilityHit) == sizeof(float) * 6);
    std::vector<CompatibilityHit> hits(lf.targetCount());
    for (uint32_t id = 0; id < lf.targetCount(); ++id)
    {
        uint32_t x = id % (3u * 65u), y = id / (3u * 65u);
        hits[id].positionW = float3(0.01f * x, 0.02f * y, 1.f + 0.02f * float(id % 11u));
        hits[id].normalW = id % 31u == 0u ? float3(0) : x % 7u == 0u ? float3(0, 1, 0) : float3(0, 0, 1);
    }
    auto hitBuffer = ctx.getDevice()->createStructuredBuffer(sizeof(CompatibilityHit), lf.targetCount(),
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, hits.data());
    uint32_t selected = 0;
    for (uint32_t reverse = 0; reverse < 2; ++reverse)
    {
        auto p = lf.getParams(); p.reverseViews = reverse;
        ctx.createProgram(file, "pruned", defines, SlangCompilerFlags::FloatingPointModePrecise);
        auto n = ctx["gNeighbors"];
        lf.bindShaderData(n["lf"]); n["lf"]["params"].setBlob(p);
        n["useCachedCoordinates"] = false;
        n["ssatGatherRadius"] = 1u; n["ssatSpatialSigma"] = 3.f; n["ssatAngularSigma"] = .5f;
        n["compatibilityHits"] = hitBuffer;
        n["compatibilitySolidAngle"] = .05f; n["compatibilityNormalPower"] = 8.f;
        ctx["gTargetCount"] = lf.targetCount();
        ctx.allocateStructuredBuffer("result", 128);
        ctx.runProgram(uint3(128, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_EQ(v.x, 0u) << "lost positive SSAT component";
            EXPECT_EQ(v.y, 0u) << "compatibility-guided race disagrees with full enumeration";
            EXPECT_EQ(v.w, 0u) << "SSAT upper bound failed";
            selected += v.z;
        }
    }
    EXPECT_GT(selected, 100u);
}

static void testLightFieldSSATEnvelope(GPUUnitTestContext& ctx, bool fixed)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0"); defines.add("LF_WEIGHTED_JOINT", "1");
    defines.add("LF_SSAT_JOINT", "1"); defines.add("LF_SSAT_ENVELOPE", "1");
    defines.add("LF_WEIGHTED_MULTIROUND", "1"); defines.add("LF_WEIGHTED_ROUNDS", "1");
    defines.add("LF_REUSE_SLOTS", "6");
    defines.add("LF_SSAT_ENVELOPE_FIXED", fixed ? "1" : "0");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene(); defines.add(scene->getSceneDefines());
    const char* file = "Tests/Rendering/LFSSATOptimizedTests.cs.slang";
    auto camera = Camera::create();
    LightField lf; LightField::Options options; options.representation = "DirectInterlaced"; options.repurposing = false;
    lf.setOptions(options); lf.beginFrame(uint2(1440, 2560), *camera);
    auto params = lf.getParams();
    const uint32_t target = (1280u * 1440u + 720u) * 3u + 1u;
    auto bind = [&]() {
        auto n = ctx["gNeighbors"]; n["lf"]["params"].setBlob(params); n["useCachedCoordinates"] = false;
        n["ssatGatherRadius"] = 1u; n["ssatSpatialSigma"] = 3.f; n["ssatAngularSigma"] = .5f;
        ctx["gTargetCount"] = params.frameDim.x * params.frameDim.y * 3u;
        ctx["gTestID"] = target; ctx["gShear"] = 0.f;
    };
    for (uint32_t config = 0; config < 3; ++config)
    {
        params.reverseViews = config & 1u;
        if (config == 2) params.frameDim = uint2(1, 1);
        if (!fixed && config < 2)
        {
            ctx.createProgram(file, "envelopeLayoutCertificate", defines, SlangCompilerFlags::FloatingPointModePrecise); bind();
            const uint32_t zero[4] = {};
            auto certificate = ctx.getDevice()->createBuffer(16, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
                MemoryType::DeviceLocal, zero);
            ctx["certificate"] = certificate;
            const uint32_t count = params.frameDim.x * params.frameDim.y * 3u;
            ctx.runProgram(uint3(65536, div_round_up(count, 65536u), 1));
            uint32_t value[4]; certificate->getBlob(value, 0, sizeof(value));
            EXPECT_EQ(value[0], 0u) << "35-slot interval certificate";
        }
        ctx.createProgram(file, "envelopeAudit", defines, SlangCompilerFlags::FloatingPointModePrecise); bind();
        ctx.allocateStructuredBuffer("result", 128); ctx.runProgram(uint3(128, 1, 1));
        for (auto v : ctx.readBuffer<uint4>("result")) { EXPECT_EQ(v.x, 0u); EXPECT_EQ(v.y, 0u); EXPECT_EQ(v.w, 0u); }
    }
    params = lf.getParams();
    ctx.createProgram(file, "envelopeRates", defines, SlangCompilerFlags::FloatingPointModePrecise); bind();
    ctx.allocateStructuredBuffer("result", 544); ctx.runProgram(uint3(544, 1, 1));
    std::map<uint32_t, double> rates;
    double total = 0.;
    auto rateValues = ctx.readBuffer<uint4>("result");
    for (uint32_t index = 0; index < 525; ++index)
    {
        auto v = rateValues[index];
        float w; std::memcpy(&w, &v.y, sizeof(float));
        if (v.x != UINT32_MAX && w > 0.f) { rates[v.x] = w; total += w; }
    }
    EXPECT_GT(rates.size(), 6u);
    for (uint32_t cap : {64u, 2u})
    {
        defines.add("LF_SSAT_ATTEMPT_CAP", std::to_string(cap));
        ctx.createProgram(file, "envelopeDraws", defines, SlangCompilerFlags::FloatingPointModePrecise); bind();
        const uint32_t trials = 16384;
        ctx.allocateStructuredBuffer("result", trials); ctx.runProgram(uint3(trials, 1, 1));
        std::map<uint32_t, uint32_t> first;
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> pairs;
        for (auto v : ctx.readBuffer<uint4>("result"))
        {
            EXPECT_NE(v.x, v.y); EXPECT(rates.count(v.x) > 0); EXPECT(rates.count(v.y) > 0);
            EXPECT_EQ(v.w & ~1u, 0u);
            if (cap == 2) EXPECT_EQ(v.w, 1u);
            ++first[v.x]; ++pairs[{v.x, v.y}];
        }
        for (auto [id, weight] : rates)
        {
            double p = weight / total;
            EXPECT_LE(std::abs(double(first[id]) / trials - p), 6. * std::sqrt(p * (1. - p) / trials) + 2. / trials);
            for (auto [other, w] : rates) if (other != id)
            {
                double joint = p * w / (total - weight);
                EXPECT_LE(std::abs(double(pairs[{id, other}]) / trials - joint),
                    6. * std::sqrt(joint * (1. - joint) / trials) + 2. / trials);
            }
        }
    }
}

GPU_TEST(LightFieldSSATEnvelope) { testLightFieldSSATEnvelope(ctx, false); }
GPU_TEST(LightFieldSSATEnvelopeFixed) { testLightFieldSSATEnvelope(ctx, true); }

GPU_TEST(LightFieldWeightedRounds)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0"); defines.add("LF_WEIGHTED_JOINT", "1");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines());
    auto camera = Camera::create();
    const char* file = "Tests/Rendering/LFWeightedRoundTests.cs.slang";
    const uint2 dims[] = {uint2(65, 17), uint2(65, 17), uint2(1440, 3), uint2(13, 2560)};
    const uint32_t rounds[] = {1, 3, 3, 8}, slots[] = {1, 6, 6, 8};
    uint32_t valid = 0;
    for (uint32_t config = 0; config < 4; ++config)
    {
        LightField lf;
        LightField::Options options; options.representation = "DirectInterlaced"; options.repurposing = false;
        lf.setOptions(options); lf.beginFrame(dims[config], *camera);
        std::vector<LFGroup> groups;
        std::vector<uint32_t> targets, offsets, indices;
        lf.buildGroups(groups, targets);
        auto p = lf.getParams(); p.reverseViews = config & 1u;
        if (p.reverseViews) for (auto& group : groups) group.view = p.viewCount - 1 - group.view;
        uint2 cells; lf.buildGroupIndex(groups, cells, offsets, indices);
        auto coords = ctx.getDevice()->createStructuredBuffer(sizeof(float3), lf.targetCount(),
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        defines.add("LF_WEIGHTED_ROUNDS", std::to_string(rounds[config]));
        defines.add("LF_REUSE_SLOTS", std::to_string(slots[config]));
        defines.add("LF_WEIGHTED_MULTIROUND", "0");
        ctx.createProgram(file, "initializeCoordinates", defines, SlangCompilerFlags::FloatingPointModePrecise);
        ctx["gNeighbors"]["lf"]["params"].setBlob(p); ctx["gTargetCount"] = lf.targetCount();
        ctx["coordinateOutput"] = coords; ctx.runProgram(uint3(lf.targetCount(), 1, 1));
        auto buffer = [&](const std::vector<uint32_t>& data) {
            return ctx.getDevice()->createStructuredBuffer(sizeof(uint32_t), uint32_t(data.size()),
                ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
        };
        std::vector<uint2> reference;
        for (bool combined : {false, true})
        {
            defines.add("LF_WEIGHTED_MULTIROUND", combined ? "1" : "0");
            ctx.createProgram(file, "main", defines, SlangCompilerFlags::FloatingPointModePrecise);
            auto var = ctx["gNeighbors"];
            var["lf"]["params"].setBlob(p);
            var["groups"] = ctx.getDevice()->createStructuredBuffer(sizeof(LFGroup), uint32_t(groups.size()),
                ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, groups.data());
            var["targetGroups"] = buffer(targets); var["offsets"] = buffer(offsets); var["indices"] = buffer(indices);
            var["cachedGuidance"] = coords; var["cells"] = cells;
            var["anchorWeights"] = config & 1u ? float3(0.1f, 3.7f, 7.3f) : float3(1.f);
            ctx["gTargetCount"] = lf.targetCount();
            ctx.allocateStructuredBuffer("result", 64 * rounds[config] * 16);
            ctx.runProgram(uint3(64, 1, 1));
            auto values = ctx.readBuffer<uint2>("result");
            if (!combined) reference.assign(values.begin(), values.end());
            else for (size_t i = 0; i < values.size(); ++i)
            {
                EXPECT_EQ(values[i].x, reference[i].x) << "config=" << config << " slot=" << i;
                EXPECT_EQ(values[i].y, reference[i].y);
                valid += values[i].x != UINT32_MAX;
            }
        }
    }
    EXPECT_GT(valid, 256u);
}

GPU_TEST(LightFieldRankedHeap)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0");
    defines.add("LF_WEIGHTED_JOINT", "0");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines());
    ctx.createProgram("Tests/Rendering/LFAnalyticNeighborTests.cs.slang", "rankedHeap", defines,
        SlangCompilerFlags::FloatingPointModePrecise);
    ctx.allocateStructuredBuffer("result", 4096);
    ctx.runProgram(uint3(4096, 1, 1));
    for (auto value : ctx.readBuffer<uint4>("result")) EXPECT_EQ(value.x, 0u) << "visits=" << value.y;
}

GPU_TEST(LightFieldWeightedNeighborSampling)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_ALPHA_TEST", "0");
    defines.add("LF_WEIGHTED_JOINT", "1");
    defines.add("LF_REUSE_SLOTS", "2");
    auto scene = SceneBuilder(ctx.getDevice(), Settings{}).getScene();
    defines.add(scene->getSceneDefines());
    ctx.createProgram("Tests/Rendering/LFAnalyticNeighborTests.cs.slang", "weightedSampling", defines,
        SlangCompilerFlags::FloatingPointModePrecise);
    const uint32_t trials = 65536;
    ctx.allocateStructuredBuffer("result", trials);
    ctx.runProgram(uint3(trials, 1, 1));
    uint32_t pairs[3][3] = {};
    for (auto value : ctx.readBuffer<uint4>("result"))
    {
        EXPECT_EQ(value.z, 0u); // Order independence, duplicates, zero/invalid weights, race reference.
        EXPECT_EQ(value.w, 0u); // Empty and undersubscribed neighborhoods.
        EXPECT_LT(value.x, 3u); EXPECT_LT(value.y, 3u);
        if (value.x < 3 && value.y < 3) ++pairs[value.x][value.y];
    }
    const double weights[] = {1., 3., 6.};
    for (uint32_t i = 0; i < 3; ++i) for (uint32_t j = 0; j < 3; ++j)
    {
        double p = i == j ? 0. : weights[i] / 10. * weights[j] / (10. - weights[i]);
        double tolerance = 6. * std::sqrt(p * (1. - p) / trials) + 1. / trials;
        EXPECT_LE(std::abs(double(pairs[i][j]) / trials - p), tolerance);
    }
}

CPU_TEST(LightFieldGrouping)
{
    auto camera = Camera::create();
    for (uint2 dim : {uint2(1, 1), uint2(13, 7), uint2(65, 33)}) for (bool repurpose : {false, true})
    {
        LightField lf;
        LightField::Options options;
        options.representation = "DirectInterlaced";
        options.repurposing = repurpose;
        lf.setOptions(options);
        lf.beginFrame(dim, *camera);
        std::vector<LFGroup> groups;
        std::vector<uint32_t> index;
        lf.buildGroups(groups, index);
        std::vector<uint32_t> seen(lf.targetCount(), 0u);
        for (uint32_t g = 0; g < groups.size(); ++g)
        {
            const auto& group = groups[g];
            EXPECT_GE(group.count, 1u);
            EXPECT_LE(group.count, repurpose ? 3u : 1u);
            uint32_t channels = 0;
            for (uint32_t k = 0; k < group.count; ++k)
            {
                uint32_t id = group.members[k];
                EXPECT_EQ(index[id], g);
                EXPECT_EQ(seen[id]++, 0u);
                EXPECT_EQ(channels & (1u << (id % 3)), 0u);
                channels |= 1u << (id % 3);
                EXPECT_EQ(group.view, lf.discreteView(uint2(id / 3 % dim.x, id / 3 / dim.x), id % 3));
            }
        }
        for (auto count : seen) EXPECT_EQ(count, 1u);
    }
}

void testLightFieldCamera(GPUUnitTestContext& ctx, uint32_t mode)
{
    for (uint32_t reverse : {0u, 1u})
    {
        LFParams p;
        p.representation = mode;
        p.reverseViews = reverse;
        p.frameDim = mode == 1 ? uint2(1440, 2560) : uint2(4092, 4092);
        setup(ctx, "camera", p);
        ctx.allocateStructuredBuffer("result", 4 * 8192);
        ctx.runProgram(uint3(8192, 1, 1));
        auto data = ctx.readBuffer<float4>("result");
        for (uint32_t i = 0; i < 8192; ++i)
        {
            const auto center = data[4 * i];
            const auto origin = data[4 * i + 1];
            const auto direction = data[4 * i + 2];
            const auto inverse = data[4 * i + 3];
            // The shader compiler may contract arithmetic differently for the
            // two uniform branches. Use the transport identity tolerance.
            EXPECT_LE(direction.w, 1e-5f);
            EXPECT_GE(origin.w, 0.f);
            EXPECT_LT(origin.w, 1e-6f);
            EXPECT_LT(std::abs(length(direction.xyz()) - 1.f), 2e-6f);
            for (uint32_t axis = 0; axis < 3; ++axis)
                EXPECT_LE(std::abs(inverse[axis] - center[axis]), 0.002f); // Subpixel roundtrip error at native coordinates.
            if (mode == 1)
            {
                uint32_t id = uint32_t(center.w), pixel = id / 3;
                volatile float x = 3.f * float(pixel % p.frameDim.x) + float(id % 3);
                volatile float y = (3.f * float(pixel / p.frameDim.x)) * p.tanTilt;
                volatile float sum = x + y;
                volatile float shifted = sum - p.offset;
                volatile float raw = shifted / p.lineCount;
                float expected = float(p.viewCount) * (raw - std::floor(raw)) - 0.5f * float(p.viewCount);
                if (reverse) expected = -expected;
                EXPECT_EQ(center.z, expected) << "target=" << id;
            }
        }
    }
}

GPU_TEST(LightFieldCameraInterlaced) { testLightFieldCamera(ctx, 1u); }
GPU_TEST(LightFieldCameraQuilt) { testLightFieldCamera(ctx, 2u); }

GPU_TEST(LightFieldPrimaryLHS4)
{
    constexpr uint32_t groups = 65536;
    LFParams p;
    p.representation = 1; p.filter = 2; p.truncation = 3.f;
    setup(ctx, "primaryLHS4", p);
    ctx.allocateStructuredBuffer("result", groups * 8);
    ctx.allocateStructuredBuffer("errors", groups);
    ctx.runProgram(uint3(groups, 1, 1));
    for (uint32_t bad : ctx.readBuffer<uint32_t>("errors")) EXPECT_EQ(bad, 0u);
    auto rows = ctx.readBuffer<float4>("result");
    double sum[4][3] = {}, squares[4][3] = {}, rejected = 0.;
    for (uint32_t g = 0; g < groups; ++g)
    {
        for (uint32_t axis = 0; axis < 3; ++axis)
        {
            uint32_t mask = 0;
            bool boundary = false;
            for (uint32_t i = 0; i < 4; ++i)
            {
                const double q = 2. * (1. + std::erf(double(rows[8*g+2*i][axis]) / std::sqrt(2.)));
                boundary |= std::abs(q - std::round(q)) < 1e-5;
                mask |= 1u << std::min(3u, uint32_t(std::max(0., q)));
                const double z = rows[8*g+2*i+1][axis];
                sum[i][axis] += z;
                squares[i][axis] += z*z;
            }
            if (!boundary) EXPECT_EQ(mask, 15u);
        }
        for (uint32_t i = 0; i < 4; ++i) rejected += rows[8*g+2*i].w;
    }
    const double mass = std::erf(3. / std::sqrt(2.)) - std::sqrt(2. / M_PI) * 3. * std::exp(-4.5);
    const double moment = 1. - std::sqrt(2. / M_PI) * 27. * std::exp(-4.5) / (3. * mass);
    EXPECT_LT(std::abs(rejected / (groups*4) - (1. - mass)), .002);
    // Check each indexed draw's marginal, not just the pooled distribution.
    for (uint32_t i = 0; i < 4; ++i) for (uint32_t axis = 0; axis < 3; ++axis)
    {
        EXPECT_LT(std::abs(sum[i][axis] / groups), .018);
        EXPECT_LT(std::abs(squares[i][axis] / groups - moment), .022);
    }
}

GPU_TEST(LightFieldFilterNormalization)
{
    constexpr uint32_t count = 64 * 64 * 64;
    for (uint32_t filter : {0u, 1u, 2u}) for (uint32_t dimension : {2u, 3u})
    {
        LFParams p;
        p.representation = dimension == 2 ? 2 : 1;
        p.quiltFilter = 0;
        p.filter = filter;
        p.frameDim = {88, 48};
        setup(ctx, "filter", p);
        ctx.allocateStructuredBuffer("result", count);
        ctx.allocateStructuredBuffer("errors", count);
        ctx.runProgram(uint3(count, 1, 1));
        auto values = ctx.readBuffer<float4>("result");
        auto errors = ctx.readBuffer<uint32_t>("errors");
        EXPECT_EQ(std::accumulate(errors.begin(), errors.end(), 0u), 0u);
        double integral = 0;
        float3 mean(0);
        for (auto value : values) { integral += value.w; mean += value.xyz(); }
        integral /= count;
        mean /= float(count);
        EXPECT_LT(std::abs(integral - (filter == 0 ? 0. : 1.)), 0.003);
        EXPECT_LT(length(mean), 0.01);
    }
}

GPU_TEST(LightFieldCategoricalEstimator)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_LIGHT_FIELD", "1");
    defines.add("USE_AREA_RESERVOIRS", "0");
    defines.add("USE_RESERVOIR_COMPRESSION", "0");
    ctx.createProgram("Tests/Rendering/LFEstimatorTests.cs.slang", "main", defines);
    ctx.allocateStructuredBuffer("result", 144);
    sg->bindShaderData(ctx.vars().getRootVar());
    ctx.runProgram(uint3(144, 1, 1));
    auto values = ctx.readBuffer<float4>("result");
    for (auto value : values) EXPECT_LE(std::abs(value.x - value.y), 1e-5f + 1e-3f * std::abs(value.y));
}

GPU_TEST(LightFieldReuseEstimator)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_LIGHT_FIELD", "1");
    defines.add("USE_AREA_RESERVOIRS", "0");
    defines.add("USE_RESERVOIR_COMPRESSION", "0");
    ctx.createProgram("Tests/Rendering/LFEstimatorTests.cs.slang", "reuse", defines);
    ctx.allocateStructuredBuffer("result", 192);
    sg->bindShaderData(ctx.vars().getRootVar());
    ctx.runProgram(uint3(192, 1, 1));
    auto values = ctx.readBuffer<float4>("result");
    for (auto value : values) EXPECT_LE(std::abs(value.x - value.y), 1e-5f + 1e-3f * std::abs(value.y));
}

GPU_TEST(LightFieldDecoupledRGB)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_LIGHT_FIELD", "1");
    defines.add("USE_AREA_RESERVOIRS", "0");
    defines.add("USE_RESERVOIR_COMPRESSION", "0");
    ctx.createProgram("Tests/Rendering/LFEstimatorTests.cs.slang", "decoupledRGB", defines, SlangCompilerFlags::FloatingPointModePrecise);
    ctx.allocateStructuredBuffer("result", 128);
    sg->bindShaderData(ctx.vars().getRootVar());
    ctx.runProgram(uint3(128, 1, 1));
    for (auto value : ctx.readBuffer<float4>("result"))
        for (uint32_t c = 0; c < 4; ++c)
        {
            EXPECT_TRUE(std::isfinite(value[c]));
            EXPECT_LE(value[c], 1e-5f);
        }
}

GPU_TEST(LightFieldFinalAnchorEstimator)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_LIGHT_FIELD", "1");
    defines.add("USE_AREA_RESERVOIRS", "0");
    defines.add("USE_RESERVOIR_COMPRESSION", "0");
    ctx.createProgram("Tests/Rendering/LFEstimatorTests.cs.slang", "finalAnchor", defines);
    ctx.allocateStructuredBuffer("result", 288);
    sg->bindShaderData(ctx.vars().getRootVar());
    ctx.runProgram(uint3(288, 1, 1));
    for (auto value : ctx.readBuffer<float4>("result"))
    {
        EXPECT_TRUE(std::isfinite(value.x));
        EXPECT_LE(std::abs(value.x - value.y), 1e-5f + 1e-5f * std::abs(value.y));
    }
}

GPU_TEST(LightFieldChannelInitialRIS)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_LIGHT_FIELD", "1");
    defines.add("LF_INITIAL_RIS_CHANNEL", "1");
    defines.add("USE_AREA_RESERVOIRS", "0");
    defines.add("USE_RESERVOIR_COMPRESSION", "0");
    ctx.createProgram("Tests/Rendering/LFEstimatorTests.cs.slang", "channelInitialTrees", defines);
    constexpr uint32_t runs = 4 * 3 * 4 * 256;
    ctx.allocateStructuredBuffer("result", runs);
    sg->bindShaderData(ctx.vars().getRootVar());
    ctx.runProgram(uint3(runs, 1, 1));
    for (auto value : ctx.readBuffer<float4>("result"))
    {
        EXPECT_TRUE(std::isfinite(value.x) && std::isfinite(value.w));
        EXPECT_LE(std::abs(value.x - value.y), 1e-5f + 1e-5f * std::abs(value.y));
        EXPECT_EQ(value.z, 0.f);
    }
}

GPU_TEST(LightFieldChannelInitialReuse)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_LIGHT_FIELD", "1");
    defines.add("LF_INITIAL_RIS_CHANNEL", "1");
    defines.add("USE_AREA_RESERVOIRS", "0");
    defines.add("USE_RESERVOIR_COMPRESSION", "0");
    ctx.createProgram("Tests/Rendering/LFEstimatorTests.cs.slang", "reuse", defines);
    ctx.allocateStructuredBuffer("result", 192);
    sg->bindShaderData(ctx.vars().getRootVar());
    ctx.runProgram(uint3(192, 1, 1));
    for (auto value : ctx.readBuffer<float4>("result"))
        EXPECT_LE(std::abs(value.x - value.y), 1e-5f + 1e-3f * std::abs(value.y));
}

GPU_TEST(LightFieldInitialTrees)
{
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    auto defines = sg->getDefines();
    defines.add("USE_LIGHT_FIELD", "1");
    defines.add("USE_AREA_RESERVOIRS", "0");
    defines.add("USE_RESERVOIR_COMPRESSION", "0");
    ctx.createProgram("Tests/Rendering/LFEstimatorTests.cs.slang", "initialTrees", defines);
    constexpr uint32_t runs = 4096;
    ctx.allocateStructuredBuffer("result", 16 * runs);
    sg->bindShaderData(ctx.vars().getRootVar());
    ctx.runProgram(uint3(16 * runs, 1, 1));
    auto values = ctx.readBuffer<float4>("result");
    const uint32_t counts[] = {1, 2, 16, 32};
    for (uint32_t mode = 0; mode < 4; ++mode) for (uint32_t index = 0; index < 4; ++index)
    {
        const uint32_t count = counts[index];
        float3 expected(0.f);
        for (uint32_t i = 0; i < count; ++i)
        {
            float3 c = mode == 2 ? float3(1 + i % 3, 1 + i % 5, 1 + i % 7) : float3(0, 2, 4);
            if (mode == 3 || (mode == 1 && i % 3 == 0)) c = float3(0.f);
            expected += c / float(count);
        }
        for (uint32_t channel = 0; channel < 3; ++channel)
        {
            double sum = 0., sum2 = 0.;
            for (uint32_t run = 0; run < runs; ++run)
            {
                auto value = values[(mode * 4 + index) * runs + run];
                EXPECT_EQ(value.w, 0.f); // Selected filter, target and replay seed agree.
                EXPECT_TRUE(std::isfinite(value[channel]));
                if (mode != 2) EXPECT_LE(std::abs(value[channel] - expected[channel]), 1e-5f + 1e-3f * std::abs(expected[channel]));
                sum += value[channel];
                sum2 += double(value[channel]) * value[channel];
            }
            // Colored RIS is stochastic: compare its mean with the analytic
            // sum using its measured standard error, not an image tolerance.
            double mean = sum / runs;
            double variance = std::max(0., (sum2 - sum * sum / runs) / (runs - 1));
            EXPECT_LE(std::abs(mean - expected[channel]), 1e-5 + 6. * std::sqrt(variance / runs));
        }
    }
}

GPU_TEST(LightFieldTemporalDomains)
{
    for (uint32_t mode : {1u, 2u}) for (uint32_t filter : {0u, 1u, 2u}) for (uint32_t quiltFilter : {0u, 1u})
    {
        LFParams p;
        p.representation = mode;
        p.filter = filter;
        p.quiltFilter = quiltFilter;
        p.frameDim = mode == 1 ? uint2(1440, 2560) : uint2(4092, 4092);
        setup(ctx, "temporal", p);
        ctx.allocateStructuredBuffer("errors", 8192);
        ctx.runProgram(uint3(8192, 1, 1));
        auto errors = ctx.readBuffer<uint32_t>("errors");
        EXPECT_EQ(std::accumulate(errors.begin(), errors.end(), 0u), 0u) << "mode=" << mode << " filter=" << filter << " quiltFilter=" << quiltFilter;
    }
}

CPU_TEST(LightFieldGroupIndex)
{
    auto camera = Camera::create();
    for (bool quilt : {false, true})
    {
        LightField lf;
        LightField::Options options;
        options.representation = quilt ? "Quilt" : "DirectInterlaced";
        options.repurposing = !quilt;
        lf.setOptions(options);
        uint2 dim = quilt ? uint2(187, 102) : uint2(65, 33);
        lf.beginFrame(dim, *camera);
        std::vector<LFGroup> groups;
        std::vector<uint32_t> targetGroups, offsets, indices;
        uint2 cells;
        lf.buildGroups(groups, targetGroups);
        lf.buildGroupIndex(groups, cells, offsets, indices);
        EXPECT_EQ(indices.size(), lf.targetCount());
        EXPECT_EQ(offsets.back(), indices.size());
        std::vector<uint32_t> seen(groups.size(), 0);
        for (uint32_t bin = 0; bin + 1 < offsets.size(); ++bin)
            for (uint32_t i = offsets[bin]; i < offsets[bin + 1]; ++i)
            {
                uint32_t group = indices[i];
                EXPECT_LT(group, groups.size());
                EXPECT_EQ(groups[group].view, bin / (cells.x * cells.y));
                ++seen[group];
            }
        for (uint32_t i = 0; i < groups.size(); ++i) EXPECT_EQ(seen[i], groups[i].count);
    }
}
GPU_TEST(LightFieldSingletonStorage)
{
    // Compare procedural metadata against the stored representation, including
    // a partial packed word, wide view IDs, and the legacy multi-member branch.
    for (uint32_t mode = 0; mode < 3; ++mode)
    {
        std::vector<LFGroup> groups(257);
        std::vector<uint32_t> map(257), views(mode == 1 ? 65 : 257, 0u);
        for (uint32_t i = 0; i < 257; ++i)
        {
            uint32_t view = mode == 2 ? i + 256u : (i * 53u) % 256u;
            groups[i] = {mode == 0 ? uint3(i, (i + 1) % 257, ~0u) : uint3(i, ~0u, ~0u), mode == 0 ? 2u : 1u, view};
            map[i] = mode == 0 ? (i + 1) % 257 : i;
            if (mode == 1) views[i / 4] |= view << (8 * (i % 4));
            else views[i] = view;
        }
        auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
        auto defines = sg->getDefines();
        defines.add("LF_SINGLETON_GROUPS", mode ? "1" : "0");
        defines.add("LF_SINGLETON_BYTE_VIEWS", mode == 1 ? "1" : "0");
        ctx.createProgram(kShader, "singletonStorage", defines);
        ctx.allocateStructuredBuffer("singletonReference", 257, groups.data(), groups.size() * sizeof(LFGroup));
        ctx.allocateStructuredBuffer("singletonViews", uint32_t(views.size()), views.data(), views.size() * sizeof(uint32_t));
        ctx.allocateStructuredBuffer("singletonMap", 257, map.data(), map.size() * sizeof(uint32_t));
        ctx.allocateStructuredBuffer("singletonAnchors", 257, map.data(), map.size() * sizeof(uint32_t));
        ctx.allocateStructuredBuffer("errors", 257);
        ctx.runProgram(uint3(257, 1, 1));
        for (auto error : ctx.readBuffer<uint32_t>("errors")) EXPECT_EQ(error, 0u) << "mode=" << mode;
    }
}

GPU_TEST(LightFieldCompactGeometryGate)
{
    struct Hit { float3 position, normal; };
    static_assert(sizeof(Hit) == 24);
    constexpr uint32_t count = 8192;
    std::vector<Hit> hits(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        float scale = std::pow(10.f, float(int((i / 2) % 25) - 12));
        // Paired depths straddle the strict 10% cutoff; normals straddle >= 0.5.
        float ratio = 1.1f;
        if ((i / 2) % 3 == 0) ratio = std::nextafter(ratio, 0.f);
        if ((i / 2) % 3 == 1) ratio = std::nextafter(ratio, 2.f);
        float nz = 0.5f;
        if ((i / 6) % 3 == 0) nz = std::nextafter(nz, 0.f);
        if ((i / 6) % 3 == 1) nz = std::nextafter(nz, 1.f);
        hits[i] = {float3(0, 0, scale * ((i & 1) ? ratio : 1.f)),
            (i & 1) ? float3(0.75f, 0, nz) : float3(0, 0, 1)};
        if (i % 31 == 0) hits[i].normal = float3(0); // Primary miss.
        if (i % 97 == 0) hits[i].position = float3(0); // Camera-centre degeneracy.
    }
    const auto flags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
    auto full = ctx.getDevice()->createStructuredBuffer(sizeof(Hit), count, flags, MemoryType::DeviceLocal, hits.data());
    auto compact = ctx.getDevice()->createStructuredBuffer(sizeof(float4), count, flags);
    auto sg = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM);
    for (float3 camera : {float3(0), float3(.03f, .28f, 1.2f), float3(10000.f, -50.f, .1f)})
    {
        for (const char* entry : {"prepareGeometryGate", "compareGeometryGate"})
        {
            ctx.createProgram(kShader, entry, sg->getDefines(), SlangCompilerFlags::FloatingPointModePrecise);
            ctx["gateFull"] = full; ctx["gateCompact"] = compact;
            ctx["gateCamera"] = camera; ctx["gateCount"] = count;
            if (std::string(entry) == "compareGeometryGate") ctx.allocateStructuredBuffer("errors", count);
            ctx.runProgram(uint3(count, 1, 1));
        }
        for (auto error : ctx.readBuffer<uint32_t>("errors")) EXPECT_EQ(error, 0u);
    }
}

}

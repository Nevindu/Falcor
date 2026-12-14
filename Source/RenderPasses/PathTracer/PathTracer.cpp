/***************************************************************************
 # Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/
#include "PathTracer.h"
#include "Scene/Scene.h"
#include <fstream>
#include "RenderGraph/RenderPassHelpers.h"
#include "RenderGraph/RenderPassStandardFlags.h"
#include "Rendering/Lights/EmissiveUniformSampler.h"


namespace
{
const std::string kGeneratePathsFilename = "RenderPasses/PathTracer/GeneratePaths.cs.slang";
const std::string kTracePassFilename = "RenderPasses/PathTracer/TracePass.rt.slang";
const std::string kTracePassMinimalPayloadFilename = "RenderPasses/PathTracer/TracePassMinimalPayload.rt.slang";
const std::string kResolvePassFilename = "RenderPasses/PathTracer/ResolvePass.cs.slang";
const std::string kReflectTypesFile = "RenderPasses/PathTracer/ReflectTypes.cs.slang";
const std::string kResolveReSTIRPTPassFilename = "RenderPasses/PathTracer/ResolveReSTIRPTPass.cs.slang";

// Render pass inputs and outputs.
const std::string kInputVBuffer = "vbuffer";
const std::string kInputMotionVectors = "mvec";
const std::string kInputViewDir = "viewW";
const std::string kInputSampleCount = "sampleCount";

const Falcor::ChannelList kInputChannels = {
    {kInputVBuffer, "gVBuffer", "Visibility buffer in packed format"},
    {kInputMotionVectors, "gMotionVectors", "Motion vector buffer (float format)", true /* optional */},
    {kInputViewDir, "gViewW", "World-space view direction (xyz float format)", true /* optional */},
    {kInputSampleCount, "gSampleCount", "Sample count buffer (integer format)", true /* optional */, ResourceFormat::R8Uint},
};

const std::string kOutputColor = "color";
const std::string kOutputAlbedo = "albedo";
const std::string kOutputSpecularAlbedo = "specularAlbedo";
const std::string kOutputIndirectAlbedo = "indirectAlbedo";
const std::string kOutputGuideNormal = "guideNormal";
const std::string kOutputReflectionPosW = "reflectionPosW";
const std::string kOutputRayCount = "rayCount";
const std::string kOutputPathLength = "pathLength";
const std::string kOutputNRDDiffuseRadianceHitDist = "nrdDiffuseRadianceHitDist";
const std::string kOutputNRDSpecularRadianceHitDist = "nrdSpecularRadianceHitDist";
const std::string kOutputNRDEmission = "nrdEmission";
const std::string kOutputNRDDiffuseReflectance = "nrdDiffuseReflectance";
const std::string kOutputNRDSpecularReflectance = "nrdSpecularReflectance";
const std::string kOutputNRDDeltaReflectionRadianceHitDist = "nrdDeltaReflectionRadianceHitDist";
const std::string kOutputNRDDeltaReflectionReflectance = "nrdDeltaReflectionReflectance";
const std::string kOutputNRDDeltaReflectionEmission = "nrdDeltaReflectionEmission";
const std::string kOutputNRDDeltaReflectionNormWRoughMaterialID = "nrdDeltaReflectionNormWRoughMaterialID";
const std::string kOutputNRDDeltaReflectionPathLength = "nrdDeltaReflectionPathLength";
const std::string kOutputNRDDeltaReflectionHitDist = "nrdDeltaReflectionHitDist";
const std::string kOutputNRDDeltaTransmissionRadianceHitDist = "nrdDeltaTransmissionRadianceHitDist";
const std::string kOutputNRDDeltaTransmissionReflectance = "nrdDeltaTransmissionReflectance";
const std::string kOutputNRDDeltaTransmissionEmission = "nrdDeltaTransmissionEmission";
const std::string kOutputNRDDeltaTransmissionNormWRoughMaterialID = "nrdDeltaTransmissionNormWRoughMaterialID";
const std::string kOutputNRDDeltaTransmissionPathLength = "nrdDeltaTransmissionPathLength";
const std::string kOutputNRDDeltaTransmissionPosW = "nrdDeltaTransmissionPosW";
const std::string kOutputNRDResidualRadianceHitDist = "nrdResidualRadianceHitDist";
const std::string kOutputDuplicationMap = "dupMap";

const Falcor::ChannelList kOutputChannels = {
    {kOutputColor, "", "Output color (linear)", true /* optional */, ResourceFormat::RGBA32Float},
    {kOutputAlbedo, "", "Output albedo (linear)", true /* optional */, ResourceFormat::RGBA8Unorm},
    {kOutputSpecularAlbedo, "", "Output specular albedo (linear)", true /* optional */, ResourceFormat::RGBA8Unorm},
    {kOutputIndirectAlbedo, "", "Output indirect albedo (linear)", true /* optional */, ResourceFormat::RGBA8Unorm},
    {kOutputGuideNormal, "", "Output guide normal (linear)", true /* optional */, ResourceFormat::RGBA16Float},
    {kOutputReflectionPosW, "", "Output reflection pos (world space)", true /* optional */, ResourceFormat::RGBA32Float},
    {kOutputRayCount, "", "Per-pixel ray count", true /* optional */, ResourceFormat::R32Uint},
    {kOutputPathLength, "", "Per-pixel path length", true /* optional */, ResourceFormat::R32Uint},
    // NRD outputs
    {kOutputNRDDiffuseRadianceHitDist,
     "",
     "Output demodulated diffuse color (linear) and hit distance",
     true /* optional */,
     ResourceFormat::RGBA32Float},
    {kOutputNRDSpecularRadianceHitDist,
     "",
     "Output demodulated specular color (linear) and hit distance",
     true /* optional */,
     ResourceFormat::RGBA32Float},
    {kOutputNRDEmission, "", "Output primary surface emission", true /* optional */, ResourceFormat::RGBA32Float},
    {kOutputNRDDiffuseReflectance, "", "Output primary surface diffuse reflectance", true /* optional */, ResourceFormat::RGBA16Float},
    {kOutputNRDSpecularReflectance, "", "Output primary surface specular reflectance", true /* optional */, ResourceFormat::RGBA16Float},
    {kOutputNRDDeltaReflectionRadianceHitDist,
     "",
     "Output demodulated delta reflection color (linear)",
     true /* optional */,
     ResourceFormat::RGBA32Float},
    {kOutputNRDDeltaReflectionReflectance,
     "",
     "Output delta reflection reflectance color (linear)",
     true /* optional */,
     ResourceFormat::RGBA16Float},
    {kOutputNRDDeltaReflectionEmission,
     "",
     "Output delta reflection emission color (linear)",
     true /* optional */,
     ResourceFormat::RGBA32Float},
    {kOutputNRDDeltaReflectionNormWRoughMaterialID,
     "",
     "Output delta reflection world normal, roughness, and material ID",
     true /* optional */,
     ResourceFormat::RGB10A2Unorm},
    {kOutputNRDDeltaReflectionPathLength, "", "Output delta reflection path length", true /* optional */, ResourceFormat::R16Float},
    {kOutputNRDDeltaReflectionHitDist, "", "Output delta reflection hit distance", true /* optional */, ResourceFormat::R16Float},
    {kOutputNRDDeltaTransmissionRadianceHitDist,
     "",
     "Output demodulated delta transmission color (linear)",
     true /* optional */,
     ResourceFormat::RGBA32Float},
    {kOutputNRDDeltaTransmissionReflectance,
     "",
     "Output delta transmission reflectance color (linear)",
     true /* optional */,
     ResourceFormat::RGBA16Float},
    {kOutputNRDDeltaTransmissionEmission,
     "",
     "Output delta transmission emission color (linear)",
     true /* optional */,
     ResourceFormat::RGBA32Float},
    {kOutputNRDDeltaTransmissionNormWRoughMaterialID,
     "",
     "Output delta transmission world normal, roughness, and material ID",
     true /* optional */,
     ResourceFormat::RGB10A2Unorm},
    {kOutputNRDDeltaTransmissionPathLength, "", "Output delta transmission path length", true /* optional */, ResourceFormat::R16Float},
    {kOutputNRDDeltaTransmissionPosW, "", "Output delta transmission position", true /* optional */, ResourceFormat::RGBA32Float},
    {kOutputNRDResidualRadianceHitDist,
     "",
     "Output residual color (linear) and hit distance",
     true /* optional */,
     ResourceFormat::RGBA32Float},
    {kOutputDuplicationMap, "", "Duplication Map", true /* optional */, ResourceFormat::RG32Float},
};

// Scripting options.
const std::string kSamplesPerPixel = "samplesPerPixel";
const std::string kMaxSurfaceBounces = "maxSurfaceBounces";
const std::string kMaxDiffuseBounces = "maxDiffuseBounces";
const std::string kMaxSpecularBounces = "maxSpecularBounces";
const std::string kMaxTransmissionBounces = "maxTransmissionBounces";

const std::string kSampleGenerator = "sampleGenerator";
const std::string kFixedSeed = "fixedSeed";
const std::string kUseBSDFSampling = "useBSDFSampling";
const std::string kUseRussianRoulette = "useRussianRoulette";
const std::string kUseNEE = "useNEE";
const std::string kUseMIS = "useMIS";
const std::string kMISHeuristic = "misHeuristic";
const std::string kMISPowerExponent = "misPowerExponent";
const std::string kEmissiveSampler = "emissiveSampler";
const std::string kLightBVHOptions = "lightBVHOptions";
const std::string kUseRTXDI = "useRTXDI";
const std::string kRTXDIOptions = "RTXDIOptions";
const std::string kUseReSTIRPT = "useReSTIRPT";
const std::string kReSTIRPathTracingOptions = "reSTIRPathTracingOptions";

const std::string kUseAlphaTest = "useAlphaTest";
const std::string kAdjustShadingNormals = "adjustShadingNormals";
const std::string kMaxNestedMaterials = "maxNestedMaterials";
const std::string kUseLightsInDielectricVolumes = "useLightsInDielectricVolumes";
const std::string kDisableCaustics = "disableCaustics";
const std::string kSpecularRoughnessThreshold = "specularRoughnessThreshold";
const std::string kPrimaryLodMode = "primaryLodMode";
const std::string kLODBias = "lodBias";

const std::string kUseNRDDemodulation = "useNRDDemodulation";

const std::string kUseSER = "useSER";
const std::string kTracePassMode = "tracePassMode";

const std::string kOutputSize = "outputSize";
const std::string kFixedOutputSize = "fixedOutputSize";
const std::string kColorFormat = "colorFormat";

std::string getTracePassFilename(PathTracer::TracePassMode mode)
{
    switch (mode)
    {
    case PathTracer::TracePassMode::Default:
        return kTracePassFilename;
    case PathTracer::TracePassMode::MinimalPayload:
        return kTracePassMinimalPayloadFilename;
    default:
        FALCOR_UNREACHABLE();
    }
}

PathTracer::TracePassMode getTracePassModeFromFilename(const std::string& shaderLibrary)
{
    if (shaderLibrary == kTracePassMinimalPayloadFilename)
        return PathTracer::TracePassMode::MinimalPayload;
    return PathTracer::TracePassMode::Default;
}

uint32_t getTracePassMaxPayloadSize(PathTracer::TracePassMode mode, bool useReSTIRPT)
{
    switch (mode)
    {
    case PathTracer::TracePassMode::Default:
        return useReSTIRPT ? 320u : 160u;
    case PathTracer::TracePassMode::MinimalPayload:
        // The compact pass only returns packed hit info and hit distance through the payload.
        // Use a conservative size to cover both compressed and uncompressed PackedHitInfo layouts.
        return 20u;
    default:
        FALCOR_UNREACHABLE();
    }
}
} // namespace

extern "C" FALCOR_API_EXPORT void registerPlugin(Falcor::PluginRegistry& registry)
{
    registry.registerClass<RenderPass, PathTracer>();
    ScriptBindings::registerBinding(PathTracer::registerBindings);
    ScriptBindings::registerBinding(ReSTIRPathTracing::scriptBindings);
}

void PathTracer::registerBindings(pybind11::module& m)
{
    pybind11::class_<PathTracer, RenderPass, ref<PathTracer>> pass(m, "PathTracer");
    pass.def("reset", &PathTracer::reset);
    pass.def("setNominalEPIBand", &PathTracer::setNominalEPIBand,
        pybind11::arg("viewRadius"), pybind11::arg("rowRadius"), pybind11::arg("residualRadius"));
    pass.def_property_readonly("pixelStats", &PathTracer::getPixelStats);
    pass.def("readLightFieldStatistics", [](const PathTracer* pt) { return (pt->mpReSTIRPathTracing ? pt->mpReSTIRPathTracing->readLightFieldStatistics() : Properties()).toPython(); });
    pass.def("readLightFieldNeighborSelections", [](const PathTracer* pt) {
        FALCOR_CHECK(pt->mpReSTIRPathTracing, "Render an LF frame before reading sampled neighbours");
        std::vector<uint32_t> selected;
        auto result = pt->mpReSTIRPathTracing->readLightFieldNeighborSelections(selected).toPython();
        result["selectedIDs"] = pybind11::cast(selected);
        return result;
    });
    pass.def("captureLightFieldFinalFork", [](PathTracer* pt, bool enabled) {
        FALCOR_CHECK(pt->mpReSTIRPathTracing, "Render an LF frame before enabling final-A fork");
        pt->mpReSTIRPathTracing->captureLightFieldFinalFork(enabled);
    });
    pass.def("writeLightFieldFinalFork", [](const PathTracer* pt, const std::string& path) {
        FALCOR_CHECK(pt->mpReSTIRPathTracing && pt->mpLFTargetColor && pt->mLightField.getOptions().separatePrimaryEmission &&
            pt->mReSTIRPathTracingOptions.sampleDI, "Final-A fork expects separate primary emission and reused DI");
        std::vector<float4> rgb(pt->mpLFTargetColor->getElementCount());
        pt->mpLFTargetColor->getBlob(rgb.data(), 0, rgb.size() * sizeof(float4));
        std::vector<float> physical;
        if (pt->mpReSTIRPathTracing->isLightFieldProximityFork())
        {
            const auto hash = [](uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); };
            const uint32_t pixels = uint32_t(rgb.size()) / 3;
            for (uint32_t start=0, block=0; start<pixels; start+=450, ++block)
            {
                uint32_t pixel = start + hash(block ^ 0xd53a9b21u) % std::min(450u, pixels-start);
                for (uint32_t c=0;c<3;++c) physical.push_back(rgb[pixel*3+c][c]);
            }
        }
        else
        {
            physical.resize(rgb.size());
            for (size_t i = 0; i < rgb.size(); ++i) physical[i] = rgb[i][i % 3];
        }
        std::ofstream data(path + ".emission.f32", std::ios::binary);
        data.write(reinterpret_cast<const char*>(physical.data()), std::streamsize(physical.size() * sizeof(float)));
        FALCOR_CHECK(data.good(), "Cannot write final-A emission");
        return pt->mpReSTIRPathTracing->writeLightFieldFinalFork(path).toPython();
    });
    pass.def("captureLightFieldVariance", [](PathTracer* pt, bool enabled) {
        FALCOR_CHECK(pt->mpReSTIRPathTracing, "Render an LF frame before enabling variance capture");
        pt->mpReSTIRPathTracing->captureLightFieldVariance(enabled);
    });
    pass.def("writeLightFieldVariance", [](const PathTracer* pt, const std::string& path) {
        FALCOR_CHECK(pt->mpReSTIRPathTracing && pt->mpLFTargetColor, "Render an LF frame before capturing variance");
        FALCOR_CHECK(pt->mLightField.getOptions().separatePrimaryEmission && pt->mReSTIRPathTracingOptions.sampleDI,
            "This diagnostic expects primary emission separated and DI reused");
        std::vector<float4> rgb(pt->mpLFTargetColor->getElementCount());
        pt->mpLFTargetColor->getBlob(rgb.data(), 0, rgb.size() * sizeof(float4));
        std::vector<float> physical(rgb.size());
        for (size_t i = 0; i < rgb.size(); ++i) physical[i] = rgb[i][i % 3];
        std::ofstream data(path + ".emission.f32", std::ios::binary);
        data.write(reinterpret_cast<const char*>(physical.data()), std::streamsize(physical.size() * sizeof(float)));
        FALCOR_CHECK(data.good(), "Cannot write LF primary emission diagnostic");
        return pt->mpReSTIRPathTracing->writeLightFieldVariance(path).toPython();
    });
    pass.def("writeLightFieldMotionVectors", [](const PathTracer* pt, const std::string& path) {
        FALCOR_CHECK(pt->mpReSTIRPathTracing, "Render a Point quilt frame before capturing motion vectors");
        return pt->mpReSTIRPathTracing->writeLightFieldMotionVectors(path).toPython();
    });
    pass.def("writeLightFieldNeighborSelections", [](const PathTracer* pt, const std::string& path) {
        FALCOR_CHECK(pt->mpReSTIRPathTracing, "Render an LF frame before capturing neighbor selections");
        if (pt->mpLFTargetColor && (!pt->mReSTIRPathTracingOptions.sampleDI || pt->mLightField.getOptions().separatePrimaryEmission))
        {
            std::vector<float4> colors(pt->mpLFTargetColor->getElementCount());
            pt->mpLFTargetColor->getBlob(colors.data(), 0, colors.size() * sizeof(float4));
            const char* suffix = pt->mReSTIRPathTracingOptions.sampleDI ? ".primary-emission.f32" : ".separate-di.f32";
            std::ofstream data(path + suffix, std::ios::binary);
            data.write(reinterpret_cast<const char*>(colors.data()), std::streamsize(colors.size() * sizeof(float4)));
            FALCOR_CHECK(data.good(), "Cannot write LF retained primary-light diagnostic");
        }
        return pt->mpReSTIRPathTracing->writeLightFieldNeighborSelections(path).toPython();
    });
    pass.def("profileLightFieldEnvelope", [](PathTracer* pt) {
        FALCOR_CHECK(pt->mpReSTIRPathTracing, "Render an LF Envelope frame before profiling it");
        return pt->mpReSTIRPathTracing->profileLightFieldEnvelope().toPython();
    });

    pass.def_property(
        "useFixedSeed",
        [](const PathTracer* pt) { return pt->mParams.useFixedSeed ? true : false; },
        [](PathTracer* pt, bool value) { pt->mParams.useFixedSeed = value ? 1 : 0; }
    );
    pass.def_property(
        "fixedSeed",
        [](const PathTracer* pt) { return pt->mParams.fixedSeed; },
        [](PathTracer* pt, uint32_t value) { pt->mParams.fixedSeed = value; }
    );
}

PathTracer::PathTracer(ref<Device> pDevice, const Properties& props) : RenderPass(pDevice)
{
    if (!mpDevice->isShaderModelSupported(ShaderModel::SM6_5))
        FALCOR_THROW("PathTracer requires Shader Model 6.5 support.");
    if (!mpDevice->isFeatureSupported(Device::SupportedFeatures::RaytracingTier1_1))
        FALCOR_THROW("PathTracer requires Raytracing Tier 1.1 support.");

    mSERSupported = mpDevice->isFeatureSupported(Device::SupportedFeatures::ShaderExecutionReorderingAPI);

    parseProperties(props);
    validateOptions();

    // Create sample generator.
    mpSampleGenerator = SampleGenerator::create(mpDevice, mStaticParams.sampleGenerator);

    // Create resolve pass. This doesn't depend on the scene so can be created here.
    auto defines = mStaticParams.getDefines(*this);
    mpResolvePass = ComputePass::create(mpDevice, ProgramDesc().addShaderLibrary(kResolvePassFilename).csEntry("main"), defines, false);

    // Note: The other programs are lazily created in updatePrograms() because a scene needs to be present when creating them.

    mpPixelStats = std::make_unique<PixelStats>(mpDevice);
    mpPixelDebug = std::make_unique<PixelDebug>(mpDevice);
}

void PathTracer::setProperties(const Properties& props)
{
    const auto prevTracePassMode = mStaticParams.tracePassMode;
    parseProperties(props);
    validateOptions();
    if (auto lightBVHSampler = dynamic_cast<LightBVHSampler*>(mpEmissiveSampler.get()))
        lightBVHSampler->setOptions(mLightBVHOptions);
    if (mpRTXDI)
        mpRTXDI->setOptions(mRTXDIOptions);
    if (props.has("lightFieldOptions") || props.has(kUseReSTIRPT))
    {
        mpReSTIRPathTracing.reset();
        resetPrograms();
    }
    else if (mpReSTIRPathTracing && props.has(kReSTIRPathTracingOptions))
        mpReSTIRPathTracing->setOptions(mReSTIRPathTracingOptions);
    if (mStaticParams.tracePassMode != prevTracePassMode)
        resetPrograms();
    mRecompile = true;
    mOptionsChanged = true;
}

void PathTracer::setNominalEPIBand(float viewRadius, uint32_t rowRadius, float residualRadius)
{
    FALCOR_CHECK(mStaticParams.useReSTIRPT && mpReSTIRPathTracing &&
        !mReSTIRPathTracingOptions.useTemporalResampling,
        "Render an initialized spatial-only ReSTIR frame before a nominal band-only update");
    mLightField.setNominalEPIBand(viewRadius, rowRadius, residualRadius);
    // No resource recreation or shader recompilation. Invalidate band-dependent
    // cached candidates, and notify downstream accumulation of the changed estimator.
    mpReSTIRPathTracing->resetLightFieldHistory();
    mOptionsChanged = true;
}

void PathTracer::parseProperties(const Properties& props)
{
    const bool previousDecoupled = mpReSTIRPathTracing ? mpReSTIRPathTracing->getOptions().useDecoupledShading :
        mReSTIRPathTracingOptions.useDecoupledShading;
    for (const auto& [key, value] : props)
    {
        // Rendering parameters
        if (key == kSamplesPerPixel)
            mStaticParams.samplesPerPixel = value;
        else if (key == kMaxSurfaceBounces)
            mStaticParams.maxSurfaceBounces = value;
        else if (key == kMaxDiffuseBounces)
            mStaticParams.maxDiffuseBounces = value;
        else if (key == kMaxSpecularBounces)
            mStaticParams.maxSpecularBounces = value;
        else if (key == kMaxTransmissionBounces)
            mStaticParams.maxTransmissionBounces = value;

        // Sampling parameters
        else if (key == kSampleGenerator)
            mStaticParams.sampleGenerator = value;
        else if (key == kFixedSeed)
        {
            mParams.fixedSeed = value;
            mParams.useFixedSeed = true;
        }
        else if (key == kUseBSDFSampling)
            mStaticParams.useBSDFSampling = value;
        else if (key == kUseRussianRoulette)
            mStaticParams.useRussianRoulette = value;
        else if (key == kUseNEE)
            mStaticParams.useNEE = value;
        else if (key == kUseMIS)
            mStaticParams.useMIS = value;
        else if (key == kMISHeuristic)
            mStaticParams.misHeuristic = value;
        else if (key == kMISPowerExponent)
            mStaticParams.misPowerExponent = value;
        else if (key == kEmissiveSampler)
            mStaticParams.emissiveSampler = value;
        else if (key == kLightBVHOptions)
            mLightBVHOptions = value;
        else if (key == kUseRTXDI)
            mStaticParams.useRTXDI = value;
        else if (key == kRTXDIOptions)
            mRTXDIOptions = value;
        else if (key == kUseReSTIRPT)
            mStaticParams.useReSTIRPT = value;
        else if (key == kReSTIRPathTracingOptions)
        {
            mReSTIRPathTracingOptions = value;
            const Properties restirProperties = value;
            if (restirProperties.has("useDecoupledShading")) mDecoupledShadingExplicit = true;
            else mReSTIRPathTracingOptions.useDecoupledShading = previousDecoupled;
        }
        else if (key == "lightFieldOptions")
            mLightField.setOptions(value);

        // Material parameters
        else if (key == kUseAlphaTest)
            mStaticParams.useAlphaTest = value;
        else if (key == kAdjustShadingNormals)
            mStaticParams.adjustShadingNormals = value;
        else if (key == kMaxNestedMaterials)
            mStaticParams.maxNestedMaterials = value;
        else if (key == kUseLightsInDielectricVolumes)
            mStaticParams.useLightsInDielectricVolumes = value;
        else if (key == kDisableCaustics)
            mStaticParams.disableCaustics = value;
        else if (key == kSpecularRoughnessThreshold)
            mParams.specularRoughnessThreshold = value;
        else if (key == kPrimaryLodMode)
            mStaticParams.primaryLodMode = value;
        else if (key == kLODBias)
            mParams.lodBias = value;

        // Denoising parameters
        else if (key == kUseNRDDemodulation)
            mStaticParams.useNRDDemodulation = value;

        // Scheduling parameters
        else if (key == kUseSER)
            mStaticParams.useSER = value;
        else if (key == kTracePassMode)
            mStaticParams.tracePassMode = value;

        // Output parameters
        else if (key == kOutputSize)
            mOutputSizeSelection = value;
        else if (key == kFixedOutputSize)
            mFixedOutputSize = value;
        else if (key == kColorFormat)
            mStaticParams.colorFormat = value;

        else
            logWarning("Unknown property '{}' in PathTracer properties.", key);
    }

    // Resolve after parsing both property blocks, independent of dictionary order.
    // Explicit choices persist through unrelated property updates.
    if (!mDecoupledShadingExplicit)
        mReSTIRPathTracingOptions.useDecoupledShading = mLightField.getOptions().representation == "Quilt";

    if (props.has(kMaxSurfaceBounces))
    {
        // Initialize bounce counts to 'maxSurfaceBounces' if they weren't explicitly set.
        if (!props.has(kMaxDiffuseBounces))
            mStaticParams.maxDiffuseBounces = mStaticParams.maxSurfaceBounces;
        if (!props.has(kMaxSpecularBounces))
            mStaticParams.maxSpecularBounces = mStaticParams.maxSurfaceBounces;
        if (!props.has(kMaxTransmissionBounces))
            mStaticParams.maxTransmissionBounces = mStaticParams.maxSurfaceBounces;
    }
    else
    {
        // Initialize surface bounces.
        mStaticParams.maxSurfaceBounces =
            std::max(mStaticParams.maxDiffuseBounces, std::max(mStaticParams.maxSpecularBounces, mStaticParams.maxTransmissionBounces));
    }

    bool maxSurfaceBouncesNeedsAdjustment = mStaticParams.maxSurfaceBounces < mStaticParams.maxDiffuseBounces ||
                                            mStaticParams.maxSurfaceBounces < mStaticParams.maxSpecularBounces ||
                                            mStaticParams.maxSurfaceBounces < mStaticParams.maxTransmissionBounces;

    // Show a warning if maxSurfaceBounces will be adjusted in validateOptions().
    if (props.has(kMaxSurfaceBounces) && maxSurfaceBouncesNeedsAdjustment)
    {
        logWarning(
            "'{}' is set lower than '{}', '{}' or '{}' and will be increased.",
            kMaxSurfaceBounces,
            kMaxDiffuseBounces,
            kMaxSpecularBounces,
            kMaxTransmissionBounces
        );
    }
}

uint32_t PathTracer::getMaxFixedSamplesPerPixel() const
{
    if (mLightField.enabled())
        return mStaticParams.useReSTIRPT ? kMaxLightFieldSamplesPerPixel : kMaxLightFieldPathTracingSamplesPerPixel;
    return mStaticParams.useReSTIRPT ? kMaxFixedReSTIRSamplesPerPixel : kMaxFixedPathTracingSamplesPerPixel;
}

bool PathTracer::useSerialSampleAccumulation() const
{
    // The schedulers trace all samples for a pixel serially. Accumulate full-precision
    // colour directly to avoid a >4 GiB per-sample buffer at high fixed SPP.
    // Auxiliary outputs retain their existing per-sample storage/resolve path.
    return !mLightField.enabled() && !mStaticParams.useReSTIRPT && mFixedSampleCount &&
        mStaticParams.samplesPerPixel > kMaxSamplesPerPixel && mStaticParams.colorFormat == ColorFormat::RGBA32F &&
        !mOutputGuideData && !mOutputNRDData && !mOutputNRDAdditionalData;
}

void PathTracer::validateOptions()
{
    if (mLightField.enabled())
    {
        FALCOR_CHECK(mLightField.getOptions().interlacedSpatialMode != "QuiltNearest" || !mStaticParams.useReSTIRPT,
            "LF QuiltNearest supports native PT only; ReSTIR inverse mappings use native panel coordinates");
        FALCOR_CHECK(mStaticParams.tracePassMode == TracePassMode::MinimalPayload, "LF requires tracePassMode=MinimalPayload");
        if (mLightField.getOptions().repurposingMode == "AnchorRGBCopy" || mLightField.getOptions().repurposingMode == "AnchorRGBShift")
            FALCOR_CHECK(mStaticParams.useReSTIRPT && !mReSTIRPathTracingOptions.useTemporalResampling,
                "LF anchor RGB reuse requires ReSTIR with temporal reuse disabled");
        if (mLightField.getOptions().repurposingMode == "AnchorRGBShift")
            FALCOR_CHECK(!mReSTIRPathTracingOptions.sampleDI, "LF AnchorRGBShift requires separate direct lighting (sampleDI=false)");
        FALCOR_CHECK(!mStaticParams.useRTXDI, "LF does not support RTXDI");
        FALCOR_CHECK(mStaticParams.sampleGenerator == SAMPLE_GENERATOR_TINY_UNIFORM, "LF requires TinyUniform transport sampling");
        FALCOR_CHECK(mStaticParams.primaryLodMode == TexLODMode::Mip0, "LF requires primaryLodMode=Mip0; central-camera ray differentials are unsupported");
        if (mStaticParams.useReSTIRPT)
        {
            FALCOR_CHECK(mReSTIRPathTracingOptions.sampleDI || !mLightField.getOptions().repurposing ||
                (mLightField.getOptions().repurposingMode == "AnchorRGBCopy" || mLightField.getOptions().repurposingMode == "AnchorRGBShift"),
                "LF separate direct lighting requires repurposing=false so every target traces its own direct estimate");
            FALCOR_CHECK(!mReSTIRPathTracingOptions.useAreaReservoirs, "LF uses lightFieldOptions.filter, not thin-lens useAreaReservoirs");
            FALCOR_CHECK(!mReSTIRPathTracingOptions.useDecoupledShading || mLightField.getOptions().representation == "Quilt",
                "LF decoupled shading requires a quilt; interlaced shading is unchanged");
            const bool pointQuilt = mLightField.getOptions().representation == "Quilt" && mLightField.getOptions().filter == "Point";
            FALCOR_CHECK(!mReSTIRPathTracingOptions.temporalUpdateForDynamicScene || pointQuilt,
                "LF dynamic temporal reuse requires a Point quilt");
            FALCOR_CHECK(!mReSTIRPathTracingOptions.temporalUpdateForDynamicScene || !mStaticParams.useLightTileRIS,
                "Quilt dynamic temporal reuse does not support light-tile RIS replay");
            FALCOR_CHECK(!mReSTIRPathTracingOptions.enableSpecularMotionVectors && !mReSTIRPathTracingOptions.enableDisocclusionMotionVectors,
                "LF does not support central-camera specular/disocclusion motion vectors");
            FALCOR_CHECK(!mReSTIRPathTracingOptions.useReservoirCompression, "LF requires full-precision reservoir hits for invertible transport");
            FALCOR_CHECK(mReSTIRPathTracingOptions.shiftMapping == ReSTIRPT::ShiftMapping::Hybrid || mReSTIRPathTracingOptions.shiftMapping == ReSTIRPT::ShiftMapping::Reconnection,
                "LF supports Reconnection and Hybrid shift mapping");
            FALCOR_CHECK(mReSTIRPathTracingOptions.retraceScheduleType == ReSTIRPT::RetraceScheduleType::Compact, "LF requires Compact retrace scheduling");
        }
    }
    if (mParams.specularRoughnessThreshold < 0.f || mParams.specularRoughnessThreshold > 1.f)
    {
        logWarning("'specularRoughnessThreshold' has invalid value. Clamping to range [0,1].");
        mParams.specularRoughnessThreshold = std::clamp(mParams.specularRoughnessThreshold, 0.f, 1.f);
    }

    // Static parameters.
    const uint32_t maxSamplesPerPixel = getMaxFixedSamplesPerPixel();
    if (mStaticParams.samplesPerPixel < 1 || mStaticParams.samplesPerPixel > maxSamplesPerPixel)
    {
        logWarning("'samplesPerPixel' must be in the range [1, {}]. Clamping to this range.", maxSamplesPerPixel);
        mStaticParams.samplesPerPixel = std::clamp(mStaticParams.samplesPerPixel, 1u, maxSamplesPerPixel);
    }

    auto clampBounces = [](uint32_t& bounces, const std::string& name)
    {
        if (bounces > kMaxBounces)
        {
            logWarning("'{}' exceeds the maximum supported bounces. Clamping to {}.", name, kMaxBounces);
            bounces = kMaxBounces;
        }
    };

    clampBounces(mStaticParams.maxSurfaceBounces, kMaxSurfaceBounces);
    clampBounces(mStaticParams.maxDiffuseBounces, kMaxDiffuseBounces);
    clampBounces(mStaticParams.maxSpecularBounces, kMaxSpecularBounces);
    clampBounces(mStaticParams.maxTransmissionBounces, kMaxTransmissionBounces);

    // Make sure maxSurfaceBounces is at least as many as any of diffuse, specular or transmission.
    uint32_t minSurfaceBounces =
        std::max(mStaticParams.maxDiffuseBounces, std::max(mStaticParams.maxSpecularBounces, mStaticParams.maxTransmissionBounces));
    mStaticParams.maxSurfaceBounces = std::max(mStaticParams.maxSurfaceBounces, minSurfaceBounces);

    if (mStaticParams.primaryLodMode == TexLODMode::RayCones)
    {
        logWarning("Unsupported tex lod mode. Defaulting to Mip0.");
        mStaticParams.primaryLodMode = TexLODMode::Mip0;
    }

    if (mStaticParams.useSER && !mSERSupported)
    {
        logWarning("Shader Execution Reordering (SER) is not supported on this device. Disabling SER.");
        mStaticParams.useSER = false;
    }
}

Properties PathTracer::getProperties() const
{
    if (auto lightBVHSampler = dynamic_cast<LightBVHSampler*>(mpEmissiveSampler.get()))
    {
        mLightBVHOptions = lightBVHSampler->getOptions();
    }

    Properties props;

    // Rendering parameters
    props[kSamplesPerPixel] = mStaticParams.samplesPerPixel;
    props[kMaxSurfaceBounces] = mStaticParams.maxSurfaceBounces;
    props[kMaxDiffuseBounces] = mStaticParams.maxDiffuseBounces;
    props[kMaxSpecularBounces] = mStaticParams.maxSpecularBounces;
    props[kMaxTransmissionBounces] = mStaticParams.maxTransmissionBounces;

    // Sampling parameters
    props[kSampleGenerator] = mStaticParams.sampleGenerator;
    if (mParams.useFixedSeed)
        props[kFixedSeed] = mParams.fixedSeed;
    props[kUseBSDFSampling] = mStaticParams.useBSDFSampling;
    props[kUseRussianRoulette] = mStaticParams.useRussianRoulette;
    props[kUseNEE] = mStaticParams.useNEE;
    props[kUseMIS] = mStaticParams.useMIS;
    props[kMISHeuristic] = mStaticParams.misHeuristic;
    props[kMISPowerExponent] = mStaticParams.misPowerExponent;
    props[kEmissiveSampler] = mStaticParams.emissiveSampler;
    if (mStaticParams.emissiveSampler == EmissiveLightSamplerType::LightBVH)
        props[kLightBVHOptions] = mLightBVHOptions;
    props[kUseRTXDI] = mStaticParams.useRTXDI;
    props[kRTXDIOptions] = mRTXDIOptions;
    props[kUseReSTIRPT] = mStaticParams.useReSTIRPT;
    props[kReSTIRPathTracingOptions] = mReSTIRPathTracingOptions;
    props["lightFieldOptions"] = mLightField.getOptions();

    // Material parameters
    props[kUseAlphaTest] = mStaticParams.useAlphaTest;
    props[kAdjustShadingNormals] = mStaticParams.adjustShadingNormals;
    props[kMaxNestedMaterials] = mStaticParams.maxNestedMaterials;
    props[kUseLightsInDielectricVolumes] = mStaticParams.useLightsInDielectricVolumes;
    props[kDisableCaustics] = mStaticParams.disableCaustics;
    props[kSpecularRoughnessThreshold] = mParams.specularRoughnessThreshold;
    props[kPrimaryLodMode] = mStaticParams.primaryLodMode;
    props[kLODBias] = mParams.lodBias;

    // Denoising parameters
    props[kUseNRDDemodulation] = mStaticParams.useNRDDemodulation;

    // Scheduling parameters
    props[kUseSER] = mStaticParams.useSER;
    props[kTracePassMode] = mStaticParams.tracePassMode;

    // Output parameters
    props[kOutputSize] = mOutputSizeSelection;
    if (mOutputSizeSelection == RenderPassHelpers::IOSize::Fixed)
        props[kFixedOutputSize] = mFixedOutputSize;
    props[kColorFormat] = mStaticParams.colorFormat;

    return props;
}

RenderPassReflection PathTracer::reflect(const CompileData& compileData)
{
    RenderPassReflection reflector;
    const uint2 sz = RenderPassHelpers::calculateIOSize(mOutputSizeSelection, mFixedOutputSize, compileData.defaultTexDims);

    auto inputs = kInputChannels;
    if (mLightField.enabled()) inputs[0].optional = true;
    addRenderPassInputs(reflector, inputs);
    addRenderPassOutputs(reflector, kOutputChannels, ResourceBindFlags::UnorderedAccess, sz);
    return reflector;
}

void PathTracer::setFrameDim(const uint2 frameDim)
{
    auto prevFrameDim = mParams.frameDim;
    auto prevScreenTiles = mParams.screenTiles;

    mParams.frameDim = frameDim;
    if (mParams.frameDim.x > kMaxFrameDimension || mParams.frameDim.y > kMaxFrameDimension)
    {
        FALCOR_THROW("Frame dimensions up to {} pixels width/height are supported.", kMaxFrameDimension);
    }

    // Tile dimensions have to be powers-of-two.
    FALCOR_ASSERT(isPowerOf2(kScreenTileDim.x) && isPowerOf2(kScreenTileDim.y));
    FALCOR_ASSERT(kScreenTileDim.x == (1 << kScreenTileBits.x) && kScreenTileDim.y == (1 << kScreenTileBits.y));
    mParams.screenTiles = div_round_up(mParams.frameDim, kScreenTileDim);

    if (any(mParams.frameDim != prevFrameDim) || any(mParams.screenTiles != prevScreenTiles))
    {
        mVarsChanged = true;
    }
}

void PathTracer::setScene(RenderContext* pRenderContext, const ref<Scene>& pScene)
{
    mUpdateFlagsConnection = {};
    mUpdateFlags = IScene::UpdateFlags::None;

    mpScene = pScene;
    mLFWasSceneAnimated = false;
    mParams.frameCount = 0;
    mParams.frameDim = {};
    mParams.screenTiles = {};

    // Need to recreate modules when the scene changes.
    mpRTXDI = nullptr;
    mpReSTIRPathTracing = nullptr;

    resetPrograms();
    resetLighting();

    if (mpScene)
    {
        mUpdateFlagsConnection = mpScene->getUpdateFlagsSignal().connect([&](IScene::UpdateFlags flags) { mUpdateFlags |= flags; });

        if (pScene->hasGeometryType(Scene::GeometryType::Custom))
        {
            logWarning("PathTracer: This render pass does not support custom primitives.");
        }

        validateOptions();
    }
}


void PathTracer::execute(RenderContext* pRenderContext, const RenderData& renderData)
{
    if (!beginFrame(pRenderContext, renderData))
        return;

    // Update shader program specialization.
    updatePrograms();

    // Prepare resources.
    prepareResources(pRenderContext, renderData);

    // Prepare the path tracer parameter block.
    // This should be called after all resources have been created.
    preparePathTracer(renderData);

    // Generate paths at primary hits.
    if (!mLightField.enabled()) generatePaths(pRenderContext, renderData);
    else if (mpReSTIRPathTracing && mStaticParams.useReSTIRPT)
    {
        mpReSTIRPathTracing->setPathTracerParams({mParams.frameDim, mParams.screenTiles, mParams.frameCount, mParams.seed, mParams.lodBias, mParams.specularRoughnessThreshold});
        mpReSTIRPathTracing->selectLightFieldAnchors(pRenderContext);
    }

    // Update RTXDI.
    if (mpRTXDI)
    {
        const auto& pMotionVectors = renderData.getTexture(kInputMotionVectors);
        mpRTXDI->update(pRenderContext, pMotionVectors);
    }

    // Trace pass.
    FALCOR_ASSERT(mpTracePass);
    tracePass(pRenderContext, renderData, *mpTracePass);
    if (mpTraceLFDIPass) tracePass(pRenderContext, renderData, *mpTraceLFDIPass);

    // Launch separate passes to trace delta reflection and transmission paths.
    // These guide passes populate both the NRD delta-path guide buffers (when requested) and the ReSTIR PT specular
    // motion vector buffers (when requested), so we run them if either output is needed.
    const bool specularMVecEnabled = mpReSTIRPathTracing && mStaticParams.useReSTIRPT && mpReSTIRPathTracing->getOptions().enableSpecularMotionVectors;
    if (mOutputNRDAdditionalData || specularMVecEnabled)
    {
        FALCOR_ASSERT(mpTraceDeltaReflectionPass && mpTraceDeltaTransmissionPass);
        tracePass(pRenderContext, renderData, *mpTraceDeltaReflectionPass);
        tracePass(pRenderContext, renderData, *mpTraceDeltaTransmissionPass);
    }

    // ReSTIR PT update.
    if (mpReSTIRPathTracing && mStaticParams.useReSTIRPT)
    {
        const auto& pMotionVectors = renderData.getTexture(kInputMotionVectors);
        const auto& pVBuffer = renderData.getTexture(kInputVBuffer);
        const auto& pColorBuffer = renderData.getTexture(kOutputColor);
        mpReSTIRPathTracing->updateReSTIRPT(pRenderContext, pMotionVectors, pVBuffer, pColorBuffer);

        if (mOutputGuideData || mOutputNRDData)
        {
            mpReSTIRPathTracing->fetchDenoiserData(
                pRenderContext, renderData.getTexture(kInputVBuffer),
                mpSampleGuideData,
                renderData.getTexture(kOutputNRDEmission),
                renderData.getTexture(kOutputNRDDiffuseRadianceHitDist),
                renderData.getTexture(kOutputNRDSpecularRadianceHitDist),
                renderData.getTexture(kOutputNRDDeltaReflectionRadianceHitDist),
                renderData.getTexture(kOutputNRDDeltaTransmissionRadianceHitDist),
                renderData.getTexture(kOutputNRDResidualRadianceHitDist),
                renderData.getTexture(kOutputColor)
            );
        }

        resolveReSTIRPTPass(pRenderContext, renderData);
    }

    // Resolve pass.
    if (mLightField.enabled())
    {
        auto var = mpResolveLightField->getRootVar();
        mLightField.bindShaderData(var["gLF"]);
        var["gTargetColor"] = mpLFTargetColor;
        if (mStaticParams.useReSTIRPT)
        {
            if (mpReSTIRPathTracing->useLFAnchorRGBShift())
                var["gFinalIndirect"] = mpReSTIRPathTracing->getLightFieldFinalIndirect();
            else if (mpReSTIRPathTracing->useLFInterlacedRGBReuse() && mpReSTIRPathTracing->useLFDecoupledShading())
                var["gConditionalColor"] = mpReSTIRPathTracing->getLightFieldConditionalColor();
            else if (!mpReSTIRPathTracing->useLFDecoupledShading()) var["gReservoirs"] = mpReSTIRPathTracing->getReservoirs();
        }
        if (mLightField.getOptions().repurposingMode == "AnchorRGBCopy")
            var["gTargetGroups"] = mpReSTIRPathTracing->getLightFieldTargetGroups();
        var["gOutput"] = renderData.getTexture(kOutputColor);
        mpResolveLightField->execute(pRenderContext, uint3(mParams.frameDim, 1));
    }
    else resolvePass(pRenderContext, renderData);

    endFrame(pRenderContext, renderData);
}

void PathTracer::renderUI(Gui::Widgets& widget)
{
    bool dirty = false;

    // Rendering options.
    dirty |= renderRenderingUI(widget);

    // Stats and debug options.
    renderStatsUI(widget);
    dirty |= renderDebugUI(widget);

    if (dirty)
    {
        validateOptions();
        mOptionsChanged = true;
    }
}

bool PathTracer::renderRenderingUI(Gui::Widgets& widget)
{
    bool dirty = false;
    bool runtimeDirty = false;

    if (mFixedSampleCount)
    {
        dirty |= widget.var("Samples/pixel", mStaticParams.samplesPerPixel, 1u, getMaxFixedSamplesPerPixel());
    }
    else
        widget.text("Samples/pixel: Variable");
    widget.tooltip(
        "Number of samples per pixel. One path is traced for each sample.\n\n"
        "When the '" +
        kInputSampleCount + "' input is connected, the number of samples per pixel is loaded from the texture."
    );

    if (widget.var("Max surface bounces", mStaticParams.maxSurfaceBounces, 0u, kMaxBounces))
    {
        // Allow users to change the max surface bounce parameter in the UI to clamp all other surface bounce parameters.
        mStaticParams.maxDiffuseBounces = std::min(mStaticParams.maxDiffuseBounces, mStaticParams.maxSurfaceBounces);
        mStaticParams.maxSpecularBounces = std::min(mStaticParams.maxSpecularBounces, mStaticParams.maxSurfaceBounces);
        mStaticParams.maxTransmissionBounces = std::min(mStaticParams.maxTransmissionBounces, mStaticParams.maxSurfaceBounces);
        dirty = true;
    }
    widget.tooltip(
        "Maximum number of surface bounces (diffuse + specular + transmission).\n"
        "Note that specular reflection events from a material with a roughness greater than specularRoughnessThreshold are also classified "
        "as diffuse events."
    );

    dirty |= widget.var("Max diffuse bounces", mStaticParams.maxDiffuseBounces, 0u, kMaxBounces);
    widget.tooltip("Maximum number of diffuse bounces.\n0 = direct only\n1 = one indirect bounce etc.");

    dirty |= widget.var("Max specular bounces", mStaticParams.maxSpecularBounces, 0u, kMaxBounces);
    widget.tooltip("Maximum number of specular bounces.\n0 = direct only\n1 = one indirect bounce etc.");

    dirty |= widget.var("Max transmission bounces", mStaticParams.maxTransmissionBounces, 0u, kMaxBounces);
    widget.tooltip("Maximum number of transmission bounces.\n0 = no transmission\n1 = one transmission bounce etc.");

    if (mStaticParams.useReSTIRPT && (mStaticParams.maxSurfaceBounces != mStaticParams.maxDiffuseBounces ||
                                      mStaticParams.maxSurfaceBounces != mStaticParams.maxSpecularBounces ||
                                      mStaticParams.maxSurfaceBounces != mStaticParams.maxTransmissionBounces))
    {
        widget.textWrapped(
            "Warning: ReSTIR PT results can be biased when the maximum surface, diffuse, specular, and transmission bounce counts are not "
            "equal."
        );
    }

    // Sampling options.

    if (widget.dropdown("Sample generator", SampleGenerator::getGuiDropdownList(), mStaticParams.sampleGenerator))
    {
        mpSampleGenerator = SampleGenerator::create(mpDevice, mStaticParams.sampleGenerator);
        dirty = true;
    }

    dirty |= widget.checkbox("BSDF importance sampling", mStaticParams.useBSDFSampling);
    widget.tooltip(
        "BSDF importance sampling should normally be enabled.\n\n"
        "If disabled, cosine-weighted hemisphere sampling is used for debugging purposes"
    );

    dirty |= widget.checkbox("Russian roulette", mStaticParams.useRussianRoulette);
    widget.tooltip("Use russian roulette to terminate low throughput paths.");

    dirty |= widget.checkbox("Next-event estimation (NEE)", mStaticParams.useNEE);
    widget.tooltip("Use next-event estimation.\nThis option enables direct illumination sampling at each path vertex.");

    dirty |= widget.checkbox("Use light tile RIS", mStaticParams.useLightTileRIS);
    widget.tooltip("Use light tile RIS for direct illumination.");

    if (mStaticParams.useNEE)
    {
        dirty |= widget.checkbox("Multiple importance sampling (MIS)", mStaticParams.useMIS);
        widget.tooltip(
            "When enabled, BSDF sampling is combined with light sampling for the environment map and emissive lights.\n"
            "Note that MIS has currently no effect on analytic lights."
        );

        if (mStaticParams.useMIS)
        {
            dirty |= widget.dropdown("MIS heuristic", mStaticParams.misHeuristic);

            if (mStaticParams.misHeuristic == MISHeuristic::PowerExp)
            {
                dirty |= widget.var("MIS power exponent", mStaticParams.misPowerExponent, 0.01f, 10.f);
            }
        }

        if (mpScene && mpScene->useEmissiveLights())
        {
            if (auto group = widget.group("Emissive sampler"))
            {
                if (widget.dropdown("Emissive sampler", mStaticParams.emissiveSampler))
                {
                    resetLighting();
                    dirty = true;
                }
                widget.tooltip("Selects which light sampler to use for importance sampling of emissive geometry.", true);

                if (mpEmissiveSampler)
                {
                    if (mpEmissiveSampler->renderUI(group))
                        mOptionsChanged = true;
                }
            }
        }
    }

    if (auto group = widget.group("RTXDI"))
    {
        dirty |= widget.checkbox("Enabled", mStaticParams.useRTXDI);
        widget.tooltip("Use RTXDI for direct illumination.");
        if (mpRTXDI)
            dirty |= mpRTXDI->renderUI(group);
    }

    if (mStaticParams.useLightTileRIS && mpLightTileResampling)
    {
        dirty |= mpLightTileResampling->renderUI(widget);
    }

    if (auto group = widget.group("ReSTIR PT"))
    {
        dirty |= widget.checkbox("Enabled", mStaticParams.useReSTIRPT);
        widget.tooltip("Use ReSTIR PT for indirect illumination.");
        if (mpReSTIRPathTracing)
        {
            const bool previousDecoupled = mpReSTIRPathTracing->getOptions().useDecoupledShading;
            dirty |= mpReSTIRPathTracing->renderUI(group);
            if (previousDecoupled != mpReSTIRPathTracing->getOptions().useDecoupledShading)
            {
                mDecoupledShadingExplicit = true;
                mReSTIRPathTracingOptions.useDecoupledShading = mpReSTIRPathTracing->getOptions().useDecoupledShading;
            }
        }
    }

    if (mLightField.interlaced())
    {
        if (auto group = widget.group("LF joint EPI selection"))
        {
            auto options = mLightField.getOptions();
            const bool supported = options.neighbors == "JointSpatioAngular" && options.ssatSampler == "Race" &&
                options.epiGuided && !options.angularRefill;
            if (supported)
            {
                bool enabled = options.jointPoolBuilder == "EPI";
                bool changed = group.checkbox("Joint EPI weighted", enabled);
                if (changed)
                {
                    options.jointPoolBuilder = enabled ? "EPI" : "Analytic";
                    if (!enabled) options.epiCompatibilityAlpha = 0.f;
                    options.jointNeighborSelection = "Weighted";
                }
                if (enabled)
                {
                    changed |= group.var("Joint neighbor budget", options.epiNeighbors, 0u, 8u);
                    changed |= group.var("Reuse rounds", options.rounds, 1u, 8u);
                    changed |= group.var("Source view budget", options.epiSourceViewBudget, 1u, 64u);
                    changed |= group.var("Allowed view radius", options.angularRadius, 1u, 32u);
                    changed |= group.var("Row radius", options.epiRowRadius, 0u, 8u);
                    changed |= group.var("EPI sigma X", options.epiSigmaX, 0.01f, 100.f);
                    changed |= group.var("EPI sigma Y", options.epiSigmaY, 0.01f, 100.f);
                    bool uniform = options.epiScoreMode == "Uniform";
                    changed |= group.checkbox("Uniform score diagnostic", uniform);
                    options.epiScoreMode = uniform ? "Uniform" : "Gaussian";
                    if (uniform && !options.repurposing)
                    {
                        changed |= group.var("Compatibility blend", options.epiCompatibilityAlpha, 0.f, 1.f);
                        group.tooltip("Position and normal guidance with a uniform floor. Zero is uniform; one is pure compatibility.");
                        if (options.epiCompatibilityAlpha > 0.f)
                        {
                            changed |= group.var("Compatibility solid angle", options.epiCompatibilitySolidAngle, 0.0001f, 1.f);
                            changed |= group.var("Compatibility normal power", options.epiCompatibilityNormalPower, 0.f, 64.f);
                        }
                    }
                    else options.epiCompatibilityAlpha = 0.f;
                    changed |= group.var("Distance cutoff (0 disables)", options.epiDistanceCutoff, 0.f, 100.f);
                }
                if (changed)
                {
                    Properties props;
                    props["lightFieldOptions"] = options;
                    setProperties(props);
                    dirty = true;
                }
            }
            else group.text("EPI requires JointSpatioAngular, EPI guidance, no refill, and SSAT sampler Race.");
        }
    }

    if (mLightField.enabled() && !mLightField.interlaced() && mLightField.getOptions().neighbors == "QuiltEPIDisk")
    {
        if (auto group = widget.group("Quilt EPI reuse"))
        {
            auto options = mLightField.getOptions();
            bool changed = group.checkbox("Combined spatial + angular", options.quiltCombinedSA);
            if (changed && options.quiltCombinedSA) options.quiltPureEPI = false;
            group.tooltip("One reuse round: same-view disk donors and pure EPI donors from other views share one reservoir update.");
            if (options.quiltCombinedSA)
            {
                changed |= group.var("Disk radius (view pixels)", options.spatialRadius, 0.01f, 256.f);
                changed |= group.var("Spatial donors", options.spatialNeighbors, 0u, 8u);
                changed |= group.var("Angular donors", options.angularNeighbors, 0u, 8u);
                changed |= group.var("Other views (0 = all)", options.quiltAngularViewCount, 0u, mLightField.getParams().viewCount - 1u);
                group.tooltip("Maximum other views in the centered in-bounds EPI interval. Unavailable proposals remain empty.");
            }
            else
            {
                group.text("6 fixed proposals per target.");
                changed |= group.checkbox("Pure EPI angular sampling", options.quiltPureEPI);
                group.tooltip("Up to six distinct other views from all in-bounds EPI projections. No spatial disk jitter or visibility filtering.");
                if (options.quiltPureEPI)
                    group.text("Uses all in-bounds other views. Fewer than six available views leave empty slots.");
                else
                {
                    changed |= group.var("Disk radius (view pixels)", options.spatialRadius, 0.01f, 256.f);
                    changed |= group.var("View count (0 = all)", options.quiltViewCount, 0u, mLightField.getParams().viewCount);
                    group.tooltip("Centered view window including this view, shifted at the first/last view to retain the requested count.");
                }
            }
            if (changed)
            {
                Properties props;
                props["lightFieldOptions"] = options;
                setProperties(props);
                dirty = true;
            }
        }
    }

    if (auto group = widget.group("Material controls"))
    {
        dirty |= widget.checkbox("Alpha test", mStaticParams.useAlphaTest);
        widget.tooltip("Use alpha testing on non-opaque triangles.");

        dirty |= widget.checkbox("Adjust shading normals on secondary hits", mStaticParams.adjustShadingNormals);
        widget.tooltip(
            "Enables adjustment of the shading normals to reduce the risk of black pixels due to back-facing vectors.\nDoes not apply to "
            "primary hits which is configured in GBuffer.",
            true
        );

        dirty |= widget.var("Max nested materials", mStaticParams.maxNestedMaterials, 2u, 4u);
        widget.tooltip("Maximum supported number of nested materials.");

        dirty |= widget.checkbox("Use lights in dielectric volumes", mStaticParams.useLightsInDielectricVolumes);
        widget.tooltip(
            "Use lights inside of volumes (transmissive materials). We typically don't want this because lights are occluded by the "
            "interface."
        );

        dirty |= widget.checkbox("Disable caustics", mStaticParams.disableCaustics);
        widget.tooltip("Disable sampling of caustic light paths (i.e. specular events after diffuse events).");

        runtimeDirty |= widget.var("Specular roughness threshold", mParams.specularRoughnessThreshold, 0.f, 1.f);
        widget.tooltip(
            "Specular reflection events are only classified as specular if the material's roughness value is equal or smaller than this "
            "threshold. Otherwise they are classified diffuse."
        );

        dirty |= widget.dropdown("Primary LOD Mode", mStaticParams.primaryLodMode);
        widget.tooltip("Texture LOD mode at primary hit");

        runtimeDirty |= widget.var("TexLOD bias", mParams.lodBias, -16.f, 16.f, 0.01f);
    }

    if (auto group = widget.group("Denoiser options"))
    {
        dirty |= widget.checkbox("Use NRD demodulation", mStaticParams.useNRDDemodulation);
        widget.tooltip("Global switch for NRD demodulation");
    }

    if (auto group = widget.group("Scheduling options"))
    {
        if (group.dropdown("Trace pass", mStaticParams.tracePassMode))
        {
            resetPrograms();
            dirty = true;
        }
        group.tooltip(
            "Selects which ray tracing trace shader implementation to use.\n"
            "Default (Full Payload) uses a larger payload that allows handling hit in the closest hit shader.\n"
            "Minimal Payload keeps path state in raygen and uses a smaller ray payload."
        );

        dirty |= widget.checkbox("Use SER", mStaticParams.useSER);
        widget.tooltip("Use Shader Execution Reordering (SER) to improve GPU utilization.");
    }

    if (auto group = widget.group("Output options"))
    {
        // Switch to enable/disable path tracer output.
        dirty |= widget.checkbox("Enable output", mEnabled);

        // Controls for output size.
        // When output size requirements change, we'll trigger a graph recompile to update the render pass I/O sizes.
        if (widget.dropdown("Output size", mOutputSizeSelection))
            requestRecompile();
        if (mOutputSizeSelection == RenderPassHelpers::IOSize::Fixed)
        {
            if (widget.var("Size in pixels", mFixedOutputSize, 32u, 16384u))
                requestRecompile();
        }

        dirty |= widget.dropdown("Color format", mStaticParams.colorFormat);
        widget.tooltip("Selects the color format used for internal per-sample color and denoiser buffers");
    }

    if (dirty)
        mRecompile = true;
    return dirty || runtimeDirty;
}

bool PathTracer::renderDebugUI(Gui::Widgets& widget)
{
    bool dirty = false;

    if (auto group = widget.group("Debugging"))
    {
        dirty |= group.checkbox("Use fixed seed", mParams.useFixedSeed);
        group.tooltip(
            "Forces a fixed random seed for each frame.\n\n"
            "This should produce exactly the same image each frame, which can be useful for debugging."
        );
        if (mParams.useFixedSeed)
        {
            dirty |= group.var("Seed", mParams.fixedSeed);
        }

        mpPixelDebug->renderUI(group);
    }

    return dirty;
}

void PathTracer::renderStatsUI(Gui::Widgets& widget)
{
    if (auto g = widget.group("Statistics"))
    {
        // Show ray stats
        mpPixelStats->renderUI(g);
    }
}

bool PathTracer::onMouseEvent(const MouseEvent& mouseEvent)
{
    return mpPixelDebug->onMouseEvent(mouseEvent);
}

void PathTracer::reset()
{
    mParams.frameCount = 0;
    if (mLightField.enabled() && mpReSTIRPathTracing) mpReSTIRPathTracing->resetLightFieldHistory();
}

PathTracer::TracePass::TracePass(
    ref<Device> pDevice,
    const std::string& name,
    const std::string& passDefine,
    const std::string& shaderLibrary,
    const ref<Scene>& pScene,
    const DefineList& defines,
    const TypeConformanceList& globalTypeConformances
)
    : name(name), passDefine(passDefine)
{
    const uint32_t kRayTypeScatter = 0;
    const uint32_t kMissScatter = 0;

    bool useSER = defines.at("USE_SER") == "1";

    ProgramDesc desc;
    desc.addShaderModules(pScene->getShaderModules());
    desc.addShaderLibrary(shaderLibrary);
    if (defines.at("USE_LIGHT_FIELD") == "1") desc.setCompilerFlags(SlangCompilerFlags::FloatingPointModePrecise);
    if (pDevice->getType() == Device::Type::D3D12)
        desc.addCompilerArguments({"-Xdxc", "-disable-payload-qualifiers"}); // TODO WAR: Dxc requires that all fields carry payload access qualifiers.
    if (pDevice->getType() == Device::Type::D3D12 && useSER)
        desc.addCompilerArguments({"-Xdxc", "-enable-lifetime-markers"});
    if (pDevice->getType() == Device::Type::D3D12 && pDevice->isFeatureSupported(Device::SupportedFeatures::CoopVector))
        desc.setShaderModel(ShaderModel::SM6_9); // Required for CoopVector on D3D12 devices
    desc.setMaxPayloadSize(getTracePassMaxPayloadSize(getTracePassModeFromFilename(shaderLibrary), defines.at("USE_RESTIRPT") == "1"));

    desc.setMaxAttributeSize(pScene->getRaytracingMaxAttributeSize());
    desc.setMaxTraceRecursionDepth(1);
    if (!pScene->hasProceduralGeometry())
        desc.setRtPipelineFlags(RtPipelineFlags::SkipProceduralPrimitives);

    // Create ray tracing binding table.
    pBindingTable = RtBindingTable::create(1, 1, pScene->getGeometryCount());

    // Specify entry point for raygen and miss shaders.
    // The raygen shader needs type conformances for *all* materials in the scene.
    // The miss shader doesn't need need any type conformances because it does not use materials.
    pBindingTable->setRayGen(desc.addRayGen("rayGen", globalTypeConformances));
    pBindingTable->setMiss(kMissScatter, desc.addMiss("scatterMiss"));

    // Specify hit group entry points for every combination of geometry and material type.
    // The code for each hit group gets specialized for the actual types it's operating on.
    // First query which material types the scene has.
    auto materialTypes = pScene->getMaterialSystem().getMaterialTypes();

    for (const auto materialType : materialTypes)
    {
        auto typeConformances = pScene->getMaterialSystem().getTypeConformances(materialType);

        // Add hit groups for triangles.
        if (auto geometryIDs = pScene->getGeometryIDs(Scene::GeometryType::TriangleMesh, materialType); !geometryIDs.empty())
        {
            auto shaderID =
                desc.addHitGroup("scatterTriangleClosestHit", "scatterTriangleAnyHit", "", typeConformances, to_string(materialType));
            pBindingTable->setHitGroup(kRayTypeScatter, geometryIDs, shaderID);
        }

        // Add hit groups for displaced triangle meshes.
        if (auto geometryIDs = pScene->getGeometryIDs(Scene::GeometryType::DisplacedTriangleMesh, materialType); !geometryIDs.empty())
        {
            auto shaderID = desc.addHitGroup(
                "scatterDisplacedTriangleMeshClosestHit", "", "displacedTriangleMeshIntersection", typeConformances, to_string(materialType)
            );
            pBindingTable->setHitGroup(kRayTypeScatter, geometryIDs, shaderID);
        }

        // Add hit groups for curves.
        if (auto geometryIDs = pScene->getGeometryIDs(Scene::GeometryType::Curve, materialType); !geometryIDs.empty())
        {
            auto shaderID = desc.addHitGroup("scatterCurveClosestHit", "", "curveIntersection", typeConformances, to_string(materialType));
            pBindingTable->setHitGroup(kRayTypeScatter, geometryIDs, shaderID);
        }

        // Add hit groups for SDF grids.
        if (auto geometryIDs = pScene->getGeometryIDs(Scene::GeometryType::SDFGrid, materialType); !geometryIDs.empty())
        {
            auto shaderID =
                desc.addHitGroup("scatterSdfGridClosestHit", "", "sdfGridIntersection", typeConformances, to_string(materialType));
            pBindingTable->setHitGroup(kRayTypeScatter, geometryIDs, shaderID);
        }
    }

    pProgram = Program::create(pDevice, desc, defines);
}


void PathTracer::TracePass::prepareProgram(ref<Device> pDevice, const DefineList& defines)
{
    FALCOR_ASSERT(pProgram != nullptr && pBindingTable != nullptr);
    pProgram->setDefines(defines);
    if (!passDefine.empty())
        pProgram->addDefine(passDefine, passDefine == "LF_DESTINATION_DI" ? "1" : "");
    pVars = RtProgramVars::create(pDevice, pProgram, pBindingTable);
}

void PathTracer::resetPrograms()
{
    mpTracePass = nullptr;
    mpTraceLFDIPass = nullptr;
    mpTraceDeltaReflectionPass = nullptr;
    mpTraceDeltaTransmissionPass = nullptr;
    mpGeneratePaths = nullptr;
    mpReflectTypes = nullptr;
    mpResolveReSTIRPTPass = nullptr;

    mRecompile = true;
}

void PathTracer::updatePrograms()
{
    FALCOR_ASSERT(mpScene);

    if (mRecompile == false)
        return;

    // If we get here, a change that require recompilation of shader programs has occurred.
    // This may be due to change of scene defines, type conformances, shader modules, or other changes that require recompilation.
    // When type conformances and/or shader modules change, the programs need to be recreated. We assume programs have been reset upon such
    // changes. When only defines have changed, it is sufficient to update the existing programs and recreate the program vars.

    auto defines = mStaticParams.getDefines(*this);
    const auto tracePassFilename = getTracePassFilename(mStaticParams.tracePassMode);
    TypeConformanceList globalTypeConformances;
    mpScene->getTypeConformances(globalTypeConformances);

    // Create trace pass.
    if (!mpTracePass)
        mpTracePass = TracePass::create(mpDevice, "tracePass", "", tracePassFilename, mpScene, defines, globalTypeConformances);

    mpTracePass->prepareProgram(mpDevice, defines);
    if (mLightField.getOptions().repurposingMode == "AnchorRGBShift")
    {
        if (!mpTraceLFDIPass)
            mpTraceLFDIPass = TracePass::create(mpDevice, "LF destination direct lighting", "LF_DESTINATION_DI",
                tracePassFilename, mpScene, defines, globalTypeConformances);
        mpTraceLFDIPass->prepareProgram(mpDevice, defines);
    }
    else mpTraceLFDIPass = nullptr;

    // Create specialized trace passes.
    // Run delta guide trace passes when NRD additional data is requested, or when ReSTIR PT's specular motion vector
    // path is enabled (the guide passes are also responsible for writing the specular delta motion vectors).
    const bool specularMVecEnabled = mpReSTIRPathTracing && mStaticParams.useReSTIRPT && mpReSTIRPathTracing->getOptions().enableSpecularMotionVectors;
    if (mOutputNRDAdditionalData || specularMVecEnabled)
    {
        if (!mpTraceDeltaReflectionPass)
            mpTraceDeltaReflectionPass =
                TracePass::create(mpDevice, "traceDeltaReflectionPass", "DELTA_REFLECTION_PASS", tracePassFilename, mpScene, defines, globalTypeConformances);
        if (!mpTraceDeltaTransmissionPass)
            mpTraceDeltaTransmissionPass = TracePass::create(
                mpDevice, "traceDeltaTransmissionPass", "DELTA_TRANSMISSION_PASS", tracePassFilename, mpScene, defines, globalTypeConformances
            );

        mpTraceDeltaReflectionPass->prepareProgram(mpDevice, defines);
        mpTraceDeltaTransmissionPass->prepareProgram(mpDevice, defines);
    }

    // Create compute passes.
    ProgramDesc baseDesc;
    mpScene->getShaderModules(baseDesc.shaderModules);
    baseDesc.addTypeConformances(globalTypeConformances);

    if (!mpGeneratePaths)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kGeneratePathsFilename).csEntry("main");
        mpGeneratePaths = ComputePass::create(mpDevice, desc, defines, false);
    }
    if (!mpReflectTypes)
    {
        ProgramDesc desc = baseDesc;
        desc.addShaderLibrary(kReflectTypesFile).csEntry("main");
        mpReflectTypes = ComputePass::create(mpDevice, desc, defines, false);
    }

    auto preparePass = [&](ref<ComputePass> pass)
    {
        // Note that we must use set instead of add defines to replace any stale state.
        pass->getProgram()->setDefines(defines);

        // Recreate program vars. This may trigger recompilation if needed.
        // Note that program versions are cached, so switching to a previously used specialization is faster.
        pass->setVars(nullptr);
    };
    preparePass(mpGeneratePaths);
    preparePass(mpResolvePass);
    preparePass(mpReflectTypes);
    if (mLightField.enabled())
    {
        if (!mpResolveLightField)
        {
            ProgramDesc desc = baseDesc;
            desc.addShaderLibrary("RenderPasses/PathTracer/ResolveLightField.cs.slang").csEntry("main");
            mpResolveLightField = ComputePass::create(mpDevice, desc, defines, false);
        }
        preparePass(mpResolveLightField);
    }

    if (mpReSTIRPathTracing)
    {
        if (!mpResolveReSTIRPTPass)
        {
            ProgramDesc desc = baseDesc;
            desc.addShaderLibrary(kResolveReSTIRPTPassFilename).csEntry("main");
            mpResolveReSTIRPTPass = ComputePass::create(mpDevice, desc, defines, false);
        }
        preparePass(mpResolveReSTIRPTPass);

        mpReSTIRPathTracing->updatePrograms();
    }
    mVarsChanged = true;
    mRecompile = false;
}

void PathTracer::prepareResources(RenderContext* pRenderContext, const RenderData& renderData)
{
    if (mLightField.enabled())
    {
        const uint32_t colors = mLightField.getOptions().repurposingMode == "AnchorRGBCopy" ?
            mpReSTIRPathTracing->getLightFieldGroupCount() : mLightField.targetCount();
        if (!mpLFTargetColor || mpLFTargetColor->getElementCount() != colors)
        {
            mpLFTargetColor = mpDevice->createStructuredBuffer(sizeof(float4), colors, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
            mVarsChanged = true;
        }
        return;
    }
    // Compute allocation requirements for paths and output samples.
    // Note that the sample buffers are padded to whole tiles, while the max path count depends on actual frame dimension.
    // If we don't have a fixed sample count, assume the worst case.
    uint32_t spp = mFixedSampleCount ? mStaticParams.samplesPerPixel : kMaxSamplesPerPixel;
    uint32_t tileCount = mParams.screenTiles.x * mParams.screenTiles.y;
    const uint32_t sampleCount = tileCount * kScreenTileDim.x * kScreenTileDim.y * spp;
    const uint32_t screenPixelCount = mParams.frameDim.x * mParams.frameDim.y;
    const uint32_t pathCount = screenPixelCount * spp;

    // Allocate output sample offset buffer if needed.
    // This buffer stores the output offset to where the samples for each pixel are stored consecutively.
    // The offsets are local to the current tile, so 16-bit format is sufficient and reduces bandwidth usage.
    if (!mFixedSampleCount)
    {
        if (!mpSampleOffset || mpSampleOffset->getWidth() != mParams.frameDim.x || mpSampleOffset->getHeight() != mParams.frameDim.y)
        {
            FALCOR_ASSERT(kScreenTileDim.x * kScreenTileDim.y * kMaxSamplesPerPixel <= (1u << 16));
            mpSampleOffset = mpDevice->createTexture2D(
                mParams.frameDim.x,
                mParams.frameDim.y,
                ResourceFormat::R16Uint,
                1,
                1,
                nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess
            );
            mVarsChanged = true;
        }
    }

    auto var = mpReflectTypes->getRootVar();

    // Allocate per-sample buffers.
    // For the special case of fixed 1 spp, the output is written out directly and this buffer is not needed.
    if ((!mFixedSampleCount || mStaticParams.samplesPerPixel > 1) && !useSerialSampleAccumulation())
    {
        if (!mpSampleColor || mpSampleColor->getElementCount() < sampleCount || mVarsChanged)
        {
            mpSampleColor = mpDevice->createStructuredBuffer(
                var["sampleColor"],
                sampleCount,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
                MemoryType::DeviceLocal,
                nullptr,
                false
            );
            mVarsChanged = true;
        }
    }

    if (useSerialSampleAccumulation() && mpSampleColor)
    {
        mpSampleColor = nullptr;
        mVarsChanged = true;
    }

    if (mOutputGuideData && (!mpSampleGuideData || mpSampleGuideData->getElementCount() < sampleCount || mVarsChanged))
    {
        mpSampleGuideData = mpDevice->createStructuredBuffer(
            var["sampleGuideData"],
            sampleCount,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
            MemoryType::DeviceLocal,
            nullptr,
            false
        );
        mVarsChanged = true;
    }

    if (mOutputNRDData && (!mpSampleNRDRadiance || mpSampleNRDRadiance->getElementCount() < sampleCount || mVarsChanged))
    {
        mpSampleNRDRadiance = mpDevice->createStructuredBuffer(
            var["sampleNRDRadiance"],
            sampleCount,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
            MemoryType::DeviceLocal,
            nullptr,
            false
        );
        mpSampleNRDHitDist = mpDevice->createStructuredBuffer(
            var["sampleNRDHitDist"],
            sampleCount,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
            MemoryType::DeviceLocal,
            nullptr,
            false
        );
        mpSampleNRDPrimaryHitNeeOnDelta = mpDevice->createStructuredBuffer(
            var["sampleNRDPrimaryHitNeeOnDelta"],
            sampleCount,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
            MemoryType::DeviceLocal,
            nullptr,
            false
        );
        mpSampleNRDEmission = mpDevice->createStructuredBuffer(
            var["sampleNRDEmission"],
            sampleCount,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
            MemoryType::DeviceLocal,
            nullptr,
            false
        );
        mpSampleNRDReflectance = mpDevice->createStructuredBuffer(
            var["sampleNRDReflectance"],
            sampleCount,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess,
            MemoryType::DeviceLocal,
            nullptr,
            false
        );
        mVarsChanged = true;
    }
}

void PathTracer::preparePathTracer(const RenderData& renderData)
{
    // Create path tracer parameter block if needed.
    if (!mpPathTracerBlock || mVarsChanged)
    {
        auto reflector = mpReflectTypes->getProgram()->getReflector()->getParameterBlock("pathTracer");
        mpPathTracerBlock = ParameterBlock::create(mpDevice, reflector);
        FALCOR_ASSERT(mpPathTracerBlock);
        mVarsChanged = true;
    }

    // Bind resources.
    auto var = mpPathTracerBlock->getRootVar();
    bindShaderData(var, renderData);

    // Create and bind path tracer block for ReSTIR PT.
    if (mStaticParams.useReSTIRPT && mpReSTIRPathTracing)
    {
        if (mVarsChanged || !mpReSTIRPathTracing->getPathTracerBlock())
            mpReSTIRPathTracing->createPathTracerBlock();
        bindShaderData(mpReSTIRPathTracing->getPathTracerBlock()->getRootVar(), renderData);
    }
}

void PathTracer::resetLighting()
{
    // Retain the options for the emissive sampler.
    if (auto lightBVHSampler = dynamic_cast<LightBVHSampler*>(mpEmissiveSampler.get()))
    {
        mLightBVHOptions = lightBVHSampler->getOptions();
    }

    mpEmissiveSampler = nullptr;
    mpEnvMapSampler = nullptr;
    mRecompile = true;
}

void PathTracer::prepareMaterials(RenderContext* pRenderContext)
{
    // This functions checks for scene changes that require shader recompilation.
    // Whenever materials or geometry is added/removed to the scene, we reset the shader programs to trigger
    // recompilation with the correct defines, type conformances, shader modules, and binding table.

    if (is_set(mUpdateFlags, IScene::UpdateFlags::RecompileNeeded) || is_set(mUpdateFlags, IScene::UpdateFlags::GeometryChanged))
    {
        resetPrograms();
    }
}

bool PathTracer::prepareLighting(RenderContext* pRenderContext)
{
    bool lightingChanged = false;

    if (is_set(mUpdateFlags, IScene::UpdateFlags::RenderSettingsChanged))
    {
        lightingChanged = true;
        mRecompile = true;
    }

    if (is_set(mUpdateFlags, IScene::UpdateFlags::SDFGridConfigChanged))
    {
        mRecompile = true;
    }

    if (is_set(mUpdateFlags, IScene::UpdateFlags::EnvMapChanged))
    {
        mpEnvMapSampler = nullptr;
        lightingChanged = true;
        mRecompile = true;
    }

    if (mpScene->useEnvLight())
    {
        if (!mpEnvMapSampler)
        {
            mpEnvMapSampler = std::make_unique<EnvMapSampler>(mpDevice, mpScene->getEnvMap());
            lightingChanged = true;
            mRecompile = true;
        }
    }
    else
    {
        if (mpEnvMapSampler)
        {
            mpEnvMapSampler = nullptr;
            lightingChanged = true;
            mRecompile = true;
        }
    }

    // Request the light collection if emissive lights are enabled.
    if (mpScene->getRenderSettings().useEmissiveLights)
    {
        mpScene->getILightCollection(pRenderContext);
    }

    if (mpScene->useEmissiveLights())
    {
        if (!mpEmissiveSampler)
        {
            const auto& pLights = mpScene->getILightCollection(pRenderContext);
            FALCOR_ASSERT(pLights && pLights->getActiveLightCount(pRenderContext) > 0);
            FALCOR_ASSERT(!mpEmissiveSampler);

            switch (mStaticParams.emissiveSampler)
            {
            case EmissiveLightSamplerType::Uniform:
                mpEmissiveSampler = std::make_unique<EmissiveUniformSampler>(pRenderContext, mpScene->getILightCollection(pRenderContext));
                break;
            case EmissiveLightSamplerType::LightBVH:
                mpEmissiveSampler =
                    std::make_unique<LightBVHSampler>(pRenderContext, mpScene->getILightCollection(pRenderContext), mLightBVHOptions);
                break;
            case EmissiveLightSamplerType::Power:
                mpEmissiveSampler = std::make_unique<EmissivePowerSampler>(pRenderContext, mpScene->getILightCollection(pRenderContext));
                break;
            default:
                FALCOR_THROW("Unknown emissive light sampler type");
            }
            lightingChanged = true;
            mRecompile = true;
        }
    }
    else
    {
        if (mpEmissiveSampler)
        {
            // Retain the options for the emissive sampler.
            if (auto lightBVHSampler = dynamic_cast<LightBVHSampler*>(mpEmissiveSampler.get()))
            {
                mLightBVHOptions = lightBVHSampler->getOptions();
            }

            mpEmissiveSampler = nullptr;
            lightingChanged = true;
            mRecompile = true;
        }
    }

    if (mpEmissiveSampler)
    {
        lightingChanged |= mpEmissiveSampler->update(pRenderContext, mpScene->getILightCollection(pRenderContext));
        auto defines = mpEmissiveSampler->getDefines();
        if (mpTracePass && mpTracePass->pProgram->addDefines(defines))
            mRecompile = true;
    }

    return lightingChanged;
}

void PathTracer::prepareRTXDI(RenderContext* pRenderContext)
{
    if (mStaticParams.useRTXDI)
    {
        if (!mpRTXDI)
            mpRTXDI = std::make_unique<RTXDI>(mpScene, mRTXDIOptions);

        // Emit warning if enabled while using spp != 1.
        if (!mFixedSampleCount || mStaticParams.samplesPerPixel != 1)
        {
            logWarning("Using RTXDI with samples/pixel != 1 will only generate one RTXDI sample reused for all pixel samples.");
        }
    }
    else
    {
        mpRTXDI = nullptr;
    }
}

void PathTracer::setNRDData(const ShaderVar& var, const RenderData& renderData) const
{
    var["sampleRadiance"] = mpSampleNRDRadiance;
    var["sampleHitDist"] = mpSampleNRDHitDist;
    var["samplePrimaryHitNEEOnDelta"] = mpSampleNRDPrimaryHitNeeOnDelta;
    var["sampleEmission"] = mpSampleNRDEmission;
    var["sampleReflectance"] = mpSampleNRDReflectance;
    var["primaryHitEmission"] = renderData.getTexture(kOutputNRDEmission);
    var["primaryHitDiffuseReflectance"] = renderData.getTexture(kOutputNRDDiffuseReflectance);
    var["primaryHitSpecularReflectance"] = renderData.getTexture(kOutputNRDSpecularReflectance);
    var["deltaReflectionReflectance"] = renderData.getTexture(kOutputNRDDeltaReflectionReflectance);
    var["deltaReflectionEmission"] = renderData.getTexture(kOutputNRDDeltaReflectionEmission);
    var["deltaReflectionNormWRoughMaterialID"] = renderData.getTexture(kOutputNRDDeltaReflectionNormWRoughMaterialID);
    var["deltaReflectionPathLength"] = renderData.getTexture(kOutputNRDDeltaReflectionPathLength);
    var["deltaReflectionHitDist"] = renderData.getTexture(kOutputNRDDeltaReflectionHitDist);
    var["deltaTransmissionReflectance"] = renderData.getTexture(kOutputNRDDeltaTransmissionReflectance);
    var["deltaTransmissionEmission"] = renderData.getTexture(kOutputNRDDeltaTransmissionEmission);
    var["deltaTransmissionNormWRoughMaterialID"] = renderData.getTexture(kOutputNRDDeltaTransmissionNormWRoughMaterialID);
    var["deltaTransmissionPathLength"] = renderData.getTexture(kOutputNRDDeltaTransmissionPathLength);
    var["deltaTransmissionPosW"] = renderData.getTexture(kOutputNRDDeltaTransmissionPosW);
}

void PathTracer::bindShaderData(const ShaderVar& var, const RenderData& renderData, bool useLightSampling) const
{
    if (mLightField.enabled())
    {
        mLightField.bindShaderData(var["lightField"]);
        var["lfTargetColor"] = mpLFTargetColor;
    }
    // Bind static resources that don't change per frame.
    if (mVarsChanged)
    {
        if (useLightSampling && mpEnvMapSampler)
            mpEnvMapSampler->bindShaderData(var["envMapSampler"]);

        var["sampleOffset"] = mpSampleOffset; // Can be nullptr
        var["sampleColor"] = mpSampleColor;
        var["sampleGuideData"] = mpSampleGuideData;
    }

    // Bind runtime data.
    setNRDData(var["outputNRD"], renderData);

    ref<Texture> pViewDir;
    if (mpScene && mpScene->getCamera()->getApertureRadius() > 0.f)
    {
        pViewDir = renderData.getTexture(kInputViewDir);
        if (!pViewDir)
            logWarning("Depth-of-field requires the '{}' input. Expect incorrect rendering.", kInputViewDir);
    }

    ref<Texture> pSampleCount;
    if (!mFixedSampleCount)
    {
        pSampleCount = renderData.getTexture(kInputSampleCount);
        if (!pSampleCount)
            FALCOR_THROW("PathTracer: Missing sample count input texture");
    }

    var["params"].setBlob(mParams);

    const ref<Texture>& pInputVBuffer = renderData.getTexture(kInputVBuffer);
    var["vbuffer"] = (mpReSTIRPathTracing && mStaticParams.useReSTIRPT)
                            ? mpReSTIRPathTracing->getVBuffer(pInputVBuffer)
                            : pInputVBuffer;

    var["viewDir"] = pViewDir;         // Can be nullptr
    var["sampleCount"] = pSampleCount; // Can be nullptr
    var["outputColor"] = renderData.getTexture(kOutputColor);

    if (useLightSampling && mpEmissiveSampler)
    {
        // TODO: Do we have to bind this every frame?
        mpEmissiveSampler->bindShaderData(var["emissiveSampler"]);
    }

    if (mStaticParams.useReSTIRPT && mpReSTIRPathTracing)
    {
        auto restirptVar = var.findMember("restirpt");
        if (restirptVar.isValid())
            mpReSTIRPathTracing->setShaderData(restirptVar);
    }

    if (mStaticParams.useLightTileRIS && mpLightTileResampling && useLightSampling)
    {
        mpLightTileResampling->setLightsShaderData(var["lightTileRIS"]["lights"]);
        var["lightTileRIS"]["lightTileData"] = mpLightTileResampling->getLightTileData();
    }
}

bool PathTracer::beginFrame(RenderContext* pRenderContext, const RenderData& renderData)
{
    const auto& pOutputColor = renderData.getTexture(kOutputColor);
    FALCOR_ASSERT(pOutputColor);

    // Set output frame dimension.
    setFrameDim(uint2(pOutputColor->getWidth(), pOutputColor->getHeight()));

    // Validate all I/O sizes match the expected size.
    // If not, we'll disable the path tracer to give the user a chance to fix the configuration before re-enabling it.
    bool resolutionMismatch = false;
    auto validateChannels = [&](const auto& channels)
    {
        for (const auto& channel : channels)
        {
            auto pTexture = renderData.getTexture(channel.name);
            if (pTexture && (pTexture->getWidth() != mParams.frameDim.x || pTexture->getHeight() != mParams.frameDim.y))
                resolutionMismatch = true;
        }
    };
    validateChannels(kInputChannels);
    validateChannels(kOutputChannels);

    if (mEnabled && resolutionMismatch)
    {
        logError("PathTracer I/O sizes don't match. The pass will be disabled.");
        mEnabled = false;
    }

    if (mpScene == nullptr || !mEnabled)
    {
        pRenderContext->clearUAV(pOutputColor->getUAV().get(), float4(0.f));

        // Set refresh flag if changes that affect the output have occured.
        // This is needed to ensure other passes get notified when the path tracer is enabled/disabled.
        if (mOptionsChanged)
        {
            auto& dict = renderData.getDictionary();
            auto flags = dict.getValue(kRenderPassRefreshFlags, Falcor::RenderPassRefreshFlags::None);
            if (mOptionsChanged)
                flags |= Falcor::RenderPassRefreshFlags::RenderOptionsChanged;
            dict[Falcor::kRenderPassRefreshFlags] = flags;
        }

        return false;
    }

    if (mLightField.enabled())
    {
        mLightField.beginFrame(mParams.frameDim, *mpScene->getCamera());
        FALCOR_CHECK(renderData[kInputSampleCount] == nullptr, "LF does not support a screen-space sampleCount input");
        for (const auto& channel : kOutputChannels)
            FALCOR_CHECK(channel.name == kOutputColor || renderData[channel.name] == nullptr, "LF currently supports only raw HDR color output (requested '{}')", channel.name);
    }

    // Update materials.
    prepareMaterials(pRenderContext);

    // Update the env map and emissive sampler to the current frame.
    bool lightingChanged = prepareLighting(pRenderContext);

    // Prepare RTXDI.
    prepareRTXDI(pRenderContext);
    if (mpRTXDI)
        mpRTXDI->beginFrame(pRenderContext, mParams.frameDim);

    // Publish this frame's seed before handing parameters to ReSTIR. Otherwise
    // normal-view spatial reuse uses the preceding frame's seed, even offline.
    mParams.seed = mParams.useFixedSeed ? mParams.fixedSeed : mParams.frameCount;

    // Prepare ReSTIR PT.
    if (mStaticParams.useReSTIRPT)
    {
        if (!mpReSTIRPathTracing)
        {
            resetPrograms();
            auto defines = mStaticParams.getDefines(*this);
            if (renderData[kOutputDuplicationMap] != nullptr) mReSTIRPathTracingOptions.computeTemporalDuplication = true;
            mpReSTIRPathTracing = std::make_unique<ReSTIRPathTracing>(mpScene, defines, mReSTIRPathTracingOptions, mLightField.enabled() ? &mLightField : nullptr);
        }
    }

    if (mpReSTIRPathTracing)
    {
        if (mLightField.enabled())
        {
            const auto cameraFlags = IScene::UpdateFlags::CameraMoved | IScene::UpdateFlags::CameraPropertiesChanged |
                IScene::UpdateFlags::CameraSwitched | IScene::UpdateFlags::SceneGraphChanged;
            if (mpReSTIRPathTracing->useLFQuiltMotionVectors())
            {
                // Previous TLAS contains previous INSTANCE transforms, sharing
                // current BLAS. Permit rigid animation, but reset for deforming
                // geometry, topology/material/light changes and unknown scenes.
                auto allowed = cameraFlags;
                const auto scene = dynamic_cast<const Scene*>(mpScene.get());
                const bool animated = scene && scene->isAnimated();
                if (mReSTIRPathTracingOptions.temporalUpdateForDynamicScene && animated && !scene->hasProceduralGeometry())
                    allowed |= IScene::UpdateFlags::GeometryMoved;
                // Toggling animation initializes previous transforms to current;
                // that state no longer describes the history reservoirs.
                if ((mUpdateFlags & ~allowed) != IScene::UpdateFlags::None || mOptionsChanged || lightingChanged ||
                    animated != mLFWasSceneAnimated)
                    mpReSTIRPathTracing->resetLightFieldHistory();
                mLFWasSceneAnimated = animated;
            }
            else if ((mUpdateFlags & ~cameraFlags) != IScene::UpdateFlags::None || mOptionsChanged || lightingChanged ||
                !mLightField.temporalCameraCompatible() ||
                (mLightField.getOptions().temporalCameraMotion == "General" &&
                    is_set(mUpdateFlags, IScene::UpdateFlags::SceneGraphChanged)))
                mpReSTIRPathTracing->resetLightFieldHistory();
            // A scene-graph change can move geometry without changing the LF
            // camera. Invalidate geometry guidance even when history permits it.
            if (is_set(mUpdateFlags, IScene::UpdateFlags::SceneGraphChanged) ||
                (mpReSTIRPathTracing->useLFQuiltMotionVectors() && is_set(mUpdateFlags, IScene::UpdateFlags::GeometryMoved)))
                mpReSTIRPathTracing->invalidateLightFieldJointCache();
        }
        mpReSTIRPathTracing->setPathTracerParams({mParams.frameDim, mParams.screenTiles, mParams.frameCount, mParams.seed, mParams.lodBias, mParams.specularRoughnessThreshold});
        mpReSTIRPathTracing->setSharedStaticParams(mStaticParams.samplesPerPixel, mStaticParams.maxSurfaceBounces, mStaticParams.useNEE);
        mpReSTIRPathTracing->beginFrame(pRenderContext, mParams.frameDim, mParams.screenTiles, mRecompile);
    }

    if (mStaticParams.useLightTileRIS)
    {
        if (!mpLightTileResampling)
        {
            mpLightTileResampling = std::make_unique<LightTileResampling>(mpScene);
        }
        mpLightTileResampling->beginFrame(pRenderContext);
        mpLightTileResampling->generateLightTiles(pRenderContext);
        if (mpReSTIRPathTracing)
            mpReSTIRPathTracing->setInitialLightSampleCount(mpLightTileResampling->getOptions().initialLightSampleCount);
    }

    // Update refresh flag if changes that affect the output have occured.
    auto& dict = renderData.getDictionary();
    dict["disableGBufferDoF"] = mpReSTIRPathTracing && mStaticParams.useReSTIRPT && mpReSTIRPathTracing->getOptions().useAreaReservoirs;
    if (mOptionsChanged || lightingChanged)
    {
        auto flags = dict.getValue(kRenderPassRefreshFlags, Falcor::RenderPassRefreshFlags::None);
        if (mOptionsChanged)
            flags |= Falcor::RenderPassRefreshFlags::RenderOptionsChanged;
        if (lightingChanged)
            flags |= Falcor::RenderPassRefreshFlags::LightingChanged;
        dict[Falcor::kRenderPassRefreshFlags] = flags;
        mOptionsChanged = false;
    }

    // Check if GBuffer has adjusted shading normals enabled.
    bool gbufferAdjustShadingNormals = dict.getValue(Falcor::kRenderPassGBufferAdjustShadingNormals, false);
    if (gbufferAdjustShadingNormals != mGBufferAdjustShadingNormals)
    {
        mGBufferAdjustShadingNormals = gbufferAdjustShadingNormals;
        mRecompile = true;
    }

    const bool previousSerialSampleAccumulation = useSerialSampleAccumulation();
    // Check if fixed sample count should be used. When the sample count input is connected we load the count from there instead.
    mFixedSampleCount = renderData[kInputSampleCount] == nullptr;

    // Check if guide data should be generated.
    mOutputGuideData = renderData[kOutputAlbedo] != nullptr || renderData[kOutputSpecularAlbedo] != nullptr ||
                       renderData[kOutputIndirectAlbedo] != nullptr || renderData[kOutputGuideNormal] != nullptr ||
                       renderData[kOutputReflectionPosW] != nullptr;

    // Check if NRD data should be generated.
    mOutputNRDData = renderData[kOutputNRDDiffuseRadianceHitDist] != nullptr || renderData[kOutputNRDSpecularRadianceHitDist] != nullptr ||
                     renderData[kOutputNRDResidualRadianceHitDist] != nullptr || renderData[kOutputNRDEmission] != nullptr ||
                     renderData[kOutputNRDDiffuseReflectance] != nullptr || renderData[kOutputNRDSpecularReflectance] != nullptr;

    // Check if additional NRD data should be generated.
    bool prevOutputNRDAdditionalData = mOutputNRDAdditionalData;
    mOutputNRDAdditionalData =
        renderData[kOutputNRDDeltaReflectionRadianceHitDist] != nullptr ||
        renderData[kOutputNRDDeltaTransmissionRadianceHitDist] != nullptr || renderData[kOutputNRDDeltaReflectionReflectance] != nullptr ||
        renderData[kOutputNRDDeltaReflectionEmission] != nullptr || renderData[kOutputNRDDeltaReflectionNormWRoughMaterialID] != nullptr ||
        renderData[kOutputNRDDeltaReflectionPathLength] != nullptr || renderData[kOutputNRDDeltaReflectionHitDist] != nullptr ||
        renderData[kOutputNRDDeltaTransmissionReflectance] != nullptr || renderData[kOutputNRDDeltaTransmissionEmission] != nullptr ||
        renderData[kOutputNRDDeltaTransmissionNormWRoughMaterialID] != nullptr ||
        renderData[kOutputNRDDeltaTransmissionPathLength] != nullptr || renderData[kOutputNRDDeltaTransmissionPosW] != nullptr;
    if (mOutputNRDAdditionalData != prevOutputNRDAdditionalData)
        mRecompile = true;
    if (previousSerialSampleAccumulation != useSerialSampleAccumulation())
        mRecompile = true;

    // Track ReSTIR PT's specular motion vector option; toggling it changes both the set of trace passes we need
    // to create (delta reflection/transmission) and the OUTPUT_DELTA_MOTION_VECTORS macro.
    const bool specularMVecEnabled = mpReSTIRPathTracing && mStaticParams.useReSTIRPT && mpReSTIRPathTracing->getOptions().enableSpecularMotionVectors;
    if (specularMVecEnabled != mSpecularMVecEnabled)
    {
        mSpecularMVecEnabled = specularMVecEnabled;
        mRecompile = true;
    }

    if (mSpecularMVecEnabled && mStaticParams.tracePassMode != TracePassMode::MinimalPayload)
    {
        mStaticParams.tracePassMode = TracePassMode::MinimalPayload;
        resetPrograms();
    }

    // Enable pixel stats if rayCount or pathLength outputs are connected.
    if (renderData[kOutputRayCount] != nullptr || renderData[kOutputPathLength] != nullptr)
    {
        mpPixelStats->setEnabled(true);
    }

    mpPixelStats->beginFrame(pRenderContext, mParams.frameDim);
    mpPixelDebug->beginFrame(pRenderContext, mParams.frameDim);

    mUpdateFlags = IScene::UpdateFlags::None;

    return true;
}

void PathTracer::endFrame(RenderContext* pRenderContext, const RenderData& renderData)
{
    if (mLightField.enabled()) mLightField.endFrame();
    mpPixelStats->endFrame(pRenderContext);
    mpPixelDebug->endFrame(pRenderContext);

    auto copyTexture = [pRenderContext](Texture* pDst, const Texture* pSrc)
    {
        if (pDst && pSrc)
        {
            FALCOR_ASSERT(pDst && pSrc);
            FALCOR_ASSERT(pDst->getFormat() == pSrc->getFormat());
            FALCOR_ASSERT(pDst->getWidth() == pSrc->getWidth() && pDst->getHeight() == pSrc->getHeight());
            pRenderContext->copyResource(pDst, pSrc);
        }
        else if (pDst)
        {
            pRenderContext->clearUAV(pDst->getUAV().get(), uint4(0, 0, 0, 0));
        }
    };

    // Copy pixel stats to outputs if available.
    copyTexture(renderData.getTexture(kOutputRayCount).get(), mpPixelStats->getRayCountTexture(pRenderContext).get());
    copyTexture(renderData.getTexture(kOutputPathLength).get(), mpPixelStats->getPathLengthTexture().get());

    if (mpRTXDI)
        mpRTXDI->endFrame(pRenderContext);
    if (mpReSTIRPathTracing)
        mpReSTIRPathTracing->endFrame(pRenderContext);

    mVarsChanged = false;
    mParams.frameCount++;
}

void PathTracer::generatePaths(RenderContext* pRenderContext, const RenderData& renderData)
{
    FALCOR_PROFILE(pRenderContext, "generatePaths");

    // Check shader assumptions.
    // We launch one thread group per screen tile, with threads linearly indexed.
    const uint32_t tileSize = kScreenTileDim.x * kScreenTileDim.y;
    FALCOR_ASSERT(kScreenTileDim.x == 16 && kScreenTileDim.y == 16); // TODO: Remove this temporary limitation when Slang bug has been
                                                                     // fixed, see comments in shader.
    FALCOR_ASSERT(kScreenTileBits.x <= 4 && kScreenTileBits.y <= 4); // Since we use 8-bit deinterleave.
    FALCOR_ASSERT(mpGeneratePaths->getThreadGroupSize().x == tileSize);
    FALCOR_ASSERT(mpGeneratePaths->getThreadGroupSize().y == 1 && mpGeneratePaths->getThreadGroupSize().z == 1);

    // Additional specialization. This shouldn't change resource declarations.
    mpGeneratePaths->addDefine(
        "USE_VIEW_DIR", (mpScene->getCamera()->getApertureRadius() > 0 && renderData[kInputViewDir] != nullptr) ? "1" : "0"
    );
    mpGeneratePaths->addDefine("OUTPUT_GUIDE_DATA", mOutputGuideData ? "1" : "0");
    mpGeneratePaths->addDefine("OUTPUT_NRD_DATA", mOutputNRDData ? "1" : "0");
    mpGeneratePaths->addDefine("OUTPUT_NRD_ADDITIONAL_DATA", mOutputNRDAdditionalData ? "1" : "0");

    // Bind resources.
    auto var = mpGeneratePaths->getRootVar()["CB"]["gPathGenerator"];
    bindShaderData(var, renderData, false);

    mpScene->bindShaderData(mpGeneratePaths->getRootVar()["gScene"]);

    if (mpRTXDI)
        mpRTXDI->bindShaderData(mpGeneratePaths->getRootVar());

    // Launch one thread per pixel.
    // The dimensions are padded to whole tiles to allow re-indexing the threads in the shader.
    mpGeneratePaths->execute(pRenderContext, {mParams.screenTiles.x * tileSize, mParams.screenTiles.y, 1u});
}

void PathTracer::tracePass(RenderContext* pRenderContext, const RenderData& renderData, TracePass& tracePass)
{
    FALCOR_PROFILE(pRenderContext, tracePass.name);

    FALCOR_ASSERT(tracePass.pProgram != nullptr && tracePass.pBindingTable != nullptr && tracePass.pVars != nullptr);

    // Additional specialization. This shouldn't change resource declarations.
    const bool specularMVecEnabled = mpReSTIRPathTracing && mStaticParams.useReSTIRPT && mpReSTIRPathTracing->getOptions().enableSpecularMotionVectors;
    tracePass.pProgram->addDefine(
        "USE_VIEW_DIR", (mpScene->getCamera()->getApertureRadius() > 0 && renderData[kInputViewDir] != nullptr) ? "1" : "0"
    );
    tracePass.pProgram->addDefine("OUTPUT_GUIDE_DATA", mOutputGuideData ? "1" : "0");
    tracePass.pProgram->addDefine("OUTPUT_NRD_DATA", mOutputNRDData ? "1" : "0");
    tracePass.pProgram->addDefine("OUTPUT_NRD_ADDITIONAL_DATA", mOutputNRDAdditionalData ? "1" : "0");
    tracePass.pProgram->addDefine("OUTPUT_DELTA_MOTION_VECTORS", specularMVecEnabled ? "1" : "0");

    // Bind global resources.
    auto var = tracePass.pVars->getRootVar();

    if (mVarsChanged)
        mpSampleGenerator->bindShaderData(var);
    if (mpRTXDI)
        mpRTXDI->bindShaderData(var);

    if (specularMVecEnabled)
    {
        var["deltaReflectionMotionVectors"] = mpReSTIRPathTracing->getDeltaReflectionMotionVectors();
        var["deltaTransmissionMotionVectors"] = mpReSTIRPathTracing->getDeltaTransmissionMotionVectors();
    }

    mpPixelStats->prepareProgram(tracePass.pProgram, var);
    mpPixelDebug->prepareProgram(tracePass.pProgram, var);

    // Bind the path tracer.
    var["gPathTracer"] = mpPathTracerBlock;

    // Override vbuffer for ReSTIR PT film/lens sample (use randomized VBuffer for non-delta passes).
    if (mpReSTIRPathTracing && mStaticParams.useReSTIRPT)
    {
        const bool isDeltaPass = tracePass.name.find("Delta") != std::string::npos;
        var["gPathTracer"]["vbuffer"] = mpReSTIRPathTracing->getVBuffer(renderData.getTexture(kInputVBuffer), isDeltaPass);
    }

    // Full screen dispatch.
    uint3 dispatchDim(mParams.frameDim, mLightField.enabled() && mLightField.interlaced() ? 3u : 1u);
    if (mLightField.enabled() && mLightField.interlaced() && mStaticParams.useReSTIRPT &&
        mLightField.getOptions().repurposing && mLightField.getOptions().compactAnchorTracing &&
        tracePass.passDefine != "LF_DESTINATION_DI")
    {
        const uint32_t groups = mpReSTIRPathTracing->getLightFieldGroupCount();
        FALCOR_ASSERT(groups > 0);
        const uint32_t width = std::min(groups, 4096u);
        dispatchDim = uint3(width, div_round_up(groups, width), 1u);
    }
    mpScene->raytrace(pRenderContext, tracePass.pProgram.get(), tracePass.pVars, dispatchDim);
}

void PathTracer::resolveReSTIRPTPass(RenderContext* pRenderContext, const RenderData& renderData)
{
    if (mLightField.enabled()) return;
    if (!mStaticParams.useReSTIRPT)
        return;

    FALCOR_PROFILE(pRenderContext, "resolveReSTIRPTPass");

    auto var = mpResolveReSTIRPTPass->getRootVar()["CB"]["gResolveReSTIRPTPass"];
    mpScene->bindShaderData(mpResolveReSTIRPTPass->getRootVar()["gScene"]);
    mpPixelStats->prepareProgram(mpResolveReSTIRPTPass->getProgram(), mpResolveReSTIRPTPass->getRootVar());
    mpPixelDebug->prepareProgram(mpResolveReSTIRPTPass->getProgram(), mpResolveReSTIRPTPass->getRootVar());

    var["params"].setBlob(mParams);
    var["outputColor"] = renderData.getTexture(kOutputColor);
    var["vbuffer"] = renderData.getTexture(kInputVBuffer);
    var["motionVectors"] = renderData.getTexture(kInputMotionVectors);

    mpReSTIRPathTracing->setShaderVarForDuplicationMap(var);
    var["outDuplicationMap"] = renderData.getTexture(kOutputDuplicationMap);
    mpReSTIRPathTracing->setReservoirData(var);

    mpResolveReSTIRPTPass->execute(pRenderContext, {mParams.frameDim, 1u});
}

void PathTracer::resolvePass(RenderContext* pRenderContext, const RenderData& renderData)
{
    if (useSerialSampleAccumulation()) return;
    if (!mOutputGuideData && !mOutputNRDData && mFixedSampleCount && mStaticParams.samplesPerPixel == 1)
        return;

    FALCOR_PROFILE(pRenderContext, "resolvePass");

    // This pass is executed when multiple samples per pixel are used.
    // We launch one thread per pixel that computes the resolved color by iterating over the samples.
    // The samples are arranged in tiles with pixels in Morton order, with samples stored consecutively for each pixel.
    // With adaptive sampling, an extra sample offset lookup table computed by the path generation pass is used to
    // locate the samples for each pixel.

    // Additional specialization. This shouldn't change resource declarations.
    mpResolvePass->addDefine("OUTPUT_GUIDE_DATA", mOutputGuideData ? "1" : "0");
    mpResolvePass->addDefine("OUTPUT_NRD_DATA", mOutputNRDData ? "1" : "0");

    // Bind resources.
    auto var = mpResolvePass->getRootVar()["CB"]["gResolvePass"];
    var["params"].setBlob(mParams);
    var["sampleCount"] = renderData.getTexture(kInputSampleCount); // Can be nullptr
    var["outputColor"] = renderData.getTexture(kOutputColor);
    var["outputAlbedo"] = renderData.getTexture(kOutputAlbedo);
    var["outputSpecularAlbedo"] = renderData.getTexture(kOutputSpecularAlbedo);
    var["outputIndirectAlbedo"] = renderData.getTexture(kOutputIndirectAlbedo);
    var["outputGuideNormal"] = renderData.getTexture(kOutputGuideNormal);
    var["outputReflectionPosW"] = renderData.getTexture(kOutputReflectionPosW);
    var["outputNRDDiffuseRadianceHitDist"] = renderData.getTexture(kOutputNRDDiffuseRadianceHitDist);
    var["outputNRDSpecularRadianceHitDist"] = renderData.getTexture(kOutputNRDSpecularRadianceHitDist);
    var["outputNRDDeltaReflectionRadianceHitDist"] = renderData.getTexture(kOutputNRDDeltaReflectionRadianceHitDist);
    var["outputNRDDeltaTransmissionRadianceHitDist"] = renderData.getTexture(kOutputNRDDeltaTransmissionRadianceHitDist);
    var["outputNRDResidualRadianceHitDist"] = renderData.getTexture(kOutputNRDResidualRadianceHitDist);

    if (mVarsChanged)
    {
        var["sampleOffset"] = mpSampleOffset; // Can be nullptr
        var["sampleColor"] = mpSampleColor;
        var["sampleGuideData"] = mpSampleGuideData;
        var["sampleNRDRadiance"] = mpSampleNRDRadiance;
        var["sampleNRDHitDist"] = mpSampleNRDHitDist;
        var["sampleNRDEmission"] = mpSampleNRDEmission;
        var["sampleNRDReflectance"] = mpSampleNRDReflectance;

        var["sampleNRDPrimaryHitNeeOnDelta"] = mpSampleNRDPrimaryHitNeeOnDelta;
        var["primaryHitDiffuseReflectance"] = renderData.getTexture(kOutputNRDDiffuseReflectance);
    }

    // Launch one thread per pixel.
    mpResolvePass->execute(pRenderContext, {mParams.frameDim, 1u});
}

DefineList PathTracer::StaticParams::getDefines(const PathTracer& owner) const
{
    DefineList defines;
    defines.add("USE_LIGHT_FIELD", owner.mLightField.enabled() ? "1" : "0");
    defines.add("LF_ANCHOR_RGB_COPY", owner.mLightField.getOptions().repurposingMode == "AnchorRGBCopy" ? "1" : "0");
    defines.add("LF_ANCHOR_RGB_SHIFT", owner.mLightField.getOptions().repurposingMode == "AnchorRGBShift" ? "1" : "0");
    defines.add("LF_ANCHOR_RGB_REUSE", owner.mLightField.getOptions().repurposingMode == "AnchorRGBCopy" ||
        owner.mLightField.getOptions().repurposingMode == "AnchorRGBShift" ? "1" : "0");
    defines.add("LF_INITIAL_RIS_CHANNEL", owner.mLightField.getOptions().initialRISTarget == "Channel" ? "1" : "0");
    defines.add("LF_PRIMARY_GAUSSIAN_LHS4", owner.mLightField.getOptions().primarySampling == "GaussianLHS4" ? "1" : "0");
    defines.add("LF_SEPARATE_DI", owner.mLightField.enabled() && useReSTIRPT && !owner.mReSTIRPathTracingOptions.sampleDI ? "1" : "0");
    defines.add("LF_SEPARATE_PRIMARY_EMISSION", owner.mLightField.enabled() && useReSTIRPT &&
        owner.mLightField.getOptions().separatePrimaryEmission ? "1" : "0");
    defines.add("SERIAL_SAMPLE_ACCUMULATION", owner.useSerialSampleAccumulation() ? "1" : "0");

    // Path tracer configuration.
    defines.add("SAMPLES_PER_PIXEL", (owner.mFixedSampleCount ? std::to_string(samplesPerPixel) : "0")); // 0 indicates a variable sample
                                                                                                         // count
    defines.add("MAX_SURFACE_BOUNCES", std::to_string(maxSurfaceBounces));
    defines.add("MAX_DIFFUSE_BOUNCES", std::to_string(maxDiffuseBounces));
    defines.add("MAX_SPECULAR_BOUNCES", std::to_string(maxSpecularBounces));
    defines.add("MAX_TRANSMISSON_BOUNCES", std::to_string(maxTransmissionBounces));
    defines.add("ADJUST_SHADING_NORMALS", adjustShadingNormals ? "1" : "0");
    defines.add("USE_BSDF_SAMPLING", useBSDFSampling ? "1" : "0");
    defines.add("USE_NEE", useNEE ? "1" : "0");
    defines.add("USE_MIS", useMIS ? "1" : "0");
    defines.add("USE_RUSSIAN_ROULETTE", useRussianRoulette ? "1" : "0");
    defines.add("USE_RTXDI", useRTXDI ? "1" : "0");
    defines.add("USE_ALPHA_TEST", useAlphaTest ? "1" : "0");
    defines.add("USE_LIGHTS_IN_DIELECTRIC_VOLUMES", useLightsInDielectricVolumes ? "1" : "0");
    defines.add("DISABLE_CAUSTICS", disableCaustics ? "1" : "0");
    defines.add("PRIMARY_LOD_MODE", std::to_string((uint32_t)primaryLodMode));
    defines.add("USE_NRD_DEMODULATION", useNRDDemodulation ? "1" : "0");
    defines.add("USE_SER", useSER ? "1" : "0");
    defines.add("USE_RESTIRPT", useReSTIRPT ? "1" : "0");
    defines.add("USE_LIGHT_TILE_RIS", useLightTileRIS ? "1" : "0");
    defines.add("COLOR_FORMAT", std::to_string((uint32_t)colorFormat));
    defines.add("MIS_HEURISTIC", std::to_string((uint32_t)misHeuristic));
    defines.add("MIS_POWER_EXPONENT", std::to_string(misPowerExponent));

    // Sampling utilities configuration.
    FALCOR_ASSERT(owner.mpSampleGenerator);
    defines.add(owner.mpSampleGenerator->getDefines());

    if (owner.mpEmissiveSampler)
        defines.add(owner.mpEmissiveSampler->getDefines());
    if (owner.mpRTXDI)
        defines.add(owner.mpRTXDI->getDefines());

    defines.add("INTERIOR_LIST_SLOT_COUNT", std::to_string(maxNestedMaterials));

    defines.add("GBUFFER_ADJUST_SHADING_NORMALS", owner.mGBufferAdjustShadingNormals ? "1" : "0");

    // Scene-specific configuration.
    // Set defaults
    defines.add("USE_ENV_LIGHT", "0");
    defines.add("USE_ANALYTIC_LIGHTS", "0");
    defines.add("USE_EMISSIVE_LIGHTS", "0");
    defines.add("USE_CURVES", "0");
    defines.add("USE_SDF_GRIDS", "0");
    defines.add("USE_HAIR_MATERIAL", "0");

    if (auto scene = dynamic_ref_cast<Scene>(owner.mpScene))
    {
        defines.add(scene->getSceneDefines());
        defines.add("USE_ENV_LIGHT", scene->useEnvLight() ? "1" : "0");
        defines.add("USE_ANALYTIC_LIGHTS", scene->useAnalyticLights() ? "1" : "0");
        defines.add("USE_EMISSIVE_LIGHTS", scene->useEmissiveLights() ? "1" : "0");
        defines.add("USE_CURVES", (scene->hasGeometryType(Scene::GeometryType::Curve)) ? "1" : "0");
        defines.add("USE_SDF_GRIDS", scene->hasGeometryType(Scene::GeometryType::SDFGrid) ? "1" : "0");
        defines.add("USE_HAIR_MATERIAL", scene->getMaterialCountByType(MaterialType::Hair) > 0u ? "1" : "0");
    }

    // LF generates its primary hits internally, so it can retain binary32
    // barycentrics without changing a scene-owned V-buffer layout.
    if (owner.mLightField.enabled()) defines.add("HIT_INFO_USE_COMPRESSION", "0");

    // Set default (off) values for additional features.
    defines.add("USE_VIEW_DIR", "0");
    defines.add("OUTPUT_GUIDE_DATA", "0");
    defines.add("OUTPUT_NRD_DATA", "0");
    defines.add("OUTPUT_NRD_ADDITIONAL_DATA", "0");
    // Gates writes to ReSTIR PT's specular delta reflection/transmission motion vector textures in PathTracerNRD.slang
    // and GeneratePaths.cs.slang. Toggled per-frame based on ReSTIRPathTracing's enableSpecularMotionVectors option.
    defines.add("OUTPUT_DELTA_MOTION_VECTORS", "0");

        // Add light sampling defines using a lambda
    auto addDefaultLightDefines = [](DefineList& defines)
    {
        // Light sampling configuration
        defines.add("LIGHT_TILE_COUNT", "1");
        defines.add("LIGHT_TILE_SIZE", "1");
        defines.add("SCREEN_TILE_SIZE", "1");
        defines.add("INITIAL_LIGHT_SAMPLE_COUNT", "1");

        // Light defines (default values)
        defines.add("LIGHT_SAMPLE_ENV_INDEX_BITS", "0");
        defines.add("LIGHT_SAMPLE_ENV_POSITION_BITS", "0");
        defines.add("LIGHT_SAMPLE_EMISSIVE_INDEX_BITS", "0");
        defines.add("LIGHT_SAMPLE_EMISSIVE_POSITION_BITS", "0");
        defines.add("LIGHT_SAMPLE_ANALYTIC_INDEX_BITS", "0");
        defines.add("LIGHT_SAMPLE_ANALYTIC_POSITION_BITS", "0");

        defines.add("USE_EMISSIVE_TEXTURE_FOR_SAMPLING", "0");
        defines.add("USE_EMISSIVE_TEXTURE_FOR_SHADING", "0");
        defines.add("USE_LOCAL_EMISSIVE_TRIANGLES", "0");
    };

    addDefaultLightDefines(defines);

    // Light tile resampling defines.
    if (owner.mpLightTileResampling && useLightTileRIS)
        defines.add(owner.mpLightTileResampling->getDefines());

    // ReSTIR PT defines.
    if (owner.mpReSTIRPathTracing && useReSTIRPT)
    {
        DefineList restirPTDefines = defines;
        addDefaultLightDefines(restirPTDefines);
        owner.mpReSTIRPathTracing->setOwnerDefines(restirPTDefines);
        defines.add(owner.mpReSTIRPathTracing->getDefines());
    }
    else
    {
        defines.add("RESTIRPT_SHIFT_MAPPING", "0");
        defines.add("TEMPORAL_UPDATE_FOR_DYNAMIC_SCENE", "0");
        defines.add("USE_RESERVOIR_COMPRESSION", "0");
        defines.add("RETRACE_SCHEDULE_TYPE", "0");
        defines.add("USE_PREV_FRAME_SCENE_DATA", "0");
        defines.add("USE_AREA_RESERVOIRS", "0");
        defines.add("PAD_RANDOM_NUMBERS", "0");
        defines.add("FETCH_NRD_DATA_PASS", "0");
    }

    return defines;
}

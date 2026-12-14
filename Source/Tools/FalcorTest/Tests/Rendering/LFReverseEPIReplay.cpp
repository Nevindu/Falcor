// SPDX-License-Identifier: BSD-3-Clause
#include "Testing/UnitTest.h"
#include "ReSTIRPathTracing/LightField.h"
#include "Utils/Sampling/SampleGenerator.h"
#include <algorithm>
#include <fstream>

namespace Falcor
{
GPU_TEST(LightFieldReverseEPIExhaustiveReplay)
{
    auto path = getEnvironmentVariable("LF_REVERSE_EPI_REPLAY");
    if (!path) return;
    std::ifstream file(*path, std::ios::binary);
    FALCOR_CHECK(file.good(), "Cannot open Reverse EPI replay input");
    uint4 header;
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    FALCOR_CHECK(header.x == 1440 && header.y == 2560 && header.z > 0 && header.z <= 65536 && header.w == 3,
        "Unsupported Reverse EPI validation header");
    std::vector<float4> guides(header.z), settings(header.z);
    std::vector<uint4> keys(header.z);
    for (uint32_t i = 0; i < header.z; ++i)
    {
        file.read(reinterpret_cast<char*>(&guides[i]), sizeof(float4));
        file.read(reinterpret_cast<char*>(&keys[i]), sizeof(uint4));
        file.read(reinterpret_cast<char*>(&settings[i]), sizeof(float4));
        FALCOR_CHECK(keys[i].z == 1 && keys[i].w == 6, "Replay expects reversed native singleton six-slot cases");
    }
    FALCOR_CHECK(file.good(), "Truncated Reverse EPI input");
    LightField lf;
    LightField::Options options;
    options.representation = "DirectInterlaced"; options.repurposing = false;
    lf.setOptions(options); lf.beginFrame(uint2(header.x, header.y), *Camera::create());
    auto params = lf.getParams();
    params.lineCount = 18.449f; params.tanTilt = .150359f; params.offset = 5.4876f;
    params.viewCount = 66; params.reverseViews = 1;
    auto defines = SampleGenerator::create(ctx.getDevice(), SAMPLE_GENERATOR_TINY_UNIFORM)->getDefines();
    defines.add("LF_EPI_MULTIROUND", "1"); defines.add("LF_SINGLETON_INTERLACED", "1");
    defines.add("LF_EPI_UNIFORM_FAST", "0"); defines.add("LF_EPI_ROUNDS", "3"); defines.add("LF_REUSE_SLOTS", "6");
    const char* shader = "Tests/Rendering/LFReverseEPIReplay.cs.slang";
    auto mapping = ctx.getDevice()->createStructuredBuffer(sizeof(float2), header.x * header.y * 3u,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal);
    ctx.createProgram(shader, "calibration", defines, SlangCompilerFlags::FloatingPointModePrecise);
    ctx["gLF"]["params"].setBlob(params); ctx["mapping"] = mapping;
    // Bounded linear slices stay below the API's dispatch dimension limit.
    const uint32_t total = header.x * header.y * 3u, chunk = 1u << 20;
    for (uint32_t first = 0; first < total; first += chunk)
    {
        ctx["gFirst"] = first;
        ctx.runProgram(uint3(std::min(chunk, total - first), 1, 1));
    }
    ctx.createProgram(shader, "exhaustive", defines, SlangCompilerFlags::FloatingPointModePrecise);
    ctx["gLF"]["params"].setBlob(params); ctx["mapping"] = mapping;
    auto upload = [&](const auto& data) {
        return ctx.getDevice()->createStructuredBuffer(sizeof(data[0]), uint32_t(data.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
    };
    ctx["guides"] = upload(guides); ctx["replayKeys"] = upload(keys); ctx["settings"] = upload(settings);
    ctx["gCount"] = header.z; ctx.allocateStructuredBuffer("result", header.z * 25u);
    ctx.allocateStructuredBuffer("raceDetails", header.z * 18u);
    for (uint32_t first = 0; first < header.z; first += 256)
    {
        ctx["gFirst"] = first;
        ctx.runProgram(uint3(std::min(256u, header.z - first), 1, 1));
    }
    auto data = ctx.readBuffer<uint4>("result");
    std::ofstream output(*path + ".gpu.u32", std::ios::binary);
    output.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(uint4));
    FALCOR_CHECK(output.good(), "Cannot write Reverse EPI GPU oracle output");
    auto details = ctx.readBuffer<float2>("raceDetails");
    std::ofstream detailOutput(*path + ".details.f32", std::ios::binary);
    detailOutput.write(reinterpret_cast<const char*>(details.data()), details.size() * sizeof(float2));
    FALCOR_CHECK(detailOutput.good(), "Cannot write Reverse EPI race details");
    // Exhaust the finite midpoint grid to establish the ACTUAL device/compiler
    // log-race floor. This is numerical validation, not a timing benchmark.
    ctx.createProgram(shader, "rngGrid", defines, SlangCompilerFlags::FloatingPointModePrecise);
    ctx.allocateStructuredBuffer("rngValues", 8388608u);
    for (uint32_t first = 0; first < 8388608u; first += chunk)
    {
        ctx["gFirst"] = first; ctx.runProgram(uint3(chunk, 1, 1));
    }
    auto rng = ctx.readBuffer<float>("rngValues");
    std::ofstream rngOutput(*path + ".rng.f32", std::ios::binary);
    rngOutput.write(reinterpret_cast<const char*>(rng.data()), rng.size() * sizeof(float));
    FALCOR_CHECK(rngOutput.good(), "Cannot write Reverse EPI finite RNG grid");
}
}

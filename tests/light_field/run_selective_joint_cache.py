"""Focused D3D12 selective-cache lifecycle test against freshly computed pools.

Temporarily replaces the deployed gather entry with a pool-comparison diagnostic;
production sources are untouched and deployed bytes are restored in finally.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
out = ROOT / "build/lf-selective-cache" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out.mkdir(parents=True)
print(out, flush=True)
shader = DEPLOY / "shaders/ReSTIRPathTracing/LFReuse.cs.slang"
original = shader.read_bytes()
assert original == (ROOT / "Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang").read_bytes()
text = original.decode().replace("\r\n", "\n")
start = text.index("{", text.index("void gatherReuse(uint3 tid : SV_DispatchThreadID)"))
depth, end = 1, start + 1
while depth:
    depth += (text[end] == "{") - (text[end] == "}")
    end += 1
diagnostic = '''{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local;
    uint errors = 0;
    if (gRound == 0)
    {
        for (uint variant = 0; variant < gJointVariants; ++variant)
        {
            LFNeighborhood reference = gNeighbors;
            reference.freshSources = variant == 0;
            float2 guidance = reference.cachedGuidance[id].xy;
            LFNeighborPool expected = reference.buildJointPool(id, float2(guidance.x, 0.f), guidance.y != 0.f);
            uint base = (variant * gLF.targetCount() + id) * (kLFPool + 1);
            errors += uint(gJointPool[base + kLFPool] != expected.count);
            for (uint i = 0; i < kLFPool; ++i)
                errors += uint(gJointPool[base + i] != (i < expected.count ? expected.groups[i] : kLFInvalid));
        }
    }
    else errors = uint(gCentral[id].integrand.x);
    PathReservoir result = {};
    result.integrand = float(errors);
    result.weight = 1.f;
    gOutput[id] = result;
}'''
template = (ROOT / "tests/light_field/render_benchmark.py").read_text()
template = template.replace("width, height = 1440, 2560", "width, height = 193, 127")
template = template.replace("assert destination.exists() and sha(source) == sha(destination), source", "assert destination.exists(), source")
template = template.replace('configuration = {"options": options', 'options["lightFieldOptions"]["anchorWeights"] = [1., 3., 7.]\nconfiguration = {"options": options')
template = template[:template.index('render("initial", 0)')] + '''
records = []
stages = ["initial", "static", "horizontal", "static-after-motion", "explicit-reset", "radius"]
for stage in stages:
    if stage == "horizontal":
        camera.position += float3(.00025, 0, 0)
        camera.target += float3(.00025, 0, 0)
    elif stage == "explicit-reset": renderer.reset()
    elif stage == "radius":
        options["lightFieldOptions"]["spatialRadius"] = 9.
        renderer.set_properties({"lightFieldOptions": options["lightFieldOptions"]})
    renderer.fixedSeed = 100 + len(records)
    m.renderFrame()
    graph.get_output("PathTracer.color").device.wait()
    stats = renderer.readLightFieldStatistics()
    assert stats["jointCacheVariants"] == 2, stats
    if stage.startswith("static"):
        assert stats["jointCacheBuildsThisFrame"] == 0, stats
    else:
        assert stats["jointCacheBuildsThisFrame"] == 1, stats
        assert stats["jointTargetsRebuiltThisFrame"] + stats["jointTargetsRetainedThisFrame"] == width * height * 3, stats
        if stage != "horizontal":
            assert stats["jointTargetsRebuiltThisFrame"] == width * height * 3, (stage, stats)
        else:
            assert 0 < stats["jointTargetsRetainedThisFrame"] < width * height * 3, stats
    m.frameCapture.outputDir = str(out)
    m.frameCapture.baseFilename = stage
    m.frameCapture.capture()
    records.append(dict(stage=stage, statistics=stats))
    (out / "records.json").write_text(json.dumps(records, indent=2))
    print("SELECTIVE_CACHE_CHECK", stage, flush=True)
exit()
'''
(out / "render.py").write_text(template)
(out / "runner.py").write_bytes(Path(__file__).read_bytes())
(out / "LFReuse.cs.slang.original").write_bytes(original)
env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
env.update(LF_BENCH_OUTPUT=str(out), LF_BENCH_WORKLOAD="legacy", LF_BENCH_STAGES="0", LF_BENCH_CACHE="1",
    LF_BENCH_REPURPOSING="1", LF_BENCH_JOINT_BUILDER="Analytic", LF_BENCH_SCHEDULE="Direct", LF_BENCH_CAMERA_STEP="0",
    LF_BENCH_DEVICE_TYPE="d3d12", LF_BENCH_WARMUP="0", LF_BENCH_FRAMES="6")
try:
    shader.write_text(text[:start] + diagnostic + text[end:])
    (out / "LFReuse.cs.slang.diagnostic").write_bytes(shader.read_bytes())
    with (out / "process.log").open("w") as log:
        process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12",
            "--script", str(out / "render.py")], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240)
    assert process.returncode == 0, out / "process.log"
    images = list(out.glob("*.exr"))
    assert len(images) == 6, images
    for image in images:
        pixels = next(iter(OpenEXR.File(str(image)).channels().values())).pixels[..., :3]
        assert pixels.shape == (127, 193, 3) and np.isfinite(pixels).all() and np.all(pixels == 0), image
    (out / "result.json").write_text(json.dumps(dict(passed=True, frames=6, targetsPerFrame=193*127*3,
        scoringVariants=2, orderedPoolsAndPaddingEqual=True, processReaped=True), indent=2))
    print("PASS: all target pools match fresh rebuilds in both variants across all six stages", flush=True)
finally:
    shader.write_bytes(original)
    restored = shader.read_bytes() == original
    (out / "restoration.json").write_text(json.dumps(dict(restored=restored,
        sha256=hashlib.sha256(original).hexdigest()), indent=2))
    assert restored

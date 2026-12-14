"""Native historical-cutoff inputs and production miss-vs-indexed pools.
Diagnostic deployment only; EXR RGB carries scalar values for physical targets.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
out = ROOT / "build/lf-fallback-investigation" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out.mkdir(parents=True)
print(out, flush=True)
files = {name: DEPLOY / "shaders/ReSTIRPathTracing" / name for name in ["LFNeighbors.slang", "LFReuse.cs.slang"]}
backups = {name: path.read_bytes() for name, path in files.items()}
for folder, prefix in [("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"), ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")]:
    for source in (ROOT / folder).glob("*.slang"):
        assert source.read_bytes() == (DEPLOY / "shaders" / prefix / source.name).read_bytes(), source
for name, data in backups.items(): (out / (name + ".original")).write_bytes(data)
(out / "runner.py").write_bytes(Path(__file__).read_bytes())
neighbor = backups["LFNeighbors.slang"].decode().replace("\r\n", "\n")
reuse = backups["LFReuse.cs.slang"].decode().replace("\r\n", "\n")
reuse = "import Scene.RaytracingInline;\nimport Scene.HitInfo;\nimport Utils.Math.Ray;\n" + reuse
start = neighbor.index("    LFNeighborPool buildJointPoolAnalytic(")
end = neighbor.index("    LFNeighborPool buildJointPool(uint", start)
# Reuse the production nominal-geometry trace/shear; put depth in the unused y.
old = "(1.f / lf.params.convergenceDistance - inverseDepth), hit.isValid() ? 0.f : 1.f);"
assert neighbor.count(old) == 1
neighbor = neighbor.replace(old, "(1.f / lf.params.convergenceDistance - inverseDepth), hit.isValid() ? depth : -1.f);")
start = neighbor.index("    LFNeighborPool buildJointPoolAnalytic(")
body = neighbor[start:neighbor.index("        int yMin =", start)]
body = body[body.index("        float L ="):]
body = body.replace("return buildJointPoolIndexed(id, shear);", "return float2(gamma, 3.f);")
body = body.replace("return float2(gamma, 3.f);", "return float2(-1.f, 1.f);", 1)
body = body.replace("return float2(gamma, 3.f);", "return float2(-1.f, 2.f);", 1)
neighbor = neighbor.replace("    LFNeighborPool buildJointPoolIndexed(", "    float2 diagnosticGuard(uint id, float2 shear, bool nominalMiss = false)\n    {\n" + body + "        return float2(gamma, 0.f);\n    }\n\n    LFNeighborPool buildJointPoolIndexed(", 1)
old = "LFNeighborPool pool = gNeighbors.buildJointPool(id, float2(guidance.x, 0.f), guidance.y != 0.f);"
assert reuse.count(old) == 1
reuse = reuse.replace(old, "LFNeighborPool pool = {};")
start = reuse.index("void gatherReuse(uint3 tid : SV_DispatchThreadID)")
brace = reuse.index("{", start)
depth, end = 1, brace + 1
while depth:
    depth += (reuse[end] == "{") - (reuse[end] == "}")
    end += 1
replacement = '''{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint id = gBatchBase + local;
    float2 data = gNeighbors.cachedGuidance[id].xy;
    float2 guard = gNeighbors.diagnosticGuard(id, float2(data.x, 0.f));
    uint mode = gParams.seed % 8u;
    float value = mode == 0 ? data.x : mode == 1 ? data.y : mode == 2 ? guard.x : guard.y;
    if (mode == 4)
    {
        Ray ray = gLF.ray(id, 0.f);
        SceneRayQuery<USE_ALPHA_TEST != 0> query;
        float t;
        HitInfo hit = query.traceRay(ray, t);
        value = hit.isValid() ? float(hit.getInstanceID().index + 1u) : 0.f;
    }
    if (mode == 5) value = gLF.center(id).z;
    if (mode == 6)
    {
        value = -1.f;
        uint2 pixel = gLF.pixel(id);
        bool panelEdge = any(pixel == 0u) || any(pixel + 1u == gLF.params.frameDim);
        bool phaseEdge = abs(gLF.center(id).z) > 32.997f;
        if (gRound == 0 && (id % 4096u == 0u || panelEdge || phaseEdge) && guard.y == 3.f)
        {
            float2 shear = float2(data.x, 0.f);
            LFNeighborPool a = gNeighbors.buildJointPoolAnalytic(id, shear, data.y < 0.f);
            LFNeighborhood reference = gNeighbors;
            reference.useCachedCoordinates = false;
            LFNeighborPool b = reference.buildJointPoolIndexed(id, shear);
            uint errors = uint(a.count != b.count);
            for (uint i = 0; i < min(a.count, b.count); ++i)
                errors += uint(a.groups[i] != b.groups[i] || asuint(a.scores[i]) != asuint(b.scores[i]));
            value = float(errors * 32u + a.count);
        }
        else if (gRound != 0) value = gCentral[id].integrand.x;
    }
    if (mode == 7) value = gNeighbors.diagnosticGuard(id, float2(data.x, 0.f), data.y < 0.f).y;
    PathReservoir result = {};
    result.integrand = value;
    result.weight = 1.f;
    gOutput[id] = result;
}'''
reuse = reuse[:brace] + replacement + reuse[end:]
template = (ROOT / "tests/light_field/render_benchmark.py").read_text()
template = template.replace("assert destination.exists() and sha(source) == sha(destination), source", "assert destination.exists(), source")
template = template[:template.index('render("initial", 0)')] + '''
# Match the previous counter capture's final horizontal camera position.
m.scene.camera.position = m.scene.camera.position + float3(0.0015, 0, 0)
m.scene.camera.target = m.scene.camera.target + float3(0.0015, 0, 0)
names = ["shear", "depth", "gamma", "reason", "instance", "view", "pool-errors", "actual-reason"]
m.frameCapture.outputDir = str(out)
for mode, name in enumerate(names):
    renderer.fixedSeed = mode
    m.renderFrame()
    device = graph.get_output("PathTracer.color").device
    device.wait()
    m.frameCapture.baseFilename = name
    m.frameCapture.capture()
    device.wait()
    print("FALLBACK_CAPTURE", name, flush=True)
(out / "statistics.json").write_text(json.dumps(renderer.readLightFieldStatistics(), indent=2))
exit()
'''
try:
    for (name, path), text in zip(files.items(), [neighbor, reuse]):
        path.write_text(text)
        (out / name).write_bytes(path.read_bytes())
    (out / "render.py").write_text(template)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    env.update(LF_BENCH_OUTPUT=str(out), LF_BENCH_WORKLOAD="legacy", LF_BENCH_STAGES="0", LF_BENCH_CACHE="1",
        LF_BENCH_REPURPOSING="1", LF_BENCH_JOINT_BUILDER="Analytic", LF_BENCH_SCHEDULE="Direct", LF_BENCH_CAMERA_STEP="0",
        LF_BENCH_DEVICE_TYPE="d3d12", LF_BENCH_WARMUP="0", LF_BENCH_FRAMES="8")
    begin = time.perf_counter()
    with (out / "process.log").open("w") as log:
        process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12", "--script", str(out / "render.py")],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240)
    (out / "process-result.json").write_text(json.dumps(dict(exitCode=process.returncode, processReaped=True, seconds=time.perf_counter()-begin)))
    assert process.returncode == 0, out / "process.log"
finally:
    for name, contents in backups.items(): files[name].write_bytes(contents)
    restored = all(files[name].read_bytes() == contents for name, contents in backups.items())
    (out / "restoration.json").write_text(json.dumps(dict(restored=restored, sha256={name: hashlib.sha256(data).hexdigest() for name, data in backups.items()}), indent=2))
    assert restored
print("Capture complete; production shaders restored", flush=True)

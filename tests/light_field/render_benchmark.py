"""Native LF timing workload. Run through run_benchmark.py, which retains evidence."""
import hashlib
import json
import os
from pathlib import Path
import time
from falcor import *

root = Path.cwd()
out = Path(os.environ["LF_BENCH_OUTPUT"]).resolve()
out.mkdir(parents=True, exist_ok=True)
warmup = int(os.environ.get("LF_BENCH_WARMUP", "4"))
measured = int(os.environ.get("LF_BENCH_FRAMES", "8"))
workload = os.environ.get("LF_BENCH_WORKLOAD", "original")
camera_step = float(os.environ.get("LF_BENCH_CAMERA_STEP", "0"))
seed_start = 100 if workload == "legacy" else 713
width, height = 1440, 2560
options = {
    "samplesPerPixel": 1,
    "fixedSeed": 713,
    "tracePassMode": "MinimalPayload",
    "useReSTIRPT": True,
    "useSER": False,
    "maxSurfaceBounces": 6,
    "maxDiffuseBounces": 6,
    "maxSpecularBounces": 6,
    "maxTransmissionBounces": 6,
    "useRussianRoulette": True,
    "emissiveSampler": "Power",
    "reSTIRPathTracingOptions": {
        "sampleDI": True,
        "useTemporalResampling": True,
        "maxHistoryLength": 20,
        "shiftMapping": "Hybrid",
        "retraceScheduleType": "Compact",
        "useAreaReservoirs": False,
        "useReservoirCompression": False,
    },
    "lightFieldOptions": {
        "representation": "DirectInterlaced",
        "filter": "Gaussian",
        "calibrationProfile": "light_field/looking_glass_go.json",
        "boundary": "LegacyClamp",
        "repurposing": False,
        "neighbors": "JointSpatioAngular",
        "spatialNeighbors": 3,
        "angularNeighbors": 3,
        "spatialRadius": 30.0,
        "angularRadius": 2,
        "rounds": 3,
        "epiGuided": True,
        "temporalGather": "Fast",
        "temporalCandidates": 8,
        "validateTransport": False,
    },
}
if workload == "legacy":
    for key in ("maxSurfaceBounces", "maxDiffuseBounces", "maxSpecularBounces", "maxTransmissionBounces"):
        options[key] = 3
    options["reSTIRPathTracingOptions"].update(shiftMapping="Reconnection", useTemporalResampling=False)
    options["lightFieldOptions"].update(spatialRadius=8., angularRadius=4,
        calibrationProfile=str((root.parent / "Reservoir-Splatting/data/area_restir_lf/looking_glass_go_18mm_reverse.json").resolve()))
options["fixedSeed"] = seed_start
neighbors = os.environ.get("LF_BENCH_NEIGHBORS", "JointSpatioAngular")
assert neighbors in ("JointSpatioAngular", "RandomScreenDisk")
if neighbors == "RandomScreenDisk":
    options["lightFieldOptions"].update(neighbors=neighbors, spatialNeighbors=6,
        angularNeighbors=0, spatialRadius=8.)
options["lightFieldOptions"].update(
    rounds=int(os.environ.get("LF_BENCH_ROUNDS", "3")),
    jointPoolBuilder=os.environ.get("LF_BENCH_JOINT_BUILDER", "Analytic"),
    jointNeighborSelection=os.environ.get("LF_BENCH_JOINT_SELECTION", "RankedPool"),
    repurposing=os.environ.get("LF_BENCH_REPURPOSING", "0") == "1",
    compactAnchorTracing=os.environ.get("LF_BENCH_COMPACT_ANCHORS", "1") == "1",
    reuseSchedule=os.environ.get("LF_BENCH_SCHEDULE", "Direct"),
    profileReuseStages=os.environ.get("LF_BENCH_STAGES", "0") == "1",
    cacheJointNeighbors=os.environ.get("LF_BENCH_CACHE", "1") == "1")
configuration = {"options": options, "dimensions": [width, height],
    "horizontalCameraStep": camera_step,
    "requestedDeviceType": os.environ.get("LF_BENCH_DEVICE_TYPE", "vulkan"),
    "scene": "test_scenes/cornell_box.pyscene", "warmupFramesAfterInitial": warmup,
    "measuredFrames": measured, "seedStart": seed_start, "workload": workload,
    "outputPolicy": "Raw single frame, no accumulation or denoising",
    "timing": "perf_counter around renderFrame plus Device.wait; GPU events delayed by one frame",
    "profilerEnabled": True, "diagnosticIdentityRetraces": False}
(out / "configuration.json").write_text(json.dumps(configuration, indent=2))
deployed = root / "build/windows-ninja-msvc/bin/Release"
source_hashes, deployed_hashes = {}, {}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for folder, prefix in (("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"),
        ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")):
    for source in (root / folder).glob("*.slang"):
        destination = deployed / "shaders" / prefix / source.name
        assert destination.exists() and sha(source) == sha(destination), source
        source_hashes[str(source.relative_to(root))] = sha(source)
        deployed_hashes[str(destination.relative_to(root))] = sha(destination)
for name in ("Rendering/Materials/IsotropicGGX.slang", "Rendering/Materials/BSDFs/SpecularMicrofacet.slang",
        "Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang"):
    source, destination = root / "Source/Falcor" / name, deployed / "shaders" / name
    assert sha(source) == sha(destination), source
    source_hashes[str(source.relative_to(root))] = sha(source)
    deployed_hashes[str(destination.relative_to(root))] = sha(destination)
for folder in ("Source/Modules/ReSTIRPathTracing", "Source/RenderPasses/PathTracer"):
    for pattern in ("*.cpp", "*.h"):
        for source in (root / folder).glob(pattern):
            source_hashes[str(source.relative_to(root))] = sha(source)
source_hashes["data/light_field/looking_glass_go.json"] = sha(root / "data/light_field/looking_glass_go.json")
profile_path = Path(options["lightFieldOptions"]["calibrationProfile"])
if not profile_path.is_absolute(): profile_path = deployed / "data" / profile_path
(out / "calibration.json").write_bytes(profile_path.read_bytes())
binary_hashes = {str(p.relative_to(root)): sha(p) for p in
    (deployed / "Mogwai.exe", deployed / "Falcor.dll", deployed / "plugins/PathTracer.dll")}
(out / "provenance.json").write_text(json.dumps({"sourceSHA256": source_hashes,
    "deployedShaderSHA256": deployed_hashes, "binarySHA256": binary_hashes}, indent=2))

graph = RenderGraph("LFNativeBenchmark")
renderer = createPass("PathTracer", options)
graph.addPass(renderer, "PathTracer")
graph.markOutput("PathTracer.color")
m.addGraph(graph)
m.loadScene(configuration["scene"])
m.resizeFrameBuffer(width, height)
m.clock.pause()
m.ui = False
m.profiler.enabled = True
# saveConfig() dereferences the absent window in headless Falcor. Record the
# actual camera directly; the complete requested graph is in configuration.json.
camera = m.scene.camera
(out / "camera.json").write_text(json.dumps({
    "position": [camera.position.x, camera.position.y, camera.position.z],
    "target": [camera.target.x, camera.target.y, camera.target.z],
    "up": [camera.up.x, camera.up.y, camera.up.z],
    "aspectRatio": camera.aspectRatio, "focalLength": camera.focalLength,
    "frameHeight": camera.frameHeight, "focalDistance": camera.focalDistance,
    "apertureRadius": camera.apertureRadius,
}, indent=2))
rows = []
device = None

def render(phase, index):
    global device
    if rows and camera_step != 0:
        m.scene.camera.position = m.scene.camera.position + float3(camera_step, 0, 0)
        m.scene.camera.target = m.scene.camera.target + float3(camera_step, 0, 0)
    renderer.fixedSeed = seed_start + len(rows)
    print("LF_BENCH_BEGIN", phase, index, flush=True)
    start = time.perf_counter()
    m.renderFrame()
    if device is None:
        device = graph.get_output("PathTracer.color").device
    device.wait()
    elapsed = (time.perf_counter() - start) * 1000.0
    rows.append({"phase": phase, "index": index, "seed": seed_start + len(rows), "wallMilliseconds": elapsed})
    (out / "frame-times.json").write_text(json.dumps(rows, indent=2))
    print("LF_BENCH_END", phase, index, f"{elapsed:.3f} ms", flush=True)

render("initial", 0)
(out / "device.json").write_text(json.dumps({"adapter": device.info.adapter_name, "api": device.info.api_name}, indent=2))
for i in range(warmup):
    render("warmup", i)
before = renderer.readLightFieldStatistics()
assert before["freshPaths"] == before["groups"] and before["targets"] == width * height * 3, before
assert (before["groups"] < before["targets"]) == options["lightFieldOptions"]["repurposing"], before
assert (before["temporalDomains"] > 0) == options["reSTIRPathTracingOptions"]["useTemporalResampling"], before
assert before["reuseForwardShifts"] > 0, before
if options["lightFieldOptions"]["cacheJointNeighbors"] and neighbors == "JointSpatioAngular":
    assert before["jointCacheBuilds"] == (warmup + 1 if camera_step else 1), before
    assert before["jointCacheBuildsThisFrame"] == int(camera_step != 0), before
m.profiler.start_capture(measured + 1)
for i in range(measured):
    render("measured", i)
# endFrame exposes GPU events from the preceding frame. Capture automatically
# skips its first callback (last warmup); the extra frame delivers measured[-1].
render("profiler-drain", 0)
capture = m.profiler.end_capture()
(out / "profiler.json").write_text(json.dumps(capture, indent=2))
statistics = renderer.readLightFieldStatistics()
(out / "statistics.json").write_text(json.dumps(statistics, indent=2))
assert statistics["freshPaths"] == statistics["groups"] and statistics["targets"] == width * height * 3
assert (statistics["groups"] < statistics["targets"]) == options["lightFieldOptions"]["repurposing"]
assert (statistics["temporalDomains"] > 0) == options["reSTIRPathTracingOptions"]["useTemporalResampling"]
assert statistics["reuseForwardShifts"] > 0
if options["lightFieldOptions"]["cacheJointNeighbors"] and neighbors == "JointSpatioAngular":
    assert statistics["jointCacheBuilds"] == (len(rows) if camera_step else 1), statistics
    assert statistics["jointCacheBuildsThisFrame"] == int(camera_step != 0), statistics
m.frameCapture.outputDir = str(out)
m.frameCapture.baseFilename = "native-raw"
m.frameCapture.capture()
device.wait()
assert capture["frame_count"] == measured, capture["frame_count"]
if os.environ.get("LF_BENCH_PROFILE_REBUILD", "0") == "1":
    # Separate from steady-state timing and its HDR/counters. Restore the exact
    # original camera before measuring a rebuild; shader compilation is warm.
    assert camera_step == 0 and m.profiler.enabled
    p, t = m.scene.camera.position, m.scene.camera.target
    saved_position = float3(p.x, p.y, p.z)
    saved_target = float3(t.x, t.y, t.z)
    m.scene.camera.position = saved_position + float3(.00025, 0, 0)
    m.scene.camera.target = saved_target + float3(.00025, 0, 0)
    render("cache-probe-offset", 0)
    m.scene.camera.position, m.scene.camera.target = saved_position, saved_target
    render("cache-probe-build", 0)
    build_wall_ms = rows[-1]["wallMilliseconds"]
    rebuilt = renderer.readLightFieldStatistics()
    assert rebuilt["jointCacheBuildsThisFrame"] == 1, rebuilt
    render("cache-probe-drain", 0)
    # Sparse GPU events can report stale/accumulated timestamps after a gap.
    # Use synchronized frame wall time for this single rebuild, not its timer.
    (out / "cache-build-measurement.json").write_text(json.dumps({
        "rebuildFrameWallMs": build_wall_ms,
        "followingCachedFrameWallMs": rows[-1]["wallMilliseconds"],
        "includesOrdinaryRendering": True,
    }, indent=2))
    (out / "cache-build-statistics.json").write_text(json.dumps(rebuilt, indent=2))
print("LF_BENCH_COMPLETE", flush=True)
exit()

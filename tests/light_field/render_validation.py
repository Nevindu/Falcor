"""Headless raw-HDR integration probe; run with Mogwai --headless --device-type vulkan --script ..."""
import json
import os
import hashlib
import time
from pathlib import Path
from falcor import *

out = Path(os.environ.get("LF_OUTPUT", "build/lf-validation")).resolve()
out.mkdir(parents=True, exist_ok=True)
representation = os.environ.get("LF_REPRESENTATION", "DirectInterlaced")
width = int(os.environ.get("LF_WIDTH", "64" if representation == "DirectInterlaced" else "88"))
height = int(os.environ.get("LF_HEIGHT", "32" if representation == "DirectInterlaced" else "48"))
options = {
    "samplesPerPixel": int(os.environ.get("LF_SPP", "1")),
    "fixedSeed": 713,
    "tracePassMode": "MinimalPayload",
    "useReSTIRPT": os.environ.get("LF_RESTIR", "0") == "1",
    "useSER": False,
    "maxSurfaceBounces": 6,
    "maxDiffuseBounces": 6,
    "maxSpecularBounces": 6,
    "maxTransmissionBounces": 6,
    "useRussianRoulette": True,
    "emissiveSampler": "Power",
    "lightFieldOptions": {
        "representation": representation,
        "interlacedViewMode": os.environ.get("LF_INTERLACED_VIEW_MODE", "Continuous"),
        "filter": os.environ.get("LF_FILTER", "Point"),
        "calibrationProfile": os.environ.get("LF_CALIBRATION_PROFILE", "light_field/looking_glass_go.json"),
        "boundary": os.environ.get("LF_BOUNDARY", "LegacyClamp"),
        "quiltFilter": os.environ.get("LF_QUILT_FILTER", "DisplaySpatioAngular"),
        "quiltViewCount": int(os.environ.get("LF_QUILT_VIEW_COUNT", "0")),
        "repurposing": representation == "DirectInterlaced" and os.environ.get("LF_REPURPOSE", "1") == "1",
        "anchorWeights": float3(*json.loads(os.environ.get("LF_ANCHOR_WEIGHTS", "[1,1,1]"))),
        "neighbors": os.environ.get("LF_NEIGHBORS", "None"),
        "spatialNeighbors": int(os.environ.get("LF_SPATIAL_NEIGHBORS", "3")),
        "angularNeighbors": int(os.environ.get("LF_ANGULAR_NEIGHBORS", "3")),
        "spatialRadius": float(os.environ.get("LF_SPATIAL_RADIUS", "30")),
        "randomDiskGuiding": os.environ.get("LF_RANDOM_DISK_GUIDING", "None"),
        "randomDiskCandidates": int(os.environ.get("LF_RANDOM_DISK_CANDIDATES", "32")),
        "randomDiskEarlyStop": os.environ.get("LF_RANDOM_DISK_EARLY_STOP", "1") == "1",
        "epiGuided": os.environ.get("LF_EPI_GUIDED", "1") == "1",
        "angularRefill": os.environ.get("LF_ANGULAR_REFILL", "0") == "1",
        "epiNeighbors": int(os.environ.get("LF_EPI_NEIGHBORS", "6")),
        "angularRadius": int(os.environ.get("LF_ANGULAR_RADIUS", "2")),
        "epiSourceViewBudget": int(os.environ.get("LF_EPI_VIEW_BUDGET", "8")),
        "epiRowRadius": int(os.environ.get("LF_EPI_ROW_RADIUS", "1")),
        "epiSigmaX": float(os.environ.get("LF_EPI_SIGMA_X", "1")),
        "epiSigmaY": float(os.environ.get("LF_EPI_SIGMA_Y", "1")),
        "epiScoreMode": os.environ.get("LF_EPI_SCORE", "Gaussian"),
        "epiDistanceCutoff": float(os.environ.get("LF_EPI_CUTOFF", "0")),
        "epiLookup": os.environ.get("LF_EPI_LOOKUP", "Arithmetic"),
        "epiGuidance": os.environ.get("LF_EPI_GUIDANCE", "Auto"),
        "epiSharedCandidates": os.environ.get("LF_EPI_SHARED", "1") == "1",
        "rounds": int(os.environ.get("LF_ROUNDS", "1")),
        "neighborDiagnosticSamples": int(os.environ.get("LF_NEIGHBOR_DIAGNOSTIC_SAMPLES", "0")),
        "validateTransport": os.environ.get("LF_VALIDATE_TRANSPORT", "0") == "1",
        "reuseSchedule": os.environ.get("LF_REUSE_SCHEDULE", "Direct"),
        "jointPoolBuilder": os.environ.get("LF_JOINT_BUILDER", "Analytic"),
        "jointNeighborSelection": os.environ.get("LF_JOINT_SELECTION", "RankedPool"),
        "ssatGatherRadius": int(os.environ.get("LF_SSAT_GATHER_RADIUS", "1")),
        "ssatSpatialSigma": float(os.environ.get("LF_SSAT_SPATIAL_SIGMA", "3")),
        "ssatAngularSigma": float(os.environ.get("LF_SSAT_ANGULAR_SIGMA", "0.5")),
        "ssatSampler": os.environ.get("LF_SSAT_SAMPLER", "Race"),
        "ssatCompatibility": os.environ.get("LF_SSAT_COMPATIBILITY", "None"),
        "ssatCompatibilitySolidAngle": float(os.environ.get("LF_SSAT_COMPATIBILITY_SOLID_ANGLE", "0.05")),
        "ssatCompatibilityNormalPower": float(os.environ.get("LF_SSAT_COMPATIBILITY_NORMAL_POWER", "8")),
    },
}
if options["useReSTIRPT"]:
    options["reSTIRPathTracingOptions"] = {
        "sampleDI": True,
        "useTemporalResampling": os.environ.get("LF_TEMPORAL", "0") == "1",
        "shiftMapping": os.environ.get("LF_SHIFT", "Hybrid"),
        "retraceScheduleType": "Compact",
        "useAreaReservoirs": os.environ.get("LF_NONLF_AREA", "0") == "1",
    }
graph = RenderGraph("LFValidation")
renderer = createPass("PathTracer", options)
graph.addPass(renderer, "PathTracer")
if representation == "Disabled":
    graph.addPass(createPass("VBufferRT", {"samplePattern": "Center", "sampleCount": 1}), "VBuffer")
    graph.addEdge("VBuffer.vbuffer", "PathTracer.vbuffer")
    graph.addEdge("VBuffer.mvec", "PathTracer.mvec")
graph.markOutput("PathTracer.color")
if os.environ.get("LF_ACCUMULATE", "0") == "1":
    graph.addPass(createPass("AccumulatePass", {"enabled": True, "precisionMode": "Double"}), "Accumulate")
    graph.addEdge("PathTracer.color", "Accumulate.input")
    graph.markOutput("Accumulate.output")
m.addGraph(graph)
scene_name = os.environ.get("LF_SCENE", "test_scenes/cornell_box.pyscene")
local_scene = Path.cwd() / "data" / scene_name
m.loadScene(str(local_scene.resolve()) if local_scene.exists() else scene_name)
m.resizeFrameBuffer(width, height)
m.clock.pause()
statistics_frames = []
frame_times = []
measure_frame_time = os.environ.get("LF_MEASURE_FRAME_TIME", "0") == "1"
if measure_frame_time:
    m.profiler.enabled = False
runs = int(os.environ.get("LF_RUNS", "1"))
initial_position, initial_target = m.scene.camera.position, m.scene.camera.target
for run in range(runs):
    # Independent realizations can share compiled programs, but never history
    # or accumulated pixels. The seed ranges are disjoint between runs.
    renderer.reset()
    if os.environ.get("LF_ACCUMULATE", "0") == "1":
        graph.getPass("Accumulate").reset()
    m.scene.camera.position, m.scene.camera.target = initial_position, initial_target
    for frame in range(int(os.environ.get("LF_FRAMES", "2"))):
        reset_case = os.environ.get("LF_RESET_CASE", "")
        if frame == 2 and reset_case:
            lf_options = dict(options["lightFieldOptions"])
            if reset_case == "vertical":
                m.scene.camera.position += float3(0, .01, 0)
                m.scene.camera.target += float3(0, .01, 0)
            elif reset_case == "material":
                m.scene.getMaterial(0).baseColor = float4(.17, .31, .59, 1)
            elif reset_case == "dimensions":
                m.resizeFrameBuffer(width + 1, height + 1)
            elif reset_case == "explicit":
                renderer.reset()
            else:
                if reset_case == "filter": lf_options["filter"] = "Box"
                elif reset_case == "view-mode": lf_options["interlacedViewMode"] = "DiscreteNominal"
                elif reset_case == "convergence": lf_options["convergenceDistance"] = 1.7
                elif reset_case == "quilt-views": lf_options["quiltViewCount"] = 7
                elif reset_case == "quilt-radius": lf_options["spatialRadius"] = 2.0
                elif reset_case == "representation":
                    lf_options.update(representation="Quilt", repurposing=False)
                    m.resizeFrameBuffer(88, 48)
                elif reset_case == "calibration":
                    profile = json.loads((Path.cwd() / "data/light_field/looking_glass_go.json").read_text())
                    profile["optics"]["offset"] += .125
                    profile_path = out / "changed-profile.json"
                    profile_path.write_text(json.dumps(profile))
                    lf_options["calibrationProfile"] = str(profile_path)
                else: raise ValueError(reset_case)
                renderer.set_properties({"lightFieldOptions": lf_options})
        if os.environ.get("LF_ADVANCE_SEED", "0") == "1":
            renderer.fixedSeed = int(os.environ.get("LF_SEED", "713")) + 104729 * run + frame
        motion = float(os.environ.get("LF_CAMERA_STEP", "0"))
        if frame > 0 and motion != 0:
            m.scene.camera.position = m.scene.camera.position + float3(motion, 0, 0)
            m.scene.camera.target = m.scene.camera.target + float3(motion, 0, 0)
        if measure_frame_time:
            if frame > 0:
                graph.get_output("PathTracer.color").device.wait()
            frame_start = time.perf_counter()
        m.renderFrame()
        if measure_frame_time:
            graph.get_output("PathTracer.color").device.wait()
            frame_times.append(dict(run=run, frame=frame, milliseconds=1000 * (time.perf_counter() - frame_start)))
        if options["useReSTIRPT"] and representation != "Disabled":
            statistics_frames.append(renderer.readLightFieldStatistics())
    m.frameCapture.outputDir = str(out)
    m.frameCapture.baseFilename = "raw" if runs == 1 else f"raw-run-{run}"
    m.frameCapture.capture()
    print("LF_RUN_COMPLETE", run, flush=True)
(out / "configuration.json").write_text(json.dumps({"requested": options, "dimensions": [width, height]}, indent=2, default=lambda value: [value.x, value.y, value.z]))
(out / "effective-properties.json").write_text(json.dumps(renderer.properties, indent=2, default=str))
if measure_frame_time:
    (out / "frame-times.json").write_text(json.dumps(frame_times, indent=2))
# Verify source/deployed correspondence independently of timestamps.
root = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
deployed = root / "build/windows-ninja-msvc/bin/Release/shaders"
provenance = {}
for folder, prefix in (("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"), ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")):
    for source in (root / folder).glob("*.slang"):
        destination = deployed / prefix / source.name
        assert destination.exists(), f"Undeployed shader: {source}"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == digest, source
        provenance[str(source.relative_to(root))] = digest
for relative in ("Rendering/Materials/IsotropicGGX.slang", "Rendering/Materials/BSDFs/SpecularMicrofacet.slang", "Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang"):
    source, destination = root / "Source/Falcor" / relative, deployed / relative
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == digest, source
    provenance[str(source.relative_to(root))] = digest
(out / "source-provenance.json").write_text(json.dumps(provenance, indent=2))
assert provenance, "No deployed-source provenance was collected"
host_sources = list((root / "Source/Modules/ReSTIRPathTracing").glob("*.cpp")) + [root / "Source/RenderPasses/PathTracer/PathTracer.cpp"]
binaries = [deployed.parent / "Mogwai.exe", deployed.parent / "Falcor.dll", deployed.parent / "plugins/PathTracer.dll"]
(out / "build-provenance.json").write_text(json.dumps({
    "hostSourceSHA256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in host_sources},
    "binarySHA256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries},
    "graphicsAPI": graph.get_output("PathTracer.color").device.info.api_name,
}, indent=2))
if options["useReSTIRPT"] and representation != "Disabled":
    statistics = renderer.readLightFieldStatistics()
    (out / "statistics.json").write_text(json.dumps(statistics, indent=2))
    (out / "frame-statistics.json").write_text(json.dumps(statistics_frames, indent=2))
    if options["lightFieldOptions"]["neighborDiagnosticSamples"]:
        metadata = renderer.writeLightFieldNeighborSelections(str(out / "neighbors.u32"))
        (out / "neighbors.json").write_text(json.dumps(metadata, indent=2))
    for statistics in statistics_frames:
        assert statistics["freshPaths"] == statistics["groups"] * options["samplesPerPixel"], statistics
        if options["lightFieldOptions"]["validateTransport"]:
            assert statistics["identityTests"] + statistics["rejectedDeltaConnectionTests"] > 0, statistics
            for key in ("identityFailures", "inverseFailures", "repeatedIdentityFailures", "reuseInverseFailures", "reuseIdentityFailures", "rejectedDeltaConnectionFailures"):
                assert statistics[key] == 0, (key, statistics)
    if os.environ.get("LF_RESET_CASE", ""):
        assert statistics_frames[0]["temporalDomains"] == 0
        assert statistics_frames[1]["temporalDomains"] > 0
        assert statistics_frames[2]["temporalDomains"] == 0, statistics_frames[2]
        assert statistics_frames[3]["temporalDomains"] > 0
print("LF_VALIDATION_RENDER_COMPLETE", flush=True)
exit()

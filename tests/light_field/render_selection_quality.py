"""Native fixed-camera LF quality capture, driven by run_selection_quality.py."""
import copy
import json
import os
import sys
from pathlib import Path
import time
from falcor import *

sys.dont_write_bytecode = True  # Scene/scorer sources may belong to a read-only reference checkout.

out = Path(os.environ["LF_QUALITY_OUTPUT"])
settings = json.loads(Path(os.environ["LF_QUALITY_SETTINGS"]).read_text())
options = copy.deepcopy(settings["baseConfiguration"]["options"])
reference = settings["mode"] == "PT"
options.update(samplesPerPixel=1 if reference else settings.get("initialTrees", 1), useReSTIRPT=not reference, fixedSeed=900000)
options["reSTIRPathTracingOptions"].update(useTemporalResampling=False)
lf = options["lightFieldOptions"]
lf.update(repurposing=False, rounds=settings["rounds"], validateTransport=False,
          profileReuseStages=False, jointNeighborSelection="RankedPool" if reference else settings["mode"])
if reference:
    lf.update(neighbors="None", rounds=1)
lf.update(settings.get("lightFieldOverrides", {}))
graph = RenderGraph("LFSelectionQuality")
renderer = createPass("PathTracer", options)
graph.addPass(renderer, "PathTracer")
if reference:
    accumulator = createPass("AccumulatePass", dict(enabled=True, precisionMode="Double", autoReset=False, maxFrameCount=0))
    graph.addPass(accumulator, "Accumulate")
    graph.addEdge("PathTracer.color", "Accumulate.input")
    graph.markOutput("Accumulate.output")
else:
    graph.markOutput("PathTracer.color")
m.addGraph(graph)
m.loadScene(settings["baseConfiguration"]["scene"])
m.resizeFrameBuffer(*settings["baseConfiguration"]["dimensions"])
m.clock.pause()
m.ui = False
m.profiler.enabled = False
camera = m.scene.camera
camera_state = {name: [getattr(camera, name).x, getattr(camera, name).y, getattr(camera, name).z]
                for name in ["position", "target", "up"]}
camera_state.update({name: getattr(camera, name) for name in
                    ["aspectRatio", "focalLength", "frameHeight", "focalDistance", "apertureRadius"]})
(out / "configuration.json").write_text(json.dumps(dict(options=options,
    dimensions=settings["baseConfiguration"]["dimensions"], camera=camera_state,
    referenceSPP=settings["referenceSPP"] if reference else None,
    sampleSeeds=settings["seeds"] if not reference else None,
    fixedCamera=True, rawLinearHDR=True, accumulation="Double, manual reset" if reference else "None"), indent=2))
output_name = "Accumulate.output" if reference else "PathTracer.color"
for i in range(3):
    renderer.fixedSeed = 900000 + i
    m.renderFrame()
device = graph.get_output(output_name).device
device.wait()
(out / "device.json").write_text(json.dumps(dict(adapter=device.info.adapter_name, api=device.info.api_name), indent=2))
(out / "effective-properties.json").write_text(json.dumps(dict(renderer.properties), indent=2, default=str))
(out / "scene-stats.json").write_text(json.dumps(dict(m.scene.stats), indent=2, default=str))
m.frameCapture.outputDir = str(out)

def capture(name):
    m.frameCapture.baseFilename = name
    m.frameCapture.capture()
    device.wait()

start = time.perf_counter()
if reference:
    accumulator.reset()
    spp = settings["referenceSPP"]
    for sample in range(spp):
        renderer.fixedSeed = settings["referenceSeed"] + sample
        m.renderFrame()
        if sample + 1 in (1, spp // 2, spp):
            capture(f"pt-{sample + 1:04d}spp")
        if (sample + 1) % 128 == 0:
            device.wait()
            progress = dict(samplesCompleted=sample + 1, samplesRequired=spp,
                            seconds=time.perf_counter() - start)
            (out / "progress.json").write_text(json.dumps(progress))
            print("LF_REFERENCE_PROGRESS", json.dumps(progress), flush=True)
else:
    rows = []
    for index, seed in enumerate(settings["seeds"]):
        renderer.fixedSeed = seed
        m.renderFrame()
        device.wait()
        capture(f"sample-{index:02d}")
        statistics = renderer.readLightFieldStatistics()
        assert statistics["freshPaths"] == statistics["targets"] * options["samplesPerPixel"]
        assert statistics["anchorShifts"] == statistics["temporalDomains"] == 0
        row = dict(index=index, seed=seed, statistics=statistics)
        if lf.get("neighborDiagnosticSamples", 0):
            binary = out / f"seed-{index:02d}.u32"
            row.update(binary=binary.name, metadata=renderer.writeLightFieldNeighborSelections(str(binary)))
        rows.append(row)
        (out / "samples.json").write_text(json.dumps(rows, indent=2))
        print("LF_QUALITY_SAMPLE", index, seed, flush=True)
device.wait()
if settings.get("unprofiledTiming", False) and not reference:
    # Headline wall timings with all profiling disabled, separately from the
    # stage-instrumented measurements below. No capture/readback in intervals.
    m.profiler.enabled = False
    if lf.get("neighborDiagnosticSamples", 0):
        renderer.set_properties({"lightFieldOptions": dict(lf, neighborDiagnosticSamples=0)})
        (out / "timing-effective-properties.json").write_text(json.dumps(dict(renderer.properties), indent=2, default=str))
    walls = []
    warmup = settings.get("timingWarmup", 6)
    frames = settings.get("timingFrames", 5)
    for frame in range(warmup + frames):
        renderer.fixedSeed = 720000 + frame
        begin = time.perf_counter()
        m.renderFrame()
        device.wait()
        if frame >= warmup: walls.append(1000 * (time.perf_counter() - begin))
    (out / "unprofiled-timings.json").write_text(json.dumps(dict(wallSamplesMs=walls,
        warmup=warmup, measuredFrames=frames, profilerEnabled=False,
        timing="renderFrame plus device.wait; no capture or statistics readback in timed intervals"), indent=2))
if settings.get("qualityProfile", False) and not reference:
    # Instrumented counters are used only for the quality captures above.
    # Profile a clean variant separately, with no capture/readback in timed frames.
    profile_options = dict(options["lightFieldOptions"], measureReuseSuccess=False, profileReuseStages=True)
    renderer.set_properties({"lightFieldOptions": profile_options})
    m.profiler.enabled = True
    timings = {}
    for phase in settings.get("timingPhases", ["static", "moving"]):
        camera_start = dict(position=[camera.position.x, camera.position.y, camera.position.z],
                            target=[camera.target.x, camera.target.y, camera.target.z])
        for frame in range(6):
            if phase == "moving":
                camera.position = camera.position + float3(.00025, 0, 0)
                camera.target = camera.target + float3(.00025, 0, 0)
            renderer.fixedSeed = 700000 + frame
            m.renderFrame()
            device.wait()
        m.profiler.start_capture(4)
        walls = []
        for frame in range(4):
            if phase == "moving":
                camera.position = camera.position + float3(.00025, 0, 0)
                camera.target = camera.target + float3(.00025, 0, 0)
            renderer.fixedSeed = 710000 + frame
            begin = time.perf_counter()
            m.renderFrame()
            device.wait()
            elapsed = 1000 * (time.perf_counter() - begin)
            if frame < 3: walls.append(elapsed)
        capture_data = m.profiler.end_capture()
        assert capture_data["frame_count"] == 3
        timings[phase] = dict(wallSamplesMs=walls, profiler=capture_data,
            statistics=renderer.readLightFieldStatistics(), cameraStep=.00025 if phase == "moving" else 0,
            cameraStart=camera_start,
            cameraEnd=dict(position=[camera.position.x, camera.position.y, camera.position.z],
                           target=[camera.target.x, camera.target.y, camera.target.z]),
            warmup=6, measuredFrames=3, measureReuseSuccess=False, profileReuseStages=True,
            timing="renderFrame plus device.wait; no capture or statistics readback in timed intervals")
        if phase in settings.get("captureTimingPhases", []):
            capture("timing-" + phase)
    (out / "timings.json").write_text(json.dumps(timings, indent=2))
if settings.get("envelopePhaseProfile", False):
    phase_profile = renderer.profileLightFieldEnvelope()
    (out / "envelope-phases.json").write_text(json.dumps(phase_profile, indent=2))
(out / "completion.json").write_text(json.dumps(dict(complete=True,
    seconds=time.perf_counter() - start, referenceSPP=settings["referenceSPP"] if reference else None,
    realizations=1 if reference else len(settings["seeds"])), indent=2))
print("LF_SELECTION_QUALITY_COMPLETE", flush=True)
exit()

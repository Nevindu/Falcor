"""Mogwai worker for the native 1-tree equal-time campaign.

Inputs are a frozen JSON settings file and a fresh output directory supplied
through LF_EQUAL_TIME_SETTINGS / LF_EQUAL_TIME_OUTPUT.
"""
import copy
import json
import os
from pathlib import Path
import time
from falcor import *

out = Path(os.environ["LF_EQUAL_TIME_OUTPUT"])
cfg = json.loads(Path(os.environ["LF_EQUAL_TIME_SETTINGS"]).read_text())
method, phase = cfg["method"], cfg["phase"]
assert method in ("reuse", "pt") and phase in ("timing", "quality")
assert cfg["initialTrees"] == 1
pt_frames = int(cfg.get("ptFrames", 1))
pt_spp = int(cfg.get("ptSppPerFrame", 1))
assert pt_frames == 1 and 1 <= pt_spp <= 128
options = copy.deepcopy(cfg["baseConfiguration"]["options"])
options.update(samplesPerPixel=cfg["initialTrees"] if method == "reuse" else pt_spp,
               useReSTIRPT=method == "reuse", fixedSeed=900000)
options["reSTIRPathTracingOptions"]["useTemporalResampling"] = False
lf = options["lightFieldOptions"]
lf.update(repurposing=False, validateTransport=False, profileReuseStages=False,
          measureReuseSuccess=False,
          ssatCompatibilitySolidAngle=cfg["solidAngle"],
          ssatCompatibilityNormalPower=cfg["normalPower"],
          randomDiskCandidates=cfg["candidateCount"],
          randomDiskEarlyStop=cfg["earlyStop"])
if method == "reuse":
    lf.update(neighbors="RandomScreenDisk", jointPoolBuilder="Analytic",
              jointNeighborSelection="RankedPool", ssatSampler="Race",
              randomDiskGuiding=cfg["diskGuiding"],
              spatialNeighbors=6, angularNeighbors=0, spatialRadius=8.0, rounds=3,
              reuseSchedule="Direct")
else:
    lf.update(neighbors="None", jointPoolBuilder="Analytic",
              jointNeighborSelection="RankedPool", ssatSampler="Race", rounds=1,
              randomDiskGuiding="None")

graph = RenderGraph("LF1TreeDiskEqualTime")
renderer = createPass("PathTracer", options)
graph.addPass(renderer, "PathTracer")
graph.markOutput("PathTracer.color")
output_name = "PathTracer.color"
m.addGraph(graph)
m.loadScene(cfg["baseConfiguration"]["scene"])
m.resizeFrameBuffer(*cfg["baseConfiguration"]["dimensions"])
m.clock.pause()
m.ui = False
m.profiler.enabled = False
camera = m.scene.camera
camera_state = {name: [getattr(camera, name).x, getattr(camera, name).y,
                       getattr(camera, name).z] for name in ("position", "target", "up")}
camera_state.update({name: getattr(camera, name) for name in
    ("aspectRatio", "focalLength", "frameHeight", "focalDistance", "apertureRadius")})
(out / "configuration.json").write_text(json.dumps(dict(options=options,
    dimensions=cfg["baseConfiguration"]["dimensions"], camera=camera_state,
    scene=cfg["baseConfiguration"]["scene"],
    method=method, phase=phase, ptFrames=pt_frames, ptSppPerFrame=pt_spp,
    accumulation="None"), indent=2))

# Compilation, scene setup and first-use caches are outside measurement.
for index in range(3):
    renderer.fixedSeed = 900000 + index
    m.renderFrame()
device = graph.get_output(output_name).device
device.wait()
(out / "device.json").write_text(json.dumps(dict(adapter=device.info.adapter_name,
    api=device.info.api_name), indent=2))
(out / "effective-properties.json").write_text(json.dumps(dict(renderer.properties),
    indent=2, default=str))
m.frameCapture.outputDir = str(out)

def estimate(seed, capture_name=None):
    start = time.perf_counter()
    renderer.fixedSeed = seed
    m.renderFrame()
    device.wait()
    elapsed = 1000 * (time.perf_counter() - start)
    if capture_name:
        m.frameCapture.baseFilename = capture_name
        m.frameCapture.capture()
        device.wait()
    return elapsed

if phase == "timing":
    warmup = int(cfg["timingWarmup"])
    measured = int(cfg["timingTrials"])
    assert warmup >= 3 and measured >= 5
    times = []
    for trial in range(warmup + measured):
        elapsed = estimate(700000 + 1000003 * trial)
        if trial >= warmup:
            times.append(elapsed)
    (out / "timing.json").write_text(json.dumps(dict(samplesMs=times,
        warmupTrials=warmup, measuredTrials=measured, ptFrames=pt_frames,
        ptSppPerFrame=pt_spp, profilerEnabled=False,
        rule="one renderFrame plus device.wait; no capture/readback or accumulation"), indent=2))
else:
    rows = []
    for index, seed in enumerate(cfg["seeds"]):
        elapsed = estimate(seed, f"sample-{index:02d}")
        row = dict(index=index, seed=seed, elapsedMs=elapsed)
        if method == "reuse":
            row["statistics"] = renderer.readLightFieldStatistics()
        rows.append(row)
        (out / "samples.json").write_text(json.dumps(rows, indent=2))
        print("LF_EQUAL_TIME_SAMPLE", method, index, seed, flush=True)
(out / "completion.json").write_text(json.dumps(dict(complete=True,
    method=method, phase=phase, realizations=len(cfg["seeds"]) if phase == "quality" else None), indent=2))
print("LF_EQUAL_TIME_DONE", method, phase, flush=True)
exit()

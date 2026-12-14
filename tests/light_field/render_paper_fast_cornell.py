"""Headless Falcor worker for the paper-Fast Cornell performance diagnostic."""
import copy
import json
import os
from pathlib import Path
import time

from falcor import *

case = json.loads(Path(os.environ["LF_PAPER_CASE"]).read_text())
out = Path(os.environ["LF_PAPER_OUTPUT"])
out.mkdir(parents=True, exist_ok=False)
base = json.loads(Path(case["baseSettings"]).read_text())["baseConfiguration"]
options = copy.deepcopy(base["options"])
options.update(samplesPerPixel=1, useReSTIRPT=True, fixedSeed=900000)
options["reSTIRPathTracingOptions"]["useTemporalResampling"] = case["temporal"]
lf = options["lightFieldOptions"]
lf.update(representation="DirectInterlaced", calibrationProfile=case["calibration"],
          repurposing=False, validateTransport=False, profileReuseStages=False,
          measureReuseSuccess=False, neighbors="RandomScreenDisk",
          jointPoolBuilder="Analytic", jointNeighborSelection="RankedPool",
          ssatSampler="Race", spatialNeighbors=1, angularNeighbors=0,
          spatialRadius=30.0, rounds=1, reuseSchedule="Direct",
          randomDiskGuiding="PositionNormal" if case["guided"] else "None",
          randomDiskCandidates=32, randomDiskEarlyStop=True,
          ssatCompatibilitySolidAngle=0.05,
          ssatCompatibilityNormalPower=8.0)
graph = RenderGraph("LFPaperFastCornell")
renderer = createPass("PathTracer", options)
graph.addPass(renderer, "PathTracer")
graph.markOutput("PathTracer.color")
m.addGraph(graph)
m.loadScene(base["scene"])
m.resizeFrameBuffer(*case["dimensions"])
m.clock.pause()
m.ui = False
m.profiler.enabled = False
(out / "configuration.json").write_text(json.dumps(dict(options=options,
    dimensions=case["dimensions"], warmup=case["warmup"],
    measuredFrames=case["measuredFrames"], temporal=case["temporal"],
    selectionWorkload="M=1, K=32, R=30px, one spatial reuse pass"), indent=2))
for i in range(case["warmup"]):
    renderer.fixedSeed = 700000 + i
    m.renderFrame()
device = graph.get_output("PathTracer.color").device
device.wait()
(out / "device.json").write_text(json.dumps(dict(adapter=device.info.adapter_name,
    api=device.info.api_name), indent=2))
(out / "effective-properties.json").write_text(json.dumps(dict(renderer.properties), indent=2, default=str))
walls = []
for i in range(case["measuredFrames"]):
    renderer.fixedSeed = 720000 + i
    start = time.perf_counter()
    m.renderFrame()
    device.wait()
    walls.append(1000.0 * (time.perf_counter() - start))
(out / "wall-times.json").write_text(json.dumps(walls, indent=2))
(out / "statistics.json").write_text(json.dumps(renderer.readLightFieldStatistics(), indent=2))
if case["profile"]:
    renderer.set_properties({"lightFieldOptions": dict(lf, profileReuseStages=True)})
    m.profiler.enabled = True
    for i in range(8):
        renderer.fixedSeed = 740000 + i
        m.renderFrame()
    device.wait()
    m.profiler.start_capture(7)
    for i in range(7):
        renderer.fixedSeed = 750000 + i
        m.renderFrame()
        device.wait()
    capture = m.profiler.end_capture()
    assert capture["frame_count"] == 6
    (out / "profile.json").write_text(json.dumps(capture, indent=2))
print("PAPER_FAST_CORNELL_COMPLETE", out, flush=True)
exit()

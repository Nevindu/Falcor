"""Profile native random-disk LF stages for a frozen benchmark reuse config."""
import copy
import json
import os
from pathlib import Path
import time
from falcor import *

settings = json.loads(Path(os.environ["LF_PROFILE_SETTINGS"]).read_text())
out = Path(os.environ["LF_PROFILE_OUTPUT"])
out.mkdir(parents=True, exist_ok=False)
assert settings["method"] == "reuse" and settings["initialTrees"] == 1
options = copy.deepcopy(settings["baseConfiguration"]["options"])
options.update(samplesPerPixel=1, useReSTIRPT=True, fixedSeed=900000)
options["reSTIRPathTracingOptions"]["useTemporalResampling"] = False
lf = options["lightFieldOptions"]
lf.update(repurposing=False, validateTransport=False, profileReuseStages=True,
          measureReuseSuccess=False, neighbors="RandomScreenDisk",
          jointPoolBuilder="Analytic", jointNeighborSelection="RankedPool",
          ssatSampler="Race", spatialNeighbors=6, angularNeighbors=0,
          spatialRadius=8.0, rounds=3, reuseSchedule="Direct",
          randomDiskGuiding=settings.get("diskGuiding", "None"),
          randomDiskCandidates=int(os.environ.get("LF_PROFILE_CANDIDATES", settings.get("candidateCount", 32))),
          randomDiskEarlyStop=os.environ.get("LF_PROFILE_EARLY_STOP", str(settings.get("earlyStop", True))).lower() == "true",
          ssatCompatibilitySolidAngle=settings.get("solidAngle", 0.05),
          ssatCompatibilityNormalPower=settings.get("normalPower", 8.0))
(out / "configuration.json").write_text(json.dumps(options, indent=2))
graph = RenderGraph("LFProfileRandomDiskGuiding")
renderer = createPass("PathTracer", options)
graph.addPass(renderer, "PathTracer")
graph.markOutput("PathTracer.color")
m.addGraph(graph)
m.loadScene(settings["baseConfiguration"]["scene"])
m.resizeFrameBuffer(*settings["baseConfiguration"]["dimensions"])
m.clock.pause()
m.ui = False
m.profiler.enabled = True
for i in range(24):
    renderer.fixedSeed = 700000 + i
    m.renderFrame()
device = graph.get_output("PathTracer.color").device
device.wait()
(out / "device.json").write_text(json.dumps(dict(adapter=device.info.adapter_name,
    api=device.info.api_name), indent=2))
(out / "effective-properties.json").write_text(json.dumps(dict(renderer.properties), indent=2, default=str))
m.profiler.start_capture(7)
walls = []
for i in range(7):
    renderer.fixedSeed = 720000 + i
    begin = time.perf_counter()
    m.renderFrame()
    device.wait()
    if i < 6:
        walls.append(1000.0 * (time.perf_counter() - begin))
capture = m.profiler.end_capture()
assert capture["frame_count"] == 6
(out / "profile.json").write_text(json.dumps(capture, indent=2))
(out / "wall-times.json").write_text(json.dumps(walls, indent=2))
(out / "statistics.json").write_text(json.dumps(renderer.readLightFieldStatistics(), indent=2))
print("PROFILE_RANDOM_DISK_COMPLETE", out, flush=True)
exit()

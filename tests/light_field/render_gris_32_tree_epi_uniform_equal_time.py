"""Mogwai worker; invoked only by the controller's explicit `run` command."""
import json
import os
from pathlib import Path
import time
from falcor import *

out = Path(os.environ["LF_EQUAL_TIME_OUTPUT"])
cfg = json.loads(Path(os.environ["LF_EQUAL_TIME_SETTINGS"]).read_text())
options = cfg["options"]
assert cfg["phase"] in ("timing", "quality", "smoke")
assert cfg["method"] in ("reuse", "pt")
assert not options["reSTIRPathTracingOptions"]["useTemporalResampling"]
assert not options["lightFieldOptions"]["repurposing"]
graph = RenderGraph("EPI32TreeEqualTime")
renderer = createPass("PathTracer", options)
graph.addPass(renderer, "PathTracer")
graph.markOutput("PathTracer.color")
m.addGraph(graph)
m.loadScene(cfg["scene"])
m.resizeFrameBuffer(*cfg["dimensions"])
m.clock.pause()
m.ui = False
m.profiler.enabled = False
camera = m.scene.camera
camera_state = {k: [getattr(camera, k).x, getattr(camera, k).y, getattr(camera, k).z]
                for k in ("position", "target", "up")}
camera_state.update({k: getattr(camera, k) for k in
                    ("aspectRatio", "focalLength", "frameHeight", "focalDistance", "apertureRadius")})
(out / "configuration.json").write_text(json.dumps(dict(
    options=options, dimensions=cfg["dimensions"], camera=camera_state,
    scene=cfg["scene"], accumulation="None", profilerEnabled=False), indent=2))
for i in range(3):
    renderer.fixedSeed = 900000 + i
    m.renderFrame()
device = graph.get_output("PathTracer.color").device
device.wait()
(out / "device.json").write_text(json.dumps(dict(
    adapter=device.info.adapter_name, api=device.info.api_name), indent=2))
(out / "effective-properties.json").write_text(json.dumps(dict(renderer.properties), indent=2, default=str))
(out / "scene-stats.json").write_text(json.dumps(dict(m.scene.stats), indent=2, default=str))
m.frameCapture.outputDir = str(out)

def estimate(seed):
    start = time.perf_counter()
    renderer.fixedSeed = seed
    m.renderFrame()
    device.wait()
    return 1000 * (time.perf_counter() - start)

if cfg["phase"] == "timing":
    times = []
    for i in range(cfg["timingWarmup"] + cfg["timingTrials"]):
        elapsed = estimate(700000 + 1000003 * i)
        if i >= cfg["timingWarmup"]:
            times.append(elapsed)
    (out / "timing.json").write_text(json.dumps(dict(
        samplesMs=times, warmupTrials=cfg["timingWarmup"], measuredTrials=cfg["timingTrials"],
        profilerEnabled=False, captureEnabled=False, statisticsReadback=False), indent=2))
else:
    rows = []
    for index, seed in enumerate(cfg["seeds"]):
        elapsed = estimate(seed)
        m.frameCapture.baseFilename = f"sample-{index:02d}"
        m.frameCapture.capture()
        device.wait()
        row = dict(index=index, seed=seed, elapsedMs=elapsed)
        if cfg["method"] == "reuse":
            row["statistics"] = renderer.readLightFieldStatistics()
        rows.append(row)
        (out / "samples.json").write_text(json.dumps(rows, indent=2))
        print("EPI_EQUAL_TIME_SAMPLE", cfg["method"], index, seed, flush=True)
(out / "completion.json").write_text(json.dumps(dict(complete=True), indent=2))
print("EPI_EQUAL_TIME_DONE", cfg["method"], cfg["phase"], flush=True)
exit()

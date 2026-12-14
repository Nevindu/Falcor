"""Mogwai worker: capture final selected source IDs for one LF reuse mode."""
import copy
import json
import os
from pathlib import Path

from falcor import *

out = Path(os.environ["LF_NEIGHBOR_DIAGNOSTIC_OUTPUT"])
cfg = json.loads(Path(os.environ["LF_NEIGHBOR_DIAGNOSTIC_SETTINGS"]).read_text())
method = cfg["method"]
assert method in ("indexed_ranked", "pruned_race")
options = copy.deepcopy(cfg["baseConfiguration"]["options"])
options.update(samplesPerPixel=1, useReSTIRPT=True, fixedSeed=900000)
options["reSTIRPathTracingOptions"]["useTemporalResampling"] = False
lf = options["lightFieldOptions"]
lf.update(representation="DirectInterlaced", filter="Gaussian", boundary="LegacyClamp",
          repurposing=False, neighbors="JointSpatioAngular", spatialNeighbors=3,
          angularNeighbors=3, rounds=3, reuseSchedule="Direct",
          ssatCompatibility="None", randomDiskGuiding="None",
          neighborDiagnosticSamples=cfg["diagnosticSamples"],
          validateTransport=False, profileReuseStages=False,
          measureReuseSuccess=False)
if method == "indexed_ranked":
    lf.update(jointPoolBuilder="Indexed", jointNeighborSelection="RankedPool",
              ssatSampler="Race", spatialRadius=8.0, angularRadius=4,
              cacheJointNeighbors=True)
else:
    lf.update(jointPoolBuilder="SSAT", jointNeighborSelection="Weighted",
              ssatSampler="PrunedRace", ssatGatherRadius=1,
              ssatSpatialSigma=3.0, ssatAngularSigma=0.5)

graph = RenderGraph("LFNeighborSelectionDiagnostic")
renderer = createPass("PathTracer", options)
graph.addPass(renderer, "PathTracer")
graph.markOutput("PathTracer.color")
m.addGraph(graph)
m.loadScene(cfg["baseConfiguration"]["scene"])
m.resizeFrameBuffer(*cfg["dimensions"])
m.clock.pause()
m.ui = False
m.profiler.enabled = False
camera = m.scene.camera
camera_state = {name: [getattr(camera, name).x, getattr(camera, name).y,
                       getattr(camera, name).z] for name in ("position", "target", "up")}
camera_state.update({name: getattr(camera, name) for name in
    ("aspectRatio", "focalLength", "frameHeight", "focalDistance", "apertureRadius")})
(out / "configuration.json").write_text(json.dumps(dict(options=options,
    dimensions=cfg["dimensions"], camera=camera_state,
    scene=cfg["baseConfiguration"]["scene"], method=method), indent=2))

# Compile and build the static Indexed cache before capturing the eight seeds.
for index in range(3):
    renderer.fixedSeed = 900000 + index
    m.renderFrame()
device = graph.get_output("PathTracer.color").device
device.wait()
(out / "effective-properties.json").write_text(json.dumps(dict(renderer.properties), indent=2, default=str))

rows = []
for index, seed in enumerate(cfg["seeds"]):
    renderer.fixedSeed = seed
    m.renderFrame()
    device.wait()
    binary = out / f"seed-{index:02d}.u32"
    metadata = renderer.writeLightFieldNeighborSelections(str(binary))
    statistics = renderer.readLightFieldStatistics()
    rows.append(dict(seed=seed, binary=binary.name, metadata=metadata,
                     statistics=statistics))
    (out / "samples.json").write_text(json.dumps(rows, indent=2))
    print("LF_NEIGHBOR_SAMPLE", method, index, seed, flush=True)
(out / "completion.json").write_text(json.dumps(dict(complete=True, method=method,
    samples=len(rows), adapter=device.info.adapter_name, api=device.info.api_name), indent=2))
print("LF_NEIGHBOR_DONE", method, flush=True)
exit()

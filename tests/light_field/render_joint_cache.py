"""Cache/uncached GPU equivalence and invalidation probe; raw outputs retained."""
import json
import os
from pathlib import Path
from falcor import *

root = Path.cwd()
out = Path(os.environ["LF_CACHE_OUTPUT"])
out.mkdir(parents=True, exist_ok=True)
graph = RenderGraph("LFJointCacheValidation")
options = {
    "samplesPerPixel": 1, "fixedSeed": 713, "useReSTIRPT": True,
    "tracePassMode": "MinimalPayload", "useSER": False,
    "maxSurfaceBounces": 6, "maxDiffuseBounces": 6,
    "maxSpecularBounces": 6, "maxTransmissionBounces": 6,
    "emissiveSampler": "Power",
}
renderer = createPass("PathTracer", options)
graph.addPass(renderer, "PathTracer")
graph.markOutput("PathTracer.color")
m.addGraph(graph)
m.loadScene("test_scenes/cornell_box.pyscene")
m.clock.pause()
m.ui = False
camera = m.scene.camera
initial_color = m.scene.getMaterial(0).baseColor
records = []
profile = json.loads((root / "data/light_field/looking_glass_go.json").read_text())
profile["optics"]["offset"] += .125
(out / "changed-profile.json").write_text(json.dumps(profile))
for shift in ("Hybrid", "Reconnection"):
    for filter_name in ("Point", "Gaussian"):
        for repurpose in (False, True):
            case = f"{shift}-{filter_name}-{'on' if repurpose else 'off'}"
            for cached in (False, True):
                camera.position, camera.target, camera.up = float3(0, .28, 1.2), float3(0, .28, 0), float3(0, 1, 0)
                camera.focalLength = 35
                m.scene.getMaterial(0).baseColor = initial_color
                m.resizeFrameBuffer(65, 33)
                lf = dict(representation="DirectInterlaced", filter=filter_name,
                    calibrationProfile="light_field/looking_glass_go.json", repurposing=repurpose,
                    anchorWeights=float3(1, 3, 7) if repurpose else float3(1),
                    neighbors="JointSpatioAngular", spatialNeighbors=3, angularNeighbors=3,
                    spatialRadius=8., angularRadius=4, rounds=3,
                    cacheJointNeighbors=cached, validateTransport=True)
                renderer.set_properties(dict(options, lightFieldOptions=lf,
                    reSTIRPathTracingOptions=dict(sampleDI=True, useTemporalResampling=True,
                        shiftMapping=shift, retraceScheduleType="Compact")))
                extended = shift == "Hybrid" and filter_name == "Gaussian" and not repurpose
                stages = ["initial", "static", "horizontal", "static-after-motion"]
                if extended:
                    stages += ["vertical", "roll", "projection", "material", "explicit-reset", "dimensions",
                        "calibration", "convergence", "radius", "weights", "filter", "boundary", "grouping"]
                for frame, stage in enumerate(stages):
                    if stage == "horizontal":
                        camera.position += float3(.00025, 0, 0)
                        camera.target += float3(.00025, 0, 0)
                    elif stage == "vertical":
                        camera.position += float3(0, .00025, 0)
                        camera.target += float3(0, .00025, 0)
                    elif stage == "roll": camera.up = float3(.12, 1, 0)
                    elif stage == "projection": camera.focalLength = 36
                    elif stage == "material": m.scene.getMaterial(0).baseColor = float4(.17, .31, .59, 1)
                    elif stage == "explicit-reset": renderer.reset()
                    elif stage == "dimensions": m.resizeFrameBuffer(67, 35)
                    elif stage in ("calibration", "convergence", "radius", "weights", "filter", "boundary", "grouping"):
                        if stage == "calibration": lf["calibrationProfile"] = str((out / "changed-profile.json").resolve())
                        elif stage == "convergence": lf["convergenceDistance"] = 1.7
                        elif stage == "radius": lf["spatialRadius"] = 9.
                        elif stage == "weights": lf["anchorWeights"] = float3(1, 3, 7)
                        elif stage == "filter": lf["filter"] = "Box"
                        elif stage == "boundary": lf["boundary"] = "Extend"
                        elif stage == "grouping": lf["repurposing"] = True
                        renderer.set_properties({"lightFieldOptions": lf})
                    renderer.fixedSeed = 713 + frame
                    m.renderFrame()
                    stats = renderer.readLightFieldStatistics()
                    expected = int(cached and not stage.startswith("static"))
                    assert stats["jointCacheBuildsThisFrame"] == expected, (case, cached, stage, stats)
                    if cached and repurpose: assert stats["jointCacheVariants"] == 2
                    for key in ("identityFailures", "inverseFailures", "repeatedIdentityFailures", "reuseInverseFailures", "reuseIdentityFailures"):
                        assert stats[key] == 0, (case, cached, stage, key, stats)
                    m.frameCapture.outputDir = str(out)
                    name = f"{case}-{'cached' if cached else 'uncached'}-{frame:02}-{stage}"
                    m.frameCapture.baseFilename = name
                    m.frameCapture.capture()
                    records.append(dict(case=case, cached=cached, frame=frame, stage=stage, name=name, statistics=stats))
                    (out / "records.json").write_text(json.dumps(records, indent=2))
                print("LF_CACHE_CASE_PASS", case, cached, flush=True)
print("LF_CACHE_VALIDATION_COMPLETE", flush=True)
exit()

"""Mogwai worker for validate_quilt_motion.py. All captures are raw linear HDR."""
import json
import os
from pathlib import Path
from falcor import *

out = Path(os.environ["LF_OUTPUT"]).resolve()
out.mkdir(parents=True, exist_ok=True)
restir = os.environ.get("LF_RESTIR", "1") == "1"
dynamic = os.environ.get("LF_DYNAMIC", "1") == "1"
plane = os.environ.get("LF_QUILT_MOTION_SCENE", "plane") == "plane"
sequence = os.environ.get("LF_SEQUENCE", "motion")
reverse = os.environ.get("LF_REVERSE", "0") == "1"
native = os.environ.get("LF_NATIVE", "0") == "1"
tile = (372, 682) if native else ((32, 24) if plane else (16, 12))
size = (tile[0] * 11, tile[1] * 6)
profile = json.loads((Path.cwd() / "data/light_field/looking_glass_go.json").read_text())
profile["camera"]["viewSpacing"] = .018
profile["camera"]["totalBaseline"] = .018 * 66
profile["optics"]["reverseViews"] = reverse
profile_path = out / "calibration.json"
profile_path.write_text(json.dumps(profile))
options = {
    "samplesPerPixel": 1 if restir else 8, "fixedSeed": 173,
    "tracePassMode": "MinimalPayload", "useReSTIRPT": restir, "useSER": False,
    "maxSurfaceBounces": 6, "maxDiffuseBounces": 6, "maxSpecularBounces": 6, "maxTransmissionBounces": 6,
    "emissiveSampler": "Power", "useRussianRoulette": True,
    "reSTIRPathTracingOptions": {"sampleDI": True, "useAreaReservoirs": False,
        "useTemporalResampling": True, "temporalUpdateForDynamicScene": dynamic,
        "shiftMapping": os.environ.get("LF_SHIFT", "Hybrid"), "retraceScheduleType": "Compact", "maxHistoryLength": 20},
    "lightFieldOptions": {"representation": "Quilt", "filter": "Point", "repurposing": False,
        "calibrationProfile": str(profile_path), "convergenceDistance": 1.2,
        "neighbors": "None" if plane else "QuiltEPIDisk", "spatialRadius": 10., "quiltViewCount": 66,
        "reuseSchedule": "Direct", "validateTransport": False},
}
graph = RenderGraph("QuiltMotionValidation")
renderer = createPass("PathTracer", options)
renderer.useFixedSeed = True
graph.addPass(renderer, "PathTracer")
graph.markOutput("PathTracer.color")
m.addGraph(graph)
m.loadScene(str((Path.cwd() / "data/light_field/validation_quilt_motion.pyscene").resolve()))
m.resizeFrameBuffer(*size)
m.clock.pause()
m.scene.animated = True
m.scene.loopAnimations = False
initial_position, initial_target = m.scene.camera.position, m.scene.camera.target
runs = int(os.environ.get("LF_RUNS", "1"))
frames = []
def xyz(v):
    return [v.x, v.y, v.z]

for run in range(runs):
    renderer.reset()
    m.scene.camera.position, m.scene.camera.target = initial_position, initial_target
    times = [0., .1, .2, .2, .3, .3, .4, .4] if sequence == "motion" else [0., .1, .2, .3, .4, .5]
    if native:
        times = [0., .1]
    for frame, time in enumerate(times):
        m.clock.time = time
        renderer.fixedSeed = (173 if restir else 918733) + 104729 * run + frame
        if sequence == "motion":
            if frame == 2:
                m.scene.camera.position += float3(.03, .02, .04)
                m.scene.camera.target += float3(-.02, .01, .02)
            if frame == 5:
                m.scene.getMaterial("MovingMatte").baseColor = float4(.5, .3, .1, 1)
            if frame == 7:
                renderer.reset()
        elif sequence == "resets":
            if frame == 2:
                m.scene.animated = False
            if frame == 3:
                m.scene.animated = True
            if frame == 4:
                size = (44 * 11, 30 * 6)
                m.resizeFrameBuffer(*size)
        m.renderFrame()
        camera = m.scene.camera
        entry = {"run": run, "frame": frame, "time": time, "size": size,
            "camera": {"position": xyz(camera.position), "target": xyz(camera.target), "up": xyz(camera.up),
                "frameHeight": camera.frameHeight, "focalLength": camera.focalLength},
            "statistics": renderer.readLightFieldStatistics() if restir else {}}
        if restir and runs == 1 and (not native or frame == len(times) - 1):
            entry["motion"] = renderer.writeLightFieldMotionVectors(str(out / f"motion-{frame}.f32"))
        frames.append(entry)
        if not native and (frame == len(times) - 1 or (runs == 1 and frame == 3)):
            m.frameCapture.outputDir = str(out)
            m.frameCapture.baseFilename = f"run-{run}-frame-{frame}"
            m.frameCapture.capture()
        (out / "frames.json").write_text(json.dumps(frames, indent=2))
(out / "configuration.json").write_text(json.dumps({"options": options, "tile": tile, "sequence": sequence}, indent=2))
print("QUILT_MOTION_COMPLETE", flush=True)
exit()

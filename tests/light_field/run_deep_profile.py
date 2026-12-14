"""Isolate D3D12 LF costs; shader approximations are diagnostic, not accepted changes.

Only the current Falcor deployment is temporarily modified. Every modified byte
is saved and restored in finally. Do not use this deployment concurrently.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
parser = argparse.ArgumentParser()
parser.add_argument("cases", nargs="+", choices=["clean", "profile", "geometry-fp32", "no-primary-prepare",
    "fused", "calibration-fp32", "ggx-fp32", "geometry-ggx-fp32", "lazy-emissive-bsdf", "geometry-position-fp32", "geometry-factor-fp32"])
parser.add_argument("--warmup", type=int, default=6)
parser.add_argument("--frames", type=int, default=5)
parser.add_argument("--rounds", type=int, choices=range(1, 9), default=3)
parser.add_argument("--repurposing", action="store_true", help="Enable random anchors with equal RGB weights")
parser.add_argument("--compact-anchors", action=argparse.BooleanOptionalAction, default=True,
    help="Launch fresh paths by repurposing group (default on; --no-compact-anchors restores full-panel dispatch)")
parser.add_argument("--joint-builder", choices=["Indexed", "Analytic"], default="Analytic")
parser.add_argument("--joint-selection", choices=["RankedPool", "Weighted"], default="RankedPool")
parser.add_argument("--neighbors", choices=["JointSpatioAngular", "RandomScreenDisk"], default="JointSpatioAngular")
parser.add_argument("--camera-step", type=float, default=0., help="Horizontal world-space translation per frame")
parser.add_argument("--profile-rebuild", action="store_true", help="After the static capture, time one pool rebuild with warmed shaders")
parser.add_argument("--schedule", choices=["Auto", "Compact", "Fused", "Direct"], default="Direct")
parser.add_argument("--baseline-directory", type=Path, help="Reuse a saved matched profile's HDR instead of rerunning it")
args = parser.parse_args()
assert args.warmup >= 6 and args.frames >= 3
# Check the entire baseline deployment before allowing diagnostic substitutions.
# Restoring a shader with an older timestamp can bypass the build copy step.
for folder, prefix in (("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"),
                       ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")):
    for source in (ROOT / folder).glob("*.slang"):
        destination = DEPLOY / "shaders" / prefix / source.name
        assert destination.exists() and source.read_bytes() == destination.read_bytes(), source
out = ROOT / "build/lf-deep-profile" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out.mkdir(parents=True, exist_ok=False)
print("DEEP_PROFILE_DIRECTORY", out, flush=True)
(out / "runner.py").write_bytes(Path(__file__).read_bytes())
(out / "git-state.txt").write_text(subprocess.check_output(["git", "status", "--short", "--untracked-files=all"], cwd=ROOT, text=True))
relative_paths = ["ReSTIRPathTracing/LightField.slang", "ReSTIRPathTracing/LFGeometry.slang",
    "ReSTIRPathTracing/LFShift.slang", "ReSTIRPathTracing/Shift.slang", "Rendering/Materials/IsotropicGGX.slang"]
files = {Path(p).name: DEPLOY / "shaders" / p for p in relative_paths}
backups = {name: path.read_bytes() for name, path in files.items()}
for name, contents in backups.items():
    source = ROOT / ("Source/Falcor/Rendering/Materials" if name == "IsotropicGGX.slang" else "Source/Modules/ReSTIRPathTracing") / name
    assert source.read_bytes() == contents, source
    (out / (name + ".original")).write_bytes(contents)
template = (ROOT / "tests/light_field/render_benchmark.py").read_text()
template = template.replace("assert destination.exists() and sha(source) == sha(destination), source", "assert destination.exists(), source")
template = template.replace("assert sha(source) == sha(destination), source", "assert destination.exists(), source")
template = template.replace("m.profiler.enabled = True", 'profile_enabled = os.environ["LF_PROBE_PROFILE"] == "1"\nm.profiler.enabled = profile_enabled')
template = template.replace("m.profiler.start_capture(measured + 1)", "if profile_enabled: m.profiler.start_capture(measured + 1)")
template = template.replace("capture = m.profiler.end_capture()", 'capture = m.profiler.end_capture() if profile_enabled else {"frame_count": measured, "events": {}}')
template = template.replace('"profilerEnabled": True', '"profilerEnabled": os.environ["LF_PROBE_PROFILE"] == "1"')
template = template.replace('"diagnosticIdentityRetraces": False}', '"diagnosticIdentityRetraces": False, "probe": os.environ["LF_PROBE_CASE"]}')
report = []
baseline_rgb = None
if args.baseline_directory:
    baseline_path = next(args.baseline_directory.glob("native-raw.*.exr"))
    baseline_rgb = next(iter(OpenEXR.File(str(baseline_path)).channels().values())).pixels[..., :3].copy()
    (out / "baseline.json").write_text(json.dumps(dict(path=str(baseline_path.resolve()),
        sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest()), indent=2))
try:
    for case in args.cases:
        for name, contents in backups.items(): files[name].write_bytes(contents)
        if case == "geometry-fp32":
            files["LFGeometry.slang"].write_text(backups["LFGeometry.slang"].decode().replace("double", "float"))
        elif case == "geometry-ggx-fp32":
            for name in ["LFGeometry.slang", "IsotropicGGX.slang"]:
                files[name].write_text(backups[name].decode().replace("double", "float"))
        elif case in ["geometry-position-fp32", "geometry-factor-fp32"]:
            original = backups["LFGeometry.slang"].decode()
            start = original.index("float3 lfTrianglePosition") if case == "geometry-position-fp32" else original.index("double lfDot64")
            end = len(original) if case == "geometry-position-fp32" else original.index("// RT and compute")
            files["LFGeometry.slang"].write_text(original[:start] + original[start:end].replace("double", "float") + original[end:])
        elif case == "no-primary-prepare":
            original = backups["LFShift.slang"].decode()
            assert original.count("if (hit.isValid())") == 1
            files["LFShift.slang"].write_text(original.replace("if (hit.isValid())",
                "if (hit.isValid() && restirpt.kShiftMapping != uint(ReSTIRPT::ShiftMapping::Reconnection))"))
        elif case == "calibration-fp32":
            original = backups["LightField.slang"].decode()
            start = original.index("    float phase(")
            end = original.index("    uint2 tileDim()", start)
            replacement = '''    float phase(uint2 p, uint c)
    {
        precise float y = float(3 * p.y) * params.tanTilt;
        precise float sum = float(3 * p.x + c) + y;
        precise float numerator = sum - params.offset;
        precise float raw = numerator / params.lineCount;
        return raw - floor(raw);
    }
    float view(uint2 p, uint c)
    {
        precise float scaled = float(params.viewCount) * phase(p, c);
        precise float value = scaled - 0.5f * float(params.viewCount);
        return params.reverseViews != 0 ? -value : value;
    }
'''
            files["LightField.slang"].write_text(original[:start] + replacement + original[end:])
        elif case == "ggx-fp32":
            original = backups["IsotropicGGX.slang"].decode()
            assert "double a2" in original
            files["IsotropicGGX.slang"].write_text(original.replace("double", "float"))
        elif case == "lazy-emissive-bsdf":
            original = backups["Shift.slang"].decode()
            start = original.index("    const IMaterialInstance rcMI =")
            end = original.index("    initialLightSampleCount = restirpt.computeInitialLightSampleCount", start)
            body = original[start:end].replace("    float3 dstF2 =", "    dstF2 =").replace("    float dstPDF2BSDF =", "    dstPDF2BSDF =")
            replacement = "    float3 dstF2 = 1.f;\n    float dstPDF2BSDF = 1.f;\n    if (needSecondPart || ReSTIRPT::ShiftMapping(restirpt.kShiftMapping) == ReSTIRPT::ShiftMapping::Hybrid)\n    {\n" + body + "    }\n"
            files["Shift.slang"].write_text(original[:start] + replacement + original[end:])
        directory = out / case
        directory.mkdir()
        for name, path in files.items(): (directory / name).write_bytes(path.read_bytes())
        script = directory / "render.py"
        script.write_text(template)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
        env.update(LF_BENCH_OUTPUT=str(directory), LF_BENCH_WORKLOAD="legacy", LF_BENCH_STAGES=str(int(case != "clean")),
            LF_BENCH_CACHE="1", LF_BENCH_WARMUP=str(args.warmup), LF_BENCH_FRAMES=str(args.frames), LF_BENCH_DEVICE_TYPE="d3d12",
            LF_BENCH_SCHEDULE="Fused" if case == "fused" else args.schedule, LF_BENCH_REPURPOSING=str(int(args.repurposing)),
            LF_BENCH_JOINT_BUILDER=args.joint_builder, LF_BENCH_CAMERA_STEP=str(args.camera_step),
            LF_BENCH_JOINT_SELECTION=args.joint_selection,
            LF_BENCH_NEIGHBORS=args.neighbors,
            LF_BENCH_COMPACT_ANCHORS=str(int(args.compact_anchors)),
            LF_BENCH_ROUNDS=str(args.rounds),
            LF_BENCH_PROFILE_REBUILD=str(int(args.profile_rebuild and case == "profile")),
            LF_PROBE_PROFILE=str(int(case != "clean")), LF_PROBE_CASE=case)
        gpu = ["nvidia-smi", "--query-gpu=name,driver_version,temperature.gpu,clocks.current.graphics,clocks.current.memory,power.draw", "--format=csv"]
        (directory / "gpu-before.csv").write_bytes(subprocess.check_output(gpu))
        start = time.perf_counter()
        with (directory / "process.log").open("w") as log:
            try:
                process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12", "--script", str(script)],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=300)
                code = process.returncode
            except subprocess.TimeoutExpired:
                code = -1
        (directory / "process-result.json").write_text(json.dumps(dict(exitCode=code, processReaped=True, seconds=time.perf_counter()-start), indent=2))
        assert code == 0, directory / "process.log"
        (directory / "gpu-after.csv").write_bytes(subprocess.check_output(gpu))
        rows = json.loads((directory / "frame-times.json").read_text())
        times = [r["wallMilliseconds"] for r in rows if r["phase"] == "measured"]
        profiler = json.loads((directory / "profiler.json").read_text())
        events = {k: float(np.mean(v["records"])) for k, v in profiler["events"].items() if k.endswith("/gpu_time")}
        raw_path = next(directory.glob("native-raw.*.exr"))
        rgb = next(iter(OpenEXR.File(str(raw_path)).channels().values())).pixels[..., :3]
        assert rgb.shape == (2560, 1440, 3) and np.isfinite(rgb).all() and np.any(rgb > 0) and np.all(rgb >= 0)
        if case in ["clean", "profile"] and baseline_rgb is None: baseline_rgb = rgb.copy()
        error = None if baseline_rgb is None else np.abs(rgb - baseline_rgb)
        row = dict(case=case, diagnosticOnly=case not in ["clean", "profile"], wallMeanMs=float(np.mean(times)),
            wallMedianMs=float(np.median(times)), wallSamplesMs=times, gpuEvents=events,
            gpuTimingScope="steady-state aggregate; delayed samples are not assigned to individual seeds",
            statistics=json.loads((directory / "statistics.json").read_text()), rawHDR=raw_path.name,
            exactHDR=None if error is None else bool(np.all(error == 0)),
            maximumHDRDifference=None if error is None else float(error.max()),
            meanHDRDifference=None if error is None else float(error.mean()),
            processReaped=True)
        report.append(row)
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(case, json.dumps({"wallMs": row["wallMeanMs"], "exactHDR": row["exactHDR"],
            "stages": {k.split('/')[-2]: v for k,v in events.items() if "LF spatial angular reuse/" in k}}), flush=True)
finally:
    for name, contents in backups.items(): files[name].write_bytes(contents)
    restored = all(files[name].read_bytes() == data for name,data in backups.items())
    (out / "restoration.json").write_text(json.dumps(dict(restored=restored,
        sha256={name: hashlib.sha256(data).hexdigest() for name,data in backups.items()}), indent=2))
    assert restored

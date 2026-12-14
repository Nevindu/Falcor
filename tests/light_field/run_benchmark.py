"""Time one native Go Cornell workload and retain its raw capture and provenance."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import OpenEXR
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--warmup", type=int, default=4)
parser.add_argument("--frames", type=int, default=8)
parser.add_argument("--workload", choices=("original", "legacy"), default="original")
parser.add_argument("--profile-stages", action="store_true")
parser.add_argument("--repurposing", action="store_true", help="Enable random anchors with equal RGB weights")
parser.add_argument("--joint-builder", choices=("Indexed", "Analytic"), default="Analytic")
parser.add_argument("--camera-step", type=float, default=0.)
parser.add_argument("--uncached", action="store_true")
parser.add_argument("--schedule", choices=("Auto", "Compact", "Fused", "Direct"), default="Direct")
parser.add_argument("--device-type", choices=("vulkan", "d3d12"), default="vulkan")
parser.add_argument("--reference", type=Path, help="Existing run with identical settings for exact HDR/counter comparison")
args = parser.parse_args()
assert args.warmup >= 2 and args.frames >= 3
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
label = args.workload + ("-stages" if args.profile_stages else "") + ("-uncached" if args.uncached else "-cached") + "-" + args.schedule.lower()
label += "-" + args.device_type
if args.repurposing: label += "-repurposing"
out = ROOT / "build/lf-benchmarks" / (stamp + "-go-cornell-joint3-" + label)
out.mkdir(parents=True, exist_ok=False)
print("BENCHMARK_DIRECTORY", out, flush=True)
for name in ("run_benchmark.py", "render_benchmark.py"):
    (out / name).write_bytes((ROOT / "tests/light_field" / name).read_bytes())
git = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "status": subprocess.check_output(["git", "status", "--short", "--untracked-files=all"], cwd=ROOT, text=True)}
(out / "git-state.json").write_text(json.dumps(git, indent=2))
gpu_query = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,power.draw,temperature.gpu", "--format=csv"]
(out / "gpu-before.csv").write_bytes(subprocess.check_output(gpu_query))
env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
env.update(LF_BENCH_OUTPUT=str(out), LF_BENCH_WARMUP=str(args.warmup), LF_BENCH_FRAMES=str(args.frames))
env.update(LF_BENCH_WORKLOAD=args.workload, LF_BENCH_STAGES=str(int(args.profile_stages)), LF_BENCH_CACHE=str(int(not args.uncached)))
env["LF_BENCH_SCHEDULE"] = args.schedule
env["LF_BENCH_REPURPOSING"] = str(int(args.repurposing))
env["LF_BENCH_JOINT_BUILDER"] = args.joint_builder
env["LF_BENCH_CAMERA_STEP"] = str(args.camera_step)
env["LF_BENCH_DEVICE_TYPE"] = args.device_type
start = time.perf_counter()
with (out / "process.log").open("w") as log:
    try:
        completed = subprocess.run([str(ROOT / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"),
            "--headless", "--device-type", args.device_type, "--script", str(ROOT / "tests/light_field/render_benchmark.py")],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
        code = completed.returncode
    except subprocess.TimeoutExpired:
        code = -1
(out / "process-result.json").write_text(json.dumps({"exitCode": code, "processReaped": True,
    "totalProcessSeconds": time.perf_counter() - start}, indent=2))
assert code == 0, out / "process.log"
(out / "gpu-after.csv").write_bytes(subprocess.check_output(gpu_query))
rows = json.loads((out / "frame-times.json").read_text())
wall = np.array([r["wallMilliseconds"] for r in rows if r["phase"] == "measured"])
assert len(wall) == args.frames
def stats(values):
    values = np.array(values, dtype=np.float64)
    return {"meanMs": float(values.mean()), "medianMs": float(np.median(values)),
        "minMs": float(values.min()), "maxMs": float(values.max()),
        "stddevMs": float(values.std(ddof=1)), "fpsFromMean": float(1000 / values.mean())}
profiler = json.loads((out / "profiler.json").read_text())
assert profiler["frame_count"] == args.frames
events = {name: stats(lane["records"]) for name, lane in profiler["events"].items()
    if len(lane["records"]) == args.frames and np.mean(lane["records"]) > 0}
image_path = next(out.glob("native-raw.*PathTracer.color*.exr"))
rgb = next(iter(OpenEXR.File(str(image_path)).channels().values())).pixels[..., :3]
assert rgb.shape == (2560, 1440, 3) and np.isfinite(rgb).all() and np.any(rgb > 0) and np.all(rgb >= 0)
# A component-wise display conversion, with no channel mixing or denoising.
# The untouched linear HDR EXR remains the authoritative render output.
linear = rgb / (1.0 + rgb)
srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055)
Image.fromarray(np.uint8(np.clip(srgb * 255 + .5, 0, 255))).save(out / "native-preview.png")
summary = {"configuration": json.loads((out / "configuration.json").read_text()),
    "device": json.loads((out / "device.json").read_text()), "measuredFrames": args.frames,
    "synchronizedWallFrame": stats(wall), "profilerEvents": events,
    "statistics": json.loads((out / "statistics.json").read_text()),
    "rawHDR": {"file": image_path.name, "shape": list(rgb.shape), "finite": True, "nonnegative": True,
        "nonblank": True, "meanRGB": rgb.mean(axis=(0, 1), dtype=np.float64).tolist()},
    "processReaped": True}
if args.reference:
    previous = json.loads((args.reference / "summary.json").read_text())
    for key in ("options", "dimensions", "warmupFramesAfterInitial", "measuredFrames", "seedStart"):
        assert summary["configuration"][key] == previous["configuration"][key], key
    previous_rgb = next(iter(OpenEXR.File(str(args.reference / previous["rawHDR"]["file"])).channels().values())).pixels[..., :3]
    assert np.array_equal(rgb, previous_rgb), float(np.max(np.abs(rgb - previous_rgb)))
    for key, value in previous["statistics"].items():
        # Scheduling changes may alter dispatch counts without changing transport.
        if key.endswith("Bytes") or key == "queueCapacity" or "Dispatches" in key: continue
        assert summary["statistics"][key] == value, (key, value, summary["statistics"][key])
    summary["referenceComparison"] = {"directory": str(args.reference), "exactHDR": True, "exactTransportCounters": True}
assert summary["statistics"]["reuseScratchBytes"] <= 112 * 1024 * 1024
assert summary["statistics"]["queueBytes"] <= 32 * 1024 * 1024 + 4
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("BENCHMARK_PASS", json.dumps(summary["synchronizedWallFrame"]), flush=True)
print("GPU_EVENTS", json.dumps({k: v for k,v in events.items() if k.endswith("/gpu_time")}), flush=True)

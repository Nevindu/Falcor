"""Retain before/after HDR and counter equivalence at LF scheduling boundaries."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import re
import numpy as np
import OpenEXR

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--reference", type=Path)
parser.add_argument("--case", default="", help="Only cases matching this regular expression")
parser.add_argument("--schedule", choices=("Auto", "Compact", "Fused", "Direct"), default="Direct")
parser.add_argument("--validate-transport", action="store_true")
args = parser.parse_args()
out = root / "build/lf-validation" / ("scheduling-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
out.mkdir(exist_ok=False)
print("SCHEDULING_DIRECTORY", out, flush=True)
sources = list((root / "Source/Modules/ReSTIRPathTracing").glob("*"))
sources += [root / "build/windows-ninja-msvc/bin/Release/plugins/PathTracer.dll"]
hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.is_file()}
(out / "source-hashes.json").write_text(json.dumps(hashes, indent=2))
shutil.copyfile(root / "tests/light_field/render_validation.py", out / "render_validation.py")
cases = {
    "joint-Hybrid-tail": dict(WIDTH=321, HEIGHT=193, SHIFT="Hybrid", ROUNDS=3, REPURPOSE=0, TEMPORAL=0, NEIGHBORS="JointSpatioAngular"),
    "joint-Reconnection-tail": dict(WIDTH=321, HEIGHT=193, SHIFT="Reconnection", ROUNDS=3, REPURPOSE=0, TEMPORAL=0, NEIGHBORS="JointSpatioAngular"),
    "combined16-tail": dict(WIDTH=193, HEIGHT=129, ROUNDS=3, REPURPOSE=0, TEMPORAL=1, NEIGHBORS="CombinedSpatioAngular", SPATIAL_NEIGHBORS=8, ANGULAR_NEIGHBORS=8),
    "temporal-zero-neighbors-tail": dict(WIDTH=321, HEIGHT=273, FILTER="Point", REPURPOSE=0, TEMPORAL=1, NEIGHBORS="SpatialOnly", SPATIAL_NEIGHBORS=0, CAMERA_STEP=.00025),
    "quilt16-tail": dict(WIDTH=385, HEIGHT=198, REPRESENTATION="Quilt", ROUNDS=1, TEMPORAL=1, NEIGHBORS="CombinedSpatioAngular", SPATIAL_NEIGHBORS=8, ANGULAR_NEIGHBORS=8),
    "recursive-glass": dict(WIDTH=65, HEIGHT=33, SCENE="light_field/validation_glass.pyscene", ROUNDS=3, REPURPOSE=0, TEMPORAL=1, FRAMES=12, NEIGHBORS="CombinedSpatioAngular"),
    "unequal-repurpose": dict(WIDTH=65, HEIGHT=33, ROUNDS=3, REPURPOSE=1, ANCHOR_WEIGHTS="[1,3,7]", TEMPORAL=1, NEIGHBORS="JointSpatioAngular"),
}
report = []
for name, config in cases.items():
    if args.case and not re.search(args.case, name): continue
    directory = out / name
    directory.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    # This is an exact scheduling-equivalence test. Transport acceptance is a
    # separate suite; expanding its resolution exposed pre-existing grazing
    # failures retained in scheduling-20260927T024133Z before renderer changes.
    settings = dict(RESTIR=1, FILTER="Gaussian", VALIDATE_TRANSPORT=int(args.validate_transport), REUSE_SCHEDULE=args.schedule,
        ADVANCE_SEED=1, FRAMES=3, OUTPUT=str(directory))
    settings.update(config)
    env.update({"LF_" + k: str(v) for k, v in settings.items()})
    (directory / "configuration.json").write_text(json.dumps(settings, indent=2))
    with (directory / "process.log").open("w") as log:
        result = subprocess.run([str(root / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"), "--headless", "--device-type", "vulkan", "--script", str(root / "tests/light_field/render_validation.py")], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    assert result.returncode == 0, directory / "process.log"
    image_path = next(directory.glob("*PathTracer.color*.exr"))
    image = next(iter(OpenEXR.File(str(image_path)).channels().values())).pixels[..., :3]
    assert np.isfinite(image).all() and np.all(image >= 0) and np.any(image > 0), name
    final_stats = json.loads((directory / "statistics.json").read_text())
    assert final_stats["reuseScratchBytes"] <= 112 * 1024 * 1024, final_stats
    assert final_stats["queueBytes"] <= 32 * 1024 * 1024 + 4, final_stats
    row = dict(case=name, passed=True, processReaped=True)
    if args.reference:
        reference_path = next((args.reference / name).glob("*PathTracer.color*.exr"))
        reference = next(iter(OpenEXR.File(str(reference_path)).channels().values())).pixels[..., :3]
        assert np.array_equal(image, reference), (name, float(np.max(np.abs(image - reference))))
        current_frames = json.loads((directory / "frame-statistics.json").read_text())
        previous_frames = json.loads((args.reference / name / "frame-statistics.json").read_text())
        assert len(current_frames) == len(previous_frames)
        # Memory capacities and scheduling telemetry are intentionally different.
        for frame, (current_stats, previous_stats) in enumerate(zip(current_frames, previous_frames)):
            for key, value in previous_stats.items():
                if key.endswith("Bytes") or key == "queueCapacity" or "Dispatches" in key: continue
                assert current_stats[key] == value, (name, frame, key, value, current_stats[key])
        row.update(exactHDR=True, exactTransportCounters=True)
    report.append(row)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(name, "PASS", flush=True)
print("SCHEDULING_PASS", out, flush=True)

"""Focused EPI integration/selector comparison; small-image results are not native performance claims.

Requires numpy and OpenEXR in the invoking Python. All subprocesses are reaped;
each invocation requires a fresh output directory. Source/binary provenance is
captured by render_validation.py. No existing result directory is overwritten.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--width", type=int, default=128)
parser.add_argument("--height", type=int, default=64)
parser.add_argument("--runs", type=int, default=8)
parser.add_argument("--reference-spp", type=int, default=256)
parser.add_argument("--device-type", choices=["d3d12", "vulkan"], default="d3d12")
args = parser.parse_args()
assert args.width > 0 and args.height > 0 and args.runs >= 2 and args.reference_spp >= 2
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)

def render(name, settings):
    folder = out / name
    folder.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    config = dict(RESTIR=1, FILTER="Gaussian", REPURPOSE=0, NEIGHBORS="CombinedSpatioAngular",
                  SPATIAL_NEIGHBORS=2, ANGULAR_NEIGHBORS=4, SPATIAL_RADIUS=6, ANGULAR_RADIUS=4,
                  WIDTH=args.width, HEIGHT=args.height, ADVANCE_SEED=1, TEMPORAL=0,
                  FRAMES=6, RUNS=args.runs, MEASURE_FRAME_TIME=1, SEED=713)
    config.update(settings)
    env.update({"LF_" + k: str(v) for k, v in config.items()})
    env["LF_OUTPUT"] = str(folder)
    print("START", name, flush=True)
    with (folder / "process.log").open("w") as log:
        process = subprocess.run([str(ROOT / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"),
                                  "--headless", "--device-type", args.device_type,
                                  "--script", str(ROOT / "tests/light_field/render_validation.py")],
                                 cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
    (folder / "process-result.json").write_text(json.dumps(dict(exitCode=process.returncode, processReaped=True)))
    assert process.returncode == 0, folder / "process.log"
    return folder

def load(path):
    pixels = next(iter(OpenEXR.File(str(path)).channels().values())).pixels[..., :3].astype(np.float64)
    assert pixels.shape == (args.height, args.width, 3)
    assert np.isfinite(pixels).all() and np.all(pixels >= 0) and np.any(pixels > 0), path
    return pixels

# Matched measurement reference, independently seeded. Half/full captures would
# be needed for a reference-sensitivity study; this is a focused comparison only.
reference_dir = render("reference", dict(RESTIR=0, NEIGHBORS="None", RUNS=1, FRAMES=args.reference_spp,
                                       ACCUMULATE=1, SEED=20000000, MEASURE_FRAME_TIME=0))
reference = load(next(reference_dir.glob("*Accumulate.output*.exr")))
epi = dict(NEIGHBORS="JointSpatioAngular", JOINT_BUILDER="EPI", JOINT_SELECTION="Weighted",
           EPI_NEIGHBORS=6, SPATIAL_NEIGHBORS=0, ANGULAR_NEIGHBORS=0)
cases = [
    ("legacy-combined", {}),
    ("epi-uniform", dict(epi, EPI_SCORE="Uniform")),
    ("epi-gaussian", epi),
    ("joint-ranked", dict(NEIGHBORS="JointSpatioAngular")),
    ("joint-weighted", dict(NEIGHBORS="JointSpatioAngular", JOINT_SELECTION="Weighted")),
    ("ssat-race", dict(NEIGHBORS="JointSpatioAngular", JOINT_SELECTION="Weighted", JOINT_BUILDER="SSAT")),
    ("random-disk", dict(NEIGHBORS="RandomScreenDisk", SPATIAL_NEIGHBORS=6, ANGULAR_NEIGHBORS=0)),
]
report = dict(scope="One Cornell scene, independent raw frames per mode; equal maximum selected-source count, not equal enumeration or time",
              dimensions=[args.width, args.height], runs=args.runs, referenceSPP=args.reference_spp,
              referenceMean=float(reference.mean()), results=[], probes=[])
for name, settings in cases:
    folder = render(name, settings)
    images = [load(p) for p in sorted(folder.glob("*PathTracer.color*.exr"))]
    assert len(images) == args.runs
    rmses = [float(np.sqrt(np.mean((image - reference) ** 2))) for image in images]
    times = [entry["milliseconds"] for entry in json.loads((folder / "frame-times.json").read_text()) if entry["frame"] >= 3]
    stats = json.loads((folder / "statistics.json").read_text())
    assert stats["reuseCandidateSlots"] == 6
    if name.startswith("epi-"):
        assert stats["jointPoolBuilder"] == "EPI" and stats["neighborIndexBytes"] == 0
        assert stats["weightedSelectionBytes"] > 0 and stats["epiRowIndexBytes"] == 0
        assert stats["epiGuidance"] == "PrimaryHit" and stats["epiPrimaryGuideBytes"] > 0
    row = dict(mode=name, rmseMean=float(np.mean(rmses)), rmseSE=float(np.std(rmses, ddof=1) / np.sqrt(len(rmses))),
               mean=float(np.mean(images)), frameMedianMs=float(np.median(times)),
               epiIndexBytes=stats["epiRowIndexBytes"], freshPaths=stats["freshPaths"],
               forwardShifts=stats["reuseForwardShifts"], reverseShifts=stats["reuseReverseShifts"])
    report["results"].append(row)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("RESULT", json.dumps(row), flush=True)

for name, settings in [
    ("canonical-temporal-motion", dict(REPURPOSE=1, ANCHOR_WEIGHTS="[1,3,7]", TEMPORAL=1, CAMERA_STEP=.00025)),
    ("joint-compact", dict(REUSE_SCHEDULE="Compact", REPURPOSE=1)),
    ("joint-fused-uniform", dict(REUSE_SCHEDULE="Fused", EPI_SCORE="Uniform", REPURPOSE=1)),
    ("empty-joint-pool", dict(EPI_CUTOFF=.000001, REPURPOSE=1)),
    ("zero-joint-budget", dict(EPI_NEIGHBORS=0, SPATIAL_NEIGHBORS=8, ANGULAR_NEIGHBORS=8, REPURPOSE=1)),
    ("same-view-only", dict(EPI_VIEW_BUDGET=1, REPURPOSE=1)),
]:
    config = dict(epi, RUNS=1, FRAMES=4, VALIDATE_TRANSPORT=1)
    config.update(settings)
    folder = render(name, config)
    for p in folder.glob("*PathTracer.color*.exr"): load(p)
    stats = json.loads((folder / "statistics.json").read_text())
    assert stats["jointPoolBuilder"] == "EPI" and stats["neighborIndexBytes"] == 0
    assert stats["reuseCandidateSlots"] == config["EPI_NEIGHBORS"]
    if name in ("zero-joint-budget", "empty-joint-pool"):
        assert stats["reuseForwardShifts"] == 0 and stats["reuseReverseShifts"] == 0
    else:
        assert stats["reuseForwardShifts"] > 0
    if name == "zero-joint-budget": assert stats["epiRowIndexBytes"] == 0
    report["probes"].append(dict(name=name, passed=True, forwardShifts=stats["reuseForwardShifts"],
                                 reverseShifts=stats["reuseReverseShifts"], temporalDomains=stats["temporalDomains"]))
    (out / "report.json").write_text(json.dumps(report, indent=2))
print("EPI_VALIDATION_COMPLETE", out, flush=True)

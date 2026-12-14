"""Compare EPI arithmetic/shared implementation with its indexed/per-round oracles.

Raw HDR and selected IDs must match exactly for a fixed guidance policy. This
also exercises captured primary geometry, ownership, round banks and schedules.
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
parser.add_argument("--device-type", choices=["d3d12", "vulkan"], default="d3d12")
parser.add_argument("--suite", choices=["all", "core", "extended"], default="all")
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
report = dict(device=args.device_type, suite=args.suite, dimensions=[97, 53], cases=[], comparisons=[])

def render(name, **overrides):
    folder = out / name
    folder.mkdir()
    settings = dict(RESTIR=1, FILTER="Gaussian", REPURPOSE=0, NEIGHBORS="JointSpatioAngular",
                    JOINT_BUILDER="EPI", JOINT_SELECTION="Weighted", EPI_NEIGHBORS=6,
                    ANGULAR_RADIUS=4, WIDTH=97, HEIGHT=53, ADVANCE_SEED=1, TEMPORAL=0,
                    FRAMES=3, RUNS=2, SEED=713, ROUNDS=3, NEIGHBOR_DIAGNOSTIC_SAMPLES=20000,
                    VALIDATE_TRANSPORT=1, SHIFT="Reconnection")
    settings.update(overrides)
    if settings["REPURPOSE"]:
        settings["NEIGHBOR_DIAGNOSTIC_SAMPLES"] = 0  # Existing ID capture requires singleton ownership.
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    env.update({"LF_" + k: str(v) for k, v in settings.items()})
    env["LF_OUTPUT"] = str(folder)
    print("START", name, flush=True)
    with (folder / "process.log").open("w") as log:
        process = subprocess.run([str(ROOT / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"),
                                  "--headless", "--device-type", args.device_type, "--script",
                                  str(ROOT / "tests/light_field/render_validation.py")],
                                 cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    assert process.returncode == 0, folder / "process.log"
    assert "LF_VALIDATION_RENDER_COMPLETE" in (folder / "process.log").read_text(), folder
    stats = json.loads((folder / "statistics.json").read_text())
    ids = None
    if settings["NEIGHBOR_DIAGNOSTIC_SAMPLES"]:
        meta = json.loads((folder / "neighbors.json").read_text())
        ids = np.fromfile(folder / "neighbors.u32", dtype="<u4").reshape(meta["rounds"], meta["sampleCount"], meta["slots"])
    images = [next(iter(OpenEXR.File(str(p)).channels().values())).pixels.copy()
              for p in sorted(folder.glob("*PathTracer.color*.exr"))]
    assert len(images) == settings["RUNS"] and all(np.isfinite(a).all() for a in images)
    assert stats["epiRowIndexBytes"] == 0 if settings.get("EPI_LOOKUP", "Arithmetic") == "Arithmetic" else stats["epiRowIndexBytes"] > 0
    if stats["epiGuidance"] == "PrimaryHit":
        guide = np.fromfile(folder / "neighbors.u32.epi-guide.f32", dtype="<f4").reshape(-1, 4)
        assert len(guide) == meta["sampleCount"] and np.isfinite(guide).all()
        assert stats["epiPrimaryGuideBytes"] == stats["targets"] * 16
        assert stats["jointCacheBuildsThisFrame"] == 0
        assert np.ptp(guide[:, 3]) > 0, "Primary guide depths were not captured"
    else:
        assert stats["epiPrimaryGuideBytes"] == 0
    assert bool(stats["weightedSelectionBytes"]) == bool(settings.get("EPI_SHARED", 1))
    if ids is not None and meta["rounds"] > 1 and settings.get("EPI_CUTOFF", 0) == 0:
        assert np.any(ids[0] != ids[1]), "Rounds reused the same selected list"
    row = dict(name=name, passed=True, statistics=stats)
    report["cases"].append(row)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("PASS", name, flush=True)
    return images, ids

def equal(name, left, right):
    assert len(left[0]) == len(right[0])
    assert all(np.array_equal(a, b) for a, b in zip(left[0], right[0])), (name, "HDR mismatch")
    ids_equal = None
    if left[1] is not None or right[1] is not None:
        assert np.array_equal(left[1], right[1]), (name, "selection mismatch")
        ids_equal = True
    report["comparisons"].append(dict(name=name, hdrBitwiseEqual=True, selectionsBitwiseEqual=ids_equal))
    (out / "report.json").write_text(json.dumps(report, indent=2))

if args.suite != "extended":
    primary = render("primary-arithmetic-shared")
    equal("arithmetic vs indexed primary", primary, render("primary-indexed-shared", EPI_LOOKUP="Indexed"))
    equal("shared vs per-round primary", primary, render("primary-arithmetic-per-round", EPI_SHARED=0))
    for schedule in ("Compact", "Fused"):
        equal("Direct vs " + schedule, primary, render("primary-" + schedule, REUSE_SCHEDULE=schedule))
    nominal = render("nominal-arithmetic-shared", EPI_GUIDANCE="Nominal")
    equal("nominal oracles", nominal, render("nominal-indexed-per-round", EPI_GUIDANCE="Nominal", EPI_LOOKUP="Indexed", EPI_SHARED=0))
if args.suite != "core":
    repurposed = render("repurposed-arithmetic-shared", REPURPOSE=1)
    equal("repurposed oracles", repurposed, render("repurposed-indexed-per-round", REPURPOSE=1, EPI_LOOKUP="Indexed", EPI_SHARED=0))
    for rounds in (1, 8):
        shared = render(f"primary-{rounds}-round-shared", ROUNDS=rounds, RUNS=1)
        equal(f"{rounds} round oracles", shared, render(f"primary-{rounds}-round-oracle", ROUNDS=rounds, RUNS=1, EPI_LOOKUP="Indexed", EPI_SHARED=0))
    render("primary-two-trees-motion", SPP=2, CAMERA_STEP=.001, TEMPORAL=1)
    empty = render("primary-empty", EPI_CUTOFF=.000001)
    assert np.all(empty[1] == 0xffffffff)
report["complete"] = True
(out / "report.json").write_text(json.dumps(report, indent=2))
print("EPI_ARITHMETIC_VALIDATION_COMPLETE", out, flush=True)

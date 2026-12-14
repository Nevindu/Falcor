"""EPI round scheduling regression checks; requires numpy and OpenEXR.

Runs serial headless renders in a fresh directory. This checks execution and
schedule equivalence, not image quality or estimator unbiasedness.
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
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
report = dict(device=args.device_type, dimensions=[96, 48], cases=[], checks={})


def save():
    (out / "report.json").write_text(json.dumps(report, indent=2))


def render(name, **settings):
    folder = out / name
    folder.mkdir()
    config = dict(RESTIR=1, FILTER="Gaussian", WIDTH=96, HEIGHT=48, FRAMES=3, RUNS=1,
                  ADVANCE_SEED=1, SEED=713, TEMPORAL=0, REPURPOSE=1, ANCHOR_WEIGHTS="[1,3,7]",
                  NEIGHBORS="JointSpatioAngular", JOINT_BUILDER="EPI", JOINT_SELECTION="Weighted",
                  EPI_NEIGHBORS=6, SPATIAL_NEIGHBORS=0, ANGULAR_NEIGHBORS=0, ANGULAR_RADIUS=4,
                  ROUNDS=3, REUSE_SCHEDULE="Direct", VALIDATE_TRANSPORT=1)
    config.update(settings)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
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
    images = list(folder.glob("*PathTracer.color*.exr"))
    assert len(images) == 1
    pixels = next(iter(OpenEXR.File(str(images[0])).channels().values())).pixels[..., :3].astype(np.float64)
    assert pixels.shape == (48, 96, 3)
    assert np.isfinite(pixels).all() and np.all(pixels >= 0) and np.any(pixels > 0)
    frames = json.loads((folder / "frame-statistics.json").read_text())
    for stats in frames:
        assert stats["reuseCandidateSlots"] == config["EPI_NEIGHBORS"]
        assert stats["jointPoolBuilder"] == "EPI" and stats["neighborIndexBytes"] == 0
        assert stats["epiRowIndexBytes"] == 0
        assert stats["weightedSelectionBytes"] == stats["targets"] * config["ROUNDS"] * config["EPI_NEIGHBORS"] * 4
        assert stats["freshPaths"] == stats["groups"]  # No extra fresh tracing per round.
        assert stats["reuseBatchTargets"] == stats["targets"]  # Single-batch fixture.
        assert stats["reuseDispatchesThisFrame"] == (1 + 3 * config["ROUNDS"] if config["EPI_NEIGHBORS"] else 0)
        # render_validation.py also asserts every transport validation counter.
        if config["EPI_NEIGHBORS"] == 0 or "EPI_CUTOFF" in settings:
            assert stats["reuseForwardShifts"] == 0 and stats["reuseReverseShifts"] == 0
        else:
            assert stats["reuseForwardShifts"] > 0 and stats["reuseReverseShifts"] > 0
    if config["TEMPORAL"]:
        assert frames[0]["temporalDomains"] == 0 and frames[-1]["temporalDomains"] > 0
    report["cases"].append(dict(name=name, passed=True, rounds=config["ROUNDS"],
                                dispatches=frames[-1]["reuseDispatchesThisFrame"],
                                forwardShifts=frames[-1]["reuseForwardShifts"],
                                reverseShifts=frames[-1]["reuseReverseShifts"]))
    save()
    return folder, pixels


def selections(folder):
    meta = json.loads((folder / "neighbors.json").read_text())
    ids = np.fromfile(folder / "neighbors.u32", dtype="<u4").reshape(meta["rounds"], meta["sampleCount"], meta["slots"])
    valid = ids != meta["invalidId"]
    assert np.any(valid) and np.all(ids[valid] < meta["targetCount"])
    targets = np.arange(meta["sampleCount"]) * meta["sampleStride"]
    assert np.all((ids != targets[None, :, None]) | ~valid)
    for row in ids.reshape(-1, meta["slots"]):
        used = row[row != meta["invalidId"]]
        assert len(used) == len(np.unique(used))
    return ids


one, one_image = render("singleton-one-round", REPURPOSE=0, ROUNDS=1, NEIGHBOR_DIAGNOSTIC_SAMPLES=128)
three, three_image = render("singleton-three-rounds", REPURPOSE=0, NEIGHBOR_DIAGNOSTIC_SAMPLES=128)
a, b = selections(one), selections(three)
assert a.shape[0] == 1 and b.shape[0] == 3
assert np.array_equal(a[0], b[0]), "Round-one selections changed with the configured round count"
changes = [int(np.count_nonzero(np.any(b[r] != b[r - 1], axis=1))) for r in (1, 2)]
assert min(changes) > 0, "Later rounds reused the same selector keys"
assert not np.array_equal(one_image, three_image), "Additional rounds did not affect the output"
report["checks"].update(roundOneSelectionsUnchanged=True, changedTargetsBetweenRounds=changes,
                       laterRoundsAffectOutput=True)
save()

_, direct = render("grouped-direct-three-rounds")
for schedule in ("Compact", "Fused"):
    _, pixels = render("grouped-" + schedule.lower() + "-three-rounds", REUSE_SCHEDULE=schedule)
    relative_error = float(np.linalg.norm(pixels - direct) / max(np.linalg.norm(direct), 1e-12))
    assert relative_error < 1e-5, (schedule, relative_error)
    report["checks"][schedule.lower() + "RelativeErrorVsDirect"] = relative_error
    save()

render("grouped-temporal-motion-three-rounds", TEMPORAL=1, CAMERA_STEP=.00025)
_, empty = render("empty-pool-three-rounds", EPI_CUTOFF=.000001)
_, zero = render("zero-budget-three-rounds", EPI_NEIGHBORS=0, SPATIAL_NEIGHBORS=8, ANGULAR_NEIGHBORS=8)
assert np.array_equal(empty, zero), "Empty rounds should preserve the central estimate"
report["checks"]["emptyRoundsPreserveCentral"] = True
report["complete"] = True
save()
print("EPI_ROUND_VALIDATION_COMPLETE", out, flush=True)

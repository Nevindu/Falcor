"""Focused D3D12 probes for LF initial-tree RIS and independent reuse rounds.

Default: small Cornell transport/count probes. --native adds one 1440x2560
32-tree, three-round render; this is a correctness smoke test, not a benchmark.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path)
parser.add_argument("--case", default="")
parser.add_argument("--native", action="store_true")
args = parser.parse_args()
out = (args.output or ROOT / "build/lf-initial-trees" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")).resolve()
out.mkdir(parents=True, exist_ok=False)
print("OUTPUT", out, flush=True)
common = dict(RESTIR=1, SPP=32, REPURPOSE=0, FILTER="Gaussian", SHIFT="Hybrid",
    FRAMES=3, ADVANCE_SEED=1, VALIDATE_TRANSPORT=1, ROUNDS=3,
    NEIGHBORS="JointSpatioAngular", JOINT_BUILDER="SSAT", JOINT_SELECTION="Weighted",
    SSAT_SAMPLER="PrunedRace", TEMPORAL=0, WIDTH=64, HEIGHT=32)
cases = [
    ("one-tree-three-rounds", dict(SPP=1)),
    ("32-trees-generation", dict(NEIGHBORS="None", JOINT_BUILDER="Analytic", JOINT_SELECTION="RankedPool", SSAT_SAMPLER="Race", ROUNDS=1)),
    ("32-trees-three-rounds", {}),
    ("32-trees-point-reconnection", dict(FILTER="Point", SHIFT="Reconnection")),
    ("32-trees-repurpose", dict(REPURPOSE=1, JOINT_BUILDER="Analytic", JOINT_SELECTION="RankedPool", SSAT_SAMPLER="Race")),
    ("32-trees-temporal", dict(TEMPORAL=1)),
    ("32-trees-environment", dict(SCENE="light_field/validation_transport.pyscene")),
    ("32-trees-emitter", dict(SCENE="light_field/validation_transport.pyscene", SCENE_KIND="emitter")),
]
if args.native:
    cases.append(("32-trees-native-three-rounds", dict(WIDTH=1440, HEIGHT=2560, FRAMES=2, VALIDATE_TRANSPORT=0)))
report = []
for name, overrides in cases:
    if args.case and not re.search(args.case, name):
        continue
    config = dict(common, **overrides)
    directory = out / name
    directory.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    env.update({"LF_" + k: str(v) for k, v in config.items()})
    env["LF_OUTPUT"] = str(directory)
    with (directory / "process.log").open("w") as log:
        try:
            process = subprocess.run([str(EXE), "--headless", "--device-type", "d3d12", "--script",
                str(ROOT / "tests/light_field/render_validation.py")], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, timeout=600)
            code = process.returncode
        except subprocess.TimeoutExpired:
            code = -1
    row = dict(case=name, configuration=config, exitCode=code, processReaped=True, passed=False)
    report.append(row)
    if code == 0:
        effective = json.loads((directory / "effective-properties.json").read_text())
        stats = json.loads((directory / "frame-statistics.json").read_text())
        image = next(iter(OpenEXR.File(str(next(directory.glob("*PathTracer.color*.exr")))).channels().values())).pixels[..., :3]
        valid_image = image.shape == (config["HEIGHT"], config["WIDTH"], 3) and np.isfinite(image).all() and (image >= 0).all() and (image > 0).any()
        row.update(statistics=stats, finiteNonblankHDR=bool(valid_image), meanRGB=image.mean(axis=(0, 1)).tolist(),
            effectiveSamplesPerPixel=effective["samplesPerPixel"])
        row["passed"] = bool(valid_image and effective["samplesPerPixel"] == config["SPP"] and
            all(s["freshPaths"] == s["groups"] * config["SPP"] for s in stats))
        if config["TEMPORAL"]:
            row["passed"] &= stats[0]["temporalDomains"] == 0 and stats[-1]["temporalDomains"] > 0
        if config.get("SCENE_KIND") == "emitter":
            row["passed"] &= bool((image[..., [0, 2]] == 0).all())
            row["unitEmitterMaxError"] = float(np.max(np.abs(image[..., 1] - 1.)))
            row["passed"] &= row["unitEmitterMaxError"] <= 1e-5 + 1e-3
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(name, "PASS" if row["passed"] else "FAIL", flush=True)
    if not row["passed"]:
        raise RuntimeError(f"Probe failed: {directory / 'process.log'}")
assert report, "No cases matched"
by_name = {r["case"]: r for r in report}
if "one-tree-three-rounds" in by_name and "32-trees-three-rounds" in by_name:
    a = by_name["one-tree-three-rounds"]["statistics"][-1]
    b = by_name["32-trees-three-rounds"]["statistics"][-1]
    invariants = {k: a[k] == b[k] for k in ("reservoirBankBytes", "reuseScratchBytes", "queueBytes", "reuseDispatchesThisFrame")}
    invariants["freshTreeCountRatio32"] = b["freshPaths"] == 32 * a["freshPaths"]
    (out / "count-and-storage-checks.json").write_text(json.dumps(invariants, indent=2) + "\n")
    assert all(invariants.values()), invariants

"""Focused interlaced weighted-selection integration and finite-reference check."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import OpenEXR

root = Path(__file__).resolve().parents[2]
out = root / "build/lf-weighted-validation" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out.mkdir(parents=True)
print(out, flush=True)
report = []
def run(name, overrides):
    directory = out / name
    directory.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    env.update(LF_OUTPUT=str(directory), LF_RESTIR="1", LF_REPURPOSE="0", LF_FILTER="Gaussian",
        LF_NEIGHBORS="JointSpatioAngular", LF_ROUNDS="3", LF_REUSE_SCHEDULE="Direct", LF_SHIFT="Reconnection",
        LF_TEMPORAL="0", LF_ADVANCE_SEED="1", LF_WIDTH="65", LF_HEIGHT="33", LF_FRAMES="3",
        LF_JOINT_SELECTION="Weighted", LF_VALIDATE_TRANSPORT="0")
    env.update(overrides)
    with (directory / "process.log").open("w") as log:
        process = subprocess.run([str(root / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"), "--headless",
            "--device-type", "d3d12", "--script", str(root / "tests/light_field/render_validation.py")],
            cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=360)
    assert process.returncode == 0, directory / "process.log"
    rows = []
    for path in sorted(directory.glob("*Accumulate.output*.exr" if env.get("LF_ACCUMULATE") == "1" else "*PathTracer.color*.exr")):
        rgb = next(iter(OpenEXR.File(str(path)).channels().values())).pixels[..., :3].astype(np.float64)
        assert rgb.shape == (33,65,3) and np.isfinite(rgb).all() and np.any(rgb > 0) and np.all(rgb >= 0), path
        rows.append(rgb)
    assert rows
    report.append(dict(case=name, passed=True, processReaped=True, images=len(rows)))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(name, "PASS", flush=True)
    return np.array(rows)

for shift in ["Reconnection", "Hybrid"]:
    run("transport-" + shift, dict(LF_SHIFT=shift, LF_TEMPORAL="1", LF_CAMERA_STEP="0.00025", LF_VALIDATE_TRANSPORT="1"))

quality = {}
for index, mode in enumerate(["PT", "RankedPool", "Weighted"]):
    settings = dict(LF_ACCUMULATE="1", LF_RUNS="4", LF_FRAMES="128", LF_SEED=str(713 + index * 1000003))
    if mode == "PT": settings.update(LF_RESTIR="0", LF_NEIGHBORS="None", LF_JOINT_SELECTION="RankedPool")
    else: settings["LF_JOINT_SELECTION"] = mode
    quality[mode] = run("quality-" + mode, settings)

reference = quality["PT"]
result = {}
for mode in ["RankedPool", "Weighted"]:
    values = quality[mode]
    # Independent runs, including uncertainty in the finite PT reference.
    means = values.mean(axis=(1,2)); refmeans = reference.mean(axis=(1,2))
    delta = means.mean(axis=0) - refmeans.mean(axis=0)
    se = np.sqrt(means.var(axis=0,ddof=1)/len(means) + refmeans.var(axis=0,ddof=1)/len(refmeans))
    result[mode] = dict(meanRGB=means.mean(axis=0).tolist(), referenceMeanRGB=refmeans.mean(axis=0).tolist(),
        meanDifferenceRGB=delta.tolist(), combinedStandardErrorRGB=se.tolist(),
        withinThreeSE=bool(np.all(np.abs(delta) <= 3*se)),
        noisyReferenceMSE=float(np.mean((values - reference.mean(axis=0))**2)),
        runVariance=float(values.var(axis=0,ddof=1).mean()))
(out / "quality.json").write_text(json.dumps(dict(results=result, runs=4, framesPerRun=128,
    qualification="Focused finite-reference comparison, not a full convergence or universal image-quality acceptance campaign."), indent=2))
assert all(row["withinThreeSE"] for row in result.values()), result
print(json.dumps(result), flush=True)

"""Native A/B for experimental SSAT angular enumeration cutoff 2 versus 6.

Temporarily deploys cutoff 2, captures eight one-tree PrunedRace seeds, runs
three fresh timing processes, restores cutoff 6 in a finally block, and runs
one post-restore timing control. All results are written on D:.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import numpy as np

from gris_1_tree_equal_time import PrimaryScorer, read_rgb


ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
SOURCE = ROOT / "Source/Modules/ReSTIRPathTracing/LFSSAT.slang"
SHADER = DEPLOY / "shaders/ReSTIRPathTracing/LFSSAT.slang"
WORKER = ROOT / "tests/light_field/render_selection_quality.py"
BUILD = ROOT / "build/run-gris-pt-build.bat"
BASE = Path(r"D:\Falcor9-Benchmarks\gris_1tree_equal_time\20260930T233002Z")
SIX_PROFILE = Path(r"D:\Falcor9-Benchmarks\pruned_race_preselection\20261001T001534Z\row_mask\report.json")
SEEDS = [100000 + 104729 * i for i in range(8)]
OLD = b"float2 support = saturate(float2(phase - 6.f / views, phase + 6.f / views));"
NEW = b"float2 support = saturate(float2(phase - 2.f / views, phase + 2.f / views));"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def build(out: Path, name: str) -> None:
    SOURCE.touch()
    with (out / f"build-{name}.log").open("w") as log:
        p = subprocess.run([str(BUILD)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    if p.returncode or sha(SOURCE) != sha(SHADER):
        raise RuntimeError(f"Build/deployment failed: {out / f'build-{name}.log'}")


def run(out: Path, name: str, seeds: list[int]):
    directory = out / name
    directory.mkdir()
    base = json.loads((BASE / "quality/reuse/settings.json").read_text())
    cfg = dict(base, mode="Weighted", rounds=3, referenceSPP=0, seeds=seeds,
               initialTrees=1, qualityProfile=True, timingPhases=["static"],
               captureTimingPhases=[], unprofiledTiming=True,
               timingWarmup=24, timingFrames=16)
    settings = directory / "settings.json"
    write(settings, cfg)
    env = dict(os.environ, LF_QUALITY_OUTPUT=str(directory), LF_QUALITY_SETTINGS=str(settings))
    with (directory / "process.log").open("w") as log:
        p = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type",
                            "d3d12", "--script", str(WORKER)], cwd=ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT, timeout=900)
    if p.returncode or not json.loads((directory / "completion.json").read_text())["complete"]:
        raise RuntimeError(f"Native render failed: {directory / 'process.log'}")
    wall = json.loads((directory / "unprofiled-timings.json").read_text())["wallSamplesMs"]
    events = json.loads((directory / "timings.json").read_text())["static"]["profiler"]["events"]
    selection = [v for k, v in events.items() if k.endswith("LF weighted neighbor preselection/gpu_time")]
    if len(wall) != 16 or len(selection) != 1:
        raise AssertionError("Incomplete native timings")
    return dict(name=name, seeds=seeds, medianWallMs=statistics.median(wall),
                wallSamplesMs=wall, preselectionGpuMs=statistics.mean(selection[0]["records"]))


def main() -> None:
    original = SOURCE.read_bytes()
    if original.count(OLD) != 1 or original.count(NEW) or sha(SOURCE) != sha(SHADER):
        raise RuntimeError("Expected deployed six-view PrunedRace source")
    out = Path(r"D:\Falcor9-Benchmarks\ssat_u_prune_2_experiment") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    shutil.copy2(SOURCE, out / "LFSSAT-six.slang")
    shutil.copy2(ROOT / "Source/Modules/ReSTIRPathTracing/LFNeighbors.slang", out / "LFNeighbors.slang")
    shutil.copy2(WORKER, out / "render_selection_quality.py")
    shutil.copy2(Path(__file__), out / "experiment_ssat_view_pruning.py")
    baseline = json.loads((BASE / "results.json").read_text())
    six = json.loads(SIX_PROFILE.read_text())
    scorer = PrimaryScorer(read_rgb(BASE / "reference-4096spp.exr"), baseline["metricSchema"])
    report = dict(schema="falcor9-ssat-u-prune-experiment-v1", status="running",
                  baselineSixProfile=str(SIX_PROFILE), baselineSixMedianMs=six["medianOfProcessMediansMs"],
                  originalSourceSha256=sha(SOURCE), reference=str(BASE / "reference-4096spp.exr"),
                  seeds=SEEDS, variant="support |delta U| <= 2 instead of <= 6; approximate geometry-only neighbor selection",
                  records=[])
    write(out / "report.json", report)
    success = False
    try:
        SOURCE.write_bytes(original.replace(OLD, NEW))
        build(out, "two")
        shutil.copy2(SOURCE, out / "LFSSAT-two.slang")
        report["variantSourceSha256"] = sha(SOURCE)
        for repeat in range(3):
            row = run(out, f"two-repeat-{repeat}", SEEDS if repeat == 0 else SEEDS[:1])
            report["records"].append(row)
            write(out / "report.json", report)
            print("TWO_TIMING", repeat, row["medianWallMs"], row["preselectionGpuMs"], flush=True)
        report["twoMedianOfProcessMediansMs"] = statistics.median(x["medianWallMs"] for x in report["records"])
        report["twoPreselectionGpuMeanMs"] = statistics.mean(x["preselectionGpuMs"] for x in report["records"])
        rows = []
        for index, seed in enumerate(SEEDS):
            name = f"sample-{index:02d}.PathTracer.color.0.exr"
            image = read_rgb(out / "two-repeat-0" / name)
            prior = read_rgb(BASE / "quality/reuse" / name)
            difference = np.abs(image.astype(np.float64) - prior.astype(np.float64))
            rows.append(dict(seed=seed, **scorer(image), changedComponents=int(np.count_nonzero(image != prior)),
                             maxAbsChange=float(difference.max())))
        report["perSeed"] = rows
        keys = ("mape_subpixel", "rmse_subpixel", "relrmse_subpixel")
        report["meanMetrics"] = {key: statistics.mean(row[key] for row in rows) for key in keys}
        report["baselineMeanMetrics"] = {key: baseline["rows"]["reuse"]["metrics"][key]["mean"] for key in keys}
        report["changedComponentsTotal"] = sum(row["changedComponents"] for row in rows)
        report["maxAbsChange"] = max(row["maxAbsChange"] for row in rows)
        write(out / "report.json", report)
        success = True
    finally:
        SOURCE.write_bytes(original)
        build(out, "restore-six")
        report["restoredSourceSha256"] = sha(SOURCE)
        report["restoredDeployedSha256"] = sha(SHADER)
        report["restored"] = SOURCE.read_bytes() == original and sha(SOURCE) == sha(SHADER)
        write(out / "report.json", report)
    if success:
        control = run(out, "six-post-control", SEEDS[:1])
        image = read_rgb(out / "six-post-control" / "sample-00.PathTracer.color.0.exr")
        report["postControlExactHDR"] = bool(np.array_equal(image, read_rgb(BASE / "quality/reuse/sample-00.PathTracer.color.0.exr")))
        report["postControl"] = control
        report["status"] = "complete" if report["restored"] and report["postControlExactHDR"] else "invalid"
        write(out / "report.json", report)
    print("OUTPUT", out, flush=True)


if __name__ == "__main__":
    main()

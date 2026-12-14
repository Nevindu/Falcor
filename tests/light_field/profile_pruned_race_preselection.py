"""Profile the native three-round PrunedRace kernel and verify saved HDR.

Run after deploying a candidate shader. Each repetition is a fresh Mogwai
process. The first captures all eight established seeds; later repetitions
capture one seed. Timing uses the worker's unprofiled and stage-profiled runs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np
import OpenEXR


ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
SOURCE = ROOT / "Source/Modules/ReSTIRPathTracing/LFNeighbors.slang"
SHADER = DEPLOY / "shaders/ReSTIRPathTracing/LFNeighbors.slang"
WORKER = ROOT / "tests/light_field/render_selection_quality.py"
BASE = Path(r"D:\Falcor9-Benchmarks\gris_1tree_equal_time\20260930T233002Z")
BASE_SETTINGS = BASE / "quality/reuse/settings.json"
BASE_IMAGES = BASE / "quality/reuse"
SEEDS = [100000 + 104729 * i for i in range(8)]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rgb(path: Path) -> np.ndarray:
    with OpenEXR.File(str(path)) as exr:
        return next(iter(exr.channels().values())).pixels[..., :3].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", help="Name of the deployed kernel variant")
    parser.add_argument("--output", type=Path, default=Path(r"D:\Falcor9-Benchmarks\pruned_race_preselection"))
    args = parser.parse_args()
    if digest(SOURCE) != digest(SHADER):
        raise RuntimeError("Deployed LFNeighbors.slang differs from source")
    out = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") / args.variant
    out.mkdir(parents=True)
    shutil.copy2(SOURCE, out / "LFNeighbors.slang")
    shutil.copy2(WORKER, out / "render_selection_quality.py")
    shutil.copy2(Path(__file__), out / "profile_pruned_race_preselection.py")
    base = json.loads(BASE_SETTINGS.read_text())
    records = []
    for repeat in range(3):
        directory = out / f"repeat-{repeat}"
        directory.mkdir()
        settings = dict(base, mode="Weighted", rounds=3, referenceSPP=0,
                        seeds=SEEDS if repeat == 0 else SEEDS[:1],
                        initialTrees=1, qualityProfile=True, timingPhases=["static"],
                        captureTimingPhases=[], unprofiledTiming=True,
                        timingWarmup=24, timingFrames=16)
        path = directory / "settings.json"
        path.write_text(json.dumps(settings, indent=2))
        env = dict(os.environ, LF_QUALITY_OUTPUT=str(directory), LF_QUALITY_SETTINGS=str(path))
        with (directory / "process.log").open("w") as log:
            process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless",
                                      "--device-type", "d3d12", "--script", str(WORKER)],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900)
        if process.returncode or not json.loads((directory / "completion.json").read_text())["complete"]:
            raise RuntimeError(f"Native render failed: {directory / 'process.log'}")
        for index in range(len(settings["seeds"])):
            name = f"sample-{index:02d}.PathTracer.color.0.exr"
            actual = rgb(directory / name)
            expected = rgb(BASE_IMAGES / name)
            if not np.array_equal(actual, expected):
                delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
                raise AssertionError(f"HDR changed for seed {settings['seeds'][index]}: max={delta.max()}")
        wall = json.loads((directory / "unprofiled-timings.json").read_text())["wallSamplesMs"]
        profile = json.loads((directory / "timings.json").read_text())["static"]
        events = profile["profiler"]["events"]
        selection = [value for key, value in events.items()
                     if key.endswith("LF weighted neighbor preselection/gpu_time")]
        if len(selection) != 1:
            raise RuntimeError("Missing unique GPU preselection event")
        record = dict(repeat=repeat, medianWallMs=statistics.median(wall), wallSamplesMs=wall,
                      preselectionGpuMs=statistics.mean(selection[0]["records"]),
                      profileWallMs=statistics.mean(profile["wallSamplesMs"]),
                      hdrEqualSeeds=settings["seeds"])
        records.append(record)
        (out / "report.json").write_text(json.dumps(dict(
            variant=args.variant, sourceSha256=digest(SOURCE), baseline=str(BASE),
            records=records, medianOfProcessMediansMs=statistics.median(
                r["medianWallMs"] for r in records)), indent=2))
        print("PROFILE_COMPLETE", repeat, record["medianWallMs"],
              record["preselectionGpuMs"], flush=True)
    print("OUTPUT", out, flush=True)


if __name__ == "__main__":
    main()

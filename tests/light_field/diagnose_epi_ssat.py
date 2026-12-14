"""Profile and capture actual selected IDs for the matched native EPI/SSAT run.

No renderer mutations. Diagnostic captures and clean timings use separate
processes. Every diagnostic HDR is checked against the original realization.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import numpy as np

from gris_1_tree_equal_time import read_rgb, provenance, write_json

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
BASE = Path("D:/Falcor9-Benchmarks/epi_vs_ssat/20261011T050204Z")
WORKER = ROOT / "tests/light_field/render_selection_quality.py"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("D:/Falcor9-Benchmarks/epi_ssat_diagnosis") /
                   datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(WORKER, out / "render.py")
    shutil.copy2(__file__, out / Path(__file__).name)
    frozen = provenance()
    write_json(out / "provenance.json", frozen)
    report = dict(status="running", baseline=str(BASE), runs=[])
    write_json(out / "report.json", report)
    print("DIAGNOSIS_DIRECTORY", out, flush=True)

    def run(name, mode, repeat=0):
        folder = out / f"{name}-{mode}{repeat}"
        folder.mkdir()
        cfg = copy.deepcopy(read(BASE / f"{name}-run1/settings.json"))
        diag = mode == "capture"
        cfg.update(qualityProfile=not diag, unprofiledTiming=not diag,
                   timingPhases=["static"], captureTimingPhases=[])
        if not diag:
            cfg["seeds"] = cfg["seeds"][:1]
        cfg["lightFieldOverrides"].update(neighborDiagnosticSamples=8192 if diag else 0,
                                            measureReuseSuccess=diag, profileReuseStages=False)
        write_json(folder / "settings.json", cfg)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
        env.update(LF_QUALITY_OUTPUT=str(folder), LF_QUALITY_SETTINGS=str(folder / "settings.json"),
                   PYTHONDONTWRITEBYTECODE="1")
        print("START", folder.name, flush=True)
        start = time.perf_counter()
        with (folder / "process.log").open("w", encoding="utf-8") as log:
            process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12",
                                      "--script", str(out / "render.py")], cwd=ROOT, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        write_json(folder / "process-result.json", dict(exitCode=process.returncode,
                   seconds=time.perf_counter() - start, processReaped=True))
        assert process.returncode == 0 and read(folder / "completion.json")["complete"], folder
        equal = []
        for index, seed in enumerate(cfg["seeds"]):
            file = f"sample-{index:02d}.PathTracer.color.0.exr"
            assert np.array_equal(read_rgb(folder / file), read_rgb(BASE / f"{name}-run1" / file)), (name, seed)
            equal.append(seed)
        record = dict(directory=folder.name, method=name, mode=mode, repeat=repeat, hdrBitwiseEqualSeeds=equal)
        if not diag:
            wall = read(folder / "unprofiled-timings.json")["wallSamplesMs"]
            events = read(folder / "timings.json")["static"]["profiler"]["events"]
            record.update(medianWallMs=statistics.median(wall),
                          gpuMs={key: statistics.mean(value["records"]) for key, value in events.items()
                                 if key.endswith("/gpu_time")})
        report["runs"].append(record)
        write_json(out / "report.json", report)
        print("COMPLETE", folder.name, record.get("medianWallMs", "IDs captured"), flush=True)

    try:
        for repeat in range(2):
            for name in (["EPI", "SSAT-PrunedRace"] if repeat == 0 else ["SSAT-PrunedRace", "EPI"]):
                run(name, "profile", repeat)
        for name in ["SSAT-PrunedRace", "EPI"]:
            run(name, "capture")
        report.update(status="complete", provenanceUnchanged=provenance() == frozen)
        assert report["provenanceUnchanged"]
        write_json(out / "report.json", report)
        print("DIAGNOSIS_COMPLETE", out, flush=True)
    except BaseException as e:
        report.update(status="partial", failure=str(e))
        write_json(out / "report.json", report)
        raise


if __name__ == "__main__":
    main()

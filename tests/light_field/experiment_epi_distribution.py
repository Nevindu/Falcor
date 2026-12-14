"""Two controlled EPI quality ablations, retaining six neighbors and 3 rounds.

Changes one setting per arm: residual sigma X, or row radius. These are
diagnostics only and never change checked-in defaults or renderer sources.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from gris_1_tree_equal_time import PrimaryScorer, read_rgb, provenance, write_json
from analyze_epi_ssat_diagnosis import distinct, geometry

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("diagnosis", type=Path)
    args = p.parse_args()
    diagnosis = args.diagnosis.resolve()
    out = diagnosis / "distribution-ablation"
    out.mkdir(exist_ok=False)
    print("DISTRIBUTION_DIRECTORY", out, flush=True)
    base = Path(read(diagnosis / "report.json")["baseline"])
    baseline = read(base / "results.json")
    scorer = PrimaryScorer(read_rgb(base / "reference-4096spp.exr"), baseline["metricSchema"])
    frozen = provenance()
    write_json(out / "provenance.json", frozen)
    shutil.copy2(__file__, out / Path(__file__).name)
    shutil.copy2(ROOT / "tests/light_field/render_selection_quality.py", out / "render.py")
    results = dict(status="waiting", variants=[], timingMeasured=False)
    write_json(out / "results.json", results)
    while not (diagnosis / "geometry-cache-ablation/report.json").exists() or read(diagnosis / "geometry-cache-ablation/report.json")["status"] == "running":
        time.sleep(2)
    assert read(diagnosis / "geometry-cache-ablation/report.json")["status"] == "complete"
    results["status"] = "running"
    meta = read(diagnosis / "EPI-capture0/samples.json")[0]["metadata"]
    n = meta["sampleCount"]
    target = np.arange(n, dtype=np.uint32) * meta["sampleStride"]
    guide = np.fromfile(diagnosis / "SSAT-PrunedRace-capture0/seed-00.u32.guidance.f32", dtype="<f4").reshape(n, 3)
    optics = read(base / "calibration.json")["optics"]
    try:
        for name, change in [("sigmaX2", dict(epiSigmaX=2.)), ("rowRadius2", dict(epiRowRadius=2))]:
            folder = out / name
            folder.mkdir()
            cfg = copy.deepcopy(read(base / "EPI-run1/settings.json"))
            cfg.update(qualityProfile=False, unprofiledTiming=False)
            cfg["lightFieldOverrides"].update(change, neighborDiagnosticSamples=8192, measureReuseSuccess=True)
            write_json(folder / "settings.json", cfg)
            env = {k:v for k,v in os.environ.items() if not k.startswith("LF_")}
            env.update(LF_QUALITY_OUTPUT=str(folder), LF_QUALITY_SETTINGS=str(folder / "settings.json"), PYTHONDONTWRITEBYTECODE="1")
            print("START", name, flush=True)
            with (folder / "process.log").open("w") as log:
                process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12", "--script", str(out / "render.py")],
                                          cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            assert process.returncode == 0 and read(folder / "completion.json")["complete"], folder
            samples = read(folder / "samples.json")
            values = [dict(seed=row["seed"], **scorer(read_rgb(folder / f'sample-{i:02d}.PathTracer.color.0.exr'))) for i,row in enumerate(samples)]
            ids = np.stack([np.fromfile(folder / f"seed-{i:02d}.u32", dtype="<u4").reshape(3, n, 6) for i in range(len(samples))])
            g = geometry(ids, target[None, None, :, None], guide[None, None, :, None, :], 1440, optics)
            assert not np.any(ids == target[None, None, :, None])
            assert np.array_equal(distinct(ids), (ids != 0xffffffff).sum(axis=-1))
            unique = distinct(ids.transpose(0, 2, 1, 3).reshape(len(samples), n, 18))
            row = dict(name=name, changedSettings=change, perSeed=values, metrics={}, meanDistinctThreeRounds=float(unique.mean()),
                       meanEpiDistance=float(g["epi"][g["valid"]].mean()), medianEpiDistance=float(np.median(g["epi"][g["valid"]])))
            for k in ("rmse_subpixel", "relrmse_subpixel", "mape_subpixel"):
                v = np.array([r[k] for r in values])
                ref = np.array([r[k] for r in baseline["results"]["EPI"]["perSeed"]])
                ssat = np.array([r[k] for r in baseline["results"]["SSAT-PrunedRace"]["perSeed"]])
                delta = v - ref
                row["metrics"][k] = dict(mean=float(v.mean()), standardError=float(v.std(ddof=1)/np.sqrt(len(v))),
                    pairedVsOriginal=dict(mean=float(delta.mean()), standardError=float(delta.std(ddof=1)/np.sqrt(len(v))), improvedSeeds=int((delta < 0).sum())),
                    percentVsOriginal=float(100*(v.mean()/ref.mean()-1)), percentVsSSAT=float(100*(v.mean()/ssat.mean()-1)))
            results["variants"].append(row)
            write_json(out / "results.json", results)
            print("COMPLETE", name, row["meanDistinctThreeRounds"], {k:v["mean"] for k,v in row["metrics"].items()}, flush=True)
        results.update(status="complete", sharedProvenanceUnchanged=provenance() == frozen)
        assert results["sharedProvenanceUnchanged"]
        write_json(out / "results.json", results)
    except BaseException as error:
        results.update(status="partial", failure=str(error))
        write_json(out / "results.json", results)
        raise


if __name__ == "__main__":
    main()

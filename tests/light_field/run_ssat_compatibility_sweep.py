"""Eight-seed PrunedRace compatibility-guiding ablation at sigma 6/2 and U cutoff 2.

Run a 3x3 solid-angle/normal-power grid plus an unguided control on Cornell.
Temporary two-view and sigma-2 validation changes are restored after the run.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np

from gris_1_tree_equal_time import PrimaryScorer, read_rgb
from run_ssat_spatial_sigma_sweep import (
    ROOT, DEPLOY, SOURCE, SHADER, WORKER, BASE, SEEDS, METRICS,
    sha, write_json, read_json, build,
)
from run_ssat_angular_sigma_sweep import CPP, PLUGIN, OLD_SUPPORT, NEW_SUPPORT, OLD_VALIDATION, NEW_VALIDATION


OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_compatibility_sweep_sigma6_angular2_u2")
CONTROL = Path(r"D:\Falcor9-Benchmarks\ssat_spatial6_angular2_fixed_two\20261001T031659Z")
SOLID_ANGLES = (0.0125, 0.05, 0.2)
NORMAL_POWERS = (0.0, 2.0, 8.0)


def run_case(out: Path, base_settings: dict, label: str, solid_angle: float | None,
             normal_power: float | None) -> dict:
    folder = out / label
    folder.mkdir()
    cfg = copy.deepcopy(base_settings)
    guiding = "None" if solid_angle is None else "PositionNormal"
    omega = 0.05 if solid_angle is None else solid_angle
    beta = 8.0 if normal_power is None else normal_power
    cfg.update(mode="Weighted", rounds=3, initialTrees=1, referenceSPP=0,
        seeds=SEEDS, qualityProfile=False, unprofiledTiming=True,
        timingWarmup=24, timingFrames=16, timingPhases=[], captureTimingPhases=[],
        lightFieldOverrides=dict(ssatSpatialSigma=6.0, ssatAngularSigma=2.0,
            ssatCompatibility=guiding, ssatCompatibilitySolidAngle=omega,
            ssatCompatibilityNormalPower=beta, neighborDiagnosticSamples=0,
            ssatSampler="PrunedRace", ssatGatherRadius=1, jointPoolBuilder="SSAT",
            neighbors="JointSpatioAngular", spatialNeighbors=3, angularNeighbors=3,
            repurposing=False, reuseSchedule="Direct"))
    cfg["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(out / "calibration.json")
    write_json(folder / "settings.json", cfg)
    env = {key: value for key, value in os.environ.items() if not key.startswith("LF_")}
    env.update(LF_QUALITY_OUTPUT=str(folder), LF_QUALITY_SETTINGS=str(folder / "settings.json"),
               PYTHONDONTWRITEBYTECODE="1")
    with (folder / "process.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless",
            "--device-type", "d3d12", "--script", str(out / WORKER.name)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    if completed.returncode or not (folder / "completion.json").is_file() or \
            not read_json(folder / "completion.json")["complete"]:
        raise RuntimeError(f"Mogwai failed: {folder / 'process.log'}")
    options = read_json(folder / "effective-properties.json")["lightFieldOptions"]
    required = dict(ssatSpatialSigma=6.0, ssatAngularSigma=2.0,
        ssatCompatibility=guiding, ssatCompatibilitySolidAngle=omega,
        ssatCompatibilityNormalPower=beta, ssatSampler="PrunedRace", ssatGatherRadius=1,
        jointPoolBuilder="SSAT", jointNeighborSelection="Weighted",
        neighbors="JointSpatioAngular", spatialNeighbors=3, angularNeighbors=3,
        rounds=3, repurposing=False, reuseSchedule="Direct", neighborDiagnosticSamples=0)
    for key, expected in required.items():
        actual = options.get(key)
        if isinstance(expected, float):
            if abs(actual - expected) > 1e-6 * max(1.0, abs(expected)):
                raise AssertionError(f"{label}: {key}={actual}, expected {expected}")
        elif actual != expected:
            raise AssertionError(f"{label}: {key}={actual}, expected {expected}")
    samples = read_json(folder / "samples.json")
    if [row["seed"] for row in samples] != SEEDS or \
            len(list(folder.glob("sample-*.PathTracer.color.0.exr"))) != len(SEEDS):
        raise AssertionError(f"Missing or out-of-order captures for {label}")
    for row in samples:
        s = row["statistics"]
        if s["freshPaths"] != s["targets"] or s["anchorShifts"] or s["temporalDomains"]:
            raise AssertionError(f"Incorrect workload statistics for {label}")
        if bool(s["compatibilityHitBytes"]) != (guiding == "PositionNormal"):
            raise AssertionError(f"Incorrect compatibility allocation for {label}")
    wall = read_json(folder / "unprofiled-timings.json")["wallSamplesMs"]
    if len(wall) != 16 or not all(np.isfinite(wall)):
        raise AssertionError(f"Incomplete timing for {label}")
    return dict(label=label, guiding=guiding, solidAngle=solid_angle, normalPower=normal_power,
        timingMs=dict(median=float(statistics.median(wall)),
                      mean=float(statistics.mean(wall)),
                      sampleStd=float(statistics.stdev(wall)), samples=wall))


def score(row: dict, out: Path, scorer: PrimaryScorer) -> None:
    per_seed = []
    for index, seed in enumerate(SEEDS):
        path = out / row["label"] / f"sample-{index:02d}.PathTracer.color.0.exr"
        per_seed.append(dict(seed=seed, image=path.name, sha256=sha(path), **scorer(read_rgb(path))))
    row["perSeed"] = per_seed
    row["meanMetrics"] = {key: float(statistics.mean(x[key] for x in per_seed)) for key in METRICS}
    row["timeErrorSquared"] = {key: row["timingMs"]["median"] * row["meanMetrics"][key] ** 2 for key in METRICS}


def paired(row: dict, control: dict) -> dict:
    changes = {}
    for key in METRICS:
        values = np.array([x[key] - y[key] for x, y in zip(row["perSeed"], control["perSeed"])])
        changes[key] = dict(mean=float(values.mean()),
            percent=float(100 * values.mean() / control["meanMetrics"][key]),
            improvedSeeds=int(np.count_nonzero(values < 0)), values=values.tolist())
    changes["timeDeltaMs"] = row["timingMs"]["median"] - control["timingMs"]["median"]
    return changes


def main() -> None:
    original_shader, original_cpp = SOURCE.read_bytes(), CPP.read_bytes()
    if original_shader.count(OLD_SUPPORT) != 1 or original_cpp.count(OLD_VALIDATION) != 1 or \
            sha(SOURCE) != sha(SHADER):
        raise RuntimeError("Expected original checked-in/deployed six-view shader")
    prior = read_json(CONTROL / "results.json")
    base_results = read_json(BASE / "results.json")
    if prior["referenceSha256"] != base_results["referenceSha256"] or prior["seeds"] != SEEDS:
        raise RuntimeError("Control reference or seed schedule differs")
    out = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    for path in (Path(__file__), WORKER, ROOT / "tests/light_field/run_ssat_spatial_sigma_sweep.py",
                 ROOT / "tests/light_field/run_ssat_angular_sigma_sweep.py",
                 ROOT / "tests/light_field/gris_1_tree_equal_time.py"):
        shutil.copy2(path, out / path.name)
    shutil.copy2(BASE / "calibration.json", out / "calibration.json")
    shutil.copy2(BASE / "reference-4096spp.exr", out / "reference-4096spp.exr")
    shutil.copy2(SOURCE, out / "LFSSAT-original.slang")
    shutil.copy2(CPP, out / "LightField-original.cpp")
    write_json(out / "manifest.json", dict(status="running", output=str(out),
        seeds=SEEDS, solidAngles=SOLID_ANGLES, normalPowers=NORMAL_POWERS,
        originalShaderSha256=sha(SOURCE), originalCppSha256=sha(CPP),
        originalPluginSha256=sha(PLUGIN)))
    records = []
    accepted = False
    try:
        SOURCE.write_bytes(original_shader.replace(OLD_SUPPORT, NEW_SUPPORT["fixed-two"]))
        CPP.write_bytes(original_cpp.replace(OLD_VALIDATION, NEW_VALIDATION))
        build(out, "two-view-sigma-two")
        shutil.copy2(SOURCE, out / "LFSSAT-two-view.slang")
        shutil.copy2(CPP, out / "LightField-sigma-two.cpp")
        base_settings = read_json(BASE / "quality/reuse/settings.json")
        scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"), base_results["metricSchema"])
        cases = [("unguided", None, None)] + [
            (f"omega-{omega:g}-beta-{beta:g}", omega, beta)
            for omega in SOLID_ANGLES for beta in NORMAL_POWERS]
        for label, omega, beta in cases:
            row = run_case(out, base_settings, label, omega, beta)
            score(row, out, scorer)
            records.append(row)
            write_json(out / "progress.json", dict(completed=[x["label"] for x in records]))
            print("COMPATIBILITY_CASE_COMPLETE", label, row["timingMs"]["median"], row["meanMetrics"], flush=True)
            if label == "unguided":
                if row["meanMetrics"] != prior["records"][1]["meanMetrics"]:
                    raise AssertionError("Fresh unguided metrics differ from the saved control")
                for index in range(len(SEEDS)):
                    name = f"sample-{index:02d}.PathTracer.color.0.exr"
                    if not np.array_equal(read_rgb(out / label / name), read_rgb(CONTROL / "spatial-6-angular-2" / name)):
                        raise AssertionError(f"Unguided control image differs for seed {index}")
        control = records[0]
        for row in records:
            row["pairedVsUnguided"] = paired(row, control)
        result = dict(schema="falcor9-pruned-race-compatibility-sweep-sigma6-angular2-u2-v1",
            status="complete", scene="test_scenes/cornell_box.pyscene", dimensions=[1440, 2560],
            spatialSigma=6.0, angularSigma=2.0, cutoffViews=2.0, initialTrees=1,
            rounds=3, jointNeighbors=6, seeds=SEEDS, solidAngles=SOLID_ANGLES,
            normalPowers=NORMAL_POWERS, reference=str(out / "reference-4096spp.exr"),
            referenceSha256=sha(out / "reference-4096spp.exr"),
            unguidedExactVsSaved=True, records=records,
            caveat="Fixed-workload eight-seed ablation; no new matched PT. Position-normal guiding adds nominal hit work. Per-case clean frame timing uses one process, 24 warmups and 16 samples.")
        write_json(out / "results.json", result)
        lines = ["# Compatibility-guided PrunedRace parameter sweep", "",
            "Cornell 1440×2560, one tree, three rounds, six joint neighbors, spatial sigma 6, angular sigma 2, two-view cutoff. Eight paired seeds, frozen 4096-SPP PT reference. No temporal reuse or repurposing.", "",
            "| Solid angle Ω | Normal power β | MAPE | RMSE | relRMSE | Frame median (ms) | t×RMSE² | t×relRMSE² |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in records:
            m, t = row["meanMetrics"], row["timeErrorSquared"]
            lines.append(f"| {row['solidAngle'] if row['solidAngle'] is not None else 'Off'} | {row['normalPower'] if row['normalPower'] is not None else 'Off'} | {m['mape_subpixel']:.9f} | {m['rmse_subpixel']:.9f} | {m['relrmse_subpixel']:.9f} | {row['timingMs']['median']:.3f} | {t['rmse_subpixel']:.4f} | {t['relrmse_subpixel']:.4f} |")
        lines += ["", "Paired changes from the unguided control (negative is lower error):", "",
                  "| Ω | β | ΔMAPE | ΔRMSE | ΔrelRMSE | Improved seeds (MAPE/RMSE/relRMSE) | Δtime (ms) |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for row in records[1:]:
            p = row["pairedVsUnguided"]
            lines.append(f"| {row['solidAngle']:g} | {row['normalPower']:g} | {p['mape_subpixel']['mean']:+.9f} | {p['rmse_subpixel']['mean']:+.9f} | {p['relrmse_subpixel']['mean']:+.9f} | {p['mape_subpixel']['improvedSeeds']}/8, {p['rmse_subpixel']['improvedSeeds']}/8, {p['relrmse_subpixel']['improvedSeeds']}/8 | {p['timeDeltaMs']:+.3f} |")
        lines += ["", "The unguided control reproduced the saved eight images exactly. Full raw images, timing samples, effective settings, source variants and restoration audit are retained.",
                  "This is a fixed-workload sweep, not an equal-time PT comparison. Match PT SPP again before making that claim."]
        (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        accepted = True
    finally:
        SOURCE.write_bytes(original_shader)
        CPP.write_bytes(original_cpp)
        try:
            build(out, "restore-original")
            restored = SOURCE.read_bytes() == original_shader and CPP.read_bytes() == original_cpp and \
                sha(SOURCE) == sha(SHADER)
        except BaseException as error:
            restored = False
            (out / "restore-failure.txt").write_text(repr(error), encoding="utf-8")
        manifest = read_json(out / "manifest.json")
        manifest.update(status="accepted" if accepted and restored else "partial",
            restored=restored, finalShaderSha256=sha(SOURCE), finalCppSha256=sha(CPP),
            finalPluginSha256=sha(PLUGIN), finishedUtc=datetime.now(timezone.utc).isoformat())
        write_json(out / "manifest.json", manifest)
    if not restored:
        raise RuntimeError(f"Original renderer was not restored: {out}")
    print("ACCEPTED", out, flush=True)


if __name__ == "__main__":
    main()

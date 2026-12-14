"""Eight-seed two-view PrunedRace spatial-sigma sweep on the native Cornell scene.

Temporarily deploy the two-view candidate enumeration, run four matched
one-tree/three-round/six-neighbor configurations, and restore the source and
deployed six-view shader in a finally block. Results live on D:.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np

from gris_1_tree_equal_time import PrimaryScorer, read_rgb


ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
SOURCE = ROOT / "Source/Modules/ReSTIRPathTracing/LFSSAT.slang"
SHADER = DEPLOY / "shaders/ReSTIRPathTracing/LFSSAT.slang"
BUILD = ROOT / "build/run-gris-pt-build.bat"
WORKER = ROOT / "tests/light_field/render_selection_quality.py"
BASE = Path(r"D:\Falcor9-Benchmarks\gris_1tree_u2_equal_time\20261001T004500Z")
OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_spatial_sigma_sweep")
SEEDS = [100000 + 104729 * i for i in range(8)]
SIGMAS = (0.75, 1.5, 3.0, 6.0)
METRICS = ("mape_subpixel", "rmse_subpixel", "relrmse_subpixel")
SIX = b"float2 support = saturate(float2(phase - 6.f / views, phase + 6.f / views));"
TWO = b"float2 support = saturate(float2(phase - 2.f / views, phase + 2.f / views));"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(out: Path, name: str) -> None:
    SOURCE.touch()
    with (out / f"build-{name}.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run([str(BUILD)], cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, timeout=240)
    if completed.returncode or sha(SOURCE) != sha(SHADER):
        raise RuntimeError(f"Build/deployment failed: {out / f'build-{name}.log'}")


def run_variant(out: Path, base_settings: dict, sigma: float, axis: str = "spatial",
                *, spatial_override: float | None = None, label_override: str | None = None) -> dict:
    if axis not in ("spatial", "angular"):
        raise ValueError(axis)
    label = label_override or f"sigma-{sigma:g}"
    folder = out / label
    folder.mkdir()
    cfg = copy.deepcopy(base_settings)
    spatial_sigma = spatial_override if spatial_override is not None else (sigma if axis == "spatial" else 3.0)
    angular_sigma = sigma if axis == "angular" else 0.5
    cfg.update(mode="Weighted", rounds=3, initialTrees=1, referenceSPP=0,
               seeds=SEEDS, qualityProfile=False, unprofiledTiming=True,
               timingWarmup=24, timingFrames=16, timingPhases=[],
               captureTimingPhases=[],
               lightFieldOverrides=dict(ssatSpatialSigma=spatial_sigma,
                   ssatCompatibility="None", neighborDiagnosticSamples=0,
                   ssatSampler="PrunedRace", ssatGatherRadius=1,
                   ssatAngularSigma=angular_sigma, jointPoolBuilder="SSAT",
                   neighbors="JointSpatioAngular", spatialNeighbors=3,
                   angularNeighbors=3, repurposing=False, reuseSchedule="Direct"))
    cfg["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(out / "calibration.json")
    write_json(folder / "settings.json", cfg)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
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
    required = dict(ssatSpatialSigma=spatial_sigma, ssatCompatibility="None",
        neighborDiagnosticSamples=0, ssatSampler="PrunedRace", ssatGatherRadius=1,
        ssatAngularSigma=angular_sigma, jointPoolBuilder="SSAT", jointNeighborSelection="Weighted",
        neighbors="JointSpatioAngular", spatialNeighbors=3, angularNeighbors=3,
        rounds=3, repurposing=False, reuseSchedule="Direct")
    if any(options.get(key) != value for key, value in required.items()):
        raise AssertionError(f"Effective options differ for {label}")
    samples = read_json(folder / "samples.json")
    if [row["seed"] for row in samples] != SEEDS or len(list(folder.glob("sample-*.PathTracer.color.0.exr"))) != len(SEEDS):
        raise AssertionError(f"Missing or out-of-order samples for {label}")
    for row in samples:
        stats = row["statistics"]
        if stats["freshPaths"] != stats["targets"] or stats["anchorShifts"] or stats["temporalDomains"]:
            raise AssertionError(f"Incorrect workload statistics for {label}")
    wall = read_json(folder / "unprofiled-timings.json")["wallSamplesMs"]
    if len(wall) != 16 or not all(np.isfinite(wall)):
        raise AssertionError(f"Incomplete timings for {label}")
    return dict(label=label, sigma=sigma, timingMs=dict(median=float(statistics.median(wall)),
        mean=float(statistics.mean(wall)), sampleStd=float(statistics.stdev(wall)), samples=wall))


def report(out: Path, records: list[dict], scorer: PrimaryScorer) -> None:
    baseline = next(row for row in records if row["sigma"] == 3.0)
    for row in records:
        folder = out / row["label"]
        per_seed = []
        for index, seed in enumerate(SEEDS):
            image = folder / f"sample-{index:02d}.PathTracer.color.0.exr"
            per_seed.append(dict(seed=seed, image=image.name, sha256=sha(image), **scorer(read_rgb(image))))
        row["perSeed"] = per_seed
        row["meanMetrics"] = {key: float(statistics.mean(x[key] for x in per_seed)) for key in METRICS}
        row["timeErrorSquared"] = {key: row["timingMs"]["median"] * row["meanMetrics"][key] ** 2 for key in METRICS}
    for row in records:
        paired = {}
        for key in METRICS:
            delta = np.array([a[key] - b[key] for a, b in zip(row["perSeed"], baseline["perSeed"])], dtype=np.float64)
            paired[key] = dict(mean=float(delta.mean()), sampleStd=float(delta.std(ddof=1)),
                               standardError=float(delta.std(ddof=1) / np.sqrt(len(delta))),
                               improvedSeeds=int(np.sum(delta < 0)), values=delta.tolist())
        row["pairedVsSigma3"] = paired
    old = BASE / "quality/reuse/sample-00.PathTracer.color.0.exr"
    exact = bool(np.array_equal(read_rgb(out / "sigma-3" / old.name), read_rgb(old)))
    result = dict(schema="falcor9-two-view-spatial-sigma-sweep-v1", status="complete",
        cutoffViews=2, guiding="None", scene="test_scenes/cornell_box.pyscene",
        dimensions=[1440, 2560], initialTrees=1, rounds=3, jointNeighbors=6,
        seeds=SEEDS, reference=str(out / "reference-4096spp.exr"),
        referenceSha256=sha(out / "reference-4096spp.exr"),
        baselineSigma3ExactVsSavedTwoView=exact, records=records,
        caveat="This is fixed-workload error/timing, not an equal-time PT comparison. The two-view cutoff is an approximate candidate restriction; all four variants use the same cutoff.")
    write_json(out / "results.json", result)
    lines = ["# Two-view PrunedRace spatial-sigma sweep", "",
        "Cornell 1440×2560; one tree, three joint reuse rounds, six neighbors, no temporal reuse, repurposing, or compatibility guiding. All four variants use the same experimental two-view cutoff and eight paired seeds.", "",
        "| Spatial sigma | MAPE | RMSE | relRMSE | Frame median (ms) | t×RMSE² | t×relRMSE² |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        m = row["meanMetrics"]
        t = row["timeErrorSquared"]
        lines.append(f"| {row['sigma']:g} | {m['mape_subpixel']:.9f} | {m['rmse_subpixel']:.9f} | {m['relrmse_subpixel']:.9f} | {row['timingMs']['median']:.3f} | {t['rmse_subpixel']:.5f} | {t['relrmse_subpixel']:.5f} |")
    lines += ["", "Paired mean changes against sigma 3 (negative is lower error):", "",
        "| Sigma | ΔMAPE | ΔRMSE | ΔrelRMSE | Improved seeds (MAPE/RMSE/relRMSE) |",
        "|---:|---:|---:|---:|---:|"]
    for row in records:
        p = row["pairedVsSigma3"]
        lines.append(f"| {row['sigma']:g} | {p['mape_subpixel']['mean']:+.9f} | {p['rmse_subpixel']['mean']:+.9f} | {p['relrmse_subpixel']['mean']:+.9f} | {p['mape_subpixel']['improvedSeeds']}/{p['rmse_subpixel']['improvedSeeds']}/{p['relrmse_subpixel']['improvedSeeds']} |")
    lines += ["", f"Sigma-3 image identical to the earlier accepted two-view seed-100000 image: **{exact}**.",
        "Frame time is renderFrame plus device.wait, with profiling/capture/readback outside the 16 timed frames after 24 warmups. The 4096-SPP reference and metric schema are frozen from the accepted two-view equal-time campaign. Raw images, per-seed results, effective settings, timings, logs, and shader variants are retained.",
        "", "This is a fixed-workload sweep; matched PT SPP must be measured again for any new equal-time claim."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    original = SOURCE.read_bytes()
    if original.count(SIX) != 1 or TWO in original or sha(SOURCE) != sha(SHADER):
        raise RuntimeError("Expected checked-in and deployed six-view shader")
    base_settings = read_json(BASE / "quality/reuse/settings.json")
    old_results = read_json(BASE / "results.json")
    out = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    for path in (WORKER, Path(__file__), ROOT / "tests/light_field/gris_1_tree_equal_time.py"):
        shutil.copy2(path, out / path.name)
    shutil.copy2(BASE / "calibration.json", out / "calibration.json")
    shutil.copy2(BASE / "reference-4096spp.exr", out / "reference-4096spp.exr")
    shutil.copy2(SOURCE, out / "LFSSAT-six.slang")
    write_json(out / "metric-schema.json", old_results["metricSchema"])
    write_json(out / "manifest.json", dict(status="running", output=str(out),
        createdUtc=datetime.now(timezone.utc).isoformat(), sigmas=SIGMAS,
        seeds=SEEDS, originalSourceSha256=sha(SOURCE), originalDeployedSha256=sha(SHADER),
        workerSha256=sha(WORKER)))
    accepted = False
    try:
        SOURCE.write_bytes(original.replace(SIX, TWO))
        build(out, "two-view")
        shutil.copy2(SOURCE, out / "LFSSAT-two.slang")
        manifest = read_json(out / "manifest.json")
        manifest["twoViewSourceSha256"] = sha(SOURCE)
        write_json(out / "manifest.json", manifest)
        records = []
        scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"), old_results["metricSchema"])
        for sigma in SIGMAS:
            row = run_variant(out, base_settings, sigma)
            records.append(row)
            write_json(out / "progress.json", dict(completed=[x["sigma"] for x in records],
                lastMedianMs=row["timingMs"]["median"]))
            print("SIGMA_COMPLETE", sigma, row["timingMs"]["median"], flush=True)
        report(out, records, scorer)
        accepted = True
    finally:
        SOURCE.write_bytes(original)
        try:
            build(out, "restore-six-view")
            restored = SOURCE.read_bytes() == original and sha(SOURCE) == sha(SHADER)
        except BaseException as error:
            restored = False
            (out / "restore-failure.txt").write_text(repr(error), encoding="utf-8")
        manifest = read_json(out / "manifest.json")
        manifest.update(status="accepted" if accepted and restored else "partial",
                        restored=restored, restoredSourceSha256=sha(SOURCE),
                        restoredDeployedSha256=sha(SHADER),
                        finishedUtc=datetime.now(timezone.utc).isoformat())
        write_json(out / "manifest.json", manifest)
    if not restored:
        raise RuntimeError(f"Six-view shader was not restored: {out}")
    print("ACCEPTED", out, flush=True)


if __name__ == "__main__":
    main()

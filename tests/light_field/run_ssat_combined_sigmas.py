"""One-tree eight-seed quality run: spatial sigma 6, angular sigma 1, fixed two-view cutoff."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics

import numpy as np

from gris_1_tree_equal_time import PrimaryScorer, read_rgb
from run_ssat_spatial_sigma_sweep import (ROOT, SOURCE, SHADER, WORKER, BASE,
    SEEDS, METRICS, sha, write_json, read_json, build, run_variant)
from run_ssat_angular_sigma_sweep import (CPP, PLUGIN, OLD_SUPPORT, NEW_SUPPORT,
    OLD_VALIDATION, NEW_VALIDATION)


OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_spatial6_angular1_fixed_two")
ANGULAR = Path(r"D:\Falcor9-Benchmarks\ssat_angular_sigma_fixed_two_sweep\20261001T025518Z")
SPATIAL = Path(r"D:\Falcor9-Benchmarks\ssat_spatial_sigma_sweep\20261001T023831Z")
LABEL = "spatial-6-angular-1"


def compare(row: dict, baseline: dict) -> dict:
    if [x["seed"] for x in baseline["perSeed"]] != SEEDS:
        raise AssertionError("Comparison seed schedule differs")
    result = {}
    for key in METRICS:
        delta = np.array([a[key] - b[key] for a, b in zip(row["perSeed"], baseline["perSeed"])], dtype=np.float64)
        result[key] = dict(mean=float(delta.mean()), percent=float(100 * delta.mean() / baseline["meanMetrics"][key]),
            improvedSeeds=int(np.sum(delta < 0)), values=delta.tolist())
    result["frameTimeDeltaMs"] = row["timingMs"]["median"] - baseline["timingMs"]["median"]
    return result


def score_and_report(out: Path, row: dict, prior_angular: dict,
                     prior_spatial: dict, scorer: PrimaryScorer) -> None:
    folder = out / LABEL
    per_seed = []
    for index, seed in enumerate(SEEDS):
        image = folder / f"sample-{index:02d}.PathTracer.color.0.exr"
        per_seed.append(dict(seed=seed, image=image.name, sha256=sha(image),
                             **scorer(read_rgb(image))))
    row["perSeed"] = per_seed
    row["meanMetrics"] = {key: float(statistics.mean(x[key] for x in per_seed)) for key in METRICS}
    row["timeErrorSquared"] = {key: row["timingMs"]["median"] * row["meanMetrics"][key] ** 2 for key in METRICS}
    angular_1 = next(x for x in prior_angular["records"] if x["sigma"] == 1.0)
    angular_05 = next(x for x in prior_angular["records"] if x["sigma"] == 0.5)
    spatial_6 = next(x for x in prior_spatial["records"] if x["sigma"] == 6.0)
    comparisons = {
        "spatial3Angular1Fixed2": compare(row, angular_1),
        "spatial3Angular0_5Fixed2": compare(row, angular_05),
        "spatial6Angular0_5Fixed2": compare(row, spatial_6),
    }
    result = dict(schema="falcor9-pruned-race-spatial6-angular1-fixed2-v1",
        status="complete", scene="test_scenes/cornell_box.pyscene", dimensions=[1440, 2560],
        spatialSigma=6.0, angularSigma=1.0, viewCutoff=2.0, guiding="None",
        initialTrees=1, rounds=3, jointNeighbors=6, seeds=SEEDS,
        reference=str(out / "reference-4096spp.exr"),
        referenceSha256=sha(out / "reference-4096spp.exr"),
        record=row, comparisons=comparisons,
        caveat="Fixed-workload error and one-process clean frame timing; matched PT SPP was not measured for this configuration.")
    write_json(out / "results.json", result)
    lines = ["# PrunedRace: spatial sigma 6, angular sigma 1, fixed two-view cutoff", "",
        "Cornell 1440×2560; one tree, six joint neighbors, three reuse rounds, guiding/temporal reuse/repurposing off. Eight paired seeds and the frozen 4096-SPP reference.", "",
        "| Setting | MAPE | RMSE | relRMSE | Frame median (ms) |", "|---|---:|---:|---:|---:|"]
    for name, prior in (("Spatial 3, angular 0.5", angular_05),
                        ("Spatial 3, angular 1", angular_1),
                        ("Spatial 6, angular 0.5", spatial_6),
                        ("Spatial 6, angular 1 (this run)", row)):
        m = prior["meanMetrics"]
        lines.append(f"| {name} | {m['mape_subpixel']:.9f} | {m['rmse_subpixel']:.9f} | {m['relrmse_subpixel']:.9f} | {prior['timingMs']['median']:.3f} |")
    lines += ["", "Paired change from spatial 3/angular 1 (negative means lower error):", "",
        "| Metric | Mean change | Relative change | Improved seeds |", "|---|---:|---:|---:|"]
    for key in METRICS:
        item = comparisons["spatial3Angular1Fixed2"][key]
        lines.append(f"| {key} | {item['mean']:+.9f} | {item['percent']:+.3f}% | {item['improvedSeeds']}/8 |")
    lines += ["", f"Frame time changed by {comparisons['spatial3Angular1Fixed2']['frameTimeDeltaMs']:+.3f} ms versus the saved spatial-3/angular-1 run. These timings come from separate Mogwai processes; small time differences may include process drift.",
        "Images were scored as raw linear HDR physical subpixels with the saved v2 metric schema. The exact same seeds, camera, scene, reference, and shader variant were used for the paired comparisons. The fixed two-view cutoff omits small nonzero Gaussian tails.",
        "", "This is not a new equal-time PT comparison. Matched PT SPP must be measured for that claim."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    original_shader = SOURCE.read_bytes()
    original_cpp = CPP.read_bytes()
    if (original_shader.count(OLD_SUPPORT) != 1 or original_cpp.count(OLD_VALIDATION) != 1
            or sha(SOURCE) != sha(SHADER)):
        raise RuntimeError("Expected original checked-in and deployed six-view shader")
    prior_angular = read_json(ANGULAR / "results.json")
    prior_spatial = read_json(SPATIAL / "results.json")
    if (not prior_angular["baselineSigma0_5ExactVsSavedTwoView"]
            or not prior_spatial["baselineSigma3ExactVsSavedTwoView"]
            or prior_angular["referenceSha256"] != prior_spatial["referenceSha256"]
            or prior_angular["seeds"] != prior_spatial["seeds"] or prior_angular["seeds"] != SEEDS):
        raise AssertionError("Saved comparison campaigns do not share the validated reference/seeds")
    out = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    for path in (WORKER, Path(__file__),
                 ROOT / "tests/light_field/run_ssat_spatial_sigma_sweep.py",
                 ROOT / "tests/light_field/run_ssat_angular_sigma_sweep.py",
                 ROOT / "tests/light_field/gris_1_tree_equal_time.py"):
        shutil.copy2(path, out / path.name)
    shutil.copy2(BASE / "calibration.json", out / "calibration.json")
    shutil.copy2(BASE / "reference-4096spp.exr", out / "reference-4096spp.exr")
    shutil.copy2(ANGULAR / "results.json", out / "prior-angular-fixed-two.json")
    shutil.copy2(SPATIAL / "results.json", out / "prior-spatial-fixed-two.json")
    shutil.copy2(SOURCE, out / "LFSSAT-original.slang")
    shutil.copy2(CPP, out / "LightField-original.cpp")
    write_json(out / "manifest.json", dict(status="running", output=str(out),
        createdUtc=datetime.now(timezone.utc).isoformat(), seeds=SEEDS,
        originalShaderSha256=sha(SOURCE), originalCppSha256=sha(CPP),
        originalDeployedSha256=sha(SHADER), originalPluginSha256=sha(PLUGIN),
        priorAngularResultsSha256=sha(ANGULAR / "results.json"),
        priorSpatialResultsSha256=sha(SPATIAL / "results.json")))
    accepted = False
    try:
        SOURCE.write_bytes(original_shader.replace(OLD_SUPPORT, NEW_SUPPORT["fixed-two"]))
        CPP.write_bytes(original_cpp.replace(OLD_VALIDATION, NEW_VALIDATION))
        build(out, "fixed-two")
        shutil.copy2(SOURCE, out / "LFSSAT-fixed-two.slang")
        shutil.copy2(CPP, out / "LightField-fixed-two.cpp")
        prior_manifest = read_json(ANGULAR / "manifest.json")
        if (sha(SOURCE) != prior_manifest["variantShaderSha256"] or
                sha(CPP) != prior_manifest["variantCppSha256"]):
            raise AssertionError("Temporary renderer differs from accepted fixed-two angular sweep")
        base_settings = read_json(BASE / "quality/reuse/settings.json")
        old_results = read_json(BASE / "results.json")
        scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"), old_results["metricSchema"])
        row = run_variant(out, base_settings, 1.0, axis="angular",
                          spatial_override=6.0, label_override=LABEL)
        camera = read_json(out / LABEL / "configuration.json")["camera"]
        prior_camera = read_json(ANGULAR / "sigma-1" / "configuration.json")["camera"]
        if camera != prior_camera:
            raise AssertionError("Camera differs from accepted fixed-two comparison")
        score_and_report(out, row, prior_angular, prior_spatial, scorer)
        accepted = True
    finally:
        SOURCE.write_bytes(original_shader)
        CPP.write_bytes(original_cpp)
        try:
            build(out, "restore-original")
            restored = (SOURCE.read_bytes() == original_shader and CPP.read_bytes() == original_cpp
                        and sha(SOURCE) == sha(SHADER))
        except BaseException as error:
            restored = False
            (out / "restore-failure.txt").write_text(repr(error), encoding="utf-8")
        manifest = read_json(out / "manifest.json")
        manifest.update(status="accepted" if accepted and restored else "partial",
            restored=restored, restoredShaderSha256=sha(SOURCE),
            restoredCppSha256=sha(CPP), restoredDeployedSha256=sha(SHADER),
            restoredPluginSha256=sha(PLUGIN),
            finishedUtc=datetime.now(timezone.utc).isoformat())
        write_json(out / "manifest.json", manifest)
    if not restored:
        raise RuntimeError(f"Original renderer not restored: {out}")
    print("ACCEPTED", out, flush=True)


if __name__ == "__main__":
    main()

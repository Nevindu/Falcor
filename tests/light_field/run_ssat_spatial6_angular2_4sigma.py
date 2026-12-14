"""Eight-seed PrunedRace check at spatial sigma 6 and angular sigma 2.

Both the requested sigma-2 case and a spatial-6/angular-1 control use the
selected view-cutoff rule. The temporary shader and validator are restored
after rendering; output is saved on D:.
"""
from __future__ import annotations

import argparse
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


OUTPUTS = {
    "four-sigma": Path(r"D:\Falcor9-Benchmarks\ssat_spatial6_angular2_4sigma"),
    "fixed-two": Path(r"D:\Falcor9-Benchmarks\ssat_spatial6_angular2_fixed_two"),
}
PRIOR_FOUR = Path(r"D:\Falcor9-Benchmarks\ssat_angular_sigma_4sigma_sweep\20261001T024714Z")
PRIOR_ANGULAR_FIXED = Path(r"D:\Falcor9-Benchmarks\ssat_angular_sigma_fixed_two_sweep\20261001T025518Z")
PRIOR_FIXED = Path(r"D:\Falcor9-Benchmarks\ssat_spatial6_angular1_fixed_two\20261001T030352Z")
SIGMAS = (1.0, 2.0)


def score(row: dict, out: Path, scorer: PrimaryScorer) -> None:
    folder = out / row["label"]
    per_seed = []
    for index, seed in enumerate(SEEDS):
        image = folder / f"sample-{index:02d}.PathTracer.color.0.exr"
        per_seed.append(dict(seed=seed, image=image.name, sha256=sha(image), **scorer(read_rgb(image))))
    row["perSeed"] = per_seed
    row["meanMetrics"] = {key: float(statistics.mean(x[key] for x in per_seed)) for key in METRICS}
    row["timeErrorSquared"] = {key: row["timingMs"]["median"] * row["meanMetrics"][key] ** 2 for key in METRICS}


def paired(current: dict, baseline: dict) -> dict:
    if [x["seed"] for x in baseline["perSeed"]] != SEEDS:
        raise AssertionError("Seed schedule differs")
    result = {}
    for key in METRICS:
        delta = np.array([a[key] - b[key] for a, b in zip(current["perSeed"], baseline["perSeed"])], dtype=np.float64)
        result[key] = dict(mean=float(delta.mean()), percent=float(100 * delta.mean() / baseline["meanMetrics"][key]),
            improvedSeeds=int(np.sum(delta < 0)), values=delta.tolist())
    result["frameTimeDeltaMs"] = current["timingMs"]["median"] - baseline["timingMs"]["median"]
    return result


def report(out: Path, records: list[dict], prior_fixed: dict,
           cutoff_mode: str, control_exact: bool | None) -> None:
    control, requested = records
    paired_control = paired(requested, control)
    paired_fixed = paired(requested, prior_fixed["record"])
    fixed = cutoff_mode == "fixed-two"
    cutoffs = [2.0, 2.0] if fixed else [4.0, 8.0]
    caveat = ("The fixed two-view cutoff holds the enumerated candidate set constant while angular weight width changes. "
        "It excludes different fractions of each sigma's nonzero Gaussian tail. Fixed-workload error and one-process clean frame timing; no matched PT baseline.") if fixed else \
        ("Both angular weight width and enumerated candidate support change between sigma 1 and 2 under the four-sigma rule. "
         "Fixed-workload error and one-process clean frame timing; no matched PT baseline.")
    result = dict(schema=f"falcor9-pruned-race-spatial6-angular2-{cutoff_mode}-v1", status="complete",
        scene="test_scenes/cornell_box.pyscene", dimensions=[1440, 2560],
        spatialSigma=6.0, angularSigmas=SIGMAS, viewCutoffs=cutoffs, guiding="None",
        initialTrees=1, rounds=3, jointNeighbors=6, seeds=SEEDS,
        reference=str(out / "reference-4096spp.exr"),
        referenceSha256=sha(out / "reference-4096spp.exr"),
        records=records, pairedVsSpatial6Angular1SameCutoff=paired_control,
        pairedVsSpatial6Angular1FixedTwo=paired_fixed,
        controlExactVsPriorFixedTwo=control_exact, caveat=caveat)
    write_json(out / "results.json", result)
    lines = [f"# Spatial sigma 6, angular sigma 2, {'fixed two-view' if fixed else 'four-sigma'} cutoff", "",
        "Cornell 1440×2560, one tree, six joint neighbors, three rounds, guiding/temporal reuse/repurposing off. Eight paired seeds, frozen 4096-SPP PT reference.", "",
        "| Spatial σ | Angular σ | View cutoff | MAPE | RMSE | relRMSE | Frame median (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        m = row["meanMetrics"]
        lines.append(f"| 6 | {row['sigma']:g} | {2 if fixed else 4 * row['sigma']:g} | {m['mape_subpixel']:.9f} | {m['rmse_subpixel']:.9f} | {m['relrmse_subpixel']:.9f} | {row['timingMs']['median']:.3f} |")
    lines += ["", "Paired change from the spatial-6/angular-1 control (negative is lower error):", "",
        "| Metric | Mean change | Relative change | Improved seeds |", "|---|---:|---:|---:|"]
    for key in METRICS:
        item = paired_control[key]
        lines.append(f"| {key} | {item['mean']:+.9f} | {item['percent']:+.3f}% | {item['improvedSeeds']}/8 |")
    lines += ["", f"Frame-time change: {paired_control['frameTimeDeltaMs']:+.3f} ms. " +
        ("Both variants have a two-view cutoff." if fixed else "Angular sigma 2 has an eight-view cutoff; sigma 1 has a four-view cutoff."),
        f"Control images identical to the earlier spatial-6/angular-1 fixed-two run: **{control_exact}**." if fixed else
        "The prior spatial-6/angular-1 fixed-two run is retained in results.json as context.",
        caveat, "Matched PT SPP must be measured for an equal-time comparison."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(cutoff_mode: str) -> None:
    original_shader = SOURCE.read_bytes()
    original_cpp = CPP.read_bytes()
    if (original_shader.count(OLD_SUPPORT) != 1 or original_cpp.count(OLD_VALIDATION) != 1
            or sha(SOURCE) != sha(SHADER)):
        raise RuntimeError("Expected original checked-in/deployed six-view shader")
    prior_variant_path = PRIOR_ANGULAR_FIXED if cutoff_mode == "fixed-two" else PRIOR_FOUR
    prior_four = read_json(PRIOR_FOUR / "results.json")
    prior_variant = read_json(prior_variant_path / "results.json")
    prior_fixed = read_json(PRIOR_FIXED / "results.json")
    if (prior_four["referenceSha256"] != prior_fixed["referenceSha256"]
            or prior_variant["referenceSha256"] != prior_fixed["referenceSha256"]
            or prior_four["seeds"] != SEEDS or prior_variant["seeds"] != SEEDS
            or prior_fixed["seeds"] != SEEDS):
        raise AssertionError("Saved reference or seed schedule differs")
    out = OUTPUTS[cutoff_mode] / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    for path in (WORKER, Path(__file__),
                 ROOT / "tests/light_field/run_ssat_spatial_sigma_sweep.py",
                 ROOT / "tests/light_field/run_ssat_angular_sigma_sweep.py",
                 ROOT / "tests/light_field/gris_1_tree_equal_time.py"):
        shutil.copy2(path, out / path.name)
    shutil.copy2(BASE / "calibration.json", out / "calibration.json")
    shutil.copy2(BASE / "reference-4096spp.exr", out / "reference-4096spp.exr")
    shutil.copy2(PRIOR_FIXED / "results.json", out / "prior-fixed-two.json")
    shutil.copy2(PRIOR_FOUR / "results.json", out / "prior-four-sigma.json")
    shutil.copy2(prior_variant_path / "results.json", out / "prior-matching-cutoff.json")
    shutil.copy2(SOURCE, out / "LFSSAT-original.slang")
    shutil.copy2(CPP, out / "LightField-original.cpp")
    write_json(out / "manifest.json", dict(status="running", output=str(out),
        createdUtc=datetime.now(timezone.utc).isoformat(), cutoffMode=cutoff_mode, seeds=SEEDS,
        originalShaderSha256=sha(SOURCE), originalCppSha256=sha(CPP),
        originalDeployedSha256=sha(SHADER), originalPluginSha256=sha(PLUGIN)))
    accepted = False
    try:
        SOURCE.write_bytes(original_shader.replace(OLD_SUPPORT, NEW_SUPPORT[cutoff_mode]))
        CPP.write_bytes(original_cpp.replace(OLD_VALIDATION, NEW_VALIDATION))
        build(out, cutoff_mode)
        shutil.copy2(SOURCE, out / f"LFSSAT-{cutoff_mode}.slang")
        shutil.copy2(CPP, out / f"LightField-{cutoff_mode}.cpp")
        prior_manifest = read_json(prior_variant_path / "manifest.json")
        if sha(SOURCE) != prior_manifest["variantShaderSha256"] or \
                sha(CPP) != prior_manifest["variantCppSha256"]:
            raise AssertionError("Temporary renderer differs from accepted matching-cutoff sweep")
        scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"),
            read_json(BASE / "results.json")["metricSchema"])
        settings = read_json(BASE / "quality/reuse/settings.json")
        records = []
        control_exact = None
        for sigma in SIGMAS:
            label = f"spatial-6-angular-{sigma:g}"
            row = run_variant(out, settings, sigma, axis="angular",
                              spatial_override=6.0, label_override=label)
            score(row, out, scorer)
            records.append(row)
            write_json(out / "progress.json", dict(completed=[x["sigma"] for x in records]))
            print("COMBINED_SIGMA_COMPLETE", sigma, row["timingMs"]["median"], flush=True)
            if cutoff_mode == "fixed-two" and sigma == 1.0:
                control_exact = all(np.array_equal(
                    read_rgb(out / label / f"sample-{i:02d}.PathTracer.color.0.exr"),
                    read_rgb(PRIOR_FIXED / label / f"sample-{i:02d}.PathTracer.color.0.exr"))
                    for i in range(len(SEEDS)))
                if not control_exact:
                    raise AssertionError("Spatial-6/angular-1 fixed-two control differs from accepted run")
        cameras = [read_json(out / x["label"] / "configuration.json")["camera"] for x in records]
        if cameras[0] != cameras[1] or cameras[0] != read_json(prior_variant_path / "sigma-1" / "configuration.json")["camera"]:
            raise AssertionError("Camera differs")
        report(out, records, prior_fixed, cutoff_mode, control_exact)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", choices=tuple(OUTPUTS), default="four-sigma")
    main(parser.parse_args().cutoff)

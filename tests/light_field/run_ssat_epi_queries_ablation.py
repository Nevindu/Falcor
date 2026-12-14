"""Paired SSAT EPI-query ablation at spatial sigma 6 and angular sigma 2.

Temporarily build 7, 9, and 13-family PrunedRace variants with the same
two-view per-family cutoff. Capture eight Cornell seeds, score against the
frozen PT reference, time clean frames, and restore all deployed sources.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics

import numpy as np

from gris_1_tree_equal_time import PrimaryScorer, read_rgb
from run_ssat_spatial_sigma_sweep import (
    ROOT, DEPLOY, SOURCE, SHADER, WORKER, BASE, SEEDS, METRICS,
    sha, write_json, read_json, build, run_variant,
)
from run_ssat_angular_sigma_sweep import CPP, PLUGIN, OLD_SUPPORT, NEW_SUPPORT, OLD_VALIDATION, NEW_VALIDATION


NEIGHBORS = ROOT / "Source/Modules/ReSTIRPathTracing/LFNeighbors.slang"
DEPLOYED_NEIGHBORS = DEPLOY / "shaders/ReSTIRPathTracing/LFNeighbors.slang"
STATS = ROOT / "Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp"
OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_epi_queries_ablation")
CONTROL = Path(r"D:\Falcor9-Benchmarks\ssat_spatial6_angular2_fixed_two\20261001T031659Z")
VARIANTS = (
    ("seven-unit", 7, 1.0, 3),
    ("nine-unit", 9, 1.0, 4),
    ("thirteen-half", 13, 0.5, 6),
)


def replace_exact(data: bytes, old: bytes, new: bytes, count: int = 1) -> bytes:
    actual = data.count(old)
    if actual != count:
        raise AssertionError(f"Expected {count} occurrences of {old!r}, found {actual}")
    return data.replace(old, new)


def variant_sources(original: dict[Path, bytes], families: int, step: float, center: int) -> dict[Path, bytes]:
    shader = replace_exact(original[SOURCE], OLD_SUPPORT, NEW_SUPPORT["fixed-two"])
    cpp = replace_exact(original[CPP], OLD_VALIDATION, NEW_VALIDATION)
    neighbors = original[NEIGHBORS]
    stats = original[STATS]
    if families != 7:
        n = str(families).encode()
        shader = replace_exact(shader, b"float3 centers[7]", b"float3 centers[" + n + b"]")
        shader = replace_exact(shader, b"int2 bases[7]", b"int2 bases[" + n + b"]")
        shader = replace_exact(shader, b"for (uint i = 0; i < 7; ++i)",
                               b"for (uint i = 0; i < " + n + b"; ++i)", 4)
        shader = replace_exact(shader, b"float angularWeights[7]", b"float angularWeights[" + n + b"]", 2)
        shader = replace_exact(shader, b"centers[3].y", b"centers[" + str(center).encode() + b"].y", 2)
        expression = (f"float du = float(int(i) - {center});" if step == 1.0 else
                      f"float du = (float(i) - {center}.f) * 0.5f;")
        shader = replace_exact(shader, b"float du = float(int(i) - 3);", expression.encode())
        neighbors = replace_exact(neighbors, b"for (uint query = 0; query < 7; ++query)",
                                  b"for (uint query = 0; query < " + n + b"; ++query)")
        neighbors = replace_exact(neighbors, b"uint masks[7]", b"uint masks[" + n + b"]")
        neighbors = replace_exact(neighbors, b"for (uint i = 0; i < 7; ++i)",
                                  b"for (uint i = 0; i < " + n + b"; ++i)", 3)
        neighbors = replace_exact(neighbors, b"float angularWeights[7]", b"float angularWeights[" + n + b"]")
        stats = replace_exact(stats, b"? 63u : 0u", b"? " + str(families * 9).encode() + b"u : 0u")
    return {SOURCE: shader, CPP: cpp, NEIGHBORS: neighbors, STATS: stats}


def score(row: dict, out: Path, scorer: PrimaryScorer) -> None:
    folder = out / row["label"]
    per_seed = []
    for index, seed in enumerate(SEEDS):
        path = folder / f"sample-{index:02d}.PathTracer.color.0.exr"
        per_seed.append(dict(seed=seed, image=path.name, sha256=sha(path), **scorer(read_rgb(path))))
    row["perSeed"] = per_seed
    row["meanMetrics"] = {key: float(statistics.mean(x[key] for x in per_seed)) for key in METRICS}
    row["timeErrorSquared"] = {key: row["timingMs"]["median"] * row["meanMetrics"][key] ** 2 for key in METRICS}


def paired(a: dict, b: dict) -> dict:
    result = {}
    for key in METRICS:
        changes = np.array([x[key] - y[key] for x, y in zip(a["perSeed"], b["perSeed"])])
        result[key] = dict(mean=float(changes.mean()), percent=float(100 * changes.mean() / b["meanMetrics"][key]),
                           improvedSeeds=int(np.count_nonzero(changes < 0)), values=changes.tolist())
    result["frameTimeDeltaMs"] = a["timingMs"]["median"] - b["timingMs"]["median"]
    return result


def main() -> None:
    paths = (SOURCE, CPP, NEIGHBORS, STATS)
    original = {path: path.read_bytes() for path in paths}
    if original[SOURCE].count(OLD_SUPPORT) != 1 or original[CPP].count(OLD_VALIDATION) != 1:
        raise RuntimeError("Expected original six-view source and PrunedRace validation")
    if sha(SOURCE) != sha(SHADER) or sha(NEIGHBORS) != sha(DEPLOYED_NEIGHBORS):
        raise RuntimeError("Source/deployed shaders differ before the ablation")
    control = read_json(CONTROL / "results.json")
    old = read_json(BASE / "results.json")
    if control["referenceSha256"] != old["referenceSha256"] or control["seeds"] != SEEDS:
        raise RuntimeError("Saved control reference or seeds differ")
    out = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    for path in (Path(__file__), WORKER, ROOT / "tests/light_field/run_ssat_spatial_sigma_sweep.py",
                 ROOT / "tests/light_field/run_ssat_angular_sigma_sweep.py",
                 ROOT / "tests/light_field/gris_1_tree_equal_time.py"):
        shutil.copy2(path, out / path.name)
    shutil.copy2(BASE / "calibration.json", out / "calibration.json")
    shutil.copy2(BASE / "reference-4096spp.exr", out / "reference-4096spp.exr")
    for path in paths:
        shutil.copy2(path, out / f"original-{path.name}")
    write_json(out / "manifest.json", dict(status="running", output=str(out), seeds=SEEDS,
        originalSources={path.name: sha(path) for path in paths}, originalPluginSha256=sha(PLUGIN)))
    scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"), old["metricSchema"])
    base_settings = read_json(BASE / "quality/reuse/settings.json")
    records = []
    accepted = False
    try:
        for label, families, step, center in VARIANTS:
            changed = variant_sources(original, families, step, center)
            for path in paths:
                path.write_bytes(changed[path])
            build(out, label)
            if sha(NEIGHBORS) != sha(DEPLOYED_NEIGHBORS):
                raise RuntimeError(f"Neighbor shader deployment failed for {label}")
            for path in paths:
                shutil.copy2(path, out / f"{label}-{path.name}")
            row = run_variant(out, base_settings, 2.0, axis="angular",
                              spatial_override=6.0, label_override=label)
            row.update(families=families, queryCount=families * 9, viewStep=step,
                       centerExtent=3.0 if families != 9 else 4.0, cutoffViews=2.0)
            score(row, out, scorer)
            records.append(row)
            write_json(out / "progress.json", dict(completed=[r["label"] for r in records]))
            print("EPI_QUERY_COMPLETE", label, row["timingMs"]["median"], row["meanMetrics"], flush=True)
            if label == "seven-unit":
                prior = control["records"][1]
                if prior["meanMetrics"] != row["meanMetrics"]:
                    raise AssertionError("Fresh seven-family control differs from saved sigma-6/angular-2 result")
                for index in range(len(SEEDS)):
                    name = f"sample-{index:02d}.PathTracer.color.0.exr"
                    if not np.array_equal(read_rgb(out / label / name), read_rgb(CONTROL / "spatial-6-angular-2" / name)):
                        raise AssertionError(f"Control image differs for seed {index}")
        baseline = records[0]
        for row in records:
            row["pairedVsSeven"] = paired(row, baseline)
        result = dict(schema="falcor9-pruned-race-epi-query-ablation-v1", status="complete",
            scene="test_scenes/cornell_box.pyscene", dimensions=[1440, 2560],
            spatialSigma=6.0, angularSigma=2.0, cutoffViews=2.0, initialTrees=1,
            rounds=3, jointNeighbors=6, guiding="None", seeds=SEEDS,
            reference=str(out / "reference-4096spp.exr"), referenceSha256=sha(out / "reference-4096spp.exr"),
            baselineExactVsSaved=True, records=records,
            caveat="Fixed-workload eight-seed ablation. Adding query families changes both gather support and summed geometry weights. No newly matched PT baseline.")
        write_json(out / "results.json", result)
        lines = ["# SSAT EPI-query ablation", "",
            "Cornell 1440×2560, one tree, three rounds, six joint neighbors, spatial sigma 6, angular sigma 2, two-view per-family cutoff. Eight paired seeds, frozen 4096-SPP PT reference. No guiding, temporal reuse, or repurposing.", "",
            "| EPI centers | Queries | MAPE | RMSE | relRMSE | Median time (ms) |",
            "|---|---:|---:|---:|---:|---:|"]
        for row in records:
            m = row["meanMetrics"]
            lines.append(f"| {row['label']} | {row['queryCount']} | {m['mape_subpixel']:.9f} | {m['rmse_subpixel']:.9f} | {m['relrmse_subpixel']:.9f} | {row['timingMs']['median']:.3f} |")
        lines += ["", "Paired change from seven centers (negative error means improvement):", "",
                  "| EPI centers | ΔMAPE | ΔRMSE | ΔrelRMSE | Improved seeds (MAPE/RMSE/relRMSE) | Δtime (ms) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in records[1:]:
            p = row["pairedVsSeven"]
            lines.append(f"| {row['label']} | {p['mape_subpixel']['mean']:+.9f} | {p['rmse_subpixel']['mean']:+.9f} | {p['relrmse_subpixel']['mean']:+.9f} | {p['mape_subpixel']['improvedSeeds']}/8, {p['rmse_subpixel']['improvedSeeds']}/8, {p['relrmse_subpixel']['improvedSeeds']}/8 | {p['frameTimeDeltaMs']:+.3f} |")
        lines += ["", "Adding families changes both candidate coverage and the summed selection weights. This compares the complete selection methods at fixed workload; a new matched PT search is needed for an equal-time claim.",
                  "The seven-center control reproduced the saved eight images exactly. All temporary source and deployed files were restored after the run."]
        (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        accepted = True
    finally:
        for path in paths:
            path.write_bytes(original[path])
        try:
            build(out, "restore-original")
            restored = all(path.read_bytes() == original[path] for path in paths) and \
                sha(SOURCE) == sha(SHADER) and sha(NEIGHBORS) == sha(DEPLOYED_NEIGHBORS)
        except BaseException as error:
            restored = False
            (out / "restore-failure.txt").write_text(repr(error), encoding="utf-8")
        manifest = read_json(out / "manifest.json")
        manifest.update(status="accepted" if accepted and restored else "partial", restored=restored,
            finalSources={path.name: sha(path) for path in paths}, finalPluginSha256=sha(PLUGIN),
            finishedUtc=datetime.now(timezone.utc).isoformat())
        write_json(out / "manifest.json", manifest)
    if not restored:
        raise RuntimeError(f"Original renderer was not restored: {out}")
    print("ACCEPTED", out, flush=True)


if __name__ == "__main__":
    main()

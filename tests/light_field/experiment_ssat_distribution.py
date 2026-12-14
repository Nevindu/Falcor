"""Controlled SSAT coverage/weight ablation in an isolated renderer copy.

Keep seven angular families and radius-one horizontal masks. Compare the
baseline against a vertical stencil at -3,0,3 and a target-view Gaussian prior.
All raw captures, source variants and frozen metric schema are retained on D:.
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
from run_ssat_spatial_sigma_sweep import ROOT, DEPLOY, SOURCE, SHADER, WORKER, BASE, SEEDS, METRICS, sha, read_json, write_json

NEIGHBORS = ROOT / "Source/Modules/ReSTIRPathTracing/LFNeighbors.slang"
DEPLOY_NEIGHBORS = DEPLOY / "shaders/ReSTIRPathTracing/LFNeighbors.slang"
OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_distribution_ablation")
VARIANTS = ("baseline", "target_view_prior", "wide_vertical", "wide_vertical_prior")


def replace_exact(data, old, new, count):
    if data.count(old) != count:
        raise AssertionError(f"Expected {count} occurrences of {old!r}, got {data.count(old)}")
    return data.replace(old, new)


def variant_source(original, neighbors, name):
    s, n = original, neighbors
    if "prior" in name:
        # sigma=2 target-relative prior, distinct from the .5 family-relative width.
        s = replace_exact(s, b"float wa = exp(-angular * angular);",
            b"float targetAngular = (candidate.z - centers[3].z) / 2.f;\n"
            b"        float wa = exp(-angular * angular) * exp(-targetAngular * targetAngular);", 3)
    if "wide_vertical" in name:
        s = replace_exact(s, b"all(abs(pixel - bases[query]) <= int(radius + 1u))",
            b"abs(pixel.x - bases[query].x) <= int(radius + 1u) && abs(pixel.y - bases[query].y) <= int(radius + 3u)", 1)
        s = replace_exact(s, b"abs(y - bases[query].y) > 2", b"abs(y - bases[query].y) > 4", 1)
        s = replace_exact(s, b"pixel.y - bases[i].y - d", b"pixel.y - bases[i].y - 3 * d", 2)
        s = replace_exact(s, b"centers[i].y + float(d)", b"centers[i].y + float(3 * d)", 2)
        s = replace_exact(s, b"y - baseY - d", b"y - baseY - 3 * d", 1)
        s = replace_exact(s, b"centers[3].y + float(d)", b"centers[3].y + float(3 * d)", 1)
        n = replace_exact(n, b"max(0, targetY - 2); y <= min(int(lf.params.frameDim.y) - 1, targetY + 2)",
            b"max(0, targetY - 4); y <= min(int(lf.params.frameDim.y) - 1, targetY + 4)", 1)
        n = replace_exact(n, b"abs(y - queries.bases[previous].y) > 2", b"abs(y - queries.bases[previous].y) > 4", 1)
    return s, n


def run(out, name, base):
    folder = out / name
    folder.mkdir()
    cfg = copy.deepcopy(base)
    cfg.update(mode="Weighted", rounds=3, initialTrees=1, referenceSPP=0, seeds=SEEDS,
        qualityProfile=False, unprofiledTiming=True, timingWarmup=24, timingFrames=16,
        lightFieldOverrides=dict(ssatSpatialSigma=3., ssatAngularSigma=.5,
            ssatCompatibility="None", neighborDiagnosticSamples=8192,
            ssatSampler="PrunedRace", ssatGatherRadius=1, jointPoolBuilder="SSAT",
            neighbors="JointSpatioAngular", spatialNeighbors=3, angularNeighbors=3,
            repurposing=False, reuseSchedule="Direct", measureReuseSuccess=False, profileReuseStages=False))
    cfg["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(out / "calibration.json")
    write_json(folder / "settings.json", cfg)
    env = {k:v for k,v in os.environ.items() if not k.startswith("LF_")}
    env.update(LF_QUALITY_OUTPUT=str(folder), LF_QUALITY_SETTINGS=str(folder / "settings.json"), PYTHONDONTWRITEBYTECODE="1")
    with (folder / "process.log").open("w") as log:
        r = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12", "--script", str(out / WORKER.name)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    if r.returncode or not read_json(folder / "completion.json")["complete"]:
        raise RuntimeError(f"Renderer failed: {folder}")
    actual = read_json(folder / "effective-properties.json")["lightFieldOptions"]
    if any(actual.get(k) != v for k,v in cfg["lightFieldOverrides"].items()):
        raise AssertionError("Effective options differ")
    if read_json(folder / "timing-effective-properties.json")["lightFieldOptions"]["neighborDiagnosticSamples"] != 0:
        raise AssertionError("Timing has diagnostic enabled")
    samples = read_json(folder / "samples.json")
    if [x["seed"] for x in samples] != SEEDS:
        raise AssertionError("Seed schedule differs")
    times = read_json(folder / "unprofiled-timings.json")["wallSamplesMs"]
    if len(times) != 16 or not np.all(np.isfinite(times)):
        raise AssertionError("Invalid timing")
    return dict(name=name, timingMs=dict(median=float(statistics.median(times)), samples=times))


def main():
    global DEPLOY, SOURCE, NEIGHBORS
    original, neighbors = SOURCE.read_bytes(), NEIGHBORS.read_bytes()
    if sha(SOURCE) != sha(SHADER) or sha(NEIGHBORS) != sha(DEPLOY_NEIGHBORS):
        raise AssertionError("Source/deployed shader mismatch")
    if b"phase - 6.f / views" not in original:
        raise AssertionError("Wait for other experiments to restore the six-view baseline")
    out = OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    print("OUTPUT", out, flush=True)
    for path in (WORKER, Path(__file__), ROOT / "tests/light_field/gris_1_tree_equal_time.py"):
        shutil.copy2(path, out / path.name)
    for path in (SOURCE, NEIGHBORS):
        shutil.copy2(path, out / (path.stem + "-original.slang"))
    source_hashes = {str(path):sha(path) for path in (SOURCE, NEIGHBORS)}
    runtime = out / "runtime"
    shutil.copytree(DEPLOY, runtime, ignore=shutil.ignore_patterns("*.pdb", "*.lib", "*.exp", "__pycache__", "*.log"))
    DEPLOY = runtime
    SOURCE = runtime / "shaders/ReSTIRPathTracing/LFSSAT.slang"
    NEIGHBORS = runtime / "shaders/ReSTIRPathTracing/LFNeighbors.slang"
    shutil.copy2(BASE / "calibration.json", out / "calibration.json")
    old = read_json(BASE / "results.json")
    reference = BASE / "reference-4096spp.exr"
    write_json(out / "metric-schema.json", old["metricSchema"])
    write_json(out / "manifest.json", dict(status="running", reference=str(reference), referenceSha256=sha(reference), seeds=SEEDS))
    base = read_json(BASE / "quality/reuse/settings.json")
    scorer = PrimaryScorer(read_rgb(reference), old["metricSchema"])
    records = []
    accepted = False
    try:
        for name in VARIANTS:
            s, n = variant_source(original, neighbors, name)
            SOURCE.write_bytes(s)
            NEIGHBORS.write_bytes(n)
            (out / f"LFSSAT-{name}.slang").write_bytes(s)
            (out / f"LFNeighbors-{name}.slang").write_bytes(n)
            before = (sha(SOURCE), sha(NEIGHBORS), sha(DEPLOY / "plugins/PathTracer.dll"))
            row = run(out, name, base)
            if before != (sha(SOURCE), sha(NEIGHBORS), sha(DEPLOY / "plugins/PathTracer.dll")):
                raise RuntimeError("Renderer changed during capture")
            row["perSeed"] = [dict(seed=seed, **scorer(read_rgb(out / name / f"sample-{i:02d}.PathTracer.color.0.exr"))) for i,seed in enumerate(SEEDS)]
            row["meanMetrics"] = {k:float(statistics.mean(x[k] for x in row["perSeed"])) for k in METRICS}
            records.append(row)
            for metric in METRICS:
                delta = np.array([x[metric]-b[metric] for x,b in zip(row["perSeed"], records[0]["perSeed"])])
                row.setdefault("pairedVsBaseline", {})[metric] = dict(mean=float(delta.mean()),
                    percent=float(100*delta.mean()/records[0]["meanMetrics"][metric]),
                    standardError=float(delta.std(ddof=1)/np.sqrt(len(delta))), improvedSeeds=int((delta<0).sum()))
            write_json(out / "results.json", dict(records=records, seeds=SEEDS, referenceSha256=sha(reference)))
            print("COMPLETE", name, row["meanMetrics"], row["timingMs"]["median"], flush=True)
        accepted = True
    finally:
        SOURCE.write_bytes(original)
        NEIGHBORS.write_bytes(neighbors)
        restored = SOURCE.read_bytes() == original and NEIGHBORS.read_bytes() == neighbors
        manifest = read_json(out / "manifest.json")
        manifest.update(status="accepted" if accepted and restored else "partial", isolatedRuntimeRestored=restored,
            sharedSourceHashesUnchanged=all(sha(Path(path)) == digest for path,digest in source_hashes.items()), runtime=str(runtime))
        write_json(out / "manifest.json", manifest)
    print("ACCEPTED", out, flush=True)


if __name__ == "__main__":
    main()

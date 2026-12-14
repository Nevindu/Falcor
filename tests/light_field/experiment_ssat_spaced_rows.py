"""Extend an accepted isolated distribution experiment with five stretched rows.

The five rows move from {-2,-1,0,1,2} to {-4,-2,0,2,4}. Vertical kernel
coordinates stretch by two; horizontal masks and seven view centers stay fixed.
This preserves the number of row iterations. Shared renderer files are untouched.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import statistics

import numpy as np

import experiment_ssat_distribution as experiment
from experiment_ssat_distribution import replace_exact, run
from run_ssat_spatial_sigma_sweep import SEEDS, METRICS, read_json, write_json
from gris_1_tree_equal_time import PrimaryScorer, read_rgb


def spaced_sources(s, n):
    s = replace_exact(s, b"all(abs(pixel - bases[query]) <= int(radius + 1u))",
        b"abs(pixel.x - bases[query].x) <= int(radius + 1u) && abs(pixel.y - bases[query].y) <= 2 * int(radius + 1u) && (pixel.y - bases[query].y) % 2 == 0", 1)
    s = replace_exact(s, b"abs(y - bases[query].y) > 2",
        b"(abs(y - bases[query].y) > 4 || (y - bases[query].y) % 2 != 0)", 1)
    s = replace_exact(s, b"abs(pixel.y - bases[i].y - d) <= int(radius)",
        b"abs(pixel.y - bases[i].y - 2 * d) <= 2 * int(radius)", 2)
    s = replace_exact(s, b"(candidate.y - (centers[i].y + float(d))) / spatialSigma",
        b"(candidate.y - (centers[i].y + float(2 * d))) / (2.f * spatialSigma)", 2)
    s = replace_exact(s, b"abs(y - baseY - d) <= int(radius)",
        b"abs(y - baseY - 2 * d) <= 2 * int(radius)", 1)
    s = replace_exact(s, b"(float(y) - (centers[3].y + float(d))) / spatialSigma",
        b"(float(y) - (centers[3].y + float(2 * d))) / (2.f * spatialSigma)", 1)
    n = replace_exact(n, b"for (int y = max(0, targetY - 2); y <= min(int(lf.params.frameDim.y) - 1, targetY + 2); ++y)",
        b"for (int y = max(0, targetY / 2 - 2) * 2 + targetY % 2; y <= min(int(lf.params.frameDim.y) - 1, targetY + 4); y += 2)", 1)
    n = replace_exact(n, b"abs(y - queries.bases[previous].y) > 2", b"abs(y - queries.bases[previous].y) > 4", 1)
    n = replace_exact(n, b"int extent = int(ssatGatherRadius + 1u);",
        b"int2 extent = int2(ssatGatherRadius + 1u, 2u * (ssatGatherRadius + 1u));", 1)
    return s,n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    args = p.parse_args()
    out = args.run
    manifest = read_json(out / "manifest.json")
    if manifest["status"] != "accepted":
        raise RuntimeError("Wait for the isolated experiment to complete")
    original = (out / "LFSSAT-original.slang").read_bytes()
    neighbors = (out / "LFNeighbors-original.slang").read_bytes()
    runtime = out / "runtime"
    experiment.DEPLOY = runtime
    source = runtime / "shaders/ReSTIRPathTracing/LFSSAT.slang"
    neighborhood = runtime / "shaders/ReSTIRPathTracing/LFNeighbors.slang"
    if source.read_bytes() != original or neighborhood.read_bytes() != neighbors:
        raise AssertionError("Isolated runtime has not been restored")
    s,n = spaced_sources(original,neighbors)
    (out / "LFSSAT-spaced_rows.slang").write_bytes(s)
    (out / "LFNeighbors-spaced_rows.slang").write_bytes(n)
    shutil.copy2(Path(__file__),out / Path(__file__).name)
    result = read_json(out / "results.json")
    baseline = result["records"][0]
    name = "spaced_rows"
    manifest["extensionStatus"] = "running"
    write_json(out / "manifest.json",manifest)
    success = False
    try:
        source.write_bytes(s)
        neighborhood.write_bytes(n)
        row = run(out,name,read_json(out / "baseline/settings.json"))
        if source.read_bytes() != s or neighborhood.read_bytes() != n:
            raise AssertionError("Isolated shader changed during capture")
        scorer = PrimaryScorer(read_rgb(Path(manifest["reference"])),read_json(out / "metric-schema.json"))
        row["perSeed"] = [dict(seed=seed, **scorer(read_rgb(out / name / f"sample-{i:02d}.PathTracer.color.0.exr"))) for i,seed in enumerate(SEEDS)]
        row["meanMetrics"] = {k:float(statistics.mean(x[k] for x in row["perSeed"])) for k in METRICS}
        row["pairedVsBaseline"] = {}
        for k in METRICS:
            d = np.array([a[k]-b[k] for a,b in zip(row["perSeed"],baseline["perSeed"])])
            row["pairedVsBaseline"][k] = dict(mean=float(d.mean()), percent=float(d.mean()/baseline["meanMetrics"][k]*100),
                standardError=float(d.std(ddof=1)/np.sqrt(len(d))), improvedSeeds=int((d<0).sum()))
        result["records"].append(row)
        write_json(out / "results.json",result)
        success = True
        print("COMPLETE",name,row["meanMetrics"],row["timingMs"]["median"],flush=True)
    finally:
        source.write_bytes(original)
        neighborhood.write_bytes(neighbors)
        manifest["extensionStatus"] = "accepted" if success else "partial"
        manifest["isolatedRuntimeRestored"] = source.read_bytes() == original and neighborhood.read_bytes() == neighbors
        write_json(out / "manifest.json",manifest)


if __name__ == "__main__":
    main()

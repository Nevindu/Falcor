"""Fixed-weight row coverage and per-round moving-window experiments.

Uses a copy of the accepted distribution experiment's runtime. Shared renderer
sources/deployment are never written. The four W9 variants have byte-identical
LFSSAT kernels and unchanged per-candidate/per-round race keys. Only candidate
eligibility differs. Run GPU oracles before native quality/timing captures.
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

from experiment_ssat_distribution import replace_exact
from gris_1_tree_equal_time import PrimaryScorer, read_rgb
from run_ssat_spatial_sigma_sweep import ROOT, SEEDS, METRICS, read_json, write_json, sha

PREVIOUS = Path(r"D:\Falcor9-Benchmarks\ssat_distribution_ablation\20261001T052002Z")
OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_fixed_weight_coverage")
NAMES = ("original", "fixed5", "fixed7", "fixed9", "moving5")

ORDER = b"""
// Independent geometry-selection stream. Does not advance transport/race RNG.
uint3 lfCoverageOrder(uint target, uint seed)
{
    uint h = target ^ (seed * 0x9e3779b9u) ^ 0x524f5753u;
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    uint permutation = h % 6u;
    uint a = permutation / 2u;
    uint b = (a + 1u + (permutation & 1u)) % 3u;
    return uint3(a, b, 3u - a - b);
}
"""


def sources(original: bytes, neighbors: bytes, wide: bytes, wide_neighbors: bytes, name: str):
    if name == "original":
        return original, neighbors
    moving = name == "moving5"
    extent = 4 if moving else (int(name[-1]) - 1) // 2
    n = wide_neighbors
    helper = ORDER + (b"""
bool lfCoverageEligible(int dy, uint3 order, uint round)
{
    int center = 2 * (int(order[round % 3u]) - 1);
    return abs(dy - center) <= 2;
}
""" if moving else f"""
bool lfCoverageEligible(int dy, uint3 order, uint round)
{{
    return abs(dy) <= {extent};
}}
""".encode())
    n = replace_exact(n, b"struct LFNeighborhood", helper + b"\nstruct LFNeighborhood", 1)
    # Only the two SSAT builders use this exact initialization string.
    initialization = b"queries.initialize(lf, coordinate(id), shear, ssatGatherRadius, ssatSpatialSigma, ssatAngularSigma);"
    n = replace_exact(n, initialization, initialization + b"\n        uint3 coverageOrder = lfCoverageOrder(id, selectionSeed);", 2)
    # Exhaustive oracle always enumerates all nine rows, then applies eligibility
    # independently per round. Kernels themselves retain full W9 support.
    n = replace_exact(n, b"int extent = int(ssatGatherRadius + 1u);",
        b"int2 extent = int2(ssatGatherRadius + 1u, ssatGatherRadius + 3u);", 1)
    n = replace_exact(n, b"pool.insert(candidate, float2(w));",
        b"[unroll] for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)\n"
        b"                        if (lfCoverageEligible(y - int(lf.pixel(id).y), coverageOrder, round))\n"
        b"                            pool.rounds[round].insert(candidate, w);", 1)
    # The non-multiround branch is a one-window oracle, for completeness.
    n = replace_exact(n, b"                    pool.insert(candidate, w);",
        b"                    if (lfCoverageEligible(y - int(lf.pixel(id).y), coverageOrder, 0u)) pool.insert(candidate, w);", 1)
    n = replace_exact(n, b"max(0, targetY - 4); y <= min(int(lf.params.frameDim.y) - 1, targetY + 4)",
        f"max(0, targetY - {extent}); y <= min(int(lf.params.frameDim.y) - 1, targetY + {extent})".encode(), 1)
    row_start = b"            float wy = queries.horizontalShearRowWeight(y);"
    if moving:
        n = replace_exact(n, row_start, b"""#if LF_WEIGHTED_MULTIROUND
            uint eligibleRounds = 0u;
            [unroll] for (uint round = 0; round < LF_WEIGHTED_ROUNDS; ++round)
                if (lfCoverageEligible(y - targetY, coverageOrder, round)) eligibleRounds |= 1u << round;
            if (eligibleRounds == 0u) continue;
#else
            if (!lfCoverageEligible(y - targetY, coverageOrder, 0u)) continue;
#endif
""" + row_start, 1)
        n = replace_exact(n, b"                    float e = lfWeightedNeighborNumerator(candidate, id, pool.rounds[round].seed);",
            b"                    if ((eligibleRounds & (1u << round)) == 0u) continue;\n"
            b"                    float e = lfWeightedNeighborNumerator(candidate, id, pool.rounds[round].seed);", 1)
    return wide, n


def oracle_shader(test: bytes, name: str):
    if name == "original":
        return test
    test = test.replace(b"\r\n", b"\n")
    test = test.replace(b"queries.bases[family] - 2", b"queries.bases[family] - int2(2, 4)")
    test = test.replace(b"queries.bases[family] + 2", b"queries.bases[family] + int2(2, 4)")
    # In addition to full-enumeration equality, verify the window contract on
    # every selected ID. Check all three windows form a permutation.
    check = b"""
    uint3 order = lfCoverageOrder(id, n.selectionSeed);
    errors.w += any(order > 2u) || order.x == order.y || order.x == order.z || order.y == order.z ? 1u : 0u;
"""
    marker = b"    LFJointPool b = n.buildJointPoolSSATReference(id, shear);\n    uint4 errors = 0;"
    test = replace_exact(test, marker, marker + check, 1)
    test = replace_exact(test, b"            errors.y += idsA[s] != idsB[s] ? 1u : 0u;",
        b"            errors.y += idsA[s] != idsB[s] ? 1u : 0u;\n"
        b"            if (idsA[s] != kLFInvalid)\n"
        b"                errors.w += !lfCoverageEligible(int(n.lf.pixel(idsA[s]).y) - int(n.lf.pixel(id).y), order, r) ? 1u : 0u;", 1)
    return test


def idle_gpu():
    # Prevent the concurrent GPU timings that invalidated a previous attempt.
    query = "Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"
    p = subprocess.run(["powershell", "-NoProfile", "-Command", query],capture_output=True,text=True)
    if p.stdout.strip():
        raise RuntimeError("Another Mogwai/FalcorTest process is active: " + p.stdout.strip())


def invoke(runtime, folder, worker, cfg):
    idle_gpu()
    folder.mkdir()
    write_json(folder / "settings.json", cfg)
    env = {k:v for k,v in os.environ.items() if not k.startswith("LF_")}
    env.update(LF_QUALITY_OUTPUT=str(folder), LF_QUALITY_SETTINGS=str(folder / "settings.json"), PYTHONDONTWRITEBYTECODE="1")
    with (folder / "process.log").open("w") as log:
        r = subprocess.run([str(runtime / "Mogwai.exe"),"--headless","--device-type","d3d12","--script",str(worker)],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
    if r.returncode or not (folder / "completion.json").exists() or not read_json(folder / "completion.json")["complete"]:
        raise RuntimeError(f"Renderer failed: {folder}")
    options = read_json(folder / "effective-properties.json")
    for k,v in cfg["lightFieldOverrides"].items():
        if options["lightFieldOptions"].get(k) != v:
            raise AssertionError(f"Effective option differs: {k}")
    if options["samplesPerPixel"] != 1 or options["reSTIRPathTracingOptions"]["useTemporalResampling"]:
        raise AssertionError("Wrong initial/temporal workload")
    timing_properties = folder / "timing-effective-properties.json"
    if timing_properties.exists():
        assert read_json(timing_properties)["lightFieldOptions"]["neighborDiagnosticSamples"] == 0
    else:
        assert cfg["lightFieldOverrides"]["neighborDiagnosticSamples"] == 0
    wall = read_json(folder / "unprofiled-timings.json")["wallSamplesMs"]
    assert len(wall) == 16 and np.all(np.isfinite(wall))
    return dict(median=float(statistics.median(wall)), samples=wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",type=Path)
    args = parser.parse_args()
    idle_gpu()
    out = args.resume or args.output or OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.resume:
        manifest = read_json(out / "manifest.json")
    else:
        out.mkdir(parents=True,exist_ok=False)
        for name in ("LFSSAT-original.slang","LFNeighbors-original.slang","LFSSAT-wide_vertical.slang","LFNeighbors-wide_vertical.slang","calibration.json","metric-schema.json"):
            shutil.copy2(PREVIOUS / name,out / name)
        shutil.copytree(PREVIOUS / "runtime",out / "runtime",ignore=shutil.ignore_patterns("*.log","*.pdb","*.lib","*.exp","__pycache__"))
        helpers = out / "tools"
        helpers.mkdir()
        for name in (Path(__file__).name,"render_selection_quality.py","gris_1_tree_equal_time.py","run_ssat_spatial_sigma_sweep.py","experiment_ssat_distribution.py"):
            shutil.copy2(ROOT / "tests/light_field" / name,helpers / name)
        old_manifest = read_json(PREVIOUS / "manifest.json")
        manifest = dict(status="running",createdUtc=datetime.now(timezone.utc).isoformat(),names=NAMES,
            reference=old_manifest["reference"],referenceSha256=old_manifest["referenceSha256"],seeds=SEEDS,
            sharedHashes={str(p):sha(p) for p in (ROOT/"Source/Modules/ReSTIRPathTracing/LFSSAT.slang",ROOT/"Source/Modules/ReSTIRPathTracing/LFNeighbors.slang")})
        write_json(out / "manifest.json",manifest)
    print("OUTPUT",out,flush=True)
    runtime = out / "runtime"
    source = runtime / "shaders/ReSTIRPathTracing/LFSSAT.slang"
    neighborhood = runtime / "shaders/ReSTIRPathTracing/LFNeighbors.slang"
    test = runtime / "shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang"
    original = (out / "LFSSAT-original.slang").read_bytes()
    neighbors = (out / "LFNeighbors-original.slang").read_bytes()
    wide = (out / "LFSSAT-wide_vertical.slang").read_bytes()
    wide_neighbors = (out / "LFNeighbors-wide_vertical.slang").read_bytes()
    test_original = (PREVIOUS / "runtime/shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang").read_bytes()
    variants = {name:sources(original,neighbors,wide,wide_neighbors,name) for name in NAMES}
    assert len({hashlib.sha256(variants[name][0]).hexdigest() for name in NAMES if name != "original"}) == 1
    for name,(s,n) in variants.items():
        (out / f"LFSSAT-{name}.slang").write_bytes(s)
        (out / f"LFNeighbors-{name}.slang").write_bytes(n)
    worker = out / "tools/render_selection_quality.py"
    base = read_json(PREVIOUS / "baseline/settings.json")
    base["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(out / "calibration.json")
    scorer = PrimaryScorer(read_rgb(Path(manifest["reference"])),read_json(out / "metric-schema.json"))
    assert sha(Path(manifest["reference"])) == manifest["referenceSha256"]
    results = read_json(out / "results.json") if (out / "results.json").exists() else dict(records=[],oracles=[],seeds=SEEDS)
    success = False
    try:
        for name in NAMES:
            if any(x["name"] == name for x in results["oracles"]):
                continue
            idle_gpu()
            s,n = variants[name]
            source.write_bytes(s); neighborhood.write_bytes(n)
            test.write_bytes(oracle_shader(test_original,name))
            with (out / f"oracle-{name}.log").open("w") as log:
                r = subprocess.run([str(runtime/"FalcorTest.exe"),"--device-type","d3d12","--test-case","LightFieldSSATPruned"],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=300)
            log = (out / f"oracle-{name}.log").read_text(errors="replace")
            if r.returncode or "[  PASSED  ] 1 test." not in log:
                raise RuntimeError(f"Oracle failed: {name}")
            results["oracles"].append(dict(name=name,passed=True))
            write_json(out / "results.json",results)
            print("ORACLE",name,"passed",flush=True)
        test.write_bytes(test_original)
        for name in NAMES:
            if any(x["name"] == name for x in results["records"]):
                continue
            source.write_bytes(variants[name][0]); neighborhood.write_bytes(variants[name][1])
            cfg = json.loads(json.dumps(base))
            folder = out / name
            timing = invoke(runtime,folder,worker,cfg)
            samples = read_json(folder / "samples.json")
            assert [x["seed"] for x in samples] == SEEDS
            row = dict(name=name,timingProcesses=[timing],perSeed=[])
            for index,seed in enumerate(SEEDS):
                image = folder / f"sample-{index:02d}.PathTracer.color.0.exr"
                row["perSeed"].append(dict(seed=seed,image=image.name,sha256=sha(image),**scorer(read_rgb(image))))
            row["meanMetrics"] = {k:float(statistics.mean(x[k] for x in row["perSeed"])) for k in METRICS}
            if name in ("original","fixed9"):
                prior = "baseline" if name == "original" else "wide_vertical"
                for index in range(8):
                    path = f"sample-{index:02d}.PathTracer.color.0.exr"
                    assert np.array_equal(read_rgb(folder/path),read_rgb(PREVIOUS/prior/path)), f"Historical HDR mismatch: {name} {index}"
                    assert (folder/f"seed-{index:02d}.u32").read_bytes() == (PREVIOUS/prior/f"seed-{index:02d}.u32").read_bytes()
                row["historicalHDRAndSelectedIDsBitwiseEqual"] = True
            results["records"].append(row)
            write_json(out / "results.json",results)
            print("QUALITY",name,row["meanMetrics"],timing["median"],flush=True)
        # Two more timing-only processes in different orders, after compilation.
        for batch, order in enumerate((tuple(reversed(NAMES)),("fixed7","original","moving5","fixed9","fixed5")),1):
            for name in order:
                row = next(r for r in results["records"] if r["name"] == name)
                if len(row["timingProcesses"]) > batch:
                    continue
                source.write_bytes(variants[name][0]); neighborhood.write_bytes(variants[name][1])
                cfg = json.loads(json.dumps(base))
                cfg["seeds"] = []
                cfg["lightFieldOverrides"]["neighborDiagnosticSamples"] = 0
                timing = invoke(runtime,out/f"timing-{batch}-{name}",worker,cfg)
                row["timingProcesses"].append(timing)
                write_json(out / "results.json",results)
                print("TIMING",batch,name,timing["median"],flush=True)
        for row in results["records"]:
            row["medianMs"] = float(statistics.median(x["median"] for x in row["timingProcesses"]))
            row["paired"] = {}
            for control in ("original","fixed5","fixed9"):
                b = next(r for r in results["records"] if r["name"]==control)
                row["paired"][control] = {}
                for k in METRICS:
                    d = np.array([a[k]-c[k] for a,c in zip(row["perSeed"],b["perSeed"])])
                    row["paired"][control][k] = dict(mean=float(d.mean()),percent=float(100*d.mean()/b["meanMetrics"][k]),
                        standardError=float(d.std(ddof=1)/np.sqrt(8)),improvedSeeds=int(np.sum(d<0)),values=d.tolist())
        write_json(out / "results.json",results)
        success = True
    finally:
        source.write_bytes(original); neighborhood.write_bytes(neighbors); test.write_bytes(test_original)
        manifest.update(status="accepted" if success else "partial",finishedUtc=datetime.now(timezone.utc).isoformat(),
            isolatedRuntimeRestored=source.read_bytes()==original and neighborhood.read_bytes()==neighbors and test.read_bytes()==test_original,
            sharedSourcesUnchanged=all(sha(Path(p))==digest for p,digest in manifest["sharedHashes"].items()))
        write_json(out / "manifest.json",manifest)
    print("ACCEPTED",out,flush=True)


if __name__ == "__main__":
    main()

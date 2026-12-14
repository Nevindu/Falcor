"""Native eight-seed full-coverage X/Y spacing comparison, isolated on D:."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics
import subprocess

import numpy as np

from experiment_ssat_coverage import idle_gpu, invoke
from experiment_ssat_coverage_optimizations import replace, profile
from run_ssat_spatial_sigma_sweep import ROOT, SEEDS, METRICS, sha, read_json, write_json
from gris_1_tree_equal_time import PrimaryScorer, read_rgb
from analyze_ssat_coverage import selected_summary

BASE = Path(r"D:\Falcor9-Benchmarks\ssat_sigma6_angular2_cutoff2_coverage\20261001T094054Z")
NAMES = ("full_x1_y3", "full_x3_y3")
LABELS = dict(full_x1_y3="Full: X ±1, Y ±3", full_x3_y3="Full: X ±3, Y ±3")


def variants(out):
    source = (BASE / "LFSSAT-fixed5.slang").read_text()
    neighbors = (BASE / "LFNeighbors-fixed5.slang").read_text()
    oracle = (BASE / "Oracle-fixed5.slang").read_text()
    neighbors = replace(neighbors, "return abs(dy) <= 2;", "return abs(dy) <= 4;")
    neighbors = replace(neighbors, "max(0, targetY - 2); y <= min(int(lf.params.frameDim.y) - 1, targetY + 2)",
        "max(0, targetY - 4); y <= min(int(lf.params.frameDim.y) - 1, targetY + 4)")
    for name in NAMES:
        s, n, t = source, neighbors, oracle
        if name == "full_x3_y3":
            s = replace(s, "// 3x3 unit-pixel spatial offsets at seven unit-view offsets (-3..3).",
                "// X/Y offsets {-3,0,3}, radius-one gathers, seven view offsets {-3..3}.")
            s = replace(s, "float pad = float(radius + 2u);", "float pad = float(radius + 4u);")
            s = replace(s, "// Union of nine (2r+1)^2 pixel windows centered on floor(query)+(-1..1)^2.",
                "// Radius-one windows at {-3,0,3} tile a contiguous nine-column/nine-row support.")
            s = replace(s, "abs(pixel.x - bases[query].x) <= int(radius + 1u)",
                "abs(pixel.x - bases[query].x) <= int(radius + 3u)")
            s = replace(s, "pixel.x - bases[i].x - d", "pixel.x - bases[i].x - 3 * d", 3)
            s = replace(s, "centers[i].x + float(d)", "centers[i].x + float(3 * d)", 3)
            s = replace(s, "uint terms = uint(3 - abs(pixel.x - bases[i].x));",
                "// The three radius-one windows are disjoint and tile all nine columns.\n            uint terms = 1u;")
            for index in ("query", "i"):
                for sign in ("-", "+"):
                    s = replace(s, f"bases[{index}].x {sign} 2", f"bases[{index}].x {sign} 4")
            # A nine-column gather can span THREE raw lens periods. There are
            # at most two nonempty cutoff-2 runs (27 addresses < 2*pitch-band).
            # Compact surviving runs; never simply discard the third period.
            a = s.index("        for (int part = 0; part < 2 && first + part <= last; ++part)")
            b = s.index("        return ranges;", a)
            s = s[:a] + """        int part = 0;
        for (int m = first; m <= last; ++m)
        {
            int a = max(lo, int(ceil(pitch * (float(m) + support.x) - b - 0.03125f)));
            int z = min(hi, int(floor(pitch * (float(m) + support.y) - b + 0.03125f)));
            if (part != 0) a = max(a, ranges.y + 1);
            if (a > z) continue;
            if (part == 0) ranges.xy = int2(a, z); else ranges.zw = int2(a, z);
            ++part;
        }
""" + s[b:]
            s = s.replace("Keep both possible periods; never wrap angular U.", "Visit every intersected period; never wrap angular U.")
            n = replace(n, "// Pruned SSAT uses radius one, so a query's five pixel columns occupy exactly\n// 15 physical-subpixel addresses.",
                "// Experimental full XY3 support has nine columns: 27 physical-subpixel addresses.")
            n = replace(n, "min(last - base, 14)", "min(last - base, 26)")
            n = replace(n, "int2(ssatGatherRadius + 1u, ssatGatherRadius + 3u)",
                "int2(ssatGatherRadius + 3u, ssatGatherRadius + 3u)")
            a = n.index("    LFJointPool buildJointPoolSSATPruned(")
            b = n.index("    LFJointPool buildJointPoolSSAT(uint", a)
            body = n[a:b]
            body = replace(body, "queries.bases[i].x - 2", "queries.bases[i].x - 4", 2)
            body = replace(body, "queries.bases[previous].x - 2", "queries.bases[previous].x - 4")
            body = replace(body, "previousBase + 14", "previousBase + 26")
            n = n[:a] + body + n[b:]
            t = replace(t, "int2(2, 4)", "int2(4, 4)", 2)
        for stem, data in (("LFSSAT", s), ("LFNeighbors", n), ("Oracle", t)):
            (out / f"{stem}-{name}.slang").write_text(data, encoding="utf-8", newline="\n")


def prepare(out):
    idle_gpu()
    out.mkdir(parents=True, exist_ok=False)
    previous = read_json(BASE / "manifest.json")
    assert previous["status"] == "accepted"
    shared = list(previous["sharedHashes"])
    manifest = dict(status="preparing", createdUtc=datetime.now(timezone.utc).isoformat(),
        previous=str(BASE), repositoryRoot=str(ROOT), reference=previous["reference"],
        referenceSha256=previous["referenceSha256"], seeds=SEEDS, names=NAMES,
        spatialSigma=6, angularSigma=2, cutoff=2, gatherRadius=1, angularOffsets=list(range(-3,4)),
        spatialOffsets={"full_x1_y3":{"x":[-1,0,1],"y":[-3,0,3]}, "full_x3_y3":{"x":[-3,0,3],"y":[-3,0,3]}},
        coverage="Full query support in every round; no moving/clipped row band",
        sharedHashes={p:sha(Path(p)) for p in shared})
    write_json(out / "manifest.json", manifest)
    shutil.copytree(BASE / "runtime", out / "runtime", ignore=shutil.ignore_patterns("*.log","*.pdb","*.lib","*.exp","__pycache__"))
    plugin = BASE / "build/PathTracer.dll"
    assert sha(plugin) == previous["experimentalPluginSha256"]
    shutil.copy2(plugin, out / "runtime/plugins/PathTracer.dll")
    for name in ("calibration.json", "metric-schema.json"):
        shutil.copy2(BASE / name, out / name)
    (out / "tools").mkdir()
    for script in (ROOT / "tests/light_field").glob("*.py"):
        shutil.copy2(script, out / "tools" / script.name)
    shutil.copy2(BASE / "tools/render_selection_quality.py", out / "tools/render_selection_quality.py")
    variants(out)
    manifest.update(status="prepared", experimentalPluginSha256=sha(plugin))
    write_json(out / "manifest.json", manifest)
    print("PREPARED", out, flush=True)


def run(out):
    idle_gpu()
    manifest = read_json(out / "manifest.json")
    runtime = out / "runtime"
    source, neighbors = [runtime / f"shaders/ReSTIRPathTracing/{n}.slang" for n in ("LFSSAT","LFNeighbors")]
    test = runtime / "shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang"
    originals = {p:p.read_bytes() for p in (source,neighbors,test)}
    worker = out / "tools/render_selection_quality.py"
    results = read_json(out / "results.json") if (out / "results.json").exists() else dict(records=[],oracles=[],seeds=SEEDS)
    def deploy(name):
        idle_gpu()
        source.write_bytes((out / f"LFSSAT-{name}.slang").read_bytes())
        neighbors.write_bytes((out / f"LFNeighbors-{name}.slang").read_bytes())
    success = False
    try:
        for name in NAMES:
            if any(r["name"] == name for r in results["oracles"]): continue
            deploy(name)
            test.write_bytes((out / f"Oracle-{name}.slang").read_bytes())
            log_path = out / f"oracle-{name}.log"
            print("ORACLE START", name, flush=True)
            with log_path.open("w") as log:
                p = subprocess.run([str(runtime / "FalcorTest.exe"),"--device-type","d3d12","--test-case","LightFieldSSATPruned"],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600)
            if p.returncode or "[  PASSED  ] 1 test." not in log_path.read_text(errors="replace"):
                raise RuntimeError(f"Oracle failed: {log_path}")
            results["oracles"].append(dict(name=name,passed=True))
            write_json(out / "results.json", results)
            print("ORACLE PASSED", name, flush=True)
        test.write_bytes(originals[test])
        assert sha(Path(manifest["reference"])) == manifest["referenceSha256"]
        scorer = PrimaryScorer(read_rgb(Path(manifest["reference"])),read_json(out / "metric-schema.json"))
        for name in NAMES:
            if any(r["name"] == name for r in results["records"]): continue
            deploy(name)
            cfg = read_json(BASE / "fixed5/settings.json")
            cfg["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(out / "calibration.json")
            print("QUALITY START", name, flush=True)
            folder = out / name
            timing = invoke(runtime,folder,worker,cfg)
            row = dict(name=name,timingProcesses=[timing],stageProfile=profile(folder),perSeed=[])
            assert [r["seed"] for r in read_json(folder / "samples.json")] == SEEDS
            for i, seed in enumerate(SEEDS):
                image = folder / f"sample-{i:02d}.PathTracer.color.0.exr"
                row["perSeed"].append(dict(seed=seed,image=image.name,sha256=sha(image),**scorer(read_rgb(image))))
            row["meanMetrics"] = {k:statistics.mean(r[k] for r in row["perSeed"]) for k in METRICS}
            results["records"].append(row)
            write_json(out / "results.json",results)
            print("QUALITY", name, row["meanMetrics"], timing["median"], flush=True)
        for batch, order in enumerate((tuple(reversed(NAMES)),NAMES),1):
            for name in order:
                row = next(r for r in results["records"] if r["name"] == name)
                if len(row["timingProcesses"]) > batch: continue
                deploy(name)
                cfg = read_json(out / name / "settings.json")
                cfg.update(seeds=[],qualityProfile=False)
                cfg["lightFieldOverrides"]["neighborDiagnosticSamples"] = 0
                timing = invoke(runtime,out / f"timing-{batch}-{name}",worker,cfg)
                row["timingProcesses"].append(timing)
                row["medianMs"] = statistics.median(t["median"] for t in row["timingProcesses"])
                write_json(out / "results.json",results)
                print("TIMING", batch, name, timing["median"], flush=True)
        success = True
    finally:
        for p,data in originals.items(): p.write_bytes(data)
        manifest.update(status="accepted" if success else "partial",finishedUtc=datetime.now(timezone.utc).isoformat(),
            isolatedRuntimeRestored=all(p.read_bytes()==data for p,data in originals.items()),
            sharedSourcesUnchanged=all(sha(Path(p))==digest for p,digest in manifest["sharedHashes"].items()))
        write_json(out / "manifest.json",manifest)
    print("ACCEPTED", out, flush=True)


def analyze(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifest,results = read_json(out / "manifest.json"),read_json(out / "results.json")
    assert manifest["status"] == "accepted" and manifest["isolatedRuntimeRestored"] and manifest["sharedSourcesUnchanged"]
    assert all(sha(Path(p))==digest for p,digest in manifest["sharedHashes"].items())
    assert len(results["oracles"])==2 and all(r["passed"] for r in results["oracles"])
    assert len(results["records"])==2 and all(len(r["timingProcesses"])==3 for r in results["records"])
    optics = read_json(out / "calibration.json")["optics"]
    camera = read_json(BASE / "fixed5/configuration.json")["camera"]
    selections,guidance = {},None
    for cfg in out.glob("*/configuration.json"):
        c = read_json(cfg)
        assert c["camera"] == camera and c["dimensions"] == [1440,2560]
    for row in results["records"]:
        name = row["name"]
        p = read_json(out / name / "effective-properties.json")
        lf = p["lightFieldOptions"]
        assert lf["ssatSpatialSigma"]==6 and lf["ssatAngularSigma"]==2 and lf["ssatGatherRadius"]==1
        assert lf["rounds"]==3 and lf["spatialNeighbors"]+lf["angularNeighbors"]==6
        assert not p["reSTIRPathTracingOptions"]["useTemporalResampling"]
        assert not lf["repurposing"] and lf["ssatCompatibility"]=="None"
        s,g = selected_summary(out / name,SEEDS,optics,row_limit=4)
        if guidance is None: guidance = g
        else: assert np.array_equal(g,guidance)
        selections[name] = s
        row["medianMs"] = statistics.median(t["median"] for t in row["timingProcesses"])
    control,wide = results["records"]
    wide["paired"] = {}
    for k in METRICS:
        d = np.array([a[k]-b[k] for a,b in zip(wide["perSeed"],control["perSeed"])])
        wide["paired"][k] = dict(mean=float(d.mean()),percent=float(100*d.mean()/control["meanMetrics"][k]),
            standardError=float(d.std(ddof=1)/np.sqrt(len(SEEDS))),improvedSeeds=int((d<0).sum()),values=d.tolist())
    write_json(out / "results.json",results)
    write_json(out / "selection-analysis.json",selections)
    fig,axes=plt.subplots(1,4,figsize=(13,3.6),layout="constrained")
    for ax,key,label in zip(axes,[*METRICS,"medianMs"],["MAPE","RMSE","Relative RMSE","Frame time (ms)"]):
        vals=[r[key] if key=="medianMs" else r["meanMetrics"][key] for r in results["records"]]
        ax.bar([0,1],vals,color=["#547c9d","#087f75"])
        ax.set_xticks([0,1],["X ±1\nY ±3","X ±3\nY ±3"]);ax.set_title(label)
        for i,v in enumerate(vals):ax.text(i,v,f"{v:.3f}",ha="center",va="bottom")
        ax.set_ylim(0,max(vals)*1.18)
    fig.suptitle("Full coverage · σ spatial 6 · σ angular 2 · cutoff 2 · native Cornell")
    fig.savefig(out / "results.png",dpi=170);plt.close(fig)
    lines=["# Full coverage with X/Y query offsets −3, 0, 3", "",
        "Native Cornell, 1440 × 2560, eight paired seeds, one initial tree, six neighbours per round, three rounds. Spatial sigma 6, angular sigma 2, angular cutoff 2 from each query. Temporal reuse, repurposing and compatibility guiding are off. Errors use the same frozen 4096-SPP physical-subpixel reference as the preceding campaign.", "",
        "Both modes use seven angular offsets −3 through +3, three X offsets and three Y offsets (63 queries), with radius-one gathers. Y offsets are −3, 0, 3; all nine gathered rows −4 through +4 are eligible in every round. The requested mode also uses X offsets −3, 0, 3, giving nine contiguous columns per angular family. The matched control uses X offsets −1, 0, 1 (five columns). This changes horizontal support and kernel weighting together.", "",
        "| Mode | MAPE | RMSE | Relative RMSE | Frame ms | Preselection GPU ms | Distinct IDs / 3 rounds | Valid slots |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in results["records"]:
        m,s=row["meanMetrics"],selections[row["name"]]
        lines.append(f"| {LABELS[row['name']]} | {m[METRICS[0]]:.6f} | {m[METRICS[1]]:.6f} | {m[METRICS[2]]:.6f} | {row['medianMs']:.3f} | {row['stageProfile']['preselectionGpuMs']:.3f} | {s['meanDistinctPerFrame']:.3f} | {100*s['validFraction']:.3f}% |")
    lines += ["", "Requested X/Y ±3 versus the matched full-coverage control:", "",
        "| Metric | Change | Paired mean ± standard error | Improved seeds |", "|---|---:|---:|---:|"]
    for key in METRICS:
        p=wide["paired"][key]
        lines.append(f"| {key} | {p['percent']:+.2f}% | {p['mean']:+.6f} ± {p['standardError']:.6f} | {p['improvedSeeds']}/8 |")
    lines += ["",f"Frame time changes by {100*(wide['medianMs']/control['medianMs']-1):+.2f}%. This is a fixed-workload comparison; it does not establish equal-time quality.","",
        "Both variants pass GPU selected-ID comparison against exhaustive enumeration of the same guarded cutoff candidate set, including kernel arithmetic and upper-bound safety. Tests cover native, small and 1×1 dimensions, both view orders, eight shears, and multiple slot/round counts. Native diagnostics validate unique in-range nonself IDs and nine-row eligibility.","",
        "The wider implementation expands its address masks from 15 to 27 bits, updates the spatial kernel and bound, and examines every intersected lens period. Nine columns can intersect three raw periods; surviving angular runs are compacted into the two-run representation. Simply keeping the original first-two-period loop would lose candidates. The cutoff and ±1/32-subpixel numerical guard are unchanged.","",
        "Frame timing is the median of three fresh-process medians, each with 24 warmup frames and 16 renderFrame()+device.wait samples. Diagnostics, profiling and reuse counters are off. GPU preselection is measured separately over three instrumented frames with diagnostics disabled.","",
        "| Mode | Process median frame times (ms) |","|---|---|"]
    for row in results["records"]:
        times = ', '.join(format(t['median'], '.3f') for t in row['timingProcesses'])
        lines.append(f"| {LABELS[row['name']]} | {times} |")
    lines += ["", "All shader changes and the previously validated sigma-2 plugin are isolated in this run's copied runtime. Shared renderer sources, binaries and defaults retain their hashes. The isolated shaders are restored after rendering.","",
        f"Run: `{out}`. Frozen shaders, GPU oracle logs, effective properties, HDR images, selected IDs/guidance, raw timings and copied scripts are retained here.","",
        f"[Plots](<{(out/'results.png').as_posix()}>) · [Results](<{(out/'results.json').as_posix()}>) · [Selection statistics](<{(out/'selection-analysis.json').as_posix()}>)", "",
        "Reproduce with `python tests/light_field/experiment_ssat_full_xy3.py --stage all --run <new-directory>`. Use `--stage run` to resume completed stages, and `--stage analyze` to regenerate this report."]
    text="\n".join(lines)+"\n"
    (out / "report.md").write_text(text,encoding="utf-8")
    (ROOT / "docs/light_field/SSAT_FULL_XY3_COVERAGE.md").write_text(text,encoding="utf-8")
    print("ANALYZED", out, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("prepare","run","analyze","all"),default="all")
    parser.add_argument("--run",type=Path,default=Path(r"D:\Falcor9-Benchmarks\ssat_full_xy3")/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args=parser.parse_args()
    print("OUTPUT",args.run,flush=True)
    if args.stage in ("prepare","all"):prepare(args.run)
    if args.stage in ("run","all"):run(args.run)
    if args.stage in ("analyze","all"):analyze(args.run)

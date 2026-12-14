"""Isolated, adaptive angular-sigma sweep with fixed original 63-query support.

Continue the accepted spatial-6/angular-2/cutoff-2 campaign. Never changes the
shared renderer. Each sigma gets an exhaustive GPU selector comparison, eight
paired HDR/selection captures and three clean timing processes. Resume with
--run; --stage report regenerates the report without rendering.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics
import subprocess
import traceback

import numpy as np

from experiment_ssat_coverage import idle_gpu, invoke
from gris_1_tree_equal_time import PrimaryScorer, read_rgb
from run_ssat_spatial_sigma_sweep import ROOT, SEEDS, METRICS, read_json, write_json, sha

PRIOR = Path(r"D:\Falcor9-Benchmarks\ssat_spatial6_angular2_fixed_two\20261001T031659Z")
FROZEN = Path(r"D:\Falcor9-Benchmarks\ssat_fixed_weight_coverage\20261001T074606Z")
PLUGIN = Path(r"D:\Falcor9-Benchmarks\ssat_sigma6_angular2_cutoff2_coverage\20261001T094054Z\build\PathTracer.dll")
OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_angular_extension_fixed_two")
SCHEDULE = (1., 2., 2.5, 3., 4., 6., 8., 12., 16.)
EXTRA_SEEDS = [100000 + 104729 * i for i in range(8, 16)]
PRIMARY = "relrmse_subpixel"


def replace(text, old, new):
    assert text.count(old) == 1, (old[:90], text.count(old))
    return text.replace(old, new)


def prepare(out):
    idle_gpu()
    out.mkdir(parents=True, exist_ok=False)
    shared = list((ROOT / "Source/Modules/ReSTIRPathTracing").glob("*.*"))
    shared += [ROOT / "build/windows-ninja-msvc/bin/Release/plugins/PathTracer.dll"]
    write_json(out / "manifest.json", dict(status="preparing", createdUtc=datetime.now(timezone.utc).isoformat(),
        prior=str(PRIOR), frozenRuntime=str(FROZEN / "runtime"), plugin=str(PLUGIN),
        sharedHashes={str(p): sha(p) for p in shared if p.is_file()}, schedule=SCHEDULE,
        settings=dict(spatialSigma=6, cutoff=2, xOffsets=[-1,0,1], yOffsets=[-1,0,1],
            angularOffsets=list(range(-3,4)), queries=63, gatherRadius=1, seeds=SEEDS,
            initialTrees=1, rounds=3, neighbors=6, warmup=24, timingFrames=16, timingProcesses=3),
        stoppingRule="Paired 95% CI regression vs best; confirm with 8 new paired seeds. Otherwise two consecutive <0.5% relative-RMSE improvements with <0.5% MAPE improvements constitute plateau."))
    shutil.copytree(FROZEN / "runtime", out / "runtime",
        ignore=shutil.ignore_patterns("*.log", "*.pdb", "*.lib", "*.exp", "__pycache__"))
    shutil.copy2(PLUGIN, out / "runtime/plugins/PathTracer.dll")
    for name in ("calibration.json", "reference-4096spp.exr"):
        shutil.copy2(PRIOR / name, out / name)
    shutil.copy2(FROZEN / "metric-schema.json", out / "metric-schema.json")
    shutil.copy2(PRIOR / "LFSSAT-fixed-two.slang", out / "runtime/shaders/ReSTIRPathTracing/LFSSAT.slang")
    (out / "tools").mkdir()
    for name in (Path(__file__).name, "render_selection_quality.py", "gris_1_tree_equal_time.py",
                 "experiment_ssat_coverage.py", "run_ssat_spatial_sigma_sweep.py", "experiment_ssat_distribution.py"):
        shutil.copy2(ROOT / "tests/light_field" / name, out / "tools" / name)
    for name in ("LFSSAT", "LFNeighbors"):
        shutil.copy2(out / f"runtime/shaders/ReSTIRPathTracing/{name}.slang", out / f"{name}-frozen.slang")
    shutil.copy2(out / "runtime/shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang", out / "Oracle-original.slang")
    m = read_json(out / "manifest.json")
    m.update(status="prepared", referenceSha256=sha(out / "reference-4096spp.exr"),
        pluginSha256=sha(PLUGIN), shaderSha256=sha(out / "LFSSAT-frozen.slang"),
        neighborsSha256=sha(out / "LFNeighbors-frozen.slang"))
    write_json(out / "manifest.json", m)
    write_json(out / "results.json", dict(status="running", records=[], oracles=[], driftControls=[], decisions=[]))
    print("PREPARED", out, flush=True)


def oracle(out, sigma, cutoff_scale=None):
    """Independent membership scan, exhaustive weighted race, and safe bounds."""
    runtime = out / "runtime"
    s = (out / "LFSSAT-frozen.slang").read_text()
    n = (out / "LFNeighbors-frozen.slang").read_text()
    predicate = """
    bool cutoffFamilyAllows(LightField lf, uint i, int2 pixel, uint channel)
    {
        if (!contains(i, pixel)) return false;
        int address = 3 * pixel.x + int(channel);
        int lo = max(0, 3 * (bases[i].x - 2));
        int hi = min(3 * int(lf.params.frameDim.x) - 1, 3 * (bases[i].x + 2) + 2);
        float b = float(3 * pixel.y) * lf.params.tanTilt - lf.params.offset;
        float pitch = lf.params.lineCount, views = float(lf.params.viewCount);
        float sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
        float phase = .5f + sign * centers[i].z / views;
        float lower = saturate(phase - 2.f / views), upper = saturate(phase + 2.f / views);
        int first = int(floor((float(lo) + b) / pitch - .001f));
        int last = int(floor((float(hi) + b) / pitch + .001f));
        for (int period = first; period <= last; ++period)
        {
            int a = int(ceil(pitch * (float(period) + lower) - b - .03125f));
            int z = int(floor(pitch * (float(period) + upper) - b + .03125f));
            if (address >= a && address <= z) return true;
        }
        return false;
    }
"""
    if cutoff_scale is not None:
        assert cutoff_scale > 0
        predicate = replace(predicate,
            "        float lower = saturate(phase - 2.f / views), upper = saturate(phase + 2.f / views);",
            f"        float support = {cutoff_scale:.8f}f * angularSigma;\n"
            "        float lower = saturate(phase - support / views), upper = saturate(phase + support / views);")
    s = replace(s, "    float weight(float3 candidate, int2 pixel)", predicate + "\n    float weight(float3 candidate, int2 pixel)")
    start, end = n.index("    LFJointPool buildJointPoolSSATReference("), n.index("    LFJointPool buildJointPoolSSATPruned(")
    body = replace(n[start:end], "                    if (candidate == id) continue;", """                    if (candidate == id) continue;
                    bool admitted = false;
                    for (uint family = 0; family < 7; ++family)
                        admitted = admitted || queries.cutoffFamilyAllows(lf, family, pixel, channel);
                    if (!admitted) continue;""")
    n = n[:start] + body + n[end:]
    t = (out / "Oracle-original.slang").read_text()
    end = t.index("#if LF_SSAT_ENVELOPE", t.index("void pruned("))
    front = replace(t[:end], "    n.selectionSeed = 713u + 37u * test;",
        f"    n.selectionSeed = 713u + 37u * test;\n    n.ssatSpatialSigma = 6.f;\n    n.ssatAngularSigma = {sigma:.8f}f;")
    front = replace(front, "shear, 1u, n.ssatSpatialSigma, .5f", "shear, 1u, n.ssatSpatialSigma, n.ssatAngularSigma")
    front = replace(front, "errors.x += w > 0.f && !retained ? 1u : 0u;",
        "errors.x += retained != queries.cutoffFamilyAllows(n.lf, family, int2(x / 3, y), uint(x % 3)) ? 1u : 0u;")
    test_path = runtime / "shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang"
    shader_paths = [runtime / f"shaders/ReSTIRPathTracing/{x}.slang" for x in ("LFSSAT", "LFNeighbors")]
    try:
        for path, text in zip(shader_paths + [test_path], [s, n, front + t[end:]]):
            path.write_text(text, encoding="utf-8", newline="\n")
        idle_gpu()
        log_path = out / f"oracle-{sigma:g}.log"
        with log_path.open("w") as log:
            p = subprocess.run([str(runtime / "FalcorTest.exe"), "--device-type", "d3d12", "--test-case", "LightFieldSSATPruned"],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        assert p.returncode == 0 and "[  PASSED  ] 1 test." in log_path.read_text(errors="replace"), str(log_path)
    finally:
        for name, dst in zip(("LFSSAT", "LFNeighbors"), shader_paths):
            shutil.copy2(out / f"{name}-frozen.slang", dst)
        shutil.copy2(out / "Oracle-original.slang", test_path)
    print("ORACLE PASSED", sigma, flush=True)


def config(out, sigma, seeds, diagnostics=8192):
    cfg = read_json(PRIOR / "spatial-6-angular-2/settings.json")
    cfg.update(seeds=seeds, qualityProfile=False, unprofiledTiming=True, timingWarmup=24, timingFrames=16)
    cfg["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(out / "calibration.json")
    cfg["lightFieldOverrides"].update(ssatAngularSigma=sigma, neighborDiagnosticSamples=diagnostics)
    return cfg


def selection_stats(folder):
    values = []
    for sample in read_json(folder / "samples.json"):
        meta = sample["metadata"]
        ids = np.fromfile(folder / sample["binary"], dtype="<u4").reshape(meta["rounds"], meta["sampleCount"], meta["slots"])
        valid = ids != meta["invalidId"]
        targets = np.arange(meta["sampleCount"], dtype=np.uint32) * meta["sampleStride"]
        assert np.all((ids[valid] < meta["targetCount"]))
        assert not np.any(valid & (ids == targets[None, :, None]))
        within = np.sort(ids, axis=2)
        assert not np.any((within[:, :, 1:] == within[:, :, :-1]) & (within[:, :, 1:] != meta["invalidId"]))
        dy = ids.astype(np.int64) // (1440 * 3) - targets[None, :, None] // (1440 * 3)
        assert np.all(abs(dy[valid]) <= 2)
        ordered = np.sort(ids.transpose(1, 0, 2).reshape(meta["sampleCount"], -1), axis=1)
        unique = (ordered[:, 0] != meta["invalidId"]).astype(int) + np.sum((ordered[:, 1:] != ordered[:, :-1]) & (ordered[:, 1:] != meta["invalidId"]), axis=1)
        values.append(dict(seed=sample["seed"], distinct=float(unique.mean()), validFraction=float(valid.mean())))
    return dict(perSeed=values, distinct=statistics.mean(x["distinct"] for x in values), validFraction=statistics.mean(x["validFraction"] for x in values))


def capture(out, sigma, scorer, extra=False, control_prior=None):
    label = f"sigma-{sigma:g}" + ("-confirm" if extra else "")
    folder = out / label
    seeds = EXTRA_SEEDS if extra else SEEDS
    timing = invoke(out / "runtime", folder, out / "tools/render_selection_quality.py", config(out, sigma, seeds))
    assert [x["seed"] for x in read_json(folder / "samples.json")] == seeds
    assert read_json(folder / "configuration.json")["camera"] == read_json(PRIOR / "spatial-6-angular-2/configuration.json")["camera"]
    per_seed = []
    for i, seed in enumerate(seeds):
        path = folder / f"sample-{i:02d}.PathTracer.color.0.exr"
        rgb = read_rgb(path)
        if not extra and sigma in (1., 2.):
            old = (control_prior or PRIOR) / f"spatial-6-angular-{sigma:g}" / path.name
            assert np.array_equal(rgb, read_rgb(old)), f"Control mismatch: {sigma}, {seed}"
        per_seed.append(dict(seed=seed, image=str(path), sha256=sha(path), **scorer(rgb)))
    for sample in read_json(folder / "samples.json"):
        stats = sample["statistics"]
        assert stats["ssatQueriesPerInteriorTarget"] == 63
        assert stats["freshPaths"] == stats["targets"] and stats["temporalDomains"] == 0 and stats["anchorShifts"] == 0
    row = dict(sigma=sigma, label=label, perSeed=per_seed, timingProcesses=[timing], selection=selection_stats(folder),
        meanMetrics={k:statistics.mean(x[k] for x in per_seed) for k in METRICS})
    if sigma in (1., 2.) and not extra:
        row["controlHdrExact"] = True
    print("QUALITY", sigma, "extra" if extra else "", row["meanMetrics"], "distinct", row["selection"]["distinct"], flush=True)
    return row


def timing(out, sigma, label):
    return invoke(out / "runtime", out / label, out / "tools/render_selection_quality.py", config(out, sigma, [], 0))


def paired(a, b):
    aa, bb = a["perSeed"], b["perSeed"]
    assert [x["seed"] for x in aa] == [x["seed"] for x in bb]
    result = {}
    # Student t critical values for our preregistered 8- and 16-seed samples.
    critical = {8:2.364624251, 16:2.131449546}[len(aa)]
    for k in METRICS:
        delta = np.array([x[k]-y[k] for x,y in zip(aa,bb)])
        mean, se = float(delta.mean()), float(delta.std(ddof=1)/np.sqrt(len(delta)))
        result[k] = dict(mean=mean, percent=100*mean/statistics.mean(x[k] for x in bb),
            ci95=[mean-critical*se, mean+critical*se], improvedSeeds=int((delta<0).sum()), n=len(delta))
    return result


def save(out, data):
    write_json(out / "results.json", data)
    report(out, data)


def report(out, data):
    lines = ["# Angular sigma extension with fixed two-view cutoff", "",
        "Cornell 1440 x 2560; spatial sigma 6; X/Y offsets -1,0,1; seven angular offsets -3..3 (63 query points); radius-one gathers; fixed five-row coverage; one initial tree; six neighbours x three rounds. Temporal reuse, repurposing and guiding are off. Eight paired seeds and the frozen 4096-SPP physical-subpixel reference.", "",
        f"Status: {data['status']}. " + data.get("stopReason", "Sweep in progress."), "",
        "| Angular sigma | MAPE | RMSE | Relative RMSE | Frame ms | Distinct IDs / 3 rounds |",
        "|---:|---:|---:|---:|---:|---:|"]
    for row in sorted(data["records"], key=lambda r:r["sigma"]):
        m = row["meanMetrics"]
        t = statistics.median(x["median"] for x in row["timingProcesses"])
        lines.append(f"| {row['sigma']:g} | {m[METRICS[0]]:.9f} | {m[METRICS[1]]:.9f} | {m[METRICS[2]]:.9f} | {t:.3f} | {row['selection']['distinct']:.3f} |")
    if data["records"]:
        base = next((r for r in data["records"] if r["sigma"] == 2), data["records"][0])
        lines += ["", "Paired changes against sigma 2 (negative is lower error):", "",
            "| Sigma | MAPE change | RMSE change | Relative RMSE change | Relative RMSE delta 95% CI |",
            "|---:|---:|---:|---:|---|"]
        for row in sorted(data["records"], key=lambda r:r["sigma"]):
            p = paired(row, base)
            lo, hi = p[PRIMARY]["ci95"]
            lines.append(f"| {row['sigma']:g} | {p[METRICS[0]]['percent']:+.3f}% | {p[METRICS[1]]['percent']:+.3f}% | {p[PRIMARY]['percent']:+.3f}% | [{lo:+.6f}, {hi:+.6f}] |")
    lines += ["", "Decisions:"] + ["- " + x["reason"] for x in data["decisions"]]
    lines += ["", "Frame time is the median of three fresh-process medians, with 24 warmup and 16 timed frames per process. Profiling, selection diagnostics and readbacks are disabled during timing. Additional sigma-2 controls track timing drift. Quality/selection diagnostics occur separately from timed intervals.",
        "", "Every rendered sigma first passes GPU selected-ID comparison against exhaustive enumeration of the same guarded cutoff candidate set, including weight arithmetic and bound safety. Sigma-1 and sigma-2 HDR images must reproduce all eight archived images bitwise. Shared renderer files are checked for unchanged hashes.",
        "", "Fixed cutoff holds candidate eligibility constant but truncates different fractions of the angular Gaussian as sigma changes. No equal-time PT comparison or wider-X/Y follow-up is included. Paired confidence intervals are pointwise exploratory intervals, not simultaneous confidence bounds across the adaptive sweep.",
        "", "Raw images, selected IDs, per-seed metrics, oracle logs, exact settings, frozen shaders, timing samples and source copies are retained alongside this report."]
    if data["status"] == "complete":
        base = next(r for r in data["records"] if r["sigma"] == 2)
        final = data["driftControls"][-1]
        baseline_ms = statistics.median(x["median"] for x in base["timingProcesses"])
        lines += ["", "Verification completed: all per-sigma GPU oracles passed; the sigma-1 and sigma-2 controls reproduced all 16 archived HDR images bitwise; shared renderer hashes remained unchanged.",
            "", f"The final sigma-2 timing control was {final['median']:.3f} ms, versus its initial three-process median of {baseline_ms:.3f} ms ({100*(final['median']/baseline_ms-1):+.2f}%). Sub-millisecond differences between sigma settings are comparable to this drift and should not be interpreted as established performance changes.",
            "", "The plateau rule is a practical stopping threshold on observed mean changes, not a statistical proof of an optimum.",
            "Untested scheduled sigmas: " + ", ".join(f"{s:g}" for s in SCHEDULE if not any(r["sigma"] == s for r in data["records"])) + "."]
        if not data.get("confirmations"):
            lines += ["No extra-seed regression confirmation was performed. All confidence intervals shown above use eight paired seeds."]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def append_sigma(out, sigma):
    """User-requested single setting after the adaptive sweep has stopped."""
    assert 0 < sigma <= 32
    idle_gpu()
    data = read_json(out / "results.json")
    manifest = read_json(out / "manifest.json")
    assert sha(out / "reference-4096spp.exr") == manifest["referenceSha256"]
    assert sha(out / "runtime/plugins/PathTracer.dll") == manifest["pluginSha256"]
    assert sha(out / "runtime/shaders/ReSTIRPathTracing/LFSSAT.slang") == manifest["shaderSha256"]
    assert sha(out / "runtime/shaders/ReSTIRPathTracing/LFNeighbors.slang") == manifest["neighborsSha256"]
    assert all(sha(Path(p)) == h for p,h in manifest["sharedHashes"].items())
    backup = out / f"before-sigma-{sigma:g}"
    if not backup.exists():
        backup.mkdir()
        for name in ("results.json", "manifest.json", "REPORT.md", "results.png", "results.svg"):
            if (out/name).exists():
                shutil.copy2(out/name, backup/name)
    data["status"] = "extending"
    data["stopReason"] = f"Original adaptive sweep stopped at sigma 3; user-requested additional checks now extend through sigma {sigma:g}."
    save(out, data)
    for suffix in ("before",):
        label = f"drift-sigma-{sigma:g}-{suffix}"
        if not any(x["label"] == label for x in data["driftControls"]):
            data["driftControls"].append(dict(label=label, sigma=2, **timing(out, 2., label)))
            save(out, data)
            print("TIMING CONTROL", suffix, data["driftControls"][-1]["median"], flush=True)
    if sigma not in data["oracles"]:
        oracle(out, sigma)
        data["oracles"].append(sigma)
        save(out, data)
    row = next((r for r in data["records"] if r["sigma"] == sigma), None)
    if row is None:
        scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"), read_json(out / "metric-schema.json"))
        row = capture(out, sigma, scorer)
        data["records"].append(row)
        save(out, data)
    while len(row["timingProcesses"]) < 3:
        i = len(row["timingProcesses"])
        row["timingProcesses"].append(timing(out, sigma, f"timing-{sigma:g}-{i}"))
        save(out, data)
    row["medianMs"] = statistics.median(t["median"] for t in row["timingProcesses"])
    label = f"drift-sigma-{sigma:g}-after"
    if not any(x["label"] == label for x in data["driftControls"]):
        data["driftControls"].append(dict(label=label, sigma=2, **timing(out, 2., label)))
    earlier = [r for r in data["records"] if r["sigma"] < sigma]
    comparisons = {str(r["sigma"]):paired(row, r) for r in earlier}
    previous_best = min(earlier, key=lambda r:r["meanMetrics"][PRIMARY])
    data.setdefault("manualExtensions", {})[str(sigma)] = dict(comparisons=comparisons,
        completedUtc=datetime.now(timezone.utc).isoformat())
    p = comparisons[str(previous_best["sigma"])][PRIMARY]
    data["decisions"] = [d for d in data["decisions"] if not (d.get("manual") and d["sigma"] == sigma)]
    data["decisions"].append(dict(manual=True, sigma=sigma, comparisons=comparisons,
        reason=f"Requested sigma {sigma:g} check vs preceding best mean at sigma {previous_best['sigma']:g}: relative RMSE {p['percent']:+.3f}%, paired 95% CI {p['ci95']}. The wider-coverage follow-up remains unrun."))
    manifest["sharedUnchanged"] = all(sha(Path(p)) == h for p,h in manifest["sharedHashes"].items())
    assert manifest["sharedUnchanged"]
    manifest["status"] = data["status"] = "complete"
    manifest["extendedUtc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "manifest.json", manifest)
    save(out, data)
    print("EXTENSION COMPLETE", sigma, row["meanMetrics"], row["medianMs"], "vs prior best", previous_best["sigma"], p, flush=True)


def run(out):
    data = read_json(out / "results.json")
    manifest = read_json(out / "manifest.json")
    assert sha(out / "reference-4096spp.exr") == manifest["referenceSha256"]
    scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"), read_json(out / "metric-schema.json"))

    def evaluate(sigma):
        if sigma not in data["oracles"]:
            oracle(out, sigma)
            data["oracles"].append(sigma)
            save(out, data)
        row = next((r for r in data["records"] if r["sigma"] == sigma), None)
        if row is None:
            row = capture(out, sigma, scorer)
            data["records"].append(row)
            save(out, data)
        while len(row["timingProcesses"]) < 3:
            i = len(row["timingProcesses"])
            row["timingProcesses"].append(timing(out, sigma, f"timing-{sigma:g}-{i}"))
            save(out, data)
        row["medianMs"] = statistics.median(t["median"] for t in row["timingProcesses"])
        print("COMPLETE", sigma, row["medianMs"], flush=True)
        save(out, data)
        return row

    best = None
    plateau = 0
    previous = None
    for sigma in SCHEDULE:
        row = evaluate(sigma)
        if sigma == 1:
            continue
        if best is None:
            best = previous = row
            continue
        comparison = paired(row, best)
        incremental = paired(row, previous)
        if comparison[PRIMARY]["ci95"][0] > 0:
            confirmations = data.setdefault("confirmations", {})
            for item in (best, row):
                key = str(item["sigma"])
                if key not in confirmations:
                    confirmations[key] = capture(out, item["sigma"], scorer, extra=True)
                    save(out, data)
            merged = []
            for item in (row, best):
                merged.append(dict(perSeed=item["perSeed"]+confirmations[str(item["sigma"])]["perSeed"]))
            confirmed = paired(*merged)
            data["decisions"].append(dict(sigma=sigma, pairedVsBest=comparison, confirmation=confirmed,
                reason=f"Sigma {sigma:g} versus {best['sigma']:g}: 16-seed relative-RMSE change {confirmed[PRIMARY]['percent']:+.3f}%, CI {confirmed[PRIMARY]['ci95']}."))
            if confirmed[PRIMARY]["ci95"][0] > 0:
                mid = (sigma+best["sigma"])/2
                if not any(r["sigma"] == mid for r in data["records"]):
                    evaluate(mid)
                data["stopReason"] = f"Confirmed regression at sigma {sigma:g} relative to {best['sigma']:g}; bracket midpoint {mid:g} evaluated."
                break
        small = incremental[PRIMARY]["percent"] > -0.5 and incremental[METRICS[0]]["percent"] > -0.5
        plateau = plateau+1 if small else 0
        data["decisions"].append(dict(sigma=sigma, pairedVsBest=comparison, pairedVsPrevious=incremental,
            reason=f"Sigma {sigma:g}: relative-RMSE change vs previous {incremental[PRIMARY]['percent']:+.3f}%; MAPE {incremental[METRICS[0]]['percent']:+.3f}%; plateau streak {plateau}."))
        if row["meanMetrics"][PRIMARY] < best["meanMetrics"][PRIMARY]:
            best = row
        previous = row
        if plateau >= 2:
            data["stopReason"] = f"Plateau: two consecutive increases improve relative RMSE and MAPE by less than 0.5%; stopped at sigma {sigma:g}."
            break
        if sigma in (3., 6., 12.):
            label = f"drift-after-{sigma:g}"
            if not any(x["label"] == label for x in data["driftControls"]):
                data["driftControls"].append(dict(label=label, sigma=2, **timing(out, 2., label)))
                save(out, data)
    else:
        data["stopReason"] = "Completed schedule through sigma 16 without a confirmed regression or two-step plateau."
    if not any(x["label"] == "drift-final" for x in data["driftControls"]):
        data["driftControls"].append(dict(label="drift-final", sigma=2, **timing(out, 2., "drift-final")))
    manifest["sharedUnchanged"] = all(sha(Path(p)) == h for p,h in manifest["sharedHashes"].items())
    assert manifest["sharedUnchanged"]
    data["status"] = manifest["status"] = "complete"
    manifest["finishedUtc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "manifest.json", manifest)
    save(out, data)
    print("ACCEPTED", out, data["stopReason"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--stage", choices=("all", "prepare", "run", "report", "append"), default="all")
    parser.add_argument("--sigma", type=float)
    args = parser.parse_args()
    out = args.run or OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        if args.stage in ("all", "prepare") and not (out / "manifest.json").exists():
            prepare(out)
        if args.stage in ("all", "run"):
            run(out)
        if args.stage == "report":
            report(out, read_json(out / "results.json"))
        if args.stage == "append":
            assert args.run and args.sigma is not None, "append requires --run and --sigma"
            append_sigma(out, args.sigma)
    except BaseException:
        if out.exists():
            (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise

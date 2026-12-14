"""Isolated fixed/moving five-row comparison at spatial 6, angular 2, cutoff 2."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess

import numpy as np

from experiment_ssat_coverage import idle_gpu, invoke, oracle_shader
from experiment_ssat_coverage_optimizations import optimize, replace, profile, PREVIOUS
from run_ssat_angular_sigma_sweep import OLD_VALIDATION, NEW_VALIDATION, OLD_SUPPORT, NEW_SUPPORT
from run_ssat_spatial_sigma_sweep import ROOT, SEEDS, METRICS, read_json, write_json, sha
from gris_1_tree_equal_time import PrimaryScorer, read_rgb

OPTIMIZED = Path(r"D:\Falcor9-Benchmarks\ssat_coverage_optimizations\20261001T083945Z")
OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_sigma6_angular2_cutoff2_coverage")
NAMES = ("fixed5", "moving5")
BUILD = ROOT / "build/windows-ninja-msvc"
NINJA = Path(r"C:\packman-repo\chk\ninja\1.10.2+pipeline2996563-windows-x86_64\ninja.exe")


def build_plugin(out):
    """Read Ninja commands but redirect every compiler/library/linker output."""
    dst = out / "build"
    dst.mkdir(exist_ok=True)
    src = ROOT / "Source/Modules/ReSTIRPathTracing/LightField.cpp"
    text = src.read_bytes().replace(b"\r\n", b"\n")
    assert text.count(OLD_VALIDATION) == 1
    (dst / "LightField.cpp").write_bytes(text.replace(OLD_VALIDATION, NEW_VALIDATION))
    commands = subprocess.check_output([str(NINJA), "-f", "build-Release.ninja", "-t", "commands",
        "bin/Release/plugins/PathTracer.dll"], cwd=BUILD, text=True).splitlines()
    compile_cmd = next(c for c in commands if " -c " in c and c.endswith('ReSTIRPathTracing\\LightField.cpp"'))
    lib_cmd = next(c for c in commands if "lib.exe" in c and "/out:Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib " in c)
    link_cmd = commands[-1]
    write_json(dst / "original-commands.json", [compile_cmd, lib_cmd, link_cmd])
    original_object = r"Source\Modules\ReSTIRPathTracing\CMakeFiles\ReSTIRPathTracing.dir\Release\LightField.cpp.obj"
    compile_cmd = replace(compile_cmd, str(src), str(dst / "LightField.cpp"))
    compile_cmd = replace(compile_cmd, "/Fo" + original_object, '/Fo"' + str(dst / "LightField.cpp.obj") + '"')
    compile_cmd = re.sub(r"/Fd\S+", '/Fd"' + (dst / "compile.pdb").as_posix() + '"', compile_cmd)
    compile_cmd = compile_cmd.replace(" /showIncludes", "")
    compile_cmd += ' /I"' + str(src.parent) + '"'
    lib_cmd = lib_cmd.split(" && ", 1)[1].rsplit("  && cd .", 1)[0]
    original_lib = r"Source\Modules\ReSTIRPathTracing\Release\ReSTIRPathTracing.lib"
    lib_cmd = replace(lib_cmd, original_lib, '"' + str(dst / "ReSTIRPathTracing.lib") + '"')
    lib_cmd = replace(lib_cmd, original_object, '"' + str(dst / "LightField.cpp.obj") + '"')
    # Link directly: avoid CMake's shared intermediate manifest directory.
    link_cmd = link_cmd.split(" -- ", 1)[1].rsplit("  && cd .", 1)[0]
    link_cmd = replace(link_cmd, original_lib, '"' + str(dst / "ReSTIRPathTracing.lib") + '"')
    for old, new in ((r"/out:bin\Release\plugins\PathTracer.dll", "PathTracer.dll"),
                     (r"/implib:Source\RenderPasses\PathTracer\Release\PathTracer.lib", "PathTracer.lib"),
                     (r"/pdb:bin\Release\plugins\PathTracer.pdb", "PathTracer.pdb")):
        link_cmd = replace(link_cmd, old, old.split(":", 1)[0] + ':"' + str(dst / new) + '"')
    link_cmd += " /MANIFEST:EMBED"
    # All writes are absolute paths inside the isolated output directory.
    assert "/FoSource" not in compile_cmd and "/FdSource" not in compile_cmd
    assert "/out:Source" not in lib_cmd and "/out:bin" not in link_cmd and "--intdir" not in link_cmd
    script = '@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
    for c in (compile_cmd, lib_cmd, link_cmd):
        script += c + "\nif errorlevel 1 exit /b %errorlevel%\n"
    (dst / "build-isolated.bat").write_text(script, newline="\r\n")
    with (dst / "build.log").open("w") as log:
        p = subprocess.run(["cmd.exe", "/c", str(dst / "build-isolated.bat")], cwd=BUILD,
            stdout=log, stderr=subprocess.STDOUT, timeout=600)
    if p.returncode:
        raise RuntimeError(f"Isolated plugin build failed: {dst / 'build.log'}")
    shutil.copy2(dst / "PathTracer.dll", out / "runtime/plugins/PathTracer.dll")


def prepare(out):
    idle_gpu()
    out.mkdir(parents=True)
    shared = [ROOT / f"Source/Modules/ReSTIRPathTracing/{n}" for n in ("LightField.cpp", "LFSSAT.slang", "LFNeighbors.slang")]
    shared += [BUILD / "bin/Release/plugins/PathTracer.dll"]
    shared += [BUILD / f"bin/Release/shaders/ReSTIRPathTracing/{n}" for n in ("LFSSAT.slang", "LFNeighbors.slang")]
    old = read_json(PREVIOUS / "manifest.json")
    manifest = dict(status="preparing", createdUtc=datetime.now(timezone.utc).isoformat(),
        reference=old["reference"], referenceSha256=old["referenceSha256"], seeds=SEEDS,
        spatialSigma=6, angularSigma=2, viewCutoff=2, previous=str(PREVIOUS), repositoryRoot=str(ROOT),
        sharedHashes={str(p):sha(p) for p in shared})
    write_json(out / "manifest.json", manifest)
    assert sha(shared[3]) == sha(PREVIOUS / "runtime/plugins/PathTracer.dll")
    shutil.copytree(PREVIOUS / "runtime", out / "runtime",
        ignore=shutil.ignore_patterns("*.log", "*.pdb", "*.lib", "*.exp", "__pycache__"))
    helpers = out / "tools"
    helpers.mkdir()
    for name in ("calibration.json", "metric-schema.json"):
        shutil.copy2(PREVIOUS / name, out / name)
    for p in (ROOT / "tests/light_field").glob("*.py"):
        shutil.copy2(p, helpers / p.name)
    shutil.copy2(OPTIMIZED / "tools/render_selection_quality.py", helpers / "render_selection_quality.py")
    build_plugin(out)
    manifest.update(status="prepared", experimentalPluginSha256=sha(out / "runtime/plugins/PathTracer.dll"))
    write_json(out / "manifest.json", manifest)
    print("PREPARED", out, flush=True)


def variants(out):
    # Independent exhaustive membership predicate: scan all physical pixels,
    # then all lens periods, without prunedRanges, masks or pool-bound pruning.
    # Preserve the earlier cutoff's +/-1/32 physical-subpixel numerical guard.
    cutoff = """
    bool cutoffFamilyAllows(LightField lf, uint i, int2 pixel, uint channel)
    {
        if (!contains(i, pixel)) return false;
        int address = 3 * pixel.x + int(channel);
        int lo = max(0, 3 * (bases[i].x - 2));
        int hi = min(3 * int(lf.params.frameDim.x) - 1, 3 * (bases[i].x + 2) + 2);
        float b = float(3 * pixel.y) * lf.params.tanTilt - lf.params.offset;
        float pitch = lf.params.lineCount;
        float views = float(lf.params.viewCount);
        float sign = lf.params.reverseViews != 0 ? -1.f : 1.f;
        float phase = .5f + sign * centers[i].z / views;
        float lower = saturate(phase - 2.f / views);
        float upper = saturate(phase + 2.f / views);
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
    for name in NAMES:
        s = (PREVIOUS / f"LFSSAT-{name}.slang").read_text()
        s = replace(s, OLD_SUPPORT.decode(), NEW_SUPPORT["fixed-two"].decode())
        s = replace(s, "    float weight(float3 candidate, int2 pixel)", cutoff + "\n    float weight(float3 candidate, int2 pixel)")
        n = (PREVIOUS / f"LFNeighbors-{name}.slang").read_text()
        n = optimize(n, ("unique",) if name == "fixed5" else ("pools", "unique"))
        a = n.index("    LFJointPool buildJointPoolSSATReference(")
        b = n.index("    LFJointPool buildJointPoolSSATPruned(", a)
        body = n[a:b]
        body = replace(body, "                    if (candidate == id) continue;", """                    if (candidate == id) continue;
                    bool admitted = false;
                    for (uint family = 0; family < 7; ++family)
                        admitted = admitted || queries.cutoffFamilyAllows(lf, family, pixel, channel);
                    if (!admitted) continue;""")
        n = n[:a] + body + n[b:]
        t = oracle_shader((PREVIOUS / "runtime/shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang").read_bytes(), name).decode()
        end = t.index("#if LF_SSAT_ENVELOPE", t.index("void pruned("))
        front = t[:end]
        front = replace(front, "    n.selectionSeed = 713u + 37u * test;", "    n.selectionSeed = 713u + 37u * test;\n    n.ssatSpatialSigma = 6.f;\n    n.ssatAngularSigma = 2.f;")
        front = replace(front, "shear, 1u, n.ssatSpatialSigma, .5f", "shear, 1u, n.ssatSpatialSigma, n.ssatAngularSigma")
        front = replace(front, "errors.x += w > 0.f && !retained ? 1u : 0u;",
            "errors.x += retained != queries.cutoffFamilyAllows(n.lf, family, int2(x / 3, y), uint(x % 3)) ? 1u : 0u;")
        t = front + t[end:]
        for stem, text in (("LFSSAT", s), ("LFNeighbors", n), ("Oracle", t)):
            (out / f"{stem}-{name}.slang").write_text(text, encoding="utf-8", newline="\n")
    assert sha(out / "LFSSAT-fixed5.slang") == sha(out / "LFSSAT-moving5.slang")


def run(out):
    idle_gpu()
    variants(out)
    shutil.copy2(Path(__file__), out / "tools" / Path(__file__).name)
    runtime = out / "runtime"
    source = runtime / "shaders/ReSTIRPathTracing/LFSSAT.slang"
    neighbors = runtime / "shaders/ReSTIRPathTracing/LFNeighbors.slang"
    test = runtime / "shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang"
    plugin = runtime / "plugins/PathTracer.dll"
    originals = {p:p.read_bytes() for p in (source, neighbors, test)}
    originals[plugin] = (PREVIOUS / "runtime/plugins/PathTracer.dll").read_bytes()
    shutil.copy2(out / "build/PathTracer.dll", plugin)
    manifest = read_json(out / "manifest.json")
    results = read_json(out / "results.json") if (out / "results.json").exists() else dict(records=[], oracles=[], seeds=SEEDS)
    worker = out / "tools/render_selection_quality.py"
    def deploy(name):
        idle_gpu()
        source.write_bytes((out / f"LFSSAT-{name}.slang").read_bytes())
        neighbors.write_bytes((out / f"LFNeighbors-{name}.slang").read_bytes())
    success = False
    try:
        if not results.get("pluginControl"):
            # Verify that the isolated C++ rebuild only relaxed validation.
            source.write_bytes((PREVIOUS / "LFSSAT-fixed5.slang").read_bytes())
            neighbors.write_text(optimize((PREVIOUS / "LFNeighbors-fixed5.slang").read_text(), ("unique",)), newline="\n")
            cfg = read_json(PREVIOUS / "fixed5/settings.json")
            cfg["seeds"] = [SEEDS[0]]
            folder = out / "plugin-control"
            invoke(runtime, folder, worker, cfg)
            exr = "sample-00.PathTracer.color.0.exr"
            assert np.array_equal(read_rgb(folder / exr), read_rgb(PREVIOUS / "fixed5" / exr))
            assert (folder / "seed-00.u32").read_bytes() == (PREVIOUS / "fixed5/seed-00.u32").read_bytes()
            results["pluginControl"] = dict(seed=SEEDS[0], hdrBitwiseEqual=True, selectedIDsBitwiseEqual=True)
            write_json(out / "results.json", results)
            print("PLUGIN CONTROL: exact previous HDR + IDs", flush=True)
        for name in NAMES:
            if any(r["name"] == name for r in results["oracles"]): continue
            deploy(name)
            test.write_bytes((out / f"Oracle-{name}.slang").read_bytes())
            log_path = out / f"oracle-{name}.log"
            with log_path.open("w") as log:
                p = subprocess.run([str(runtime / "FalcorTest.exe"), "--device-type", "d3d12", "--test-case", "LightFieldSSATPruned"],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600)
            if p.returncode or "[  PASSED  ] 1 test." not in log_path.read_text(errors="replace"):
                raise RuntimeError(f"Oracle failed: {name}")
            results["oracles"].append(dict(name=name, passed=True, spatialSigma=6, angularSigma=2, viewCutoff=2))
            write_json(out / "results.json", results)
            print("ORACLE", name, "passed", flush=True)
        test.write_bytes(originals[test])
        assert sha(Path(manifest["reference"])) == manifest["referenceSha256"]
        scorer = PrimaryScorer(read_rgb(Path(manifest["reference"])), read_json(out / "metric-schema.json"))
        for name in NAMES:
            if any(r["name"] == name for r in results["records"]): continue
            deploy(name)
            cfg = read_json(PREVIOUS / name / "settings.json")
            cfg["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(out / "calibration.json")
            cfg["lightFieldOverrides"].update(ssatSpatialSigma=6., ssatAngularSigma=2.)
            cfg.update(qualityProfile=True, timingPhases=["static"], captureTimingPhases=[])
            folder = out / name
            timing = invoke(runtime, folder, worker, cfg)
            row = dict(name=name, timingProcesses=[timing], stageProfile=profile(folder), perSeed=[])
            assert [r["seed"] for r in read_json(folder / "samples.json")] == SEEDS
            for i, seed in enumerate(SEEDS):
                image = folder / f"sample-{i:02d}.PathTracer.color.0.exr"
                row["perSeed"].append(dict(seed=seed, image=image.name, sha256=sha(image), **scorer(read_rgb(image))))
            row["meanMetrics"] = {k:statistics.mean(r[k] for r in row["perSeed"]) for k in METRICS}
            results["records"].append(row)
            write_json(out / "results.json", results)
            print("QUALITY", name, row["meanMetrics"], timing["median"], flush=True)
        for batch, order in enumerate((tuple(reversed(NAMES)), NAMES), 1):
            for name in order:
                row = next(r for r in results["records"] if r["name"] == name)
                if len(row["timingProcesses"]) > batch: continue
                deploy(name)
                cfg = read_json(out / name / "settings.json")
                cfg.update(seeds=[], qualityProfile=False)
                cfg["lightFieldOverrides"]["neighborDiagnosticSamples"] = 0
                timing = invoke(runtime, out / f"timing-{batch}-{name}", worker, cfg)
                row["timingProcesses"].append(timing)
                row["medianMs"] = statistics.median(t["median"] for t in row["timingProcesses"])
                write_json(out / "results.json", results)
                print("TIMING", batch, name, timing["median"], flush=True)
        success = True
    finally:
        for p, data in originals.items(): p.write_bytes(data)
        manifest.update(status="accepted" if success else "partial", finishedUtc=datetime.now(timezone.utc).isoformat(),
            isolatedRuntimeRestored=all(p.read_bytes() == data for p, data in originals.items()),
            sharedSourcesUnchanged=all(sha(Path(p)) == digest for p, digest in manifest["sharedHashes"].items()))
        write_json(out / "manifest.json", manifest)
    print("ACCEPTED", out, flush=True)


def analyze(out):
    from analyze_ssat_coverage import selected_summary
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest = read_json(out / "manifest.json")
    results = read_json(out / "results.json")
    assert manifest["status"] == "accepted" and manifest["isolatedRuntimeRestored"] and manifest["sharedSourcesUnchanged"]
    assert all(sha(Path(p)) == digest for p, digest in manifest["sharedHashes"].items())
    assert len(results["oracles"]) == 2 and all(r["passed"] for r in results["oracles"])
    assert len(results["records"]) == 2 and all(len(r["timingProcesses"]) == 3 for r in results["records"])
    previous = read_json(PREVIOUS / "results.json")
    optics = read_json(out / "calibration.json")["optics"]
    selections = {}
    guidance = None
    camera = read_json(PREVIOUS / "fixed5/configuration.json")["camera"]
    for cfg_path in out.glob("*/configuration.json"):
        cfg = read_json(cfg_path)
        assert cfg["camera"] == camera and cfg["dimensions"] == [1440, 2560]
    for row in results["records"]:
        name = row["name"]
        props = read_json(out / name / "effective-properties.json")
        lf = props["lightFieldOptions"]
        assert lf["ssatSpatialSigma"] == 6 and lf["ssatAngularSigma"] == 2 and lf["ssatGatherRadius"] == 1
        assert lf["rounds"] == 3 and lf["spatialNeighbors"] + lf["angularNeighbors"] == 6
        assert not props["reSTIRPathTracingOptions"]["useTemporalResampling"]
        s, g = selected_summary(out / name, SEEDS, optics)
        if guidance is None: guidance = g
        else: assert np.array_equal(guidance, g)
        selections[name] = s
        row["medianMs"] = statistics.median(t["median"] for t in row["timingProcesses"])
        controls = [("fixed5", results["records"][0]), ("previousSameMode", next(r for r in previous["records"] if r["name"] == name))]
        row["paired"] = {}
        for label, control in controls:
            row["paired"][label] = {}
            for k in METRICS:
                d = np.array([a[k] - b[k] for a, b in zip(row["perSeed"], control["perSeed"])])
                row["paired"][label][k] = dict(mean=float(d.mean()), percent=float(100 * d.mean() / control["meanMetrics"][k]),
                    standardError=float(d.std(ddof=1) / np.sqrt(8)), improvedSeeds=int(np.sum(d < 0)), values=d.tolist())
    write_json(out / "results.json", results)
    write_json(out / "selection-analysis.json", selections)
    fixed, moving = results["records"]
    labels = {"fixed5":"Fixed 5 rows", "moving5":"Moving 5 rows"}
    lines = ["# Five-row coverage at spatial sigma 6, angular sigma 2, view cutoff 2", "",
        "Both modes were run on native Cornell (1440 × 2560), using eight paired seeds, one initial tree, six neighbours per round and three rounds. Temporal reuse, repurposing and compatibility guiding are off. Errors use the same frozen 4096-SPP reference and physical-subpixel metric schema as the preceding coverage experiments.", "",
        f"[Plots](<{(out / 'results.png').as_posix()}>) · [Per-seed errors and timings](<{(out / 'results.json').as_posix()}>) · [Selection statistics](<{(out / 'selection-analysis.json').as_posix()}>)", "",
        "## Parameters and meaning", "",
        "- Spatial sigma: 6; angular sigma: 2; view cutoff: 2 from each angular query centre.",
        "- Both modes retain the widened query layout: seven angular families at target-relative view offsets -3 through +3, horizontal spatial offsets -1, 0, +1 and vertical spatial offsets -3, 0, +3. Gather radius remains 1.",
        "- Fixed 5 rows admits vertical offsets [-2,+2] every round. It uses the widened query layout clipped to five eligible rows; it is not the original five-row query layout.",
        "- Moving 5 rows uses [-4,0], [-2,+2], [0,+4] once each across three rounds. A target/seed hash chooses their order independently of transport and race randomness. The query positions and weights do not move between rounds; only the eligible row band changes. Frame boundaries clip each band.",
        "- The cutoff is the earlier inverse-enumeration interval, with its ±1/32 physical-subpixel numerical guard. Candidates must fall within at least one query family's guarded interval and spatial support. Admitted candidates retain the full sum of kernel weights from all containing families. This is neither a target-relative two-view limit nor a hard truncation of every weight component. At angular sigma 2 it excludes nonzero Gaussian tails.",
        "- Fixed uses unique-candidate insertion. Moving uses unique-candidate insertion plus canonical upper/middle/lower pools, retaining each round's original seed.", "",
        "## Results", "",
        "Errors below are means over eight seeds; smaller is better. Distinct IDs counts unique selections over all three rounds per target and frame.", "",
        "| Mode | MAPE | RMSE | Relative RMSE | Frame ms | Preselection GPU ms | Distinct IDs | Outside ±2 rows | Valid slots |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in results["records"]:
        m, s = row["meanMetrics"], selections[row["name"]]
        lines.append(f"| {labels[row['name']]} | {m['mape_subpixel']:.6f} | {m['rmse_subpixel']:.6f} | {m['relrmse_subpixel']:.6f} | {row['medianMs']:.3f} | {row['stageProfile']['preselectionGpuMs']:.3f} | {s['meanDistinctPerFrame']:.3f} | {s['outerFraction']:.2%} | {s['validFraction']:.3%} |")
    delta = moving["paired"]["fixed5"]
    lines += ["", "Moving versus fixed at the requested parameters:", "",
        "| Metric | Relative change | Paired mean change ± standard error | Improved seeds |",
        "|---|---:|---:|---:|"]
    for k, label in zip(METRICS, ("MAPE", "RMSE", "Relative RMSE")):
        d = delta[k]
        lines.append(f"| {label} | {d['percent']:+.2f}% | {d['mean']:+.6f} ± {d['standardError']:.6f} | {d['improvedSeeds']}/8 |")
    lines += ["", f"Moving changes frame time by {100 * (moving['medianMs'] / fixed['medianMs'] - 1):+.2f}%. This is a fixed-workload comparison; no matched-time quality claim is implied.", "",
        "## Comparison with previous parameters", "",
        "The previous coverage campaign used spatial sigma 3, angular sigma 0.5 and view cutoff 6. These rows compare the same modes and seeds across that joint parameter change; they do not isolate any individual parameter. Only quality is compared here, because the previous fixed-five implementation did not include unique-candidate insertion.", "",
        "| Mode | ΔMAPE | ΔRMSE | Δrelative RMSE | Improved seeds MAPE/RMSE/relative RMSE |",
        "|---|---:|---:|---:|---|"]
    for row in results["records"]:
        p = row["paired"]["previousSameMode"]
        cells = [f"{p[k]['percent']:+.2f}%" for k in METRICS]
        lines.append(f"| {labels[row['name']]} | " + " | ".join(cells) + " | " + ", ".join(str(p[k]["improvedSeeds"]) for k in METRICS) + " (of 8) |")
    lines += ["", "## Validation and timing", "",
        "Both modes passed GPU comparison with exhaustive enumeration of the same restricted candidate set. The oracle scans every spatial candidate and tests membership by an independent lens-period loop; it does not use pruned interval masks, weight-bound rejection or canonical pool assignment. It checks ordered selected IDs, kernel arithmetic, bound safety and the per-round row contract, at the requested sigmas. Tests include native, small and 1×1 frames, both view directions, eight shears and different round/slot counts. This validates the truncated selector, not agreement with the full untruncated Gaussian.", "",
        "Native captures cover 8,186 sampled targets per seed. Checks reject out-of-range IDs, self-neighbours, duplicate IDs within a round and selections outside the mode's eligible band. Guidance and camera agree between modes. The query-kernel shader is byte-identical across both modes.", "",
        "The host's angular-sigma restriction was relaxed only in a separately compiled plugin. Its compiler object, static library, DLL, PDBs and import library were written under this run's build directory. A baseline control at the old parameters reproduced the previous seed-100000 HDR pixels and selected IDs bit for bit.", "",
        "Frame timing is the median of three fresh-process medians, each with 24 warmup frames and 16 renderFrame()+device.wait samples. Profiling, diagnostics and reuse counters are off during these measurements. The separately instrumented preselection value is the mean over three GPU frames with diagnostics and reuse counters disabled.", "",
        "| Mode | Process median frame times (ms) |", "|---|---|"]
    for row in results["records"]:
        lines.append(f"| {labels[row['name']]} | " + ", ".join(f"{t['median']:.3f}" for t in row["timingProcesses"]) + " |")
    lines += ["", "The shared sources and deployed renderer retain their original hashes; the isolated runtime was restored after the run. Defaults are unchanged. Results cover one scene/camera/calibration and eight seeds.", "",
        f"Run directory: `{out}`. Frozen shaders, GPU logs, the isolated plugin build, effective settings, HDR captures, selected IDs, guidance, all timing samples and reproduction scripts are retained there.", "",
        "To repeat from the Falcor repository, use `tests/light_field/experiment_ssat_sigma6_angular2_coverage.py`: first `--stage prepare --run <new-directory>`, then `--stage run --run <same-directory>`, followed by `--stage analyze --run <same-directory>`. The existing accepted run should be retained as evidence. The prepare stage reads the existing Ninja build inputs and writes its outputs only into the new directory."]
    report = "\n".join(lines) + "\n"
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    (ROOT / "docs/light_field/SSAT_SIGMA6_ANGULAR2_CUTOFF2_COVERAGE.md").write_text(report, encoding="utf-8")
    colors = ["#d97706", "#2563eb"]
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    xs = [labels[n] for n in NAMES]
    for ax, k, title in zip(axes[0], METRICS, ("MAPE ↓", "RMSE ↓", "Relative RMSE ↓")):
        for i, row in enumerate(results["records"]):
            values = np.array([r[k] for r in row["perSeed"]])
            ax.bar(i, values.mean(), color=colors[i], width=.55)
            ax.errorbar(i, values.mean(), yerr=values.std(ddof=1) / np.sqrt(8), color="black", capsize=4)
        ax.set_xticks(range(2), xs)
        ax.set_title(title + " (mean ± SE)")
    axes[1, 0].bar(xs, [r["medianMs"] for r in results["records"]], color=colors)
    axes[1, 0].set_title("Whole-frame time (ms) ↓")
    axes[1, 1].bar(xs, [selections[n]["meanDistinctPerFrame"] for n in NAMES], color=colors)
    axes[1, 1].set_title("Distinct neighbours across 3 rounds")
    for n, c in zip(NAMES, colors):
        h = np.array(selections[n]["verticalHistogram"])
        axes[1, 2].plot(range(-4, 5), h / h.sum() * 100, marker="o", label=labels[n], color=c)
    axes[1, 2].set_title("Selected row offsets")
    axes[1, 2].set_ylabel("% of valid selected slots")
    axes[1, 2].set_xlabel("Candidate row − target row")
    axes[1, 2].legend()
    fig.suptitle("Cornell · spatial σ 6 · angular σ 2 · view cutoff 2 · 8 paired seeds")
    fig.savefig(out / "results.png", dpi=160)
    plt.close(fig)
    shutil.copy2(Path(__file__), out / "tools" / Path(__file__).name)
    print(json.dumps({r["name"]:dict(metrics=r["meanMetrics"], medianMs=r["medianMs"],
        distinct=selections[r["name"]]["meanDistinctPerFrame"], paired=r["paired"]) for r in results["records"]}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path)
    p.add_argument("--stage", choices=("prepare", "run", "analyze"), default="prepare")
    args = p.parse_args()
    out = args.run or OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print("OUTPUT", out, flush=True)
    if args.stage == "prepare":
        prepare(out)
    elif args.stage == "run":
        run(out)
    else:
        analyze(out)


if __name__ == "__main__":
    main()

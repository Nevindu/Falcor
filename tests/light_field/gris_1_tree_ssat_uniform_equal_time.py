"""One-tree uniform PrunedRace versus measured-time PT, using the validated XY3/U2 runtime.

The archived experiment implements uniform scoring in isolated shaders. It is
not a user-facing renderer option. Both arms use an identical frozen copy.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import gris_32_tree_epi_uniform_equal_time as common
from gris_32_tree_equal_time import ROOT, SEEDS, METRICS, PrimaryScorer, read_rgb, read_json, write_json, sha

HERE = Path(__file__).resolve().parent
BASE = Path("D:/Falcor9-Benchmarks/ssat_uniform/20261011-quick-full-xy3")
RUNTIME = BASE / "runtime"
WORKER = common.WORKER
PROTOCOL = ROOT / "docs/light_field/SSAT_UNIFORM_1_TREE_EQUAL_TIME_PROTOCOL.md"
OUTPUT = ROOT / "build/lf-ssat-uniform-1tree-equal-time"
SCENE = common.SCENE
VARIANT = dict(selector="SSAT/PrunedRace", weighting="Uniform, one per distinct eligible candidate",
               spatialOffsetsX=[-3, 0, 3], spatialOffsetsY=[-3, 0, 3], angularOffsets=list(range(-3, 4)),
               queryCount=63, gatherRadius=1, angularCutoff=2, compatibility="None")


def configuration(base, method, phase, pt_spp=1):
    if method not in ("reuse", "pt") or phase not in ("smoke", "timing", "quality"):
        raise ValueError("Unknown arm or phase")
    if not 1 <= pt_spp <= 128:
        raise ValueError("PT SPP must be in [1,128]")
    if base.get("initialTrees", 1) != 1:
        raise ValueError("This benchmark requires one fresh RIS tree")
    opts = copy.deepcopy(base["options"])
    opts.update(samplesPerPixel=1 if method == "reuse" else pt_spp, useReSTIRPT=method == "reuse", fixedSeed=900000)
    rt = opts["reSTIRPathTracingOptions"]
    rt["useTemporalResampling"] = False
    for key, default in (("retraceScheduleType", "Compact"), ("useReservoirCompression", False)):
        if rt.pop(key, default) != default:
            raise ValueError(f"Non-serialized renderer option differs: {key}")
    lf = opts["lightFieldOptions"]
    lf.update(repurposing=False, rounds=3, neighbors="JointSpatioAngular", spatialNeighbors=3, angularNeighbors=3,
              jointPoolBuilder="SSAT", jointNeighborSelection="Weighted", ssatSampler="PrunedRace",
              ssatGatherRadius=1, ssatSpatialSigma=6., ssatAngularSigma=2., ssatCompatibility="None",
              angularRefill=False, reuseSchedule="Direct", cacheJointNeighbors=True,
              neighborDiagnosticSamples=0, profileReuseStages=False, measureReuseSuccess=False,
              validateTransport=method == "reuse" and phase == "smoke")
    if method == "pt":
        lf.update(neighbors="None", jointPoolBuilder="Analytic", jointNeighborSelection="RankedPool",
                  ssatSampler="Race", rounds=1)
    return dict(method=method, phase=phase, options=opts, scene=base["scene"],
                dimensions=[65, 33] if phase == "smoke" else [1440, 2560],
                seeds=list(SEEDS[:2] if phase == "smoke" else SEEDS),
                timingWarmup=common.WARMUP, timingTrials=common.TRIALS)


def tracked_inputs():
    paths = [Path(__file__), PROTOCOL, WORKER, Path(common.__file__), Path(common.ssat.__file__), SCENE,
             BASE / "manifest.json", BASE / "results.json", BASE / "uniform-1/configuration.json",
             BASE / "uniform-1/effective-properties.json", BASE / "calibration.json", BASE / "metric-schema.json"]
    paths += [BASE / n for n in ("LFSSAT-uniform.slang", "LFNeighbors.slang", "Oracle-uniform.slang")]
    paths += [RUNTIME / n for n in ("Mogwai.exe", "FalcorTest.exe", "Falcor.dll", "plugins/PathTracer.dll",
              "shaders/ReSTIRPathTracing/LFSSAT.slang", "shaders/ReSTIRPathTracing/LFNeighbors.slang",
              "shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang")]
    return {str(p): sha(p) for p in paths}


def prerequisites():
    old, scores = read_json(BASE / "manifest.json"), read_json(BASE / "results.json")
    if old["status"] != "complete" or scores["status"] != "complete" or not scores["exhaustiveGPUOraclePassed"]:
        raise RuntimeError("Uniform source campaign did not complete validation")
    common.check_subset(old, dict(spatialOffsets=dict(x=[-3, 0, 3], y=[-3, 0, 3]),
                                 angularOffsets=list(range(-3, 4)), angularCutoff=2), "uniform support")
    for source, deployed in (("LFSSAT-uniform.slang", "shaders/ReSTIRPathTracing/LFSSAT.slang"),
                             ("LFNeighbors.slang", "shaders/ReSTIRPathTracing/LFNeighbors.slang"),
                             ("Oracle-uniform.slang", "shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang")):
        if sha(BASE / source) != old["artifactsSHA256"][source] or sha(RUNTIME / deployed) != sha(BASE / source):
            raise RuntimeError(f"Archived variant changed: {source}")
    if sha(RUNTIME / "plugins/PathTracer.dll") != old["pluginSHA256"]:
        raise RuntimeError("Archived uniform plugin changed")
    original = read_json(common.ssat.OLD_MANIFEST)
    reference = Path(old["reference"])
    if sha(reference) != old["referenceSha256"] or sha(reference) != original["referenceSHA256"]:
        raise RuntimeError("Frozen 4096-SPP reference changed")
    if tuple(old["seeds"]) != SEEDS or tuple(original["seeds"]) != SEEDS or original["referenceSPP"] != 4096:
        raise RuntimeError("Reference or seed schedule differs")
    cfg = read_json(BASE / "uniform-1/configuration.json")
    ref_cfg = read_json(Path(original["reference"]).parent / "configuration.json")
    if cfg["camera"] != ref_cfg["camera"] or cfg["dimensions"] != ref_cfg["dimensions"] or cfg["dimensions"] != [1440, 2560]:
        raise RuntimeError("Reference camera or dimensions differ")
    for key in common.TRANSPORT:
        if cfg["options"][key] != ref_cfg["options"][key]:
            raise RuntimeError(f"Reference transport differs: {key}")
    for key in ("representation", "filter", "boundary"):
        if cfg["options"]["lightFieldOptions"][key] != ref_cfg["options"]["lightFieldOptions"][key]:
            raise RuntimeError(f"Reference LF measurement differs: {key}")
    calibration = BASE / "calibration.json"
    if sha(calibration) != sha(common.ssat.CALIBRATION):
        raise RuntimeError("Calibration differs from reference campaign")
    scorer = PrimaryScorer(read_rgb(reference), original["protocol"])
    observed = scorer(read_rgb(BASE / "uniform-1/sample-00.PathTracer.color.0.exr"))
    if any(abs(observed[k] - scores["perSeed"][0][k]) > 1e-12 for k in METRICS):
        raise RuntimeError("Metric scorer does not reproduce saved uniform scores")
    base = dict(initialTrees=1, options=cfg["options"], scene=str(SCENE.resolve()))
    effective = read_json(BASE / "uniform-1/effective-properties.json")
    for key in ("useNEE", "useMIS", "useBSDFSampling", "misHeuristic", "misPowerExponent", "sampleGenerator", "useRTXDI"):
        base["options"][key] = effective[key]
    return dict(base=base, reference=reference, referenceConfig=ref_cfg, calibration=calibration,
                manifest=original, hashes=tracked_inputs())


def plan(inputs, output):
    ancestor = output.resolve()
    while not ancestor.exists():
        ancestor = ancestor.parent
    runtime_bytes = sum(p.stat().st_size for p in common.runtime_files(RUNTIME))
    free = shutil.disk_usage(ancestor).free
    return dict(initialTrees=1, selector=VARIANT, sourceCampaign=str(BASE), runtimeSource=str(RUNTIME),
        outputRoot=str(output.resolve()), dimensions=[1440, 2560], rounds=3, neighbors=6,
        expectedTargets=11059200, expectedFreshTrees=11059200, seeds=list(SEEDS),
        referenceSHA256=sha(inputs["reference"]), referenceSPP=4096,
        reuseConfiguration=configuration(inputs["base"], "reuse", "quality"),
        ptTemplate=configuration(inputs["base"], "pt", "quality"),
        metricSchema=inputs["manifest"]["protocol"],
        timeError="t_ms * mean(per-seed error squared); MAPE uses ratios",
        processCount="26 + 3P, plus 9 per additional timing-boundary calibration; includes one GPU oracle",
        timing=dict(warmup=24, measured=16, freshProcessesPerSetting=3, maxProcessMedianCV=.05,
                    match="largest measured under-budget integer PT SPP, adjacent over-budget SPP",
                    calibration="three rotating-order repeats, adjust from timing only up to three attempts",
                    verification="same rotating order after quality; require <=5% drift and unchanged bracket"),
        qualityRegression="All eight uniform PrunedRace captures must match the archived control bitwise",
        storage=dict(runtimeBytes=runtime_bytes, requiredFreeBytes=runtime_bytes + 8 * 1024**3,
                     freeBytes=free, sufficient=free >= runtime_bytes + 8 * 1024**3), hashes=inputs["hashes"])


def idle_and_unchanged(inputs):
    query = "@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id"
    busy = subprocess.run(["powershell", "-NoProfile", "-Command", query], capture_output=True, text=True)
    if busy.stdout.strip():
        raise RuntimeError("Another native renderer or GPU test is active")
    if tracked_inputs() != inputs["hashes"]:
        raise RuntimeError("Archived variant or benchmark scripts changed during campaign")


def run_worker(root, label, cfg, inputs):
    idle_and_unchanged(inputs)
    folder = root / label
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "settings.json", cfg)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    env.update(LF_EQUAL_TIME_SETTINGS=str(folder / "settings.json"), LF_EQUAL_TIME_OUTPUT=str(folder),
               FALCOR_DEVMODE="0", PYTHONDONTWRITEBYTECODE="1")
    print("START", label, flush=True)
    start = time.perf_counter()
    with (folder / "process.log").open("w", encoding="utf-8") as log:
        process = subprocess.run([str(root / "runtime/Mogwai.exe"), "--headless", "--device-type", "d3d12",
            "--script", str(root / WORKER.name)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    write_json(folder / "process-result.json", dict(exitCode=process.returncode, seconds=time.perf_counter() - start))
    if process.returncode or not (folder / "completion.json").is_file() or not read_json(folder / "completion.json")["complete"]:
        raise RuntimeError(f"Native worker failed: {folder}")
    common.audit(folder, cfg, inputs)
    return folder


def audit_statistics(stats, dimensions, smoke):
    targets = 3 * math.prod(dimensions)
    # This archived statistics schema omits jointPoolBuilder. common.audit()
    # checks that option against effective properties for every process.
    common.check_subset(stats, dict(targets=targets, freshPaths=targets, anchorShifts=0, temporalDomains=0,
        temporalDispatchesThisFrame=0, jointNeighborSelection="Weighted",
        ssatSampler="PrunedRace", ssatCompatibility="None", reuseCandidateSlots=6,
        compatibilityHitBytes=0, ssatQueriesPerInteriorTarget=63), "statistics")
    if smoke:
        for k in ("identityFailures", "inverseFailures", "repeatedIdentityFailures", "reuseInverseFailures",
                  "reuseIdentityFailures", "rejectedDeltaConnectionFailures"):
            if stats[k] != 0:
                raise AssertionError(f"Transport smoke failed: {k}")
        if stats["reuseInverseTests"] <= 0:
            raise AssertionError("Smoke did not exercise inverse checks")


def capture_arm(root, inputs, method, phase, pt_spp=1):
    import numpy as np
    import OpenEXR
    cfg = configuration(inputs["base"], method, phase, pt_spp)
    folder = run_worker(root, f"{phase}/{method}", cfg, inputs)
    samples = read_json(folder / "samples.json")
    if [s["seed"] for s in samples] != cfg["seeds"]:
        raise AssertionError("Capture seed schedule differs")
    scorer = PrimaryScorer(read_rgb(inputs["reference"]), inputs["manifest"]["protocol"]) if phase == "quality" else None
    rows = []
    for i, sample in enumerate(samples):
        captures = list(folder.glob(f"sample-{i:02d}.*.exr"))
        if len(captures) != 1:
            raise AssertionError("Missing or duplicate capture")
        if phase == "quality":
            rgb = read_rgb(captures[0])
        else:
            with OpenEXR.File(str(captures[0])) as image:
                rgb = next(iter(image.channels().values())).pixels[..., :3].copy()
        if list(rgb.shape) != [cfg["dimensions"][1], cfg["dimensions"][0], 3] or not np.isfinite(rgb).all() or (rgb < 0).any() or not (rgb > 0).any():
            raise AssertionError("Invalid HDR capture")
        if method == "reuse":
            audit_statistics(sample["statistics"], cfg["dimensions"], phase == "smoke")
            if phase == "quality" and not np.array_equal(rgb, read_rgb(BASE / "uniform-1" / captures[0].name)):
                raise AssertionError("Uniform PrunedRace image differs from saved control")
        rows.append(dict(seed=sample["seed"], capture=str(captures[0].relative_to(root)), sha256=sha(captures[0]),
                         **(scorer(rgb) if scorer else {})))
    write_json(root / f"{phase}-{method}-scores.json", rows)
    return rows


def gpu_oracle(root, inputs):
    idle_and_unchanged(inputs)
    folder = root / "gpu-oracle"
    folder.mkdir()
    print("START GPU uniform selection oracle", flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    env["FALCOR_DEVMODE"] = "0"
    with (folder / "process.log").open("w", encoding="utf-8") as log:
        done = subprocess.run([str(root / "runtime/FalcorTest.exe"), "--device-type", "d3d12",
            "--test-case", "LightFieldSSATPruned"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    write_json(folder / "process-result.json", dict(exitCode=done.returncode))
    if done.returncode or "[  PASSED  ] 1 test." not in (folder / "process.log").read_text(encoding="utf-8", errors="replace"):
        raise RuntimeError("GPU uniform selection oracle failed")


def campaign(output, inputs):
    prepared = plan(inputs, output)
    if not prepared["storage"]["sufficient"]:
        raise RuntimeError("Insufficient disk space")
    root = output.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="preparing", createdUtc=datetime.now(timezone.utc).isoformat(), plan=prepared)
    write_json(root / "manifest.json", manifest)
    try:
        shutil.copytree(RUNTIME, root / "runtime", ignore=common.IGNORE)
        for p in (Path(__file__), Path(common.__file__), Path(common.ssat.__file__), WORKER, PROTOCOL):
            shutil.copy2(p, root / p.name)
        for name in ("LFSSAT-uniform.slang", "LFNeighbors.slang", "Oracle-uniform.slang"):
            shutil.copy2(BASE / name, root / name)
        input_hashes = {}
        for p, name in ((inputs["reference"], "reference-4096spp.exr"), (inputs["calibration"], "calibration.json"),
                        (SCENE, "cornell_box.pyscene")):
            shutil.copy2(p, root / name)
            if sha(p) != sha(root / name):
                raise RuntimeError("Copied input differs")
            input_hashes[name] = sha(root / name)
        runtime_hashes = {str(p.relative_to(root / "runtime")): sha(p) for p in common.runtime_files(root / "runtime")}
        inputs["reference"] = root / "reference-4096spp.exr"
        inputs["base"]["scene"] = str(root / "cornell_box.pyscene")
        inputs["base"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(root / "calibration.json")
        manifest.update(status="running", runtimeHashes=runtime_hashes, inputHashes=input_hashes)
        write_json(root / "manifest.json", manifest)
        write_json(root / "frozen-base.json", inputs["base"])
        (root / "gpu-before.txt").write_bytes(subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu", "--format=csv"]))
        (root / "git-head.txt").write_bytes(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT))
        (root / "git-status.txt").write_bytes(subprocess.check_output(["git", "status", "--short"], cwd=ROOT))
        gpu_oracle(root, inputs)
        capture_arm(root, inputs, "reuse", "smoke")
        capture_arm(root, inputs, "pt", "smoke")
        selection = common.timing_campaign(root, inputs, configuration, run_worker)
        rows = {m: capture_arm(root, inputs, m, "quality", selection["ptSpp"]) for m in ("reuse", "pt")}
        timing = common.verify_timing(root, inputs, selection, configuration, run_worker)
        result = common.summarize_results(rows, timing, selection, inputs)
        result.pop("epiSelection")
        result.update(selector=VARIANT, uniformControlBitwiseMatches=8, exhaustiveGPUOraclePassed=True)
        if (tracked_inputs() != inputs["hashes"] or
                any(sha(root / "runtime" / p) != h for p, h in runtime_hashes.items()) or
                any(sha(root / p) != h for p, h in input_hashes.items())):
            raise RuntimeError("Frozen runtime, input or benchmark provenance changed")
        write_json(root / "results.json", result)
        lines = ["# One-tree uniform PrunedRace versus matched-time PT", "",
            "Cornell 1440x2560; 1 fresh RIS tree; 3 joint reuse rounds; 6 neighbours; "
            "X/Y {-3,0,+3}; angular offsets {-3,...,+3}; 63 queries; radius-one gathers; guarded +/-2 angular cutoff. "
            "Uniform weight 1 per distinct admitted candidate. Temporal/repurposing/compatibility/accumulation off.", "",
            f"PT{result['ptSpp']}: {result['utilizationPercent']:.3f}% budget utilization; {result['unusedMs']:.3f} ms unused. "
            f"Next PT{result['nextPtSpp']}: {timing['pt-next']['robustMedianMs']:.3f} ms (over budget).", "",
            "| Method | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, row in result["rows"].items():
            m, e = row["metrics"], row["timeMeanSquaredError"]
            lines.append(f"| {name} | {row['frameMs']:.3f} | {m['rmse_subpixel']['mean']:.6f} | "
                         f"{m['relrmse_subpixel']['mean']:.6f} | {100*m['mape_subpixel']['mean']:.4f} | "
                         f"{e['rmse_subpixel']:.5f} | {e['relrmse_subpixel']:.5f} | {e['mape_subpixel']:.5f} |")
        lines += ["", "Scores are means of eight individual raw HDR outputs, against the same frozen 4096-SPP reference. "
                  "Times are final rotating-order medians of three process medians (24 warmup, 16 measured frames each). "
                  "Time-error is t_ms * mean(E_seed²); MAPE uses ratios and its product is heuristic. "
                  "See results.json for SD, SE, paired 95% intervals and every timing sample. "
                  "Finite-reference and timing uncertainty are not included in the descriptive paired intervals.", "",
                  "GPU exhaustive selection/eligibility/weight-bound oracle passed. All eight PrunedRace images "
                  "match the saved uniform control bitwise. Both methods used the same frozen historical uniform "
                  "runtime, not the current default renderer. Input/runtime/provenance and transport smoke checks passed."]
        (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest.update(status="accepted", runtimeUnchanged=True, provenanceUnchanged=True, uniformControlBitwiseMatches=8)
    except BaseException as error:
        manifest.update(status="partial", failure=repr(error))
        raise
    finally:
        manifest["finishedUtc"] = datetime.now(timezone.utc).isoformat()
        write_json(root / "manifest.json", manifest)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"))
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    inputs = prerequisites()
    prepared = plan(inputs, args.output_root)
    if args.action == "run":
        print("ACCEPTED", campaign(args.output_root, inputs), flush=True)
    else:
        print(json.dumps(dict(status="checked-not-run", storage=prepared["storage"], selector=VARIANT,
                              referenceSHA256=prepared["referenceSHA256"]), indent=2))
        if not prepared["storage"]["sufficient"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

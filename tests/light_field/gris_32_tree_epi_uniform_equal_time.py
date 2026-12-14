"""Prepare/check/run offline EPI (1 or 32 trees) versus measured-time LF PT.

`plan` and `check` never launch Mogwai. Only `run` renders. Reuses the SSAT
32-tree campaign's metric scorer, timing summary and integer-SPP search.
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
import statistics as st
import subprocess
import time

import gris_32_tree_equal_time as ssat
from gris_32_tree_equal_time import (
    ROOT, DEPLOY, SEEDS, METRICS, PrimaryScorer, read_json, write_json,
    read_rgb, sha, select_pt_spp, summarize_timing, metric_summary,
)

HERE = Path(__file__).resolve().parent
WORKER = HERE / "render_gris_32_tree_epi_uniform_equal_time.py"
PROTOCOL = ROOT / "docs/light_field/EPI_UNIFORM_32_TREE_EQUAL_TIME_PROTOCOL.md"
ONE_TREE_PROTOCOL = ROOT / "docs/light_field/EPI_UNIFORM_1_TREE_EQUAL_TIME_PROTOCOL.md"
GAUSSIAN_PROTOCOL = ROOT / "docs/light_field/EPI_GAUSSIAN_4_4_32_TREE_EQUAL_TIME_PROTOCOL.md"
EPI_BASE = ROOT / "build/lf-epi-compatibility/20261011/campaign-specialized"
DEFAULT_OUTPUT = ROOT / "build/lf-epi-uniform-32tree-equal-time"
SCENE = ROOT / "media/test_scenes/cornell_box.pyscene"
WARMUP, TRIALS, REPEATS = 24, 16, 3
IGNORE = shutil.ignore_patterns("*.pdb", "*.lib", "*.exp", "*.log", "*.pyc", "__pycache__", ".shadercache")
TRANSPORT = ("tracePassMode", "useSER", "maxSurfaceBounces", "maxDiffuseBounces",
             "maxSpecularBounces", "maxTransmissionBounces", "useRussianRoulette", "emissiveSampler")


def selection_settings(base):
    mode = base.get("epiScoreMode", "Uniform")
    x, y = base.get("epiSigmaX", 1.), base.get("epiSigmaY", 1.)
    if mode not in ("Uniform", "Gaussian"):
        raise ValueError("EPI score mode must be Uniform or Gaussian")
    if any(not math.isfinite(v) or v <= 0 for v in (x, y)):
        raise ValueError("EPI sigmas must be finite and positive")
    return dict(epiScoreMode=mode, epiSigmaX=x, epiSigmaY=y)


def interleaved_calibration_required(base):
    return base.get("initialTrees", 32) == 1 or selection_settings(base)["epiScoreMode"] == "Gaussian"


def configuration(base, method, phase, pt_spp=1):
    if method not in ("reuse", "pt") or phase not in ("timing", "quality", "smoke"):
        raise ValueError("Unknown benchmark arm or phase")
    if not 1 <= pt_spp <= 128:
        raise ValueError("Conventional LF PT SPP must be in [1,128]")
    trees = base.get("initialTrees", 32)
    if trees not in (1, 32):
        raise ValueError("This benchmark supports one or 32 initial trees")
    options = copy.deepcopy(base["options"])
    options.update(samplesPerPixel=trees if method == "reuse" else pt_spp,
                   useReSTIRPT=method == "reuse", fixedSeed=900000)
    options["reSTIRPathTracingOptions"]["useTemporalResampling"] = False
    # Historical recipes contain these two keys, but Options::serialize()
    # neither reads nor writes them. Keep their existing C++ defaults instead
    # of pretending they can be set and round-trip audited through properties.
    for key, default in (("retraceScheduleType", "Compact"), ("useReservoirCompression", False)):
        if options["reSTIRPathTracingOptions"].pop(key, default) != default:
            raise ValueError(f"Unsupported override of non-serialized option: {key}")
    lf = options["lightFieldOptions"]
    lf.update(repurposing=False, rounds=3, neighbors="JointSpatioAngular",
              jointPoolBuilder="EPI", jointNeighborSelection="Weighted", ssatSampler="Race",
              spatialNeighbors=0, angularNeighbors=0, angularRadius=4,
              epiNeighbors=6, epiSourceViewBudget=8, epiRowRadius=1,
              epiGuidance="PrimaryHit", epiLookup="Arithmetic", epiSharedCandidates=True,
              **selection_settings(base), epiDistanceCutoff=0.,
              epiCompatibilityAlpha=0., ssatCompatibility="None", angularRefill=False,
              reuseSchedule="Direct", cacheJointNeighbors=True,
              neighborDiagnosticSamples=0, validateTransport=phase == "smoke" and method == "reuse",
              profileReuseStages=False, measureReuseSuccess=False)
    if method == "pt":
        lf.update(neighbors="None", jointPoolBuilder="Analytic", jointNeighborSelection="RankedPool", rounds=1)
    return dict(method=method, phase=phase, options=options, scene=base["scene"],
                dimensions=[65, 33] if phase == "smoke" else [1440, 2560],
                seeds=list(SEEDS[:2] if phase == "smoke" else SEEDS),
                timingWarmup=WARMUP, timingTrials=TRIALS)


def provenance():
    hashes = ssat.provenance()
    for path in (Path(__file__), WORKER, PROTOCOL, ONE_TREE_PROTOCOL, GAUSSIAN_PROTOCOL, SCENE):
        hashes[str(path.relative_to(ROOT))] = sha(path)
    return hashes


def prerequisites():
    manifest = read_json(ssat.OLD_MANIFEST)
    reference = Path(manifest["reference"])
    if manifest["referenceSPP"] != 4096 or sha(reference) != manifest["referenceSHA256"]:
        raise RuntimeError("4096-SPP reference differs from saved SSAT campaign")
    if tuple(manifest["seeds"]) != SEEDS:
        raise RuntimeError("Reference seed schedule differs")
    ref_config = read_json(reference.parent / "configuration.json")
    epi = read_json(EPI_BASE / "uniform-run1/configuration.json")
    saved = read_json(EPI_BASE / "results.json")
    if saved["status"] != "complete" or epi["camera"] != ref_config["camera"]:
        raise RuntimeError("EPI baseline incomplete or camera differs")
    if epi["dimensions"] != [1440, 2560] or ref_config["dimensions"] != [1440, 2560]:
        raise RuntimeError("Native/reference dimensions differ")
    for key in TRANSPORT:
        if epi["options"].get(key) != ref_config["options"].get(key):
            raise RuntimeError(f"Reference transport mismatch: {key}")
    for key in ("representation", "filter", "boundary"):
        if epi["options"]["lightFieldOptions"][key] != ref_config["options"]["lightFieldOptions"][key]:
            raise RuntimeError(f"Reference LF measurement mismatch: {key}")
    calibration = EPI_BASE / "calibration.json"
    if sha(calibration) != sha(ssat.CALIBRATION):
        raise RuntimeError("EPI and SSAT reference calibrations differ")
    scorer = PrimaryScorer(read_rgb(reference), manifest["protocol"])
    # Read-only regression on existing data; no native process is launched.
    baseline_image = EPI_BASE / "uniform-run1/sample-00.PathTracer.color.0.exr"
    observed = scorer(read_rgb(baseline_image))
    expected = saved["records"]["uniform"]["perSeed"][0]
    if any(abs(observed[key] - expected[key]) > 1e-12 for key in METRICS):
        raise RuntimeError("Metric scorer does not reproduce saved uniform EPI scores")
    base = dict(options=epi["options"], scene=str(SCENE.resolve()))
    # Pin implicit lighting/sampling defaults from the measured uniform control.
    effective = read_json(EPI_BASE / "uniform-run1/effective-properties.json")
    for key in ("useNEE", "useMIS", "useBSDFSampling", "misHeuristic", "misPowerExponent",
                "sampleGenerator", "useRTXDI"):
        base["options"][key] = effective[key]
    base["options"]["lightFieldOptions"]["calibrationProfile"] = str(calibration)
    return dict(base=base, reference=reference, referenceConfig=ref_config,
                calibration=calibration, manifest=manifest, hashes=provenance())


def runtime_files(folder):
    for directory, dirs, files in os.walk(folder):
        excluded = IGNORE(directory, dirs + files)
        dirs[:] = [d for d in dirs if d not in excluded]
        for name in files:
            if name not in excluded:
                yield Path(directory) / name


def disk_plan(output_root):
    ancestor = output_root.resolve()
    while not ancestor.exists():
        ancestor = ancestor.parent
    runtime_bytes = sum(p.stat().st_size for p in runtime_files(DEPLOY))
    # 16 native FP32 RGBA estimates, reference, smokes, logs and conservative headroom.
    required = runtime_bytes + 8 * 1024**3
    free = shutil.disk_usage(ancestor).free
    return dict(runtimeBytes=runtime_bytes, requiredFreeBytes=required,
                freeBytes=free, sufficient=free >= required)


def plan(inputs, output_root):
    trees = inputs["base"].get("initialTrees", 32)
    result = dict(status="prepared-not-run", renderer="Falcor 9 D3D12 Release",
        outputRoot=str(output_root.resolve()), initialTrees=trees, rounds=3, neighbors=6,
        maximumCandidateAddresses=48, nativeDimensions=[1440, 2560],
        expectedTargets=11059200, expectedFreshTrees=trees * 11059200,
        temporalReuse=False, repurposing=False, accumulation=False,
        reference=str(inputs["reference"]), referenceSHA256=sha(inputs["reference"]),
        referenceSPP=4096, metricSchema=inputs["manifest"]["protocol"], seeds=list(SEEDS),
        reuseConfiguration=configuration(inputs["base"], "reuse", "quality"),
        ptTemplate=configuration(inputs["base"], "pt", "quality"),
        ptSpp="Measured at run time; template 1 is not the selected result",
        timing=dict(warmup=WARMUP, measured=TRIALS, processesPerSetting=REPEATS,
                    statistic="median of process medians", maxProcessMedianCV=.05,
                    match="largest PT SPP under budget; next SPP exceeds budget; cap 128",
                    verification="after quality, three counterbalanced repeats of reuse/PT/PT-next",
                    maxCalibrationToVerificationDrift=.05),
        metrics=list(METRICS), timeError="t_ms * mean(per-seed error squared); MAPE uses ratios",
        processCount="16 + 3*P; P is the number of distinct PT SPP candidates probed",
        phases=["two small smoke processes", "three EPI timing processes",
                "three processes per PT SPP probe", "two native quality processes (eight seeds each)",
                "nine counterbalanced timing verification processes"],
        storage=disk_plan(output_root), hashes=inputs["hashes"],
        remainingValidation=f"{trees}-tree EPI smoke and native GPU acceptance execute only on run")
    result["epiSelection"] = selection_settings(inputs["base"])
    if interleaved_calibration_required(inputs["base"]):
        result.update(processCount="25 + 3*P, plus nine per additional pre-quality boundary adjustment",
            preQualityCalibration="Three rotating EPI/PT/PT-next repeats; adjust boundary from timing only, up to three attempts")
        result["phases"].insert(3, "nine or more interleaved pre-quality boundary calibration processes")
    if trees == 1 and result["epiSelection"]["epiScoreMode"] == "Uniform":
        result["uniformRegression"] = "All eight one-tree EPI images must match the saved uniform control bitwise"
    if "boundaryRecovery" in inputs:
        result.update(boundaryRecovery=inputs["boundaryRecovery"], processCount=22,
            phases=["two small smoke processes", "nine interleaved boundary calibration processes",
                    "two quality processes", "nine interleaved verification processes"])
    return result


def check_subset(actual, expected, path="options"):
    for key, value in expected.items():
        if isinstance(value, dict):
            check_subset(actual.get(key, {}), value, f"{path}.{key}")
        elif actual.get(key) != value:
            raise AssertionError(f"{path}.{key}: expected {value!r}, got {actual.get(key)!r}")


def audit(folder, cfg, inputs):
    observed = read_json(folder / "configuration.json")
    # fixedSeed changes during warmup; all estimator/selection controls must match.
    expected = {k: v for k, v in cfg["options"].items() if k != "fixedSeed"}
    check_subset(read_json(folder / "effective-properties.json"), expected)
    if observed["dimensions"] != cfg["dimensions"] or observed["scene"] != cfg["scene"]:
        raise AssertionError("Scene or dimensions differ")
    if observed["accumulation"] != "None" or observed["profilerEnabled"]:
        raise AssertionError("Accumulation or profiling enabled")
    expected_camera = inputs["referenceConfig"]["camera"]
    for key, value in expected_camera.items():
        if cfg["phase"] == "smoke" and key == "aspectRatio":
            continue
        if observed["camera"][key] != value:
            raise AssertionError(f"Camera differs from reference: {key}")
    device = read_json(folder / "device.json")
    if device["api"] != "Direct3D 12":
        raise AssertionError("Unexpected graphics API")
    if "device" in inputs and device != inputs["device"]:
        raise AssertionError("GPU/device changed between processes")
    inputs["device"] = device


def audit_statistics(stats, dimensions, smoke=False, initial_trees=32):
    targets = 3 * math.prod(dimensions)
    check_subset(stats, dict(targets=targets, groups=targets, freshPaths=initial_trees * targets,
        anchorShifts=0, temporalDomains=0, temporalDispatchesThisFrame=0,
        jointPoolBuilder="EPI", jointNeighborSelection="Weighted", epiNeighbors=6,
        epiLookup="Arithmetic", epiGuidance="PrimaryHit", epiSharedCandidates=True,
        epiCompatibilityAlpha=0., compatibilityHitBytes=0, epiRowIndexBytes=0,
        reuseCandidateSlots=6), "statistics")
    if stats["epiPrimaryGuideBytes"] != 16 * targets:
        raise AssertionError("Missing per-target primary guide")
    if smoke:
        for key in ("identityFailures", "inverseFailures", "repeatedIdentityFailures",
                    "reuseInverseFailures", "reuseIdentityFailures", "rejectedDeltaConnectionFailures"):
            if stats[key] != 0:
                raise AssertionError(f"Transport smoke failed: {key}")
        if stats["reuseInverseTests"] <= 0:
            raise AssertionError("Smoke did not exercise reuse inverse checks")


def run_worker(root, label, cfg, inputs):
    # Never terminate another workload. Refuse overlapping native renderer jobs.
    query = "@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id"
    busy = subprocess.run(["powershell", "-NoProfile", "-Command", query], capture_output=True, text=True)
    if busy.stdout.strip():
        raise RuntimeError("Another Mogwai/FalcorTest process is active")
    if provenance() != inputs["hashes"]:
        raise RuntimeError("Source/deployment changed during campaign")
    folder = root / label
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "settings.json", cfg)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    env.update(LF_EQUAL_TIME_SETTINGS=str(folder / "settings.json"), LF_EQUAL_TIME_OUTPUT=str(folder),
               FALCOR_DEVMODE="0", PYTHONDONTWRITEBYTECODE="1")
    start = time.perf_counter()
    print("START", label, flush=True)
    with (folder / "process.log").open("w", encoding="utf-8") as log:
        try:
            process = subprocess.run([str(root / "runtime/Mogwai.exe"), "--headless", "--device-type", "d3d12",
                "--script", str(root / WORKER.name)], cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, timeout=3600)
            code = process.returncode
        except subprocess.TimeoutExpired:
            code = -1
    write_json(folder / "process-result.json", dict(exitCode=code, seconds=time.perf_counter() - start))
    if code or not (folder / "completion.json").is_file() or not read_json(folder / "completion.json")["complete"]:
        raise RuntimeError(f"Native worker failed: {folder}")
    audit(folder, cfg, inputs)
    return folder


def samples_from(folder):
    timing = read_json(folder / "timing.json")
    values = timing["samplesMs"]
    if len(values) != TRIALS or any(not math.isfinite(x) or x <= 0 for x in values):
        raise AssertionError("Invalid timing samples")
    check_subset(timing, dict(warmupTrials=WARMUP, measuredTrials=TRIALS,
                             profilerEnabled=False, captureEnabled=False, statisticsReadback=False))
    return values


def stable(row):
    if row["processMedianCv"] > .05:
        raise RuntimeError("Process-median timing CV exceeds 5%; calibration not accepted")


def timing_campaign(root, inputs, configuration_fn=None, worker_fn=None):
    configure = configuration_fn or configuration
    launch = worker_fn or run_worker
    if "boundaryRecovery" in inputs:
        spp = inputs["boundaryRecovery"]["ptSpp"]
        rows = interleaved_times(root, inputs, spp, "calibration", configure, launch)
        for row in rows.values():
            stable(row)
        if not rows["pt"]["robustMedianMs"] <= rows["reuse"]["robustMedianMs"] < rows["pt-next"]["robustMedianMs"]:
            raise RuntimeError("Interleaved recovery calibration does not bracket the proposed PT SPP")
        selection = dict(target=rows["reuse"], pt=rows["pt"], nextPt=rows["pt-next"],
                         ptSpp=spp, nextSpp=spp + 1, boundaryRecovery=inputs["boundaryRecovery"])
        write_json(root / "timing-selection.json", selection)
        return selection
    records = {}
    def measure(method, spp):
        key = f"{method}-s{spp:03d}"
        if key not in records:
            cfg = configure(inputs["base"], method, "timing", spp)
            rows = [samples_from(launch(root, f"timing/{key}-r{i}", cfg, inputs)) for i in range(REPEATS)]
            records[key] = dict(method=method, spp=spp, **summarize_timing(rows))
            write_json(root / "timing-summary.json", records)
        return records[key]
    target = measure("reuse", inputs["base"].get("initialTrees", 32))
    stable(target)
    match = select_pt_spp(target["robustMedianMs"], lambda spp: measure("pt", spp))
    stable(match["pt"])
    stable(match["nextPt"])
    selection = dict(target=target, **match)
    tested_pt = sorted((r["spp"], r["robustMedianMs"]) for r in records.values() if r["method"] == "pt")
    if any(b[1] < a[1] for a, b in zip(tested_pt, tested_pt[1:])):
        raise RuntimeError("Measured PT times are not monotonic in SPP; integer boundary is ambiguous")
    write_json(root / "timing-selection.json", selection)
    if interleaved_calibration_required(inputs["base"]):
        # Establish the boundary under the same rotating schedule as
        # final verification, before looking at any new quality captures.
        spp = selection["ptSpp"]
        for attempt in range(3):
            rows = interleaved_times(root, inputs, spp, f"calibration-{attempt}", configure, launch)
            for row in rows.values():
                stable(row)
            budget = rows["reuse"]["robustMedianMs"]
            if rows["pt"]["robustMedianMs"] <= budget < rows["pt-next"]["robustMedianMs"]:
                selection = dict(target=rows["reuse"], pt=rows["pt"], nextPt=rows["pt-next"],
                                 ptSpp=spp, nextSpp=spp + 1, search=selection,
                                 calibration="Rotating-order EPI/PT/PT-next before quality")
                write_json(root / "timing-selection.json", selection)
                return selection
            spp += 1 if rows["pt-next"]["robustMedianMs"] <= budget else -1
            if not 1 <= spp < 128:
                raise RuntimeError("Interleaved boundary adjustment exceeds supported SPP")
        raise RuntimeError("Interleaved timing boundary did not stabilize in three attempts")
    return selection


def interleaved_times(root, inputs, pt_spp, phase, configuration_fn=None, worker_fn=None):
    configure = configuration_fn or configuration
    launch = worker_fn or run_worker
    choices = {"reuse": ("reuse", inputs["base"].get("initialTrees", 32)),
               "pt": ("pt", pt_spp), "pt-next": ("pt", pt_spp + 1)}
    rows = {name: [] for name in choices}
    names = list(choices)
    for repeat in range(3):
        for name in names[repeat:] + names[:repeat]:
            method, spp = choices[name]
            cfg = configure(inputs["base"], method, "timing", spp)
            rows[name].append(samples_from(launch(root, f"{phase}/{name}-r{repeat}", cfg, inputs)))
    summary = {name: summarize_timing(values) for name, values in rows.items()}
    write_json(root / f"timing-{phase}.json", summary)
    return summary


def verify_timing(root, inputs, selection, configuration_fn=None, worker_fn=None):
    summary = interleaved_times(root, inputs, selection["ptSpp"], "verification", configuration_fn, worker_fn)
    for name, previous in (("reuse", "target"), ("pt", "pt"), ("pt-next", "nextPt")):
        stable(summary[name])
        if abs(summary[name]["robustMedianMs"] / selection[previous]["robustMedianMs"] - 1) > .05:
            raise RuntimeError("Calibration-to-verification drift exceeds 5%")
    t = {name: row["robustMedianMs"] for name, row in summary.items()}
    if not t["pt"] <= t["reuse"] < t["pt-next"]:
        raise RuntimeError("Final PT integer-SPP boundary no longer brackets EPI; do not report an equal-time win")
    return summary


def capture_arm(root, inputs, method, phase, pt_spp=1):
    import numpy as np
    import OpenEXR
    cfg = configuration(inputs["base"], method, phase, pt_spp)
    folder = run_worker(root, f"{phase}/{method}", cfg, inputs)
    samples = read_json(folder / "samples.json")
    if [s["seed"] for s in samples] != cfg["seeds"]:
        raise AssertionError("Quality seed schedule differs")
    scorer = PrimaryScorer(read_rgb(inputs["reference"]), inputs["manifest"]["protocol"]) if phase == "quality" else None
    rows = []
    for i, sample in enumerate(samples):
        captures = list(folder.glob(f"sample-{i:02d}.*.exr"))
        if len(captures) != 1:
            raise AssertionError("Missing or duplicate HDR capture")
        if method == "reuse":
            audit_statistics(sample["statistics"], cfg["dimensions"], phase == "smoke", cfg["options"]["samplesPerPixel"])
        if scorer:
            rgb = read_rgb(captures[0])
            scores = scorer(rgb)
            if (method == "reuse" and cfg["options"]["samplesPerPixel"] == 1
                    and cfg["options"]["lightFieldOptions"]["epiScoreMode"] == "Uniform"):
                control = EPI_BASE / "uniform-run1" / f"sample-{i:02d}.PathTracer.color.0.exr"
                if not np.array_equal(rgb, read_rgb(control)):
                    raise AssertionError("One-tree uniform EPI differs from the saved image control")
        else:
            with OpenEXR.File(str(captures[0])) as exr:
                image = next(iter(exr.channels().values())).pixels[..., :3]
                if image.shape != (33, 65, 3) or not np.isfinite(image).all() or (image < 0).any() or not (image > 0).any():
                    raise AssertionError("Invalid smoke HDR")
            scores = {}
        rows.append(dict(seed=sample["seed"], capture=str(captures[0].relative_to(root)), sha256=sha(captures[0]), **scores))
    write_json(root / f"{phase}-{method}-scores.json", rows)
    return rows


def summarize_results(rows, timing, selection, inputs):
    arms, paired = {}, {}
    for method in ("reuse", "pt"):
        frame_ms = timing[method]["robustMedianMs"]
        arms[method] = dict(frameMs=frame_ms, perSeed=rows[method], metrics=metric_summary(rows[method]),
            timeMeanSquaredError={k: frame_ms * st.mean(s[k] ** 2 for s in rows[method]) for k in METRICS})
    for key in METRICS:
        differences = [a[key] - b[key] for a, b in zip(rows["reuse"], rows["pt"])]
        mean = st.mean(differences)
        se = st.stdev(differences) / len(differences) ** .5
        paired[key] = dict(reuseMinusPtMean=mean, standardError=se,
            confidence95StudentT=[mean - 2.364624 * se, mean + 2.364624 * se],
            improvedSeeds=sum(x < 0 for x in differences),
            reuseOverPt=arms["reuse"]["metrics"][key]["mean"] / arms["pt"]["metrics"][key]["mean"],
            timeErrorReuseOverPt=arms["reuse"]["timeMeanSquaredError"][key] / arms["pt"]["timeMeanSquaredError"][key])
    return dict(initialTrees=inputs.get("base", {}).get("initialTrees", 32), ptSpp=selection["ptSpp"], nextPtSpp=selection["nextSpp"],
        epiSelection=selection_settings(inputs.get("base", {})),
        rows=arms, paired=paired, timingVerification=timing, timingCalibration=selection,
        utilizationPercent=100 * arms["pt"]["frameMs"] / arms["reuse"]["frameMs"],
        unusedMs=arms["reuse"]["frameMs"] - arms["pt"]["frameMs"],
        referenceSPP=4096, referenceSHA256=sha(inputs["reference"]),
        referenceNoiseEstimate=inputs["manifest"]["referenceNoiseEstimate"], metricSchema=inputs["manifest"]["protocol"])


def campaign(output_root, inputs):
    prepared = plan(inputs, output_root)
    if not prepared["storage"]["sufficient"]:
        raise RuntimeError("Insufficient disk space for frozen runtime, images and headroom")
    root = output_root.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="preparing", createdUtc=datetime.now(timezone.utc).isoformat(), plan=prepared)
    write_json(root / "manifest.json", manifest)
    try:
        shutil.copytree(DEPLOY, root / "runtime", ignore=IGNORE)
        for path in (Path(__file__), WORKER, Path(ssat.__file__), PROTOCOL, ONE_TREE_PROTOCOL, GAUSSIAN_PROTOCOL):
            shutil.copy2(path, root / path.name)
        for rel in inputs["hashes"]:
            if Path(rel).parts[0] == "Source":
                dst = root / "source-snapshot" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, dst)
        for source, name in ((inputs["reference"], "reference-4096spp.exr"),
                             (inputs["calibration"], "calibration.json"), (SCENE, "cornell_box.pyscene")):
            shutil.copy2(source, root / name)
            if sha(source) != sha(root / name):
                raise RuntimeError("Frozen input differs")
        input_hashes = {name: sha(root / name) for name in ("reference-4096spp.exr", "calibration.json", "cornell_box.pyscene")}
        inputs["reference"] = root / "reference-4096spp.exr"
        inputs["base"]["scene"] = str(root / "cornell_box.pyscene")
        inputs["base"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(root / "calibration.json")
        frozen = {str(p.relative_to(root / "runtime")): sha(p) for p in runtime_files(root / "runtime")}
        manifest.update(status="running", runtimeHashes=frozen, inputHashes=input_hashes)
        write_json(root / "manifest.json", manifest)
        write_json(root / "frozen-base.json", inputs["base"])
        for name, args in (("git-head.txt", ["rev-parse", "HEAD"]),
                           ("git-status.txt", ["status", "--short", "--untracked-files=all"]),
                           ("git-diff.patch", ["diff", "--binary"])):
            (root / name).write_bytes(subprocess.check_output(["git", *args], cwd=ROOT))
        (root / "gpu-before.txt").write_bytes(subprocess.check_output(["nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu", "--format=csv"]))
        capture_arm(root, inputs, "reuse", "smoke")
        capture_arm(root, inputs, "pt", "smoke", inputs["base"].get("initialTrees", 32))
        selection = timing_campaign(root, inputs)
        rows = {method: capture_arm(root, inputs, method, "quality", selection["ptSpp"]) for method in ("reuse", "pt")}
        timing = verify_timing(root, inputs, selection)
        report = summarize_results(rows, timing, selection, inputs)
        if (provenance() != inputs["hashes"] or any(sha(root / "runtime" / p) != h for p, h in frozen.items())
                or any(sha(root / p) != h for p, h in input_hashes.items())):
            raise RuntimeError("Renderer or frozen input changed during campaign")
        write_json(root / "results.json", report)
        scoring = report["epiSelection"]
        weight_label = scoring["epiScoreMode"].lower()
        if weight_label == "gaussian":
            weight_label += f" {scoring['epiSigmaX']:g}/{scoring['epiSigmaY']:g}"
        lines = [f"# {report['initialTrees']}-tree {weight_label} EPI versus matched-time PT", "",
            "Cornell 1440x2560; three joint reuse rounds; six neighbours from up to 48 EPI addresses; "
            "temporal/repurposing/accumulation off. Eight raw HDR realizations per method.", "",
            f"PT: {report['ptSpp']} SPP; budget utilization {report['utilizationPercent']:.2f}%; "
            f"unused time {report['unusedMs']:.3f} ms. Headline times use final counterbalanced verification.", "",
            "| Method | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method, row in report["rows"].items():
            m, e = row["metrics"], row["timeMeanSquaredError"]
            lines.append(f"| {method} | {row['frameMs']:.3f} | {m['rmse_subpixel']['mean']:.6f} | "
                f"{m['relrmse_subpixel']['mean']:.6f} | {100*m['mape_subpixel']['mean']:.4f} | "
                f"{e['rmse_subpixel']:.5f} | {e['relrmse_subpixel']:.5f} | {e['mape_subpixel']:.5f} |")
        lines += ["", "Lower is better. Scores are means over individual seeds, not an averaged image. "
                  "MAPE time products use ratios. See results.json for SD, SE, paired differences, "
                  "95% intervals, reference noise and every timing sample. Intervals are descriptive "
                  "and share a finite reference. The match is discrete and under budget. "
                  "Time-error products are supplementary; the MAPE product is heuristic. "
                  "This tests the current first-primary-sample EPI selector and does not prove its unbiasedness."]
        (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest.update(status="accepted", runtimeUnchanged=True, provenanceUnchanged=True)
    except BaseException as error:
        manifest.update(status="partial", failure=repr(error))
        raise
    finally:
        manifest["finishedUtc"] = datetime.now(timezone.utc).isoformat()
        write_json(root / "manifest.json", manifest)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "check", "run"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--initial-trees", type=int, choices=(1, 32), default=32)
    parser.add_argument("--epi-score-mode", choices=("Uniform", "Gaussian"), default="Uniform")
    parser.add_argument("--epi-sigma-x", type=float, default=1.)
    parser.add_argument("--epi-sigma-y", type=float, default=1.)
    parser.add_argument("--plan-file", type=Path, help="Optional JSON design artifact; never starts rendering")
    parser.add_argument("--boundary-from", type=Path,
                        help="A partial campaign whose final timing proved its next PT SPP now fits; recalibrate that boundary interleaved")
    args = parser.parse_args(argv)
    inputs = prerequisites()
    inputs.setdefault("base", {}).update(initialTrees=args.initial_trees,
        epiScoreMode=args.epi_score_mode, epiSigmaX=args.epi_sigma_x, epiSigmaY=args.epi_sigma_y)
    scoring = selection_settings(inputs["base"])
    if args.output_root is None:
        variant = "uniform" if args.epi_score_mode == "Uniform" else f"gaussian-x{args.epi_sigma_x:g}-y{args.epi_sigma_y:g}"
        args.output_root = ROOT / f"build/lf-epi-{variant}-{args.initial_trees}tree-equal-time"
    if args.boundary_from:
        prior = args.boundary_from.resolve()
        manifest = read_json(prior / "manifest.json")
        timing = read_json(prior / "timing-verification.json")
        selected = read_json(prior / "timing-selection.json")
        if manifest["plan"]["initialTrees"] != args.initial_trees:
            raise RuntimeError("Recovery initial-tree count differs")
        prior_scoring = manifest["plan"]["reuseConfiguration"]["options"]["lightFieldOptions"]
        if any(prior_scoring.get(k) != v for k, v in scoring.items()):
            raise RuntimeError("Recovery EPI weighting differs")
        if (manifest["status"] != "partial" or
                "Final PT integer-SPP boundary" not in manifest.get("failure", "") or
                timing["pt-next"]["robustMedianMs"] > timing["reuse"]["robustMedianMs"]):
            raise RuntimeError("Recovery requires a recorded timing-only boundary shift")
        for key, digest in manifest["plan"]["hashes"].items():
            if Path(key).parts[0] == "Source" or key in ("Mogwai.exe", "Falcor.dll", "plugins/PathTracer.dll"):
                if inputs["hashes"].get(key) != digest:
                    raise RuntimeError("Recovery renderer differs from the prior campaign")
        if not 1 <= selected["nextSpp"] < 128:
            raise ValueError("Recovery boundary has no supported next-SPP check")
        inputs["boundaryRecovery"] = dict(parent=str(prior), ptSpp=selected["nextSpp"],
            reason="Later interleaved timing proved the previous next-SPP candidate fits",
            timingVerificationSHA256=sha(prior / "timing-verification.json"),
            timingSelectionSHA256=sha(prior / "timing-selection.json"),
            rule="Choose from timing only; three interleaved EPI/PT/PT-next repeats before and after fresh quality captures")
    prepared = plan(inputs, args.output_root)
    if args.plan_file:
        if args.plan_file.exists():
            raise FileExistsError(args.plan_file)
        write_json(args.plan_file, prepared)
    if args.action == "run":
        print("ACCEPTED", campaign(args.output_root, inputs), flush=True)
    else:
        print(json.dumps(dict(status="prepared-not-run", staticChecksPassed=True,
            gpuValidation="pending; no renderer launched", outputRoot=prepared["outputRoot"],
            storage=prepared["storage"], referenceSHA256=prepared["referenceSHA256"],
            planFile=str(args.plan_file) if args.plan_file else None), indent=2))
        if not prepared["storage"]["sufficient"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Falcor 9 native offline equal-time benchmark: guided 1-tree random disk versus PT.

`check` is read-only. `run` creates a fresh campaign on D: and renders it.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
BASE = ROOT / "build/lf-ssat-optimized-quality/20260928T213415Z"
SETTINGS = BASE / "PrunedRace-3round/settings.json"
OLD_MANIFEST = BASE / "manifest.json"
PROTOCOL = ROOT / "docs/light_field/GUIDED_RANDOM_DISK_1_TREE_EQUAL_TIME_PROTOCOL.md"
WORKER = HERE / "render_gris_1_tree_guided_random_disk_equal_time.py"
DEFAULT_OUTPUT = Path(r"D:\Falcor9-Benchmarks\guided_random_disk_r8_1tree_equal_time")
METRICS = ("mape_subpixel", "rmse_subpixel", "relrmse_subpixel")
SEEDS = tuple(100000 + 104729 * i for i in range(8))
WARMUP, TRIALS, REPEATS, MAX_PT_SPP = 24, 16, 3, 128
EXPECTED_TARGETS = 3 * 1440 * 2560
INITIAL_TREES = 1
GUIDING = "PositionNormal"
SOLID_ANGLE = 0.05
NORMAL_POWER = 8.0
CANDIDATES = 32
EARLY_STOP = True
CALIBRATION = ROOT / "build/lf-selection-quality/20260928T000256Z/calibration.json"
SAVED_32TREE = ROOT / "build/lf-initial-tree-benchmark/20260929T025914Z"


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class PrimaryScorer:
    """Local, blocked float64 implementation of physical-subpixel v2 metrics."""
    def __init__(self, reference, expected):
        import numpy as np
        self.reference = np.array(reference, dtype=np.float64, copy=True)
        self.floor = max(0.01 * float(self.reference.mean()), 1e-20)
        digest = hashlib.sha256(self.reference.astype("<f8", copy=False).tobytes()).hexdigest()
        if (list(self.reference.shape) != expected["shape"] or
            digest != expected["reference_rgb_float64_sha256"] or
            self.floor != expected["mape_floor"] or
            expected["schema"] != "interlaced-physical-subpixel-v2"):
            raise AssertionError("Local metric reference does not match the saved v2 protocol")
        self.metadata = expected

    def __call__(self, estimate):
        import numpy as np
        if estimate.shape != self.reference.shape or not np.isfinite(estimate).all():
            raise ValueError("Invalid metric image")
        squared = np.zeros(3, dtype=np.float64)
        relative = np.zeros(3, dtype=np.float64)
        relative_squared = np.zeros(3, dtype=np.float64)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for start in range(0, self.reference.shape[0], 32):
                ref = self.reference[start:start + 32]
                delta = np.asarray(estimate[start:start + 32], dtype=np.float64) - ref
                scaled = delta / (ref + self.floor)
                squared += np.sum(delta * delta, axis=(0, 1))
                relative += np.sum(np.abs(scaled), axis=(0, 1))
                relative_squared += np.sum(scaled * scaled, axis=(0, 1))
        count = self.reference.size
        return dict(mape_subpixel=float(relative.sum() / count),
                    rmse_subpixel=math.sqrt(float(squared.sum() / count)),
                    relrmse_subpixel=math.sqrt(float(relative_squared.sum() / count)))


def provenance():
    hashes = {}
    for folder, prefix in (("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"),
                           ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")):
        for source in (ROOT / folder).glob("*.slang"):
            deployed = DEPLOY / "shaders" / prefix / source.name
            if not deployed.is_file() or sha(source) != sha(deployed):
                raise RuntimeError(f"Stale deployed shader: {source}")
            hashes[str(source.relative_to(ROOT))] = sha(source)
        for pattern in ("*.cpp", "*.h"):
            for source in (ROOT / folder).glob(pattern):
                hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ("Rendering/Materials/IsotropicGGX.slang",
                 "Rendering/Materials/BSDFs/SpecularMicrofacet.slang",
                 "Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang"):
        source = ROOT / "Source/Falcor" / name
        deployed = DEPLOY / "shaders" / name
        if not deployed.is_file() or sha(source) != sha(deployed):
            raise RuntimeError(f"Stale deployed shader: {source}")
        hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ("Mogwai.exe", "Falcor.dll", "plugins/PathTracer.dll"):
        hashes[name] = sha(DEPLOY / name)
    for path in (WORKER, Path(__file__), PROTOCOL):
        hashes[str(path.relative_to(ROOT))] = sha(path)
    return hashes


def prerequisites():
    import OpenEXR  # noqa: F401
    import numpy as np  # noqa: F401
    old = read_json(OLD_MANIFEST)
    settings = read_json(SETTINGS)
    reference = Path(old["reference"])
    if not reference.is_file() or sha(reference) != old["referenceSHA256"]:
        raise RuntimeError("Saved PT reference is missing or changed")
    if tuple(old["seeds"]) != SEEDS or tuple(settings["seeds"]) != SEEDS:
        raise RuntimeError("Saved eight-seed schedule differs")
    if old["referenceSPP"] != settings["referenceSPP"] != 4096:
        raise RuntimeError("Expected 4096-SPP reference")
    opts = settings["baseConfiguration"]["options"]
    lf = opts["lightFieldOptions"]
    required = {"representation": "DirectInterlaced", "filter": "Gaussian",
                "boundary": "LegacyClamp", "neighbors": "JointSpatioAngular",
                "jointPoolBuilder": "SSAT", "ssatSampler": "PrunedRace",
                "reuseSchedule": "Direct", "spatialNeighbors": 3,
                "angularNeighbors": 3, "repurposing": False}
    if any(lf.get(k) != v for k, v in required.items()):
        raise RuntimeError("Saved baseline is not the expected PrunedRace Weighted J6 recipe")
    if opts["reSTIRPathTracingOptions"]["useTemporalResampling"] is not False:
        raise RuntimeError("Saved recipe has temporal reuse enabled")
    calibration = CALIBRATION
    if not calibration.is_file() or (Path(lf["calibrationProfile"]).is_file() and
            sha(calibration) != sha(Path(lf["calibrationProfile"]))):
        raise RuntimeError("Saved Falcor calibration is missing or changed")
    reference_config = read_json(reference.parent / "configuration.json")
    original_config = read_json(BASE / "PrunedRace-3round/configuration.json")
    if original_config["camera"] != reference_config["camera"]:
        raise RuntimeError("Reuse camera differs from PT reference")
    if original_config["dimensions"] != reference_config["dimensions"] != [1440, 2560]:
        raise RuntimeError("Reference/target resolution mismatch")
    if (Path(reference_config["options"]["lightFieldOptions"]["calibrationProfile"]).is_file() and
            sha(calibration) != sha(Path(reference_config["options"]["lightFieldOptions"]["calibrationProfile"]))):
        raise RuntimeError("Reference LF calibration differs")
    saved = read_json(SAVED_32TREE / "results.json")
    if sha(SAVED_32TREE / "calibration.json") != sha(calibration):
        raise RuntimeError("Saved 32-tree calibration differs")
    scorer = PrimaryScorer(read_rgb(reference), old["protocol"])
    sample = read_rgb(SAVED_32TREE / saved["perSeed"][0]["capture"])
    observed = scorer(sample)
    if any(abs(observed[key] - saved["perSeed"][0][key]) > 1e-12 for key in METRICS):
        raise RuntimeError("Local Falcor metric scorer differs from the saved 32-tree score")
    return dict(old=old, settings=settings, reference=reference,
                referenceConfig=reference_config, originalConfig=original_config,
                calibration=calibration, scorer=PrimaryScorer, hashes=provenance())


def read_rgb(path: Path):
    import numpy as np
    import OpenEXR
    with OpenEXR.File(str(path)) as image:
        rgb = next(iter(image.channels().values())).pixels[..., :3].copy()
    if rgb.shape != (2560, 1440, 3) or not np.isfinite(rgb).all() or (rgb < 0).any() or not (rgb > 0).any():
        raise AssertionError(f"Invalid native linear HDR image: {path}")
    return rgb


def run_worker(root: Path, label: str, cfg: dict, *, timeout=3600):
    folder = root / label
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "settings.json", cfg)
    env = {key: val for key, val in os.environ.items() if not key.startswith("LF_")}
    env.update(LF_EQUAL_TIME_SETTINGS=str(folder / "settings.json"),
               LF_EQUAL_TIME_OUTPUT=str(folder), PYTHONDONTWRITEBYTECODE="1")
    start = time.perf_counter()
    frozen_worker = root.parent / WORKER.name
    if not frozen_worker.is_file():
        raise FileNotFoundError(frozen_worker)
    with (folder / "process.log").open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless",
                "--device-type", "d3d12", "--script", str(frozen_worker)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = -1
    write_json(folder / "process-result.json", dict(exitCode=code, processReaped=True,
        seconds=time.perf_counter() - start))
    if code != 0 or not (folder / "completion.json").is_file() or not read_json(folder / "completion.json")["complete"]:
        raise RuntimeError(f"Mogwai failed: {folder / 'process.log'}")
    return folder


def config(base: dict, method: str, phase: str, *, pt_frames=1, pt_spp=1):
    return dict(baseConfiguration=base, method=method, phase=phase,
                initialTrees=INITIAL_TREES, ptFrames=pt_frames, ptSppPerFrame=pt_spp,
                seeds=list(SEEDS), timingWarmup=WARMUP, timingTrials=TRIALS,
                diskGuiding=GUIDING if method == "reuse" else "None",
                solidAngle=SOLID_ANGLE, normalPower=NORMAL_POWER,
                candidateCount=CANDIDATES, earlyStop=EARLY_STOP)


def audit(folder: Path, inputs: dict, cfg: dict):
    effective = read_json(folder / "effective-properties.json")
    observed = read_json(folder / "configuration.json")
    lf = effective["lightFieldOptions"]
    expected_spp = INITIAL_TREES if cfg["method"] == "reuse" else cfg["ptSppPerFrame"]
    if effective["samplesPerPixel"] != expected_spp or effective["useReSTIRPT"] != (cfg["method"] == "reuse"):
        raise AssertionError("Wrong effective renderer or SPP")
    if lf["repurposing"] or effective["reSTIRPathTracingOptions"]["useTemporalResampling"]:
        raise AssertionError("Temporal reuse or repurposing became enabled")
    expected_lf = ({"rounds": 3, "neighbors": "RandomScreenDisk", "jointPoolBuilder": "Analytic",
                    "jointNeighborSelection": "RankedPool", "ssatSampler": "Race",
                    "spatialNeighbors": 6, "angularNeighbors": 0, "spatialRadius": 8.0,
                    "reuseSchedule": "Direct", "randomDiskGuiding": GUIDING,
                    "randomDiskCandidates": CANDIDATES, "randomDiskEarlyStop": EARLY_STOP}
                   if cfg["method"] == "reuse" else {"rounds": 1, "neighbors": "None",
                       "jointPoolBuilder": "Analytic", "jointNeighborSelection": "RankedPool", "ssatSampler": "Race",
                       "randomDiskGuiding": "None"})
    if any(lf.get(k) != v for k, v in expected_lf.items()):
        raise AssertionError("Effective LF settings differ")
    if cfg["method"] == "reuse" and not (
        math.isclose(lf["ssatCompatibilitySolidAngle"], SOLID_ANGLE, rel_tol=1e-6) and
        math.isclose(lf["ssatCompatibilityNormalPower"], NORMAL_POWER, rel_tol=1e-6)):
        raise AssertionError("Effective compatibility parameters differ")
    if lf["randomDiskGuiding"] != cfg["diskGuiding"]:
        raise AssertionError("Effective disk guiding differs")
    if observed["camera"] != inputs["referenceConfig"]["camera"]:
        raise AssertionError("Camera differs from reference")
    if observed["dimensions"] != [1440, 2560]:
        raise AssertionError("Wrong native dimensions")
    if observed["accumulation"] != "None" or observed["ptFrames"] != 1:
        raise AssertionError("Single-frame, accumulation-off contract differs")
    if observed["scene"] != cfg["baseConfiguration"]["scene"]:
        raise AssertionError("Wrong scene")
    if sha(Path(observed["options"]["lightFieldOptions"]["calibrationProfile"])) != sha(inputs["calibration"]):
        raise AssertionError("LF calibration differs from frozen profile")
    base_opts = inputs["referenceConfig"]["options"]
    for key in ("maxSurfaceBounces", "maxDiffuseBounces", "maxSpecularBounces",
                "maxTransmissionBounces", "useRussianRoulette", "emissiveSampler",
                "useNEE", "useMIS"):
        if key in base_opts and observed["options"].get(key) != base_opts[key]:
            raise AssertionError(f"PT/reference transport differs: {key}")
    for key in ("representation", "filter", "boundary"):
        if observed["options"]["lightFieldOptions"][key] != base_opts["lightFieldOptions"][key]:
            raise AssertionError(f"LF measurement differs: {key}")
    return effective


def summarize_timing(samples):
    medians = [statistics.median(row) for row in samples]
    mean = statistics.mean(medians)
    cv = statistics.stdev(medians) / mean if len(medians) > 1 else 0.0
    return dict(processSamplesMs=samples, processMediansMs=medians,
                robustMedianMs=statistics.median(medians), processMedianCv=cv)


def select_pt_spp(budget_ms, measure_pt, max_spp=MAX_PT_SPP):
    """Use PT@1 to locate the budget, then verify the integer SPP boundary."""
    if max_spp < 2:
        raise ValueError("PT SPP search needs at least two candidate values")
    first = measure_pt(1)
    first_ms = first["robustMedianMs"]
    if first_ms > budget_ms:
        raise RuntimeError("Even one-sample PT exceeds the reuse time budget")

    # The ratio is only a starting guess: it includes fixed per-frame overhead.
    initial_probe = min(max_spp, max(2, math.floor(budget_ms / first_ms)))
    low, low_row = 1, first
    probe = initial_probe
    high, high_row = None, None
    while high is None:
        row = measure_pt(probe)
        if row["robustMedianMs"] > budget_ms:
            high, high_row = probe, row
            break
        previous_spp, previous_row = low, low_row
        low, low_row = probe, row
        if low == max_spp:
            raise RuntimeError(f"PT@{max_spp} still fits; extend the conventional LF PT SPP range")

        added_ms = low_row["robustMedianMs"] - previous_row["robustMedianMs"]
        if added_ms > 0:
            # Estimate the marginal cost per SPP from two actual PT timings.
            predicted = math.ceil(low + (budget_ms - low_row["robustMedianMs"])
                                  * (low - previous_spp) / added_ms)
            probe = min(max_spp, max(low + 1, predicted))
        else:
            # Timing noise made the local slope unusable; grow the bracket.
            probe = min(max_spp, 2 * low)

    while high - low > 1:
        middle = (low + high) // 2
        row = measure_pt(middle)
        if row["robustMedianMs"] <= budget_ms:
            low, low_row = middle, row
        else:
            high, high_row = middle, row
    chosen = low_row
    next_pt = high_row
    if not (chosen["robustMedianMs"] <= budget_ms < next_pt["robustMedianMs"]):
        raise AssertionError("PT SPP timing bracket is invalid")
    return dict(pt=chosen, nextPt=next_pt, ptSpp=low, nextSpp=high,
                initialGuessSpp=initial_probe, pt1Ms=first_ms)


def timing_campaign(root: Path, inputs: dict):
    base = inputs["settings"]["baseConfiguration"]
    records = {}
    def measure(method, frames, spp):
        key = f"{method}-f{frames:02d}-s{spp:02d}"
        if key in records:
            return records[key]
        cfg = config(base, method, "timing", pt_frames=frames, pt_spp=spp)
        samples = []
        for repeat in range(REPEATS):
            folder = run_worker(root / "timing", f"{key}-r{repeat}", cfg)
            audit(folder, inputs, cfg)
            row = read_json(folder / "timing.json")
            if len(row["samplesMs"]) != TRIALS or any(x <= 0 for x in row["samplesMs"]):
                raise AssertionError("Incomplete timing record")
            samples.append(row["samplesMs"])
        records[key] = dict(method=method, frames=frames, sppPerFrame=spp,
                            totalSpp=frames * spp, **summarize_timing(samples))
        write_json(root / "timing-summary.json", records)
        print("TIMING", key, records[key]["robustMedianMs"], flush=True)
        return records[key]
    target = measure("reuse", 1, INITIAL_TREES)
    budget = target["robustMedianMs"]
    if target["processMedianCv"] > 0.05:
        raise RuntimeError(f"Reuse timing process-median CV {target['processMedianCv']:.3%} exceeds 5%")
    match = select_pt_spp(budget, lambda spp: measure("pt", 1, spp))
    for label, row in (("matched PT", match["pt"]), ("next-SPP PT", match["nextPt"])):
        if row["processMedianCv"] > 0.05:
            raise RuntimeError(f"{label} timing process-median CV {row['processMedianCv']:.3%} exceeds 5%")
    selection = dict(target=target, tested=records, **match,
        utilizationPercent=100 * match["pt"]["robustMedianMs"] / budget,
        unusedMs=budget - match["pt"]["robustMedianMs"])
    write_json(root / "timing-selection.json", selection)
    return selection


def metric_summary(rows):
    return {key: dict(mean=statistics.mean(row[key] for row in rows),
        sampleStd=statistics.stdev(row[key] for row in rows),
        standardError=statistics.stdev(row[key] for row in rows) / len(rows) ** .5)
        for key in METRICS}


def quality_campaign(root: Path, inputs: dict, timing: dict):
    base = inputs["settings"]["baseConfiguration"]
    reference_rgb = read_rgb(inputs["reference"])
    scorer = inputs["scorer"](reference_rgb, inputs["old"]["protocol"])
    if scorer.metadata != inputs["old"]["protocol"]:
        raise AssertionError("Scorer protocol differs from saved reference")
    rows = {}
    for method in ("reuse", "pt"):
        cfg = config(base, method, "quality", pt_frames=timing["pt"]["frames"],
                     pt_spp=timing["pt"]["sppPerFrame"])
        folder = run_worker(root / "quality", method, cfg)
        audit(folder, inputs, cfg)
        recorded = read_json(folder / "samples.json")
        if [row["seed"] for row in recorded] != list(SEEDS):
            raise AssertionError("Wrong quality seed schedule")
        per_seed = []
        for index, seed in enumerate(SEEDS):
            captures = list(folder.glob(f"sample-{index:02d}.*.exr"))
            if len(captures) != 1:
                raise AssertionError(f"Missing or duplicate capture for seed {seed}")
            if method == "reuse":
                stats = recorded[index]["statistics"]
                if stats["targets"] != EXPECTED_TARGETS or stats["freshPaths"] != INITIAL_TREES * EXPECTED_TARGETS:
                    raise AssertionError("Incorrect 1-tree fresh path count")
                if stats["anchorShifts"] or stats["temporalDomains"] or stats["ssatSampler"] != "Race":
                    raise AssertionError("Wrong reuse statistics")
                if (stats["randomDiskGuiding"] != GUIDING or
                    stats["randomDiskCandidates"] != CANDIDATES or
                    stats["compatibilityHitBytes"] != EXPECTED_TARGETS * 24):
                    raise AssertionError("Wrong guided random disk statistics")
            image = read_rgb(captures[0])
            scores = scorer(image)
            per_seed.append(dict(seed=seed, image=captures[0].name, sha256=sha(captures[0]),
                                 **{key: scores[key] for key in METRICS}))
        rows[method] = dict(perSeed=per_seed, metrics=metric_summary(per_seed))
        write_json(root / f"{method}-metrics.json", rows[method])
    paired = {key: dict(reuseMinusPtMean=statistics.mean(
        a[key] - b[key] for a, b in zip(rows["reuse"]["perSeed"], rows["pt"]["perSeed"])),
        reuseOverPt=rows["reuse"]["metrics"][key]["mean"] / rows["pt"]["metrics"][key]["mean"])
        for key in METRICS}
    report = dict(initialTrees=INITIAL_TREES, diskGuiding=GUIDING, diskRadius=8.0,
        candidateCount=CANDIDATES, earlyStop=EARLY_STOP,
        compatibilitySolidAngle=SOLID_ANGLE, compatibilityNormalPower=NORMAL_POWER,
        metricSchema=scorer.metadata, reference=str(inputs["reference"]),
        referenceSha256=sha(inputs["reference"]), referenceSPP=4096,
        referenceNoiseEstimate=inputs["old"]["referenceNoiseEstimate"],
        ptTotalSPP=timing["pt"]["totalSpp"], timing=timing, rows=rows, paired=paired)
    write_json(root / "results.json", report)
    lines = ["# Falcor 9: 1-tree compatibility-guided random disk versus equal-time PT", "",
        "Cornell, 1440×2560 interlaced, Gaussian/LegacyClamp, 3 direct chained rounds, "
        "6 distinct guided physical subpixels per round from an 8 px screen disk, "
        "K=32, early stop ON, Ω=0.05, β=8, "
        "repurposing OFF, temporal OFF. Eight independent seeds.", "",
        f"Reuse: {timing['target']['robustMedianMs']:.3f} ms; PT: {timing['pt']['robustMedianMs']:.3f} ms "
        f"at {timing['pt']['totalSpp']} total spp ({timing['utilizationPercent']:.2f}% utilization).", "",
        "Each raw linear HDR output is scored individually against the same 4096-spp PT reference. "
        "The table contains the mean ± standard error across eight seed scores; MAPE and relRMSE are ratios.", "",
        "| Method | MAPE | RMSE | relRMSE |", "|---|---:|---:|---:|"]
    for method in ("reuse", "pt"):
        values = rows[method]["metrics"]
        lines.append("| " + method + " | " + " | ".join(
            f"{values[key]['mean']:.6f} ± {values[key]['standardError']:.6f}" for key in METRICS) + " |")
    lines += ["", "The PT match is discrete and stays under the measured reuse budget. "
              "The finite reference noise is retained in both scores. Full seed values, timing trials, "
              "source hashes, effective properties, and EXRs are retained alongside this report."]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def campaign(output_root: Path, inputs: dict):
    if output_root.drive.upper() != "D:":
        raise ValueError("Campaign output must be on D:; use --output-root D:\\...")
    root = output_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(WORKER, root / WORKER.name)
    shutil.copy2(Path(__file__), root / Path(__file__).name)
    shutil.copy2(PROTOCOL, root / PROTOCOL.name)
    shutil.copy2(inputs["calibration"], root / "calibration.json")
    source_reference = inputs["reference"]
    shutil.copy2(source_reference, root / "reference-4096spp.exr")
    if sha(root / "reference-4096spp.exr") != sha(source_reference):
        raise RuntimeError("Copied PT reference differs from the frozen source")
    inputs["reference"] = root / "reference-4096spp.exr"
    write_json(root / "provenance.json", inputs["hashes"])
    frozen_settings = copy.deepcopy(inputs["settings"])
    frozen_settings["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(root / "calibration.json")
    inputs["settings"] = frozen_settings
    write_json(root / "source-settings.json", frozen_settings)
    git = subprocess.run(["git", "status", "--short", "--untracked-files=all"], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    (root / "git-status.txt").write_text(git.stdout, encoding="utf-8")
    (root / "git-head.txt").write_text(subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True), encoding="utf-8")
    with (root / "git-diff.patch").open("wb") as stream:
        subprocess.run(["git", "diff", "--binary"], cwd=ROOT, stdout=stream, check=True)
    write_json(root / "manifest.json", dict(status="running", initialTrees=INITIAL_TREES,
        createdUtc=datetime.now(timezone.utc).isoformat(),
        protocol=PROTOCOL.name, reference=str(inputs["reference"]), originalReference=str(source_reference),
        referenceSha256=sha(inputs["reference"]),
        seeds=SEEDS, output=str(root)))
    try:
        timing = timing_campaign(root, inputs)
        quality_campaign(root, inputs, timing)
        if provenance() != inputs["hashes"]:
            raise RuntimeError("Source or deployed renderer changed during campaign")
        status = "accepted"
    except BaseException as error:
        status = "partial"
        write_json(root / "failure.json", dict(error=repr(error)))
        raise
    finally:
        manifest = read_json(root / "manifest.json")
        manifest.update(status=status, finishedUtc=datetime.now(timezone.utc).isoformat())
        write_json(root / "manifest.json", manifest)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    inputs = prerequisites()
    if args.action == "check":
        print(json.dumps(dict(ready=True, renderer="Falcor 9", reference=str(inputs["reference"]),
            referenceSha256=sha(inputs["reference"]), seeds=SEEDS, outputRoot=str(args.output_root),
            sourceHashes=len(inputs["hashes"])), indent=2))
    else:
        print("ACCEPTED", campaign(args.output_root, inputs), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

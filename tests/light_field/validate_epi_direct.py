"""Small correctness/timing validation of point-only EPIDirect; never launches PT.

The current deployed runtime is used in place and hash-audited; no runtime copy
is made. Native diagnostic exports briefly write reservoir/emission sidecars,
then retain their hashes and remove only those newly generated sidecars.

Usage (run phases separately while developing):
    python tests/light_field/validate_epi_direct.py prepare
    python tests/light_field/validate_epi_direct.py control-before  # before build
    python tests/light_field/validate_epi_direct.py control-after   # after build
    python tests/light_field/validate_epi_direct.py small
    python tests/light_field/validate_epi_direct.py native
    python tests/light_field/validate_epi_direct.py timing
    python tests/light_field/validate_epi_direct.py profile  # optional GPU scopes
    python tests/light_field/validate_epi_direct.py analyze
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import numpy as np

from single_view_equal_time import read, rgb, sha, subset, write


ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
DEFAULT_OUT = ROOT / "build/epi-direct/20261017"
SOURCE_CONFIG = ROOT / "build/lf-four-tree-reuse-screen/20261014/configs.json"
SOURCE_WORKER = ROOT / "build/lf-current-equal-time/20261014/worker.py"
REFERENCE_MANIFEST = ROOT / "build/lf-current-equal-time/20261014/manifest.json"
SEEDS = [27182819, 27287548]
DIRECT = dict(epiDirectViewRadius=4.0, epiDirectResidualRadius=8.0,
              epiDirectMaxTries=4, epiDirectStratifiedTries=2)
CASES = {
    "epi-k6-r2": ("EPI", 6, 2),
    "direct-k6-r2": ("EPIDirect", 6, 2),
    "direct-k6-r3": ("EPIDirect", 6, 3),
    "direct-k3-r3": ("EPIDirect", 3, 3),
}
TIMED_CASES = ("epi-k6-r2", "direct-k6-r2")
METRICS = ("RMSE", "relRMSE", "MAPE")


def runtime_hashes(runtime):
    return {str(p.relative_to(runtime)): sha(p)
            for p in sorted(runtime.rglob("*"))
            if p.is_file() and p.suffix.lower() in (".exe", ".dll", ".slang", ".slangh")}


def prepare(out, runtime):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.exists():
        manifest = read(path)
        assert Path(manifest["runtime"]).resolve() == runtime.resolve()
        assert manifest["controllerSHA256"] == sha(Path(__file__)), "Controller changed; use a new output folder"
        return manifest

    assert (runtime / "Mogwai.exe").is_file(), runtime
    assert shutil.disk_usage(out).free > 4 * 2**30, "Need 4 GiB free for temporary diagnostic sidecars"
    source = read(SOURCE_CONFIG)["k6-r2"]
    configs = {}
    for name, (builder, slots, rounds) in CASES.items():
        cfg = copy.deepcopy(source)
        cfg.update(phase="quality", seeds=SEEDS, validationCapture=False)
        cfg["options"]["samplesPerPixel"] = 4
        lf = cfg["options"]["lightFieldOptions"]
        lf.update(jointPoolBuilder=builder, filter="Point", repurposing=False,
                  rounds=rounds, epiNeighbors=slots, epiRowRadius=1,
                  epiCompatibilityAlpha=0.0, ssatCompatibility="None",
                  neighborDiagnosticSamples=0, measureReuseSuccess=False,
                  profileReuseStages=False, separatePrimaryEmission=True)
        if builder == "EPIDirect":
            lf.update(DIRECT)
        configs[name] = cfg
    write(out / "configs.json", configs)

    # This audited worker already provides capture fencing, compact sidecar
    # hashing, uninstrumented timings, and optional separate timestamp runs.
    worker = SOURCE_WORKER.read_text(encoding="utf-8")
    assert "row['sidecarHashes']" in worker and "p.unlink()" in worker
    assert "elif cfg['phase'] == 'timing':" in worker
    compile(worker, str(out / "worker.py"), "exec")
    (out / "worker.py").write_text(worker, encoding="utf-8")
    manifest = dict(
        status="prepared", created=time.time(), controllerSHA256=sha(Path(__file__)),
        workerSHA256=sha(out / "worker.py"), runtime=str(runtime.resolve()),
        runtimeHashes=runtime_hashes(runtime), sourceConfig=str(SOURCE_CONFIG),
        sourceConfigSHA256=sha(SOURCE_CONFIG), sourceWorker=str(SOURCE_WORKER),
        seeds=SEEDS, directSettings=DIRECT,
        scope="Point Cornell native 1440x2560, full sampling, 4 trees, 6 neighbours, 2 rounds; "
              "3-round/3-slot smoke checks. Hybrid, separate primary emission, DI reused, temporal off. "
              "EPI control only; no matched PT. Direct band is not matched EPI coverage.",
        timing="Two reversed-order processes, 2 s preconditioning, 24 warmup, 16 fenced frames; "
               "profiler, diagnostic captures and success counters disabled. GPU timestamp scopes are separate.",
        storage="Current runtime used in place. Large regenerated sidecars hashed then deleted by worker; "
                "images, sampled neighbour IDs and guide records retained.",
    )
    write(path, manifest)
    return manifest


def configuration(out, name, phase, small=False):
    cfg = copy.deepcopy(read(out / "configs.json")[name])
    cfg["phase"] = phase
    if phase in ("timing", "profile"):
        cfg["seeds"] = []
    elif name in TIMED_CASES or small:
        cfg["seeds"] = SEEDS + [SEEDS[0]]
    else:
        cfg["seeds"] = [SEEDS[0]]
    if small:
        cfg["dimensions"] = [144, 256]
    lf = cfg["options"]["lightFieldOptions"]
    lf.update(neighborDiagnosticSamples=4096 if phase == "quality" else 0,
              measureReuseSuccess=phase == "quality", profileReuseStages=phase == "profile")
    return cfg


def launch(out, runtime, label, cfg):
    folder = out / label
    if (folder / "completion.json").exists():
        assert read(folder / "settings.json") == cfg
    else:
        assert not folder.exists(), f"Inspect incomplete run before retry: {folder}"
        assert shutil.disk_usage(out).free > 4 * 2**30, "Insufficient temporary-sidecar space"
        busy = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id"],
            capture_output=True, text=True, check=True)
        assert not busy.stdout.strip(), "Another GPU test is running"
        folder.mkdir(parents=True)
        write(folder / "settings.json", cfg)
        write(out / "progress.json", dict(active=label, started=time.time()))
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LF_", "SV_EQUAL_TIME"))}
        env.update(LF_EQUAL_TIME_OUTPUT=str(folder), LF_EQUAL_TIME_SETTINGS=str(folder / "settings.json"),
                   FALCOR_DEVMODE="0", PYTHONDONTWRITEBYTECODE="1")
        print("START", label, flush=True)
        with (folder / "process.log").open("w") as log:
            result = subprocess.run(
                [str(runtime / "Mogwai.exe"), "--headless", "--device-type", "d3d12",
                 "--script", str(out / "worker.py")],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        assert result.returncode == 0 and (folder / "completion.json").exists(), folder
    subset(read(folder / "effective-properties.json"),
           {k: v for k, v in cfg["options"].items() if k != "fixedSeed"})
    assert "(Error)" not in (folder / "process.log").read_text(errors="replace"), folder
    assert read(folder / "configuration.json")["dimensions"] == cfg["dimensions"]
    return folder


def calibrated_views(ids, width, optics):
    """Match LightField.phase/view's explicit binary32 rounding order."""
    ids = np.asarray(ids, dtype=np.uint64)
    row = ids // (3 * width)
    stripe = ids % (3 * width)
    tilted = (3.0 * row * float(np.float32(optics["tanTilt"]))).astype("f4")
    total = (stripe.astype("f8") + tilted.astype("f8")).astype("f4")
    numerator = (total.astype("f8") - float(np.float32(optics["offset"]))).astype("f4")
    raw = (numerator.astype("f8") / float(np.float32(optics["lineCount"]))).astype("f4")
    phase = (raw - np.floor(raw)).astype("f4")
    scaled = (phase.astype("f8") * optics["viewCount"]).astype("f4")
    value = (scaled.astype("f8") - 0.5 * optics["viewCount"]).astype("f4")
    return -value if optics["reverseViews"] else value


def point_guide_coordinates(ids, dimensions, boundary):
    """Match the existing D3D12 primary-guide boundary round trip exactly.

    PathTracer captures a point guide by converting nominal stripes to image
    coordinates and back even when no clamp is needed. Division by the compile-
    time constant 3 is lowered to binary32 reciprocal multiplication. Keeping
    this operation order matters: nominal integer stripes can move a few ULPs.
    """
    width, height = dimensions
    ids = np.asarray(ids, dtype=np.uint64)
    stripe = (ids % (3 * width)).astype("f4")
    row = (ids // (3 * width)).astype("f4")
    if boundary == "LegacyClamp":
        image_x = (stripe + np.float32(.5)) * np.float32(1.0 / 3.0)
        image_y = row + np.float32(.5)
        image_x = np.clip(image_x, np.float32(.001), np.float32(width) - np.float32(.001))
        image_y = np.clip(image_y, np.float32(.001), np.float32(height) - np.float32(.001))
        stripe = np.float32(3.0) * image_x - np.float32(.5)
        row = image_y - np.float32(.5)
    return stripe, row


def diagnostic(folder, row, cfg):
    meta = row["neighbors"]
    rounds, count, slots = meta["rounds"], meta["sampleCount"], meta["slots"]
    path = folder / Path(meta["path"]).name
    selected = np.fromfile(path, dtype="<u4").reshape(rounds, count, slots)
    valid = selected != meta["invalidId"]
    targets = np.arange(count, dtype="u8") * meta["sampleStride"]
    width, height = cfg["dimensions"]
    assert meta["targetCount"] == width * height * 3
    assert np.all(targets < meta["targetCount"])
    assert np.all(selected[valid] < meta["targetCount"]), "Out-of-bounds neighbour"
    assert not np.any(valid & (selected == targets[None, :, None])), "Self neighbour"
    for slot in range(slots):
        for other in range(slot):
            assert not np.any(valid[:, :, slot] & (selected[:, :, slot] == selected[:, :, other])), "Duplicate neighbour"
    occupied = valid.sum(axis=2)
    result = dict(seed=row["seed"], inBounds=True, noSelf=True, noDuplicates=True,
                  selectedMeanPerRound=occupied.mean(axis=1).tolist(),
                  fullSlotsFractionPerRound=(occupied == slots).mean(axis=1).tolist(),
                  emptyFractionPerRound=(occupied == 0).mean(axis=1).tolist(),
                  neighborSHA256=sha(path))
    if rounds > 1:
        changed = np.any(selected[1:] != selected[:-1], axis=2)
        meaningful = (occupied[1:] > 0) | (occupied[:-1] > 0)
        result["changedRoundFraction"] = float(changed[meaningful].mean()) if meaningful.any() else 0.0
        assert changed.any(), "No sampled target changes neighbours across rounds"
    if cfg["options"]["lightFieldOptions"]["jointPoolBuilder"] == "EPIDirect":
        guide_path = Path(str(path) + ".epi-guide.f32")
        assert guide_path.exists(), "Direct selector needs primary-guide diagnostic"
        guide = np.fromfile(guide_path, dtype="<f4").reshape(count, 4).astype("f8")
        assert np.isfinite(guide).all()
        lf = cfg["options"]["lightFieldOptions"]
        optics = read(Path(lf["calibrationProfile"]))["optics"]
        target_views = calibrated_views(targets, width, optics)
        assert np.array_equal(guide[:, 2].astype("f4"), target_views), "Point guide view differs from calibration"
        expected_stripes, expected_rows = point_guide_coordinates(targets, cfg["dimensions"], lf["boundary"])
        assert np.array_equal(guide[:, 0].astype("f4").view("u4"), expected_stripes.view("u4")), "Point guide stripe differs from boundary round trip"
        assert np.array_equal(guide[:, 1].astype("f4").view("u4"), expected_rows.view("u4")), "Point guide row differs from boundary round trip"
        safe = np.where(valid, selected, 0)
        qv = calibrated_views(safe, width, optics).astype("f8")
        qy = safe // (3 * width)
        qk = safe % (3 * width)
        dv = qv - guide[None, :, None, 2]
        dx = (qk - guide[None, :, None, 0]) / 3.0 - guide[None, :, None, 3] * dv
        dy = qy - guide[None, :, None, 1]
        # CPU float64 scoring against shader float32 residuals; tolerance only
        # covers arithmetic rounding, not extra coverage in the algorithm.
        assert np.all(np.abs(dv[valid]) <= lf["epiDirectViewRadius"] + 2e-4)
        assert np.all(np.abs(dx[valid]) <= lf["epiDirectResidualRadius"] + 2e-3)
        assert np.all(np.abs(dy[valid]) <= lf["epiRowRadius"])
        result["bandValidation"] = dict(passed=True, calibrationRounding="binary32 forward mapping",
            maxViewOffset=float(np.max(np.abs(dv[valid]), initial=0)),
            maxEPIResidualPixels=float(np.max(np.abs(dx[valid]), initial=0)),
            maxRowOffset=float(np.max(np.abs(dy[valid]), initial=0)))
    return result


def validate_quality(folder):
    cfg = read(folder / "settings.json")
    rows = read(folder / "samples.json")
    assert len(rows) == len(cfg["seeds"])
    results = []
    first = None
    for row in rows:
        im = rgb(folder / row["image"], cfg["dimensions"])
        assert im.dtype == np.float32
        result = diagnostic(folder, row, cfg)
        result["imageFiniteNonnegative"] = True
        if first is None:
            first = (row, im, result)
        elif row["seed"] == first[0]["seed"]:
            assert np.array_equal(im.view("u4"), first[1].view("u4")), "Deterministic image replay failed"
            assert result["neighborSHA256"] == first[2]["neighborSHA256"], "Deterministic neighbour replay failed"
            assert row["sidecarHashes"] == first[0]["sidecarHashes"], "Deterministic reservoir/emission replay failed"
            result["deterministicReplayBitwise"] = True
        results.append(result)
    write(folder / "validation.json", dict(passed=True, samples=results))
    return results


def analyze(out):
    validation = {}
    for size in ("small", "native"):
        for name in CASES:
            folder = out / size / name
            if (folder / "completion.json").exists():
                validation[f"{size}/{name}"] = validate_quality(folder)
    timings, profiles, errors = {}, {}, {}
    ref = None
    if REFERENCE_MANIFEST.exists():
        meta = read(REFERENCE_MANIFEST)
        ref_path = Path(meta["reference"])
        if ref_path.exists():
            assert sha(ref_path) == meta["referenceSHA256"]
            ref = np.load(ref_path).astype("f8")
    for name in TIMED_CASES:
        medians = []
        for repetition in range(2):
            path = out / "timing" / f"{name}-{repetition}" / "timing.json"
            if not path.exists():
                continue
            data = read(path)
            assert len(data["samplesMs"]) == 16 and not data["profilerEnabled"]
            assert not data["captureEnabled"] and not data["statisticsReadback"]
            medians.append(statistics.median(data["samplesMs"]))
        if medians:
            timings[name] = dict(frameMs=statistics.mean(medians), processMedians=medians)
        path = out / "profile" / name / "profile.json"
        if path.exists():
            data = read(path)
            assert data["frame_count"] == 32
            profiles[name] = {k: statistics.mean(v["records"]) for k, v in data["events"].items()
                              if k.endswith("/gpu_time")}
        folder = out / "native" / name
        if ref is not None and (folder / "samples.json").exists():
            eps = .01 * float(ref.mean())
            scored = []
            seen = set()
            for row in read(folder / "samples.json"):
                if row["seed"] in seen:
                    continue
                seen.add(row["seed"])
                delta = rgb(folder / row["image"]).astype("f8") - ref
                relative = delta / (ref + eps)
                scored.append(dict(seed=row["seed"], RMSE=float(np.sqrt(np.mean(delta**2))),
                                   relRMSE=float(np.sqrt(np.mean(relative**2))), MAPE=float(np.mean(abs(relative)))))
            errors[name] = dict(samples=scored, means={k: statistics.mean(r[k] for r in scored) for k in METRICS})
            if name in timings:
                errors[name]["timeError"] = {k: timings[name]["frameMs"] * statistics.mean(r[k]**2 for r in scored)
                                             for k in METRICS}
    result = dict(validation=validation, timings=timings, profiles=profiles, errors=errors,
                  scope="Correctness and small EPI-control screen only. Two unique native seeds; no matched PT, "
                        "no general quality claim, and direct/EPI coverage differs. Physical-subpixel full-image metrics.")
    write(out / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "control-before", "control-after", "small", "native", "timing", "profile", "analyze"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--runtime", type=Path, default=DEPLOY)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES))
    args = parser.parse_args()
    root_out, runtime = args.out.resolve(), args.runtime.resolve()
    is_control = args.phase.startswith("control-")
    # The before/after controls deliberately audit two different builds. Each
    # has its own runtime manifest; the main validation freezes only the new
    # build. No old runtime is overwritten or copied to create this control.
    out = root_out / args.phase if is_control else root_out
    manifest = prepare(out, runtime)
    assert runtime_hashes(runtime) == manifest["runtimeHashes"], "Runtime changed; use a new output folder"
    assert sha(out / "worker.py") == manifest["workerSHA256"]
    cases = args.cases or list(CASES)
    if is_control:
        cfg = configuration(out, "epi-k6-r2", "quality")
        cfg["seeds"] = [SEEDS[0]]
        cfg["options"]["lightFieldOptions"].update(neighborDiagnosticSamples=0, measureReuseSuccess=False)
        folder = launch(out, runtime, "epi-k6-r2", cfg)
        row = read(folder / "samples.json")[0]
        image = rgb(folder / row["image"], cfg["dimensions"])
        result = dict(seed=row["seed"], image=str(folder / row["image"]), finiteNonnegative=True)
        if args.phase == "control-after":
            before = root_out / "control-before" / "epi-k6-r2"
            assert read(before / "settings.json") == cfg, "Before/after settings differ"
            prior = read(before / "samples.json")[0]
            assert np.array_equal(image.view("u4"), rgb(before / prior["image"]).view("u4")), "Existing EPI image changed"
            result["beforeBuildImageBitwiseEqual"] = True
        write(out / "control-validation.json", result)
        print(json.dumps(result, indent=2), flush=True)
    elif args.phase in ("small", "native"):
        for name in cases:
            small = args.phase == "small"
            folder = launch(out, runtime, f"{args.phase}/{name}", configuration(out, name, "quality", small))
            validate_quality(folder)
    elif args.phase == "timing":
        chosen = [name for name in TIMED_CASES if name in cases]
        for repetition, order in enumerate((chosen, chosen[::-1])):
            for name in order:
                launch(out, runtime, f"timing/{name}-{repetition}", configuration(out, name, "timing"))
    elif args.phase == "profile":
        for name in TIMED_CASES:
            if name in cases:
                launch(out, runtime, f"profile/{name}", configuration(out, name, "profile"))
    if args.phase != "prepare" and not is_control:
        analyze(out)
    assert runtime_hashes(runtime) == manifest["runtimeHashes"], "Runtime changed during validation"
    manifest.update(lastCompletedPhase=args.phase, runtimeUnchanged=True)
    write(out / "manifest.json", manifest)
    write(out / "progress.json", dict(active=None, completedPhase=args.phase, finished=time.time()))


if __name__ == "__main__":
    main()

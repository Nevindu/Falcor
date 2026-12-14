"""Run LF acceptance probes with a local Mogwai and OpenEXR/numpy Python.

Artifacts and failures are retained under build/lf-validation/<suite>.
Every subprocess is waited on, including failures and timeouts.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import re
import hashlib
import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"
parser = argparse.ArgumentParser()
parser.add_argument("suite", choices=["transport", "native", "convergence"])
parser.add_argument("--runs", type=int, default=8, help="Minimum independent convergence runs (joint reuse uses at least 32)")
parser.add_argument("--frames", type=int, default=128, help="Minimum frames per convergence realization (joint reuse uses at least 512)")
parser.add_argument("--case", default="", help="Regular expression selecting cases or convergence comparisons")
parser.add_argument("--output", type=Path, help="Fresh output directory, preserving earlier acceptance evidence")
parser.add_argument("--device-type", choices=("vulkan", "d3d12"), default="vulkan")
parser.add_argument("--reuse-schedule", choices=("Auto", "Compact", "Fused", "Direct"), default="Direct")
args = parser.parse_args()
OUT = ROOT / "build/lf-validation" / args.suite
if args.device_type != "vulkan":
    OUT = OUT.with_name(OUT.name + "-" + args.device_type)
if args.suite == "convergence" and (args.runs != 8 or args.frames != 128):
    OUT = OUT.with_name(f"convergence-r{args.runs}-f{args.frames}")
if args.output:
    OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=not bool(args.output))
REPORT = OUT / ("report.json" if not args.case else "report-subset-" + hashlib.sha256(args.case.encode()).hexdigest()[:8] + ".json")
report = []


def render(name, config, accumulated=False):
    if args.case and not re.search(args.case, name):
        return None
    directory = OUT / name
    directory.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
    env.update(LF_RESTIR="1", LF_VALIDATE_TRANSPORT="1", LF_ADVANCE_SEED="1", LF_FRAMES="3", LF_OUTPUT=str(directory), LF_REUSE_SCHEDULE=args.reuse_schedule)
    env.update({"LF_" + k: str(v) for k, v in config.items()})
    with (directory / "process.log").open("w") as log:
        try:
            result = subprocess.run([str(EXE), "--headless", "--device-type", args.device_type, "--script",
                str(ROOT / "tests/light_field/render_validation.py")], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = -1
    entry = {"case": name, "exitCode": code, "processReaped": True, "configuration": config,
        "requestedDeviceType": args.device_type}
    files = list(directory.glob("*Accumulate.output*.exr" if accumulated else "*PathTracer.color*.exr"))
    image = None
    if files:
        image = next(iter(OpenEXR.File(str(files[-1])).channels().values())).pixels[..., :3].astype(np.float64)
        entry.update(shape=list(image.shape), finite=bool(np.isfinite(image).all()), nonblank=bool(np.any(image > 0)), nonnegative=bool(np.all(image >= 0)),
            meanRGB=image.mean(axis=(0, 1)).tolist())
    entry["passed"] = code == 0 and image is not None and entry["finite"] and entry["nonblank"] and entry["nonnegative"]
    if "WIDTH" in config and "HEIGHT" in config and image is not None:
        entry["dimensionsMatch"] = list(image.shape) == [int(config["HEIGHT"]), int(config["WIDTH"]), 3]
        entry["passed"] &= entry["dimensionsMatch"]
    if config.get("SCENE_KIND") == "emitter" and image is not None:
        entry["zeroChannelsPreserved"] = bool(np.all(image[..., [0, 2]] == 0))
        entry["passed"] &= entry["zeroChannelsPreserved"]
    if (directory / "statistics.json").exists():
        entry["statistics"] = json.loads((directory / "statistics.json").read_text())
    report.append(entry)
    REPORT.write_text(json.dumps(report, indent=2))
    print(name, "PASS" if entry["passed"] else "FAIL", entry.get("meanRGB"), flush=True)
    if not entry["passed"]:
        raise RuntimeError(f"Validation failed: {directory / 'process.log'}")
    if accumulated and int(config.get("RUNS", 1)) > 1:
        return [next(iter(OpenEXR.File(str(next(directory.glob(f"raw-run-{run}.*Accumulate.output*.exr")))).channels().values())).pixels[..., :3].astype(np.float64)
            for run in range(int(config["RUNS"]))]
    return image


if args.suite == "transport":
    for shift in ("Hybrid", "Reconnection"):
        for filter in ("Point", "Gaussian"):
            render(f"{shift}-{filter}-generation", dict(SHIFT=shift, FILTER=filter, NEIGHBORS="None", TEMPORAL=0))
            render(f"{shift}-{filter}-environment", dict(SHIFT=shift, FILTER=filter,
                SCENE="light_field/validation_transport.pyscene", NEIGHBORS="CombinedSpatioAngular", TEMPORAL=1))
            render(f"{shift}-{filter}-analytic", dict(SHIFT=shift, FILTER=filter,
                SCENE="light_field/validation_transport.pyscene", SCENE_KIND="analytic", NEIGHBORS="CombinedSpatioAngular", TEMPORAL=1))
    for mode in ("SpatialOnly", "AngularOnly", "CombinedSpatioAngular", "JointSpatioAngular"):
        render(mode, dict(NEIGHBORS=mode, FILTER="Gaussian", ROUNDS=3, TEMPORAL=1, ANCHOR_WEIGHTS="[1,3,7]"))
    for representation in ("DirectInterlaced", "Quilt"):
        for filter in ("Point", "Gaussian"):
            render(f"{representation}-{filter}-motion", dict(REPRESENTATION=representation, FILTER=filter,
                NEIGHBORS="None", TEMPORAL=1, CAMERA_STEP=.00025, FRAMES=5))
            render(f"{representation}-{filter}-emitter", dict(REPRESENTATION=representation, FILTER=filter,
                SCENE="light_field/validation_transport.pyscene", SCENE_KIND="emitter",
                NEIGHBORS="CombinedSpatioAngular", TEMPORAL=1, ANCHOR_WEIGHTS="[1,3,7]"))
    render("recursive-glass", dict(FILTER="Gaussian", SCENE="light_field/validation_glass.pyscene",
        REPURPOSE=0, NEIGHBORS="CombinedSpatioAngular", ROUNDS=3, TEMPORAL=1, FRAMES=12))
    for filter in ("Point", "Gaussian"):
        render(f"closed-glass-Reconnection-{filter}", dict(SHIFT="Reconnection", FILTER=filter,
            SCENE="light_field/validation_glass.pyscene", NEIGHBORS="CombinedSpatioAngular", TEMPORAL=1))
    for case in ("vertical", "material", "dimensions", "explicit", "filter", "convergence", "representation", "calibration"):
        render(f"reset-{case}", dict(TEMPORAL=1, FRAMES=4, RESET_CASE=case))
    render("Box-Extend", dict(FILTER="Box", BOUNDARY="Extend", NEIGHBORS="CombinedSpatioAngular", TEMPORAL=1))
    render("Quilt-Pixel2D", dict(REPRESENTATION="Quilt", FILTER="Gaussian", QUILT_FILTER="Pixel2D",
        NEIGHBORS="CombinedSpatioAngular", TEMPORAL=1, CAMERA_STEP=.00025))
    render("Angular-Unguided-Refill", dict(FILTER="Gaussian", NEIGHBORS="AngularOnly", EPI_GUIDED=0, ANGULAR_REFILL=1))
    for filter in ("Point", "Gaussian"):
        render(f"environment-motion-{filter}", dict(FILTER=filter, SCENE="light_field/validation_transport.pyscene",
            TEMPORAL=1, CAMERA_STEP=.00025, FRAMES=4))
elif args.suite == "native":
    for representation, width, height in (("DirectInterlaced", 1440, 2560), ("Quilt", 4092, 4092)):
        for filter in ("Point", "Gaussian"):
            render(f"{representation}-{filter}", dict(REPRESENTATION=representation, FILTER=filter,
                WIDTH=width, HEIGHT=height, NEIGHBORS="SpatialOnly", TEMPORAL=1, FRAMES=2, VALIDATE_TRANSPORT=0))
else:
    comparisons = []
    # Each run resets all history and accumulation with independent streams.
    # Infer uncertainty across RUN means, never across correlated frames.
    variants = [(representation, filter, "", {}) for representation in ("DirectInterlaced", "Quilt")
        for filter in ("Point", "Gaussian")]
    variants += [
        ("DirectInterlaced", "Point", "Rounds3-Unequal", dict(ROUNDS=3, ANCHOR_WEIGHTS="[1,3,7]")),
        ("DirectInterlaced", "Gaussian", "Joint3-Unequal", dict(ROUNDS=3, NEIGHBORS="JointSpatioAngular", ANCHOR_WEIGHTS="[1,3,7]")),
        ("DirectInterlaced", "Gaussian", "RepurposeOff", dict(REPURPOSE=0)),
        ("DirectInterlaced", "Box", "Extend", dict(BOUNDARY="Extend")),
        ("Quilt", "Gaussian", "Pixel2D", dict(QUILT_FILTER="Pixel2D")),
        ("DirectInterlaced", "Point", "ReconnectionGlass", dict(SHIFT="Reconnection", SCENE="light_field/validation_glass.pyscene")),
        ("DirectInterlaced", "Gaussian", "ReconnectionGlass", dict(SHIFT="Reconnection", SCENE="light_field/validation_glass.pyscene")),
    ]
    for representation, filter, variant, extra in variants:
        name = f"{representation}-{filter}" + ("-" + variant if variant else "")
        if args.case and not re.search(args.case, name):
            continue
        dimensions = dict(WIDTH=64, HEIGHT=32) if representation == "DirectInterlaced" else dict(WIDTH=88, HEIGHT=48)
        assert args.runs >= 2
        # Chained joint reuse has a heavy-tailed run distribution. A pilot at
        # eight short runs was insufficient; keep the same statistical gate
        # and collect more independent realizations and frames instead.
        runs = max(args.runs, 32) if "Joint3" in variant else args.runs
        frames = max(args.frames, 512) if "Joint3" in variant else args.frames
        common = dict(REPRESENTATION=representation, FILTER=filter, ACCUMULATE=1,
            VALIDATE_TRANSPORT=0, FRAMES=frames, RUNS=runs, **dimensions)
        common.update(extra)
        reference_images = render(f"{name}-reference", dict(common, RESTIR=0, SPP=8,
            SEED=104729), accumulated=True)
        restir_config = dict(common, RESTIR=1, SPP=1, SEED=104729 * (runs + 1), TEMPORAL=1)
        restir_config.setdefault("NEIGHBORS", "CombinedSpatioAngular")
        restir_images = render(f"{name}-restir", restir_config, accumulated=True)
        def regions(image):
            return np.array([block.mean(axis=(0, 1)) for row in np.array_split(image, 4, axis=0)
                for block in np.array_split(row, 4, axis=1)])
        a, b = np.array([regions(x) for x in reference_images]), np.array([regions(x) for x in restir_images])
        assert len(a) == len(b) == runs
        delta = b.mean(axis=0) - a.mean(axis=0)
        se = np.sqrt(a.var(axis=0, ddof=1) / runs + b.var(axis=0, ddof=1) / runs)
        z = np.abs(delta) / np.maximum(se, 1e-8)
        comparisons.append(dict(representation=representation, filter=filter, variant=variant, independentRuns=runs, framesPerRun=frames,
            maxZ=float(z.max()), passed=bool(np.all(z < 5)), meanDifference=delta.mean(axis=0).tolist(),
            referenceMean=a.mean(axis=(0, 1)).tolist(), restirMean=b.mean(axis=(0, 1)).tolist()))
        (OUT / REPORT.name.replace("report", "comparisons")).write_text(json.dumps(comparisons, indent=2))
        print(comparisons[-1], flush=True)
    assert comparisons and all(c["passed"] for c in comparisons), comparisons

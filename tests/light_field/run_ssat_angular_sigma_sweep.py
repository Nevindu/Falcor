"""Eight-seed PrunedRace angular-sigma sweep with scaled or fixed view support.

The temporary renderer variant changes both the SSAT enumeration support and
PrunedRace's angular-sigma validation. Source and deployed code are restored
after the sweep. The sigma-0.5 control must reproduce the accepted two-view
benchmark exactly before other sigma values are rendered.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import statistics

import numpy as np

from gris_1_tree_equal_time import PrimaryScorer, read_rgb
from run_ssat_spatial_sigma_sweep import (ROOT, DEPLOY, SOURCE, SHADER, BUILD,
    WORKER, BASE, SEEDS, METRICS, sha, write_json, read_json, build, run_variant)


CPP = ROOT / "Source/Modules/ReSTIRPathTracing/LightField.cpp"
PLUGIN = DEPLOY / "plugins/PathTracer.dll"
OUTPUTS = {
    "four-sigma": Path(r"D:\Falcor9-Benchmarks\ssat_angular_sigma_4sigma_sweep"),
    "fixed-two": Path(r"D:\Falcor9-Benchmarks\ssat_angular_sigma_fixed_two_sweep"),
}
SIGMAS = (0.5, 0.25, 0.375, 0.75, 1.0)
OLD_SUPPORT = (b"        // At |delta U| >= 6, the existing angular exponent is <= -144.\n"
               b"        // This prunes FP32-zero weights, not nonzero real Gaussian tails.\n"
               b"        float2 support = saturate(float2(phase - 6.f / views, phase + 6.f / views));")
NEW_SUPPORT = {
    "four-sigma": (b"        // Experimental four-sigma support; small nonzero Gaussian tails are excluded.\n"
                   b"        float angularSupport = 4.f * angularSigma;\n"
                   b"        float2 support = saturate(float2(phase - angularSupport / views, phase + angularSupport / views));"),
    "fixed-two": (b"        // Experimental fixed two-view support for angular-kernel ablation.\n"
                  b"        // Small nonzero Gaussian tails are excluded for every sigma.\n"
                  b"        float2 support = saturate(float2(phase - 2.f / views, phase + 2.f / views));"),
}
OLD_VALIDATION = (b'if (options.ssatSampler != "Race")\n'
                  b'        FALCOR_CHECK(options.jointPoolBuilder == "SSAT" && options.ssatGatherRadius == 1 && options.ssatAngularSigma == 0.5f,\n'
                  b'            "LF optimized SSAT samplers require jointPoolBuilder=SSAT, ssatGatherRadius=1 and ssatAngularSigma=0.5");')
NEW_VALIDATION = (b'if (options.ssatSampler == "PrunedRace")\n'
                  b'        FALCOR_CHECK(options.jointPoolBuilder == "SSAT" && options.ssatGatherRadius == 1,\n'
                  b'            "LF PrunedRace requires jointPoolBuilder=SSAT and ssatGatherRadius=1");\n'
                  b'    if (options.ssatSampler == "Envelope")\n'
                  b'        FALCOR_CHECK(options.jointPoolBuilder == "SSAT" && options.ssatGatherRadius == 1 && options.ssatAngularSigma == 0.5f,\n'
                  b'            "LF Envelope requires jointPoolBuilder=SSAT, ssatGatherRadius=1 and ssatAngularSigma=0.5");')


def exact_control(out: Path) -> bool:
    for index in range(len(SEEDS)):
        name = f"sample-{index:02d}.PathTracer.color.0.exr"
        if not np.array_equal(read_rgb(out / "sigma-0.5" / name),
                              read_rgb(BASE / "quality/reuse" / name)):
            return False
    return True


def score_and_report(out: Path, records: list[dict], scorer: PrimaryScorer,
                     control_exact: bool, cutoff_mode: str) -> None:
    for row in records:
        folder = out / row["label"]
        per_seed = []
        for index, seed in enumerate(SEEDS):
            image = folder / f"sample-{index:02d}.PathTracer.color.0.exr"
            per_seed.append(dict(seed=seed, image=image.name, sha256=sha(image), **scorer(read_rgb(image))))
        row["perSeed"] = per_seed
        row["meanMetrics"] = {key: float(statistics.mean(x[key] for x in per_seed)) for key in METRICS}
        row["timeErrorSquared"] = {key: row["timingMs"]["median"] * row["meanMetrics"][key] ** 2 for key in METRICS}
    baseline = records[0]
    for row in records:
        paired = {}
        for key in METRICS:
            delta = np.array([a[key] - b[key] for a, b in zip(row["perSeed"], baseline["perSeed"])], dtype=np.float64)
            paired[key] = dict(mean=float(delta.mean()), sampleStd=float(delta.std(ddof=1)),
                standardError=float(delta.std(ddof=1) / np.sqrt(len(delta))),
                improvedSeeds=int(np.sum(delta < 0)), values=delta.tolist())
        row["pairedVsSigma0_5"] = paired
    fixed = cutoff_mode == "fixed-two"
    cutoffs = [2.0] * len(SIGMAS) if fixed else [4 * x for x in SIGMAS]
    cutoff_rule = "abs(delta U) <= 2 per query family" if fixed else \
        "abs(delta U) <= 4*ssatAngularSigma per query family"
    caveat = ("The fixed two-view cutoff excludes different fractions of each sigma's nonzero Gaussian tail. "
              "This isolates weight shape within the same enumerated candidate set, but is not a full-support Gaussian sweep. "
              "This is a fixed-workload sweep, not an equal-time PT comparison.") if fixed else \
        ("Changing angular sigma also changes the enumerated candidate set under the requested four-sigma cutoff. "
         "The finite cutoff omits nonzero Gaussian tails. This is a fixed-workload sweep, not an equal-time PT comparison.")
    result = dict(schema=f"falcor9-pruned-race-angular-sigma-{cutoff_mode}-v1", status="complete",
        scene="test_scenes/cornell_box.pyscene", dimensions=[1440, 2560],
        initialTrees=1, spatialSigma=3.0, rounds=3, jointNeighbors=6,
        guiding="None", viewCutoffRule=cutoff_rule,
        angularSigmas=SIGMAS, viewCutoffs=cutoffs, seeds=SEEDS,
        reference=str(out / "reference-4096spp.exr"),
        referenceSha256=sha(out / "reference-4096spp.exr"),
        baselineSigma0_5ExactVsSavedTwoView=control_exact, records=records,
        caveat=caveat)
    write_json(out / "results.json", result)
    lines = [f"# PrunedRace angular-sigma sweep with {'fixed two-view' if fixed else 'four-sigma'} cutoff", "",
        "Cornell 1440×2560; one tree, spatial sigma 3, three joint reuse rounds, six neighbors, no temporal reuse, repurposing, or compatibility guiding. Eight paired seeds.",
        ("The view cutoff is held at two view units for every sigma." if fixed else
         "The view cutoff scales with angular sigma. At sigma 0.5 the cutoff is two view units, matching the earlier two-view experiment."), "",
        "| Angular sigma | View cutoff | MAPE | RMSE | relRMSE | Frame median (ms) | t×RMSE² | t×relRMSE² |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        m = row["meanMetrics"]
        t = row["timeErrorSquared"]
        lines.append(f"| {row['sigma']:g} | {2 if fixed else 4 * row['sigma']:g} | {m['mape_subpixel']:.9f} | {m['rmse_subpixel']:.9f} | {m['relrmse_subpixel']:.9f} | {row['timingMs']['median']:.3f} | {t['rmse_subpixel']:.5f} | {t['relrmse_subpixel']:.5f} |")
    lines += ["", "Paired mean changes against angular sigma 0.5 (negative is lower error):", "",
        "| Sigma | ΔMAPE | ΔRMSE | ΔrelRMSE | Improved seeds (MAPE/RMSE/relRMSE) |",
        "|---:|---:|---:|---:|---:|"]
    for row in records:
        p = row["pairedVsSigma0_5"]
        lines.append(f"| {row['sigma']:g} | {p['mape_subpixel']['mean']:+.9f} | {p['rmse_subpixel']['mean']:+.9f} | {p['relrmse_subpixel']['mean']:+.9f} | {p['mape_subpixel']['improvedSeeds']}/{p['rmse_subpixel']['improvedSeeds']}/{p['relrmse_subpixel']['improvedSeeds']} |")
    lines += ["", f"Sigma-0.5 images bitwise identical to all eight earlier accepted two-view images: **{control_exact}**.",
        "Frame time is renderFrame plus device.wait, with profiling/capture/readback outside the 16 timed frames after 24 warmups. Raw images, per-seed results, effective settings, timings, logs, and temporary source variants are retained.",
        "", caveat, "Matched PT SPP must be measured again for a new equal-time comparison."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(cutoff_mode: str) -> None:
    original_shader = SOURCE.read_bytes()
    original_cpp = CPP.read_bytes()
    if (original_shader.count(OLD_SUPPORT) != 1 or original_cpp.count(OLD_VALIDATION) != 1
            or sha(SOURCE) != sha(SHADER)):
        raise RuntimeError("Expected unmodified six-view PrunedRace source and deployed shader")
    base_settings = read_json(BASE / "quality/reuse/settings.json")
    old_results = read_json(BASE / "results.json")
    out = OUTPUTS[cutoff_mode] / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    for path in (WORKER, Path(__file__),
                 ROOT / "tests/light_field/run_ssat_spatial_sigma_sweep.py",
                 ROOT / "tests/light_field/gris_1_tree_equal_time.py"):
        shutil.copy2(path, out / path.name)
    shutil.copy2(BASE / "calibration.json", out / "calibration.json")
    shutil.copy2(BASE / "reference-4096spp.exr", out / "reference-4096spp.exr")
    shutil.copy2(SOURCE, out / "LFSSAT-original.slang")
    shutil.copy2(CPP, out / "LightField-original.cpp")
    write_json(out / "metric-schema.json", old_results["metricSchema"])
    write_json(out / "manifest.json", dict(status="running", output=str(out),
        createdUtc=datetime.now(timezone.utc).isoformat(), cutoffMode=cutoff_mode,
        sigmas=SIGMAS,
        cutoffs=[2.0] * len(SIGMAS) if cutoff_mode == "fixed-two" else [4 * x for x in SIGMAS], seeds=SEEDS,
        originalShaderSha256=sha(SOURCE), originalCppSha256=sha(CPP),
        originalDeployedSha256=sha(SHADER), originalPluginSha256=sha(PLUGIN),
        workerSha256=sha(WORKER)))
    accepted = False
    try:
        SOURCE.write_bytes(original_shader.replace(OLD_SUPPORT, NEW_SUPPORT[cutoff_mode]))
        CPP.write_bytes(original_cpp.replace(OLD_VALIDATION, NEW_VALIDATION))
        build(out, cutoff_mode)
        shutil.copy2(SOURCE, out / f"LFSSAT-{cutoff_mode}.slang")
        shutil.copy2(CPP, out / f"LightField-{cutoff_mode}.cpp")
        manifest = read_json(out / "manifest.json")
        manifest.update(variantShaderSha256=sha(SOURCE), variantCppSha256=sha(CPP),
                        variantPluginSha256=sha(PLUGIN))
        write_json(out / "manifest.json", manifest)
        scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"), old_results["metricSchema"])
        records = []
        for sigma in SIGMAS:
            row = run_variant(out, base_settings, sigma, axis="angular")
            records.append(row)
            write_json(out / "progress.json", dict(completed=[x["sigma"] for x in records],
                lastMedianMs=row["timingMs"]["median"]))
            print("ANGULAR_SIGMA_COMPLETE", sigma, row["timingMs"]["median"], flush=True)
            if sigma == 0.5 and not exact_control(out):
                raise AssertionError(f"{cutoff_mode} control differs from accepted two-view baseline")
        score_and_report(out, records, scorer, True, cutoff_mode)
        accepted = True
    finally:
        SOURCE.write_bytes(original_shader)
        CPP.write_bytes(original_cpp)
        try:
            build(out, "restore-original")
            restored = (SOURCE.read_bytes() == original_shader and CPP.read_bytes() == original_cpp
                        and sha(SOURCE) == sha(SHADER))
        except BaseException as error:
            restored = False
            (out / "restore-failure.txt").write_text(repr(error), encoding="utf-8")
        manifest = read_json(out / "manifest.json")
        manifest.update(status="accepted" if accepted and restored else "partial",
            restored=restored, restoredShaderSha256=sha(SOURCE),
            restoredCppSha256=sha(CPP), restoredDeployedSha256=sha(SHADER),
            restoredPluginSha256=sha(PLUGIN),
            finishedUtc=datetime.now(timezone.utc).isoformat())
        write_json(out / "manifest.json", manifest)
    if not restored:
        raise RuntimeError(f"Original renderer not restored: {out}")
    print("ACCEPTED", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", choices=tuple(OUTPUTS), default="four-sigma")
    main(parser.parse_args().cutoff)

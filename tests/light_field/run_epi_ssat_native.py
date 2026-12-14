"""Native Go Cornell: one-tree, three-round, six-neighbor EPI versus PrunedRace.

Uses the existing raw-HDR worker and physical-subpixel metric implementation.
Each invocation creates a fresh directory; no renderer/source mutations.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

import numpy as np

from gris_1_tree_equal_time import PrimaryScorer, read_rgb, provenance, sha, write_json

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
BASE = ROOT / "build/lf-ssat-optimized-quality/20260928T213415Z"
WORKER = ROOT / "tests/light_field/render_selection_quality.py"
KEYS = ("rmse_subpixel", "relrmse_subpixel", "mape_subpixel")
SEEDS = [100000 + 104729 * i for i in range(8)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(values):
    return dict(mean=float(np.mean(values)), sampleStd=float(np.std(values, ddof=1)),
                standardError=float(np.std(values, ddof=1) / np.sqrt(len(values))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("D:/Falcor9-Benchmarks/epi_vs_ssat") /
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--equivalent-to", type=Path, help="Require all seeded HDR captures to equal an earlier campaign")
    parser.add_argument("--epi-view-budget", type=int, default=8, choices=range(1, 65))
    parser.add_argument("--epi-row-radius", type=int, default=1, choices=range(9))
    parser.add_argument("--include-epi-baseline", action="store_true",
                        help="Also remeasure the original eight-bin, three-row EPI configuration")
    parser.add_argument("--baseline-campaign", type=Path,
                        help="Require unchanged EPI-baseline and SSAT captures to match this saved campaign")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print("NATIVE_COMPARISON_DIRECTORY", out, flush=True)
    old = read_json(BASE / "manifest.json")
    base = read_json(BASE / "PrunedRace-3round/settings.json")
    old_ref = Path(old["reference"])
    assert sha(old_ref) == old["referenceSHA256"] and old["referenceSPP"] == 4096
    reference_config = read_json(old_ref.parent / "configuration.json")
    assert base["baseConfiguration"]["dimensions"] == reference_config["dimensions"] == [1440, 2560]
    calibration = ROOT / "build/lf-selection-quality/20260928T000256Z/calibration.json"
    assert sha(calibration) == sha(Path(reference_config["options"]["lightFieldOptions"]["calibrationProfile"]))
    shutil.copy2(calibration, out / "calibration.json")
    shutil.copy2(WORKER, out / "render.py")
    shutil.copy2(Path(__file__), out / Path(__file__).name)
    shutil.copy2(ROOT / "tests/light_field/gris_1_tree_equal_time.py", out / "metric-helper.py")
    base["baseConfiguration"]["options"]["lightFieldOptions"]["calibrationProfile"] = str(out / "calibration.json")
    frozen = provenance()
    write_json(out / "provenance.json", frozen)
    (out / "git-status.txt").write_bytes(subprocess.check_output(["git", "status", "--short"], cwd=ROOT))
    with (out / "git-diff.patch").open("wb") as stream:
        subprocess.run(["git", "diff", "--no-ext-diff"], cwd=ROOT, stdout=stream, check=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu",
                          "--format=csv"], capture_output=True, text=True, check=True)
    (out / "gpu.csv").write_text(gpu.stdout)
    # Keep complete local shader/host sources, including untracked LF files.
    for folder in ("Source/Modules/ReSTIRPathTracing", "Source/RenderPasses/PathTracer"):
        for source in (ROOT / folder).iterdir():
            if source.suffix in (".slang", ".cpp", ".h"):
                destination = out / "sources" / folder / source.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
    report = dict(status="running", dimensions=[1440, 2560], initialTrees=1, rounds=3,
                  neighborsPerRound=6, repurposing=False, temporal=False, seeds=SEEDS,
                  graphicsAPI="D3D12", measurement="raw linear HDR physical RGB subpixels",
                  timingProtocol=dict(warmupFrames=24, measuredFrames=16, freshProcessesPerMethod=3,
                                      aggregation="median of process medians", includes="renderFrame plus device.wait",
                                      excludes="startup, compilation, profiling, capture, readback, scoring"), results={})
    write_json(out / "results.json", report)

    def run(label, cfg):
        folder = out / label
        folder.mkdir()
        write_json(folder / "settings.json", cfg)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LF_")}
        env.update(LF_QUALITY_OUTPUT=str(folder), LF_QUALITY_SETTINGS=str(folder / "settings.json"),
                   PYTHONDONTWRITEBYTECODE="1")
        print("START", label, flush=True)
        start = time.perf_counter()
        with (folder / "process.log").open("w", encoding="utf-8") as log:
            process = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless", "--device-type", "d3d12",
                                      "--script", str(out / "render.py")], cwd=ROOT, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, timeout=2400)
        write_json(folder / "process-result.json", dict(exitCode=process.returncode, processReaped=True,
                                                       seconds=time.perf_counter() - start))
        assert process.returncode == 0, folder / "process.log"
        assert read_json(folder / "completion.json")["complete"]
        actual = read_json(folder / "configuration.json")
        assert actual["camera"] == reference_config["camera"]
        assert actual["dimensions"] == [1440, 2560]
        # The transport/measurement options must agree with the saved reference.
        for key, value in reference_config["options"].items():
            if key not in ("lightFieldOptions", "useReSTIRPT", "fixedSeed"):
                assert actual["options"][key] == value, (label, key)
        for key in ("representation", "filter", "boundary"):
            assert actual["options"]["lightFieldOptions"][key] == reference_config["options"]["lightFieldOptions"][key]
        return folder

    try:
        # Audit the reused reference against an exact native seeded PT realization.
        check = copy.deepcopy(base)
        check.update(mode="PT", referenceSPP=1, referenceSeed=20000000, rounds=1,
                     qualityProfile=False, unprofiledTiming=False,
                     lightFieldOverrides=dict(jointPoolBuilder="Analytic", ssatSampler="Race",
                                              jointNeighborSelection="RankedPool", neighbors="None",
                                              ssatCompatibility="None"))
        checked = run("reference-check", check)
        same = np.array_equal(read_rgb(next(checked.glob("pt-0001spp.*.exr"))),
                              read_rgb(next(old_ref.parent.glob("pt-0001spp.*.exr"))))
        report["referenceSeededCheckBitwiseEqual"] = bool(same)
        if same:
            shutil.copy2(old_ref, out / "reference-4096spp.exr")
            schema = old["protocol"]
            report["referenceReused"] = True
            report["referenceNoiseEstimate"] = old["referenceNoiseEstimate"]
        else:
            check["referenceSPP"] = 4096
            generated = run("reference-regenerated", check)
            shutil.copy2(next(generated.glob("pt-4096spp.*.exr")), out / "reference-4096spp.exr")
            ref64 = read_rgb(out / "reference-4096spp.exr").astype(np.float64)
            schema = dict(old["protocol"], reference_rgb_float64_sha256=hashlib.sha256(ref64.astype("<f8").tobytes()).hexdigest(),
                          mape_floor=max(0.01 * float(ref64.mean()), 1e-20))
            report["referenceReused"] = False
            del ref64
        reference = out / "reference-4096spp.exr"
        scorer = PrimaryScorer(read_rgb(reference), schema)
        report.update(referenceSPP=4096, referenceSha256=sha(reference), metricSchema=schema)
        if not same:
            report["referenceNoiseEstimate"] = scorer(read_rgb(next(generated.glob("pt-2048spp.*.exr"))))
        write_json(out / "metric-schema.json", schema)
        write_json(out / "results.json", report)
        arms = {
            "EPI": dict(jointPoolBuilder="EPI", ssatSampler="Race", epiNeighbors=6,
                        epiLookup="Arithmetic", epiGuidance="PrimaryHit", epiSharedCandidates=True,
                        spatialNeighbors=0, angularNeighbors=0, epiSourceViewBudget=args.epi_view_budget,
                        epiRowRadius=args.epi_row_radius, epiSigmaX=1., epiSigmaY=1., epiScoreMode="Gaussian", epiDistanceCutoff=0.),
            "SSAT-PrunedRace": dict(jointPoolBuilder="SSAT", ssatSampler="PrunedRace",
                                    spatialNeighbors=3, angularNeighbors=3, ssatGatherRadius=1,
                                    ssatSpatialSigma=3., ssatAngularSigma=.5),
        }
        if args.include_epi_baseline:
            arms["EPI-baseline"] = dict(arms["EPI"], epiSourceViewBudget=8, epiRowRadius=1)
        report["experiment"] = dict(epiViewBudget=args.epi_view_budget, epiRowRadius=args.epi_row_radius,
                                    includeEPIBaseline=args.include_epi_baseline,
                                    baselineCampaign=str(args.baseline_campaign.resolve()) if args.baseline_campaign else None)
        report["timingProtocol"]["processOrder"] = []
        for repeat in range(3):
            names = list(arms)
            # With three arms, balance each method's position in the run order.
            order = names[repeat:] + names[:repeat] if len(names) == 3 else (names if repeat % 2 == 0 else names[::-1])
            report["timingProtocol"]["processOrder"].append(order)
            for name in order:
                cfg = copy.deepcopy(base)
                overrides = dict(neighbors="JointSpatioAngular", repurposing=False, rounds=3,
                                 jointNeighborSelection="Weighted", reuseSchedule="Direct", epiGuided=True,
                                 angularRefill=False, angularRadius=4, ssatCompatibility="None",
                                 ssatEnvelopeFixedProposal=False, neighborDiagnosticSamples=0,
                                 validateTransport=False, profileReuseStages=False, measureReuseSuccess=False)
                overrides.update(arms[name])
                cfg.update(mode="Weighted", rounds=3, initialTrees=1, referenceSPP=0,
                           seeds=SEEDS if repeat == 0 else [], qualityProfile=False, unprofiledTiming=True,
                           timingWarmup=24, timingFrames=16, lightFieldOverrides=overrides)
                folder = run(f"{name}-run{repeat + 1}", cfg)
                effective = read_json(folder / "effective-properties.json")
                assert effective["samplesPerPixel"] == 1 and effective["useReSTIRPT"]
                for key, value in overrides.items():
                    assert effective["lightFieldOptions"][key] == value, (name, key)
                row = report["results"].setdefault(name, dict(settings=overrides, timingRuns=[], perSeed=[]))
                times = read_json(folder / "unprofiled-timings.json")["wallSamplesMs"]
                assert len(times) == 16 and np.isfinite(times).all() and min(times) > 0
                row["timingRuns"].append(dict(directory=folder.name, samplesMs=times, medianMs=statistics.median(times)))
                if repeat == 0:
                    samples = read_json(folder / "samples.json")
                    assert [s["seed"] for s in samples] == SEEDS
                    for sample in samples:
                        stats = sample["statistics"]
                        assert stats["freshPaths"] == stats["targets"] == stats["groups"] == 11059200
                        assert stats["anchorShifts"] == stats["temporalDomains"] == 0
                        assert stats["reuseCandidateSlots"] == 6 and stats["neighborIndexBytes"] == 0
                        assert stats["jointPoolBuilder"] == overrides["jointPoolBuilder"]
                        if overrides["jointPoolBuilder"] == "EPI":
                            assert stats["epiGuidance"] == "PrimaryHit" and stats["epiRowIndexBytes"] == 0
                            assert stats["epiPrimaryGuideBytes"] == stats["targets"] * 16
                            assert stats["weightedSelectionBytes"] == stats["targets"] * 3 * 6 * 4
                            assert stats["jointCacheBuildsThisFrame"] == 0
                        image = next(folder.glob(f'sample-{sample["index"]:02d}.*.exr'))
                        if args.equivalent_to:
                            previous = args.equivalent_to / f"{name}-run1" / image.name
                            assert np.array_equal(read_rgb(image), read_rgb(previous)), (name, sample["seed"], "HDR changed")
                        if args.baseline_campaign and name in ("EPI-baseline", "SSAT-PrunedRace"):
                            old_name = "EPI" if name == "EPI-baseline" else name
                            previous = args.baseline_campaign / f"{old_name}-run1" / image.name
                            assert np.array_equal(read_rgb(image), read_rgb(previous)), (name, sample["seed"], "Control HDR changed")
                        row["perSeed"].append(dict(seed=sample["seed"], image=str(image.relative_to(out)),
                                                   sha256=sha(image), **scorer(read_rgb(image))))
                    row["metrics"] = {k: summarize([v[k] for v in row["perSeed"]]) for k in KEYS}
                    if args.equivalent_to:
                        row["hdrBitwiseEquivalentTo"] = str(args.equivalent_to.resolve())
                    if args.baseline_campaign and name in ("EPI-baseline", "SSAT-PrunedRace"):
                        row["controlHDRBitwiseEquivalentTo"] = str(args.baseline_campaign.resolve())
                write_json(out / "results.json", report)
                print("COMPLETE", name, repeat + 1, "medianMs", row["timingRuns"][-1]["medianMs"], flush=True)

        for row in report["results"].values():
            medians = [r["medianMs"] for r in row["timingRuns"]]
            t = statistics.median(medians)
            row["frameTimeMs"] = dict(medianOfMedians=t, processMedians=medians,
                                       processMedianCV=statistics.stdev(medians) / statistics.mean(medians))
            row["timeErrorSquared"] = {k: t * row["metrics"][k]["mean"] ** 2 for k in KEYS}
            row["timeMeanSquaredError"] = {k: t * float(np.mean([v[k] ** 2 for v in row["perSeed"]])) for k in KEYS}
            row["timeError"] = {k: t * row["metrics"][k]["mean"] for k in KEYS}
        epi, ssat = (report["results"][n] for n in ("EPI", "SSAT-PrunedRace"))
        report["pairedEpiMinusSSAT"] = {
            k: dict(**summarize([a[k] - b[k] for a, b in zip(epi["perSeed"], ssat["perSeed"])]),
                    relativeChangePercent=100 * (epi["metrics"][k]["mean"] / ssat["metrics"][k]["mean"] - 1)) for k in KEYS}
        if args.include_epi_baseline:
            baseline = report["results"]["EPI-baseline"]
            report["pairedEpiMinusBaseline"] = {
                k: dict(**summarize([a[k] - b[k] for a, b in zip(epi["perSeed"], baseline["perSeed"])]),
                        relativeChangePercent=100 * (epi["metrics"][k]["mean"] / baseline["metrics"][k]["mean"] - 1),
                        improvedSeeds=sum(a[k] < b[k] for a, b in zip(epi["perSeed"], baseline["perSeed"]))) for k in KEYS}
        report["timeErrorDefinition"] = "t_ms * (mean per-seed metric)^2; lower is better; MAPE product is a heuristic"
        report["referenceNoiseSubtracted"] = False
        report["provenanceUnchanged"] = provenance() == frozen
        assert report["provenanceUnchanged"], "Renderer changed during campaign"
        report["status"] = "complete"
        write_json(out / "results.json", report)
        lines = ["# EPI versus SSAT PrunedRace: native Go Cornell", "",
                 "1440 x 2560, one fresh RIS tree per physical subpixel, repurposing OFF, temporal OFF, three reuse rounds, six neighbors per round. Gaussian LF, matched 18-mm reversed-view calibration, Reconnection, three-bounce limits, Direct schedule, D3D12.", "",
                 "Eight paired seeds scored separately against a matched 4096-spp PT reference. RMSE uses scene-linear radiance; relRMSE and MAPE below are ratios. No tone mapping, target masking, denoising, or across-seed image averaging.", "",
                 "| Selector | Frame ms | RMSE +/- SE | relRMSE +/- SE | MAPE +/- SE |",
                 "| --- | ---: | ---: | ---: | ---: |"]
        for name, row in report["results"].items():
            lines.append(f'| {name} | {row["frameTimeMs"]["medianOfMedians"]:.3f} | ' + " | ".join(
                f'{row["metrics"][k]["mean"]:.6f} +/- {row["metrics"][k]["standardError"]:.6f}' for k in KEYS) + " |")
        lines += ["", "Time-error uses frame time in milliseconds times the squared mean metric. Lower is better. This is an efficiency proxy, not a directly rendered equal-time comparison; MAPE has no general inverse-square time law.", "",
                  "| Selector | ms x RMSE^2 | ms x relRMSE^2 | ms x MAPE^2 |", "| --- | ---: | ---: | ---: |"]
        for name, row in report["results"].items():
            lines.append(f"| {name} | " + " | ".join(f'{row["timeErrorSquared"][k]:.6f}' for k in KEYS) + " |")
        lines += ["", f'Relative denominator: R + epsilon, epsilon = max(0.01 * mean(R), 1e-20) = {schema["mape_floor"]:.17g}.',
                  "RMSE = sqrt(mean((I-R)^2)); relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE = mean(abs(I-R)/(R+epsilon)).", "",
                  "Timing: three fresh processes per method, 24 warmup and 16 measured frames each; median of process medians. renderFrame plus device.wait, with capture, statistics readback, profiling, setup and compilation excluded. Three-arm order rotates; two-arm order alternates.", "",
                  f"EPI: arithmetic interval lookup, captured initial primary-hit guidance, one shared geometry traversal with independent round races; {args.epi_view_budget} view bins, row radius {args.epi_row_radius}, angular radius 4, residual sigmas 1/1, no distance cutoff (up to {2 * min(args.epi_view_budget, 9) * (2 * args.epi_row_radius + 1)} discovered addresses). SSAT PrunedRace: gather radius one, spatial sigma 3, angular sigma 0.5, conservative +/-6-view angular enumeration bound per query centre, compatibility guiding OFF. Enumeration budgets differ; selected-neighbor budgets match.", "",
                  "EPI-baseline, when included, uses eight view bins and row radius one (up to 48 discovered addresses), with all other EPI settings identical. Its timing is freshly measured in this campaign. Wider EPI coverage does not reproduce SSAT's exact candidate set or weight distribution; guidance remains PrimaryHit for both EPI arms and nominal for SSAT.", "",
                  f'Reference reused: {report["referenceReused"]}; native one-spp seeded PT audit bitwise equal to saved capture: {same}. Finite-reference noise is recorded and not subtracted. Standard errors exclude shared reference uncertainty. This is one scene, camera and calibration.', "",
                  "results.json includes individual frame scores, paired differences, all timing samples, t*error and t*mean(error^2), hashes and settings. Raw EXRs, effective properties, source snapshots, GPU identity and process logs are retained."]
        (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("NATIVE_COMPARISON_COMPLETE", out, flush=True)
    except BaseException as error:
        report.update(status="partial", failure=str(error))
        write_json(out / "results.json", report)
        raise


if __name__ == "__main__":
    main()

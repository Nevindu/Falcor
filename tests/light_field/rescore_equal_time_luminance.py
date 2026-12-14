"""Rescore saved LF equal-time EXRs in scalar luminance; never launches Falcor."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from gris_1_tree_equal_time import ROOT, SEEDS, read_json, read_rgb, sha, write_json


COEFFICIENTS = {
    "linear_Rec709": [0.2126, 0.7152, 0.0722],
    "renderer_target": [0.299, 0.587, 0.114],
}
METRICS = ("RMSE", "relRMSE", "MAPE")
OLD_KEYS = ("rmse_subpixel", "relrmse_subpixel", "mape_subpixel")
REFERENCE = ROOT / "build/lf-selection-quality/20260928T000256Z/PT/pt-4096spp.Accumulate.output.0.exr"
REFERENCE_SHA = "0d1d10099067553a1e5ffb7bccf1f1214a84bb1b213f60bc136a33b85a61ef13"
CAMPAIGNS = (
    ("epi_uniform_1", "EPI uniform, 1 tree", ROOT / "build/lf-epi-uniform-1tree-equal-time/20261012T162850Z"),
    ("pruned_uniform_1", "PrunedRace uniform, 1 tree", ROOT / "build/lf-ssat-uniform-1tree-equal-time/20261012T191648Z"),
    ("epi_gaussian44_32", "EPI Gaussian 4/4, 32 trees", ROOT / "build/lf-epi-gaussian-x4-y4-32tree-equal-time/20261012T183635Z"),
    ("epi_uniform_32", "EPI uniform, 32 trees", ROOT / "build/lf-epi-uniform-32tree-equal-time/20261012T161241Z"),
    ("pruned_gaussian_32", "PrunedRace Gaussian, 32 trees (older)", Path("D:/Falcor9-Benchmarks/gris_32tree_equal_time/20260930T230031Z")),
)


def metrics(estimate, reference):
    delta = np.asarray(estimate, dtype=np.float64) - reference
    relative = delta / (reference + max(0.01 * float(reference.mean()), 1e-20))
    return dict(RMSE=float(np.sqrt(np.mean(delta * delta))),
                relRMSE=float(np.sqrt(np.mean(relative * relative))),
                MAPE=float(np.mean(np.abs(relative))))


def aggregate(per_seed, frame_ms):
    mean, se, time_error = {}, {}, {}
    for metric in METRICS:
        values = np.array([row["metrics"][metric] for row in per_seed])
        mean[metric] = float(values.mean())
        se[metric] = float(values.std(ddof=1) / np.sqrt(len(values)))
        time_error[metric] = frame_ms * float(np.mean(values * values))
    return dict(frameMs=frame_ms, perSeed=per_seed, mean=mean, standardError=se,
                timeMeanSquaredError=time_error)


def compare(reuse, pt):
    assert [x["seed"] for x in reuse["perSeed"]] == [x["seed"] for x in pt["perSeed"]]
    return dict(
        errorRatio={k: reuse["mean"][k] / pt["mean"][k] for k in METRICS},
        reductionPercent={k: 100 * (1 - reuse["mean"][k] / pt["mean"][k]) for k in METRICS},
        timeErrorRatio={k: reuse["timeMeanSquaredError"][k] / pt["timeMeanSquaredError"][k] for k in METRICS},
        pairedSeedWins={k: sum(a["metrics"][k] < b["metrics"][k]
                              for a, b in zip(reuse["perSeed"], pt["perSeed"])) for k in METRICS},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/lf-equal-time-luminance/20261013")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    assert sha(REFERENCE) == REFERENCE_SHA
    reference = read_rgb(REFERENCE).astype(np.float64)
    ref_config = read_json(REFERENCE.parent / "configuration.json")
    half_path = REFERENCE.with_name("pt-2048spp.Accumulate.output.0.exr")
    half = read_rgb(half_path).astype(np.float64)
    scalar_refs = {name: np.einsum("...c,c->...", reference, w) for name, w in COEFFICIENTS.items()}
    reference_metadata = {}
    for name, weights in COEFFICIENTS.items():
        scalar_half = np.einsum("...c,c->...", half, weights)
        # Full = (half A + half B)/2; half A - full estimates full-reference noise.
        noise = float(np.mean((scalar_half - scalar_refs[name]) ** 2))
        reference_metadata[name] = dict(coefficients=weights,
            epsilon=max(0.01 * float(scalar_refs[name].mean()), 1e-20),
            estimatedReferenceNoiseMSE=noise, estimatedReferenceNoiseRMSE=noise ** 0.5)
    del half
    cache = {}
    validations = []

    def score(folder, old_row, arm):
        output = {name: [] for name in COEFFICIENTS}
        assert [row["seed"] for row in old_row["perSeed"]] == list(SEEDS)
        config_folder = folder / "quality" / arm
        config = read_json(config_folder / "configuration.json")
        assert config["camera"] == ref_config["camera"]
        assert config["dimensions"] == ref_config["dimensions"] == [1440, 2560]
        for row in old_row["perSeed"]:
            image_path = folder / row["capture"] if "capture" in row else config_folder / row["image"]
            digest = sha(image_path)
            assert digest == row["sha256"], image_path
            if digest not in cache:
                rgb = read_rgb(image_path).astype(np.float64)
                rgb_metrics = metrics(rgb, reference)
                scalar_metrics = {name: metrics(np.einsum("...c,c->...", rgb, weights), scalar_refs[name])
                                  for name, weights in COEFFICIENTS.items()}
                cache[digest] = (rgb_metrics, scalar_metrics)
            rgb_metrics, scalar_metrics = cache[digest]
            deviations = {key: abs(rgb_metrics[key] - row[old_key]) for key, old_key in zip(METRICS, OLD_KEYS)}
            assert max(deviations.values()) < 1e-12, (image_path, deviations)
            validations.append(dict(path=str(image_path), sha256=digest, rgbScoreAbsoluteDeviation=deviations))
            for name in COEFFICIENTS:
                output[name].append(dict(seed=row["seed"], path=str(image_path), sha256=digest,
                                         metrics=scalar_metrics[name]))
        return output

    comparisons = {}
    for key, label, folder in CAMPAIGNS:
        saved = read_json(folder / "results.json")
        manifest = read_json(folder / "manifest.json")
        assert manifest["status"] == "accepted"
        ref_hash = saved.get("referenceSha256", manifest.get("plan", {}).get("referenceSHA256"))
        assert ref_hash == REFERENCE_SHA, folder
        scored = {arm: score(folder, saved["rows"][arm], arm) for arm in ("reuse", "pt")}
        times = {arm: saved["rows"][arm].get("frameMs") for arm in scored}
        if times["reuse"] is None:
            times = {"reuse": saved["timing"]["target"]["robustMedianMs"],
                     "pt": saved["timing"]["pt"]["robustMedianMs"]}
        entry = dict(label=label, campaign=str(folder), sourceResultsSHA256=sha(folder / "results.json"),
                     sourceManifestSHA256=sha(folder / "manifest.json"),
                     ptSpp=saved.get("ptSpp", saved.get("ptTotalSPP")),
                     timingStatus="Accepted historical equal-time comparison; no new timing", transforms={})
        for name in COEFFICIENTS:
            arms = {arm: aggregate(scored[arm][name], times[arm]) for arm in scored}
            entry["transforms"][name] = dict(arms=arms, comparison=compare(arms["reuse"], arms["pt"]))
        comparisons[key] = entry
        print(f"Scored {label}", flush=True)

    folder = ROOT / "build/lf-pt21-estimate/20261012"
    saved = read_json(folder / "results.json")
    assert saved["status"] == "complete" and not saved["matchedBoundaryRevalidated"]
    scored = score(folder, saved, "pt21")
    entry = dict(label="EPI uniform optimized, 1 tree (PT21 estimate)", campaign=str(folder),
                 sourceResultsSHA256=sha(folder / "results.json"), ptSpp=21,
                 timingStatus="Approximate match: saved EPI timing, fresh PT21 timing; PT22 boundary not revalidated",
                 reusedEpiImagesFrom=comparisons["epi_uniform_1"]["campaign"], transforms={})
    for name in COEFFICIENTS:
        old_epi = comparisons["epi_uniform_1"]["transforms"][name]["arms"]["reuse"]
        arms = dict(reuse=aggregate(old_epi["perSeed"], saved["epiFrameMs"]),
                    pt=aggregate(scored[name], saved["frameMs"]))
        entry["transforms"][name] = dict(arms=arms, comparison=compare(arms["reuse"], arms["pt"]))
    comparisons["epi_uniform_1_optimized_pt21"] = entry
    result = dict(createdUtc=datetime.now(timezone.utc).isoformat(),
        analysisScriptSHA256=sha(Path(__file__)), renderProcessesLaunched=0,
        selection="Recent accepted uniform 1-tree comparisons and EPI Gaussian 4/4 32-tree; uniform EPI32 and older Gaussian PrunedRace32 included for context. Selection fixed before rescoring.",
        scope="Native CornellBox DirectInterlaced LF, 1440x2560, three rounds, six neighbors, temporal reuse and repurposing off; original luminance initial RIS target.",
        interpretation="Diagnostic only: raw interlaced RGB channels correspond to different view/subpixel measurements. Their scalar mixture is not same-view luminance.",
        metricDefinition=dict(transform="Apply coefficients to linear HDR estimate and reference before errors; no tone mapping or gamma",
            RMSE="sqrt(mean((Y-Yref)^2))", relRMSE="sqrt(mean(((Y-Yref)/(Yref+epsilon))^2))",
            MAPE="mean(abs(Y-Yref)/(Yref+epsilon)); stored as a fraction",
            epsilon="max(0.01*mean(Yref),1e-20)", aggregation="Mean of eight separate seed errors; images are not averaged before scoring",
            timeError="historical frame_ms * mean(error_seed^2); MAPE product is heuristic"),
        reference=dict(path=str(REFERENCE), sha256=REFERENCE_SHA, spp=4096,
            halfPath=str(half_path), halfSHA256=sha(half_path),
            noiseEstimate="mean((2048-SPP prefix minus 4096-SPP full)^2), assuming equal independent halves; estimate only, not subtracted",
            transforms=reference_metadata), comparisons=comparisons,
        validation=dict(allImageHashesMatch=True, allHistoricalRgbMetricsMatchWithin=1e-12,
            allCamerasAndDimensionsMatch=True, imageRowsVerified=len(validations), uniqueImagesScored=len(cache), images=validations))
    write_json(args.output / "results.json", result)
    report = ["# Saved LF equal-time benchmarks rescored in luminance", "",
        "No renders or new timings were performed. Native CornellBox 1440x2560, three reuse rounds, six neighbors, no temporal reuse or repurposing. These are the original luminance-target initial RIS runs, not the new channel-target mode.", "",
        "Each saved linear HDR estimate and the same 4096-SPP reference are converted to a scalar before applying error formulas. Eight per-seed errors are averaged; images are not averaged first. Relative metrics use epsilon = 0.01 * mean(scalar reference).", "",
        "This is a diagnostic mixture of different LF views/subpixels, not a same-view luminance measurement. It must not replace physical-subpixel errors.", ""]
    for name, weights in COEFFICIENTS.items():
        report += [f"## {name}: {weights}", "", "Reuse/PT ratios below: **less than 1 is better for reuse**.", "",
            "| Comparison | Reuse/PT ms | PT SPP | RMSE ratio | relRMSE ratio | MAPE ratio | Time-RMSE-squared ratio | Wins/8 (RMSE, relRMSE, MAPE) |",
            "|---|---:|---:|---:|---:|---:|---:|---|"]
        for entry in comparisons.values():
            row = entry["transforms"][name]
            c, a = row["comparison"], row["arms"]
            ratios = c["errorRatio"]
            wins = ", ".join(str(c["pairedSeedWins"][k]) for k in METRICS)
            report.append(f"| {entry['label']} | {a['reuse']['frameMs']:.3f} / {a['pt']['frameMs']:.3f} | {entry['ptSpp']} | {ratios['RMSE']:.4f} | {ratios['relRMSE']:.4f} | {ratios['MAPE']:.4f} | {c['timeErrorRatio']['RMSE']:.4f} | {wins} |")
        report += ["", "| Method | RMSE | relRMSE | MAPE % | T RMSE^2 | T relRMSE^2 | T MAPE^2 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for entry in comparisons.values():
            for arm, row in entry["transforms"][name]["arms"].items():
                m, t = row["mean"], row["timeMeanSquaredError"]
                label = entry["label"] if arm == "reuse" else f"PT{entry['ptSpp']} ({entry['label']})"
                report.append(f"| {label} | {m['RMSE']:.8f} | {m['relRMSE']:.8f} | {100*m['MAPE']:.5f} | {t['RMSE']:.8f} | {t['relRMSE']:.8f} | {t['MAPE']:.8f} |")
        report += ["", f"Estimated 4096-SPP scalar reference-noise RMSE: {reference_metadata[name]['estimatedReferenceNoiseRMSE']:.8f}; retained in scores.", ""]
    report += ["## Timing and verification", "", "The optimized EPI/PT21 row is an estimate check, not a newly validated integer-SPP boundary. It uses 80.058 ms saved EPI timing and 77.589 ms PT21 timing; PT22 was not revalidated. The other rows retain their accepted original PT matches. Time-error uses frame ms times mean squared per-seed error; its MAPE form is heuristic.", "",
        f"Verified {len(validations)} saved image hashes and reproduced every historical RGB error within 1e-12. All cameras and dimensions match. Full source paths, hashes, seeds, errors, standard errors and time-error products are in [results.json](results.json).", ""]
    (args.output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(str(args.output / "REPORT.md"), flush=True)


if __name__ == "__main__":
    main()

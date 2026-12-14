"""Isolated angular-sigma 1/2/3/4/6/8 sweep with cutoff = 4*sigma.

Retains the original X/Y offsets (-1,0,1), seven angular centres (-3..3),
radius-one gathers, spatial sigma 6, eight paired seeds and frozen reference.
Runs all six requested settings, with exhaustive GPU checks and three timing
processes each. Never changes the fixed-cutoff campaign or shared renderer.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics
import traceback

import numpy as np

import experiment_ssat_angular_extension as base
from run_ssat_spatial_sigma_sweep import ROOT, SEEDS, METRICS, read_json, write_json, sha
from gris_1_tree_equal_time import PrimaryScorer, read_rgb

PRIOR = Path(r"D:\Falcor9-Benchmarks\ssat_spatial6_angular2_4sigma\20261001T031050Z")
FIXED = Path(r"D:\Falcor9-Benchmarks\ssat_angular_extension_fixed_two\20261011T184236Z")
OUTPUT = Path(r"D:\Falcor9-Benchmarks\ssat_angular_extension_four_sigma")
SIGMAS = (1., 2., 3., 4., 6., 8.)
PRIMARY = "relrmse_subpixel"


def prepare(out):
    base.prepare(out)
    shader = PRIOR / "LFSSAT-four-sigma.slang"
    assert b"float angularSupport = 4.f * angularSigma;" in shader.read_bytes()
    for dst in (out / "LFSSAT-frozen.slang", out / "runtime/shaders/ReSTIRPathTracing/LFSSAT.slang"):
        shutil.copy2(shader, dst)
    shutil.copy2(FIXED / "results.json", out / "fixed-two-results.json")
    shutil.copy2(FIXED / "manifest.json", out / "fixed-two-manifest.json")
    shutil.copy2(PRIOR / "results.json", out / "prior-four-sigma-results.json")
    shutil.copy2(Path(__file__), out / "tools" / Path(__file__).name)
    fixed = read_json(FIXED / "manifest.json")
    manifest = read_json(out / "manifest.json")
    manifest.update(prior=str(PRIOR), fixedComparison=str(FIXED), schedule=SIGMAS,
        stoppingRule="Run all six explicitly requested sigma settings; no automatic extensions or wider spatial coverage.",
        shaderSha256=sha(shader), fixedResultsSha256=sha(FIXED / "results.json"))
    manifest["settings"].pop("cutoff")
    manifest["settings"].update(cutoffRule="4 * angularSigma", cutoffs=[4*s for s in SIGMAS])
    assert fixed["referenceSha256"] == manifest["referenceSha256"]
    write_json(out / "manifest.json", manifest)
    write_json(out / "results.json", dict(status="running", cutoffRule="4 * angularSigma", records=[], oracles=[], driftControls=[], comparisons=[]))
    print("FOUR-SIGMA PREPARED", out, flush=True)


def save(out, data):
    write_json(out / "results.json", data)
    report(out, data)


def report(out, data):
    rows = sorted(data["records"], key=lambda r:r["sigma"])
    fixed = {r["sigma"]:r for r in read_json(out / "fixed-two-results.json")["records"]}
    lines = ["# Angular-sigma sweep with a four-sigma view cutoff", "",
        "Cornell 1440 x 2560; spatial sigma 6; X/Y offsets -1,0,1; angular centres -3..3 (63 queries); radius-one gathers with fixed five-row coverage; one initial tree; six neighbours and three reuse rounds. Guiding, temporal reuse and repurposing are off. Eight paired seeds and the same frozen 4096-SPP physical-subpixel reference as the fixed-cutoff campaign.", "",
        "Angular cutoff is +/-4*sigma from each query family, including the existing 1/32-subpixel enumeration guard. Both weighting and candidate eligibility change as sigma increases. Query locations and spatial coverage stay fixed. No angular wrapping; physical view boundaries clip support.", "",
        f"Status: {data['status']}. Requested sigmas: 1, 2, 3, 4, 6, 8.", "",
        "| Angular sigma | Cutoff | MAPE | RMSE | Relative RMSE | Frame ms | Distinct IDs / 3 rounds |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        m = row["meanMetrics"]
        ms = statistics.median(t["median"] for t in row["timingProcesses"])
        lines.append(f"| {row['sigma']:g} | {4*row['sigma']:g} | {m[METRICS[0]]:.9f} | {m[METRICS[1]]:.9f} | {m[PRIMARY]:.9f} | {ms:.3f} | {row['selection']['distinct']:.3f} |")
    if any(r["sigma"] == 2 for r in rows):
        control = next(r for r in rows if r["sigma"] == 2)
        lines += ["", "Paired changes against sigma 2 / cutoff 8:", "",
            "| Sigma | MAPE change | RMSE change | Relative RMSE change | Relative RMSE delta 95% CI | Improved seeds (MAPE / RMSE / relative RMSE) |",
            "|---:|---:|---:|---:|---|---|"]
        for row in rows:
            p = base.paired(row, control)
            lo, hi = p[PRIMARY]["ci95"]
            lines.append(f"| {row['sigma']:g} | {p[METRICS[0]]['percent']:+.3f}% | {p[METRICS[1]]['percent']:+.3f}% | {p[PRIMARY]['percent']:+.3f}% | [{lo:+.6f}, {hi:+.6f}] | " + " / ".join(str(p[k]["improvedSeeds"]) for k in METRICS) + " |")
    lines += ["", "Four-sigma cutoff versus the saved fixed-two cutoff at the same angular sigma:", "",
        "| Sigma | MAPE change | RMSE change | Relative RMSE change | Frame-time change |",
        "|---:|---:|---:|---:|---:|"]
    for row in rows:
        p = base.paired(row, fixed[row["sigma"]])
        ms = statistics.median(t["median"] for t in row["timingProcesses"])
        old_ms = statistics.median(t["median"] for t in fixed[row["sigma"]]["timingProcesses"])
        lines.append(f"| {row['sigma']:g} | {p[METRICS[0]]['percent']:+.3f}% | {p[METRICS[1]]['percent']:+.3f}% | {p[PRIMARY]['percent']:+.3f}% | {100*(ms/old_ms-1):+.2f}% |")
    if data.get("confirmation"):
        confirmation = data["confirmation"]
        lines += ["", "Sigma 3 versus 4 confirmation: eight additional paired seeds, combined with the original eight (16 total). The main sweep table above retains its common eight-seed cohort.", "",
            "| Angular sigma | MAPE (16 seeds) | RMSE (16 seeds) | Relative RMSE (16 seeds) |",
            "|---:|---:|---:|---:|"]
        for s in (3., 4.):
            m = confirmation["meanMetrics"][str(s)]
            lines.append(f"| {s:g} | {m[METRICS[0]]:.9f} | {m[METRICS[1]]:.9f} | {m[PRIMARY]:.9f} |")
        lines += ["", "Paired sigma 4 versus sigma 3 over all 16 seeds:", "",
            "| Metric | Change | Paired delta 95% CI | Improved seeds |",
            "|---|---:|---|---:|"]
        for key, label in zip(METRICS, ("MAPE", "RMSE", "Relative RMSE")):
            p = confirmation["paired4Vs3"][key]
            lines.append(f"| {label} | {p['percent']:+.3f}% | [{p['ci95'][0]:+.6f}, {p['ci95'][1]:+.6f}] | {p['improvedSeeds']}/16 |")
        extra = data["confirmationRecords"]
        p = base.paired(extra["4.0"], extra["3.0"])[PRIMARY]
        lines += ["", f"Additional eight seeds alone, relative RMSE: {p['percent']:+.3f}%; paired delta 95% CI [{p['ci95'][0]:+.6f}, {p['ci95'][1]:+.6f}]; {p['improvedSeeds']}/8 seeds improve."]
    lines += ["", "Frame time is the median of three fresh-process medians, each with 24 warmup frames and 16 renderFrame()+device.wait samples. Diagnostics, profiling and readbacks are off during timing. Selection diagnostics and HDR captures are outside the timed intervals. Extra sigma-2/cutoff-8 timing controls monitor drift within this sweep. Fixed-two timings are from the saved earlier campaign and are not interleaved with this run.",
        "", "Each sigma must pass GPU selected-ID comparison against independent exhaustive enumeration of the same guarded cutoff candidate set, including kernel arithmetic and upper-bound safety. Native captures check unique, valid, nonself IDs and five-row eligibility. Sigma-1 and sigma-2 HDR images are checked bitwise against all 16 earlier four-sigma control captures.",
        "", "Paired 95% confidence intervals are pointwise exploratory Student-t intervals over eight seeds (16 in the separately labelled confirmation), not simultaneous bounds. This is a fixed-workload comparison, not an equal-time PT benchmark. Raw metrics, per-seed values, exact settings, selected IDs, runtime, shaders, logs, timing samples and code copies are retained."]
    if data["status"] == "complete":
        lines += ["", "All six GPU oracles passed; both eight-seed controls reproduced their archived HDR images bitwise; shared renderer files remained unchanged.", "", "Timing controls (sigma 2, cutoff 8):"]
        for c in data["driftControls"]:
            lines.append(f"- {c['label']}: {c['median']:.3f} ms")
        lines += ["", f"[Plots](<{(out/'results.png').as_posix()}>) · [Raw results](<{(out/'results.json').as_posix()}>)"]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(out):
    data = read_json(out / "results.json")
    manifest = read_json(out / "manifest.json")
    assert sha(out / "reference-4096spp.exr") == manifest["referenceSha256"]
    assert sha(out / "runtime/plugins/PathTracer.dll") == manifest["pluginSha256"]
    assert sha(out / "runtime/shaders/ReSTIRPathTracing/LFSSAT.slang") == manifest["shaderSha256"]
    assert sha(out / "runtime/shaders/ReSTIRPathTracing/LFNeighbors.slang") == manifest["neighborsSha256"]
    scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"), read_json(out / "metric-schema.json"))
    for sigma in SIGMAS:
        if sigma not in data["oracles"]:
            base.oracle(out, sigma, cutoff_scale=4.)
            data["oracles"].append(sigma)
            save(out, data)
        row = next((r for r in data["records"] if r["sigma"] == sigma), None)
        if row is None:
            row = base.capture(out, sigma, scorer, control_prior=PRIOR)
            row["cutoff"] = 4*sigma
            data["records"].append(row)
            save(out, data)
        while len(row["timingProcesses"]) < 3:
            i = len(row["timingProcesses"])
            row["timingProcesses"].append(base.timing(out, sigma, f"timing-{sigma:g}-{i}"))
            save(out, data)
        row["medianMs"] = statistics.median(t["median"] for t in row["timingProcesses"])
        save(out, data)
        print("FOUR-SIGMA COMPLETE", sigma, "cutoff", 4*sigma, "frameMs", row["medianMs"], flush=True)
        if sigma in (2., 4., 8.):
            label = f"drift-after-{sigma:g}"
            if not any(c["label"] == label for c in data["driftControls"]):
                data["driftControls"].append(dict(label=label, sigma=2., cutoff=8., **base.timing(out, 2., label)))
                save(out, data)
                print("TIMING CONTROL", label, data["driftControls"][-1]["median"], flush=True)
    fixed = {r["sigma"]:r for r in read_json(out / "fixed-two-results.json")["records"]}
    control = next(r for r in data["records"] if r["sigma"] == 2)
    data["comparisons"] = []
    for row in data["records"]:
        earlier = [r for r in data["records"] if r["sigma"] < row["sigma"]]
        comparison = dict(sigma=row["sigma"], vsSigma2=base.paired(row, control),
            vsFixedTwo=base.paired(row, fixed[row["sigma"]]))
        if earlier:
            best = min(earlier, key=lambda r:r["meanMetrics"][PRIMARY])
            comparison.update(previousBestSigma=best["sigma"], vsPreviousBest=base.paired(row, best))
        data["comparisons"].append(comparison)
    manifest["sharedUnchanged"] = all(sha(Path(p)) == h for p,h in manifest["sharedHashes"].items())
    assert manifest["sharedUnchanged"]
    assert sha(FIXED / "results.json") == manifest["fixedResultsSha256"]
    data["status"] = manifest["status"] = "complete"
    manifest["finishedUtc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "manifest.json", manifest)
    save(out, data)
    print("ACCEPTED FOUR-SIGMA SWEEP", out, flush=True)


def confirm(out):
    """Confirm the observed sigma-4 versus sigma-3 regression independently."""
    data = read_json(out / "results.json")
    assert set(data["oracles"]) == set(SIGMAS)
    scorer = PrimaryScorer(read_rgb(out / "reference-4096spp.exr"), read_json(out / "metric-schema.json"))
    data["status"] = "confirming"
    extra = data.setdefault("confirmationRecords", {})
    save(out, data)
    for sigma in (3., 4.):
        if str(sigma) not in extra:
            extra[str(sigma)] = base.capture(out, sigma, scorer, extra=True, control_prior=PRIOR)
            save(out, data)
    original = {r["sigma"]:r for r in data["records"]}
    combined = {s:dict(perSeed=original[s]["perSeed"]+extra[str(s)]["perSeed"]) for s in (3.,4.)}
    data["confirmation"] = dict(paired4Vs3=base.paired(combined[4.],combined[3.]),
        additionalPaired4Vs3=base.paired(extra["4.0"], extra["3.0"]),
        additionalSeeds=base.EXTRA_SEEDS,
        meanMetrics={str(s):{k:statistics.mean(r[k] for r in combined[s]["perSeed"]) for k in METRICS} for s in (3.,4.)})
    manifest = read_json(out / "manifest.json")
    assert all(sha(Path(p)) == h for p,h in manifest["sharedHashes"].items())
    data["status"] = "complete"
    manifest["confirmedUtc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "manifest.json", manifest)
    save(out, data)
    print("16-SEED CONFIRMATION", data["confirmation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--stage", choices=("all", "prepare", "run", "report", "confirm"), default="all")
    args = parser.parse_args()
    out = args.run or OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        if args.stage in ("all", "prepare") and not (out / "manifest.json").exists():
            prepare(out)
        if args.stage in ("all", "run"):
            run(out)
        if args.stage == "report":
            report(out, read_json(out / "results.json"))
        if args.stage == "confirm":
            confirm(out)
    except BaseException:
        if out.exists():
            (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise

"""Audit and report the exact-selection SSAT optimization experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment_ssat_coverage_optimizations import PREVIOUS
from gris_1_tree_equal_time import read_rgb
from run_ssat_spatial_sigma_sweep import read_json, write_json, sha

LABELS={"control":"Control", "pools":"Fixed band pools", "ownership":"Precomputed ownership",
        "unique":"Skip duplicate scan", "combined":"Combined"}


def label(name):
    return LABELS[name.split("-",1)[1]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    out=p.parse_args().run
    manifest=read_json(out/"manifest.json")
    assert manifest["status"]=="complete"
    assert manifest["isolatedRuntimeRestored"] and manifest["sharedSourcesUnchanged"]
    assert all(sha(Path(path))==digest for path,digest in manifest["sharedHashes"].items())
    data=read_json(out/"results.json")
    records=data["records"]
    device=read_json(out/"fixed9-control/device.json")
    assert {r["name"] for r in records}=={v["name"] for v in manifest["variants"]}
    assert {r["name"] for r in data["oracles"] if r["passed"]}=={r["name"] for r in records}
    for stem in ("LFSSAT","LFNeighbors"):
        assert (out/f"runtime/shaders/ReSTIRPathTracing/{stem}.slang").read_bytes()==(PREVIOUS/f"runtime/shaders/ReSTIRPathTracing/{stem}.slang").read_bytes()
    camera=read_json(PREVIOUS/"fixed9/configuration.json")["camera"]
    for cfg_file in out.glob("*/configuration.json"):
        cfg=read_json(cfg_file)
        assert cfg["camera"]==camera and cfg["dimensions"]==[1440,2560]
    for row in records:
        assert len(row["timingProcesses"])==3
        assert all(len(t["samples"])==16 and np.all(np.isfinite(t["samples"])) for t in row["timingProcesses"])
        assert row["medianMs"]==statistics.median(t["median"] for t in row["timingProcesses"])
        assert all(row["validation"][k] for k in ("orderedSelectedIDsBitwiseEqual","hdrPixelsBitwiseEqual","guidanceBitwiseEqual"))
        assert len(row["validation"]["seeds"])==8
        assert sha(out/f"LFSSAT-{row['name']}.slang")==sha(PREVIOUS/f"LFSSAT-{row['mode']}.slang")
        props=read_json(out/row["name"]/"profile-effective-properties.json")["lightFieldOptions"]
        assert props["neighborDiagnosticSamples"]==0 and not props["measureReuseSuccess"] and props["profileReuseStages"]
        baseline_samples=read_json(PREVIOUS/row["mode"]/"samples.json")
        samples=read_json(out/row["name"]/"samples.json")
        for index,(a,b) in enumerate(zip(samples,baseline_samples)):
            assert a["seed"]==b["seed"]
            assert {k:v for k,v in a["metadata"].items() if k not in ("path","guidancePath")} == {k:v for k,v in b["metadata"].items() if k not in ("path","guidancePath")}
            assert (out/row["name"]/a["binary"]).read_bytes()==(PREVIOUS/row["mode"]/b["binary"]).read_bytes()
            filename=f"sample-{index:02d}.PathTracer.color.0.exr"
            rgb=read_rgb(out/row["name"]/filename)
            reference_rgb=read_rgb(PREVIOUS/row["mode"]/filename)
            assert rgb.dtype==reference_rgb.dtype and np.array_equal(rgb.view(np.uint8),reference_rgb.view(np.uint8)), f"HDR RGB bits differ: {row['name']} seed {index}"
    recommendations={}
    lines=["# Wider SSAT kernels and moving windows: exact-selection optimizations", "",
        "Three implementation changes were tested independently against the saved fixed-nine-row and moving-five-row selectors. Successful independent changes were then combined. Query locations, gather radius, kernel arithmetic, eligibility, race seeds and selected neighbours remain unchanged for each respective selector.", "",
        f"[Timing plot](<{(out/'optimization-timings.png').as_posix()}>) · [Complete results](<{(out/'results.json').as_posix()}>)", "",
        "## Results", "",
        "Whole-frame time is the median of three fresh-process medians, each measured over 16 frames after 24 warmups. Preselection is a separate three-frame GPU mean with stage profiling enabled and all neighbour capture/reuse diagnostic counters disabled. It is not substituted for the unprofiled whole-frame measurement.", ""]
    for mode,title in (("fixed9","Fixed nine-row coverage"),("moving5","Moving five-row windows")):
        rows=[r for r in records if r["mode"]==mode]
        control=next(r for r in rows if not r["changes"])
        best=min(rows,key=lambda r:r["medianMs"])
        recommendations[mode]=dict(name=best["name"],changes=best["changes"],frameMs=best["medianMs"],
            reductionPercent=100*(1-best["medianMs"]/control["medianMs"]))
        lines += [f"### {title}", "",
            "| Variant | Frame ms | Change vs control | Preselection GPU ms | Process medians, ms |",
            "|---|---:|---:|---:|---|"]
        for row in rows:
            medians=", ".join(f"{t['median']:.3f}" for t in row["timingProcesses"])
            delta=100*(row["medianMs"]/control["medianMs"]-1)
            lines.append(f"| {label(row['name'])} | {row['medianMs']:.3f} | {delta:+.2f}% | {row['stageProfile']['preselectionGpuMs']:.3f} | {medians} |")
        lines += ["", f"Fastest measured variant: **{label(best['name'])}**, {recommendations[mode]['reductionPercent']:.2f}% lower frame time than this run's control.", ""]
    lines += ["## What changed", "",
        "1. **Fixed band pools (moving mode):** store pools by upper/middle/lower band, assign the original round seeds to those pools once, and map completed pools back to their original rounds. Per-row eligibility is then independent of each target's randomized window order. The specialization applies to three rounds; other round counts retain the prior path.", "",
        "2. **Precomputed ownership:** before enumerating rows, build seven packed maps. Each map stores the earliest valid family owning each of five pixel columns, with three bits per column; all three physical subpixels in a column share its owner. Reuse those maps on each row instead of repeatedly intersecting a candidate interval with every earlier query footprint. Row-dependent angular intervals are still evaluated normally. Candidate enumeration order and first-visit ownership are preserved. This is scoped to the existing horizontal-shear PrunedRace path.", "",
        "3. **Unique insertion:** add a selection-heap insertion method without the redundant retained-ID duplicate scan, used only by the already-deduplicated PrunedRace traversal. The generic insertion path and exhaustive reference retain duplicate checks. Heap comparisons and ID tie breaking are unchanged.", "",
        "Independent changes qualify for combination when their median frame time improves by more than 1% and all three process medians are below all three control medians. This is a practical screening rule, not a statistical significance claim. Combined changes are measured and validated again; combining improvements is not assumed to be additive.", "",
        "| Mode | Changes qualifying for combination |", "|---|---|"]
    for mode,changes in manifest["successfulIndependentChanges"].items():
        lines.append(f"| {mode} | {', '.join(LABELS[c] for c in changes) or 'None'} |")
    prior=read_json(PREVIOUS/"results.json")
    selection=read_json(PREVIOUS/"selection-analysis.json")
    lines += ["", "## Selection and image validation", "",
        f"All {len(records)} variants, including rerun controls and any combinations, passed the exhaustive-enumeration GPU comparison. The fixture tests 1/3/8 rounds, 1/6/16 slots, native/small/1×1 dimensions, both view orders, multiple shears and spatial sigmas, weight-bound safety and ordered selected-ID equality.", "",
        "For every variant, all eight native HDR images were compared pixel for pixel with the respective saved selector. All sampled neighbour-ID buffers and target-guidance buffers also match bit for bit. Each native capture contains 8,186 sampled targets × 3 rounds × 6 slots; across eight seeds that is 1,178,784 ordered slots per variant. This is a sampled ID audit, complemented by full-resolution HDR equality and exhaustive enumeration at the GPU fixture's test targets.", "",
        "No new quality estimate is needed because the HDR pixels are identical. The preserved previous eight-seed means are:", "",
        "| Selector | MAPE | RMSE | Relative RMSE | Distinct neighbours over three rounds |",
        "|---|---:|---:|---:|---:|"]
    for mode in ("fixed9","moving5"):
        r=next(r for r in prior["records"] if r["name"]==mode)
        m=r["meanMetrics"]
        lines.append(f"| {mode} | {m['mape_subpixel']:.6f} | {m['rmse_subpixel']:.6f} | {m['relrmse_subpixel']:.6f} | {selection[mode]['meanDistinctPerFrame']:.3f} |")
    lines += ["", "## Scope and reproduction", "",
        f"GPU: {device['adapter']}; API: {device['api']}.", "",
        "Cornell at 1440×2560, DirectInterlaced, one initial tree, six neighbours per round and three rounds. Temporal reuse, repurposing and compatibility guiding are off. The scene, camera, calibration and quality/timing seeds are fixed. Fresh controls were rerun in this campaign; timing comparisons use these controls rather than historical timings.", "",
        "The first timing process follows the eight image/ID captures; instrumented profiling occurs afterward with neighbour diagnostics explicitly disabled. The second timing pass uses reversed variant order and the third an interleaved order. All timing runs use the same warmup and measured seeds. No concurrent Mogwai or FalcorTest process is allowed at launch.", "",
        "Only the isolated runtime was modified, then restored. Shared renderer sources and selector defaults remain unchanged. Results establish performance only for this scene, configuration and GPU; they do not establish an equal-time quality comparison against other rendering methods.", "",
        f"Run directory: `{out}`.", "",
        "- `manifest.json`, `results.json`, `verification.json`: state, measured results and validation summary.",
        "- `LFNeighbors-*.slang`, `LFSSAT-*.slang`: the exact tested variants.",
        "- `oracle-*.log`: GPU correctness tests.",
        "- Variant folders: eight HDR images, selected-ID/guidance buffers, properties, clean timings and stage profiles.",
        "- `timing-1-*`, `timing-2-*`: independent clean timing repetitions.",
        "- `tools/`: frozen runners and analysis scripts.", ""]
    (out/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for col,mode in enumerate(("fixed9","moving5")):
        rows=[r for r in records if r["mode"]==mode]
        names=[label(r["name"]).replace(" ","\n") for r in rows]
        colors=["#64748b" if not r["changes"] else "#059669" if len(r["changes"])>1 else "#2563eb" for r in rows]
        axes[0,col].bar(range(len(rows)),[r["medianMs"] for r in rows],color=colors)
        for i,row in enumerate(rows):
            axes[0,col].scatter([i]*3,[t["median"] for t in row["timingProcesses"]],s=18,c="black",zorder=3)
        axes[1,col].bar(range(len(rows)),[r["stageProfile"]["preselectionGpuMs"] for r in rows],color=colors)
        for axis in axes[:,col]:
            axis.set(xticks=range(len(rows)),xticklabels=names)
            axis.grid(axis="y",alpha=.2)
            axis.set_axisbelow(True)
        axes[0,col].set(title="Fixed nine rows" if mode=="fixed9" else "Moving five-row windows",ylabel="Whole frame, ms")
        axes[1,col].set(ylabel="Preselection GPU, ms")
    fig.suptitle("Exact-selection SSAT optimizations\nTop: clean timing, three process medians · Bottom: separate instrumented stage mean",fontsize=13)
    fig.savefig(out/"optimization-timings.png",dpi=180)
    plt.close(fig)
    write_json(out/"verification.json",dict(accepted=True,variantCount=len(records),allGPUOraclesPassed=True,
        eightSeedHDRAndSampledIDsExact=True,kernelsUnchanged=True,cleanTimingProcessesPerVariant=3,
        diagnosticsDisabledDuringTimingsAndProfiles=True,sharedSourcesUnchanged=True,isolatedRuntimeRestored=True,
        recommendations=recommendations,sourceHashes={v["name"]:sha(out/f"LFNeighbors-{v['name']}.slang") for v in manifest["variants"]}))
    print("VERIFIED",out,flush=True)


if __name__=="__main__":
    main()

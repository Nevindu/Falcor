"""Verify and summarize the fixed-weight coverage / moving-window campaign."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_neighbor_distribution import geometry
from compare_neighbor_selections import INVALID, read_json, write_json
from experiment_ssat_coverage import NAMES, PREVIOUS
from run_ssat_spatial_sigma_sweep import METRICS, ROOT, sha

LABELS = {"original":"Original", "fixed5":"W9 / 5 rows", "fixed7":"W9 / 7 rows",
          "fixed9":"W9 / 9 rows", "moving5":"W9 / moving 5"}


def window_order(target, seed):
    mask = np.uint64(0xffffffff)
    h = target.astype(np.uint64) ^ np.uint64((seed * 0x9e3779b9) & 0xffffffff) ^ np.uint64(0x524f5753)
    h ^= h >> 16
    h = (h * np.uint64(0x7feb352d)) & mask
    h ^= h >> 15
    h = (h * np.uint64(0x846ca68b)) & mask
    h ^= h >> 16
    permutation = h % 6
    a = permutation // 2
    b = (a + 1 + (permutation & 1)) % 3
    return np.stack([a,b,3-a-b],axis=-1).astype(np.int32),permutation.astype(np.int32)


def selected_summary(folder, seeds, optics, row_limit=None):
    samples = read_json(folder / "samples.json")
    assert [r["seed"] for r in samples] == seeds
    meta = samples[0]["metadata"]
    count, stride = meta["sampleCount"],meta["sampleStride"]
    assert (count,stride,meta["rounds"],meta["slots"],meta["targetCount"]) == (8186,1351,3,6,11059200)
    target = np.arange(count,dtype=np.uint32)*stride
    arrays = []
    guidance = None
    permutations = np.zeros(6,np.int64)
    window_counts = np.zeros((3,3),np.int64)
    hashes = {}
    for row in samples:
        path = folder/row["binary"]
        assert all(row["metadata"][k]==meta[k] for k in ("sampleCount","sampleStride","rounds","slots","targetCount"))
        ids = np.fromfile(path,dtype="<u4").reshape(3,count,6)
        g = np.fromfile(str(path)+".guidance.f32",dtype="<f4").reshape(count,3)
        if guidance is None:
            guidance = g
        else:
            assert np.array_equal(g,guidance)
        valid = ids != INVALID
        assert np.all(ids[valid]<11059200) and not np.any(valid & (ids==target[None,:,None]))
        for slot in range(1,6):
            assert not np.any(valid[...,slot] & np.any(ids[...,:slot]==ids[...,slot,None],axis=-1))
        dy = (np.where(valid,ids,0)//4320).astype(np.int32)-(target//4320)[None,:,None].astype(np.int32)
        if folder.name == "moving5":
            order,permutation = window_order(target,row["seed"])
            assert np.all(np.sort(order,axis=-1)==np.array([0,1,2]))
            for r in range(3):
                centers = 2*(order[:,r]-1)
                assert np.all(np.abs(dy[r]-centers[:,None])[valid[r]]<=2)
                window_counts[r] += np.bincount(order[:,r],minlength=3)
            permutations += np.bincount(permutation,minlength=6)
        else:
            limit = row_limit if row_limit is not None else (2 if folder.name == "original" else (int(folder.name[-1])-1)//2)
            assert np.all(np.abs(dy[valid])<=limit)
        arrays.append(ids)
        hashes[path.name] = sha(path)
    ids = np.stack(arrays)
    g = geometry(ids,target[None,None,:,None],guidance[None,None,:,None,:],1440,optics)
    valid = g["valid"]
    unique_frame = np.sort(ids.transpose(0,2,1,3).reshape(8,count,18),axis=-1)
    first = np.concatenate([np.ones((8,count,1),bool),np.diff(unique_frame,axis=-1)!=0],axis=-1)
    unique_counts = ((unique_frame != INVALID)&first).sum(axis=-1)
    target_unique = np.sort(ids.transpose(2,0,1,3).reshape(count,-1),axis=-1)
    first = np.concatenate([np.ones((count,1),bool),np.diff(target_unique,axis=-1)!=0],axis=-1)
    target_unique_counts = ((target_unique != INVALID)&first).sum(axis=-1)
    summary = dict(validFraction=float(valid.mean()),meanDistinctPerFrame=float(unique_counts.mean()),
        meanDistinctAcrossSeeds=float(target_unique_counts.mean()),
        meanNeighborsPerRound=float(valid.sum(axis=-1).mean()),
        outerFraction=float(np.mean(np.abs(g["dy"])[valid]>2)),
        medianViewSeparation=float(np.median(np.abs(g["du"])[valid])),
        byRound=[dict(meanNeighbors=float(valid[:,r].sum(axis=-1).mean()),
                      outerFraction=float(np.mean(np.abs(g["dy"][:,r])[valid[:,r]]>2))) for r in range(3)],
        byHit={},selectedHashes=hashes,verticalHistogram=np.histogram(g["dy"][valid],np.arange(-4.5,5.5))[0].tolist())
    for label,hit in (("hit",True),("miss",False)):
        m = (guidance[:,1]==0) if hit else (guidance[:,1]!=0)
        subset = valid & m[None,None,:,None]
        summary["byHit"][label] = dict(meanDistinctPerFrame=float(unique_counts[:,m].mean()),
            outerFraction=float(np.mean(np.abs(g["dy"])[subset]>2)),
            medianEPI=float(np.median(g["epi"][subset])))
    if folder.name == "moving5":
        summary.update(permutationCounts=permutations.tolist(),windowCountsByRound=window_counts.tolist())
    return summary,guidance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    args = p.parse_args()
    out = args.run
    manifest = read_json(out/"manifest.json")
    if manifest["status"] != "accepted":
        raise RuntimeError("Campaign is incomplete")
    results = read_json(out/"results.json")
    assert len(results["oracles"]) == 5 and all(r["passed"] for r in results["oracles"])
    assert len(results["records"]) == 5
    optics = read_json(out/"calibration.json")["optics"]
    camera = read_json(out/"original/configuration.json")["camera"]
    for path in out.glob("*/configuration.json"):
        cfg = read_json(path)
        assert cfg["camera"] == camera and cfg["dimensions"] == [1440,2560]
    guidance = None
    selection = {}
    for name in NAMES:
        record = next(r for r in results["records"] if r["name"]==name)
        assert len(record["timingProcesses"])==3
        cfg = read_json(out/name/"configuration.json")
        assert cfg["camera"]==camera and cfg["dimensions"]==[1440,2560]
        s,g = selected_summary(out/name,results["seeds"],optics)
        if guidance is None:
            guidance = g
        else:
            assert np.array_equal(g,guidance)
        selection[name]=s
    write_json(out/"selection-analysis.json",selection)
    shared_kernel = {sha(out/f"LFSSAT-{name}.slang") for name in NAMES if name!="original"}
    assert len(shared_kernel)==1
    original = next(r for r in results["records"] if r["name"]=="original")
    narrow = next(r for r in results["records"] if r["name"]=="fixed5")
    moving = next(r for r in results["records"] if r["name"]=="moving5")
    wide = next(r for r in results["records"] if r["name"]=="fixed9")
    assert manifest["isolatedRuntimeRestored"] and manifest["sharedSourcesUnchanged"]
    assert all(sha(Path(p))==digest for p,digest in manifest["sharedHashes"].items())
    assert original["historicalHDRAndSelectedIDsBitwiseEqual"] and wide["historicalHDRAndSelectedIDsBitwiseEqual"]
    for stem in ("LFSSAT","LFNeighbors"):
        assert (out/f"runtime/shaders/ReSTIRPathTracing/{stem}.slang").read_bytes() == (out/f"{stem}-original.slang").read_bytes()
    lines = ["# Fixed-weight SSAT coverage: experiments 1 and 2", "",
        "Cornell 1440 × 2560, one tree, six neighbours per round, three rounds, eight paired seeds. SSAT/PrunedRace uses gather radius 1, spatial sigma 3 and angular sigma 0.5. Temporal reuse, repurposing and compatibility guiding are off. The same frozen 4096-SPP reference and physical-subpixel metrics are used throughout.", "",
        f"[Plots](<{(out/'coverage-results.png').as_posix()}>) · [Per-seed results](<{(out/'results.json').as_posix()}>) · [Native selection statistics](<{(out/'selection-analysis.json').as_posix()}>)", "",
        "## Findings", "",
        "Broader contiguous support improves MAPE when candidate weights are held fixed. Seven rows capture essentially all of the nine-row relative-RMSE gain at lower cost; nine rows improve MAPE further. Both fixed wider windows slightly worsen ordinary RMSE.", "",
        f"Moving five-row windows achieve almost the same MAPE as full nine-row support, reduce RMSE by {-moving['paired']['fixed9']['rmse_subpixel']['percent']:.2f}% and relative RMSE by {-moving['paired']['fixed9']['relrmse_subpixel']['percent']:.2f}%, but take {100*(moving['medianMs']/wide['medianMs']-1):.2f}% longer. Restricting each round to five rows did not make this implementation cheaper: it still enumerates the nine-row union and adds per-round eligibility work.", "",
        f"Moving windows select {selection['moving5']['meanDistinctPerFrame']:.2f} distinct neighbours across three rounds, versus {selection['fixed9']['meanDistinctPerFrame']:.2f} with fixed nine rows and {selection['fixed5']['meanDistinctPerFrame']:.2f} with fixed five. They achieve this with fewer selected slots outside ±2 rows ({selection['moving5']['outerFraction']:.1%} versus {selection['fixed9']['outerFraction']:.1%} for fixed nine). The support schedule therefore deserves separate investigation from simply adding more distant candidates.", "",
        "Retain seven rows as a useful cost/quality comparison and moving windows as a quality target for a cheaper implementation. The next implementation experiment should reduce enumeration/eligibility cost, then compare at matched time. These results do not justify changing the default selector.", "",
        "## Controlled changes", "",
        "**Experiment 1:** all W9 variants use the exact same nine-row weight kernel, with vertical kernel centers at -3, 0, 3 and radius-one gathers. Only eligibility changes: offsets [-2,2], [-3,3], or [-4,4]. Every candidate common to two variants retains the same weight and keyed race numerator. The original five-row kernel is retained as a separate control.", "",
        "**Experiment 2:** use the same W9 kernel, with five contiguous eligible rows per round: [-4,0], [-2,2], [0,4]. A separate target/seed hash chooses one of six permutations of these windows. It reads no reservoirs, radiance, shift outcomes, or race results, and does not advance the transport RNG. Panel boundaries clip eligibility. Enumeration visits the nine-row union once, but generates race keys only for eligible rounds. The windows overlap; this does not prohibit neighbour repetition across rounds.", "",
        "## Image error, cost and diversity", "",
        "| Variant | MAPE | RMSE | relRMSE | Frame ms | Distinct IDs / frame | Selected slots outside ±2 rows | Valid slots |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in results["records"]:
        name=row["name"]; m=row["meanMetrics"]; s=selection[name]
        lines.append(f"| {LABELS[name]} | {m['mape_subpixel']:.6f} | {m['rmse_subpixel']:.6f} | {m['relrmse_subpixel']:.6f} | {row['medianMs']:.2f} | {s['meanDistinctPerFrame']:.3f} | {s['outerFraction']:.2%} | {s['validFraction']:.3%} |")
    lines += ["", "## Paired effects with the weight function held fixed", "",
        "Percent changes below use W9 / 5 rows as the control. Negative error changes mean improvement. Wins count seeds with lower error; there are eight seeds, not millions of independent observations.", "",
        "| Variant | ΔMAPE | ΔRMSE | ΔrelRMSE | Wins MAPE/RMSE/relRMSE | Δframe time |",
        "|---|---:|---:|---:|---|---:|"]
    for row in results["records"]:
        if row["name"] in ("original","fixed5"):
            continue
        paired=row["paired"]["fixed5"]
        deltas=[paired[k]["percent"] for k in METRICS]
        wins="/".join(str(paired[k]["improvedSeeds"]) for k in METRICS)
        dt=100*(row["medianMs"]/narrow["medianMs"]-1)
        lines.append(f"| {LABELS[row['name']]} | {deltas[0]:+.2f}% | {deltas[1]:+.2f}% | {deltas[2]:+.2f}% | {wins} | {dt:+.2f}% |")
    lines += ["", "Paired mean ± standard error in the raw metric units:", "",
        "| Comparison | ΔMAPE | ΔRMSE | ΔrelRMSE |", "|---|---:|---:|---:|"]
    for row,control in ((wide,"fixed5"),(moving,"fixed5"),(moving,"fixed9"),(narrow,"original")):
        p=row["paired"][control]
        cells=[f"{p[k]['mean']:+.6f} ± {p[k]['standardError']:.6f}" for k in METRICS]
        lines.append(f"| {LABELS[row['name']]} − {LABELS[control]} | " + " | ".join(cells) + " |")
    lines += ["", "The W9 / 5 rows versus Original comparison isolates the earlier vertical-weight change on the same row support. The 5→7→9 W9 comparisons isolate added candidate support under a fixed weight function. Moving 5 versus W9 / 5 measures changing the support schedule; Moving 5 versus W9 / 9 measures restricting each round while retaining the same union across three rounds.", "",
        "## Timing and validity", "",
        "Each variant has three fresh-process timing measurements. Each process warms up for 24 frames and measures 16 renderFrame()+device.wait intervals. The table uses the median of the three process medians. Profiling, diagnostic capture, image capture and statistics readback are disabled/outside timed intervals. The first timing pass follows quality capture; subsequent passes use reverse and mixed orders.", "",
        "| Variant | Process medians (ms) |", "|---|---|"]
    for row in results["records"]:
        lines.append(f"| {LABELS[row['name']]} | " + ", ".join(f"{x['median']:.3f}" for x in row['timingProcesses']) + " |")
    if (out/"stage-profiles.json").exists():
        profile = read_json(out/"stage-profiles.json")
        assert len(profile["records"]) == 2 and profile["isolatedRuntimeRestored"]
        lines += ["", "A separate instrumented run locates the moving-window cost. These three-frame mean GPU stage times are diagnostic and are not substituted for the unprofiled headline timings:", "",
            "| Variant | Neighbour preselection GPU ms |", "|---|---:|"]
        for row in profile["records"]:
            lines.append(f"| {LABELS[row['name']]} | {row['preselectionGpuMs']:.3f} |")
        lines += ["", "The additional cost is concentrated in neighbour preselection. This locates the stage to optimize; it does not identify a specific hardware cause such as register pressure or branch divergence."]
    lines += ["", "All five variants passed the native exhaustive-enumeration GPU oracle, including bounds and ordered selected-ID equality across native/small/1×1 dimensions, both view orders, multiple shears, spatial sigmas, slot counts and round counts. Native capture analysis independently checks each moving-window interval, bounds, self-neighbours and within-round uniqueness. Every three-window order is a permutation.", "",
        "Original and W9 / 9 reproduce all eight historical HDR images and selected-ID captures bit for bit. Native target guidance and camera parameters agree across the campaign. All four W9 LFSSAT kernel files have the same SHA-256. Source/deployed files in the shared checkout were not edited; the isolated runtime was restored.", "",
        "This is one scene/camera/calibration and eight seeds. Fixed-workload errors and repeated timings do not by themselves establish equal-time performance. No matched-time PT or other-scene experiment is included.", "",
        "## Artifacts", "", f"Run directory: `{out}`.", "",
        "- `results.json`: per-seed errors, paired changes and all timing samples.",
        "- `selection-analysis.json`: native neighbour statistics, permutation counts, hit/miss strata and hashes.",
        "- `coverage-results.png`: error, runtime, diversity and row-usage plots.",
        "- Variant folders: eight HDR images, raw selected IDs, guidance, effective properties and logs.",
        "- `LFSSAT-*.slang`, `LFNeighbors-*.slang`, `oracle-*.log`, `tools/`: frozen variants, validation logs and runners."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    colors=["#64748b","#d97706","#7c3aed","#059669","#2563eb"]
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for i,row in enumerate(results["records"]):
        for axis,metric in zip(axes[0],("mape_subpixel","relrmse_subpixel")):
            errors=np.array([s[metric] for s in row["perSeed"]])
            axis.errorbar(row["medianMs"],errors.mean(),yerr=errors.std(ddof=1)/np.sqrt(8),fmt="o",color=colors[i],capsize=3,label=LABELS[row["name"]])
        axes[1,0].bar(i,selection[row["name"]]["meanDistinctPerFrame"],color=colors[i])
        hist=np.array(selection[row["name"]]["verticalHistogram"])
        axes[1,1].plot(np.arange(-4,5),hist/hist.sum()*100,marker=".",color=colors[i],label=LABELS[row["name"]])
    for axis,label in zip(axes[0],("MAPE","Relative RMSE")):
        axis.set(xlabel="Frame time (ms)",ylabel=label,title=f"{label} vs runtime (lower is better)")
        axis.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    axes[1,0].set(xticks=range(5),xticklabels=[LABELS[n].replace(" / ","\n") for n in NAMES],ylabel="Mean distinct source IDs",title="Neighbour diversity across three rounds")
    axes[1,1].set(xlabel="Vertical offset from target (pixels)",ylabel="% of valid selected slots",title="Where the selected neighbours come from",xticks=range(-4,5))
    axes[1,1].grid(alpha=.2)
    fig.suptitle("Fixed-weight coverage and moving windows\nCornell 1440 × 2560 · six neighbours × three rounds\nError bars: one standard error across eight paired seeds", fontsize=13)
    fig.savefig(out/"coverage-results.png",dpi=180)
    plt.close(fig)
    write_json(out/"verification.json",dict(accepted=True,allNativeSelectionsValid=True,kernelIdenticalAcrossW9=True,
        guidanceAndCameraIdentical=True,allFiveOraclesPassed=True,historicalControlsBitwiseIdentical=True))
    print("VERIFIED",out,flush=True)


if __name__ == "__main__":
    main()

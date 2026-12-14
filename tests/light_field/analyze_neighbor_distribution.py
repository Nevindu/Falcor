"""Analyze captured neighbour support, EPI alignment and diversity without rendering.

Requires the native guidance sidecar from writeLightFieldNeighborSelections().
The saved source-ID captures remain the authority for actual selections.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_neighbor_selections import INVALID, read_json, view_coordinate, write_json


def describe(x):
    x = np.asarray(x, dtype=np.float64)
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                p90=float(np.percentile(x, 90)), p99=float(np.percentile(x, 99)))


def geometry(ids, target, guidance, width, optics):
    valid = ids != INVALID
    safe = np.where(valid, ids, 0)
    dx = (safe % (3 * width)).astype(np.float32) / 3 - (target % (3 * width)).astype(np.float32) / 3
    dy = (safe // (3 * width)).astype(np.float32) - (target // (3 * width)).astype(np.float32)
    du = view_coordinate(safe, width, optics) - guidance[..., 2]
    residual = dx - guidance[..., 0] * du
    epi = np.hypot(residual, dy)
    r2 = (epi / 8) ** 2 + (du / 4) ** 2
    return dict(valid=valid, dx=dx, dy=dy, du=du, residual=residual, epi=epi, r2=r2)


def ssat_support(ids, target, guidance, width, height, optics):
    """Reconstruct baseline seven-family radius-one support with FP32 arithmetic.

    Uses full spatial-window enumeration, not the optimized inverse ranges.
    Positive angular factors are an approximate FP32 test, not GPU subnormal proof.
    """
    safe = np.where(ids == INVALID, 0, ids)
    tx = (target % (3 * width)).astype(np.float32) / 3
    ty = (target // (3 * width)).astype(np.float32)
    px = (safe % (3 * width)) // 3
    py = safe // (3 * width)
    u = view_coordinate(safe, width, optics)
    supported = np.zeros(ids.shape, bool)
    window = np.zeros(ids.shape, bool)
    for k in range(-3, 4):
        cx = np.float32(tx + guidance[..., 0] * np.float32(k))
        cu = np.float32(guidance[..., 2] + np.float32(k))
        raw = (-cu if optics["reverseViews"] else cu) + np.float32(optics["viewCount"] / 2)
        active = (raw >= 0) & (raw < optics["viewCount"]) & (cx >= -3) & (cx <= width + 3)
        spatial = active & (np.abs(px.astype(np.int32) - np.floor(cx).astype(np.int32)) <= 2) & (np.abs(py.astype(np.int32) - ty) <= 2)
        angular = np.exp(-((u - cu) / np.float32(.5)) ** 2)
        window |= spatial
        supported |= spatial & (angular > 0)
    return window, supported


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--compare-old", type=Path)
    p.add_argument("--pruned-capture", type=Path, help="Use an isolated quality worker's native PrunedRace capture")
    p.add_argument("--variant", action="append", default=[], help="Additional NAME=quality-worker-folder")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    root = args.capture
    cfg = read_json(root / "source-settings.json")
    width, height = cfg["dimensions"]
    optics = read_json(root / "calibration.json")["optics"]
    target = np.fromfile(root / "target-ids.u32", dtype="<u4")
    n = len(target)
    pool = np.fromfile(root / "indexed_ranked/seed-00.u32.pool.u32", dtype="<u4").reshape(n, 26)
    folders = {"indexed_ranked":root / "indexed_ranked", "pruned_race":args.pruned_capture or root / "pruned_race"}
    for item in args.variant:
        name, path = item.split("=", 1)
        folders[name] = Path(path)
    guidance = np.fromfile(folders["pruned_race"] / "seed-00.u32.guidance.f32", dtype="<f4").reshape(n, 3)
    if not np.all(np.isfinite(guidance)):
        raise AssertionError("Nonfinite guidance")
    view_error = np.abs(guidance[:, 2] - view_coordinate(target, width, optics))
    if np.max(view_error) > .001:
        raise AssertionError(f"Reconstructed view differs: {view_error.max()}")
    arrays = {}
    hashes = {}
    for method, folder in folders.items():
        rows = read_json(folder / "samples.json")
        if [r["seed"] for r in rows] != cfg["seeds"]:
            raise AssertionError("Seed schedule differs")
        selected = []
        for row in rows:
            path = folder / row["binary"]
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            ids = np.fromfile(path, dtype="<u4").reshape(3, n, 6)
            valid = ids != INVALID
            if np.any(ids[valid] >= 3 * width * height) or np.any(valid & (ids == target[None,:,None])):
                raise AssertionError("Invalid or self source ID")
            g = np.fromfile(str(path) + ".guidance.f32", dtype="<f4").reshape(n, 3)
            if not np.array_equal(g, guidance):
                raise AssertionError("Native guidance differs across methods/seeds")
            if method == "indexed_ranked":
                if not np.array_equal(np.fromfile(str(path) + ".pool.u32", dtype="<u4").reshape(n, 26), pool):
                    raise AssertionError("Cached pool changed")
            if args.compare_old and method in ("indexed_ranked", "pruned_race") and path.read_bytes() != (args.compare_old / method / path.name).read_bytes():
                raise AssertionError("Diagnostic extension changed selected IDs")
            selected.append(ids)
        arrays[method] = np.stack(selected)
    result = dict(capture=str(root), selectedIDHashes=hashes, sampledTargets=n,
        maxReconstructedViewError=float(view_error.max()), nativeGuidanceIdentical=True,
        savedSelectionsBitwiseIdentical=True if args.compare_old else None,
        shearPixelsPerView=describe(np.abs(guidance[:, 0])), methods={})
    gg = {}
    target_features = {}
    target4 = target[None, None, :, None]
    guide4 = guidance[None, None, :, None, :]
    for name, ids in arrays.items():
        g = geometry(ids, target4, guide4, width, optics)
        gg[name] = g
        v = g["valid"]
        member = np.zeros(ids.shape, bool)
        rank_counts = []
        for rank in range(25):
            match = v & (ids == pool[None, None, :, rank, None]) & (pool[None, None, :, 25, None] > rank)
            member |= match
            rank_counts.append(int(match.sum()))
        windows, supported = ssat_support(ids, target4, guide4, width, height, optics)
        distinct = np.sort(ids.transpose(2, 0, 1, 3).reshape(n, -1), axis=1)
        unique = (distinct != INVALID) & np.concatenate((np.ones((n, 1), bool), np.diff(distinct, axis=1) != 0), axis=1)
        per_frame = np.sort(ids.transpose(0, 2, 1, 3).reshape(-1, n, 18), axis=-1)
        frame_unique = (per_frame != INVALID) & np.concatenate((np.ones((*per_frame.shape[:-1], 1), bool), np.diff(per_frame, axis=-1) != 0), axis=-1)
        target_features[name] = dict(outsidePool=np.sum(v & ~member,axis=(0,1,3))/np.maximum(v.sum(axis=(0,1,3)),1),
            outsideStencil=np.sum(v & ~windows,axis=(0,1,3))/np.maximum(v.sum(axis=(0,1,3)),1),
            uniqueThree=frame_unique.sum(axis=-1).mean(axis=0))
        by_shear = []
        for low, high in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 10000)]:
            mask = v & ((np.abs(guide4[..., 0]) >= low) & (np.abs(guide4[..., 0]) < high))
            if not mask.any():
                continue
            by_shear.append(dict(low=low, high=high, selections=int(mask.sum()),
                meanAbsView=float(np.abs(g["du"])[mask].mean()),
                medianEPI=float(np.median(g["epi"][mask])),
                outsideIndexedEllipsoid=float(np.mean(g["r2"][mask] > 1.00001)),
                insideIndexedPool=float(member[mask].mean())))
        result["methods"][name] = dict(validSlots=int(v.sum()),
            absView=describe(np.abs(g["du"])[v]), screenDistance=describe(np.hypot(g["dx"], g["dy"])[v]),
            epiDistance=describe(g["epi"][v]), verticalDistance=describe(np.abs(g["dy"])[v]),
            outsideIndexedEllipsoid=float(np.mean(g["r2"][v] > 1.00001)),
            insideIndexedPool=float(member[v].mean()), outsideSSATWindows=float(np.mean(~windows[v])),
            outsideSSATSupport=float(np.mean(~supported[v])),
            verticalBeyond2=float(np.mean(np.abs(g["dy"])[v] > 2)),
            viewBeyond2=float(np.mean(np.abs(g["du"])[v] > 2)),
            sameChannel=float(np.mean((ids % 3 == target4 % 3)[v])),
            distinctAcross24Draws=describe(unique.sum(axis=1)),
            distinctAcrossThreeRounds=describe(frame_unique.sum(axis=-1)),
            byNominalHit={label:dict(selectedSlots=int(mask.sum()),
                medianEPI=float(np.median(g["epi"][mask])), p90EPI=float(np.percentile(g["epi"][mask],90)),
                outsideIndexedEllipsoid=float(np.mean(g["r2"][mask] > 1.00001)),
                insideIndexedPool=float(member[mask].mean()))
                for label, mask in (("hit",v & (guide4[...,1] == 0)),("miss",v & (guide4[...,1] != 0))) if mask.any()},
            indexedRankCounts=rank_counts, byShear=by_shear,
            absViewBins=np.histogram(np.abs(g["du"])[v], [0,.5,1,1.5,2,2.5,3,4,66])[0].tolist())
    pool_valid = np.arange(25)[None, :] < pool[:, 25, None]
    pool_ids = np.where(pool_valid, pool[:, :25], INVALID)
    _, pool_support = ssat_support(pool_ids, target[:, None], guidance[:, None, :], width, height, optics)
    result["indexedPoolCoverageBySSAT"] = dict(meanCount=float((pool_support & pool_valid).sum(axis=1).mean()),
        fraction=float(pool_support[pool_valid].mean()),
        byRank=[float(pool_support[:, i][pool_valid[:, i]].mean()) for i in range(25)])
    output = args.output or root
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "distribution-analysis.json", result)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    palette = ["#2563eb", "#d97706", "#a855f7", "#059669", "#dc2626", "#64748b"]
    for index, (name, g) in enumerate(gg.items()):
        valid = g["valid"]
        label = {"indexed_ranked":"Indexed / RankedPool", "pruned_race":"SSAT / PrunedRace"}.get(name,name.replace("_"," "))
        for axis, data, bins in [(ax[0,0],np.abs(g["du"])[valid],np.linspace(0,5,51)),
                                  (ax[0,1],g["epi"][valid],np.linspace(0,20,81)),
                                  (ax[1,0],g["dy"][valid],np.arange(-8.5,9,1))]:
            axis.hist(data, bins=bins, weights=np.full(data.shape, 100 / data.size), histtype="step", linewidth=1.8,
                      color=palette[index % len(palette)], label=label)
        ax[1,1].plot(np.arange(1,26), np.array(result["methods"][name]["indexedRankCounts"]) / valid.sum() * 100,
                      label=label, color=palette[index % len(palette)])
    for axis, title, xlabel in zip(ax.ravel(), ["Target-relative view distance", "Distance from target depth shear", "Vertical neighbour offsets", "Mass on the Indexed top-25 pool"],
                                    ["|Δview|", "sqrt((Δx − shear × Δview)² + Δy²), pixels", "Δy, pixels", "Indexed pool rank"]):
        axis.set(title=title, xlabel=xlabel, ylabel="% of all valid selected slots")
        axis.grid(alpha=.15)
    ax[0,0].legend(frameon=False)
    fig.suptitle(f"Where neighbour distributions differ — Cornell {width} × {height}\n{n:,} targets × eight seeds × three rounds × six slots", fontsize=15)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(output / "neighbor-distribution.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(12, 7), layout="constrained")
    tx = (target % (3 * width)) / 3
    ty = target // (3 * width)
    bins = (np.linspace(0,width,25),np.linspace(0,height,41))
    count = np.histogram2d(tx,ty,bins=bins)[0]
    features = [target_features["indexed_ranked"]["outsideStencil"]*100,
        target_features["pruned_race"]["outsidePool"]*100,
        target_features["indexed_ranked"]["uniqueThree"]-target_features["pruned_race"]["uniqueThree"]]
    titles = ["Indexed slots outside\nSSAT stencil (%)", "PrunedRace slots outside\nIndexed pool (%)", "Extra distinct IDs from\nIndexed per frame"]
    for axis, feature, title in zip(ax,features,titles):
        sums = np.histogram2d(tx,ty,bins=bins,weights=feature)[0]
        mean = np.divide(sums,count,out=np.full(sums.shape,np.nan),where=count>0)
        im = axis.imshow(mean.T,extent=(0,width,height,0),origin="upper",aspect="equal",cmap="magma")
        axis.set(xlabel="Panel x",ylabel="Panel y")
        axis.set_title(title,fontsize=10)
        fig.colorbar(im,ax=axis,shrink=.85,fraction=.045,pad=.03)
    fig.suptitle("Where the selection gap occurs on the panel\nSpatial bins summarize sampled targets; these are neighbour statistics, not image error.",fontsize=12)
    fig.savefig(output / "neighbor-gap-map.png",dpi=180)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Describe native EPI/PrunedRace selections and connect them to HDR errors.

Selected IDs are GPU captures. Geometry summaries use native target guidance
and the explicitly rounded forward calibration. EPI candidate reconstruction
is a CPU diagnostic, checked for inclusion of every captured selected ID.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_neighbor_selections import INVALID, view_coordinate, write_json
from analyze_neighbor_distribution import describe, ssat_support
from gris_1_tree_equal_time import read_rgb


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def raw_bin(ids, width, optics):
    x = (ids % (3 * width)).astype(np.float32)
    y = (ids // (3 * width)).astype(np.float32)
    b = np.float32(np.float32(3 * y) * np.float32(optics["tanTilt"]))
    n = np.float32(np.float32(x + b) - np.float32(optics["offset"]))
    q = np.float32(n / np.float32(optics["lineCount"]))
    return np.minimum(np.float32(np.float32(q - np.floor(q)) * optics["viewCount"]).astype(np.int32), optics["viewCount"] - 1)


def geometry(ids, target, guide, width, optics):
    v = ids != INVALID
    safe = np.where(v, ids, 0)
    sx = np.float32(np.float32(safe % (3 * width)) + .5) / np.float32(3)
    tx = np.float32(np.float32(target % (3 * width)) + .5) / np.float32(3)
    dx = sx - tx
    dy = np.float32(safe // (3 * width)) - np.float32(target // (3 * width))
    du = view_coordinate(safe, width, optics) - guide[..., 2]
    residual = sx - np.float32(tx + np.float32(guide[..., 0] * du))
    return dict(valid=v, dx=dx, dy=dy, du=du, residual=residual, epi=np.hypot(residual, dy))


def distinct(ids, axis=-1):
    ordered = np.sort(ids, axis=axis)
    assert axis == -1
    first = np.ones((*ordered.shape[:-1], 1), bool)
    return ((ordered != INVALID) & np.concatenate((first, ordered[..., 1:] != ordered[..., :-1]), axis=-1)).sum(axis=-1)


def reconstruct_epi(target, guide, width, height, optics):
    views = optics["viewCount"]
    # One offline layout scan, mirroring the immutable CPU-built row index.
    layout = np.arange(width * height * 3, dtype=np.uint32).reshape(height, width * 3)
    bins = raw_bin(layout, width, optics)
    stripes = [[np.flatnonzero(row == v).astype(np.uint32) for v in range(views)] for row in bins]
    candidates = np.full((len(target), 48), INVALID, dtype=np.uint32)
    bin_t = raw_bin(target, width, optics)
    own = views - 1 - bin_t if optics["reverseViews"] else bin_t
    for i, t in enumerate(target):
        queried = 0
        ids = []
        tx = np.float32(np.float32(t % (3 * width)) + .5) / np.float32(3)
        ty = int(t // (3 * width))
        for d in range(5):
            for side in range(1 if d == 0 else 2):
                v = int(own[i]) + (-d if side == 0 else d)
                if queried >= 8 or not 0 <= v < views:
                    continue
                queried += 1
                raw = views - 1 - v if optics["reverseViews"] else v
                cu = np.float32(raw + .5 - .5 * views)
                if optics["reverseViews"]:
                    cu = -cu
                predicted = np.float32(tx + np.float32(guide[i, 0] * np.float32(cu - guide[i, 2])))
                prediction = np.float32(np.float32(3) * predicted - np.float32(.5))
                for y in range(max(0, ty - 1), min(height - 1, ty + 1) + 1):
                    ss = stripes[y][raw]
                    lo = int(np.searchsorted(ss, prediction))
                    hits = [ss[lo]] if lo < len(ss) and ss[lo] == prediction else ([ss[lo - 1]] if lo else []) + ([ss[lo]] if lo < len(ss) else [])
                    ids.extend(int(y * 3 * width + s) for s in hits if y * 3 * width + s != t)
        assert len(set(ids)) == len(ids)
        candidates[i, :len(ids)] = ids
    g = geometry(candidates, target[:, None], guide[:, None, :], width, optics)
    logw = -.5 * g["epi"].astype(np.float64) ** 2
    logw[~g["valid"]] = -np.inf
    w = np.exp(logw - logw.max(axis=-1, keepdims=True))
    normalized = w / w.sum(axis=-1, keepdims=True)
    ess = 1 / (normalized ** 2).sum(axis=-1)
    return candidates, dict(candidateCount=describe(g["valid"].sum(axis=-1)),
                           effectiveWeightSupport=describe(ess), fractionEffectiveSupportBelowSix=float((ess < 6).mean()),
                           bestSixWeightMass=describe(np.sort(normalized, axis=-1)[:, -6:].sum(axis=-1))), ess


def reconstruct_ssat(target, guide, width, height, optics):
    """Offline FP32 kernel model; does not claim native exp/subnormal parity."""
    tx = np.float32(target % (3 * width)) / np.float32(3)
    ty = np.int32(target // (3 * width))
    cx = np.float32(tx[:, None] + np.float32(guide[:, 0, None] * np.arange(-3, 4, dtype=np.float32)))
    cu = np.float32(guide[:, 2, None] + np.arange(-3, 4, dtype=np.float32))
    raw = (-cu if optics["reverseViews"] else cu) + np.float32(optics["viewCount"] / 2)
    active = (raw >= 0) & (raw < optics["viewCount"]) & (cx >= -3) & (cx <= width + 3)
    bx = np.floor(cx).astype(np.int32)
    ss = 3 * (bx[:, :, None, None] - 2) + np.arange(15, dtype=np.int32)[None, None, None, :]
    yy = ty[:, None, None, None] + np.arange(-2, 3, dtype=np.int32)[None, None, :, None]
    ok = active[:, :, None, None] & (ss >= 0) & (ss < 3 * width) & (yy >= 0) & (yy < height)
    ids = np.where(ok, yy * (3 * width) + ss, INVALID).astype(np.uint32).reshape(len(target), -1)
    ids.sort(axis=-1)
    duplicate = np.concatenate((np.zeros((len(target), 1), bool), ids[:, 1:] == ids[:, :-1]), axis=-1)
    ids[duplicate | (ids == target[:, None])] = INVALID
    safe = np.where(ids == INVALID, 0, ids)
    qx = np.float32(safe % (3 * width)) / np.float32(3)
    qy = np.float32(safe // (3 * width))
    qu = view_coordinate(safe, width, optics)
    px = np.int32(safe % (3 * width) // 3)
    total = np.zeros(ids.shape, dtype=np.float32)
    pruned = np.zeros(ids.shape, dtype=bool)
    for i in range(7):
        inside = active[:, i, None] & (np.abs(px - bx[:, i, None]) <= 2) & (np.abs(qy - ty[:, None]) <= 2) & (ids != INVALID)
        angular = np.float32((qu - cu[:, i, None]) / np.float32(.5))
        wa = np.exp(np.float32(-angular * angular))
        wx = np.zeros(ids.shape, dtype=np.float32)
        wy = np.zeros(ids.shape, dtype=np.float32)
        for d in range(-1, 2):
            x = np.float32(np.float32(qx - np.float32(cx[:, i, None] + np.float32(d))) / np.float32(3))
            y = np.float32(np.float32(qy - np.float32(ty[:, None] + d)) / np.float32(3))
            wx += np.where(np.abs(px - bx[:, i, None] - d) <= 1, np.exp(np.float32(-x * x)), np.float32(0))
            wy += np.where(np.abs(qy - ty[:, None] - d) <= 1, np.exp(np.float32(-y * y)), np.float32(0))
        total += np.where(inside, np.float32(np.float32(wx * wy) * wa), np.float32(0))
        # Model the actual guarded pruned intervals, including both periods.
        lo = np.maximum(0, 3 * (bx[:, i] - 2)); hi = np.minimum(3 * width - 1, 3 * (bx[:, i] + 2) + 2)
        b = np.float32(np.float32(3 * qy) * np.float32(optics["tanTilt"]) - np.float32(optics["offset"]))
        pitch = np.float32(optics["lineCount"])
        phase = np.float32(.5) + np.float32((-1 if optics["reverseViews"] else 1) * cu[:, i, None] / np.float32(optics["viewCount"]))
        supp_lo = np.clip(np.float32(phase - np.float32(6 / optics["viewCount"])), 0, 1)
        supp_hi = np.clip(np.float32(phase + np.float32(6 / optics["viewCount"])), 0, 1)
        first = np.floor(np.float32(np.float32(np.float32(lo[:, None]) + b) / pitch) - np.float32(.001)).astype(np.int32)
        last = np.floor(np.float32(np.float32(np.float32(hi[:, None]) + b) / pitch) + np.float32(.001)).astype(np.int32)
        for part in range(2):
            a = np.maximum(lo[:, None], np.ceil(np.float32(np.float32(pitch * np.float32(np.float32(first + part) + supp_lo)) - b - np.float32(.03125))))
            z = np.minimum(hi[:, None], np.floor(np.float32(np.float32(pitch * np.float32(np.float32(first + part) + supp_hi)) - b + np.float32(.03125))))
            pruned |= inside & (first + part <= last) & (safe % (3 * width) >= a) & (safe % (3 * width) <= z)
    positive = total > 0
    w = total.astype(np.float64)
    normalized = w / np.maximum(w.sum(axis=-1, keepdims=True), np.finfo(np.float64).tiny)
    ess = 1 / np.maximum((normalized ** 2).sum(axis=-1), np.finfo(np.float64).tiny)
    ids[~positive] = INVALID
    return ids, dict(model="Offline FP32 kernel and inverse-range reconstruction; native exp/subnormal boundary not independently instrumented",
        prunedEnumerationCount=describe(pruned.sum(axis=-1)), positiveWeightCount=describe(positive.sum(axis=-1)),
        effectiveWeightSupport=describe(ess), bestSixWeightMass=describe(np.sort(normalized, axis=-1)[:, -6:].sum(axis=-1)))


def stats_metric(error, denom, mask):
    a = error[:, mask]
    r = a / denom[None, mask]
    metrics = dict(RMSE=np.sqrt((a * a).mean(axis=1)), relRMSE=np.sqrt((r * r).mean(axis=1)), MAPE=np.abs(r).mean(axis=1))
    return {k: dict(mean=float(v.mean()), standardError=float(v.std(ddof=1) / np.sqrt(len(v))), perSeed=v.tolist()) for k, v in metrics.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    args = p.parse_args()
    root = args.capture
    report = read(root / "report.json")
    assert report["status"] == "complete" and report["provenanceUnchanged"]
    base = Path(report["baseline"])
    names = ["EPI", "SSAT-PrunedRace"]
    rows = {n: read(root / f"{n}-capture0/samples.json") for n in names}
    first = rows[names[0]][0]["metadata"]
    count, stride = first["sampleCount"], first["sampleStride"]
    target = np.arange(count, dtype=np.uint32) * stride
    assert stride % 3 != 0
    target.tofile(root / "target-ids.u32")
    width, height = read(base / "results.json")["dimensions"]
    optics = read(base / "calibration.json")["optics"]
    guide = np.fromfile(root / "SSAT-PrunedRace-capture0/seed-00.u32.guidance.f32", dtype="<f4").reshape(count, 3)
    max_view_error = float(np.max(np.abs(guide[:, 2] - view_coordinate(target, width, optics))))
    assert max_view_error < .001
    arrays, gg, unique, errs = {}, {}, {}, {}
    result = dict(sampledTargets=count, targetStride=stride, seeds=len(rows[names[0]]), rounds=3, slots=6,
                  maxReconstructedViewError=max_view_error, methods={}, stages={}, limitations=[
                  "Neighbor and geometry statistics describe a systematic physical-target sample, not every target.",
                  "Neighbor-geometry/error associations do not by themselves prove a causal variance mechanism.",
                  "Finite-reference error is not removed; shared reference uncertainty is excluded from seed standard errors."])
    for name in names:
        data = []
        for row in rows[name]:
            meta = row["metadata"]
            assert all(meta[k] == first[k] for k in ("sampleCount", "sampleStride", "targetCount", "rounds", "slots"))
            path = root / f"{name}-capture0" / row["binary"]
            a = np.fromfile(path, dtype="<u4").reshape(3, count, 6)
            v = a != INVALID
            assert not np.any(v & (a == target[None, :, None])) and np.all(a[v] < first["targetCount"])
            assert np.array_equal(distinct(a), v.sum(axis=-1))
            if name == "SSAT-PrunedRace":
                assert np.array_equal(guide, np.fromfile(str(path) + ".guidance.f32", dtype="<f4").reshape(count, 3))
            data.append(a)
        ids = arrays[name] = np.stack(data)
        g = gg[name] = geometry(ids, target[None, None, :, None], guide[None, None, :, None, :], width, optics)
        v = g["valid"]
        u = unique[name] = distinct(ids.transpose(0, 2, 1, 3).reshape(len(data), count, 18))
        windows, supported = ssat_support(ids, target[None, None, :, None], guide[None, None, :, None, :], width, height, optics)
        total = {k: sum(row["statistics"][k] for row in rows[name]) for k in
                 ("reuseForwardShifts", "reuseReverseShifts", "reuseForwardPositive", "reuseReversePositive")}
        result["methods"][name] = dict(validFraction=float(v.mean()), neighborsPerRound=float(v.sum(axis=-1).mean()),
            epiDistance=describe(g["epi"][v]), absView=describe(np.abs(g["du"])[v]),
            screenDistance=describe(np.hypot(g["dx"], g["dy"])[v]),
            distinctThreeRounds=describe(u), distinctAcrossEightSeeds=describe(distinct(ids.transpose(2, 0, 1, 3).reshape(count, -1))),
            sameChannelFraction=float((ids % 3 == target[None, None, :, None] % 3)[v].mean()),
            outsideSSATWindows=float((~windows[v]).mean()), outsideSSATNumericalSupport=float((~supported[v]).mean()),
            verticalOffsetFractions={str(y):float((g["dy"][v] == y).mean()) for y in range(-2, 3)},
            shifts=total, forwardPositiveFraction=total["reuseForwardPositive"] / total["reuseForwardShifts"],
            reversePositiveFraction=total["reuseReversePositive"] / total["reuseReverseShifts"],
            byNominalRay={key:dict(targets=int(mask.sum()), meanDistinctThreeRounds=float(u[:, mask].mean()),
                                  epiDistance=describe(g["epi"][:, :, mask, :][v[:, :, mask, :]]))
                          for key, mask in [("hit", guide[:, 1] == 0), ("miss", guide[:, 1] != 0)] if mask.any()})
        profiles = [r for r in report["runs"] if r["method"] == name and r["mode"] == "profile"]
        result["stages"][name] = dict(wallProcessMedians=[r["medianWallMs"] for r in profiles],
            gpuMs={stage:float(np.mean([sum(v for k, v in r["gpuMs"].items() if k.endswith('/' + stage + '/gpu_time')) for r in profiles]))
                   for stage in ("LF weighted neighbor preselection", "LF neighbor selection", "LF path shifts", "LF reservoir gather", "LF spatial angular reuse", "tracePass")})
    overlap = ((arrays[names[0]][..., :, None] == arrays[names[1]][..., None, :]) &
               (arrays[names[0]][..., :, None] != INVALID)).any(axis=-1).sum(axis=-1)
    result["betweenMethods"] = dict(commonNeighborsPerRound=describe(overlap), zeroOverlapFraction=float((overlap == 0).mean()),
                                    identicalSetsFraction=float((overlap == 6).mean()))
    candidates, pool_summary, ess = reconstruct_epi(target, guide, width, height, optics)
    # Exact selected IDs are authoritative; a CPU inversion disagreement fails.
    membership = np.zeros(arrays["EPI"].shape, bool)
    for c in range(candidates.shape[-1]):
        membership |= arrays["EPI"] == candidates[None, None, :, c, None]
    assert np.all(membership | (arrays["EPI"] == INVALID)), "CPU candidate reconstruction omitted native selection"
    result["epiCandidatePool"] = dict(**pool_summary, allNativeSelectedIDsIncluded=True)
    ssat_candidates, ssat_pool = reconstruct_ssat(target, guide, width, height, optics)
    membership = np.zeros(arrays["SSAT-PrunedRace"].shape, bool)
    for c in range(ssat_candidates.shape[-1]):
        membership |= arrays["SSAT-PrunedRace"] == ssat_candidates[None, None, :, c, None]
    assert np.all(membership | (arrays["SSAT-PrunedRace"] == INVALID))
    result["ssatCandidatePool"] = dict(**ssat_pool, allNativeSelectedIDsIncluded=True)
    reference = read_rgb(base / "reference-4096spp.exr").reshape(-1).astype(np.float64)
    eps = read(base / "results.json")["metricSchema"]["mape_floor"]
    ref = reference[target]
    for name in names:
        errs[name] = np.stack([read_rgb(base / f"{name}-run1/sample-{i:02d}.PathTracer.color.0.exr").reshape(-1)[target].astype(np.float64) - ref for i in range(len(rows[name]))])
    groups = {"all":np.ones(count, bool), "nominalHit":guide[:, 1] == 0, "nominalMiss":guide[:, 1] != 0,
              "EPIeffectiveSupportBelow6":ess < 6, "EPIeffectiveSupportAtLeast6":ess >= 6,
              "EPIdistinctThreeBelow9":unique["EPI"].mean(axis=0) < 9, "EPIdistinctThreeAtLeast9":unique["EPI"].mean(axis=0) >= 9}
    result["sampledTargetErrors"] = {label:dict(targets=int(mask.sum()), meanReference=float(ref[mask].mean()),
        methods={name:stats_metric(errs[name], ref + eps, mask) for name in names}) for label, mask in groups.items() if mask.any()}
    # Full-image brightness stratification: disjoint subsets and contribution
    # to the total relative MSE/absolute percentage-error difference.
    thresholds = np.quantile(reference, [.25, .5, .75])
    strata = np.digitize(reference, thresholds)
    whole = {name:{str(s):[] for s in range(4)} for name in names}
    for name in names:
        for i in range(len(rows[name])):
            delta = read_rgb(base / f"{name}-run1/sample-{i:02d}.PathTracer.color.0.exr").reshape(-1).astype(np.float64) - reference
            relative = delta / (reference + eps)
            for s in range(4):
                mask = strata == s
                whole[name][str(s)].append(dict(mse=float(np.mean(delta[mask] ** 2)), relmse=float(np.mean(relative[mask] ** 2)), mape=float(np.mean(np.abs(relative[mask])))))
    result["fullImageBrightness"] = dict(referenceQuartiles=thresholds.tolist(), groups={str(s):dict(targets=int((strata == s).sum()),
        methods={name:{k:float(np.mean([row[k] for row in whole[name][str(s)]])) for k in ("mse", "relmse", "mape")} for name in names}) for s in range(4)})
    write_json(root / "analysis.json", result)

    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for name, color in zip(names, ["#2563eb", "#d97706"]):
        g = gg[name]; v = g["valid"]
        for axis, x, bins in [(ax[0, 0], g["epi"][v], np.linspace(0, 12, 97)),
                             (ax[0, 1], np.abs(g["du"])[v], np.linspace(0, 5, 51)),
                             (ax[1, 0], unique[name].ravel(), np.arange(5.5, 19, 1)),
                             (ax[1, 1], g["dy"][v], np.arange(-2.5, 3, 1))]:
            axis.hist(x, bins=bins, weights=np.full(x.shape, 100 / x.size), histtype="step", lw=1.8, color=color, label=name)
    for axis, title, xlabel in zip(ax.ravel(), ["Distance from target EPI", "Angular separation", "Distinct sources over three rounds", "Vertical support"],
                                 ["sqrt((Δx − shear × Δview)² + Δy²), pixels", "|Δview|", "Unique source IDs among 18 slots", "Δy, pixels"]):
        axis.set(title=title, xlabel=xlabel, ylabel="% of observations")
        axis.grid(alpha=.15)
    ax[0, 0].legend(frameon=False)
    tail = "; ".join(f'{name}: {100 * np.mean(gg[name]["epi"][gg[name]["valid"]] > 12):.1f}% > 12 px' for name in names)
    ax[0, 0].text(.98, .82, "Zoomed range; tails omitted\n" + tail, transform=ax[0, 0].transAxes, ha="right", va="top", fontsize=8)
    fig.suptitle(f"EPI versus PrunedRace: actual selected neighbors\nCornell, native Go, {count:,} targets × eight seeds × three rounds × six neighbors")
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(root / "selected-neighbors.png", dpi=170)
    plt.close(fig)
    print(json.dumps({k:result[k] for k in ("stages", "methods", "betweenMethods", "epiCandidatePool")}, indent=2))


if __name__ == "__main__":
    main()

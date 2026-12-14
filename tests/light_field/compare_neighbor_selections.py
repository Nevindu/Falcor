"""Capture and compare native selected source IDs: cached Indexed/RankedPool vs SSAT/PrunedRace."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEPLOY = ROOT / "build/windows-ninja-msvc/bin/Release"
WORKER = HERE / "render_neighbor_selection_diagnostic.py"
SETTINGS = Path(r"D:\Falcor9-Benchmarks\indexed_ranked_cached_1tree_equal_time\20260930T234936Z\source-settings.json")
DEFAULT_OUTPUT = Path(r"D:\Falcor9-Benchmarks\neighbor_selection_diagnostic")
SEEDS = tuple(100000 + 104729 * i for i in range(8))
METHODS = ("indexed_ranked", "pruned_race")
INVALID = np.uint32(0xffffffff)


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    hashes = {}
    for folder, prefix in (("Source/Modules/ReSTIRPathTracing", "ReSTIRPathTracing"),
                           ("Source/RenderPasses/PathTracer", "RenderPasses/PathTracer")):
        for source in (ROOT / folder).glob("*.slang"):
            deployed = DEPLOY / "shaders" / prefix / source.name
            if not deployed.is_file() or sha(source) != sha(deployed):
                raise RuntimeError(f"Stale deployed shader: {source}")
            hashes[str(source.relative_to(ROOT))] = sha(source)
    for path in (DEPLOY / "Mogwai.exe", DEPLOY / "plugins/PathTracer.dll", WORKER, Path(__file__)):
        hashes[str(path.relative_to(ROOT))] = sha(path)
    return hashes


def run_worker(root: Path, method: str, cfg: dict):
    folder = root / method
    folder.mkdir()
    write_json(folder / "settings.json", dict(cfg, method=method))
    env = {key: value for key, value in os.environ.items() if not key.startswith("LF_")}
    env.update(LF_NEIGHBOR_DIAGNOSTIC_OUTPUT=str(folder),
               LF_NEIGHBOR_DIAGNOSTIC_SETTINGS=str(folder / "settings.json"),
               PYTHONDONTWRITEBYTECODE="1")
    with (folder / "process.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([str(DEPLOY / "Mogwai.exe"), "--headless",
            "--device-type", "d3d12", "--script", str(root / WORKER.name)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    if result.returncode or not (folder / "completion.json").is_file() or \
            not read_json(folder / "completion.json")["complete"]:
        raise RuntimeError(f"{method} Mogwai failed; see {folder / 'process.log'}")
    rows = read_json(folder / "samples.json")
    if [row["seed"] for row in rows] != cfg["seeds"]:
        raise AssertionError("Seed schedule differs")
    lf = read_json(folder / "effective-properties.json")["lightFieldOptions"]
    required = dict(neighbors="JointSpatioAngular", rounds=3, spatialNeighbors=3,
                    angularNeighbors=3, neighborDiagnosticSamples=cfg["diagnosticSamples"],
                    repurposing=False, ssatCompatibility="None")
    required.update((dict(jointPoolBuilder="Indexed", jointNeighborSelection="RankedPool",
                          ssatSampler="Race", cacheJointNeighbors=True, spatialRadius=8.0,
                          angularRadius=4) if method == "indexed_ranked" else
                     dict(jointPoolBuilder="SSAT", jointNeighborSelection="Weighted",
                          ssatSampler="PrunedRace", ssatGatherRadius=1,
                          ssatSpatialSigma=3.0, ssatAngularSigma=0.5)))
    if any(lf.get(key) != value for key, value in required.items()):
        raise AssertionError(f"{method} effective LF options differ")
    for row in rows:
        stats = row["statistics"]
        if stats["freshPaths"] != stats["targets"] or stats["anchorShifts"] or stats["temporalDomains"]:
            raise AssertionError(f"{method} fresh/temporal statistics differ")
        meta = row["metadata"]
        if (meta["rounds"], meta["slots"], meta["targetCount"]) != (3, 6, 3 * np.prod(cfg["dimensions"])):
            raise AssertionError("Capture dimensions differ")
        if (folder / row["binary"]).stat().st_size != 4 * meta["rounds"] * meta["sampleCount"] * meta["slots"]:
            raise AssertionError("Capture byte count differs")
        if method == "indexed_ranked" and (folder / (row["binary"] + ".pool.u32")).stat().st_size != 4 * meta["sampleCount"] * 26:
            raise AssertionError("Cached pool capture byte count differs")
    return rows


def view_coordinate(ids, width, optics):
    physical_x = (ids % (3 * width)).astype(np.float32)
    y = (ids // (3 * width)).astype(np.float32)
    tilt = np.float32(optics["tanTilt"])
    offset = np.float32(optics["offset"])
    pitch = np.float32(optics["lineCount"])
    tilted_y = np.float32(np.float32(3 * y) * tilt)
    numerator = np.float32(np.float32(physical_x + tilted_y) - offset)
    raw = np.float32(numerator / pitch)
    phase = np.float32(raw - np.floor(raw))
    view = np.float32(np.float32(optics["viewCount"]) * phase - np.float32(optics["viewCount"] / 2))
    return -view if optics["reverseViews"] else view


def geometry_summary(ids, target_ids, width, optics):
    valid = ids != INVALID
    candidate = np.where(valid, ids, 0)
    target = np.broadcast_to(target_ids[None, :, None], ids.shape)
    dx = (candidate % (3 * width)).astype(np.float32) / 3 - (target % (3 * width)).astype(np.float32) / 3
    dy = (candidate // (3 * width)).astype(np.float32) - (target // (3 * width)).astype(np.float32)
    radius = np.hypot(dx, dy)[valid]
    delta_u = np.abs(view_coordinate(candidate, width, optics) - view_coordinate(target, width, optics))[valid]
    return dict(validFraction=float(valid.mean()), screenDistancePixels=dict(
        median=float(np.median(radius)), mean=float(radius.mean()), p90=float(np.percentile(radius, 90))),
        viewDistance=dict(median=float(np.median(delta_u)), mean=float(delta_u.mean()),
                          p90=float(np.percentile(delta_u, 90)), withinOne=float(np.mean(delta_u <= 1))))


def compare(root: Path, cfg: dict, rows: dict):
    first = rows[METHODS[0]][0]["metadata"]
    count, stride = first["sampleCount"], first["sampleStride"]
    target_ids = np.arange(count, dtype=np.uint32) * stride
    target_count = first["targetCount"]
    if len(target_ids) == 0 or target_ids[-1] >= target_count or stride % 3 == 0:
        raise AssertionError("Invalid or single-channel target sampling")
    target_ids.tofile(root / "target-ids.u32")
    captured = {}
    pool_duplicates = []
    selections_outside_pool = 0
    for method in METHODS:
        if read_json(root / method / "configuration.json")["camera"] != \
                read_json(root / METHODS[0] / "configuration.json")["camera"]:
            raise AssertionError("Camera differs between methods")
        method_rows = rows[method]
        if any({key: row["metadata"][key] for key in ("sampleCount", "sampleStride", "targetCount", "rounds", "slots")}
               != {key: first[key] for key in ("sampleCount", "sampleStride", "targetCount", "rounds", "slots")}
               for row in method_rows):
            raise AssertionError("Capture layouts differ")
        arrays = []
        for row in method_rows:
            ids = np.fromfile(root / method / row["binary"], dtype="<u4").reshape(3, count, 6)
            valid = ids != INVALID
            if np.any(ids[valid] >= target_count) or np.any(ids[valid] == np.broadcast_to(target_ids[None, :, None], ids.shape)[valid]):
                raise AssertionError(f"{method} invalid or self source")
            if method == "indexed_ranked":
                pool = np.fromfile(root / method / (row["binary"] + ".pool.u32"), dtype="<u4").reshape(count, 26)
                pool_count = pool[:, 25]
                if np.any(pool_count > 25):
                    raise AssertionError("Indexed cached pool count exceeds 25")
                pool_ids = pool[:, :25]
                pool_valid = np.arange(25)[None, :] < pool_count[:, None]
                pool_unique = pool_valid.copy()
                for slot in range(1, 25):
                    pool_unique[:, slot] &= ~np.any(pool_ids[:, slot:slot + 1] == pool_ids[:, :slot], axis=-1)
                pool_duplicates.extend((pool_valid.sum(axis=-1) > pool_unique.sum(axis=-1)).tolist())
                member = np.any(ids[..., :, None] == pool_ids[None, :, None, :], axis=-1)
                selections_outside_pool += int(np.sum(valid & ~member))
            arrays.append(ids)
        captured[method] = np.stack(arrays)
    a, b = (captured[name] for name in METHODS)
    def first_occurrence(ids):
        mask = ids != INVALID
        for slot in range(1, 6):
            mask[..., slot] &= ~np.any(ids[..., slot:slot + 1] == ids[..., :slot], axis=-1)
        return mask
    first_a, first_b = first_occurrence(a), first_occurrence(b)
    overlap = ((a[..., :, None] == b[..., None, :]) &
               first_a[..., :, None] & first_b[..., None, :]).sum(axis=(-2, -1))
    valid_a = (a != INVALID).sum(axis=-1)
    valid_b = (b != INVALID).sum(axis=-1)
    unique_a, unique_b = first_a.sum(axis=-1), first_b.sum(axis=-1)
    if np.any(overlap > np.minimum(unique_a, unique_b)):
        raise AssertionError("Impossible overlap count")
    optics = read_json(root / "calibration.json")["optics"]
    geometry = {name: geometry_summary(captured[name].reshape(-1, count, 6), target_ids,
                                       cfg["dimensions"][0], optics) for name in METHODS}
    def summarize(x, a_count, b_count):
        hist = np.bincount(x.ravel(), minlength=7)
        return dict(meanShared=float(x.mean()), medianShared=float(np.median(x)),
                    histogram={str(i): int(hist[i]) for i in range(7)},
                    zeroOverlapFraction=float(np.mean(x == 0)),
                    identicalSixFraction=float(np.mean((x == 6) & (a_count == 6) & (b_count == 6))))
    result = dict(scene=cfg["baseConfiguration"]["scene"], dimensions=cfg["dimensions"],
                  seeds=cfg["seeds"], targetCount=target_count, sampledTargets=count,
                  targetStride=stride, slots=6, rounds=3,
                  aggregate=summarize(overlap, valid_a, valid_b),
                  byRound=[summarize(overlap[:, round], valid_a[:, round], valid_b[:, round]) for round in range(3)],
                  bySeed=[dict(seed=seed, meanShared=float(overlap[index].mean()),
                               zeroOverlapFraction=float(np.mean(overlap[index] == 0)))
                          for index, seed in enumerate(cfg["seeds"])],
                  duplicates={METHODS[0]: dict(selectionsWithDuplicatesFraction=float(np.mean(valid_a > unique_a)),
                                               meanRepeatedSlots=float(np.mean(valid_a - unique_a)),
                                               meanUniqueNeighbors=float(np.mean(unique_a))),
                              METHODS[1]: dict(selectionsWithDuplicatesFraction=float(np.mean(valid_b > unique_b)),
                                               meanRepeatedSlots=float(np.mean(valid_b - unique_b)),
                                               meanUniqueNeighbors=float(np.mean(unique_b)))},
                  indexedPool=dict(targetsWithDuplicateIdsFraction=float(np.mean(pool_duplicates)),
                                   selectedSlotsOutsidePool=selections_outside_pool),
                  geometry=geometry,
                  caveat="Selected source IDs are compared on the same sampled targets and seeds. The view coordinate is reconstructed from calibration using FP32 arithmetic; it is descriptive, not used to validate eligibility.")
    write_json(root / "results.json", result)
    lines = ["# Selected-neighbor diagnostic: Indexed/RankedPool vs SSAT/PrunedRace", "",
        f"Cornell {cfg['dimensions'][0]}×{cfg['dimensions'][1]}, one fresh tree, three joint reuse rounds, six slots per round, {len(cfg['seeds'])} paired seeds.",
        f"{count:,} uniformly spaced target IDs (stride {stride}); RGB channels rotate across samples.", "",
        "| Round | Mean shared of six | Zero overlap | Identical six |", "|---:|---:|---:|---:|"]
    for i, item in enumerate(result["byRound"], 1):
        lines.append(f"| {i} | {item['meanShared']:.3f} | {item['zeroOverlapFraction']:.2%} | {item['identicalSixFraction']:.2%} |")
    lines += ["", "Overall overlap counts across all seed × round × target comparisons:", "",
        "| Shared IDs | Comparisons |", "|---:|---:|"]
    for shared, number in result["aggregate"]["histogram"].items():
        lines.append(f"| {shared} | {number:,} |")
    lines += ["", "| Method | Valid slots | Mean unique IDs | Selections with duplicate IDs | Median screen distance (pixels) | Median absolute view distance |", "|---|---:|---:|---:|---:|---:|"]
    for name in METHODS:
        item = geometry[name]
        lines.append(f"| {name} | {item['validFraction']:.2%} | {result['duplicates'][name]['meanUniqueNeighbors']:.3f} | {result['duplicates'][name]['selectionsWithDuplicatesFraction']:.2%} | {item['screenDistancePixels']['median']:.3f} | {item['viewDistance']['median']:.3f} |")
    lines += ["", f"Cached Indexed pools with duplicate IDs: {result['indexedPool']['targetsWithDuplicateIdsFraction']:.2%}; selected slots outside their cached pool: {selections_outside_pool}."]
    if result["duplicates"]["indexed_ranked"]["selectionsWithDuplicatesFraction"] > 0:
        lines += ["", "The cached Indexed pool contains unique IDs, but its six-slot draw sometimes repeats an ID. The repeated IDs arise during the subset draw, violating the intended without-replacement selection. Previous Indexed equal-time error results should be read with this behavior in mind; fixing the draw would require a new benchmark."]
    lines += ["", "The diagnostic captures the final source IDs before transport shifts; it does not alter reuse decisions. The Indexed pool is cached after warmup, but each seed and round draws a fresh six-ID subset. Raw round-major uint32 captures and the exact target IDs are retained with effective properties and logs."]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output_root.drive.upper() != "D:":
        raise ValueError("Neighbor diagnostic outputs must be stored on D:")
    source_settings = read_json(SETTINGS)
    base = copy.deepcopy(source_settings["baseConfiguration"])
    root = args.output_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(WORKER, root / WORKER.name)
    shutil.copy2(Path(__file__), root / Path(__file__).name)
    source_calibration = Path(base["options"]["lightFieldOptions"]["calibrationProfile"])
    shutil.copy2(source_calibration, root / "calibration.json")
    base["options"]["lightFieldOptions"]["calibrationProfile"] = str(root / "calibration.json")
    cfg = dict(baseConfiguration=base,
               dimensions=[65, 33] if args.smoke else [1440, 2560],
               seeds=list(SEEDS[:2] if args.smoke else SEEDS),
               diagnosticSamples=256 if args.smoke else 8192)
    write_json(root / "source-settings.json", cfg)
    hashes = provenance()
    write_json(root / "provenance.json", hashes)
    write_json(root / "manifest.json", dict(status="running", methods=METHODS,
        output=str(root), createdUtc=datetime.now(timezone.utc).isoformat()))
    try:
        rows = {method: run_worker(root, method, cfg) for method in METHODS}
        compare(root, cfg, rows)
        if provenance() != hashes:
            raise RuntimeError("Source or deployed renderer changed during diagnostic")
        status = "accepted"
    except BaseException as error:
        status = "partial"
        write_json(root / "failure.json", dict(error=repr(error)))
        raise
    finally:
        manifest = read_json(root / "manifest.json")
        manifest.update(status=status, finishedUtc=datetime.now(timezone.utc).isoformat())
        write_json(root / "manifest.json", manifest)
    print("ACCEPTED", root, flush=True)


if __name__ == "__main__":
    main()

"""Spatial attribution of saved 1/32-tree Cornell errors; no renderer execution."""
from pathlib import Path
import hashlib
import json

import numpy as np
import OpenEXR
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
ONE = ROOT / "build/lf-ssat-optimized-quality/20260928T213415Z/PrunedRace-3round"
MANY = ROOT / "build/lf-initial-tree-benchmark/20260929T025914Z"
OUT = MANY / "spatial-error"
OUT.mkdir(exist_ok=True)
manifest = json.loads((MANY / "manifest.json").read_text())
reference_path = Path(manifest["reference"])
assert hashlib.sha256(reference_path.read_bytes()).hexdigest() == manifest["referenceSHA256"]

def read(path):
    with OpenEXR.File(str(path)) as f:
        rgb = next(iter(f.channels().values())).pixels[..., :3].astype(np.float64)
    assert rgb.shape == (2560, 1440, 3) and np.isfinite(rgb).all()
    return rgb

ref = read(reference_path)
floor = manifest["protocol"]["mape_floor"]
denom = ref + floor
y, x = np.indices(ref.shape[:2])
# A padded reference-defined crop contains every reference sample above 2.
# Other labels are approximate spatial bands, not geometry/material masks.
crop2 = (x >= 380) & (x < 1060) & (y >= 370) & (y < 515)
crop = np.broadcast_to(crop2[..., None], ref.shape)
bright = ref > 2
assert np.all(~bright | crop)
channel_peak = np.quantile(ref, .9999, axis=(0, 1))
masks = {
    "whole": np.ones(ref.shape, dtype=bool),
    "light_crop": crop,
    "outside_light_crop": ~crop,
    "ceiling_outside_crop": np.broadcast_to(((y < 740) & ~crop2)[..., None], ref.shape),
    "upper_walls": np.broadcast_to(((y >= 740) & (y < 1120))[..., None], ref.shape),
    "boxes_lower_walls": np.broadcast_to(((y >= 1120) & (y < 2150))[..., None], ref.shape),
    "floor_lower_shadows": np.broadcast_to((y >= 2150)[..., None], ref.shape),
    "bright_reference": bright,
    "nonbright_reference": ~bright,
    "light_bright_core": crop & (ref >= .95 * channel_peak),
    "light_bright_transition": crop & bright & (ref < .95 * channel_peak),
    "light_dim_fringe": crop & ~bright,
}
partition = ["light_crop", "ceiling_outside_crop", "upper_walls", "boxes_lower_walls", "floor_lower_shadows"]
assert np.all(sum(masks[k].astype(np.uint8) for k in partition) == 1)
counts = {k: int(v.sum()) for k, v in masks.items()}
results = {}
heatmaps = {}
source_hashes = {}
for label, directory in [("1tree", ONE), ("32trees", MANY)]:
    sums = np.zeros_like(ref)
    per_region = {k: [] for k in masks}
    samples = json.loads((directory / "samples.json").read_text())
    assert [s["seed"] for s in samples] == manifest["seeds"]
    for index, seed in enumerate(manifest["seeds"]):
        path = next(directory.glob(f"sample-{index:02d}.*.exr"))
        source_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        diff = read(path) - ref
        sq = diff * diff
        relsq = sq / (denom * denom)
        relabs = np.abs(diff) / denom
        sums += sq
        for name, mask in masks.items():
            mse = float(np.mean(sq[mask]))
            rmse2 = float(np.mean(relsq[mask]))
            per_region[name].append(dict(seed=seed, mse=mse, rmse=np.sqrt(mse),
                relativeMSE=rmse2, relRMSE=np.sqrt(rmse2), mape=float(np.mean(relabs[mask]))))
    total_sse = np.mean([r["mse"] for r in per_region["whole"]]) * ref.size
    total_relsse = np.mean([r["relativeMSE"] for r in per_region["whole"]]) * ref.size
    total_relative_abs = np.mean([r["mape"] for r in per_region["whole"]]) * ref.size
    regions = {}
    for name, rows in per_region.items():
        mse = float(np.mean([r["mse"] for r in rows]))
        relmse = float(np.mean([r["relativeMSE"] for r in rows]))
        regions[name] = dict(targets=counts[name], targetFraction=counts[name] / ref.size,
            meanRMSE=float(np.mean([r["rmse"] for r in rows])),
            pooledRMSE=np.sqrt(mse), meanMSE=mse,
            meanMAPE=float(np.mean([r["mape"] for r in rows])),
            meanRelRMSE=float(np.mean([r["relRMSE"] for r in rows])),
            squaredErrorShare=mse * counts[name] / total_sse,
            relativeSquaredErrorShare=relmse * counts[name] / total_relsse,
            relativeAbsoluteErrorShare=float(np.mean([r["mape"] for r in rows])) * counts[name] / total_relative_abs,
            perSeed=rows)
    assert abs(sum(regions[k]["squaredErrorShare"] for k in partition) - 1) < 1e-10
    results[label] = regions
    # Square per physical subpixel BEFORE averaging channels for display.
    heatmaps[label] = np.mean(sums / len(manifest["seeds"]), axis=2)
    print(label, json.dumps({k: {n: regions[k][n] for n in ["meanRMSE", "squaredErrorShare"]} for k in ["whole", "light_crop", "outside_light_crop", "light_bright_core", "light_bright_transition", "light_dim_fringe"]}), flush=True)

saved_one = json.loads((ONE.parent / "metrics.json").read_text())
old = next(r for r in saved_one["results"] if r["sampler"] == "PrunedRace" and r["rounds"] == 3)
saved_many = json.loads((MANY / "results.json").read_text())
for label, saved in [("1tree", old), ("32trees", saved_many)]:
    for name, key in [("meanRMSE", "rmse_subpixel"), ("meanMAPE", "mape_subpixel"), ("meanRelRMSE", "relrmse_subpixel")]:
        assert abs(results[label]["whole"][name] - saved["metrics"][key]["mean"]) < 1e-8

payload = dict(reference=str(reference_path), referenceSHA256=manifest["referenceSHA256"],
    seeds=manifest["seeds"], sourceHashes=source_hashes, mapeFloor=floor,
    cropBoundsXYXY=[380,370,1060,515], channelPeak99_99=channel_peak.tolist(), partition=partition,
    measurement="Each RGB component is a physical subpixel. Errors are computed before any channel averaging. Squared-error shares use mean seed SSE; reported RMSE/MAPE/relRMSE are means of individual-frame metrics.",
    regionCaveat="Ceiling/walls/boxes/floor labels are approximate screen bands, not material/geometry segmentation. Bright/core/transition masks are reference-intensity classifications, not exact visibility tests.",
    results=results)
(OUT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
tone = (ref / (1 + ref)) ** (1 / 2.2)
extent = (0, 1440, 2560, 0)
fig, axes = plt.subplots(1, 3, figsize=(12, 8.2), layout="constrained")
axes[0].imshow(tone.reshape(640,4,360,4,3).mean(axis=(1,3)), extent=extent)
axes[0].add_patch(Rectangle((380,370),680,145,fill=False,edgecolor="#ff4500",linewidth=1.5))
for row in [740,1120,2150]: axes[0].axhline(row,color="#38bdf8",linewidth=.7)
axes[0].set_title("4,096-spp PT reference\nOrange: ceiling-light crop")
for ax, label in zip(axes[1:], ["1tree", "32trees"]):
    # Average MSE into display cells, then take the square root.
    down = np.sqrt(heatmaps[label].reshape(640,4,360,4).mean(axis=(1,3)))
    im = ax.imshow(np.maximum(down,.001), extent=extent, norm=LogNorm(vmin=.001,vmax=10), cmap="magma")
    ax.set_title(("1 tree" if label == "1tree" else "32 trees") + " | 3 reuse rounds\nLocal RMS error (8 frames)")
    ax.add_patch(Rectangle((380,370),680,145,fill=False,edgecolor="#38bdf8",linewidth=1))
for ax in axes:
    ax.set_xlabel("Panel x (pixels)")
    ax.set_ylabel("Panel y (pixels)")
fig.colorbar(im, ax=axes[1:], shrink=.7, label="Raw HDR RMS error; shared log scale")
fig.suptitle("Where does the absolute error remain?\nPrunedRace, repurposing OFF, temporal OFF", fontsize=14)
fig.savefig(OUT / "spatial-error.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(3, 1, figsize=(12, 7), layout="constrained")
axes[0].imshow(tone[370:515,380:1060], extent=(380,1060,515,370), aspect="auto")
axes[0].set_title("Ceiling-light crop | PT reference")
for ax, label in zip(axes[1:], ["1tree", "32trees"]):
    im = ax.imshow(np.maximum(np.sqrt(heatmaps[label][370:515,380:1060]),.001), extent=(380,1060,515,370),
        aspect="auto", norm=LogNorm(vmin=.001,vmax=10), cmap="magma")
    ax.set_title(("1 tree" if label == "1tree" else "32 trees") + " | local RMS error")
for ax in axes: ax.set_xlabel("Panel x"); ax.set_ylabel("Panel y")
fig.colorbar(im, ax=axes[1:], shrink=.8, label="Raw HDR RMS error; shared log scale")
fig.savefig(OUT / "light-crop.png", dpi=150)
plt.close(fig)

labels = dict(light_crop="Ceiling-light crop", ceiling_outside_crop="Other ceiling / upper border",
    upper_walls="Upper walls", boxes_lower_walls="Boxes / lower walls", floor_lower_shadows="Floor / lower shadows / border",
    outside_light_crop="Everything outside light crop", bright_reference="Reference intensity > 2",
    nonbright_reference="Reference intensity <= 2", light_bright_core="Light crop: bright core",
    light_bright_transition="Light crop: bright transition", light_dim_fringe="Light crop: dim fringe / surrounding ceiling")
lines = ["# Spatial error attribution: 1 versus 32 initial trees", "",
    "Saved native Cornell frames; PrunedRace, three reuse rounds, repurposing/temporal OFF. Same 4096-spp PT reference and eight independent frame seeds. No new renders.", "",
    "The ceiling-light crop contains 2.675% of the physical targets but accounts for 96.548% of one-tree SSE and 98.270% of 32-tree SSE. Its RMSE improves only 3.00%; outside it, RMSE improves 31.92%. The bright-core classification alone contains 0.975% of targets and accounts for 89.047% of the remaining 32-tree SSE, so the residual is not confined to boundary pixels. Bright-core RMSE is essentially unchanged (5.237 versus 5.305); this small difference is not presented as statistically significant.", "",
    "Relative metrics weight this area differently: the light crop accounts for only 10.390% of 32-tree relative squared error, and 2.655% of its relative absolute error. The rest of the image therefore drives most of relRMSE and MAPE. This verifies why these relative metrics can improve much more than absolute RMSE. It identifies where the error is, without establishing a particular rendering bug or proving bias.", "",
    "Errors are computed on raw physical RGB subpixels. SSE shares pool squared errors across seeds; RMSE columns average the eight individual-frame region RMSEs, matching the prior benchmark convention. Region RMSEs do not add. Coarse region labels are screen-space bands, not geometry segmentation.", "",
    "| Region | Targets % | SSE share: 1 tree | SSE share: 32 trees | RMSE: 1 tree | RMSE: 32 trees | RMSE reduction |",
    "|---|---:|---:|---:|---:|---:|---:|"]
for key in partition + ["outside_light_crop", "light_bright_core", "light_bright_transition", "light_dim_fringe"]:
    a,b=results["1tree"][key],results["32trees"][key]
    lines.append(f"| {labels[key]} | {100*a['targetFraction']:.3f}% | {100*a['squaredErrorShare']:.3f}% | {100*b['squaredErrorShare']:.3f}% | {a['meanRMSE']:.6f} | {b['meanRMSE']:.6f} | {100*(1-b['meanRMSE']/a['meanRMSE']):.2f}% |")
lines += ["", "The light crop is x=[380,1060), y=[370,515). All reference values above 2 lie inside it (exact bright bounding box x=403..1037, y=395..486). Bright core is >=95% of each channel's reference 99.99th-percentile value; transition is above 2 but below that threshold. Dim fringe includes surrounding ceiling and subpixels with low expected light coverage.", "",
    "Images display pooled per-pixel RMS errors after squaring each channel independently. They use identical logarithmic scales. Tonemapping is only applied to reference previews. The finite PT reference contributes some uncertainty; no reference-noise subtraction was applied. Eight seeds do not establish persistent bias.", "",
    "![Spatial error](spatial-error.png)", "", "![Light crop](light-crop.png)"]
(OUT / "README.md").write_text("\n".join(lines) + "\n",encoding="utf-8")
print("OUTPUT",OUT,flush=True)

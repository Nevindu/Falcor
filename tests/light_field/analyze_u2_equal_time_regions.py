"""Localize error in the accepted two-view one-tree equal-time Cornell run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gris_1_tree_equal_time import read_rgb


ROOT = Path(r"D:\Falcor9-Benchmarks\gris_1tree_u2_equal_time\20261001T004500Z")
RESULTS = json.loads((ROOT / "results.json").read_text())
reference = read_rgb(ROOT / "reference-4096spp.exr").astype(np.float64)
floor = RESULTS["metricSchema"]["mape_floor"]
crop = np.zeros(reference.shape[:2], dtype=bool)
crop[370:515, 380:1060] = True
regions = {"light_crop": crop, "outside_light_crop": ~crop,
           "bright_reference": reference > 2.0}

report = {"schema": "falcor9-u2-equal-time-error-regions-v1",
          "campaign": str(ROOT), "referenceDefinedLightCrop": [380, 370, 1060, 515],
          "note": "Region masks use the reference or fixed screen coordinates; cross-seed mean error includes finite reference noise and is not an estimator-bias proof.",
          "methods": {}}
for method in ("reuse", "pt"):
    squared_sum = np.zeros_like(reference)
    relative_abs_sum = np.zeros_like(reference)
    relative_squared_sum = np.zeros_like(reference)
    image_sum = np.zeros_like(reference)
    for index in range(8):
        image = read_rgb(ROOT / "quality" / method / f"sample-{index:02d}.PathTracer.color.0.exr").astype(np.float64)
        delta = image - reference
        squared_sum += delta * delta
        relative = delta / (reference + floor)
        relative_abs_sum += np.abs(relative)
        relative_squared_sum += relative * relative
        image_sum += image
    mean_squared = squared_sum / 8.0
    mean_relative_abs = relative_abs_sum / 8.0
    mean_relative_squared = relative_squared_sum / 8.0
    mean_image_squared_error = (image_sum / 8.0 - reference) ** 2
    total_sse = float(mean_squared.sum())
    per_region = {}
    for name, mask in regions.items():
        if mask.ndim == 2:
            mask = np.broadcast_to(mask[..., None], reference.shape)
        values = mean_squared[mask]
        per_region[name] = dict(componentCount=int(mask.sum()),
                                componentFraction=float(mask.mean()),
                                squaredErrorShare=float(values.sum() / total_sse),
                                pooledRMSE=float(np.sqrt(values.mean())),
                                meanMAPE=float(mean_relative_abs[mask].mean()),
                                relativeSquaredErrorShare=float(mean_relative_squared[mask].sum() /
                                                                mean_relative_squared.sum()),
                                pooledRelRMSE=float(np.sqrt(mean_relative_squared[mask].mean())),
                                crossSeedMeanErrorFraction=float(mean_image_squared_error[mask].sum() / values.sum()))
    report["methods"][method] = dict(wholeRMSE=float(np.sqrt(mean_squared.mean())),
                                      regions=per_region)
    print(method, json.dumps(per_region), flush=True)
(ROOT / "error-localization.json").write_text(json.dumps(report, indent=2) + "\n")

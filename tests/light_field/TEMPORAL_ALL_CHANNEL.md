# All-channel temporal correspondence

Set these `lightFieldOptions` for the bounded arithmetic lookup:

```python
dict(
    temporalLookup="ArithmeticSpatialAngularAllChannels",
    interlacedReuseTarget="LuminanceRGB",
    initialRISTarget="Luminance",
    interlacedViewMode="Continuous",
    filter="Point",
    repurposing=False,
    cacheTemporalViews=True,
    temporalSpatialSigma=3.0,
    temporalAngularSigma=0.5,
)
```

The mode retains the native Go calibration restrictions of the existing arithmetic temporal lookup. It is opt-in. `ArithmeticSpatialAngular` remains the same-channel control, and `ExhaustiveSpatialAngularAllChannels` is a slower diagnostic oracle. Existing defaults are unchanged.

## What changes

After localizing the current primary hit in the previous camera, the selector tests five rows, three nearby lens periods per row, and two adjacent physical subpixel addresses per period. The previous selector restricted those last two addresses to the target's colour channel. The new selector permits R, G and B history addresses and still uses at most 30 address-score evaluations.

For physical stripe address `k = 3*x + c`, the score is:

```
((k - query.k) / (3 * spatialSigma))^2
+ ((y - query.y) / spatialSigma)^2
+ ((view(k,y) - query.view) / angularSigma)^2
```

The view term is continuous and does not wrap at the viewing-zone seam. Ties choose the lower address. Exact calibrated point queries retain the direct identity lookup. The algorithm minimizes over its bounded shortlist, not over the full search window.

Only the winning history reservoir is read. A reservoir stores a full RGB path even though its owning output address displays one channel. The common luminance target makes these reservoir representations compatible. Final shading still evaluates the target's physical channel. No colour component is copied between image pixels.

Forward and reverse path shifting, visibility, Jacobians, temporal confidence, paired MIS, final conditional shading, and spatial/angular selection are unchanged. More possible address channels do not imply three history reservoirs or three times the shift budget. Actual active shift counts may change when the chosen reservoirs differ.

## Validation and experiment

- `validate_temporal_all_channel.py`: saved Cornell motion queries, boundary stress cases and exact cardinal queries; both calibration view orders; bounded search versus exhaustive physical-address search.
- `validate_temporal_all_channel_gpu.py`: GPU/CPU selected-ID agreement and cache-on/off bitwise output agreement.
- `experiment_temporal_all_channel.py`: native moving-camera CoffeeMaker, eight paired seeds, T-S6-A6; reference-backed physical-channel errors at frames 4 and 35; separate transport diagnostics and three alternating timing repetitions per mode.

Recorded run: `D:\Falcor9-Benchmarks\coffee-temporal-all-channel\20261104T033044959727Z`. Consult its `REPORT.md`, `results.json`, and completion evidence for measured outcomes. New runs must receive a fresh registered D: directory; do not overwrite this run.

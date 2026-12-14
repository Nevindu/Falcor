# Indexed versus Analytic enumeration: native LF quality

Indexed produces exactly the same errors as Analytic for both RankedPool and
Weighted with one and three rounds in this comparison. All **32 native raw HDR
captures match bit-for-bit** in RGB: four configurations, eight matched seeds each.
The maximum image difference is zero, and per-seed fresh-path and forward/reverse
reuse counts match.

`jointPoolBuilder` chooses how eligible candidates are located (Indexed or
Analytic). `jointNeighborSelection` chooses how neighbors are selected from those
candidates (RankedPool or Weighted). This extension tests both selection policies
with `jointPoolBuilder="Indexed"` and compares each with its saved Analytic result.

## Conditions and results

Same 4,096-spp conventional LF PT reference and seeds as
[SELECTION_QUALITY_4096SPP.md](SELECTION_QUALITY_4096SPP.md): native 1440x2560 Cornell,
Gaussian display filter, repurposing OFF, temporal OFF, fixed camera, Reconnection,
Direct scheduling, six joint neighbors per round, 8-pixel/4-view support,
three-bounce limits, D3D12. Each tested capture is an unaccumulated **1-fresh-spp**
frame; results average the eight individual frame scores. Three rounds do not
increase the fresh spp count.

| Selection | Rounds | Builder | MAPE | RMSE | relRMSE |
| --- | ---: | --- | ---: | ---: | ---: |
| RankedPool | 1 | Analytic | 0.324980 | 0.522607 | 0.638658 |
| RankedPool | 1 | Indexed | 0.324980 | 0.522607 | 0.638658 |
| Weighted | 1 | Analytic | 0.315934 | 0.502623 | 0.611977 |
| Weighted | 1 | Indexed | 0.315934 | 0.502623 | 0.611977 |
| RankedPool | 3 | Analytic | 0.159080 | 0.591019 | 0.318706 |
| RankedPool | 3 | Indexed | 0.159080 | 0.591019 | 0.318706 |
| Weighted | 3 | Analytic | 0.190069 | 0.581990 | 0.373339 |
| Weighted | 3 | Indexed | 0.190069 | 0.581990 | 0.373339 |

MAPE and relRMSE are ratios, not percentages. Scoring directly uses
Reservoir-Splatting's `PrimaryScorer`, implementing
`interlaced-physical-subpixel-v2`, with epsilon
`max(0.01 * mean(reference), 1e-20) = 0.008456253378533818` added to reference values.
No luminance mixing, tone mapping, clipping, resizing, or target masking is used.
Standard errors are identical to the Analytic report and retained in the JSON.

The saved reference's estimated sampling noise remains RMSE 0.01007 and relRMSE
0.02147. It was not rerendered. These captures verify equality for this scene,
camera, calibration, and settings; they do not establish equality for every
possible scene or parameter combination. No timing comparison was made in this run.

## Evidence

New Indexed evidence: `build/lf-indexed-quality/20260928T002703Z/`.

- `metrics.json` and `metrics.csv`: Indexed/Analytic results, per-seed errors,
  standard errors, and image comparisons.
- `verification.json`: bitwise RGB comparisons for all 32 captures.
- Each case directory: eight raw EXRs, settings, actual camera/configuration,
  per-frame counters, logs, and process-completion records.
- `manifest.json`: retained PT reference path and SHA-256, exact metric protocol,
  scorer hashes, and common seeds.
- `provenance.json`: deployed/source shader and binary hashes, verified identical
  to the Analytic capture deployment before running and unchanged afterward.
- Archived runner/render scripts, calibration bytes, and Git state.

The only render-option difference within each pair is `jointPoolBuilder`.
Actual camera and all other settings were checked for equality. Every capture is
finite, nonnegative, nonblank, and native resolution. All render processes exited.
No shader changes, broad regression tests, PT rerenders, or reference-checkout
modifications were needed.

Analytic/reference evidence: `build/lf-selection-quality/20260928T000256Z/`.

Reproduce from the Falcor root:

```text
python -B tests/light_field/run_indexed_quality.py --baseline build/lf-selection-quality/20260928T000256Z
```

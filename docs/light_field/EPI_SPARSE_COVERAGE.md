# Fixed-budget EPI coverage experiment

`lightFieldOptions.epiSparseCoverage=true` is an opt-in point-sampling experiment. The default remains the existing Cartesian EPI pool. It changes candidate coverage, not path shifting, reservoir merging, the six-slot selection race, or the geometry gate.

The original configuration queries up to eight nearest view bins in three rows. Each query returns the physical subpixel immediately before and after the EPI projection in that calibrated row/bin. This costs at most 24 bracket queries and offers at most 48 addresses, with fewer at boundaries or after self exclusion.

The new mode retains **24 bracket queries and at most 48 addresses** while widening the support:

1. Clip the row interval to `targetRow ± epiRowRadius` and the camera-oriented view-bin interval to `targetBin ± angularRadius`. Do not wrap view numbers.
2. Flatten the Cartesian set in row-major order and partition it into 24 disjoint integer strata (or one stratum per pair if fewer than 24 pairs exist).
3. Draw one pair per stratum using a separate hash domain and an unbiased bounded integer draw. Every queried pair is distinct. The seed and physical target ID determine the schedule.
4. Project the existing primary-hit EPI guide into that bin's representative camera view. Use the unchanged arithmetic occupied-period bracket lookup and the actual calibrated continuous source view for residual evaluation.
5. Offer the resulting addresses to the existing uniform race. Geometry is constructed once per frame and shared across rounds; each round retains its own existing random six-neighbour selection.
6. Apply the existing normal/depth gate after those six selections. Reject without refill. The existing gather uses the retained valid source count, with a central-only fallback if no sources remain.

This stratifies candidate *queries*. It does not constrain the six final neighbours to fixed angular/row slots. It does not enumerate all physical subpixels in the wider support. Pool membership can change across seeds, while the pool is shared across rounds in one frame.

The current implementation requires uniform weighting, six proposal slots, shared fast EPI selection, the point-mode geometry gate, and no residual cutoff or older `epiStratified` mode. `epiSourceViewBudget` must stay at its legacy default of 8; it is unused in this mode. The new work budget is explicitly fixed at 24 row/view queries. `epiRowRadius` and `angularRadius` now specify support, not the number of executed queries. Repurposing is unsupported through the gate's existing validation.

## Native Cornell comparison

The first experiment tests 7 or 15 rows (`epiRowRadius=3/7`) crossed with view-bin radii 16 or 32. Controls are current gated EPI (8 nearest bins, 3 rows) and gated disk. All retain Continuous view coordinates, Point sampling, 69.696 mm continuous baseline (1.056 mm spacing), 4 initial trees, 2 rounds, 6 proposals, Hybrid shifts, full sampling, temporal reuse off, primary-emission separation on and reflected direct-light reuse on.

The view-bin radius is not an exact continuous-view cutoff: actual source-target view differences can differ from the bin-centre difference by less than one view. The query count is fixed, but the actual unique candidate count can differ because of panel clipping, exact brackets, and self exclusion. Report both.

Controller: `tests/light_field/benchmark_epi_coverage.py`.
Independent CPU oracle: `tests/light_field/validate_epi_coverage.py`.
Artifacts: `build/lf-epi-coverage/20261021-69p696mm/`.

The oracle enumerates each selected calibrated row/bin's physical addresses independently of the production occupied-period lookup, reconstructs the exact hash race, and compares pre-gate and post-gate IDs. A private diagnostic shader records pre-gate IDs while retaining the production gate for transport; its images must match production bitwise. It is never used for headline timing. Existing controls must reproduce saved native images bitwise.

Quality uses eight independent seeds plus a deterministic repeat. Timing uses six separate processes per arm, balanced over process-order positions before and after quality. Stage profiling is separate. The verified reference is reused; no new matched-PT sweep is included in this coverage comparison. Reports retain both time-error conventions, `t * mean(E_seed²)` and `t * mean(E_seed)²`, with milliseconds and fractional MAPE.

## Measured outcome

The seven-row, ±32-bin variant measured 73.802 ms against 74.378 ms for current gated EPI. It lowered relRMSE by 1.66% and MAPE by 2.38%, but increased RMSE by 0.42%. RMSE time-error was effectively unchanged (+0.05%); relRMSE/MAPE time-error improved by 4.04%/5.45%. The seven-row, ±16-bin variant gave similar relative-error improvements. Fifteen rows increased RMSE further and did not improve relRMSE over the control.

Gated disk remained better on all three errors and faster at 62.474 ms. The seven-row, ±32-bin variant's time-errors were 21–23% higher than disk's. This is a partial improvement in relative error, not a general quality or efficiency win, and the default is unchanged.

The fixed cap does not imply identical actual pools: current EPI averaged 23.443 queries and 45.390 candidates at the saved diagnostic targets; sparse coverage used 24 queries and about 47.3–47.4 candidates. The seven-row, ±32-bin layout widened mean angular distance from 2.07 to 14.43 views, but retained a large mean horizontal offset (16.40 pixels versus disk's 3.19) and substantial round-two repeated-neighbour fraction (12.54% versus disk's 1.33%). These are measured remaining differences, not isolated causes of the error gap.

Exact CPU replay passed for both rounds at 65,488 native target/seed cases across the four sparse variants, including pre-gate selection IDs and post-gate decisions. Diagnostic images match production bitwise, and each tested one-round selection is the two-round prefix. The existing EPI and disk images remain bitwise identical to the preceding campaign. Full results, paired-seed intervals, diagnostics and timing provenance are in the campaign's `REPORT.md`, `results.json` and `results.csv`.

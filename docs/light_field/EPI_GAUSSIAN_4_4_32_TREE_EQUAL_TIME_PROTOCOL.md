# 32-tree Gaussian 4/4 EPI versus matched-time LF PT

Run authorized on October 12, 2026. Use the same native Cornell scene, camera,
transport, calibration and frozen 4096-SPP reference as the completed
[32-tree uniform comparison](EPI_UNIFORM_32_TREE_EQUAL_TIME_PROTOCOL.md).
Only EPI candidate weighting changes: `epiScoreMode="Gaussian"`,
`epiSigmaX=4`, `epiSigmaY=4`. These are horizontal/vertical EPI residual widths,
not independent spatial/angular widths. The separate LF measurement filter
remains Gaussian in both arms.

Use 1440x2560 Go DirectInterlaced, 32 fresh RIS trees per physical target,
three direct chained joint reuse rounds, six selected neighbours, eight bins,
three rows and up to 48 candidate addresses. There are 11,059,200 targets and
353,894,400 fresh trees per native EPI output. Keep residual cutoff disabled,
compatibility alpha zero, arithmetic lookup, PrimaryHit guidance from tree zero,
shared candidate geometry and separately randomized selection per round.
Use production heap specialization without the occupied-period experiment.
Temporal reuse, repurposing, accumulation and denoising are off. PT has no reuse.
No renderer source, shader or default selection setting is changed.

Freeze runtime, source snapshots, reference, calibration, procedural scene,
controller, worker and protocols. Audit effective options, camera, GPU and
native statistics. Run two 65x33 smoke processes, each with two seeds; EPI
must exercise inverse checks with zero transport failures and 205,920 fresh trees.

Measure a fresh EPI time budget and PT integer-SPP search; do not inherit PT70
from the uniform run. Each timing setting has three fresh processes, three setup
frames, 24 warmups and 16 measured frames per process. Time renderFrame plus
device.wait, excluding startup, compilation, captures and optional readbacks or
diagnostics. Headline time is the median of the three process medians.

Before quality capture, run three rotating-order EPI/PT/PT-next repeats. Require
selected PT <= EPI < next PT, with <=5% process-median CV. If this boundary moved
from the initial search, adjust PT by one SPP using timing only and repeat, up to
three attempts. This adopts the interleaved calibration already used for the
one-tree benchmark after timing-order drift in the earlier uniform 32-tree test.

Capture eight fresh raw HDR outputs per arm at seed labels 100000, 204729,
309458, 414187, 518916, 623645, 728374 and 833103. Score each separately with
the existing physical-subpixel RMSE, relRMSE and MAPE schema, then report means,
SD, SE, paired differences and descriptive 95% Student-t intervals. Relative
denominators use reference + 0.008456253378533818. The shared reference SHA-256 is
`0d1d10099067553a1e5ffb7bccf1f1214a84bb1b213f60bc136a33b85a61ef13`.
Preserve finite-reference noise estimates without subtracting them. Report
`t_ms * mean(error_seed^2)` for each error; MAPE uses ratios and its time-error
product is heuristic. Never score an across-seed average image.

After capture repeat the same nine-process interleaved timing check. Require the
same PT bracket, <=5% CV and <=5% calibration-to-final drift. Report final times,
budget utilization and unused milliseconds. Failures remain partial. Recovery
may use recorded timing only and must retain the same EPI mode and sigmas; any
accepted follow-up must recapture all quality images and verify timing again.
Accept only clean exits and unchanged runtime, renderer-source and input hashes.

Expected process count is 25 + 3P, plus nine per additional pre-quality boundary
adjustment; P is the number of PT SPP values measured by the initial search.
Output goes on C:, with runtime size plus 8 GiB free-space headroom required.

```powershell
python tests/light_field/gris_32_tree_epi_uniform_equal_time.py check --initial-trees 32 --epi-score-mode Gaussian --epi-sigma-x 4 --epi-sigma-y 4
python tests/light_field/gris_32_tree_epi_uniform_equal_time.py run --initial-trees 32 --epi-score-mode Gaussian --epi-sigma-x 4 --epi-sigma-y 4
```

The shared controller retains Uniform 1/1 and 32 trees as its defaults. The
Gaussian output root is `build/lf-epi-gaussian-x4-y4-32tree-equal-time/<UTC-stamp>`.

Completed October 12, 2026: [accepted campaign report](../../build/lf-epi-gaussian-x4-y4-32tree-equal-time/20261012T183635Z/REPORT.md).
All 52 processes passed. Gaussian 4/4 EPI measured 239.964 ms, matched PT70
measured 238.760 ms, and PT71 was over budget at 242.697 ms. EPI had 7.475 times
PT's RMSE and 7.559% higher relRMSE, with 0.152% lower mean MAPE (seven of eight
seeds). The time-MAPE-squared product was a near tie. Against the earlier 32-tree
uniform images, Gaussian improved mean relRMSE by 4.202% and MAPE by 1.263%,
while increasing RMSE by 1.802%. The saved campaign includes the frozen pre-run
protocol, eight captures per arm, per-seed metrics, timing trials, paired
uncertainty and unchanged renderer/input validation.

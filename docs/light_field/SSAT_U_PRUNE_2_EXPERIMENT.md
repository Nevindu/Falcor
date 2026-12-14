# Experimental SSAT angular pruning at two views

This is a temporary native A/B of `LFSSATQueries.prunedRanges()` with its
angular support changed from `phase ± 6/views` to `phase ± 2/views`. The
retained source and deployed shader were restored to six views afterward.
At `ssatAngularSigma=0.5`, a family at `|delta U|=2` still has angular factor
`exp(-16) ≈ 1.125e-7`. Two-view pruning is therefore approximate and can
change weighted-race outcomes; it is not an exact PrunedRace selection
optimization. This does not by itself introduce bias into the radiance
estimator: selection uses geometry alone before reservoir contents are read,
and the pairwise MIS estimator is defined conditionally for any fixed selected
list. It changes the neighbor-selection distribution and potentially variance.

## Workload and measurement

Falcor 9 Release, D3D12, RTX PRO 6000 Blackwell, Cornell 1440×2560
DirectInterlaced Gaussian/LegacyClamp; one fresh path tree, six joint weighted
neighbors, three direct reuse rounds, repurposing and temporal reuse off.
The two-view variant ran in three fresh Mogwai processes with 24 warmups and
16 clean `renderFrame()+device.wait` samples each. The six-view control uses
the immediately preceding identical three-process protocol from the row-mask
experiment; a post-restore one-process six-view control checked timing drift.
The preselection event comes from separate instrumented frames.

| Angular support | Frame, median of process medians | Preselection GPU stage |
| --- | ---: | ---: |
| Six views (retained) | 92.235 ms | 40.112 ms |
| Two views (experimental) | 76.043 ms | 23.880 ms |
| Six views, post-restore control | 92.161 ms | see raw report |

The two-view variant reduced frame time by **16.192 ms (17.55%)** and the
preselection stage by **40.47%**. The restored control returned to the expected
six-view timing and its seed-100000 HDR was bitwise identical to the accepted
six-view capture.

## Quality against the unchanged 4096-SPP PT reference

Eight independent one-frame seeds were scored with the same physical-subpixel
MAPE, RMSE and relRMSE implementation used by the accepted one-tree benchmark.
These are reuse image errors against the reference, not equal-time PT scores.

| Support | Mean MAPE | Mean RMSE | Mean relRMSE |
| --- | ---: | ---: | ---: |
| Six views | 0.191466795 | 0.577507842 | 0.369937342 |
| Two views | 0.191474143 | 0.577493421 | 0.369954351 |

Across eight seeds, 72,126 of 88,473,600 HDR components (0.08152%) changed.
There were 1,663 component changes above 0.1, 26 above 1.0, and one above
10.0 in absolute linear-HDR units; the largest was 14.759. Paired mean changes
are +0.000007348 MAPE, -0.000014421 RMSE, and +0.000017010 relRMSE. The
metric changes are small for this scene, but output is no longer bitwise equal
and occasional changed pixels can be much larger than the average suggests.
Finite eight-seed error differences are not a test of estimator bias.

Full raw timings, profiler events, eight EXRs, per-seed metrics, changed-image
counts, frozen sources, build logs, and restoration audit are in
`D:\Falcor9-Benchmarks\ssat_u_prune_2_experiment\20261001T003443Z`.
The runner is `tests/light_field/experiment_ssat_view_pruning.py`. A new PT SPP
must be selected if this variant is used in an equal-time comparison.

# One-tree PrunedRace with two-view SSAT enumeration: equal-time PT protocol

Use the complete timing, PT matching, eight-seed quality, scoring, provenance,
and acceptance rules in `GRIS_1_TREE_EQUAL_TIME_PROTOCOL.md`. The only renderer
change for this campaign is experimental: in `LFSSATQueries.prunedRanges()`,
restrict each query family's angular candidate enumeration to `phase ± 2/views`
instead of the retained `phase ± 6/views`. The Gaussian weight formula,
exponential race, six joint neighbor slots, three reuse rounds, one fresh path
tree, estimator, and transport stay the same. This changes the geometry-only
neighbor-selection distribution, including exclusion of some candidates with
small positive weights. The pairwise MIS estimator conditions on the selected
list; this experiment does not establish new estimator bias or unbiasedness.

Run `tests/light_field/run_gris_1_tree_u2_equal_time.py`. It checks source and
deployed shader parity, temporarily deploys the two-view variant, invokes the
existing controller on `D:\Falcor9-Benchmarks\gris_1tree_u2_equal_time`, then
restores and verifies the six-view source/deployed shader. The campaign freezes
both shader variants, the controller, worker, reference, calibration, seeds,
timing trials, selected PT SPP, raw EXRs, metrics, and restoration audit.
The result is an equal-time comparison for this *two-view* variant alone; PT
SPP from the prior six-view benchmark must not be reused.

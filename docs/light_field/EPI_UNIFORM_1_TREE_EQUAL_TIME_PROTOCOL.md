# One-tree uniform EPI versus matched-time conventional LF PT

This uses the [32-tree benchmark's](EPI_UNIFORM_32_TREE_EQUAL_TIME_PROTOCOL.md)
same Cornell scene, camera, 1440x2560 Go resolution, Gaussian LF measurement,
LegacyClamp boundary, transport settings and frozen 4096-SPP reference. The
only reuse-workload change is one fresh initial tree instead of 32. Keep three
direct chained joint spatio-angular rounds, six uniform neighbours, eight bins,
three rows, up to 48 candidate addresses, arithmetic lookup, shared candidate
geometry, PrimaryHit guidance, compatibility alpha zero, and no residual cutoff.
Temporal reuse, repurposing, accumulation and denoising remain off.

Each native EPI output must have 11,059,200 targets and exactly 11,059,200 fresh
trees. All eight raw EPI outputs must match the previously measured uniform
one-tree control bitwise. Conventional PT uses no reuse and receives its own
fresh measured SPP match; neither 32-tree PT70 nor a fixed PT1 is substituted.

Use eight paired seed labels, the same physical-subpixel RMSE/relRMSE/MAPE,
mean/SD/SE/paired intervals, and t_ms * mean(error_seed^2) products as before.
The finite reference is shared; MAPE time-error is heuristic. This evaluates
the current sampled-primary EPI selector, not a proof of its unbiasedness.

Three fresh processes per timing setting each use 24 warmup and 16 measured
frames, with a median of process medians. Time renderFrame plus device.wait,
excluding compilation, capture and optional profiling/diagnostics. After
the measured integer-SPP search, run three rotating EPI/PT/PT-next repeats
before quality. If the timing boundary moved, adjust the candidate by one SPP
from timing only and repeat, with at most three calibration attempts. Choose
the largest under-budget SPP with an adjacent over-budget SPP. Capture eight
fresh outputs per arm, then run the identical nine-process interleaved final
timing check. Require the bracket still holds, <=5% process-median CV and <=5%
calibration-to-verification drift. Never select SPP using image errors.

The interleaved pre-quality calibration is included from the start because
the earlier 32-tree run exposed timing-order drift. Before extra boundary
adjustments, the campaign uses 25 + 3P processes, where P is the number of
PT SPP values probed by the initial search. No previous timings or output
images are pooled into the new comparison.

Smoke-test both arms at 65x33 on two seeds, including transport checks for
EPI. Audit native settings/counters, freeze runtime/inputs/source snapshots,
retain all captures and hashes, and mark failures partial. Default output is
`build/lf-epi-uniform-1tree-equal-time/<UTC-stamp>` on C:.

```powershell
python tests/light_field/gris_32_tree_epi_uniform_equal_time.py check --initial-trees 1
python tests/light_field/gris_32_tree_epi_uniform_equal_time.py run --initial-trees 1
```

The shared controller retains 32 trees as its default. No renderer/shader/default
selection changes are part of this benchmark.

Completed 2026-10-12. The accepted campaign is
[20261012T162850Z](../../build/lf-epi-uniform-1tree-equal-time/20261012T162850Z/REPORT.md).
All 55 processes passed. EPI took 88.535 ms and matched PT24 at 87.907 ms;
PT25 was over budget at 91.209 ms. All eight EPI images matched the saved
uniform control bitwise. EPI had lower MAPE on every seed, while PT had lower
RMSE and relRMSE on every seed. The campaign includes its frozen pre-run protocol,
the timing-only boundary adjustment, full results, captures and validation summary.

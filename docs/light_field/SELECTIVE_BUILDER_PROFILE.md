# Internal selective-builder profile — 2026-09-27

The current candidate-search scope reproduces **166.136 GPU ms**, matching the
previous 166.034 ms measurement. It covers **43 batched compute dispatches**.
Each dirty target runs the builder in one shader invocation; retained targets
return immediately. Guidance/change detection is outside this scope.

## Diagnostic results

Prefixes retain progressively more production work and make results observable
through checksums. Means use all three captured GPU records after six warmups.
Native 1440x2560 Cornell, horizontal step 0.00025, random-anchor ShiftedWarp ON,
equal weights, Reconnection, Direct, J6 x 3, temporal OFF. Final-frame counts match
across all probes: 4,813,419 rebuilt and 6,245,781 retained targets.

| Work retained through this step | Cumulative GPU time | Increase from prior prefix |
| --- | ---: | ---: |
| Dirty-target gating, row/period traversal and analytic intervals | 5.648 ms | 5.648 ms |
| Address enumeration, group lookup and coarse rejection | 26.751 ms | 21.102 ms |
| Exact member support using cached calibrated coordinates | 39.348 ms | 12.597 ms |
| First-supported-member representative check | 46.082 ms | 6.734 ms |
| Indexed-eligibility compatibility check | 47.930 ms | 1.848 ms |
| Complete-group weighted scoring | 60.412 ms | 12.483 ms |
| Full top-25 maintenance and actual pool output | 166.136 ms | 105.724 ms |

**Increases are ablation estimates, not independent in-shader timers or exact
additive attribution.** Each cut changes compiler scheduling, register pressure,
divergence and output work. No hardware counters were collected to isolate stalls
or register spills. Diagnostic images are not valid renderings.

The main finding is the increase from 60.412 ms with full scoring but no ranked
pool to 166.136 ms with production pool maintenance/output. The pool streams a
unique, score/ID-ordered top 25: it rejects below-cutoff scores, scans for duplicates
and insertion position, then shifts entries. This points to pool maintenance and
its effects on shader execution as the next major investigation. It does not prove
that sorting instructions alone take exactly 105.724 ms.

The representative check's prefix cost does not mean removing it is a net speedup:
later scoring/insertion work depends on its duplicate suppression. Similarly,
5.648 ms includes traversal, dispatch/gating and output, not just equations.

## Evidence

```text
python tests/light_field/profile_joint_builder.py baseline intervals addresses support representative visibility scoring
```

- Directory: `build/lf-joint-builder-profile/20260927T222346Z/`.
- `report.json`: raw samples, frame logs and statistics for every probe.
- `summary.json`: means/differences and final source/deployment SHA256 verification.
- Every case retains diagnostic shaders, render script and process result.
- `restoration.json`: original deployed shader bytes restored successfully.

Production renderer sources were unchanged. The diagnostic driver now distinguishes
support from the representative check. No unrelated tests or benchmarks were run.
All child processes exited; deployed shaders match source; the older reference
checkout was untouched. The 2.1-second figures in `JOINT_BUILDER_PROFILE.md`
describe an older builder and do not describe this current implementation.

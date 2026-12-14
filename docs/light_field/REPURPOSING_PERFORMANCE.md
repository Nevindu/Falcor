# Native random-anchor repurposing profile — 2026-09-27

For the subsequent sixteen-frame OFF/ON comparison using Direct in both modes,
see [REPURPOSING_ON_OFF_COMPARISON.md](REPURPOSING_ON_OFF_COMPARISON.md).

Following this investigation, Direct was made the default at the user's request.
References below to the default Auto/Compact schedule describe the measured version.

Repurposing ON measures **66.390 ms/frame (15.06 FPS)** with the current default
Auto schedule, which selects Compact for this mode. Explicit Direct measures
**60.548 ms/frame (16.52 FPS)** with identical raw HDR. The saved repurposing-OFF
Auto/Direct result is 59.903 ms/frame. These are clean synchronized wall times;
separate stage-profiled runs supply the breakdown below.

## Controls

Same native Cornell comparison as [REUSE_EXECUTION_PERFORMANCE.md](REUSE_EXECUTION_PERFORMANCE.md):
D3D12, RTX PRO 6000 Blackwell Workstation, 1440 x 2560 DirectInterlaced Gaussian,
Reconnection, three equal bounce limits, J6 over three rounds, cached ranked pools,
18.409167 mm reversed calibration, spatial radius 8 and angular radius 4.
Temporal reuse is OFF. Six warmup frames after initialization and five measured
frames per run. Seeds are the same across schedules.

Repurposing uses categorical random anchors, equal default RGB anchor weights
[1,1,1], and the default two-grating-unit grouping. Each frame samples a new anchor
per group. This is the existing ShiftedWarp estimator; there are no fixed-anchor
or copied-radiance substitutions. Renderer source/defaults were not changed for
this investigation. The benchmark scripts now accept `--repurposing`.

## GPU stage breakdown

Times are milliseconds, aggregated across all three rounds where applicable.
Percentages use the Direct PathTracer GPU total, not clean wall time.

| Stage | ON Auto/Compact | ON Direct | Direct renderer share |
| --- | ---: | ---: | ---: |
| Random-anchor selection | 0.055 | 0.055 | 0.1% |
| Fresh path tracing | 3.305 | 3.305 | 5.9% |
| Repurposing and target initialization | 3.523 | 3.525 | 6.2% |
| Neighbor selection (includes queue construction in Compact) | 15.692 | 9.345 | 16.5% |
| Forward/reverse reuse shifts | 29.419 | 30.327 | 53.7% |
| Reservoir gathering | 9.149 | 9.244 | 16.4% |
| Other renderer work and gaps between profiled scopes | 1.034 | 0.693 | 1.2% |
| **PathTracer GPU total** | **62.178** | **56.494** | **100%** |

The combined initialization scope includes anchor queue construction, cached
anchor-to-member shifts, reverse compensation, and target initialization; its
3.52 ms is not a pure shift-kernel measurement. Joint cache construction does not
run in the measured steady-state frames. Temporal work is disabled.

Profiled wall times are 68.559 ms (Compact) and 62.147 ms (Direct); corresponding
frame GPU totals are 65.904 and 60.189 ms. Outer frame work and CPU/submission/wait
costs account for the remainder. These nested timings must not be added together.
Profiling overhead is why clean wall times, 66.390 and 60.548 ms, lead this report.

Direct removes about 6.35 ms from selection/queue work, while its shift scope is
about 0.91 ms slower. Total same-frame reuse falls from 54.748 to 49.064 ms. The
main remaining cost is shifting, followed by selection and gathering; random
anchor selection itself is negligible.

## Work counts and interpretation

- Physical target count stays at 11,059,200.
- Fresh paths fall from 11,059,200 to 4,061,247 (63.3% fewer), one per group.
- The captured frame attempts 4,665,491 anchor-to-member shifts; 35,293 fail and
  remain zero proposals. These are map-support failures, not transport-test failures.
- Three-round reuse still attempts 155,186,090 forward and 155,183,837 reverse
  shifts, versus 155,354,341 and 155,451,083 with repurposing OFF. Thus the dominant
  reuse workload is almost unchanged.
- The fresh ray-generation dispatch still spans all targets and exits early at
  non-anchors (`TracePassMinimalPayload.rt.slang:580`). Fewer traced paths do not
  reduce dispatch width, and measured fresh tracing falls only from about 4.00 to
  3.31 ms with the same Compact schedule.
- In the matched Compact stage profiles, selection/queue construction rises from
  14.15 to 15.69 ms. Group/member/anchor lookup and categorical correction remain
  necessary for multi-member groups. Path shifts (29.43 versus 29.42 ms) and
  gathering (9.13 versus 9.15 ms) are effectively unchanged in these short runs.
- Switching ON from Compact to Direct saves 5.84 ms clean wall time. It explains
  about 90% of the 6.49 ms default ON/OFF gap. ON/Direct is only 0.65 ms slower
  than the earlier OFF/Direct run; such a small difference needs longer paired
  measurements to establish reliably.

The current default therefore makes the initial ON/OFF comparison partly a
schedule comparison. Direct can be selected explicitly with
`lightFieldOptions.reuseSchedule = "Direct"`; Auto remains unchanged. This test
supports Direct for this Cornell workload, not a universal schedule choice.

## Evidence and limits

- Auto/Compact ON: `build/lf-deep-profile/20260927T173323Z/`.
- Direct ON: `build/lf-deep-profile/20260927T173456Z/`.
- OFF clean comparison: `build/lf-deep-profile/20260927T171505Z/`.
- OFF Compact stage comparison:
  `build/lf-benchmarks/20260927T170119Z-go-cornell-joint3-legacy-stages-cached-compact-d3d12/`.

Directories retain configurations, seeds, frame times, GPU profiles, raw HDR,
source/deployment and binary hashes, process results and shader restoration hashes.
Both clean and profiled Direct runs exactly match the Auto/Compact clean HDR.
Transport counters match across schedules. All four renders exited successfully,
shader restoration passed, and no Mogwai process remained after the runs.
This is a steady-state timing investigation: startup/cache construction is excluded,
and no transport or convergence campaign was repeated. Repurposing ON/OFF are
different estimators; this is not an equal-quality comparison. Temporal ON and
Hybrid-shift performance are not measured here.

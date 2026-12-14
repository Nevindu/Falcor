# Matched Direct: repurposing OFF versus random-anchor ShiftedWarp ON

Measured 2026-09-27 with the current deployed renderer. Both modes use Direct.
Clean synchronized wall time is **59.028 ms OFF versus 60.570 ms ON**, a
1.542 ms / 2.61% increase. FPS from these means is 16.94 versus 16.51.

## Method

Native 1440 x 2560 DirectInterlaced Gaussian, Cornell, D3D12 on RTX PRO 6000
Blackwell Workstation (driver 596.71), Reconnection, three equal bounce limits,
six joint candidates over three rounds, cached pool of 25, radius 8 pixels /
4 views, 18.409167 mm reversed calibration. Temporal reuse OFF.

ON uses the existing categorical ShiftedWarp estimator with random anchors,
equal default RGB anchor weights [1,1,1], and two-grating-unit grouping. OFF uses
singleton groups. Source, deployment, binary hashes, seeds and configurations
were checked: the two clean configurations differ only in `repurposing`.

Six warmup frames after initialization, then sixteen measured frames per run.
Clean and stage-profiled captures were separate; each mode's profiled HDR was
bit-identical to its own clean HDR. No ON/OFF image equivalence is expected.
This is a fixed-workload timing comparison, not an equal-quality comparison.

| Clean wall timing | OFF | ON |
| --- | ---: | ---: |
| Mean ms | 59.028 | 60.570 |
| Median ms | 58.966 | 60.574 |
| Frame standard deviation ms | 0.555 | 0.520 |

## GPU stage contributions

Milliseconds, averaged over the sixteen profiled frames. Reuse stages aggregate
all three rounds. Positive differences mean ON costs more.

| Stage | OFF | ON | ON minus OFF |
| --- | ---: | ---: | ---: |
| Anchor selection | 0.139 | 0.055 | -0.085 |
| Fresh path tracing | 4.006 | 3.305 | -0.701 |
| Target initialization, including repurposing when ON | 3.673 | 3.528 | -0.145 |
| Joint-neighbor selection | 7.429 | 9.372 | +1.943 |
| Forward/reverse reuse shifts | 30.297 | 30.332 | +0.034 |
| Reservoir gathering | 9.267 | 9.258 | -0.009 |
| Other renderer work / gaps between scopes | 0.708 | 0.709 | +0.001 |
| **PathTracer GPU total** | **55.520** | **56.559** | **+1.039** |

The initialization scope includes anchor queue construction, cached shifts,
reverse compensation and reservoir initialization. It does not isolate pure
anchor-shift cost; its lower aggregate ON time does not mean shifts are free.
OFF also initializes the full target reservoir bank. Persistent joint-cache
construction is excluded from steady-state timing; counters confirm zero rebuilds
in the captured frames.

Profiled wall times were 61.222 and 62.086 ms; outer frame GPU totals were 59.089
and 60.155 ms. These nested timings include different scopes and must not be
added together. The clean wall comparison is the performance headline.

## Why ON is slightly slower here

Fresh paths fall from 11,059,200 to 4,061,247 per frame (63.3% fewer). The fresh
ray-generation dispatch still spans all targets and exits at non-anchors, so
traced-path count does not scale directly into time. Fresh tracing saves 0.701 ms
(17.5%) in this scene.

All 11,059,200 target reservoirs still participate in reuse. The captured frame
has 310,887,529 forward/reverse reuse attempts OFF and 310,438,033 ON: nearly the
same workload. The dominant shift stage therefore remains approximately 30.3 ms.
ON additionally attempts 4,667,387 anchor-to-member shifts, with 35,163 unsupported
shifts retained as zero proposals.

The largest difference is **1.943 ms extra neighbor selection**. OFF takes the
singleton shortcut, mapping group IDs directly to targets. ON must read groups,
resolve random anchors in round one, choose source members in later rounds, and
compute the categorical correction. The net selection increase outweighs the
fresh-tracing and initialization savings. Random-anchor selection itself is only
0.055 ms and is not the bottleneck.

In ON, shifts account for about 53.6% of renderer GPU time, neighbor selection
16.6%, and gathering 16.4%. These reuse stages dominate both modes.

## Evidence

- OFF: `build/lf-deep-profile/20260927T190919Z/`.
- ON: `build/lf-deep-profile/20260927T191016Z/`.

Each directory retains clean/profile configuration, source/deployment/binary
provenance, frame times, GPU events, raw HDR, counters, process exit status and
deployment-restoration hashes. All four renders exited successfully and restored
the deployment. No renderer code was changed; no broad validation campaign was
run. This single sequential pair does not establish performance across scenes,
Hybrid shifting, temporal reuse, or GPU operating conditions.

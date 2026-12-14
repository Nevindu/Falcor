# Static camera: Indexed versus Analytic — 2026-09-27

Steady-state performance is effectively tied: **60.431 ms/frame Indexed versus
60.630 ms/frame Analytic**. The difference is 0.200 ms (0.33%), smaller than the
frame standard deviation in either short run. Analytic improves pool construction,
which is not executed in these stationary measured frames.

## Controls

Native 1440x2560 DirectInterlaced Gaussian Cornell, D3D12, RTX PRO 6000 Blackwell,
Reconnection, three equal bounce limits, Direct reuse execution, random-anchor
ShiftedWarp repurposing ON with equal RGB anchor weights, J6 over three rounds,
temporal OFF, 18.409167 mm reversed calibration. Camera and scene remain fixed
during all steady-state timing and HDR captures. Six warmup frames after initial
compilation/build, followed by sixteen measured frames per run.

Configurations differ only in `jointPoolBuilder`. Cache counters confirm one
initial build and zero builds in the final stationary frame. Both modes retain
the same 25-entry ranked-pool format and execute the same subsequent reuse stages.

| Clean synchronized wall measurement | Indexed | Analytic |
| --- | ---: | ---: |
| Mean ms/frame | 60.431 | 60.630 |
| Median ms/frame | 60.310 | 60.680 |
| Frame standard deviation ms | 0.701 | 0.331 |
| FPS from mean | 16.55 | 16.49 |

Separate stage-profiled runs measured these GPU contributions:

| GPU stage | Indexed ms | Analytic ms |
| --- | ---: | ---: |
| Anchor selection | 0.055 | 0.055 |
| Fresh paths | 3.308 | 3.329 |
| Repurposing / initialization | 3.527 | 3.531 |
| Cached neighbor selection | 9.342 | 9.477 |
| Forward/reverse reuse shifts | 30.399 | 30.510 |
| Reservoir gathering | 9.267 | 9.279 |
| Whole PathTracer GPU scope | 56.592 | 56.890 |

The profiled wall means are 62.856 and 62.287 ms; profiling overhead and outer-frame
work make them different from the clean headline. Do not combine nested GPU scopes
or compare a profiled number directly against a clean number.

## Separate warmed rebuild probe

After saving all static captures, each profiled process temporarily moved the
camera, then restored an explicit copy of the original camera and rendered one
frame requiring a rebuild. Shaders and scene resources were already warm.

That complete synchronized frame took **3035.904 ms Indexed versus 2153.389 ms
Analytic** (29.1% less). These numbers include ordinary rendering; they are not
pure GPU builder timings or application startup times. The following cached frames
returned to approximately 63 ms with profiling enabled. This separate probe does
not affect the sixteen-frame static comparison or its saved HDR.

Sparse GPU-event timestamps after an inactive interval were inconsistent with
synchronized wall timing and were excluded from the rebuild comparison. The
benchmark helper now saves wall measurements for this probe instead. The first
Indexed profile attempt also caught Python camera-vector aliasing; explicit copies
fixed restoration, and that affected profile was rerun. Its failed probe is not
used in the reported numbers; its preceding successful clean process is retained.

## Evidence

- Indexed clean: `build/lf-deep-profile/20260927T202158Z/clean/`.
- Indexed corrected profile/probe: `build/lf-deep-profile/20260927T202323Z/profile/`.
- Analytic clean and profile/probe: `build/lf-deep-profile/20260927T202359Z/`.
- Collected comparison: `build/lf-static-joint-comparison.json`.

All four accepted captures have bit-identical native raw HDR. Every reported
steady-state counter and memory size matches across builders. Processes exited
and shader deployment restoration passed. Renderer code was unchanged; only the
benchmark helper gained the separate rebuild probe. This is one short sequential
comparison, not a statistically independent multi-run performance campaign.

## Repurposing OFF follow-up

The same static controls and sixteen-frame measurements were repeated with
repurposing OFF (11,059,200 singleton groups and fresh paths). Both methods still
use Direct and J6 over three rounds, with temporal reuse OFF.

| Measurement | Indexed | Analytic |
| --- | ---: | ---: |
| Clean wall mean | 58.914 ms | 58.992 ms |
| Clean wall median | 59.109 ms | 59.103 ms |
| Clean frame standard deviation | 0.572 ms | 0.551 ms |
| Fresh tracing GPU | 4.019 ms | 4.029 ms |
| Initialization GPU | 3.675 ms | 3.679 ms |
| Cached selection GPU | 7.431 ms | 7.184 ms |
| Forward/reverse shifts GPU | 30.410 ms | 30.347 ms |
| Gathering GPU | 9.264 ms | 9.284 ms |
| Renderer GPU total | 55.633 ms | 55.369 ms |
| Separate warmed rebuild frame, synchronized wall | 1137.862 ms | 1102.461 ms |

Steady-state wall time differs by only 0.078 ms (0.13%): effectively tied. Both
cached pools built once, with zero rebuilds during the measured static frames.
The separate forced-rebuild frame includes ordinary rendering and is only one
sample per method. Analytic was 3.1% faster in that probe, a much smaller advantage
than the 29.1% measured with repurposing ON; this is not evidence of a universal
rebuild speedup of that magnitude with repurposing OFF.

All four accepted OFF captures have bit-identical raw HDR and matching counters.
Source/deployment provenance and exit/restoration records are retained. No renderer
changes or additional correctness suites were needed for this follow-up.

- OFF Indexed: `build/lf-deep-profile/20260927T202744Z/`.
- OFF Analytic: `build/lf-deep-profile/20260927T202859Z/`.
- Collected OFF comparison: `build/lf-static-off-joint-comparison.json`.

# One-round joint reuse: RankedPool versus Weighted

Weighted measures **96.434 ms** versus RankedPool's **120.690 ms** with one round:
20.10% less frame time, or 10.37 versus 8.29 FPS. This reverses the three-round
ordering (Weighted 239.736 ms, RankedPool 152.445 ms).

The two new runs use matched settings: RTX PRO 6000 Blackwell, D3D12,
1440x2560 interlaced Cornell, Gaussian, repurposing OFF, six joint neighbors,
Analytic enumeration, Direct scheduling, Reconnection, three-bounce limits,
8-pixel/4-view support, temporal OFF, and horizontal camera motion of 0.00025
per frame. Only the selection policy differs. Six warmups precede three measured
frames; stage profiling and synchronized wall-time measurement match the prior
three-round runs. These are moving-camera diagnostic timings, not static-cache
performance or image-quality comparisons.

| Measurement | RankedPool | Weighted |
| --- | ---: | ---: |
| Whole-frame synchronized wall | 120.690 ms | 96.434 ms |
| Candidate-pool rebuilding / weighted preselection | 92.291 ms | 69.452 ms |
| Draw cached neighbors / load selected IDs | 2.457 ms | 0.813 ms |
| Forward/reverse reuse shifts | 10.046 ms | 9.911 ms |
| Reservoir gather | 3.048 ms | 3.044 ms |
| Fresh tracing | 4.005 ms | 4.007 ms |
| Reservoir initialization | 3.671 ms | 3.674 ms |
| Guidance refresh | 0.973 ms | 0.567 ms |

GPU substage timings are not the complete synchronized wall time. Ranked samples
are 120.212, 120.090, and 121.768 ms; Weighted samples are 96.736, 96.417, and
96.147 ms.

RankedPool pays almost the same rebuild cost with one or three rounds, then draws
cheaply from the same pools in each round. Weighted now enumerates once for all
rounds, but still calculates independent random keys and maintains an independent
sampler for every round. With one round it performs only one set of those updates.
Selection is still the dominant measured stage; the internal key, heap, and
enumeration costs were not separately profiled in this comparison.

Both trace 11,059,200 fresh paths. Final-frame forward/reverse reuse shift counts
are 44,141,653 / 44,213,334 for RankedPool and 44,156,748 / 44,213,334 for Weighted.
Ranked rebuilds 4,813,419 changed pools and retains 6,245,781 pools in the last
frame. Weighted resamples every target using the frame's seed. Its selected-ID
buffer is 265,420,800 bytes (253.125 MiB) for one round, plus 132,710,400 bytes of
guidance. Ranked guidance plus pool storage is 1,282,867,200 bytes.

Both raw HDR captures passed native dimensions, finite, nonnegative, and nonblank
checks. Source/deployed shaders match and both processes exited. No shader changes
or correctness suite reruns were needed. The benchmark harness now accepts
`run_deep_profile.py --rounds 1`; its default remains three. The reports' `exactHDR`
field is a self-baseline check in these standalone runs, not equality between the
two selection policies.

Evidence:

- RankedPool: `build/lf-deep-profile/20260927T235339Z/`.
- Weighted: `build/lf-deep-profile/20260927T235421Z/`.
- Three-round references: [RANKED_POOL_HEAP.md](RANKED_POOL_HEAP.md) and
  [WEIGHTED_SHARED_ROUNDS.md](WEIGHTED_SHARED_ROUNDS.md).

Reproduce from the Falcor root:

```text
python tests/light_field/run_deep_profile.py profile --joint-selection RankedPool --rounds 1 --camera-step 0.00025 --frames 3
python tests/light_field/run_deep_profile.py profile --joint-selection Weighted --rounds 1 --camera-step 0.00025 --frames 3
```

# Weighted selection: shared traversal across rounds

With `jointNeighborSelection="Weighted"` and repurposing OFF, candidate enumeration
and singleton geometry scoring now run once per frame for all reuse rounds. Each
round retains its own original random keys and weighted sampler. This is automatic;
there is no new configuration flag. Repurposing ON retains the general per-round
group path. The default selection policy remains `RankedPool`.

## Implementation and preservation

`LFNeighbors.slang` specializes singleton groups, where group ID equals target ID.
It avoids member traversal and the representative-member test, and reuses the
support-test distance for the geometry score. One candidate traversal feeds all
rounds' independent bounded heaps. It preserves the fresh round's multiply/divide
by the owning-channel anchor mass, including its FP32 rounding; later rounds use
the existing unit-mass score. Unequal anchor weights therefore preserve the old
keys as well as the mathematical distribution.

`preselectWeightedNeighbors` writes selected IDs in round-major order before the
reuse rounds execute. Each normal selection dispatch then loads its round's IDs.
Every requested slot, including invalid padding, is overwritten each frame.
Choices are regenerated with each frame seed; they are not retained across frames.
Only geometry selection is shared: source reservoirs remain immutable within
each round, and each round still imports its intended source bank. Member RNG,
transport, temporal reuse, and estimator weights are unchanged.

The buffer contains only selected IDs, not every enumerated candidate. Its size is
`targetCount * requestedNeighbors * rounds * sizeof(uint32_t)`. Resource preparation
checks 32-bit element addressing and resizes with the configuration.

## Matched native measurement

RTX PRO 6000 Blackwell, D3D12, 1440x2560 interlaced Cornell, Gaussian filter,
repurposing OFF, Reconnection, Direct scheduling, six joint neighbors and three
rounds, support radii 8 pixels / 4 views, three-bounce limits, temporal OFF.
Horizontal camera motion is 0.00025 per frame. Both runs use the identical options,
seed sequence, six warmups, three measured frames, stage profiling, and synchronized
wall-time measurement. This is a short diagnostic comparison, not a static-camera
or uninstrumented timing claim.

| Measurement | Before | After |
| --- | ---: | ---: |
| Whole-frame synchronized wall | 340.278 ms | 239.736 ms |
| Candidate enumeration, scoring, and weighted sampling | 282.120 ms | 183.489 ms |
| Loading preselected neighbors | included above | 2.424 ms |
| Total neighbor selection | 282.120 ms | 185.913 ms |
| Forward/reverse reuse shifts | 31.427 ms | 29.940 ms |
| Reservoir gather | 9.355 ms | 9.129 ms |
| Fresh tracing | 4.131 ms | 4.037 ms |
| Guidance refresh | 0.567 ms | 0.569 ms |

Frame time decreases by **29.55%**, or 100.542 ms. The measured after samples are
238.507, 239.845, and 240.857 ms. Selection remains the dominant cost: although
enumeration and scoring are shared, random-key calculation and sampler updates
still execute independently for each round. These internals were not separately
timed in this change. Weighted remains slower than the matched optimized ranked
mode's 152.445 ms; see [RANKED_POOL_HEAP.md](RANKED_POOL_HEAP.md).

The tradeoff is **796,262,400 bytes (759.375 MiB)** of selected-ID storage. Guidance
still occupies 132,710,400 bytes, for a combined 928,972,800 bytes. Reuse scratch,
forward-result storage, queue capacity, and reservoir-bank sizes are unchanged.
There are 43 additional batched preselection dispatches (619 reuse dispatches
total, previously 576), with no new blocking submissions.

## Focused validation

- Release `PathTracer` and `FalcorTest` build passed.
- New `LightFieldWeightedRounds` GPU test compares the optimized shared traversal
  against the original separate-round traversal. Every selected ID and downstream
  RNG state matches exactly for 1, 3, and 8 rounds; 1, 6, and 8 requested neighbors;
  all RGB channels; unequal anchor masses; view reversal; cached/direct coordinates;
  partial panels; native-width/height strips; miss guidance; and indexed fallback.
- Existing `LightFieldWeightedNeighborSampling` and `LightFieldAnalyticJointPool`
  GPU tests passed. No tolerances changed.
- Native raw HDR is bit-for-bit identical to the pre-change Weighted capture:
  maximum and mean difference are zero. Fresh-path and forward/reverse shift counts
  match exactly (11,059,200; 155,496,106; and 155,551,648 respectively).
- Source/deployed shader hashes match, and render/test processes were cleaned up.

Evidence is in `build/lf-weighted-rounds/20260927T233017Z/` (build/test logs,
pre-change source snapshots, and `verification.json`) and
`build/lf-deep-profile/20260927T233545Z/` (native configuration, timing, counters,
provenance, and HDR). The baseline is `build/lf-deep-profile/20260927T231055Z/`.
No quilt or broad transport/convergence campaign was repeated. The older
Reservoir-Splatting checkout was not modified.

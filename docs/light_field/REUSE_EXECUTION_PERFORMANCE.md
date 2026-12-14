# LF reuse execution optimization — 2026-09-27

Subsequently, Direct was made the default for LF reuse, including repurposing ON.
The Auto default described below is historical; see
[REPURPOSING_PERFORMANCE.md](REPURPOSING_PERFORMANCE.md) for the follow-up measurements.

The retained implementation measures **59.9031 ms/frame** without profiling,
versus the previous FP32 baseline of **66.0676 ms** (9.3% less time). This is a
short matched native D3D12 run, not a new benchmark campaign. The historical
Reservoir-Splatting result is 66.625 ms; it was not rerun or modified here.

## Retained changes

- `reuseSchedule=Auto` selects Direct for interlaced repurposing-OFF and Compact
  otherwise. Explicit Compact, Direct, and Fused remain available.
- Direct derives candidate-pair and direction indices from the dispatch index.
  It skips inactive proposals early, eliminating same-frame reuse queue traffic,
  counter clears, and compaction atomics. Initial repurposing and temporal reuse
  retain their queues and existing record formats.
- Compact/Fused build four-byte pair/direction queue tokens inside selection,
  replacing a separate queue pass and sixteen-byte reuse work items.
- Singleton selection maps group IDs directly to target IDs, skips group/anchor
  fetches and categorical arithmetic, and preserves the member-draw RNG advance.
- Ranked joint pools store their valid count beside the 25 IDs. Selection retains
  the original randomized subset algorithm. Reverse shifts write only the reverse
  target-density component of the candidate record.
- Forward results remain twenty bytes. Forward-shift/gather fusion was retested
  with the current FP32 kernels but was slower than Direct, so it is optional.

No estimator weights, transport kernels, temporal policy, random sequence,
precision policy, or validation tolerances changed. Precise interlace calibration
is retained. The known FP32 recursive-glass risk remains documented in
[FP32_PERFORMANCE.md](FP32_PERFORMANCE.md).

## Matched workload and measurements

1440 x 2560 DirectInterlaced, Gaussian, repurposing OFF, temporal OFF, Cornell,
Reconnection, three equal bounce limits, six joint candidates over three rounds,
cached pool of 25, 8-pixel/4-view support, 18.409167 mm reversed calibration.
11,059,200 fresh paths per frame. D3D12 on RTX PRO 6000 Blackwell Workstation,
driver 596.71. Six warmup frames after initialization and five measured frames,
same seeds and synchronized wall timing as the saved baseline.

| Execution | Profiling | Mean frame ms |
| --- | --- | ---: |
| Previous FP32 Compact | Off | 66.0676 |
| Current Auto / Direct | Off | **59.9031** |
| Previous FP32 Compact | Stage timers | 68.3159 |
| Previous FP32 Fused retest | Stage timers | 69.3879 |
| Current Compact | Stage timers | 67.3046 |
| Current Fused | Stage timers | 67.7790 |
| Current Direct before redundant counter-clear removal | Stage timers | 61.6512 |

The final clean samples were 59.1834, 59.9233, 61.2990, 59.7804, and
59.3292 ms (median 59.7804). Profiling changes overhead; compare clean to clean.
The gain does not establish a general 1.4x speedup across LF modes or scenes.

Same-frame reuse dispatches drop from 768 to 576. Direct's instrumented selection,
shift, and gather costs were 7.480, 30.200, and 9.105 ms respectively; total reuse
was 47.226 ms versus 53.317 ms previously. Shift cost itself did not decrease;
removing queue work produced the main gain.

Queue allocation drops from 33,546,244 to 4,194,308 bytes, with the remaining
allocation reserved for anchor/temporal work. Forward results remain 20,966,400
bytes, total reuse scratch 37,739,616 bytes, and reservoir banks 4,246,732,800
bytes. Cached valid counts increase the joint cache from 1,194,393,600 to
1,238,630,400 bytes. Thus these allocations have a **net increase of 14,884,864
bytes** despite lower queue traffic. Scratch remains bounded by batching.

## Focused verification

- Release PathTracer build passed.
- Retained Compact, Fused, and Direct instrumented runs produced bit-identical
  native raw HDR and identical transport counters against the previous Compact
  run. Only memory/dispatch statistics differ.
- Final clean Auto is bit-identical to the previous clean native output, finite
  and nonblank, with identical transport counters: 155,354,341 forward and
  155,451,083 reverse attempts in the captured frame.
- D3D12 `JointSpatioAngular` passed with Hybrid, unequal anchor weights [1,3,7],
  repurposing ON, three rounds and temporal reuse (Auto selects Compact).
- D3D12 `recursive-glass` passed its twelve frames, with repurposing OFF and
  temporal reuse (Auto selects Direct). Strict transport failure counters were
  zero in both focused cases; thresholds were unchanged.
- All 64 checked deployed shaders match source bytes. Binary hashes were saved;
  render processes exited and were reaped. The reference checkout was untouched.
- No broad regression, convergence, quilt, or temporal-enabled native timing
  campaign was run for this iteration.

A sparse subset-fetch experiment changed candidates and was rejected. A stale
deployed copy initially contaminated a 56.0 ms clean timing; that result is
**invalid**. The validation provenance assertion caught it. The shader was
redeployed, timing and focused validation were rerun successfully, and the deep
profile runner now checks all LF/PathTracer shader bytes before substitutions.

Evidence relative to the repository root:

- Final clean: `build/lf-deep-profile/20260927T171505Z/` (report, raw HDR,
  frame times, provenance, process results and deployment restoration hashes).
- Previous clean: `build/lf-deep-profile/20260927T120519Z/clean/`.
- Final comparison/provenance: `build/lf-reuse-opt-verification.json`.
- Instrumented comparisons: `build/lf-reuse-opt-baseline/native-comparisons.json`.
- Focused cases: `build/lf-validation/reuse-opt-corrected-20260927/`.
- Build: `build/lf-reuse-opt-final-build.log`.

Native instrumented runs are under `build/lf-benchmarks/`, with timestamp prefixes
`20260927T165823Z` (original Fused), `20260927T170119Z` (Compact),
`20260927T170151Z` (Fused), and `20260927T170402Z` (Direct). The Compact run's
original summary assertion rejected its changed dispatch count; independent HDR
and transport-counter comparisons passed, and the comparison harness now excludes
dispatch statistics alongside memory statistics without relaxing transport checks.

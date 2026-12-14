# Multiple initial LF path trees

LF ReSTIR `samplesPerPixel` supports 1–32, default 1. The setting controls fresh
trees per canonical anchor before repurposing, temporal reuse, and spatial/angular
reuse. Repurposing OFF has one anchor per subpixel; ON has one per group. The
existing `lightFieldOptions.rounds` is independent. See [configuration](CONFIGURATION.md#initial-path-trees-and-reuse-rounds).

The minimal-payload scheduler streams trees serially into the same fresh reservoir.
Initial RIS uses the shared-RGB target. Only an accepted tree replaces its camera
filter sample, together with the existing replay seed and transport data. After
the last tree, normalization divides the accumulated weight by the number of
trees (including empty trees) and the selected shared target. The output has
unit proposal confidence. Owning-channel normalization and later-round policy
continue to be handled by the existing LF initialization/reuse passes.

There is no per-tree reservoir allocation and no repeated reuse pipeline per
initial tree. Conventional LF PT can use up to 128 samples, averaged directly;
the ordinary non-LF 16-sample limit is unchanged.

## Focused validation

Built PathTracer and FalcorTest; tested on D3D12 / RTX PRO 6000 Blackwell.

- `LightFieldInitialTrees`: 1, 2, 16 and 32 trees; constant contributions,
  empty trees, all-empty reservoirs, unequal mixed-measure source densities,
  colored RIS means, and selected filter/target/replay metadata. Passed.
- Existing `LightFieldCategoricalEstimator` and `LightFieldReuseEstimator`: passed.
- Eight small render probes: one-tree regression, 32-tree generation only,
  Hybrid + Gaussian three-round reuse, Reconnection + Point three-round reuse,
  random-anchor repurposing, temporal reuse, environment/glass/glossy scene, and
  unit green emitter. All passed, including enabled identity, inverse, repeated
  identity, reuse identity/inverse, and rejected-connection checks.
- Unit emitter maximum green error: `1.1920928955078125e-7`; red/blue exactly zero.
- Small one-tree versus 32-tree three-round probes: fresh count 6,144 versus
  196,608; reservoir bytes, scratch bytes, queue bytes and reuse dispatch counts
  identical. Repurposing ON traced `2,495 * 32 = 79,840` trees.
- Native 1440×2560, repurposing OFF, Gaussian, Hybrid, PrunedRace, three rounds,
  temporal OFF: two frames, each tracing `11,059,200 * 32 = 353,894,400` trees.
  HDR finite, nonnegative and nonblank; effective setting confirmed as 32.
  Reservoir banks: 4,246,732,800 bytes; reuse scratch: 37,739,616 bytes.
  Native transport diagnostic counters were disabled; transport gates ran in
  the small probes. Source/deployed shader hashes verified; all processes reaped.

Evidence directories relative to the Falcor checkout:

- `build/lf-initial-trees/20260929T024501Z/`: small probes, unit-test/build logs,
  count/storage comparison and emitter check.
- `build/lf-initial-trees/20260929T025038Z/`: native smoke test.

The eight-seed, 32-tree versus time-matched PT campaign is specified in
[GRIS_32_TREE_EQUAL_TIME_PROTOCOL.md](GRIS_32_TREE_EQUAL_TIME_PROTOCOL.md) and
implemented by `tests/light_field/gris_32_tree_equal_time.py`. Its run output
defaults to `D:\Falcor9-Benchmarks\gris_32tree_equal_time`.

Reproduce small probes with `tests/light_field/run_initial_trees.py`; use
`--native --case native` for the native case. This is focused validation, not a
new convergence or performance campaign. The existing FP32 transport limitations
remain; the separate recursive-glass acceptance configuration was not rerun.

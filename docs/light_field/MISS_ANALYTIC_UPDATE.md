# Analytic handling of nominal miss rays — 2026-09-27

The common background-ray case now stays in the analytic builder. Nominal geometry
guidance carries an explicit miss flag, and misses bypass the `gamma > 1.25`
cutoff that previously sent every background target in Cornell through indexed
search. The actual expanded gamma, row/period bounds, endpoint padding, precise
calibration, support predicate, complete-group scoring and top-25 ordering remain
unchanged. Zero inverse depth and its convergence-dependent shear are preserved.

`depthGuidance()` returns `(horizontalShear, nominalMiss)`. The existing float2
guidance buffer stores those values without increasing allocation. Both cached
and uncached joint-pool paths pass the miss flag explicitly; the second component
is never used as vertical shear. `depthShear()` retains its previous geometric
interface for other callers. Actual geometry hits retain the existing cutoff.
The separate unsupported-domain, nonfinite, degenerate-quadratic and rawError
guards remain in place; this update removes the expansion-size fallback for the
valid nominal-miss case, not numerical handling for arbitrary invalid inputs.

## Focused checks

- D3D12 `LightFieldAnalyticJointPool` passed. The existing exhaustive/indexed
  comparison now additionally exercises miss-tagged shear +/-57.272953 and values
  around the native cutoff, across all existing dimensions, view reversal,
  repurposing modes, unequal anchor weights, selected slots and RNG advancement.
  Log: `build/lf-miss-analytic-oracle.log`.
- Native diagnostic reports **zero actual fallback targets**, including zero
  miss fallbacks, where the historical cutoff selected 1,426,849 targets.
- 11,212 nonempty production analytic miss pools match indexed pools bit-for-bit
  in count, ordered IDs and scores. Coverage includes all three channels, panel
  edges and phase wraps. These use the production miss-aware function rather than
  the earlier unchecked diagnostic copy.
- Native moving-camera raw HDR is **bit-identical** to the prior implementation.

No broad transport, quilt, convergence or unrelated benchmark suite was run.

## Native moving-camera timing

1440x2560 interlaced Cornell, repurposing ON/random-anchor ShiftedWarp, equal anchor
weights, Reconnection, Direct, J6 x 3, spatial/angular radii 8/4, temporal OFF,
0.00025 horizontal world-unit motion per frame. Initial frame and six warmups are
excluded; three frames are measured with the same stage profiler as the reference.

| Measurement | Previous | Miss-aware analytic |
| --- | ---: | ---: |
| Complete synchronized frame | 2172.245 ms | 923.416 ms |
| GPU candidate-pool construction | 2091.676 ms | 857.696 ms |
| GPU guidance trace | 0.294 ms | 0.293 ms |

The complete frame is 2.35x faster (57.5% less time). This still costs roughly
0.92 seconds when the camera moves and the cache rebuilds; it is not the roughly
60 ms cached static-camera case. The remaining analytic enumeration, calibration,
scoring and ranking are still substantial. No fixed-camera speedup is claimed.

## Evidence and reproduction

- Previous moving capture: `build/lf-deep-profile/20260927T201202Z/profile/`.
- Updated moving capture: `build/lf-deep-profile/20260927T212113Z/profile/`.
- Native pool/guard check: `build/lf-fallback-investigation/20260927T212237Z/`.
  `analysis.json` records `productionMissFix`; `actual-reason` records current
  guard decisions while `reason` preserves the historical classification for
  comparison. Captured fields are diagnostics, not radiance.

```text
FalcorTest --device-type d3d12 --test-case LightFieldAnalyticJointPool
python tests/light_field/run_deep_profile.py profile --repurposing --camera-step 0.00025 --frames 3 --baseline-directory build/lf-deep-profile/20260927T201202Z/profile
python tests/light_field/investigate_joint_fallback.py
python tests/light_field/analyze_joint_fallback.py <capture directory>
```

The older reference checkout was unchanged. Diagnostic deployment changes were
restored to the updated production shaders and checked byte-for-byte against
source. All test/render processes exited.

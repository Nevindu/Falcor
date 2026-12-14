# EPI post-selection normal/depth gate

Set `lightFieldOptions.epiGeometryGate = True` to apply the same geometry
rejection as the single-view-style LF gated disk. The default is `False`.

The option currently requires Point DirectInterlaced EPI, repurposing disabled,
and `epiCompatibilityAlpha = 0`. It does not replace compatibility weighting:
it rejects proposals after the existing EPI selection, without changing the
candidate pool, race keys, selected order or number of proposal attempts.
Rejected slots remain invalid; there is no refill.

For valid primary hits, a selected source passes when:

```
dot(target.shadingNormal, source.shadingNormal) >= 0.5
abs(source.radialDepth - target.radialDepth) < 0.1 * target.radialDepth
```

Both radial depths are distances from the common central camera position.
Primary misses fail the gate. The shared `lfSingleViewGeometry()` function is
used by both EPI and disk. Position and shading normal are saved by initial
tracing at sample index zero; the gate does not trace an additional ray.

The existing gather remains unchanged: pairwise MIS and normalization use the
retained valid source count, and zero valid sources preserve the central
reservoir. The configured proposal count remains fixed. Geometry buffer writes
and reads add cost even though no extra primary rays are traced.

The native Cornell comparison is explicitly invoked with:

```
python tests/light_field/benchmark_epi_geometry_gate.py all
```

It compares original EPI, gated EPI and gated disk at a 69.696 mm baseline,
Continuous mode, four trees, two rounds and six proposals. It reuses the verified
32,768-SPP reference from the preceding study, verifies original-control image
parity, measures fresh timing, and captures selected IDs for an exact rejection
oracle. It does not render a new matched-PT sweep. Results are written under
`build/lf-epi-geometry-gate/20261021-69p696mm`.

`analyze_epi_gate_effect.py all` additionally checks that saving primary geometry
with rejection suppressed leaves the original EPI images bitwise unchanged, and
scores the predefined surface-discontinuity masks from the prior analysis.

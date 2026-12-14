# What triggers analytic joint-search fallback — 2026-09-27

**Every fallback in the measured Cornell scene is a nominal primary ray that
misses geometry. No geometry-hit target falls back.** These are ordinary background
rays, not rare observed precision failures.

The capture matches the previous native investigation: 1440x2560 interlaced,
repurposing ON with random anchors and equal weights, Reconnection, Direct,
spatial radius 8 pixels, angular radius 4 views, J6 x 3, temporal OFF. The camera
is translated +0.0015 horizontally, matching the earlier counter capture.

## Native classification

| Nominal LF ray category | Targets | Fallback targets |
| --- | ---: | ---: |
| Misses scene geometry | 1,426,849 | 1,426,849 (100%) |
| Hits geometry | 9,632,351 | 0 |
| Total | 11,059,200 | 1,426,849 (12.9019%) |

The fallback count exactly reproduces the earlier independent counter probe.
Channel counts are R 475,613, G 475,640, B 475,596. All eight geometry instances
have zero fallbacks. The [diagnostic map](../../build/lf-fallback-investigation/20260927T211356Z/fallback-map.png)
shows background bands above/below the box and smaller corner regions. Each pixel
averages the classification of its three physical LF targets.

The geometry guidance uses nominal LF rays, regardless of Gaussian filter jitter
on traced transport paths. Its guard decision does not depend on repurposing or
material type; changing repurposing can change fallback search cost through the
group representation, but does not directly change this condition.

## Why a miss triggers the guard

`LFNeighborhood::depthShear()` defines inverse depth as zero when a ray misses.
For this camera, the horizontal shear is approximately:

```text
alpha = 68.72754 * (1 / 1.2 - inverseDepth)    [pixels per view]
```

The 1.2 is the convergence distance. Therefore every miss has the same finite,
well-defined shear: **57.272953 pixels/view**. Infinity does not enter shader
arithmetic; zero inverse depth represents it.

For the native dimensions and calibration, the conservative broad-phase guard is:

```text
rawError = 0.0005683321
viewError = 0.07514572 views
gamma = 1.0191399 + 0.0094089507 * abs(alpha)
fallback if gamma > 1.25
```

All misses produce **gamma = 1.5580183**. The guard begins rejecting at
**abs(alpha) approximately 24.5362**, so every miss exceeds it comfortably.
The CPU reconstruction of this formula matches captured GPU gamma to within
1.2e-7. This is not marginal rounding around the threshold: no captured target
lies within one pixel/view of it.

`gamma` expands a conservative search bound; 1.558 is **not** a measured 55.8%
rendering error. The bound uses whole-panel coordinate magnitudes and magnifies
view uncertainty by shear. It does not inspect whether a specific ray actually
lost a valid candidate.

## Other conditions that can trigger it

With this camera, calibration and neighborhood radii, the same shear threshold
corresponds approximately to positive camera-axis depth **below 0.8401** or
**above 2.0994** in scene units. These are algebraic predictions, not additional
rendered scene tests. Cornell's captured hit depths span **0.9200–1.4750**, so
none reaches either boundary. Invalid or very small nonpositive/near-zero depth
also takes the zero-inverse-depth branch in the existing guidance code.

Smaller neighborhoods make the relative uncertainty bound stricter. Holding the
captured rays fixed, the guard-only predictions are:

| Spatial radius | Approximate shear cutoff | Predicted fallback targets |
| --- | ---: | ---: |
| 4 | 12.250 | 2,248,061 |
| 8 (measured configuration) | 24.536 | 1,426,849 |
| 16 | 49.109 | 1,426,849 |
| 32 | 98.254 | 0 |

These predictions do not recommend changing the neighborhood: that changes the
selection policy and search workload. Other calibration/dimension values also
change the bound, even when local geometry is unchanged.

The source has separate fallback gates for non-interlaced representation,
nonzero vertical shear, nonfinite or extreme horizontal shear, unsupported
radius/calibration/dimension ranges, degenerate quadratic coefficient, nonfinite
gamma and rawError > 0.01. None of those explains this capture: every fallback
is the ordinary gamma > 1.25 case.

## Does bypassing this cutoff produce wrong pools here?

A diagnostic-only copy of the analytic builder removed **only** `gamma > 1.25`
from the exit condition. It retained the computed inflated gamma, interval
padding, precise calibration, support checks, complete-group scores, all other
guards and top-25 ordering. It was compared directly against the indexed builder
on the native group/index data.

- 11,212 fallback targets checked; **zero differences** in pool count, ordered
  group IDs or bit patterns of scores.
- Every checked pool was nonempty (1–25 groups); median 25.
- R/G/B coverage: 3,734 / 3,739 / 3,739.
- 10,753 checks on panel edges, 122 near phase boundaries; categories overlap.
- All eight actual forward-versus-ideal phase-wrap crossings inside the fallback
  region were included and passed.

Selection includes every fallback target on the panel boundary, every fallback
target with abs(continuousView) > 32.997, and fallback IDs divisible by 4096.
This is deliberate edge coverage, not a random convergence study. It validates
the retained top-25 pools at those inputs, not every lower-ranked candidate or
every possible calibration/shear. All actual fallback rays in this scene have
the same shear, so arbitrary near/far finite-depth cases remain untested.

As an additional diagnostic, the maximum circular difference between captured
GPU calibrated views and ideal continuous phase (using the same FP32 calibration
constants) is **0.0027823 views**. The view-error allowance is **0.0751457**, about
27 times larger. Circular distance is used only to report phase error; actual
wrap support still requires the builder's overlapping period treatment. This
comparison is not a proof of the full interval-arithmetic bound, which also
includes quadratic and endpoint calculations.

The evidence supports investigating a tighter validated bound or a dedicated
conservative miss-ray branch. It does **not** justify deleting all numeric guards,
zeroing miss-ray shear, or skipping miss reservoirs: miss rays can carry reusable
environment paths in other scenes.

## Reproduction and artifacts

```text
python tests/light_field/investigate_joint_fallback.py
python tests/light_field/analyze_joint_fallback.py <printed capture directory>
```

Accepted expanded capture:
`build/lf-fallback-investigation/20260927T211356Z/`.
Its `analysis.json`, seven diagnostic EXRs, `fallback-map.png`, generated shaders,
runner/analyzer snapshots, configuration, provenance and process/restoration
records are retained. EXRs are scalar-per-target diagnostics, **not radiance**.
The pool-errors plane packs `32 * mismatchCount + poolCount`; -1 means untested.

The preceding capture at `20260927T211110Z` established classification and checked
347 pools before adding pool-count/edge coverage. Its pool-errors plane used the
earlier errors-only format and must not be decoded with the final analyzer.
An initial missing-import compilation failure was repaired in the diagnostic
shader; no failed-run data enters these results.

Only deployed diagnostic shaders were temporarily modified. Production source
and the older reference checkout were not changed. Original shader bytes were
restored and verified against source, and all renderer processes exited. No broad
transport/quilt/convergence test suite or performance campaign was run.

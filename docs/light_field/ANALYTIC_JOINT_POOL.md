# Continuous analytic joint-pool builder — 2026-09-27

The subsequent [static-camera comparison](STATIC_JOINT_POOL_COMPARISON.md) measured
60.43 ms/frame Indexed versus 60.63 ms Analytic: effectively equal once cached.

`lightFieldOptions.jointPoolBuilder` now defaults to `Analytic`; `Indexed` retains
the previous builder for comparison. This changes discovery of groups for the
cached interlaced joint pool. It does not change the cache format, candidate RNG,
source-member resolution, categorical correction, or path/reservoir estimator.
Direct remains the default reuse execution schedule.

Nominal miss rays now bypass the conservative `gamma > 1.25` cutoff while retaining
the full computed interval expansion. The guidance cache explicitly carries the
hit/miss classification alongside horizontal shear. See
[MISS_ANALYTIC_UPDATE.md](MISS_ANALYTIC_UPDATE.md) for focused validation and native
moving-camera timing after this change.

## Implementation

`LFNeighborhood.buildJointPoolAnalytic()` in `LFNeighbors.slang` uses the integer
subpixel address n = 3x+c and continuous signed view coordinates. On each row and
lenticular period, u-u0 = a(n-n0)+D. Substituting this affine mapping into the
existing depth-sheared elliptical support yields a quadratic inequality. Its
completed-square solution intersects the row projection, period and panel bounds.
The aligned EPI slope remains nonsingular because the angular quadratic term is
positive. View differences never wrap.

Conservative intervals enumerate candidate addresses. The actual calibrated
forward mapping and existing member predicate reject false positives. Candidate
group IDs stream into the bounded 25-entry pool; no per-target map, set or expanded
candidate array is allocated. Full pools reject candidates below their worst entry
before a combined duplicate/insertion scan. The former pre-score duplicate scan
has been removed.

Every group score still calls the original `score()` function over **all** group
members. Out-of-support members contribute zero to the numerator but retain their
weight in the denominator. Fresh/later weighting policies, exact score/ID tie
breaking, and randomized subset ordering are unchanged.

The analytic builder also preserves the old index's group eligibility: the group
view must be in the old view window, and at least one member's cell must be visited
by the old search. This is checked independently of the member that discovered
the group. Thus this optimization does not silently fix or widen the historical
search support. Exhaustive test scoring applies this compatibility predicate;
unrestricted-ellipse completeness is not claimed.

## Floating-point enclosure and fallback

Transport remains FP32, and calibrated phase/view arithmetic retains its existing
precise implementation. The analytic broad phase uses FP32 throughout:

- Error allowances use 32 binary32 unit roundoffs and magnitudes before
  cancellation across the panel, tilted rows, offset and period division.
- Both actual mapping error and analytic coefficient formation are covered by
  the view allowance. The normalized support is expanded using the triangle
  inequality, including amplification by absolute disparity and the original
  `r2 <= 1 + 1e-6` acceptance threshold.
- Period intervals overlap to cover phase-boundary rounding. Row and integer
  endpoint ranges expand outward; endpoints include a two-subpixel guard plus
  a magnitude-dependent arithmetic allowance.
- The completed-square residual gets an uncertainty allowance. Ambiguous
  tangencies expand instead of discarding a branch. There is no division by the
  potentially zero aligned-slope coefficient.

The indexed builder is used if the broad phase falls outside its guarded domain:
non-interlaced input or vertical shear, nonfinite/higher-than-4096 horizontal
shear magnitude, spatial radius outside [0.25,4096], period outside [1,4096], more
than 4096 views, frame dimensions above 65536, invalid/near-zero quadratic
coefficient, unwrapped-phase allowance above 0.01, or normalized radius expansion
above 1.25. These are broad-phase eligibility limits, not new renderer restrictions.
No transport tolerance is relaxed, and the final score always uses the original
support predicate. The numeric tests below are empirical evidence for the compiled
D3D12 implementation, not a formal proof for every backend and calibration.

## Focused validation

- Release PathTracer and FalcorTest builds passed.
- `LightFieldAnalyticJointPool` passed on D3D12: 1,536 queries across 65x17,
  1440x3 and 13x2560 panels, repurposing ON/OFF and both view signs. Queries vary
  target/channel, radii, fresh/later policies with [1,3,7] weights, positive/negative
  disparity, the aligned slope, and fallback conditions. Analytic top-25 IDs and
  score bits match exhaustive complete-group scoring and the independently
  traversed indexed builder. Selected slots and subsequent RNG state also match.
- Native moving-camera final HDR is bit-identical to Indexed. Every reported
  counter, including fresh paths, initial shifts, reuse attempts, cache rebuilds,
  dispatches and memory, matches the reference capture.
- The focused `JointSpatioAngular` transport case passed: Hybrid, Gaussian,
  random-anchor repurposing, [1,3,7] weights, three rounds and temporal reuse.
- No broad regression, quilt or convergence campaign was run for this change.

## Moving-camera measurement

1440x2560 DirectInterlaced Gaussian Cornell, D3D12, RTX PRO 6000 Blackwell,
Reconnection, three equal bounce limits, random-anchor repurposing ON, equal RGB
anchor weights, J6 over three rounds, temporal OFF, 18.409167 mm reversed profile.
Horizontal translation is 0.00025 world units per frame. Both use Direct scheduling.
Six warmup frames after initialization, three measured frames, stage profiling ON.

| Measurement | Indexed | Analytic |
| --- | ---: | ---: |
| Synchronized wall frame | 3057.663 ms | 2172.245 ms |
| GPU joint cache build | 2966.956 ms | 2091.972 ms |
| GPU depth guidance | 0.294 ms | 0.294 ms |
| GPU pool candidate search/build | 2966.660 ms | 2091.676 ms |
| GPU subsequent S/A reuse | 49.580 ms | 49.398 ms |

This is **29.0% less wall frame time**, approximately a 1.41x speedup, with 29.5%
less pool search time. Every frame rebuilds its pool; the capture records eleven
builds across initialization, warmup, measurement and the profiler-drain frame.
This remains far from interactive: preserving exhaustive eligible-group scoring
and the ranked pool still costs seconds at native resolution. The earlier roughly
60 ms stationary-camera timings amortized the cache build and are not moving-camera
performance. No stationary-frame speedup is claimed for this implementation.

Memory is unchanged: joint cache/guidance 1,238,630,400 bytes, reuse scratch
37,739,616 bytes, and queue storage 4,194,308 bytes. The ranked pool remains shared
by all three rounds within a frame and persists across frames only while valid.

## Evidence and reproduction

- Indexed native moving run: `build/lf-deep-profile/20260927T200829Z/`.
- Final analytic native moving run: `build/lf-deep-profile/20260927T201202Z/`.
- GPU oracle: `build/lf-analytic-oracle-final.log`.
- Focused transport: `build/lf-validation/analytic-joint-20260927/`.
- Build logs: `build/lf-analytic-build.log`, `build/lf-analytic-test-build.log`.

```text
FalcorTest --device-type d3d12 --test-case LightFieldAnalyticJointPool
python tests/light_field/run_deep_profile.py profile --joint-builder Indexed --camera-step 0.00025 --repurposing --frames 3
python tests/light_field/run_deep_profile.py profile --joint-builder Analytic --camera-step 0.00025 --repurposing --frames 3 --baseline-directory <indexed-run>/profile
```

The reference Reservoir-Splatting checkout was not modified. The render drivers
retain configurations, shader/binary provenance, frame times, raw HDR and process
exit/restoration records. Development's first analytic capture at
`20260927T200939Z` was also equivalent; the final implementation additionally rejects
individual out-of-support addresses and avoids rescoring retained groups.

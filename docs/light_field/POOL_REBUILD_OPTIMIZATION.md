# Joint-pool rebuild optimization — 2026-09-27

Native moving-camera rendering improves from **923.416 to 292.489 ms/frame**
(3.16x faster, 68.3% less time). Candidate-pool construction improves from
**857.696 to 231.296 GPU ms**. This is a cache-rebuilding measurement, not the
roughly 60 ms static-camera measurement. The remaining rebuild is still substantial.

## Changes

1. **Reuse exact calibrated coordinates.** The guidance pass stores each target's
   calibrated continuous view alongside horizontal shear and nominal-miss status.
   `coordinate()` reads that value during cached neighbor search and group scoring,
   while reconstructing x/y with the original operation order. Calibration itself
   retains its precise FP64-assisted implementation. No approximate calibration or
   persistent camera-independent cache was introduced: the existing guidance build
   refreshes these coordinates whenever the joint cache rebuilds.
2. **Reduce address visits.** Each conservative quadratic interval is intersected
   with an independent necessary angular-support interval. Its bounds include the
   existing view-error allowance, support tolerance and an allowance for endpoint
   cancellation. It does not inherit the quadratic's fixed two-address pad.
   Period overlap still covers calibration wraps. Addresses already covered by the
   previous visited period interval are skipped; no monotonic ordering assumption
   about all intervals is required.
3. **Reduce pool scans.** The pre-score retained-group scan is removed. Insertion
   rejects a candidate below the full pool's worst entry immediately, then combines
   duplicate detection and insertion-position search in a single scan. Duplicate
   detection, score/ID tie breaking, sorted top-25 output and subset RNG are retained.

The extra angular interval uses the same period-specific continuous mapping:

```text
angularCenter = (period + 0.5 + reverseSign * targetView / viewCount) * lineCount - tiltedRowOffset
angularHalf = (angularRadius * 1.00001 + viewError) * lineCount / viewCount + endpointAllowance
```

Every supported member satisfies the angular component of the existing elliptical
predicate. The additional intersection rejects impossible addresses before group
lookup and calibrated support evaluation. The old quadratic inflation remains;
no existing conservative margin was globally reduced. Group scores still evaluate
all members with their original weights and denominator.

The guidance buffer changes from float2 to float3, adding **44,236,800 bytes
(42.1875 MiB)** at native panel resolution. Joint cache/guidance storage changes
from 1,238,630,400 to 1,282,867,200 bytes. Reuse scratch stays 37,739,616 bytes;
forward results stay 20,966,400 bytes. No target-by-neighbor allocation was added.
Guidance is written through its UAV in the guidance pass and read exclusively
through the shared SRV in the builder, avoiding simultaneous UAV/SRV access to
the same resource in that dispatch.

Uncached neighborhoods retain direct calibration. Non-interlaced coordinates also
retain their original calculation. Hit/miss classification and the previous
miss-aware gamma policy are unchanged.

## Focused validation

- D3D12 `LightFieldAnalyticJointPool` passes. It now creates the coordinate buffer
  on the GPU, alternates cached/direct analytic lookup and compares against direct-
  calibration indexed and exhaustive references. Existing dimensions, reversal,
  repurposing ON/OFF, unequal weights, fresh/later scoring, miss shears, ordered
  pools, subset slots and RNG advancement remain covered.
- Native moving-camera raw HDR is bit-identical to the previous miss-aware build.
  Fresh paths and forward/reverse reuse counts are identical.
- Native edge diagnostic compares 11,212 nonempty cached analytic miss pools
  against direct-calibration indexed pools, including all channels, panel edges
  and phase wraps. No pool differences or miss fallbacks were found.
- No transport tolerances changed. No broad quilt, transport, convergence or
  unrelated benchmark campaign was run.

This is empirical coverage of the guarded arithmetic, including actual native
phase boundaries; it is not a formal floating-point proof for every calibration.

## Timing and evidence

1440x2560 interlaced Cornell, random-anchor ShiftedWarp repurposing ON, equal
weights, Reconnection, Direct, J6 x 3, radii 8 pixels / 4 views, temporal OFF,
0.00025 horizontal motion each frame. Initial frame and six warmups excluded;
three measured frames with matched stage profiling and synchronous device waits.

| Measurement | Previous miss-aware build | Final optimized build |
| --- | ---: | ---: |
| Whole frame, synchronized wall | 923.416 ms | 292.489 ms |
| GPU candidate search | 857.696 ms | 231.296 ms |
| GPU guidance (now also writes calibrated view) | 0.293 ms | 0.570 ms |
| GPU spatial/angular reuse | 48.693 ms | 49.432 ms |

Final wall samples: 291.789, 292.581, 293.099 ms. These are focused short runs,
not a statistically independent multi-run performance campaign. No static-frame
speedup is claimed. Guidance cost increases slightly because it now computes
and stores the reusable coordinates; the much larger repeated work is removed
from candidate search.

- Baseline: `build/lf-deep-profile/20260927T212113Z/profile/`.
- Final accepted timing/HDR: `build/lf-deep-profile/20260927T215139Z/profile/`.
- Cached/direct/exhaustive oracle: `build/lf-pool-opt-cached-oracle.log`.
- Build logs: `build/lf-pool-opt-build.log`, `build/lf-pool-opt-test-build.log`.
- Native edge checks: `build/lf-fallback-investigation/20260927T215242Z/`.

Intermediate development runs measured 311.012 ms before adding the angular
intersection, then 293.298 ms before consolidating guidance reads through the
SRV. Final acceptance uses the final deployment above. Individual speedups from
coordinate caching versus scan changes were not isolated.

```text
FalcorTest --device-type d3d12 --test-case LightFieldAnalyticJointPool
python tests/light_field/run_deep_profile.py profile --repurposing --camera-step 0.00025 --frames 3 --baseline-directory build/lf-deep-profile/20260927T212113Z/profile
python tests/light_field/investigate_joint_fallback.py
python tests/light_field/analyze_joint_fallback.py <capture directory>
```

The older reference checkout was not modified. Diagnostic shaders are restored to
the current production bytes, with source/deployment provenance checks retained.

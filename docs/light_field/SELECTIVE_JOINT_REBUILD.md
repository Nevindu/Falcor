# Selective joint-pool rebuilding — 2026-09-27

The matched native moving-camera workload improves from **292.489 to 226.338
ms/frame** (22.6% less time). Candidate construction decreases from **231.296 to
166.034 GPU ms**. These are short, three-frame measurements after six warmups;
they do not establish static-camera performance or performance in other scenes.

## Implementation

When camera motion requests guidance refresh, compare the previous and current
`float3(shear, nominalMiss, calibratedView)` bit-for-bit. Both must be finite.
Equal guidance retains the target's ranked pool. One-ULP changes, signed-zero
differences and nonfinite values require rebuilding. No tolerance, depth
quantization or temporal approximation is used.

The existing global cache-valid flag gates reuse: configuration, dimensions,
calibration, scene transport, explicit resets and shader recompilation still force
full rebuilding. This matters because a pool also depends on other members'
calibration, grouping, neighborhood settings and scoring weights. Camera-only
reuse is safe because those inputs stay fixed, and camera geometry enters the
pool builder through the stored guidance. Transport shifts and per-frame random
subset selection are still evaluated normally.

The guidance pass marks changed targets in the high bit of each scoring variant's
existing pool-count slot. The builder skips unmarked targets and replaces marked
headers with a valid count. Unequal anchor weights can have separate fresh/later
variants; both are invalidated together. No per-target dirty allocation or CPU
readback is added. A 16-byte counter buffer records rebuilt, retained and retained
miss targets using wave-aggregated atomics. Readback happens only on an explicit
statistics request. On a fully skipped static frame, these three refresh counters
are zero; `jointCacheBuildsThisFrame == 0` identifies that case.

The analytic traversal also accepts a group proposal only from its first supported
member in fixed group order. It skips scoring when another supported member has
already been designated as the representative. This is independent of the random
anchor. The final group score still includes every member with its original weight
and denominator. Existing visibility, tie ordering and subset RNG remain unchanged.
This removes member-triggered duplicate scores; it does not promise that unusual
overlapping analytic intervals can never revisit the representative address.

## Results

1440 x 2560 DirectInterlaced Gaussian Cornell; random-anchor ShiftedWarp ON, equal
weights, Reconnection, Direct schedule, six joint neighbors and three rounds,
radii 8 pixels / 4 views, temporal OFF, horizontal step 0.00025 per frame.

| Stage | Previous | Selective rebuild + representative scoring |
| --- | ---: | ---: |
| Synchronized whole-frame wall time | 292.489 ms | 226.338 ms |
| GPU guidance | 0.570 ms | 0.968 ms |
| GPU candidate construction | 231.296 ms | 166.034 ms |
| GPU neighbor selection, all rounds | 9.698 ms | 9.361 ms |
| GPU forward/reverse shifts, all rounds | 30.415 ms | 30.262 ms |
| GPU gather, all rounds | 9.172 ms | 9.228 ms |

Wall samples: 226.374, 224.807, 227.833 ms. The final statistics frame retained
6,245,781 of 11,059,200 targets (**56.48%**), including 1,426,819 misses, and rebuilt
4,813,419. This percentage is a final-frame count, not an average over timed frames.
Raw HDR is bit-identical to the baseline. The two optimizations were measured
together; their individual contributions were not isolated. Guidance costs more
because it reads previous values, marks headers and counts outcomes. Candidate
construction still dominates. No moving-camera 60–66 ms claim is made.
Its current internal diagnostic breakdown is in
[SELECTIVE_BUILDER_PROFILE.md](SELECTIVE_BUILDER_PROFILE.md).

Joint cache/guidance remains 1,282,867,200 bytes; only the 16-byte diagnostic counter
buffer is added. Reuse scratch and forward-result allocations remain unchanged.

## Focused verification

- D3D12 `LightFieldAnalyticJointPool`: passes indexed and exhaustive complete-group
  references, ordered IDs and score bits, cached/direct coordinates, repurposing
  ON/OFF, unequal weights, reversal, miss shears, selected slots and RNG advancement.
  Exact guidance checks cover one-ULP changes in every component, signed zero,
  infinity and NaN.
- `run_selective_joint_cache.py`: compares every cached pool slot and count against
  a fresh build at 193 x 127, both unequal-weight scoring variants. It covers initial
  creation, static reuse, horizontal motion with partial retention, static after
  motion, explicit reset and radius invalidation. Diagnostic output is an error
  image, not radiance; all values must be zero. Deployed diagnostic shaders are
  restored in `finally`.
- Native moving-frame HDR matches the prior production build exactly. No broad
  quilt, transport or convergence suite was rerun, and no tolerance changed.

Evidence:

- Baseline: `build/lf-deep-profile/20260927T215139Z/profile/`.
- Native timing/HDR: `build/lf-deep-profile/20260927T220859Z/`.
- Oracle: `build/lf-selective-oracle.log`.
- Lifecycle comparison: `build/lf-selective-cache/20260927T221059Z/`.
- Build: `build/lf-selective-build.log`.

The older Reservoir-Splatting checkout remains untouched.

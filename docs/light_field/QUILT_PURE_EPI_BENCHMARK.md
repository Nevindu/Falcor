# Pure EPI quilt sampling and benchmark

`lightFieldOptions.quiltPureEPI=true` opts into angular-only proposals with
`neighbors="QuiltEPIDisk"`. The default remains false. It is rejected outside
Quilt mode. No interlaced selector or transport calculation changes.

Both selectors use six estimator slots. Pure EPI now samples across **all
calibrated views whose EPI projections are in bounds**, excluding the target
view. `quiltViewCount` and `spatialRadius` apply only to disk mode and do not
restrict Pure EPI. The Pure EPI UI hides these controls; a saved count of one
is accepted and ignored. At least two calibrated views are required.

For each pixel, the projected horizontal coordinate is linear in view index,
so the in-bounds views form one interval containing the target view. Two bounded
binary searches find its endpoints using the production address calculation.
This avoids division and FP32 half-pixel disagreements with a separately rounded
analytic bound. At 66 views there are at most twelve endpoint probes, with no
new rays, per-view visibility mask, or scan of all 66 views. Nonfinite shear
produces no donors. Signed, zero, reversed, and very large finite shears use the
same bounds predicate as donor lookup.

Pure EPI samples up to six eligible other views uniformly **without replacement**,
skipping a sorted list of previously chosen ranks. This uses at most six random
draws and bounded O(6^2) selection work. There is no angular stratification.
Each proposal addresses the nearest pixel on the target's nominal-depth EPI;
its row is unchanged. Six distinct in-bounds addresses are selected whenever
at least six eligible other views exist. Otherwise every available other view
is used once and the remaining slots are null, retaining the existing six-slot
pairwise MIS and canonical compensation. There is no same-view fallback,
visibility filtering, or selection based on radiance or transport success.

The disk x views sampler retains its original centered, endpoint-shifted
`quiltViewCount` window, stratified sampling, and RNG stream. Interlaced rendering,
transport, temporal reuse, and primary-emission separation are unchanged.

## Preregistered experiment

**Historical protocol:** The October 27 experiment below used the original
continuous-stratification Pure EPI selector, which could repeat views. Its saved
runtime, results, and measured duplicate rates remain valid for that version.
They are not measurements of either October 28 revision: the initial
without-replacement fixed-window implementation or the subsequent all-in-bounds
implementation. The historical view-count arms below must use their frozen
runtime; current Pure EPI ignores that disk-mode setting.

Focused current validation: `validate_quilt_inbounds_epi.py` prepares a frozen
before runtime, freezes the built after runtime, and runs image regressions,
strict transport checks, and native donor diagnostics. GPU unit tests compare
the interval against exhaustive projection of all views, including half-pixel
ties, reversal, nonfinite/huge shear, and every eligible count from zero to 65.
These checks do not constitute a new quality or timing benchmark.

Run Cornell at 4092 x 4092, 66 rendered views, 11 x 6 tiles of 372 x 682.
Repeat at adjacent-view spacings 0.005 m and 0.018409167 m. All other calibration,
scene and camera settings match the saved October 22 quilt benchmarks.

Seven arms per spacing:

* Spatial: existing disk sampler, view count 1, radius 10 pixels.
* Disk x views: existing sampler, radius 10, view counts 8, 32, 66.
* Pure EPI: new selector, view counts 8, 32, 66 (7, 31, 65 eligible other views).

All arms: six proposal slots, one fresh path per target, Point filtering, Hybrid
shifts, one union reuse round, temporal off (including dynamic temporal update),
repurposing off, sampleDI=true, separatePrimaryEmission=true, six bounces,
Russian roulette, power emitter sampling. Primary visible emission/environment
stays at the target and does not enter the reusable reservoir. Full output RGB
is compared, with non-emitter errors also reported.

Quality: eight paired seeds `27182819 + 104729*i`, raw linear HDR EXRs, no
denoising or accumulation. Fresh PT reference for each spacing starts at 4096
spp, using independent equal-SPP halves. Double if estimated reference noise
exceeds 5% of the smallest arm's RGB or relative RMSE. Relative-error epsilon is
0.01 times mean reference RGB. Report mean per-seed MSE ratios, RMSE, relative
RMSE, per-view errors and paired 20,000-bootstrap 95% CIs. CIs cover seed
variation, not reference or timing uncertainty. Check conclusions against both
reference halves. Do not subtract reference noise.

Timing: three rotated process repetitions for every arm. Each has two seconds
preconditioning, 24 warmup and 16 measured whole-quilt frames, fenced by device
wait. No captures, profiler or statistics readback in timed frames. Report median
of process medians, pooled p90, and process-median CV. Report time x MSE only as
an efficiency proxy; no claim of actual equal-time image quality.

Validation: CPU configuration checks and GPU selector tests (window endpoints,
uniform marginal view probabilities, no own-view donors, no row/disk jitter,
signed fractional/reversed EPI projection and invalid-slot preservation).
Before/after default disk and interlaced image regressions use frozen runtimes.
Reduced-resolution strict transport checks retain existing tolerances. Native
diagnostics use three seeds, verify six slots, window membership and unchanged
row for pure EPI, and record valid/positive shifts and repeated donors. Full
reservoir/emission diagnostic sidecars are deleted immediately after each export
because only addresses and counters are needed.

Snapshot a private runtime after building and hash binaries, shaders, inputs and
effective properties. All fourteen arms and both PT references use this same
runtime. Retain raw images, manifests, settings, timings, statistics and report.
No production presets are changed. This is a sampler comparison on one scene;
the pure EPI arm also excludes own-view proposals, which is part of its defined
policy and a distinction from simply setting the existing disk radius to zero.

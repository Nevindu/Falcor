# Full sampling LF reuse evidence and next experiments

Status on 13 October 2026. The main objective is full sampling with
`repurposing=false`: establish whether joint spatio-angular reuse beats matched
PT, whether informed joint selection improves on disk selection, and how those
results relate to single-view ReSTIR. All full images retain direct lighting.
The [repurposing estimator idea](REPURPOSING_ESTIMATOR_FUTURE_WORK.md) is recorded
separately and deferred. The DI-policy experiment, primary-emission /
single-view shift-radius follow-up, and LF Hybrid factorial have completed;
remaining experiments below are proposals.

**Latest joint-selector result:** the [fixed-preset comparison](../../build/lf-joint-primary-equal-time/20261013/campaign-v3/REPORT.md)
uses Hybrid, primary emission outside reservoirs with DI reused, native Point
Cornell, full sampling, one tree, three rounds and six neighbor slots. Disk
radius 8, uniform EPI (8 bins/3 rows), uniform PrunedRace (XY step 3/cutoff 2),
and original Gaussian PrunedRace (sigma 3/0.5/cutoff 2) received fresh PT matches.

| Method | Frame ms | RMSE | relRMSE | MAPE % | PT SPP | RMSE / relRMSE / MAPE time-error ratios to PT |
|---|---:|---:|---:|---:|---:|---|
| Gated disk | 64.404 | 0.131942 | 0.448337 | 19.8030 | 18 | 2.396 / 2.039 / 1.175 |
| Uniform EPI | 89.443 | 0.089084 | 0.264722 | 13.8529 | 26 | 1.575 / 1.025 / 0.808 |
| Uniform PrunedRace | 101.730 | 0.084449 | 0.251568 | 12.9675 | 30 | 1.628 / 1.064 / 0.806 |
| Gaussian PrunedRace | 86.769 | 0.109955 | 0.333818 | 18.3919 | 25 | 2.323 / 1.581 / 1.381 |

Both uniform joint selectors improve all errors and time-error products over
this fixed disk control. EPI/PrunedRace reduce RMSE time-error about 37%/35%.
Both beat matched PT on MAPE and MAPE time-error, but neither wins RMSE or
relRMSE. EPI is close on relRMSE (0.264722 versus PT26 0.262462), while its
RMSE time-error is still 57.5% above PT. The small EPI relRMSE difference
has a paired 95% interval spanning zero, so eight seeds do not resolve it.
PrunedRace has the lowest per-frame
RMSE; EPI is faster and has the better RMSE time-error. Adjacent PT counts
preserve every metric's win/loss sign. All timing/noise gates passed, with
stable integer boundaries, 99 timing processes and 88 quality frames.

Validation exposed an EPI startup bug: group preparation read the old zero
reuse-slot count and skipped inverse metadata allocation. The slot count now
initializes before group preparation. The common rebuilt plugin passed six
validation workers, including nonempty EPI selection, populated inverse
metadata, seed/resolve checks and bitwise native historical disk/PT replay.
The rejected attempts and exact patch are retained with the campaign. This
does not retroactively establish whether older EPI binaries were affected.

Next, use a same-view-only control and a 0/1/2/3-round diagnostic ladder for
uniform EPI, uniform PrunedRace and disk to separate candidate quality,
cross-view benefit and reuse saturation. The current comparison proves a
benefit of these joint-selector presets over this disk preset, not the cause
of that benefit or optimality over all disk radii. Finalist tuning should use
held-out seeds. Do not infer that LF can never beat PT from the remaining RMSE
gap. Earlier single-view wins and warm-cache Indexed qualifications remain.

**Previous result:** the [LF Hybrid factorial](../../build/lf-hybrid-primary-equal-time/20261013/REPORT.md)
kept primary emission outside reservoirs and first-surface DI inside, with
full LF sampling, native Point Cornell, one tree, three rounds, six gated
disk proposals and no temporal reuse. Hybrid and Reconnection were freshly
timed at radii 8 and 10, with eight independent frames per setting.

| Configuration | Frame ms | PT SPP / ms | RMSE / PT | relRMSE / PT | MAPE % / PT | RMSE / relRMSE / MAPE time-error ratios |
|---|---:|---|---|---|---|---|
| LF Hybrid, radius 8 | 64.336 | 18 / 63.755 | 0.131942 / 0.085682 | 0.448337 / 0.315639 | 19.8030 / 18.3594 | 2.393 / 2.036 / 1.174 |
| LF Reconnection, radius 8 | 54.885 | 14 / 51.025 | 0.145208 / 0.097031 | 0.465224 / 0.357542 | 20.0834 / 20.6151 | 2.409 / 1.821 / 1.021 |
| LF Hybrid, radius 10 | 64.131 | 18 / 63.755 | 0.136341 / 0.085682 | 0.467911 / 0.315639 | 20.3400 / 18.3594 | 2.547 / 2.211 / 1.235 |
| LF Reconnection, radius 10 | 54.645 | 14 / 51.025 | 0.149320 / 0.097031 | 0.486019 / 0.357542 | 20.6227 / 20.6151 | 2.536 / 1.979 / 1.072 |

Hybrid reduces same-radius RMSE by 9.14% / 8.69% at radii 8 / 10, but costs
17.22% / 17.36% more time. Its RMSE time-error improves only 3.22% / 2.15%
over Reconnection; relRMSE time-error worsens about 8.8%, and MAPE time-error
about 14%. Both Hybrid arms lose all three metrics and time-error products
to PT18, and also lose against adjacent PT19. Reconnection-8 wins raw MAPE
against conservative PT14 but loses it against PT15; it does not win MAPE
time-error against PT14. No arm wins RMSE or any of the time-error products.

About 86.67% / 85.49% of Hybrid's MSE reduction occurs in the emitter region.
MSE elsewhere improves only 2.79% / 2.86%. After Hybrid, 98.1% of remaining
MSE is outside that region. The effect is consistent with the previous
single-view emitter-region improvement, but single-view Reconnection had
about 55% of its MSE there, compared with 16% for this LF policy. Hybrid's
single-view RMSE reductions were 33-34% for 9-10% more time; the LF reduction
is much smaller and more expensive. This spatial accounting explains the
different observed benefit, without claiming that it identifies a particular
material or proves the cause of the remaining LF error.

The 54 timing processes and 64 native quality frames passed the 5% timing
and reference-noise gates; max observed CV/drift was 1.06%. Both Reconnection
PT14/15 boundaries moved, so PT14 is the conservative match fitting both
blocks. Native historical Reconnection/PT replay, retained-emission resolve,
seed replay and cache-on/off image equivalence passed bitwise. Eight untimed
validation processes recorded rare transport-check failures in both shifts
(0-2 initial identity failures in about 74,000 tests and 0-7 inverse failures
in about 2.1 million tests per small frame). These reproduce with caching
off; some reject nonzero contributions, so they are not asserted harmless
or rounded away. The report retains exact counts. Production code is unchanged.

**Next:** proceed to the controlled joint-selector versus disk screening in
step 2, retaining this primary-emission policy and a fixed shift mapping
within each comparison. Hybrid radius 8 is the lowest-error disk control
tested here; Reconnection radius 8 is the cheaper control and should remain
visible. Focus diagnostics on the non-emitter region. The Hybrid-only change
does not close the equal-time gap, and these results do not establish that
joint LF reuse can never beat PT. Rare transport failures remain a separate
validation issue to investigate before making a correctness claim.

**Previous follow-up:** the [primary-emission and shift/radius campaign](../../build/primary-emission-shift-radius/20261013/REPORT.md)
implemented `lightFieldOptions.separatePrimaryEmission=true` with
`repurposing=false` and `reSTIRPathTracingOptions.sampleDI=true`. Camera-visible
emission/environment stays in the image outside reservoirs; first-surface DI
and indirect lighting still use reservoirs. The option defaults to false.
It allocates no new buffers or primary-ray queries. Existing modes replayed
bit-for-bit, and explicit resolve, emission, environment and multi-tree checks
passed, including a filtered-primary check with aligned RNG streams.

| Configuration | Frame ms | Matched PT SPP | RMSE / PT RMSE | RMSE / relRMSE / MAPE time-error ratios |
|---|---:|---:|---|---|
| LF DI inside, Reconnection, radius 10 | 54.097 | 14 | 0.524627 / 0.097031 | 31.147 / 2.118 / 1.079 |
| LF all DI separate, Reconnection, radius 10 | 53.435 | 14 | 0.166050 / 0.097031 | 3.072 / 2.227 / 1.601 |
| LF primary emission separate, DI reused, Reconnection, radius 10 | 54.485 | 15 | 0.149320 / 0.093821 | 2.548 / 1.990 / 1.072 |
| Single-view Hybrid, radius 8 | 17.504 | 20 | 0.059557 / 0.081416 | 0.554 / 0.372 / 0.417 |
| Single-view Hybrid, radius 10 | 18.485 | 22 | 0.058601 / 0.077641 | 0.577 / 0.387 / 0.420 |
| Single-view Reconnection, radius 8 | 16.116 | 18 | 0.089352 / 0.085836 | 1.136 / 0.379 / 0.388 |
| Single-view Reconnection, radius 10 | 16.860 | 19 | 0.088880 / 0.083530 | 1.185 / 0.394 / 0.385 |

All arms retain full illumination, native Point/center sampling, one tree,
three rounds and six gated-disk proposals. LF repurposing and all temporal
reuse are off; single-view decoupled shading is on. Eight quality seeds,
96 timing processes, reference checks, all 5% timing/noise gates and frozen
input audits passed. LF-inside, single-view Hybrid-8 and both Reconnection
PT boundaries moved slightly; their conservative PT counts fit both blocks.
Every win/loss conclusion also holds against the adjacent PT count.

The new LF mode reduces RMSE 71.54% relative to DI-inside for 0.72% more frame
time. Compared with separating all DI, it reduces RMSE 10.07%, relRMSE 6.70%
and MAPE 19.02%, for 1.96% more time. It still loses all three errors and
time-error products to matched PT15. About 99.32% of the MSE improvement over
DI-inside occurs in the emitter region. Afterward, 84.21% of remaining MSE is
elsewhere. Even an artificial perfect correction of that remaining bright
region would leave whole-image RMS over seeds 0.137033, above PT15's 0.093821
mean RMSE. This is a diagnostic calculation, not an estimator or a new render.

The single-view factorial establishes that **shift mapping is the dominant
cause of the earlier RMSE difference**: Hybrid reduces RMSE 33.35% at radius
8 and 34.07% at radius 10, at 8.62% and 9.64% more frame time. About 95.2-95.3%
of the MSE decrease lies in the emitter region. Radius 8 to 10 changes RMSE
only 1.61% for Hybrid and 0.53% for Reconnection. Hybrid wins every metric
against matched PT at both radii; Reconnection wins relative metrics but
loses RMSE. These are fresh strict matched-frame wins with the high-SPP
reference, superseding the limitations of the older exploratory evidence.

The actual Cornell asset is **not strictly Lambertian**. Its walls use
`StandardMaterial` with roughness 0.5. The light retains default roughness 0,
white base colour and a dielectric specular component (IOR 1.5, F0=0.04).
An emitter can therefore also reflect illumination. This makes an assumption
of Hybrid/Reconnection equivalence inappropriate; it does not by itself prove
which material or replay mechanism produces the observed variance difference.
The frozen scene was unchanged for every benchmark arm. This motivated the
completed LF Hybrid control at radii 8/10 reported above. Most remaining LF
error was outside the emitter region; the subsequent test confirmed that
Hybrid alone does not transfer the single-view equal-time win to LF.

**Previous controlled DI-policy result:** the [DI-policy campaign](../../build/di-policy-equal-time/20261013/REPORT.md)
used native Point Cornell, one tree, three rounds, six gated disk proposals,
radius 10, Reconnection and no temporal reuse. LF repurposing stayed off;
single-view decoupled shading was on. All four configurations lost full-image
RMSE to matched PT. Single-view DI-inside won relRMSE and MAPE. Eight frames
per configuration, fresh pre/post timing, reference checks and frozen runtime
audits passed. The LF DI-inside PT14/15 timing boundary moved; PT14 is the
conservative match and PT15 does not change the conclusion.

| Configuration | Frame ms | Matched PT | RMSE / PT RMSE | RMSE / relRMSE / MAPE time-error ratios |
|---|---:|---:|---|---|
| LF DI inside | 54.123 | 14 SPP | 0.524627 / 0.097031 | 31.215 / 2.123 / 1.081 |
| LF separate DI | 53.323 | 14 SPP | 0.166050 / 0.097031 | 3.071 / 2.226 / 1.600 |
| Single-view DI inside, decoupled | 16.138 | 19 SPP | 0.088880 / 0.083530 | 1.137 / 0.378 / 0.370 |
| Single-view separate DI, decoupled | 16.450 | 19 SPP | 0.132147 / 0.083530 | 2.563 / 0.958 / 1.003 |

The experiment exposed a semantic mismatch: LF `sampleDI=true` with the
default `separatePrimaryEmission=false` also resamples camera-visible emission,
while ordinary single-view (`useAreaReservoirs=false`)
retains primary emission outside reservoirs regardless of `sampleDI`.
`ReSTIRPT.slang::resamplePrimaryEmission()` and `HandleBSDFCase()` establish
this distinction. The roughly 1% of physical reference components above 10
(the emitter region) account for 92.57% of LF DI-inside MSE. Mean-frame MSE
0.276113 is close to sample variance 0.276208; the eight-frame mean is not
evidence of a large average-brightness bias. This is evidence of variance,
not a proof of unbiasedness. See the [spatial reduction](../../build/di-policy-equal-time/20261013/region-diagnosis.json).

Separating all DI creates another limitation at one tree: direct-estimate RMS
noise is 0.104308 in LF and 0.105164 in single-view, already above their matched
PT full-image RMSE. DI accounts for 39.47% and 63.32% of total sample variance,
respectively; covariance is small. This is a measured limitation of these
one-sample DI estimators, not a universal lower bound.

The earlier single-view win remains valid for its different preset. Rescoring
the saved Hybrid/radius-8 images against the same higher-SPP reference gives
RMS over seeds 0.059557, versus about 0.0889 for current Reconnection/radius 10.
The bright region explains 97.52% of the increase in mean squared error;
outside that region, RMS changes only 0.058522 to 0.059446. Its primary emission
is deterministic in both settings; the new DI-only captures have exactly zero
variance in this region. Therefore the separate-DI arm's bright-region variance
lies in its indirect estimate. Radius and shift mapping both changed, so
these data do not isolate which causes the increase. We must not assume
Reconnection and Hybrid give equal variance merely because Cornell is diffuse.

The follow-up above completed the visible-emission and single-view shift/radius
checks proposed by this earlier campaign. Full-image metrics remain the
headline; masked errors are diagnostics only. The mode improves LF quality
but does not close the matched-PT gap. Test LF Hybrid under the new common
lighting policy, then compare uniform EPI/PrunedRace against disk. No new
EPI/PrunedRace selector campaign has been run under this emission policy yet.

No completed full-sampling LF experiment establishes a matched-time absolute
RMSE win. There are real metric-specific wins: cached Indexed/RankedPool in
relRMSE and MAPE, and one-tree uniform EPI/PrunedRace in MAPE. Joint PrunedRace
also improves per-frame quality over disk, but its extra cost removes some of
that advantage. These results do not establish that LF reuse can never win.

**Cache cost is a material boundary on the Indexed result.** Its 59.75-ms
equal-time result is static, steady-state timing after the geometry pool has
been built during warmup. An earlier full-sampling profile measured 58.914 ms
with a warm Indexed cache and 1137.862 ms for a separate warmed frame requiring
a rebuild. That is a historical probe, not a fresh uncached equal-time result.
Indexed is useful as a neighbour-distribution reference, not evidence of an
inexpensive per-frame candidate builder. It is not an ideal sampler either:
the historical subset draw had a documented duplicate-ID defect. Evidence:
[static and rebuild profile](STATIC_JOINT_POOL_COMPARISON.md) and
[distribution investigation](NEIGHBOR_DISTRIBUTION_GAP.md).

**How to read the comparisons.** Native Cornell is 1440 by 2560, with three
reuse rounds and six requested neighbours unless stated otherwise. LF errors
are computed on individual physical subpixel channels, not on luminance made
from interlaced RGB. Each ratio below compares a method with its own matched
PT, using the same measurement/reference within that campaign. Ratios below
one favour reuse. Raw errors across Gaussian-filtered LF, point LF, and
single-view RGB are not interchangeable. Historical frozen runtimes differ.
Time-error is frame milliseconds times mean squared per-seed error; the MAPE
version is a heuristic. Early profiling-only tables used a different product
of means and are not substituted for these campaign values.

**Completed full-sampling LF matched-frame comparisons.** The Gaussian rows
use DI in reservoirs except the explicitly separate-DI row. All point rows
use separate DI. Errors average eight independent raw-frame scores.

| Measurement and selector | Trees | Frame ms | Matched PT SPP | RMSE / PT | relRMSE / PT | MAPE / PT |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian, Indexed RankedPool, warm cache | 1 | 59.747 | 15 | 3.571 | 0.890 | 0.774 |
| Gaussian, original PrunedRace U6 | 1 | 107.152 | 29 | 4.819 | 1.434 | 1.262 |
| Gaussian, original PrunedRace | 32 | 250.651 | 73 | 7.357 | 1.078 | 1.059 |
| Gaussian, PrunedRace U2 | 1 | 76.284 | 20 | 4.027 | 1.190 | 1.064 |
| Gaussian, PrunedRace U2 plus compatibility | 1 | 79.591 | 21 | 4.139 | 1.232 | 1.086 |
| Gaussian, random disk radius 8 | 1 | 55.164 | 14 | 3.575 | 1.472 | 1.076 |
| Gaussian, random disk radius 8 | 32 | 197.230 | 56 | 6.491 | 1.674 | 1.472 |
| Gaussian, compatibility-guided disk radius 8 | 1 | 101.841 | 28 | 4.998 | 1.658 | 1.152 |
| Gaussian, uniform EPI, 48-address limit | 1 | 88.535 | 24 | 4.511 | 1.114 | 0.903 |
| Gaussian, uniform EPI, 48-address limit | 32 | 239.633 | 70 | 7.343 | 1.123 | 1.011 |
| Gaussian, EPI Gaussian residual weights 4/4 | 32 | 239.964 | 70 | 7.475 | 1.076 | 0.998 |
| Gaussian, uniform PrunedRace XY3 U2 | 1 | 91.381 | 25 | 4.552 | 1.080 | 0.850 |
| Gaussian, original PrunedRace U2, separate DI | 1 | 75.404 | 20 | 3.807 | 1.540 | 1.378 |
| Point, original PrunedRace U2 | 1 | 76.066 | 21 | 1.897 | 1.375 | 1.376 |
| Point, ungated single-view-style disk | 1 | 54.234 | 15 | 1.753 | 1.560 | 1.310 |
| Point, gated single-view-style disk | 1 | 53.793 | 14 | 1.711 | 1.457 | 1.235 |

The last three rows are the controlled selector comparison. The preceding
point-PrunedRace campaign independently measured the same images at 75.893 ms
versus PT21 at 72.934 ms; the refreshed comparison above supersedes its timing
for this table, not its quality. Optimized uniform EPI later fell from
88.892 to 80.058 ms with identical images. A fixed PT21 estimate at 77.589 ms
still won RMSE and relRMSE, while EPI retained the MAPE advantage; that check
did not revalidate the largest integer PT match. Thus it is not an additional
strict equal-time campaign.

Indexed's time-error ratios were 13.188, 0.818, and 0.619 for RMSE, relRMSE,
and MAPE respectively, under the warm-cache condition. One-tree uniform EPI
gave 20.531, 1.251, 0.821; uniform PrunedRace gave 20.802, 1.169, 0.723.
The Gaussian-4/4 EPI 32-tree MAPE time-error ratio was 1.002, effectively a
timing-scale tie despite a tiny raw MAPE advantage. No blanket win follows
from selecting the favourable metric.

Exact values, source paths and hashes, per-metric time-error ratios and
recomputed break-even times are in
[the saved-results reduction](../../build/lf-full-sampling-review/20261013/results-summary.json).
Its [script](../../build/lf-full-sampling-review/20261013/analyze_saved_results.py)
does not launch a renderer.

**What joint selection has already demonstrated against disk.** In the same
point-filtered, separate-DI, one-tree full-sampling experiment:

| Selector | Frame ms | RMSE | relRMSE | MAPE | Time RMSE squared / its PT |
|---|---:|---:|---:|---:|---:|
| PrunedRace | 76.066 | 0.150354 | 0.400855 | 23.506% | 3.747 |
| Ungated disk | 54.234 | 0.164435 | 0.539317 | 26.172% | 3.079 |
| Gated disk | 53.793 | 0.166050 | 0.520939 | 25.465% | 3.083 |

Relative to gated disk, PrunedRace reduces RMSE 9.45%, relRMSE 23.05%, and MAPE
7.70%, but costs 41.41% more. Its time-RMSE-squared product is 15.93% worse and
time-MAPE-squared 20.48% worse; time-relRMSE-squared is 16.28% better. That is
evidence of useful selection, but not a general equal-time advantage over disk.

The comparison fixes six proposal slots, not six accepted neighbours: gated
disk accepts about 3.99, ungated disk 5.97, and PrunedRace 6.00. Forward-positive
fractions are 98.02%, 85.05%, and 98.98% respectively. Rejection saves work while
also reducing reuse. Higher acceptance alone does not predict lower variance.

Random disk over the interlaced lattice already selects across views. Therefore
the claim tested here is EPI/angular-aware selection versus a screen-distance
disk, not angular reuse versus strictly spatial reuse. A same-view-only arm is
needed to establish the latter separately. Source:
[controlled LF disk experiment](../../build/lf-singleview-disk/20261013/campaign-v2/REPORT.md).

**Related ablations narrow the useful search.** The EPI sigma grid favoured
uniform over all 25 Gaussian combinations overall. Gaussian 4/4 was the best
relative-error Gaussian choice, while 4/2 had a slightly lower Gaussian RMSE.
Increasing the limit from 48 to 66 addresses increased time 11.7% for small
quality gains and worsened every time-error product. Blended position/normal
guidance gave small relative-error gains at extra cost; none established an
overall efficiency win. Initial channel-specific RIS reduced one-tree RMSE
about 2% while worsening relative metrics; at 32 trees it reduced RMSE about
4-5%, with small relative-metric improvements. These were not decisive changes.

The Indexed/SSAT distribution study found 13.45 versus 9.45 distinct neighbour
addresses over three rounds, and much wider vertical coverage for Indexed.
EPI uniform already reached about 15.69 distinct addresses. Address diversity
is not path independence: several reservoirs can carry descendants of the
same initial path. Another coverage or sigma sweep should follow ancestry and
per-round variance measurements, rather than assume more addresses solve this.

Sources: [sigma sweep](<D:/Falcor9-Benchmarks/epi_sigma_ablation/20261011-sweep/report.md>),
[48 versus 66 addresses](<D:/Falcor9-Benchmarks/epi_uniform_coverage/20261011-48-vs-66/report.md>),
[compatibility](../../build/lf-epi-compatibility/20261011/campaign-specialized/report.md),
[initial RIS target](../../build/lf-initial-channel-ris/20261013-quick/REPORT.md),
and [uniform optimizations](UNIFORM_SELECTOR_OPTIMIZATIONS.md).

**Single-view results show that the final estimator matters.** These ratios
are against each experiment's own PT. They do not compare raw single-view RGB
errors directly against interlaced LF errors.

| Single-view configuration | RMSE / PT | relRMSE / PT | MAPE / PT | RMSE time-error / PT |
|---|---:|---:|---:|---:|
| Original, 1 tree, matched frame | 1.469 | 1.022 | 1.036 | 2.270 |
| Original, 32 trees, matched frame | 2.556 | 1.669 | 1.612 | 6.562 |
| Separate DI, 1 tree, decoupling off, matched frame | 1.716 | 1.129 | 1.226 | 3.055 |
| Decoupled, 1 tree, nearby frame budget | 0.767 | 0.629 | 0.664 | 0.570 |
| Separate DI and decoupled, 32 trees, nearby frame budget | 0.865 | 0.703 | 0.741 | 0.740 |
| Original, 1 tree, five seconds | 1.617 | 1.123 | 1.244 | 2.629 |
| Original, 32 trees, five seconds | 2.610 | 1.704 | 1.900 | 6.776 |
| Decoupled, 1 tree, five seconds | 0.827 | 0.676 | 0.714 | 0.681 |
| Decoupled, 32 trees, five seconds | 1.149 | 0.786 | 0.859 | 1.316 |
| Separate DI and decoupled, 32 trees, five seconds | 0.885 | 0.720 | 0.749 | 0.780 |

The nearby-frame wins were exploratory, with slightly slower PT controls and
an unmet reference-noise gate. The five-second study used four independent
accumulated trials and a 1,048,576-SPP split reference. The winning order held
against both reference halves; estimated reference MSE was about 0.97% of the
smallest measured MSE, although the stricter prior RMS-noise threshold still
did not pass. These are meaningful positive results with stated limits.
The separate-DI one-tree matched-frame run used conservative PT18 because of
an unresolved PT18/PT19 timing boundary; either PT arm won all metrics.

The one-tree decoupled winner included DI in reservoirs, used radius 8 and
Hybrid; the closest one-tree separate-DI control used radius 10, Reconnection
and decoupling off. The 32-tree separate-DI decoupled winner shows that putting
DI in reservoirs is not universally necessary. Neither result isolates an
LF-versus-single-view architectural effect by itself.

Under the closest available settings, full-LF gated disk and ordinary
single-view separate-DI rendering have almost the same RMSE efficiency loss:
time-error ratios 3.083 and 3.055 against their respective PT baselines.
Their raw RMSE ratios are 1.711 and 1.716. This comparison does not establish
estimator equivalence, but it gives no evidence of a unique LF disadvantage
on that metric in this matched configuration. The earlier single-view win
used a different final estimator and, at one tree, a different DI policy.

Full-sampling LF reuse already targets the owning scalar channel in
`LFReuse.cs.slang`. In the last round, for nonnegative contributions c_j and
resampling proportional to that channel, the resolved scalar equals the
sum of those contributions, apart from floating-point and exceptional cases.
There is consequently no reason to assume the large single-view RGB final
selection improvement transfers unchanged to full-sampling LF. This identity
should be checked directly in a tiny diagnostic. AnchorRGBShift instead keeps
luminance-target RGB reservoirs; the preceding anchor diagnosis is a different
case. Source: [reuse shader](../../Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang).

Single-view evidence: [original](../../build/single-view-restir-equal-time/20261012-cornell/REPORT.md),
[separate DI](../../build/single-view-separate-di-1tree/20261013/REPORT.md),
[decoupling diagnosis](../../build/single-view-restir-equal-time/20261012-cornell/investigation-gris/FINDINGS.txt),
and [five-second study](../../build/single-view-restir-accumulated/20261012-cornell-5s/REPORT.md).

**New analysis of saved full-sampling images.** At the two saved seeds 100000
and 204729, full LF gated disk has spatially averaged two-seed sample variance
0.027328. Its DI component is 0.010872 (39.8%), indirect is 0.016353 (59.8%),
and twice the covariance is 0.000102 (0.4%). The corresponding mean reference
MSE is 0.027327. Production images match their archived counterparts exactly.
The component split uses the validated per-target DI captures from the anchor
diagnosis; no new renders were needed.

The separate-DI component's estimated RMS noise is 0.10427, whereas matched
PT14's total RMSE is 0.09703. This is not a mathematical floor under every
possible correlated estimator, but with the small measured covariance it is
a concrete reason not to expect indirect-only improvements to solve the
current one-tree full-image comparison. Separate DI must not be assumed the
best policy. Measure both components and both DI policies while retaining
full illumination in the image.

The existing full-LF GPU profile assigns about 38 ms to reuse, including about
27 ms to shifts and 7 ms to gathering. Caching point primary hits did not give
a meaningful full-frame gain. All 11.06 million reservoirs remain active when
repurposing is off. Pure selector optimization is unlikely to erase the full
gap: at unchanged measured quality, the saved point-PrunedRace RMSE time-error
product would break even with its PT at about 20.3 ms instead of 76.1 ms;
gated disk would need about 17.4 ms instead of 53.8 ms. These are fixed-quality
time-error calculations, not newly measured integer-SPP PT matches or lower
bounds on all future implementations.

**Sequence, updated after the controlled campaigns.** Step 1, its
visible-emission / single-view shift-radius follow-up, and the LF Hybrid
factorial are complete.

1. Completed benchmark: single-view and full-LF control. Cornell
   native, Point, one tree, three rounds, six disk proposals, radius 10,
   Reconnection, temporal off and repurposing off. Compare DI in reservoirs
   against separate DI in both renderers, retaining DI in the final image.
   Single-view decoupling was on; a native non-decoupled historical replay
   also passed. DI/indirect variance and covariance were recorded for the
   separated arms and each renderer received its own PT match. This fills
   the previously untested one-tree single-view separate-DI/decoupled and
   full-LF Point/DI-in-reservoir combinations. The earlier scalar-sum argument
   remains source-based; this campaign did not add a scalar-sum shader oracle.

   Completed follow-up: separate LF primary emission while retaining DI reuse,
   and test single-view Hybrid/Reconnection independently at radii 8/10. Results
   are above. The LF Hybrid screen with primary emission separated at those
   same two radii is now complete, with fresh Reconnection controls and matched
   PT. Repurposing remained off and Hybrid's actual cost was included. It
   improved RMSE modestly but did not beat PT. The single-view factorial had
   disproved the assumed practical equivalence of the shifts on this asset;
   the LF test now quantifies the limited transfer of that benefit.

2. Initial fixed-preset screening is complete for gated disk and the three
   joint presets under Hybrid and the new primary-emission policy, as reported
   above. An ungated disk arm and held-out finalist tuning remain. The planned
   methods are full-LF uniform EPI (48-address limit,
   occupied-period skipping on), uniform PrunedRace (XY step 3, cutoff 2),
   original Gaussian PrunedRace (sigma 3/0.5, cutoff 2), ungated disk and gated
   disk. Keep the same DI policy within every direct selector comparison.
   The Point tests so far did not include the best uniform EPI or uniform
   PrunedRace presets. Four fixed screening seeds can eliminate clearly
   dominated settings; final comparisons use eight fresh held-out seeds and
   a newly measured PT bracket. Give disk a small, comparable radius search
   if tuning the joint selectors; otherwise label every preset fixed.

3. Diagnose the best joint method and disk at zero, one, two and three rounds.
   Keep the fixed-three-round result as the requested headline and use the
   ladder to determine where time and variance stop improving. Track actual
   accepted counts, attempted/positive shifts, weight tails, path ancestry,
   and contribution to error by emitters, boundaries, surfaces and channel.
   Record source and destination channel as well: cross-colour reuse can mix
   different importance targets even with correct RGB transport.
   A distinct neighbour address is not an independent path. Add a same-view
   spatial arm before claiming a benefit from cross-view reuse itself. If
   unexplained LF/single-view differences remain, use a debug control with
   common single-view primary rays to separate ray-domain differences from
   reservoir/MIS implementation differences.

4. Require practical timing. EPI/PrunedRace must include their actual guidance,
   per-frame candidate construction, scoring, reuse and resolve costs. Sharing
   geometry among three rounds is allowed and reported. Keep Indexed only
   as a separately labelled warm-cache quality reference unless its build
   cost is included. Report warm static rendering and a required geometry
   rebuild as distinct regimes; never present a warm-cache win as a general
   no-cache algorithmic win. For an offline budget that starts before a
   scene-dependent cache exists, charge that build to the budget.

5. Validate only promising finalists at matched frame time first. Retain the
   physical-channel RMSE, relRMSE and MAPE definitions, reference-noise checks,
   three independent timing processes, synchronized completion and adjacent
   PT SPP. State metric-specific wins explicitly. A proposed later five-second
   accumulated comparison of the strongest joint method, strongest disk,
   comparable single-view and PT would test convergence slopes; it is not
   included in the previously authorized matched-frame-only benchmark.
   If images are averaged, both methods average and all rendering/accumulation
   costs are included. More frames alone do not guarantee a ranking reversal.
   Once the Point case is understood, repeat the finalist comparison with the
   intended Gaussian LF filter and its matching reference. A Point win alone
   would not establish a win for the original filtered LF measurement.

**Decision criteria.** A defensible positive result is lower held-out
full-image error at a matched budget, with uncertainty, reference quality and
cache regime reported, followed by a joint-versus-disk result under the same
controls. Choose the primary objective before tuning; RMSE is the proposed
primary metric, with relRMSE and MAPE always reported. A joint method can
improve on disk and still lose to PT; those are
separate claims. A single-view win motivates but does not guarantee an LF win,
and a single-view loss in one configuration does not prove LF cannot benefit
from cross-view sample sharing.

For unbiased independent-frame estimators, accumulated MSE is approximately
frame cost times single-frame variance divided by the time budget, plus any
bias and reference terms. If the corrected LF method retains a clearly worse
time-variance constant after the controlled tests, simply accumulating longer
will not rescue it in that regime. A measured plateau should trigger a bias
or support investigation. The justified negative conclusion would be that
the tested implementation and parameter family are not competitive on these
scenes and budgets, not that joint LF reuse can never beat PT. A broader claim
also needs scenes with different lighting and visibility difficulty; Cornell
alone cannot settle it.

## Completed single-view indirect-only accumulated control (2026-10-13)

Requested paper-aligned control: single-view Cornell, 1920x1080, 32 initial
trees, three spatial rounds, six unpaired disk proposals, radius 10, center
pinhole rays, three-bounce limits, no temporal reuse, and eight independent
approximately five-second accumulated images per method. Tested standard
Reconnection and Hybrid, with Hybrid decoupled shading separately labeled.
PT batch size was selected by timing only (128 SPP/frame). All 32 quality
trials passed the predeclared +/-5% time tolerance without retries. Timing
includes VBuffer, transport, reuse, double GPU accumulation and completion;
it excludes startup, compilation, warmup and capture. Hardware: RTX PRO 6000
Blackwell Workstation Edition, D3D12.

| Method | Mean accumulated seconds | Mean frame ms | RGB RMSE | relRMSE | MAPE % | BT.709 grayscale variance |
|---|---:|---:|---:|---:|---:|---:|
| Standard Reconnection32 | 4.9437 | 17.0508 | 0.003220 | 0.019897 | 0.9556 | 3.39064e-6 |
| Standard Hybrid32 | 4.9609 | 17.7391 | 0.002848 | 0.019912 | 0.9599 | 9.30196e-7 |
| Hybrid32 decoupled | 4.9538 | 17.8014 | 0.001442 | 0.010156 | 0.4701 | 6.19207e-7 |
| PT | 4.9997 | 27.6422 | 0.001573 | 0.010628 | 0.5212 | 1.82322e-6 |

RGB time-error ratios to PT, in RMSE / relRMSE / MAPE order, are
4.144 / 3.465 / 3.323 (Reconnection), 3.254 / 3.482 / 3.365 (Hybrid), and
0.833 / 0.904 / 0.806 (Hybrid decoupled). Grayscale time-MSE ratios are
1.821, 0.516 and 0.350 respectively. Standard Hybrid therefore wins on
grayscale but loses on RGB. Decoupled Hybrid wins all three RGB metrics in
every trial; paired seed-level 95% intervals exclude zero, and both independent
reference halves preserve those rankings. Reconnection loses both measures.

Grayscale variance is the spatial mean of per-pixel sample variance across
eight independent accumulated outputs, with denominator seven. It is
reference-free, distinct from grayscale MSE. Approximate paired-jackknife
95% variance-ratio intervals are Reconnection 1.860 [1.830,1.890], Hybrid
0.510 [0.499,0.522], decoupled Hybrid 0.340 [0.332,0.347]. These intervals
describe trial variability and are not adjusted for multiple comparisons.

An additional, explicitly secondary diagnostic matches the shader's scalar
target: `PathRISState::toScalar` uses 0.299R+0.587G+0.114B, whereas the
prespecified grayscale metric uses BT.709 (0.2126R+0.7152G+0.0722B).
Target-matched grayscale variance ratios are 1.602, 0.293 and 0.295.
Standard and decoupled Hybrid are almost identical in that scalar measure,
while their RGB variance ratios are 3.331 versus 0.837. This supports the
final RGB reservoir selection as an important source of the RGB penalty.
It does not establish that an LF scalar-channel estimator would gain the
same benefit from adding decoupled shading. No large persistent mean-error
component was detected by the finite-eight-trial bias diagnostic; this is
not a general proof of unbiasedness.

Reference qualification: fresh 1,048,576-SPP indirect PT reference, formed
from two independent halves. Its estimated noise contributes 2.56% of the
best RGB MSE and 6.07% of the best BT.709 grayscale MSE, equivalent to about
16.0% and 24.6% RMS fractions. The strict 5% RMS threshold is NOT met.
Raw error values remain reference-limited. Split-reference corrected RGB
RMSE is 0.0032118 / 0.0028393 / 0.0014236 / 0.0015558 in table order,
preserving the result; empirical variance is independent of the reference.

The isolated shader patch removes primary emission and first-surface direct
lighting from outputs while keeping their sampling costs in both methods.
ReSTIR uses `sampleDI=false`; the separately accumulated direct residual is
excluded from final output. PT uses complementary path-length contribution
gates. This was validated with zero indirect output on an emitter-only scene,
PT direct+indirect reconstructing full output (max difference 7.93e-6), GPU
versus CPU accumulation, and bitwise reset/seed replay. Frozen-input hash
verification passed. Production rendering sources were not changed.

This is a Falcor 9 control, not an exact reproduction of the GRIS renderer or
its grayscale scene. In particular, grayscale measurements are conversions
of the same rendered RGB outputs; the material colors were not changed.
Its resolution, camera aspect and indirect-only scored quantity differ from
the native full-illumination LF tests. Do not compare raw RMSE between them.
The evidence demonstrates a spatial-only single-view grayscale advantage and
a decoupled single-view RGB advantage at equal accumulated time. It does not
yet establish an LF joint-selector win over PT.

Artifacts: [full control report](../../build/single-view-indirect-gris/20261013/REPORT.md),
[uncertainty and target-matched diagnostic](../../build/single-view-indirect-gris/20261013/UNCERTAINTY.md),
[controller](../../tests/light_field/single_view_indirect_gris_control.py),
and [analysis](../../tests/light_field/analyze_single_view_indirect_gris.py).

## One-tree LF gap diagnostics (2026-10-14)

Completed the diagnostic pass before varying tree count. Native Cornell Point,
full sampling, Hybrid, six neighbors, primary emission separate and DI reused;
eight paired historical seeds, initial-state probe and actual one/two/three-round
EPI and disk runs. All three-round diagnostic images replayed the archived
benchmark bitwise; every reservoir/primary-emission CPU resolve oracle passed.
All shorter-run neighbor prefixes match the three-round run. Disk and EPI
initial reservoirs and images replay identically at the validation seed.

| Selector | Rounds | Unprofiled wall ms | RMSE | t RMSE squared |
|---|---:|---:|---:|---:|
| Disk | 1 | 30.828 | 0.209176 | 1.348920 |
| Disk | 2 | 47.481 | 0.154465 | 1.132978 |
| Disk | 3 | 64.409 | 0.131942 | 1.121397 |
| Uniform EPI | 1 | 42.029 | 0.169790 | 1.211676 |
| Uniform EPI | 2 | 62.035 | 0.110414 | 0.756348 |
| Uniform EPI | 3 | 89.306 | 0.089084 | 0.708793 |

Initial-state RMSE is 0.374840. The initial probe bypasses gathers and is not
a timed zero-round production renderer. Three EPI rounds retain the best
tested time-error in every reported metric, improving RMSE time-error 6.3%
over two rounds. Disk two/three-round RMSE efficiency is close (about 1%).
These are diagnostic, reused seeds and two profile processes per configuration,
not new held-out matched-PT claims. Historical matched PT time-MSE is 0.45-0.47.

Three-round instrumented GPU stages: EPI initial tracing 5.86 ms, weighted
preselection 25.52 ms, neighbor dispatch 2.44 ms, shifts 39.49 ms, gather 8.99 ms.
Disk: initial tracing 6.52 ms, neighbor selection 3.91 ms, shifts 37.10 ms,
gather 7.16 ms. EPI preselection rises from 12.12 to 15.28 to 25.52 ms for
one/two/three rounds. This nonlinear increase warrants an isolated compiler/
occupancy investigation, but register spills have not been established.
These scopes mix arithmetic, ray tracing, memory and synchronization; no
hardware memory-traffic attribution was made. Unprofiled timings are separate.

Round-three sampled neighborhoods: disk 4.055 selected addresses, 4.009 active
sources, 3.984 distinct ancestry proxies; EPI 6.000 / 5.114 / 4.883. Proxies use
initial RNG seed and path flags, not collision-free global path identities.
Exact duplicate ancestry is modest; this does not establish independence.

Two component decompositions are retained. Classifying only the final selected
path adds large path-label noise, so its component variances cannot be treated
as independent floors. The better conditional-final-gather diagnostic uses
actual reservoir weight increments for DI/indirect classification. Its full
scalar sum reconstructs ordinary output within 7.63e-6 across all sixteen
images. A first attempt that recomputed products failed that check and is
retained under `conditional`; accepted results are under `conditional-v2`.

| Selector | Direct variance | Indirect variance | Twice covariance | Full variance |
|---|---:|---:|---:|---:|
| Disk | 0.01019509 | 0.02864276 | -0.02143533 | 0.01740252 |
| EPI | 0.00808656 | 0.01734314 | -0.01750253 | 0.00792717 |

EPI reduces indirect variance 39.5% and direct variance 20.7%, with a change in
covariance that partly offsets their reductions. The remaining negative
covariance arises upstream of final selection as well. This evidence does not
justify removing DI from reservoirs or treating its standalone variance as a
full-image error floor. Direct includes retained primary emission.

Recommended next experiment: tree-count screening with the current three-round
EPI/disk policies fixed. The diagnostics support useful reuse, and initial
tracing occupies a small fraction of EPI's frame. A separate focused check of
three-round EPI preselection is justified by its measured cost; neither step
has been run here. No production renderer changes were made.

Full metrics, counters, timing scope and qualifications:
[diagnostic report](../../build/lf-joint-gap/20261014/REPORT.md).

## EPI preselection scaling investigation (2026-10-14)

At the user's request, prioritized the nonlinear preselection cost before the
tree-count sweep. Controlled shader-only probes identify the dynamically indexed
multiround top-k heap as an avoidable bottleneck. Candidate geometry is already
shared once per target. Three heaps reserve eight entries each despite selecting
six; reducing arrays to six lowers three-round preselection from 25.44 to 19.70 ms.
Replacing heap updates with six statically indexed compare/exchange slots lowers
it to 12.38 ms while retaining the exact candidate pool, hashes, tie-breaks and
final source-ID ordering.

| Rounds | Original preselection ms | Fixed-slot preselection ms | Original frame ms | Fixed-slot frame ms |
|---|---:|---:|---:|---:|
| 1 | 12.141 | 11.909 | 41.949 | 41.708 |
| 2 | 15.307 | 11.698 | 62.220 | 58.485 |
| 3 | 25.439 | 12.380 | 88.984 | 76.671 |

Three-round results average two processes each in reversed order; shorter runs
are single-process probes. GPU preselection is instrumented; frame time is
measured separately with the profiler off. Making capacity constant or forcing
a round loop did not help. Recomputing geometry per round cost 41.79 ms and is
not a useful alternative. Fixed-index final sorting gave only a small further
gain (12.16 ms selection, one probe).

DXIL loses the local heap-key float array under fixed-slot updates. This and the
controlled timings establish an indexing/state-layout bottleneck. They do not
prove actual NVIDIA register spills or distinguish occupancy from local-memory
traffic; no hardware counters were captured.

All eight native fixed-slot images, full final reservoir banks, and sampled
neighbor IDs across all three rounds are bitwise identical to historical output.
RMSE 0.089084, relRMSE 0.264722, MAPE 13.853% are unchanged. Frame time and all
time-error metrics improve 13.8%; time-MSE is 0.608512 versus 0.706236 for the
current heap with newly measured timings. Historical PT time-MSE remains lower
(roughly 0.45ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“0.47); this is not a new matched-PT win.

The experiments are isolated; production shaders are unchanged. The next
implementation should promote a guarded six-neighbor uniform singleton path,
preserve the general heap for other configurations, validate the guarded path,
and rematch PT at the reduced cost. Keep shared candidate geometry. This takes
priority over the previously suggested tree-count sweep.

[Full investigation and validation](../../build/epi-round-scaling/20261014/REPORT.md),
[reproducible controller](../../tests/light_field/investigate_epi_round_scaling.py),
and [isolated fixed-slot shader](../../build/epi-round-scaling/20261014/variants/linear6/LFEPISelector.slang).

## Three/six-slot production integration (2026-10-14)

Implemented and deployed automatic fixed-slot selection for both three and six
neighbors in shared-candidate, uniform, singleton EPI. The existing
`uniformNeighborFastPath` flag controls eligibility; compatibility weighting,
Gaussian weighting, grouped ownership, unshared candidates and other capacities
retain the general implementation. Geometry sharing, random keys for each round,
tie-breaking and sorted source IDs are unchanged.

Seven selected D3D12 GPU tests passed, including a new exhaustive-rank oracle,
guard routing, 1/3/8 reuse depths, invalid scores, short/empty pools and equal-key
ordering. Uniform inclusion and per-round variation checks passed over 65,536
trials for each capacity. End-to-end checks at 144x256 passed for 1/2/3 rounds
and two seeds per capacity/depth. Native eight-seed comparisons at three rounds
passed for each capacity: images, full final reservoir/emission hashes and
sampled neighbor IDs are bitwise identical to the old heap at that capacity.

| Neighbors | Old/new preselection ms | Old/new frame ms | Frame reduction | RMSE | New t RMSE squared |
|---|---:|---:|---:|---:|---:|
| 3 | 19.186 / 12.228 | 59.054 / 51.774 | 12.3% | 0.127671 | 0.843999 |
| 6 | 25.762 / 12.599 | 89.506 / 76.724 | 14.3% | 0.089084 | 0.608937 |

Native Cornell, one tree, three rounds, Point, full sampling, Hybrid, temporal
off, primary emission separate and DI reused; original eight-bin/three-row
coverage. Two fresh processes per timing arm with reversed order. Frame timings
are profiler-off; GPU preselection scopes are measured separately. Errors at
each capacity are unchanged by the optimization. Three neighbors give lower
latency, while six retain better measured time-error. No matched-PT benchmark
was run, as requested.

The source and deployed shader match the validated production snapshot.
Regenerated large sidecars were hashed and removed after export; images,
sampled neighbor IDs, hash evidence and all timings remain available.
[Integration and validation report](../../build/epi-fixed-slots/20261014/REPORT.md).

## Optimized EPI initial-tree screen (2026-10-14)

Completed a small 1/2/4-tree screen: native Cornell Point, full sampling,
Hybrid, three rounds, six neighbours, uniform EPI eight bins/three rows,
primary emission separate, DI reused, temporal off. Four paired historical
seeds plus deterministic replay per configuration; two reversed-order timing
processes per configuration. No matched PT runs or renderer changes.

| Trees | Frame ms | RMSE | relRMSE | MAPE % | t RMSE squared | t relRMSE squared | t MAPE squared |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 76.454 | 0.088670 | 0.266446 | 13.860 | 0.601126 | 5.428089 | 1.468646 |
| 2 | 84.954 | 0.078080 | 0.214223 | 11.848 | 0.517924 | 3.898787 | 1.192467 |
| 4 | 96.200 | 0.072108 | 0.183970 | 10.566 | 0.500200 | 3.255933 | 1.074018 |

Two/four trees improve RMSE efficiency 13.84%/16.79% over one tree, and
reduce MSE on every screening seed. Four trees lead two by only 3.42% in
RMSE time-error; a robust optimum is not established. Initial tracing grows
5.92/14.15/25.19 ms, while selection (~12.6 ms), shifts (~39.4-39.9 ms)
and gathering (~9.0 ms) stay nearly constant. Fresh-tree counters validate
1x/2x/4x tracing with identical reuse target/slot counts. Deterministic replay
passes for all arms, and all four one-tree images match archived production
images bitwise. The four-seed subset explains differences from eight-seed means.

Best time-MSE 0.5002 remains above historical PT's ~0.45-0.47. At unchanged
error, a further ~6-10% runtime reduction would reach that historical range.
Four trees are the provisional quality/efficiency candidate; two remain a
lower-latency alternative. Fresh matched PT and held-out seeds are needed
before claiming a win.

[Screen report](../../build/epi-tree-screen/20261014/REPORT.md),
[controller](../../tests/light_field/screen_epi_tree_counts.py).

## Prepared primary shading in LF shifts (2026-10-14)

Tested removal of repeated primary shading preparation with native four-tree
EPI, six neighbours and three rounds, retaining the preceding Point/full-sampling
Hybrid configuration and lighting policy. The eligible path requires a current
nominal point ray, triangle primary hit and reconnection vertex length one.
It passes already prepared ShadingData into the shared transport function.
Replayed prefixes, misses, filtered rays, other geometry and previous-camera
queries retain their existing handling. No persistent buffer is added.

An early-return implementation was correct but slower: frame time
96.231 -> 102.479 ms; shift GPU time 39.904 -> 45.930 ms. It was rejected.
The retained shared-body form avoids duplicating the transport call:

| Metric | Baseline | Retained |
|---|---:|---:|
| Frame ms | 96.449 | 94.957 |
| Shift GPU ms | 39.971 | 38.734 |
| RMSE | 0.072047 | 0.072047 |
| relRMSE | 0.183936 | 0.183936 |
| MAPE % | 10.564 | 10.564 |
| t RMSE squared | 0.500642 | 0.492897 |
| t relRMSE squared | 3.263182 | 3.212704 |
| t MAPE squared | 1.076286 | 1.059637 |

Frame time improves 1.55%; shifting improves 3.09%. Two fresh timing processes
per arm with reversed order. Eight native seeds preserve decoded images, full
reservoir/emission hashes and sampled neighbour IDs bitwise; the first four
also replay the preceding tree screen exactly. Two small seeds per case pass
Point Hybrid, Gaussian Hybrid, Point Reconnection and Hybrid glass parity.
Ordinary single-view Hybrid four-tree outputs also match their baseline
bitwise for two seeds plus a replay. Release build passed, and deployed
LFShift.slang/Shift.slang match the tested snapshots. No matched PT was run.
The hardware reason for the first version's regression is not established;
register spills or occupancy changes must not be asserted from these timings.

This is a small improvement, still above historical PT time-MSE ~0.45-0.47.
The normal deployment retains the shared-body form; isolated experiment
runtimes are restored. Full details and reproduction:
[accepted report](../../build/lf-prepared-shading/20261014/shared/REPORT.md),
[first rejected form](../../build/lf-prepared-shading/20261014/REPORT.md).

## Stratified EPI selection screen (2026-10-14)

Implemented `lightFieldOptions.epiStratified` as a default-off experiment. It
retains the same eight-bin/three-row pool, with one random winner from each of
two angular regions by three EPI-relative rows. Empty strata release slots to
the lowest remaining random priorities. Six fixed slots preserve distinctness
and the available count; each reuse round retains its own hash seed. No new
persistent cache, geometry search, reservoir weighting, or transport change.

Native Cornell 1440x2560, four trees, Point, Hybrid, full sampling, three rounds,
six neighbours; primary emission separate, DI reused, temporal off. Latest
prepared-shading optimization enabled. Four screening plus four held-out paired
seeds, with deterministic replay; two timing processes per arm in reversed order.

| Metric | Uniform | Stratified |
|---|---:|---:|
| Frame ms | 94.813 | 99.269 |
| Preselection GPU ms | 12.558 | 17.625 |
| Shift GPU ms | 38.652 | 38.688 |
| RMSE | 0.072047 | 0.072090 |
| relRMSE | 0.183936 | 0.184261 |
| MAPE % | 10.564 | 10.555 |
| t RMSE squared | 0.492151 | 0.515898 |
| t relRMSE squared | 3.207838 | 3.370490 |
| t MAPE squared | 1.058032 | 1.106032 |

Covered regions increase from about 4.13 to 6.00, while active forwards and
positive-shift rates remain essentially unchanged. One-, two-, and three-round
errors show no material improvement. Paired bootstrap 95% interval for the
three-round MSE ratio is [0.99931, 1.00307], covering seed variation only.
Frame time increases 4.70%; time-MSE worsens 4.83%. All time-error metrics worsen
on the held-out seeds as well. This partition does not earn promotion or a fresh
matched-PT/disk follow-up; it does not establish a limit on other LF selectors.

Seven EPI GPU tests pass, including exhaustive stratified selection/count
oracles and 65,536-trial frequency/round-overlap checks. Small and native renders
pass deterministic image/reservoir replay, source validity/uniqueness and
R1/R2-to-R3 selection-prefix checks. All eight uniform images match the previous
prepared-shading baseline bitwise. Physical-subpixel full-illumination errors
use the same 16,384-SPP reference and formulas. The initial parent-directory
trial had a shader-guard integration error and is explicitly invalidated; only
the corrected campaign is used here.

[Corrected report](../../build/epi-stratified/20261014/campaign-v2/REPORT.md).
Reproduce with `tests/light_field/screen_epi_stratified.py small`, then `run`.

## Hardware profiling of the accepted uniform EPI baseline (2026-10-14)

GPU counter access is now working. Completed a clean detailed-counter capture
(`triage-6`) and a separate optimized shader-sampling capture (`shaders-2`), on
RTX PRO 6000 Blackwell / driver 596.71 using Nsight Graphics 2026.1.0.26067.
No renderer or estimator changes. Native Cornell 1440x2560, four RIS trees,
three rounds, six neighbours, uniform EPI eight bins/three rows, Point, Hybrid,
full sampling, primary emission separate, DI reused, temporal off. Prepared
primary shading and occupied-period skipping remain enabled; stratification
remains disabled. This profiles the current four-tree EPI candidate, not the
older one-tree gated-disk configuration.

The dominant shift pass is not saturating external-memory bandwidth or the
RT cores. It combines high register requirements, math dependencies and memory
latency. Gathering has an especially strong memory-dependency signature.
This supports targeted changes to live state and dependent reservoir reads;
it does not establish a compiler-spill problem or an equal-time win over PT.

### Ordinary timing and validation

One fresh ordinary timing process, with 16 wall-time trials before and after
a separate 32-frame Falcor timestamp measurement:

| Stage | GPU ms per frame |
|---|---:|
| Initial tracing, four trees | 25.080 |
| EPI preselection | 12.549 |
| Neighbour selection/dispatch preparation | 2.435 |
| Forward and reverse path shifts | 38.588 |
| Reservoir gathering | 8.949 |
| Initialization, including nested work | 3.655 |

Wall-time median is **94.484 ms** (before 94.295, after 94.760). Stages are
means from a separate timestamp segment and are not intended to sum to this
median. These values reproduce the preceding ~94.8 ms frame / ~38.7 ms shift
baseline; this is not an optimization result. Hardware-instrumented times
are excluded from performance comparisons.

The baseline and both accepted capture workers produce a decoded seed-100000
EXR bitwise equal to the archived production image. This is one validation
seed, not a new eight-seed quality campaign. No matched PT was run.

### Detailed counters and shader attribution

The 99.273-microsecond periodic-metric capture has no target warnings or
errors. Means are weighted by GPU marker duration; event names and row counts
are checked when joining Nsight exports.

| Stage | SM throughput % | L1TEX % | L2 % | DRAM % | RT-core % |
|---|---:|---:|---:|---:|---:|
| Initial tracing | 40.0 | 15.6 | 31.3 | 11.7 | 11.4 |
| EPI preselection | 50.5 | 7.6 | 3.9 | 5.2 | 0.0 |
| Path shifts | 46.4 | 34.8 | 31.5 | 12.2 | 14.8 |
| Reservoir gather, approximate | 18.7 | 27.6 | 39.5 | 16.5 | -- |
| Initialization merge | 3.9 | 8.4 | 25.0 | 87.9 | 0.0 |

Percentages are Nsight fractions of peak sustained throughput, not wall-time
shares. Many individual gather/selection ranges are shorter than the sampling
interval, so adjacent passes contaminate their periodic averages. Apparent
RT activity in those short ranges is not evidence that gather traces rays.
Initialization is the clear bulk-bandwidth case, but its merge is only
2.139 ms of the ordinary frame.

The separate source-enabled capture collected **17,226,758 PC samples** with
an 8192-cycle warp-sampling interval and no dropped-data warnings. The raw
Shader Pipelines export identifies shaders directly, avoiding the short-marker
ambiguity when assigning stall samples:

| Shader | Registers/thread | Maximum theoretical resident warps/SM | Leading sampled states within this shader |
|---|---:|---:|---|
| shiftReuse | 128 | 16 | Math dependency WAIT 25.50%; LGSB 20.64%; selected 14.05%; instruction wait 10.20%; short scoreboard 10.11% |
| gatherReuse | 87 | 20 | LGSB 77.75%; load/store input throttle 8.07%; math dependency WAIT 4.20% |
| preselectWeightedNeighbors | 80 | 24 | Math dependency WAIT 37.90%; short scoreboard 20.68%; selected 12.11% |
| Initial rayGen | 128 | 16 | Instruction wait 32.97%; math dependency WAIT 20.24%; LGSB 17.78% |

LGSB denotes a long scoreboard dependency, associated with memory operations.
These percentages describe sampled warp residency, not additive milliseconds.
They include selected/not-selected states in the denominator. Nsight's
theoretical warp count and register count are static resource measurements;
the source-enabled shaders retain optimization, but image parity alone does
not prove binary identity with non-debug compilation. See NVIDIA's
[Shader Profiler definitions](https://docs.nvidia.com/nsight-graphics/UserGuide/shader-profiler.html).

Detailed-counter ranges show about 35% warp occupancy and 76% register-file
allocation during shifts. Together with the shader's 128-register requirement,
this makes reducing live register state a justified experiment. Local-memory
traffic is present, but it does not by itself prove spilling. A confirmed
compiler spill count was not obtained. Forward/reverse lanes share one shader;
this capture does not isolate their cost or distinguish visibility traversal
from Hybrid prefix replay. The source hierarchy was available, but further
GUI export failed with desktop-automation access denied; no function-level
cost split is claimed.

### Next experiments, ordered by strength of evidence and scope

1. **Defer full reservoir payload retrieval in gathering.** `gatherReuse`
   loads a source reservoir and calls `PathReservoir.merge()` for each slot,
   carrying the selected path payload across iterations. Try retaining only
   the scalar selection state and winning source/slot during the loop, then
   loading/copying the final winner's payload once. Keep candidate order, RNG
   calls, floating-point operation order, MIS, confidence and zero-weight
   behavior identical. This could reduce both dependent reads and live state;
   source code alone does not prove which loads the compiler already defers.
   Measure the compiled register count and shader-attributed stalls as well
   as ordinary time. Avoid adding another persistent buffer initially.
2. **Reduce live state in shifting, in an isolated variant.** Start with the
   common primary-reconnection path and shorten lifetimes of source/shifted
   reservoir and shading temporaries while retaining the existing shared
   transport body and Hybrid fallback. Compare register count, theoretical
   occupancy and ordinary shift time. Do not repeat broad body duplication or
   full shift/gather fusion without evidence: previous such attempts regressed.
3. **Leave selector coverage fixed during these experiments.** Preselection
   shows arithmetic/short-dependency pressure, rather than memory bandwidth.
   Further selector changes would confound the performance test with variance.

Both experiments should first preserve native images/reservoir hashes and
neighbour IDs across paired seeds, then use reversed-order ordinary timing.
Only a validated improvement merits fresh held-out error and matched-PT runs.
For scale, a hypothetical 10% shift saving is 3.86 ms; halving gathering is
4.47 ms. Those are targets, not predictions. Their combined ~8.3 ms would be
material against the historical PT efficiency gap, but a new matched-PT test
is required to establish an actual win.

### Artifacts and reproduction

- [Ordinary timing and image parity](../../build/lf-hardware-profile/20261014/baseline-analysis.json)
- [Detailed hardware counters](../../build/lf-hardware-profile/20261014/triage-6/hardware-summary.json)
- [Shader resources and sampled states](../../build/lf-hardware-profile/20261014/shaders-2/shader-summary.json)
- [Raw shader table](../../build/lf-hardware-profile/20261014/shaders-2/shader-pipelines.csv)
- [Capture status and validity](../../build/lf-hardware-profile/20261014/status.json)
- [Capture controller](../../tests/light_field/profile_lf_hardware.py),
  [worker](../../tests/light_field/profile_lf_hardware_worker.py),
  [analysis](../../tests/light_field/analyze_lf_hardware.py)

Capture commands: `profile_lf_hardware.py baseline|triage|shaders --attempt N`
with a new attempt number. Counter analysis: `analyze_lf_hardware.py triage-6`.
Shader table analysis: `analyze_lf_hardware.py shaders-2 --shaders`. The shader
CSV is exported from Nsight's Shader Pipelines table. Its malformed summary
columns are ignored; named stall-count columns sum exactly to the trace total
and every row agrees with the exported Samples fraction. Failed permission,
timestamp-overflow and dropped-sample attempts are excluded from conclusions.

## Audit against Falcor 9 single-view ReSTIR PT and AreaReSTIR (2026-10-14)

This is a source and estimator-accounting audit, before implementing the next
optimization. It compares the current LF code with this checkout's Falcor 9.0
base, `759aad033ff610fb0d82c74f7e0a508d0096d5f2`. The ordinary spatial resampling,
retrace, workload generation, precomputed-shift, shifted-primary-hit and common
resampling shaders have no working-tree differences from that base. The shared
transport shaders have the LF adaptations described below. No renderer changes,
new renders, timing measurements or matched-PT runs were made for this audit.

The current performance subject is the preceding four-tree uniform EPI run:
native Cornell, Point, Hybrid, three rounds, six neighbours, full sampling,
temporal off, primary emission separate and DI reused. These conclusions also
describe the shared LF shift/gather backend used by PrunedRace. Differences in
selector work and accepted neighbours must still be measured separately.

### Two corrections to the earlier architectural description

**Standard Falcor is also a multi-pass implementation.** Its compact spatial
schedule generates a replay workload, retraces Hybrid prefixes, then resamples.
Unpaired resampling evaluates the final connections and merges them in one
shader. Paired-neighbour mode adds a separate complete-shift precomputation
pass; AreaReSTIR can add a shifted-primary-hit pass. Therefore, merely splitting
LF shifting and gathering is not evidence of a departure from all standard
paths, nor evidence that merging the passes must be faster.

**Standard gathering also loads complete source reservoirs in its loop.**
`SpatialResampling` reads `prevReservoirs[neighborOffset]` and calls the shared
`PathReservoir.merge()`, carrying the selected path payload. Deferring the final
winner's payload would be a new optimization for both implementations, not a
missing optimization already present in standard Falcor. Source-level reads
do not establish which fields the compiler already delays or eliminates.

Sources: [spatial schedule](../../Source/Modules/ReSTIRPathTracing/ReSTIRPathTracing.cpp),
[standard merge](../../Source/Modules/ReSTIRPathTracing/SpatialResampling.cs.slang),
[shared reservoir](../../Source/Modules/ReSTIRPathTracing/PathReservoir.slang).

### Differences, rationale and whether LF requires them

| Aspect | Standard single view / AreaReSTIR | Current full-sampling LF | Assessment |
|---|---|---|---|
| Measurement targets | One RGB target per pixel; Area also stores film/lens coordinates | Three physical-channel targets per panel pixel, with potentially different calibrated views | Required by the chosen interlaced full-sampling representation. Native counts are 3,686,400 versus 11,059,200. |
| Path payload | RGB path data, with extra camera coordinates for Area | RGB path data plus a 16-byte LF target/filter sample | Cross-channel reuse still needs RGB transport data. The current uncompressed LF record is 96 bytes versus 80 for ordinary single view; Area's film/lens record also adds 16 bytes. Point-only metadata packing is an optional specialization. |
| Hybrid prefix replay | Compact schedule queues paths requiring replay (`rcVertexLength > 1`) into a separate replay shader | Each active directed shift runs replay, when needed, inside the complete LF shift shader | Optional architecture. The LF adapter unifies actual LF rays, filtered samples and repurposing. A separate prefix-only shader could reduce live state in the common connection shader, but adds scheduling and buffer costs. |
| Complete connection / merge | Unpaired mode evaluates and merges locally; paired mode precomputes complete connection results | Stores a 20-byte forward result, then a separate gather reloads source reservoirs | Optional performance tradeoff. The standard paired record also stores integrand, Jacobian and updated connection Jacobian. Prior LF fusion experiments regressed; they do not establish that every split or fusion strategy is inferior. |
| Reciprocal neighbours | Default paired mode uses a reciprocal pattern so the opposite endpoint can reuse the same directed shift result | EPI and PrunedRace choose independent lists, without guaranteed reciprocal edges | Cannot apply the ordinary reciprocal LUT without changing coverage. Deduplicating actual mutual edges might preserve selection, but requires lookup and cost validation. Our six-neighbour single-view controls used unpaired mode, so pairing does not explain those historical wins. |
| Neighbour geometry gate | Ordinary single view rejects incompatible depth/normals before replay; Area's corresponding gate is optional | Current uniform EPI has no extra hard normal/depth rejection; LF gated disk implements the ordinary rule | A deliberate selection difference, not a transport requirement. EPI proximity alone does not guarantee surface compatibility. Adding a gate changes both workload and variance. |
| Scratch and dispatch | Whole-image spatial passes, with replay queues and temporary buffers | Fixed-capacity candidate/forward scratch, reused across batches | Bounds memory for 11 million targets and general LF modes. Six slots give 174,720 targets per batch, 64 batches, and 576 selection/shift/gather dispatches across three rounds, plus 43 preselection dispatches. These counts do not measure launch overhead. There are no CPU waits between LF rounds. |
| Reservoir banks | Two ordinary reservoir banks | Four banks retained for fresh sources, initialized targets, reuse and history/general repurposing paths | Not all of this is intrinsically required with repurposing and temporal reuse off. Current reservoir allocations are about 4.247 GB versus 0.590 GB for ordinary single view, or 7.2 times; this is allocation, not measured traffic. |
| Storage locality | 16-by-16 tiles with Morton ordering inside each tile | Linear physical-subpixel IDs and one-dimensional 64-thread groups | The LF choice makes target/group addressing simple. A tiled storage mapping is possible without changing physical target identity, but improved locality for EPI's distributed addresses is unproven. |
| MIS confidence | Uses central and neighbouring reservoir counts `M` in pairwise weights | Uses unit proposal confidence; stores/caps `M` separately | Intentional normalized-proposal estimator policy, not an LF measurement requirement. It can change variance when counts differ. See the algebra check below. |

Relevant source entry points:
[LF host schedule](../../Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp),
[LF shift adapter](../../Source/Modules/ReSTIRPathTracing/LFShift.slang),
[LF selection/shift/gather](../../Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang),
[standard replay workload](../../Source/Modules/ReSTIRPathTracing/GenerateRetraceWorkload.cs.slang),
[standard replay](../../Source/Modules/ReSTIRPathTracing/SpatialPathRetrace.cs.slang),
[paired precomputation](../../Source/Modules/ReSTIRPathTracing/SpatialPrecomputeShiftBuffer.cs.slang),
[standard tiled addressing](../../Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingParams.slang).

The retained Direct LF schedule had an empirical reason: on the older
Reconnection workload, removing compaction for all complete shifts reduced
ordinary frame time from 66.068 to 59.903 ms. That is not a test of standard
Falcor's narrower strategy of compacting only Hybrid prefix replay. The existing
LF Fused variant also keeps replay inside the forward shift/merge shader.
Neither historical result rules out testing separate Hybrid replay on the
current four-tree Hybrid workload. See
[the historical execution experiment](REUSE_EXECUTION_PERFORMANCE.md).

### Primary hits, camera calculations and AreaReSTIR

Point-mode LF already reads its initial primary-hit cache for reuse. It no
longer performs one primary intersection per directed shift. It nevertheless
reconstructs the destination LF ray and, for Hybrid, its primary shading data
and footprint for each active shift. The prepared-shading optimization avoids
a duplicate preparation inside a common individual shift, not repetition
across all six forward neighbours.

Ordinary single-view resampling obtains the central primary hit, ray and
footprint before its neighbour loop. It still performs material preparation
inside the shared connection evaluator: the standard implementation does not
cache a complete material/shading result once for all operations either.

LF ray construction also repeats calibrated view/phase arithmetic, including
the retained double intermediates needed at interlace phase wraps. The
calibrated ray is a real LF requirement; recomputing its invariant components
for every shift is not. Existing EPI guidance already retains calibrated view
information. Reusing exact cached values is a possible experiment; this audit
does not assign any milliseconds to calibration or claim that approximate
arithmetic would preserve addresses or images.

AreaReSTIR does not solve filtering by using one unchanged VBuffer hit for every
proposal. For its ordinary film/lens shift, it transports the source sample's
film/lens coordinates, traces the destination primary ray, and saves a hit for
that shifted sample. Its special depth-of-field reconnection solves the lens
sample and can reuse the source hit with a Jacobian. LF's filtered adapter
similarly transports normalized filter coordinates and obtains the appropriate
destination hit; it currently does so inside the shift. The point-mode cache
cannot simply be reused for arbitrary transported filter coordinates.

Sources: [LF measurement](../../Source/Modules/ReSTIRPathTracing/LightField.slang),
[primary-hit helpers](../../Source/Modules/ReSTIRPathTracing/ResamplingCommon.slang),
[Area shifted primary hits](../../Source/Modules/ReSTIRPathTracing/SpatialTraceShiftedPrimaryHits.cs.slang).

### Estimator differences that a performance refactor must preserve

Both implementations normalize the initial RIS trees into one reservoir and
reset its `M` to one. Four initial trees do not create four persistent reuse
reservoirs per target. In the current LF luminance-initial-RIS mode, round one
reads the untouched fresh luminance reservoirs as neighbour sources while its
central target has been converted to the owning physical channel. Later rounds
read preceding-round channel-target reservoirs. Consequently, removing fresh
storage or bypassing initialization requires respecting those different target
functions; it is not just deleting an identity copy.

For n neighbours, LF's forward pair coefficient before final normalization is
`pSource / (pSource + pDestinationTimesJ / n)`. The central coefficient is one
plus the complementary reverse terms. LF divides the combined estimator by
`n + 1`; reservoir history confidence never supplies that divisor.

Standard Falcor includes the source/central `M` ratios directly in its pairwise
coefficients. If central and neighbouring counts are all equal, its coefficients
reduce to the LF coefficients including the outer `1/(n+1)`, given identical
target-density inputs and selected proposals. A CPU arithmetic check of 4,096
positive-input cases, spanning one through sixteen neighbours, found maximum
absolute differences of 1.11e-16 for forward and 4.44e-16 for central coefficients.
This is algebra verification, not a renderer correctness or convergence test.

Unequal counts can produce quite different coefficients. With central `M=1`,
neighbour counts 7 and 1, and every target density/Jacobian term equal to one,
standard coefficients are approximately `(0.69136, 0.09877, 0.20988)` for the
two neighbours and central sample; LF coefficients are
`(0.22222, 0.22222, 0.55556)`. Both sets sum to one. The difference is a weighting
policy, not evidence of a missing normalization. Boundaries and geometry
rejection can make counts unequal after rounds; their actual effect on the
current benchmark has not been measured here. Changing this policy would be a
separate variance experiment, not an image-preserving optimization.

LF's unit-confidence policy treats normalized imported reservoirs as proposals;
its existing conditional pairwise accounting is documented in
[weighted-neighbour estimator accounting](WEIGHTED_NEIGHBORS.md). Reservoir
counts are not measured effective independent sample counts after repeated
reuse, so adopting the ordinary confidence heuristic is not guaranteed to help.
The [saved CPU check](../../build/lf-hardware-profile/20261014/implementation-audit-algebra.json)
records its assumptions and results.

Decoupled shading is another distinction to interpret carefully. Ordinary RGB
ReSTIR can explicitly sum weighted RGB contributions instead of shading only
the final selected path. In full-sampling LF, reuse targets the physical output
channel itself. For a finite positive selected channel value f, final
normalization gives `W = sumWeights / ((n+1)*f)`, so resolving `f*W` cancels the
last scalar selection. This is the analogous final-resampling cancellation for
that channel, not equivalence between all LF and RGB estimators, and not removal
of initial RIS or earlier-round randomness. Enabling the unsupported ordinary
decoupled-shading switch in LF is therefore not a demonstrated missing gain.

Current LF separates primary emission while retaining direct-light reuse,
matching the ordinary non-Area single-view policy on those choices. Historical
separate-DI runs used a different configuration. Area modes can resample primary
emission because their camera/filter sample is part of the reservoir domain.

### Shared transport and deliberate numerical changes

LF still uses Falcor's `TraceReplayedPath`, reconnection evaluator, visibility,
material classification and reservoir merge. It is not a separate replacement
path tracer. There are LF-only numerical and measure adaptations: calibrated
primary origins; consistent triangle reconstruction; emissive NEE geometry
using unoffset positions and the light sampler's packed normal; punctual-light
inverse-square falloff in the integrand; tangent-form GGX evaluation; and early
rejection of invalid/zero transport. These were introduced for identity/inverse
transport consistency and avoiding useless work. Transport geometry is now
FP32; the older all-double geometry description is superseded. Only the precise
calibration policy retains its double intermediates.

These changes mean LF and ordinary single view are not globally bitwise-identical
transport implementations even when camera domains coincide. They should be
kept explicit in any parity test, rather than silently removed as overhead.
The punctual-light adaptation is not active for Cornell's mesh emitter.
Sources: [shared shift](../../Source/Modules/ReSTIRPathTracing/Shift.slang),
[LF geometry](../../Source/Modules/ReSTIRPathTracing/LFGeometry.slang),
[GGX adaptation](../../Source/Falcor/Rendering/Materials/IsotropicGGX.slang).

### Consequence for the next optimization

The strongest specific execution difference to investigate is separation of
Hybrid prefix replay from ordinary connection evaluation, following the standard
compact path while preserving LF target functions, candidates, MIS and RNG.
First establish how many shifts actually require a prefix and compare compiled
resources for the common and replay paths. Queue and scratch overhead must be
included in ordinary frame timing. The existing 128-register LF shift shader
makes this plausible, but no comparable single-view hardware capture exists:
the audit does not prove that its register count is lower or that this change
will be faster.

Deferring gather payload retrieval remains a small, independent experiment
supported by LF's long-scoreboard profile, with the corrected understanding that
it is new for both paths. Reusing invariant point-camera work and specializing
initialization/bank storage for full sampling are further optional changes.
Avoid changing confidence weights, gating or reciprocal-neighbour coverage in
the same test. Also avoid another general shift/gather fusion justified solely
by calling the standard implementation fused: that description omitted its
separate prefix replay and paired precomputation.

This audit identifies implementation choices worth testing; it establishes
neither an equal-time win nor a fundamental inability of LF reuse to beat PT.

## LF execution experiments and retained optimizations (2026-10-14)

Implemented and screened separate Hybrid-prefix replay, deferred gather payload loading, cached point-view lookup, and identity-initialization bypass. Retained the latter initialization change and deferred gathering, after isolated and combined validation. No matched PT or new hardware-counter capture was run.

Native Cornell 1440x2560, four RIS trees, three rounds, six neighbours, uniform EPI eight bins/three rows, Point, Hybrid, repurposing and temporal off, primary emission separate, DI reused. Coverage, RNG, MIS, target functions and emission policy are unchanged.

### Final production comparison

Fresh processes in original/production/production/original order, using the archived pre-change DLL and byte-identical original shaders for the control (no experimental host hooks). Each process has 32 fenced profiler-off wall-time trials split around a separate 32-frame GPU timestamp segment. Table values average the two process medians for wall time, and the timestamp means for stages; they need not sum.

| Version | Frame ms | Shift GPU ms | Gather GPU ms | Initialization GPU ms |
|---|---:|---:|---:|---:|
| Baseline | 95.301 | 38.750 | 9.005 | 3.662 |
| Retained production | 90.893 | 38.875 | 7.961 | 1.577 |

Frame reduction: **4.63%**. Process medians: baseline [95.07914999994682, 95.52365000126883], production [90.84784999868134, 90.93754999958037].

| Version | RMSE | relRMSE | MAPE % | ms * mean(RMSE squared) | ms * mean(relRMSE squared) | ms * mean(MAPE squared) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.07204673 | 0.18393579 | 10.56369 | 0.494687 | 3.224371 | 1.063485 |
| Retained production | 0.07204673 | 0.18393579 | 10.56369 | 0.471803 | 3.075210 | 1.014288 |

Errors remain bitwise unchanged. Scoring uses every physical LF channel against the existing 16,384-SPP Point reference, epsilon=0.01*mean(reference); MAPE is a fraction in the time-error formula. Eight seeds are exact replay validation, not held-out quality tuning. No equal-time PT win is established.

### What the isolated experiments established

| Variant | Frame ms | Relevant GPU costs ms | Disposition |
|---|---:|---|---|
| baseline | 95.083 | Reference: 38.800 | Reference |
| split | 96.269 | Common shift + prefix + replay connection: 32.465 + 4.058 + 3.875 | Rejected: slower and not bitwise |
| late | 94.384 | Gather: 8.039 | Retained with initialization |
| cached | 93.143 | Shift: 37.141 | Rejected: numerical output changes |
| init | 91.910 | Initialization: 1.577 | Retained |

The separate initialization/combined/combined/initialization block measured 91.955 versus 91.101 ms. This supports the combined change beyond initialization alone. Small standalone frame gains should be interpreted alongside the saved per-process variation.

Native histograms over eight seeds show 3.42-3.52% of active directed shifts have rcVertexLength>1, depending on round/direction. This counts replay eligibility; actual replay additionally requires a valid destination primary hit. The split shader reduced common-connection time, but its two additional passes, queue and scratch costs outweighed the saving. Its maximum image difference was 7.63e-6 and neighbour IDs matched; reservoir hashes did not. This rejects this particular split layout, not every possible replay schedule. No register/spill reduction or lower single-view register count is claimed.

The correct point-view cache is the EPI primary-guide buffer, not the general joint-guidance buffer (unused in this configuration). The corrected cached-view variant saved time but changed output: mean paired image-difference RMSE about 4.73e-6, worst absolute difference 0.0558 across eight native seeds, with identical neighbour IDs. The precise source of the numerical difference has not been localized, so it was not integrated. The initial wrong-buffer trial is explicitly excluded.

### Retained implementation and validation

- Gathering keeps the scalar selection sum and winning source/slot, then retrieves the final path payload once. Candidate order, RNG calls, operation order, invalid-weight handling, confidence and final normalization are preserved.
- Point full-sampling initialization reads its identity-shift input directly from the fresh reservoir, avoiding the full-reservoir scratch write/read and empty anchor-shift dispatches. The original channel conversion and merge still run.
- Both optimizations are restricted to interlaced Point, repurposing off, temporal off and transport validation off; gather additionally requires Direct/eligible Auto scheduling. Other configurations retain the general paths. No persistent cache was added and four-bank allocation is unchanged.
- Production images, full final-reservoir/emission hashes and sampled neighbour IDs match the old implementation for eight native Cornell seeds, plus two seeds each for small glass, three-neighbour EPI and original Gaussian PrunedRace with six neighbours. The experimental baseline also matches all eight archived production images.
- Release build succeeded. Source, deployed shaders, isolated runtime and DLL hashes were checked. Experimental host fields, replay buffers, environment switches and changes to LFShift.slang were removed from production. An initial integration launch with stale objects after restoring header timestamps was excluded; header dependencies were rebuilt before accepted validation.

Evidence: [final measurements and hashes](../../build/lf-execution-audit/20261014/results.json), [all timing arms](../../build/lf-execution-audit/20261014/timings.json), [per-seed errors](../../build/lf-execution-audit/20261014/errors.json), [replay histograms](../../build/lf-execution-audit/20261014/replay-histogram.json), [exact patch](../../build/lf-execution-audit/20261014/integration.patch). Reproduction: `tests/light_field/experiment_lf_replay_gather.py` and `finalize_lf_execution_audit.py`; frozen original, experimental and accepted sources are retained beside the artifacts. The experiment generator refuses to overwrite unrelated source changes.

## Cached point-view rounding investigation and fix (2026-10-14)

The current-frame EPI guide's angular coordinate is now reused by eligible Point spatial-reuse shifts. This builds on the retained identity-initialization and deferred-gather optimizations above. No neighbour, transport, target-function or lighting policy changed. No new cache allocation or extra pass was added.

### Cause and evidence

The earlier unconditional cached lookup did not read stale or differently rounded view coordinates. Two small Cornell seeds checked every active directed shift (about 3.3 million each): cached and recomputed view bits matched. However, independently compiled baseline/cached shaders produced different camera-ray origins and directions. At destination 20736, both recorded view -24.82592010498047; origin.x was -0.4570244252681732 versus -0.4570244550704956. The point-hit cache was identical, but the changed ray direction still enters view-dependent shading, footprints and Hybrid replay.

The same-shader ray comparison initially hid the effect: co-compilation could share arithmetic. Separate diagnostic builds preserved their respective uninstrumented image results and exposed the origin differences. Additional intermediate-output instrumentation itself changed some cached results, demonstrating that this is sensitive to generated code.

DXIL inspection showed that unconditional lookup removed all six FP64 arithmetic operations used by calibration. Adding `precise` to the cached center did not help. An explicit FP64 product/cast was optimized back to FP32 and also failed. A diagnostic FP64 divide/multiply round trip, which returned the same float view, restored exact images. Retaining the genuine runtime cache-validity branch and original calibration fallback also restored exact output, while allowing the cached branch to skip calibration. This localizes the issue to shader-code-generation-dependent FP32 ray rounding, not cache contents. Multiplication reassociation explains the sampled changed origins but does not explain every sampled value; the exact native GPU instruction transformation was not established. No new hardware capture was made.

### Production scope and validation

`LF_CACHE_POINT_VIEW` is enabled for Direct/eligible Auto scheduling, interlaced Point, repurposing off, temporal off, transport validation off, and an available initial-primary EPI guide. A uniform check of the actual capture flag, filter and representation guards the lookup. The original `gLF.center()` path remains compiled as the fallback; removing it previously changed numerical results. Other configurations compile the existing path. The cache comes from this frame's initial tracing, including misses, and is immutable during reuse.

The Release build passed. Eight native Cornell seeds have bitwise-identical images, complete final reservoir/emission hashes and sampled neighbour IDs against the archived accepted renderer. Two seeds each also passed for rolled camera, glass, three neighbours, one tree, Reconnection shifts, original Gaussian PrunedRace, Gaussian primary filtering, and nominal EPI guidance. The last three configurations exercise the existing path. Separate profiler-off validation images also matched for every final timing process. These are measured equivalence checks on the current GPU/compiler/driver, not a promise of identical lowering across future toolchains.

### Final production timing

Native Cornell 1440x2560, four trees, three rounds, six neighbours, uniform EPI eight bins/three rows, Point, Hybrid, full sampling, temporal off, primary emission separate and DI reused. The control includes the previous initialization/gather optimizations. Fresh processes run baseline/production/production/baseline. Each has 32 fenced profiler-off wall-time trials and a separate 32-frame GPU timestamp segment; wall values average process medians and stages average timestamp records.

| Timing | Before cached view | Production cached view |
|---|---:|---:|
| Frame ms | 90.209 | 89.003 |
| Shift GPU ms | 38.642 | 37.157 |
| Gather GPU ms | 7.927 | 7.941 |
| Initialization GPU ms | 1.577 | 1.577 |

Frame time decreased 1.34%; shifting decreased 3.84%. Process medians: baseline [89.68900000218127, 90.7284000004438], production [88.91649999713991, 89.09024999957182]. Stage values need not sum to wall time.

Errors remain RMSE 0.07204673, relRMSE 0.18393579, MAPE 10.56369%. The existing physical-channel error formulas and 16,384-SPP Point reference are unchanged. Time-error uses milliseconds times the mean squared per-seed metric (MAPE as a fraction): RMSE 0.468252 -> 0.461996; relRMSE 3.052068 -> 3.011288; MAPE 1.006655 -> 0.993204. No matched PT run or equal-time PT win is claimed.

Evidence: [results and hashes](../../build/lf-cached-view/20261014/results.json), [coordinate counters](../../build/lf-cached-view/20261014/coordinate-diagnostics.json), [independent ray differences](../../build/lf-cached-view/20261014/ray-dump-differences.json), [integration patch](../../build/lf-cached-view/20261014/integration.patch), and archived per-case parity JSON, shaders, DXIL, profiles and logs in that directory. Reproduction: `experiment_lf_cached_view.py` and `finalize_lf_cached_view.py`. The failed first intermediate-dump shader compile is excluded from results; diagnostic variants are confined to the isolated runtime and absent from production.

## Shift direction ordering and shared-primary preparation experiments (2026-10-14)

Retained only direction grouping inside the existing shift dispatch. Forward and reverse shifts now occupy contiguous thread ranges for the eligible cached-Point-view path. Candidate pairs, RNG, transport arithmetic, MIS and output addresses are unchanged. The general scheduling path remains compiled for other configurations. There is no additional cache, scratch allocation or dispatch.

Workload: native Cornell 1440x2560, four RIS trees, three reuse rounds, six neighbours, uniform EPI eight bins/three rows, Point, Hybrid, full sampling, temporal off, primary emission separate and DI reused. This is a shift-stage experiment, not a matched-PT benchmark.

### Production validation and timing

Release build passed. Eight native seeds match the accepted cached-point-view renderer bitwise in images, full final reservoir/emission hashes and sampled neighbour IDs. Two seeds each also pass for 143x255 partial batches, three-neighbour EPI, glass, Gaussian primary filtering and original Gaussian PrunedRace. Every final profiler-off validation image also matches. Source/deployment/runtime hashes are audited below.

Final fresh-process order: old/production/production/old. Each process contains 32 fenced profiler-off wall-time trials and a separate 32-frame GPU timestamp segment. Frame values average process medians; stage values average timestamp records and need not sum to wall time.

| Version | Frame ms | Shift GPU ms | Gather GPU ms | Preselection GPU ms |
|---|---:|---:|---:|---:|
| Before ordering | 89.123 | 37.302 | 7.958 | 12.619 |
| Retained production | 88.467 | 36.526 | 7.956 | 12.621 |

Frame reduction 0.74%; shift reduction 2.08%. Process medians: old [88.64565000112634, 89.60030000162078]; production [88.25845000319532, 88.67579999787267]. This is a small optimization, not evidence of an equal-time PT win.

Errors are unchanged: RMSE 0.07204673, relRMSE 0.18393579, MAPE 10.56369%. Physical LF channels and the existing 16,384-SPP reference remain the scoring basis.

| Metric | Before ms * mean(error squared) | After |
|---|---:|---:|
| RMSE | 0.462617 | 0.459212 |
| relRMSE | 3.015334 | 2.993145 |
| MAPE | 0.994539 | 0.987220 |

### Screening and diagnostic findings

| Variant | Processes | Frame ms | Combined shift ms | Forward ms | Reverse ms |
|---|---:|---:|---:|---:|---:|
| baseline | 2 | 89.030 | 37.316 | 0.000 | 0.000 |
| direction | 2 | 88.480 | 36.578 | 0.000 | 0.000 |
| shared | 2 | 89.212 | 37.235 | 0.000 | 0.000 |
| warps | 1 | 88.976 | 36.953 | 0.000 | 0.000 |
| shared-warps | 1 | 90.014 | 37.922 | 0.000 | 0.000 |
| split | 1 | 90.327 | 0.000 | 21.732 | 17.108 |
| split-shared | 1 | 91.861 | 0.000 | 22.436 | 17.482 |
| nostats | 1 | 91.465 | 39.510 | 0.000 | 0.000 |
| direction-nostats | 1 | 89.855 | 37.788 | 0.000 | 0.000 |

Zero stage entries denote an absent timing scope, not zero-cost shift work.

The separate-direction diagnostic dispatches the same shift body twice, with a uniform direction argument, then gathers. Its sum includes the costs of the changed schedule and extra dispatch/barrier; it is not an exact additive decomposition of the production mixed dispatch. Its small quality checks and native validation capture are bitwise identical. Forward work is more expensive even though forward and reverse active counts are nearly equal.

The shared prototype elected an active forward lane per destination within a 32-lane wave, computed the ray/hit/primary ShadingData/footprint there, and broadcast the fields. Each source retained its own replay, connection, visibility, Jacobian and output. Reverse shifts retained separate preparation. This avoided persistent storage and extra passes, but the sharing implementation did not beat simple ordering. It was rejected. Its two small quality seeds and native profiler-off validation images are bitwise identical; it did not receive the retained variant's full eight-seed native reservoir validation.

An adjacent-warp ordering variant and its shared-preparation version were also screened. The final partial block retained interleaved tokens so no tail candidates were dropped. These are isolated experiments, not production code.

The two active-shift statistics calls are unconditional in production, even when measureReuseSuccess is false. They are diagnostic counters, not inputs to transport or reservoir weighting. Direction grouping reduces the number of nonzero wave atomic updates. Counter-free probes explicitly omit these calls, so their counters are unavailable. They isolate instrumentation sensitivity, including any consequent compiler changes, rather than measuring a pure additive atomic latency. The retained production continues reporting the existing exact counters.

Removing the counters made both screened layouts slower, while their native validation images remained bitwise identical. This rejects straightforward counter removal on this build; it does not mean atomics intrinsically improve performance. Grouping still helped in the counter-free probes, so the ordering benefit cannot be assigned solely to fewer atomic updates. Native instruction scheduling/register allocation was not established as the cause of the counter-free regression.

### Hardware evidence and remaining limitation

Fresh CLI GPU Trace captures used the same native workload with Falcor timestamp profiling disabled, debug markers enabled, clocks unaltered, and no readbacks in the steady workload. Hardware timings are not substituted for ordinary benchmark timings.

| Variant | Occupancy % | Register file allocated % | SM throughput % | DRAM % | RT % |
|---|---:|---:|---:|---:|---:|
| baseline | 36.43 | 76.37 | 47.01 | 13.43 | 15.40 |
| production | 36.04 | 75.41 | 46.58 | 13.94 | 15.73 |
| shared | 36.16 | 75.63 | 46.57 | 13.75 | 15.26 |

Selected range-attributed warp-state sample fractions (including selected/not-selected states in the denominator):

| Variant | Math dependency WAIT % | L1/TEX long scoreboard % | RT long scoreboard % | No instruction % | Selected % |
|---|---:|---:|---:|---:|---:|
| baseline | 17.60 | 28.95 | 4.88 | 9.06 | 11.09 |
| production | 17.36 | 27.72 | 4.92 | 10.40 | 11.20 |
| shared | 17.49 | 26.48 | 4.90 | 10.66 | 11.14 |

Neither tested change substantially increased measured occupancy. Low DRAM and RT throughput alongside memory/dependency stalls is consistent with a latency/occupancy limitation rather than saturation of those units, but these range counters do not identify the responsible source function. The sharing experiment did not recover a large preparation cost; its broadcast/control overhead is a plausible offsetting cost, not a measured per-function attribution.

Range stall distributions, valid metric coverage and raw captures are retained in the hardware directories. Periodic samples overlap short dispatch/marker boundaries. Register-file allocation is not a physical registers-per-thread count; stall-sample fractions are not wall-time fractions.

Function/line attribution and a new physical register/spill count were not obtained through the available CLI exports. NVIDIA documents source/function views and CSV export through the Shader Profiler UI; no new claim about a particular transport function dominating is made. See [NVIDIA Shader Profiler documentation](https://docs.nvidia.com/nsight-graphics/UserGuide/shader-profiler.html).

Evidence: [results and hashes](../../build/lf-shift-sharing/20261014/results.json), [all timing processes](../../build/lf-shift-sharing/20261014/timings.json), [production patch](../../build/lf-shift-sharing/20261014/integration.patch). Frozen variants, controls, parity JSON, captures and logs are in that artifact directory. Reproduction: `experiment_lf_shift_sharing.py` and `finalize_lf_shift_sharing.py`. A repaired prototype compile error, a repaired diagnostic-source newline warning, and an unchanged-file newline hash assertion are excluded from measurement results. Temporary diagnostic host code was restored before the production build.


## Fresh current-runtime single-view shift control (2026-10-14)

Native Cornell, four trees, three rounds, six proposals, Point/Hybrid, primary emission separate with direct-light reuse; temporal and repurposing off. Three rotated timing processes per arm, separate four-seed exact active-count diagnostics. Explicit decoupled shading off. Both disk controls use radius eight and the single-view geometry gate. EPI retains uniform eight-bin/three-row selection.

| Method | Frame ms | Replay/shift + merge ms | Active directed shifts (million) | ms per million targets | ms per million active shifts |
|---|---:|---:|---:|---:|---:|
| sv | 22.317 | 13.627 | 110.816 | 3.696 | 0.1230 |
| lf-disk | 77.975 | 43.228 | 261.110 | 3.909 | 0.1656 |
| lf-epi | 88.581 | 44.592 | 330.862 | 4.032 | 0.1348 |

EPI costs 9.08% more per target and 9.60% more per active directed shift than single view; LF disk costs 5.74% and 34.63% more respectively. Disk accepts fewer LF shifts (23.61 per target versus 30.06 single-view); EPI executes 29.92. Thus target normalization alone hides work differences. Combined single-view cost includes its separate Hybrid replay, while LF replay is inline. These are amortized stage costs including merge overhead, not individual shift latency. No equal-time PT or quality campaign was run.

Single-view counters use an otherwise diagnostic age texture with temporal OFF and export through dupMap; four native images are bitwise identical with/without counters. Counter runs are separate from timings. Repeated timing validation captures match, common transport options match, and all private runtime bytes were restored. Production source was untouched. EPI alone activates cached Point-view coordinates/direction grouping. Different paths, gates, replay and memory behavior prevent causal attribution of the residual gap.

[Report and limitations](../../build/lf-sv-current-profile/20261014/REPORT.md), [results](../../build/lf-sv-current-profile/20261014/results.json), [runner](../../tests/light_field/profile_lf_sv_current.py), [reducer](../../tests/light_field/analyze_lf_sv_current.py).


## Current equal-time confirmation and two-round full-sampling win (2026-10-14)

The optimized four-tree, three-round EPI preset is near the PT RMSE crossover. Eight new held-out seeds give 87.936 ms, RMSE 0.071979, relRMSE 0.183829 and MAPE 10.571%. Conservative PT25 takes 85.422 ms with 0.072677/0.268062/15.762%; PT26 takes 88.493 ms with 0.071321/0.262699/15.476%. EPI beats PT25 raw errors but has 0.98% higher time-MSE, and PT26 fits the post-quality block. This three-round result is not a robust equal-time RMSE win. EPI nevertheless improves RMSE/relRMSE/MAPE time-errors versus the matched-three-round gated disk by 44.45%/55.79%/47.57%.

A four-historical-seed screen then compared 6-neighbour/3-round, 6/2 and 3/3 configurations, all with four initial trees. Reducing rounds improved RMSE time-error by 6.89%; reducing neighbours worsened all time-error metrics. The selected 6/2 candidate underwent fresh matched-PT timing and eight-held-out-seed quality confirmation, without tuning on its holdout.

| Method | Frame ms | RMSE | relRMSE | MAPE % | t RMSE squared | t relRMSE squared | t MAPE squared |
|---|---:|---:|---:|---:|---:|---:|---:|
| epi | 71.543 | 0.077093 | 0.219361 | 12.576 | 0.425209 | 3.442685 | 1.131564 |
| pt20 | 69.764 | 0.081258 | 0.299482 | 17.488 | 0.460644 | 6.257159 | 2.133617 |
| pt21 | 73.068 | 0.079321 | 0.291788 | 17.091 | 0.459736 | 6.221043 | 2.134434 |

This is a full-sampling LF joint-reuse matched-frame win for native Cornell with four trees, two rounds, six neighbours, uniform EPI eight bins/three rows, Point/Hybrid, primary emission separated and DI reused. Repurposing and temporal reuse are off. Physical-subpixel full-illumination errors; no luminance conversion. All eight held-out seeds beat PT20 and slower adjacent PT21 in all three errors. Time-error gains versus PT20 are 7.69% RMSE, 44.98% relRMSE and 46.96% MAPE. The PT20/21 boundary is stable in both timing blocks. Paired MSE ratio to PT20 is 0.9001 with seed-only 95% interval [0.8969,0.9037]. Timing/reference uncertainty are not part of that interval.

Each confirmation uses three timing processes before and after quality (24 warmups,16 fenced measured frames,2s preconditioning each); profiling/capture/readback excluded. PT is the largest integer fitting both blocks, with adjacent SPP also reported. Initial reference-compatible PT14 and current baseline validation images replay bitwise. Every quality arm passes deterministic first-seed replay; runtime hashes, effective settings, camera and device are audited. Existing 16,384-SPP reference and formulas retained. Renderer source/defaults were not changed. This establishes the tested preset, not a guarantee across scenes or an unbiasedness proof.

Two rounds improve RMSE time-error 6.67% versus three rounds on the same held-out seeds, but three rounds remain better for relRMSE/MAPE time-error. Further parameter selection should use separate data.

[Three-round EPI/disk/PT comparison](../../build/lf-current-equal-time/20261014/REPORT.md), [historical-seed screen](../../build/lf-four-tree-reuse-screen/20261014/REPORT.md), [two-round confirmation](../../build/lf-current-equal-time/20261014/two-round-confirmation/REPORT.md), [confirmation results and uncertainty](../../build/lf-current-equal-time/20261014/two-round-confirmation/results.json). Reproduction: `benchmark_lf_current_equal_time.py`, `screen_lf_four_tree_reuse.py`, `confirm_lf_two_round_equal_time.py` in tests/light_field; exact controller copies and hashes are stored with artifacts.

## Gaussian-filtered four-tree/two-round confirmation (2026-10-14)

The Point RMSE win does not transfer to the calibrated 3D Gaussian measurement filter in this test. Only the LF filter changes from the winning preset: four initial trees, two rounds, six uniform EPI neighbours, eight bins/three rows, native Cornell, Hybrid, full sampling, primary emission separated, DI reused and temporal reuse off. The filter uses the existing Looking Glass Go correlated spatial/angular calibration and a Mahalanobis truncation radius of three. This is Gaussian measurement filtering, not Gaussian neighbour weighting.

| Method | Frame ms | RMSE | relRMSE | MAPE % | t RMSE squared | t relRMSE squared | t MAPE squared |
|---|---:|---:|---:|---:|---:|---:|---:|
| EPI 4 trees / 2 rounds | 81.496 | 0.273363 | 0.255889 | 13.410 | 6.090831 | 5.336674 | 1.465430 |
| Matched PT22 | 81.147 | 0.136487 | 0.294861 | 17.186 | 1.511788 | 7.055167 | 2.396679 |
| Adjacent PT23 | 84.614 | 0.133819 | 0.287968 | 16.828 | 1.515293 | 7.016730 | 2.396119 |

EPI loses RMSE on all eight seeds to both PT counts, while winning relRMSE and MAPE on all eight. Against PT22, its time-MSE is 4.029 times as large, while relative-squared and MAPE-squared time-errors are 24.36% and 38.86% lower. The pre/post PT22/23 timing boundary is stable. Paired mean-MSE ratio is 4.0117, seed-only 95% interval [3.9307,4.0909]. The same eight previously held-out seeds were reused without tuning for this filter.

A fresh 16,384-SPP Gaussian PT reference uses two independent 8192-SPP halves. Estimated reference noise is 0.005045 RMSE and 0.010775 relRMSE, respectively 3.77% and 4.21% of the smallest measured errors, below the 5% threshold. The old Point reference is not used for scoring. Errors remain full-illumination physical-subpixel errors, without luminance conversion. Timing uses the same three processes before/after quality, with profiler/capture/readback excluded.

Saved-image diagnostics localize 89.05% of EPI squared error to the 0.0593% of components where the Gaussian and Point references differ by more than one radiance unit. EPI/PT22 MSE ratio in that subset is 5.434, close to the 22/4 initial-sample ratio; this is consistent with filter-sampling variance in the retained primary contribution, but does not isolate or prove the mechanism. Even outside that subset EPI RMSE is 0.090496 versus PT22 0.079916. No masked result replaces the full-image result.

Point-only primary-hit caching, cached-view scheduling and deferred gather are ineligible for Gaussian sampling. The frozen runtime is unchanged; the previous Point winner replayed bitwise, Gaussian identity/inverse checks passed, repeated seeds matched exactly, and GPU accumulation agreed with a CPU mean. All 30 renderer processes completed and input/runtime provenance checks passed. No production renderer edits were made. Further filtered-estimator changes need their own validation; the preceding Point result remains valid for its different rendering target.

[Full report](../../build/lf-gaussian-two-round-equal-time/20261014/REPORT.md), [metrics and uncertainty](../../build/lf-gaussian-two-round-equal-time/20261014/results.json), [regional diagnostics](../../build/lf-gaussian-two-round-equal-time/20261014/regions.json), [runner](../../tests/light_field/benchmark_lf_gaussian_two_round_equal_time.py), [saved-image analyzer](../../tests/light_field/analyze_lf_gaussian_two_round_regions.py).

## Gaussian primary-emission error isolated (2026-10-14)

Untimed component captures isolate the retained camera-visible emission from remaining direct-plus-indirect reflected lighting, using the same eight native seeds and a matching split 16,384-SPP component reference. Settings remain four trees, two rounds, six uniform EPI neighbours, Hybrid, calibrated 3D Gaussian, full sampling, primary emission separate and DI reused. No production shader changes or new timing measurements.

| Method | Primary-emission RMSE | Remaining-lighting RMSE | Full RMSE |
|---|---:|---:|---:|
| EPI | 0.261159 | 0.079141 | 0.273363 |
| Matched PT22 | 0.111473 | 0.077770 | 0.136487 |
| Adjacent PT23 | 0.109442 | 0.076045 | 0.133819 |

Primary emission accounts for **99.43% of EPI's excess MSE over PT22**. Remaining lighting accounts for 0.38%, and the difference in twice the error cross term accounts for 0.19%. The full decomposition is checked algebraically; RMSE components themselves are not additive. Primary emission is 91.27% of EPI's own total MSE and 99.59% of MSE within the previously identified filter-sensitive subset.

Across-seed primary variance is 0.06822754 for EPI and 0.01238755 for PT22: a ratio of **5.5078**, closely matching 22/4 = 5.5. This variance measurement is independent of the reference image. The primary MSE and variance agree closely, supporting sampling noise as the dominant mechanism rather than a large systematic component offset. Four jittered initial primary samples estimate the bright emitter contribution outside reuse, while PT22 has 22; additional reuse rounds do not reduce the retained-primary noise. This resolves the earlier localization-only hypothesis for this benchmark.

Remaining-lighting MSE is still 3.56% higher for EPI, or 4.00% higher after multiplication by archived frame cost (81.496 ms versus 81.147 ms). Its relRMSE/MAPE are better: 0.241873/13.345% versus PT22 0.292690/17.145%, using the unchanged full-reference denominator. These component measurements do not replace full-illumination scoring. Replacing primary emission with the reference is only an oracle diagnostic; it is not an achieved equal-time optimization.

Validation: all 27 full quality images and both full 8192-SPP reference halves replay bitwise with the diagnostic instrumentation. In an independent planar-emitter test, EPI and PT primary exports agree bitwise with aligned filter streams, and PT primary equals its full image exactly. Repeated native primary captures match bitwise. Component MSE and variance/covariance closures pass. Reference-noise RMSE is at most 3.79% of the corresponding component error. PT instrumentation preserves path radiance, RNG and transport settings; only an unused diagnostic field and final component export are added in a private runtime. Both private shaders were restored, and source-runtime hashes are unchanged. An initial emitter-only PT configuration failure is preserved and documented; no quality samples came from it.

Next targeted experiment: reduce primary-emission filter-sampling variance through stratification or a separately budgeted primary-visibility estimator, retaining the same Gaussian rendering target. Any improvement must be validated for both EPI and PT and retimed before claiming a full-image equal-time win. This component accounts for almost all of the present Gaussian RMSE gap and should be addressed before further neighbour tuning.

[Component report](../../build/lf-gaussian-primary-diagnosis/20261014/REPORT.md), [complete component metrics, covariance and regional attribution](../../build/lf-gaussian-primary-diagnosis/20261014/results.json), [diagnostic runner](../../tests/light_field/diagnose_lf_gaussian_primary.py), [analysis](../../tests/light_field/analyze_lf_gaussian_primary.py).

## Gaussian EPI emission separation ON/OFF, matched PT and covariance (2026-10-14)

The existing primary-emission-resampling mode was tested against separation using native Cornell 1440x2560, four initial trees, two rounds, six uniform EPI neighbours, eight bins/three rows, calibrated 3D Gaussian/LegacyClamp and Hybrid. Full sampling and DI reuse remain enabled; temporal reuse and repurposing remain off. Only `separatePrimaryEmission` changes between the EPI arms. Frozen runtime, camera, scene, calibration, eight seeds and 16,384-SPP component references match the preceding Gaussian experiment. Timings are fresh, with three rotated processes before and after quality and instrumentation disabled.

| Method | Frame ms | RMSE | relRMSE | MAPE % | t RMSE squared | t relRMSE squared | t MAPE squared |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separation ON | 81.422 | 0.273363 | 0.255889 | 13.410 | 6.085310 | 5.331836 | 1.464102 |
| Separation OFF | 80.634 | 0.265611 | 0.252191 | 13.443 | 5.689689 | 5.128595 | 1.457096 |
| PT21, matched to OFF | 77.951 | 0.140378 | 0.301494 | 17.556 | 1.536228 | 7.085614 | 2.402533 |
| PT22, matched to ON / adjacent to OFF | 81.089 | 0.136487 | 0.294861 | 17.186 | 1.510697 | 7.050074 | 2.394949 |
| PT23, adjacent to ON | 84.653 | 0.133819 | 0.287968 | 16.828 | 1.515991 | 7.019962 | 2.397223 |

The completed before/after blocks agree on both integer PT boundaries. PT22 exceeds OFF by 0.190/0.177 ms in the two blocks, so its adjacent result is important alongside conservative PT21. OFF reduces mean RMSE 2.84%, frame time 0.97%, and RMSE time-error 6.50% versus ON. Its relRMSE time-error improves 3.81%, while raw MAPE increases 0.247% (MAPE time-error improves 0.48%). OFF/ON mean-MSE ratio is 0.9441, seed-only 95% interval [0.9293,0.9591]; all eight seeds improve RMSE. Both policies still lose RMSE to their matched and adjacent PT counts on all seeds, while winning relRMSE and MAPE. OFF RMSE time-error is 3.704 times matched PT21 and 3.766 times adjacent PT22; this is not a Gaussian equal-time RMSE win.

OFF component diagnostics sum primary-class candidate weights before the final channel-target selection and apply their fraction to the actual full output. ON uses retained emission; PT uses primary-ray emission. This conditions out the final winner's class choice, avoiding artificial component anticorrelation from assigning the entire scalar image value to that winner. Remaining lighting contains reflected direct and indirect illumination, plus floating-point resolve residual. Relative component errors use the unchanged full-reference denominator.

| Method | Primary variance | Remaining variance | Covariance | Full variance |
|---|---:|---:|---:|---:|
| ON | 0.06822754 | 0.00625540 | 0.00013072 | 0.07474438 |
| OFF | 0.14015482 | 0.10989252 | -0.08980826 | 0.07043082 |
| PT21 | 0.01320212 | 0.00633077 | 0.00008109 | 0.01969508 |
| PT22 | 0.01238755 | 0.00604081 | 0.00007663 | 0.01858163 |

These are spatial averages of per-physical-component sample variance/covariance over eight seeds (n-1 normalization): full variance = primary variance + remaining variance + twice covariance. OFF increases primary variance 2.05 times and remaining variance 17.57 times, with strong negative covariance canceling much of the increase. Primary/remaining RMSE changes from 0.261159/0.079141 to 0.374680/0.331341. The small full-image gain therefore does not mean both component estimates improve. This is consistent with shared-reservoir competition and correlation, but does not isolate a particular initial or intermediate round as its cause.

In the unchanged reference-defined filter-sensitive subset (6560 physical components, 0.0593%), OFF reduces full MSE 53.67%. Outside it, MSE rises to 4.854 times ON. These contribute -0.03571980 and +0.03154369 to global MSE, leaving a net improvement of only 0.00417611. Thus the mode helps where filtering changed the target substantially while creating a substantial error penalty elsewhere. The mask is not claimed to identify all emitter boundaries.

Validation: native ON and overlapping PT historical images replay bitwise; all 45 instrumented full quality images match the new uninstrumented captures, and every component arm repeats its first seed bitwise. An independent planar-emitter test validates the OFF export to 7.63e-6 maximum absolute difference. Both policies pass identity/inverse checks. MSE and variance/covariance closures pass. Maximum component-reference noise fraction is 4.42% (RMSE/relRMSE), and maximum timing-process range/median is 0.954%. Private shaders were restored and all source-runtime hashes remained unchanged. No production defaults were changed.

Next targeted work should reduce primary-emission sampling variance without forcing emission and reflected paths to compete in the same reservoir, such as stratified primary samples or a separately budgeted emission estimator. Simply disabling separation is a modest improvement in this experiment and does not close the PT gap.

[Full report](../../build/lf-gaussian-emission-policy/20261014/REPORT.md), [timings, matches, errors and uncertainty](../../build/lf-gaussian-emission-policy/20261014/results.json), [component covariance and regional errors](../../build/lf-gaussian-emission-policy/20261014/components/results.json). Reproduction: `benchmark_lf_gaussian_emission_policy.py`, `diagnose_lf_gaussian_emission_policy.py`, and `analyze_lf_gaussian_emission_policy.py` in tests/light_field.

## Stratified Gaussian primary sampling with emission separation (2026-10-14)

Added the opt-in `lightFieldOptions.primarySampling="GaussianLHS4"`; the default remains `Independent`. Every complete group of four initial primary samples uses four normal-CDF strata per coordinate, with independently randomized affine permutations. Falcor's inverse error function produces normal variates before the unchanged calibrated filter transform. Proposals outside the radius-three sphere fall back to unconditional independent truncated-Gaussian sampling; retrying within the assigned stratum would change the density. Rejection weakens stratification but preserves each indexed sample's marginal filter distribution. Incomplete groups use independent sampling. The same optimization is available to PT. No extra rays, buffers or full path trees were introduced.

Native Cornell 1440x2560, full sampling, four RIS trees, two rounds, six uniform EPI neighbours, eight bins/three rows, Gaussian measurement filter, Hybrid shifts, primary emission separated, DI reused, temporal and repurposing off. Both EPI primary samplers and both PT samplers were retimed with three processes before and after eight-seed quality captures. All four integer PT boundaries are stable. Independent EPI matches PT22 with independent sampling or PT20 with stratified sampling; stratified EPI matches independent PT22 or stratified PT21. Adjacent counts are also scored in the report.

| Method | Frame ms | RMSE | relRMSE | MAPE % | t RMSE squared | t relRMSE squared | t MAPE squared |
|---|---:|---:|---:|---:|---:|---:|---:|
| EPI independent primary | 81.322 | 0.273363 | 0.255889 | 13.410 | 6.077851 | 5.325301 | 1.462307 |
| EPI stratified primary | 82.517 | 0.215824 | 0.257000 | 13.386 | 3.843956 | 5.450750 | 1.478629 |
| Independent PT22 | 81.135 | 0.136487 | 0.294861 | 17.186 | 1.511559 | 7.054100 | 2.396316 |
| Stratified PT21 | 81.659 | 0.119767 | 0.300247 | 17.491 | 1.171353 | 7.361481 | 2.498312 |

Stratification increases EPI frame time 1.47%, lowers RMSE 21.05%, raises relRMSE 0.43%, and lowers MAPE 0.17%. Its mean-MSE ratio to independent EPI is 0.62329, with paired-seed 95% interval [0.61061,0.63737]; all eight seeds improve RMSE. RMSE time-error improves 36.75%, while relRMSE/MAPE time-errors worsen 2.36%/1.12%. Stratified EPI still loses RMSE to both matched PT samplers on every seed, while winning relRMSE and MAPE. Its RMSE time-error is 2.543 times independent PT22 and 3.282 times stratified PT21. This is a substantial absolute-error improvement, not a Gaussian equal-time RMSE win.

| Method | Primary RMSE | Remaining RMSE | Primary variance | Remaining variance | Covariance | Full variance |
|---|---:|---:|---:|---:|---:|---:|
| EPI independent | 0.261159 | 0.079141 | 0.06822754 | 0.00625540 | 0.00013072 | 0.07474438 |
| EPI stratified | 0.200407 | 0.079031 | 0.04034670 | 0.00623808 | 0.00008506 | 0.04675489 |
| Independent PT22 | 0.111473 | 0.077770 | 0.01238755 | 0.00604081 | 0.00007663 | 0.01858163 |
| Stratified PT21 | 0.089020 | 0.079461 | 0.00792451 | 0.00630609 | 0.00005381 | 0.01433823 |

The gain comes from 40.86% lower primary-emission variance, with reflected-lighting variance almost unchanged (-0.28%) and small positive covariance. Full variance equals primary variance plus remaining variance plus twice covariance. Primary emission accounts for essentially all the remaining MSE gap to stratified PT21; remaining-lighting time-MSE is approximately tied. In the unchanged reference-defined filter-sensitive subset, full MSE falls 42.32%; outside it, MSE changes only +0.12%. Initial primary stratification also changes traced reflected paths and the sample-index-zero EPI guide, so this is not an emission-only change holding all other random outcomes fixed.

Validation: option and GPU filter tests passed; per-index marginal moments, pre-rejection quartile coverage, support, rejection rate and unchanged partial-group RNG behavior were checked. Gaussian transport identity/inverse checks passed with about 1.88 million inverse tests per validation capture. All quality methods repeat their first seed bitwise. Independent native EPI/PT images reproduce historical captures bitwise. All 36 new instrumented full images match their uninstrumented images exactly; independent component captures were reused only after full-image historical parity. Component MSE and variance/covariance closures pass. Maximum full reference-noise fractions are 4.28% RMSE and 4.21% relRMSE; maximum component fraction is 4.69%, below the 5% threshold. The 16,384-SPP reference is unchanged. Maximum timing-process range/median is 1.01%. Source/runtime provenance passes and private diagnostic shaders were restored.

The next targeted experiment is a larger, cheaper camera-visible-emission sampling budget without additional full path trees. Its ray cost must be included, and the improved PT control must be retained. No separate visibility budget was implemented here.

[Full report](../../build/lf-primary-stratified/20261014/REPORT.md), [metrics and matches](../../build/lf-primary-stratified/20261014/results.json), [component errors and covariance](../../build/lf-primary-stratified/20261014/components/results.json), [findings and regional ratios](../../build/lf-primary-stratified/20261014/findings.json). Reproduction: `benchmark_lf_primary_stratified.py` and `finalize_lf_primary_stratified.py` in tests/light_field.

## Point-mode direct EPI-band proposal prototype (2026-10-17)

Implemented opt-in `jointPoolBuilder="EPIDirect"`: bounded arithmetic proposals
from the calibrated EPI band, using the existing initial primary-hit guide.
There is no candidate enumeration, indexed search, weighted race, additional
visibility query or selection-buffer allocation. Point full sampling, one to
three rounds and up to eight requested neighbours are supported; temporal reuse
and compatibility gates are disabled. This period-then-address proposal is not
uniform over all eligible subpixels. Existing EPI remains the default and its
native before/after control image is bitwise unchanged.

Native Cornell screen: four trees, two rounds, six requested neighbours, Hybrid,
primary emission separate and DI reused, Point, repurposing/temporal OFF. Direct
uses view radius 4, horizontal residual radius 8 logical pixels, three rows,
four attempts per slot and two initially stratified attempts. Two unique seeds
use the existing matching Point reference; two reversed-order timing processes
per method are separate from diagnostic captures.

| Metric | Existing uniform EPI | EPIDirect |
|---|---:|---:|
| Frame ms | 71.4991 | 68.3156 |
| Combined selection GPU ms | 13.5730 | 10.6545 |
| Shift GPU ms | 24.3611 | 23.3258 |
| Actual neighbours per target/round | 6.0000 | 3.9299 |
| RMSE | 0.077140 | 0.091735 |
| relRMSE | 0.217997 | 0.262687 |
| MAPE % | 12.5768 | 15.1407 |
| t RMSE squared | 0.425469 | 0.574892 |
| t relRMSE squared | 3.397901 | 4.714138 |
| t MAPE squared | 1.130951 | 1.566081 |

Selection cost falls 21.50% and frame time 4.45%, but RMSE time-error rises
35.12%. Direct fills only 65.50% of slots and executes about 28.3% fewer active
shifts. Consequently the speed change cannot be isolated from underfilling and
changed coverage. The current defaults do not improve the EPI control in this
screen. No matched PT run was performed. Native occupancy must be improved
without losing the selection saving before treating this as a replacement.

Validation: one CPU and four GPU tests pass, including all native address
boundaries in both view directions and capacities 0/1/3/6/8. Small/native
three-/six-slot and one-round/eight-slot integration checks pass. Repeated seeds
reproduce images, full reservoir/emission hashes and sampled neighbour IDs
bitwise; round selections differ. Exact calibration, EPI-band bounds,
self-exclusion and uniqueness checks pass. Existing EPI's before/after output
and cross-method retained primary-emission buffers are bitwise unchanged.

[Usage and algorithm](EPIDIRECT_POINT.md), [preset](../../scripts/ReSTIRLFEPIDirect.py),
[full validation report](../../build/epi-direct/20261017/REPORT.md),
[results](../../build/epi-direct/20261017/results.json).


## EPIDirect occupied periods and hoisting — 2026-10-17

Implemented `epiDirectOccupiedPeriods` (default true for opt-in EPIDirect),
static view-range unions, local mask-word reuse, and target/band/row calculation
hoisting. Geometry eligibility, six angular strata, four attempts per slot,
two initially stratified attempts, exact guards and round-specific randomness
are unchanged. Static tables use 37.86 MB at native Go resolution.

Native Point Cornell, full sampling, four trees / two rounds / six neighbours:

| Variant | Frame ms | Selection ms | Actual neighbours | RMSE | relRMSE | MAPE % |
|---|---:|---:|---:|---:|---:|---:|
| Original EPIDirect (earlier run) | 68.3156 | 10.6545 | 3.9299 | 0.091735 | 0.262687 | 15.1407 |
| Hoisting, occupancy OFF | 67.7442 | 9.4753 | 3.9299 | 0.091735 | 0.262687 | 15.1407 |
| Occupied periods + hoisting | 70.5737 | 11.5611 | 4.2550 | 0.088162 | 0.249833 | 14.5412 |
| Existing uniform EPI control | 71.5616 | 13.5345 | 6.0000 | 0.077140 | 0.217997 | 12.5768 |

Actual GPU attempts decrease 17.6853 → 15.5421 per sampled target/round, validated
against rendered IDs. The combined version's squared RMSE / relRMSE / MAPE
time-errors are 0.548542 / 4.405025 / 1.492263 ms: improvements of
4.58% / 6.56% / 4.71% over original EPIDirect, despite 3.31% longer frames.
The EPI control remains better in error per unit time for these presets;
EPIDirect and EPI do not have matched coverage. Two unique seeds only; no matched PT.

Hoisting alone preserves original images, full reservoir/emission hashes and
sampled IDs bitwise. Static unions and local row preparation preserve the first
occupied-period implementation bitwise. GPU support/selection tests, CPU union
checks, and native three-/six-slot three-round checks pass. Remaining underfill
includes continuous-view and depth-residual rejection after coarse occupancy.

[Full report](../../build/epi-direct-occupied/20261017/REPORT.md),
[final measurements](../../build/epi-direct-occupied/20261017/final/results.json),
[runtime/source audit](../../build/epi-direct-occupied/20261017/final/manifest.json).

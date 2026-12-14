# RankedPool / Weighted quality against 4,096-spp LF PT

Metric correction: the first report used `max(R, 0.01)` for relative errors.
The table below now uses Reservoir-Splatting's exact
`interlaced-physical-subpixel-v2` scorer on the same saved EXRs. No renders were
repeated. Absolute RMSE and the method ordering are unchanged.

The subsequent [Indexed comparison](INDEXED_SELECTION_QUALITY_4096SPP.md) produces
bit-identical images and identical metrics for all four configurations and eight
seeds. This report's original captures use Analytic enumeration.

Weighted has slightly lower error at one round. At three rounds, RankedPool has
lower MAPE and pixelwise relative RMSE, while Weighted has slightly lower absolute
RMSE. Both methods' three-round results reduce relative error but increase absolute
RMSE because errors in the bright emitter region dominate squared radiance error.

## Measurement

Native 1440x2560 DirectInterlaced Cornell, Gaussian display filter, LegacyClamp,
Looking Glass Go 18 mm reversed-view calibration, repurposing OFF, temporal OFF,
Reconnection, Direct scheduling, analytic enumeration, six joint neighbors,
8-pixel/4-view support, three-bounce limits, Russian roulette, D3D12, RTX PRO 6000
Blackwell. The camera is fixed at the scene's starting position; these captures
are not the moving-camera frames used for timing.

The reference is ordinary LF PT (`useReSTIRPT=false`) with the same camera,
calibration, filter, transport limits, and lighting. It accumulates exactly 4,096
independently seeded 1-spp frames per physical subpixel target using double-precision
accumulation. Warmup frames are excluded. Seeds 20,000,000 through 20,004,095 are
disjoint from candidate seeds.

Each tested method produces eight **raw, unaccumulated 1-spp frames**, with matched
seeds across all four configurations. Each frame traces one fresh path per physical
target (11,059,200 paths), then performs either one or three reuse rounds. Three
rounds do not mean three fresh spp. Metrics below are averages of the eight
individual-frame metrics, not metrics of an eight-frame averaged image.

## Metrics and results

Let `I` be the candidate and `R` the reference. Average over all 11,059,200 linear
HDR channel values. Interlaced RGB channels are separate physical measurements;
no luminance mixing, resizing, clipping, denoising, tone mapping, or target masking
is applied to metric inputs. Use `D = R + epsilon`, where
`epsilon = max(0.01 * mean(R), 1e-20) = 0.008456253378533818`:

- `MAPE = mean(abs(I - R) / D)`.
- `RMSE = sqrt(mean((I - R)^2))`, in scene-linear radiance units.
- `relRMSE = sqrt(mean(((I - R) / D)^2))`.

MAPE and relRMSE are dimensionless ratios in this table, matching the older
codebase. Multiplying either by 100 expresses the same value as a percentage.
The shared, reference-derived epsilon is added to every reference value; it is
not a lower-bound clamp. This materially differs from the original report.

Values are mean +/- one standard error across eight seeds. These standard errors
are conditional on the shared finite PT reference.

| Method | Rounds | MAPE (ratio) | RMSE | relRMSE (ratio) |
| --- | ---: | ---: | ---: | ---: |
| RankedPool | 1 | 0.32498 +/- 0.00019 | 0.52261 +/- 0.00391 | 0.63866 +/- 0.00433 |
| Weighted | 1 | 0.31593 +/- 0.00017 | 0.50262 +/- 0.00394 | 0.61198 +/- 0.00214 |
| RankedPool | 3 | 0.15908 +/- 0.00012 | 0.59102 +/- 0.01090 | 0.31871 +/- 0.00408 |
| Weighted | 3 | 0.19007 +/- 0.00012 | 0.58199 +/- 0.01003 | 0.37334 +/- 0.00505 |

For readers using "relative RMSE" to mean global relative L2 instead of pixelwise
relative error, `100 * RMSE / sqrt(mean(R^2))` is also recorded: 8.459%, 8.135%,
9.566%, and 9.420% respectively, in the table's order. The reference RMS is 6.17828.

The two independent 2,048-spp halves estimate the full reference's remaining noise
at RMSE **0.01007** and pixelwise relRMSE **0.02147**. This uses half-reference minus
full-reference, whose variance equals the full average's variance for independent
equal-sized halves. It is a noise estimate, not an independent exact solution.
Reported candidate errors have not had this estimate subtracted.

## Why absolute RMSE rises with three rounds

Targets with reference radiance at least 10 form only **1.008%** of the image's
physical targets, but contribute most squared error:

| Method | Rounds | Bright targets' share of squared error | RMSE on remaining targets |
| --- | ---: | ---: | ---: |
| RankedPool | 1 | 80.89% | 0.22953 |
| Weighted | 1 | 81.49% | 0.21732 |
| RankedPool | 3 | 94.62% | 0.13757 |
| Weighted | 3 | 93.85% | 0.14479 |

The remaining-target RMSE is pooled over targets and seeds. These diagnostic
subsets do not replace the all-target metrics above. Three rounds improve the
ordinary-surface region, while error around the high-radiance emitter increases.
This localizes the observed absolute-RMSE increase; its transport/estimator cause
has not been isolated by this quality comparison.

## Artifacts and verification

Results are in `build/lf-selection-quality/20260928T000256Z/`:

- `metrics-reservoir-splatting-v2.json`: corrected primary metrics, exact protocol
  metadata, original scorer hashes, per-seed values, and standard errors.
- `metrics.json`: retained original custom-denominator analysis, including
  bright-region diagnostics. Its relative metrics are superseded by the v2 file.
- `PT/pt-4096spp.Accumulate.output.0.exr`: native linear HDR reference.
- `PT/pt-2048spp.Accumulate.output.0.exr`: first half for noise estimation.
- Each method directory: eight raw EXRs, configurations, seeds, and counters.
- `comparison.png`: common-tone-map, same-seed five-panel preview. Full-resolution
  PNGs are also provided. These display images are not metric inputs.
- `provenance.json`, `verification.json`, and per-process completion records:
  deployed/source shader and binary provenance, matching measurement/transport
  options, identical cameras and dimensions, unique seed captures, and cleanup.
- Archived render/runner sources, plus `analysis-final.py` for the extended analysis.
  `analysis-protocol-v2.py` records the corrected future analysis. Its reductions
  were checked against the original scorer on all four same-seed captures.

All native captures are finite, nonnegative, and nonblank. No renderer changes,
quilt tests, or broad regression campaign were needed. All render processes exited;
the older Reservoir-Splatting checkout remains read-only.

Reproduce using a matching native configuration:

```text
python tests/light_field/run_selection_quality.py --configuration build/lf-deep-profile/20260927T235339Z/profile/configuration.json --reference-spp 4096 --runs 8
```

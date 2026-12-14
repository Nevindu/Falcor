# Five-second accumulated single-view Cornell comparison

Each scored image is the arithmetic RGB mean of fresh, spatial-only rendering
estimates. All errors are computed on that final mean image, then summarized
over four independent trials. This follows the offline accumulation idea in
GRIS; it is not an exact reproduction of the paper's indirect-only figures or
its 2022 renderer.

## Fixed settings

- Cornell Box, 1440 x 2560, frozen camera and pixel-centre pinhole VBuffer.
- Same frozen Falcor 9 runtime as `single-view-restir-equal-time/20261012-cornell`.
- Full linear RGB output including direct lighting. Alpha is excluded.
- Three-bounce transport, existing BSDF/NEE/MIS/Russian-roulette settings.
- ReSTIR: one reservoir per pixel, 1 or 32 initial trees, three spatial reuse
  rounds, six unpaired disk proposals, hybrid shifts, temporal reuse disabled.
- No denoising, tone mapping, camera jitter or scene animation in measurements.
- Double-precision GPU accumulation with `autoReset=false`. Explicit reset
  after warmup/calibration. Each frame receives a fresh fixed seed.

## Arms

| Arm | Trees | Decoupled shading | DI in reservoir | Disk radius |
|---|---:|---|---|---:|
| Original 1 | 1 | Off | Yes | 8 |
| Original 32 | 32 | Off | Yes | 8 |
| Decoupled 1 | 1 | On | Yes | 8 |
| Decoupled 32 | 32 | On | Yes | 8 |
| Separate-DI decoupled 32 | 32 | On | No | 10 |
| PT | N/A | N/A | N/A | N/A |

Separate DI still contributes to the final RGB output through the conventional
direct-lighting estimator. The fifth arm repeats the improved configuration
from the preceding investigation and changes two settings in addition to
decoupling. The fourth arm isolates decoupling at 32 trees.

PT uses the most efficient of 32, 64 and 128 SPP per frame, selected exclusively
by pilot milliseconds per SPP before quality is inspected. Accumulated PT SPP
equals SPP per frame multiplied by the number of averaged frames. ReSTIR tree
counts represent initial sampling work, not independent final shaded samples.

## Timing and trial design

Each process preconditions for two seconds, then measures 24 pilot frames.
The scored frame count is fixed to the nearest integer to 5000 ms divided by
the pilot mean before any scored seed is rendered. This avoids a stopping
decision based on the ray cost of the scored samples themselves.

The timer includes VBuffer, the complete path-tracing/reuse graph, double GPU
accumulation and a GPU completion wait for every frame. It excludes startup,
shader compilation, warmup, pilot, seed assignment, final readback and EXR
writing. Actual render time and complete loop wall time are saved separately.
This is a steady-state rendering budget, not application launch-to-file time.

Four trials use non-overlapping seed blocks and rotate method order. Each arm
uses the same trial seed prefix, with a method-dependent number of frames.
Actual times must be within 5% of five seconds; a failed match can be repeated
twice using a corrected fixed frame count. Every attempt is retained.
Results include actual time and time-error products to expose residual mismatch.
If a count was adjusted using scored-run timing, finalization renders a fresh,
disjoint seed block at that count before final scoring. That replacement no
longer shares the other methods' trial seed prefix. Both the selection history
and the fresh-seed replacement are recorded.

## Reference and metrics

Two independent conventional-PT halves start at 131072 SPP each, using new
seeds disjoint from all scored runs. Each half can extend to 524288 SPP, for
a maximum combined reference of 1048576 SPP. Accumulate in GPU double within
1024-frame PT128 blocks; combine blocks in CPU float64. Retain all block EXRs.

For half references A and B, R=(A+B)/2 and the estimated reference noise MSE
is mean(((A-B)/2)^2). Extend to the next predeclared stage if this exceeds 1%
of the smallest measured image MSE. Report the reached value and also whether
the earlier campaign's stricter noise RMS < 5% of measured RMS gate passes.
The cap is not evidence that either criterion passed.

Metrics retain the earlier full-RGB formulas, over all pixel/channel entries:

    epsilon = 0.01 * mean(R)
    RMSE    = sqrt(mean((I-R)^2))
    relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2))
    MAPE    = mean(abs(I-R)/(R+epsilon))
    TE      = mean_over_trials(actual_time_ms * metric^2)

MAPE is stored as a fraction and displayed as a percentage. Errors are computed
after image accumulation. Trial means are not pooled into a longer-budget image.
Evaluate each half separately to check ordering stability.

As an additional absolute-MSE diagnostic, report mean((I-A)*(I-B)). Under
independent unbiased half-reference noise, this removes its expected MSE
contribution. It does not establish estimator unbiasedness and does not correct
relative error or MAPE. Raw errors remain the primary results.

## Validation and storage

Before native scoring, compare four-frame GPU averages against CPU float64
means of the same raw images for every arm and PT128. Replay those seeds after
unrelated warmups and another explicit reset; require bitwise repeated outputs.
Audit effective pass options, accumulation settings, camera, device and logs.
Verify the prior frozen runtime/source manifest; do not modify prior results.

All outputs go to C:, which has capacity available. No outputs go to D:.
The dedicated controller is `tests/light_field/single_view_accumulated.py` and
the renderer worker is `tests/light_field/render_single_view_accumulated.py`.
The output directory is
`build/single-view-restir-accumulated/20261012-cornell-5s`.

From the Falcor repository, using the analysis Python environment:

```text
python tests/light_field/single_view_accumulated.py run
python tests/light_field/finalize_single_view_accumulated.py
python tests/light_field/summarize_single_view_accumulated.py
```

The first command resumes completed workers after auditing their settings.
Finalization restores any recorded fresh-seed replacements on resume, then
rescoring and report generation use that final selection.

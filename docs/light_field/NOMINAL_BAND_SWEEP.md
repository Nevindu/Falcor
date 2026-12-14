# Storage-light discrete nominal EPI band sweep

**Current configuration (user update):** the sweep now uses `SameViewRect` for both
spatial rounds, with horizontal radius 116 physical subpixel addresses and row
radius 37, retaining six neighbours and the normal/depth gates. Its active setup
is `D:\Falcor9-Benchmarks\cornell-nominal-band-sweep-rect\20261112T155921945476Z`.
It remains paused. Use this new directory for subsequent commands. The original
R10 setup below is preserved for provenance; its completed validation jobs do not
apply to the rectangular configuration. The runtime is shared rather than copied.

This infrastructure prepares a 252-band experiment without launching it. Renderer
execution remains an explicit, separately authorized action. The initial setup is
registered at `D:\Falcor9-Benchmarks\cornell-nominal-band-sweep\20261112T152423298559Z`.

## Fixed experiment

Fully diffuse Cornell, native Go 1440x2560, DiscreteNominal point sampling,
18.409167 mm/view, one initial RIS tree, S6 -> S6 -> A6. The spatial prefix remains
SameViewTableR10. Both normal/depth gates remain on, with rejection and no refill.
Hybrid shifts, six bounce limits, primary emission separate and reflected DI
inside reservoirs, common LuminanceRGB target and conditional physical-channel
shading. Temporal reuse, repurposing and RTXDI are off.

The grid is a Cartesian product:

| Parameter | Values |
|---|---|
| Nominal view radius | 0, 1, 2, 4, 8, 16 |
| Row radius | 0, 1, 2, 4, 8, 20 |
| Horizontal residual radius, logical pixels | 1/3, 2/3, 1, 2, 4, 8, 16 |

All values are **radii**. Total rows are `2*rowRadius+1`, clipped at panel edges.
One logical pixel is three physical horizontal subpixel addresses. View radius
zero is a same-view control; it is not an angular-only population.

The initial execution policy uses four-address row masks for row radius >1 and
residual <=2 pixels; otherwise it uses unculled rank tiles. This crossover is a
declared provisional policy, not a measured global optimum. A ten-arm pilot tests
mask 0/4 on five representative bands. Both implementations have the same support,
rank ordering and RNG, but frame cost can differ. Changing this policy requires a
new frozen plan/run; do not mix policy revisions in the database.

## What changed

`PathTracer.setNominalEPIBand(viewRadius,rowRadius,residualRadius)` changes only
three runtime shader parameters. Unlike the general `set_properties` interface it
does not recreate the ReSTIR module, reload calibration, rebuild tables or reset
programs. It invalidates band-dependent history/cache state and signals changed
render options to downstream accumulation. This experiment has no accumulation.

It is deliberately limited to initialized, full-sampling, point-sampled nominal
rank tiles with temporal reuse disabled. Values are validated before mutation.
An update crossing the small/streamed shader boundary is rejected. The controller
batches by `(row-mask width, small/streamed)` and starts a process for each variant;
confirmation timing uses three independent process repetitions. Changing mask
width or other rendering settings still uses ordinary initialization.

`readLightFieldNeighborSelections()` returns only sampled selected IDs and layout
metadata in memory. It avoids the old export function's full reservoir/component
files. Diagnostics use separate instrumented renders and compare their image hash
with the corresponding uninstrumented confirmation image.

## Stages and commands

Run the controller with Python 3.12 plus NumPy. The embedded renderer uses the
existing hash-recorded NumPy 1.26 CPython 3.10 dependency. Preparation also uses the
existing OpenEXR dependency solely to hash/read two saved validation images.

```powershell
$python = 'C:\Users\nevi\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$controller = 'C:\Users\nevi\workspace\Light field rendering\Falcor\tests\light_field\nominal_band_sweep.py'
$run = 'D:\Falcor9-Benchmarks\cornell-nominal-band-sweep\20261112T152423298559Z'

# Read-only verification and dry-run plans; these do not render.
& $python -B $controller verify --out $run
& $python -B $controller validate --out $run
& $python -B $controller pilot --out $run
& $python -B $controller screen --out $run

# CPU-only population replay, with explicit saved nominal evidence paths:
# & $python -B $controller population --out $run --guide-samples <samples.json> --view-map <order1.views.u32>

# Only after renderer execution is authorized, add --execute to these stages.
# validate: hot-update vs fresh-pass images and sampled IDs, instrumentation
#           parity, and readback orientation/channel/metric parity to saved EXRs.
# pilot:    ten mask/band timing arms; no image/reference rendering campaign.
# screen:   all 252 bands, two paired seeds and short warmed timing blocks.
# confirm:  explicit finalists, eight independent held-out paired seeds,
#           three independently warmed timing processes.
# profile:  explicit finalists, profiler-enabled stage captures, separate timing.
# diagnostic: two held-out seeds/finalist, compact sampled fill summaries.
# capture:  optional retained float32 RGB NPY images; two seeds, at most ten bands.

# Example explicit finalist selection; include the default band as a control:
& $python -B $controller confirm --out $run --finalists v4-y1-r8-m0 v4-y1-r4-m0
& $python -B $controller summarize --out $run
```

`prepare --out <new allocated run>` copies one frozen runtime for the whole
campaign, overlays the newly built host APIs, copies the scene/calibration, saves
source and binary hashes and creates the database. It never launches Mogwai.
Use the benchmark allocator before preparing another run. The existing fully
diffuse emitter shader is preserved in the frozen runtime.

The controller will not start screening/confirmation before all seven native GPU
validation jobs pass. CPU unit tests and a successful build do **not** satisfy this
gate. No matched-SPP PT or new reference renders are included.

## Scoring, timing and interpretation

The matching 16384-SPP nominal PT reference is reused by absolute path and SHA256.
Its estimated reference-noise RMSE is 0.0038263254; uncertainty estimates from
seeds do not include this noise or timing uncertainty.

Read `PathTracer.color` directly into NumPy, score full physical R/G/B, retain
scalar per-seed metrics and a float32 RGB SHA256, then release the image. No EXR is
written during screening/confirmation. The readback and float64 scoring are
outside frame timing. Row-block reductions bound CPU scratch memory. Alpha is
ignored. No luminance conversion is applied to interlaced output.

With `epsilon=.01*mean(reference)`:

- RMSE = sqrt(mean((image-reference)^2)).
- relRMSE = sqrt(mean(((image-reference)/(reference+epsilon))^2)).
- MAPE = mean(abs(image-reference)/(reference+epsilon)).
- Main time-error = frame milliseconds * (mean per-seed error)^2.
- The different milliseconds * mean(per-seed error^2) is saved separately.

Screening: two quality seeds; two-second preconditioning, eight warmup and eight
fenced timing frames. These timings are preliminary. Confirmation: eight fresh
hold-out seeds; three independent process medians, each with two-second
preconditioning, 24 warmup and 16 fenced timing frames. Profiler and diagnostics
are off. Seed assignment, setup, compilation, readback, scoring and disk writes
are excluded. Stage profiles use a separate profiler-enabled run and are not
added to/subtracted from profiler-off frame times. Bands are shuffled reproducibly
within variant batches. All jobs render full SSA; no S->S reservoir checkpointing
or reuse across bands is assumed.

The summary retains the speed/error Pareto set and paired bootstrap confidence
intervals against the default band when confirmed. Two-seed rankings are
provisional. Confirm controls and near-ties rather than choosing only a noisy
screening minimum. CPU population replay counts eligible candidates before
geometry gating; it measures underfill potential, not shifted-path quality.

## Storage, resume and provenance

- One SQLite results file with atomic per-job commits, an immutable manifest ID
  and unique job IDs. Completed measurements cannot be silently overwritten.
- All new runtime/cache/log/scratch/results live under the allocated D: run.
  Existing C: input dependencies remain read-only; bytecode writes are disabled.
- No image files by default; optional retention is capped at 20 float32 RGB NPYs
  (about 844 MiB). Failed/incomplete jobs can be retried without rerunning commits.
- One runtime per campaign, not one per arm. Runtime/reference/source/dependency
  hashes and exact settings/seeds are recorded. Changed immutable inputs stop a
  resume instead of mixing revisions.
- Eight-GiB free-space reserve and six-GiB allocated campaign cap, including the
  private runtime and shader cache. Allocation is measured using the volume's
  cluster size because exFAT tiny-file overhead is material. Reaching a limit
  stops at a resumable boundary and does not delete existing evidence.
- Completion means all expected jobs for that requested phase were committed;
  one worker's successful exit is insufficient. There is no whole-sweep completion
  claim from setup, population replay or validation alone.

GPU speedups and native parity for the new band-update API remain unmeasured until
the validation/pilot phases are explicitly run.

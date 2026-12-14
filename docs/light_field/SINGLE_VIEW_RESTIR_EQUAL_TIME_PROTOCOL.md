# Single-view offline ReSTIR PT: 1 and 32 initial trees versus matched-time PT

Campaign status: **completed with timing and reference limits** (2026-10-12),
at `build/single-view-restir-equal-time/20261012-cornell`. Both tree counts and
all eight quality seeds were rendered. The 32-tree/PT69 match passed; the
1-tree boundary remained PT21/PT22, so both PT counts are reported. The final
16,384-SPP reference had RMS noise 6.48% of the smallest method error, above
the 5% gate. See the campaign `REPORT.md`, `results.json` and shared-scale figures.

Prerequisite support, native replay, brightness ensembles and isolated GPU
merge/replay/round/proposal diagnostics passed; frozen source/runtime hashes
also passed final verification.

The frozen campaign retains this protocol's original design revision and its
exact settings; subsequent status edits do not alter the measured runtime.

## Question and interpretation

For conventional single-view ReSTIR PT, does spatial reuse improve error over
ordinary PT at the same measured rendering cost? Test one and 32 fresh initial
RIS trees separately, each with its own measured PT budget.

Interpret “offline high” as the previous offline GRIS-style experiment: a fresh
estimate with spatial reuse, temporal reuse off, and a high-sample reference.
There is no assumed preset named “Offline High.” Retain Cornell and 1440x2560
from the preceding experiments. This image contains one full RGB measurement
per pixel, with the light-field path disabled.

| Arm | Fresh initial trees / PT samples | Spatial reuse | PT match |
| --- | --- | --- | --- |
| ReSTIR-1 | 1 tree per surface pixel | 3 rounds, 6 neighbour proposals per round | Independently measured SPP n1 |
| PT-for-1 | n1 conventional samples per pixel | Off | Largest integer SPP within ReSTIR-1 time |
| ReSTIR-32 | 32 trees per surface pixel | 3 rounds, 6 neighbour proposals per round | Independently measured SPP n32 |
| PT-for-32 | n32 conventional samples per pixel | Off | Largest integer SPP within ReSTIR-32 time |

Thirty-two trees feed **one initial reservoir per pixel**, followed by three
chained spatial rounds and one output estimate. They are not 32 reservoirs,
32 independently reused images, 32 accumulated frames, or two 16-tree runs.
Miss pixels are handled by the normal background path; do not apply the LF
fresh-tree counter expectation to them.

## Frozen image and transport

- Scene: `media/test_scenes/cornell_box.pyscene`; static, clock paused.
- Resolution: width 1440, height 2560; 3,686,400 RGB pixels.
- Camera: position (0, 0.28, 1.2), target (0, 0.28, 0), up (0, 1, 0),
  focal length 35 mm, aperture radius 0, film height 24 mm, aspect 0.5625.
  Set and audit after resizing; save actual camera matrices and all lens fields.
- Primary measurement: `VBufferRT`, `samplePattern=Center`, `sampleCount=1`,
  alpha testing on. PT, ReSTIR, and reference use the same pixel-centre rays.
  This is a point-sampled pinhole image; pixel-area antialiasing or depth of
  field would require a separate Area ReSTIR experiment and reference.
- `lightFieldOptions.representation=Disabled`. No LF calibration, EPI/SSAT
  selection, angular queries, channel interlacing, or LF repurposing participates.
- All maximum bounce fields (surface/diffuse/specular/transmission) = 3;
  Russian roulette, NEE, MIS and BSDF sampling on; Balance MIS; Power emissive
  sampler; TinyUniform sample generator (0); RTXDI off; MinimalPayload; SER off.
- Explicit `colorFormat=RGBA32F`, raw linear RGB output. Use this in every arm
  and the reference so per-sample LogLuv quantisation is not a method-dependent
  error source. This also means old LF timings are not reusable here.
- Match other transport/material defaults, including alpha testing, normal
  adjustment, caustics and nested-material limits; save all effective properties
  and compare them across arms. No denoiser or tone mapper.

ReSTIR settings: point reservoirs (`useAreaReservoirs=false`), `sampleDI=true`,
temporal off, spatial on, three iterations, six proposals, ordinary unpaired
disk-offset sampler, radius 8 pixels. Six is a proposal count: the native sampler
uses consecutive entries in a quantised offset table with a random starting
index, and may produce duplicate/self addresses or rejected neighbours. Keep
its native boundary, hit-validity, normal and depth rejection; do not describe
this as six guaranteed distinct accepted neighbours. The normal geometry gate
requires normal dot >= 0.5 and radial-depth difference < 10% of central depth
for the unpaired path.

Use the normal **Hybrid** shift mapping, with its serialized default shift
settings frozen in the plan. This is a deliberate normal-ReSTIR choice; the LF
comparison used Reconnection. Radius 8 and six proposals preserve the earlier
workload scale, but are not the application's default paired-neighbour preset.
Disable DoF reconnection switches explicitly. Retain one reservoir per pixel,
Compact retracing, compression off and decoupled shading off. The first three
are currently C++ defaults that must be source-audited; they are not all exposed
as serialized Python options. No neighbour/shift tuning after errors are seen.

## Renderer support and remaining campaign work

1. **Fixed single-view sample support implemented.** The host and UI now allow
   32 ReSTIR trees and 128 conventional PT samples. The adaptive limit remains
   16, and requests beyond the fixed limits are still clamped. Colour-only,
   fixed RGBA32F PT above 16 samples accumulates serially per pixel, avoiding
   Falcor's 4 GiB buffer limit without accumulating across frames. Guide/NRD
   outputs retain their per-sample storage and normal memory limits.
2. Audit path-ID sample bits (currently eight), tile offsets, allocation sizes,
   per-sample colour storage and both resolve paths. Existing non-LF
   `ReSTIRPT.slang::populateReservoir` already merges initial RIS states and
   normalises on the final tree, then resets M to one. Preserve that estimator
   and include empty trees in normalisation. Verify retained replay seed and
   residual/direct-light resolve at 1, 16, 17 and 32 trees.
3. **Unpaired-neighbour initialization fixed.** Paired resources now load only
   for active paired spatial reuse, refresh when count/radius changes, and are
   released in unpaired mode. Live option changes resize scratch resources.
   Invalid paired counts fail explicitly before pattern loading; the UI limits
   a switch into paired mode to five. Native disk selection is unchanged.
4. Implement a separate single-view controller/worker. Reuse timing/search and
   statistics helpers from the LF harness, but replace its graph, settings audit,
   reference, measurement schema and LF-only diagnostics. Do not merely switch
   off LF inside the existing worker: it has no VBufferRT graph.
5. Validate settings round trips and reject clamping, ignored keys, missing
   patterns, stale deploy files, invalid images, memory errors and mismatched
   camera/transport. Diagnostic counters/readbacks must be disabled for timing.

The implementation also fixes normal ReSTIR's previous-frame seed handoff:
the current seed is now assigned before passing parameters into reuse. Repeated
offline estimates must therefore depend only on their own seed and settings.

The dedicated benchmark controller and campaign-specific validation are now
implemented; the reference and timing campaign are complete with the limits
reported above. Native PT128 would otherwise need a 7.03 GiB sample-colour
buffer; serial colour accumulation avoids that allocation. ReSTIR32 retains
its original initial-tree merge and 1.76 GiB sample-colour buffer. If PT128 still
fits a measured budget, mark matching incomplete and extend the support plan;
do not silently stop at the cap or substitute untimed multi-frame accumulation.

## Validation before the main campaign

The support-change smoke tests are separate from this campaign. The following
full acceptance checks remain the campaign's contract; consult the support
report for the subset already exercised.

- Tiny 65x33 smoke tests for both tree counts and PT, with multiple seeds.
  Also test 16/17/32 initial-tree boundaries and supported PT sample limits.
- Verify exactly N trees are merged for valid surface pixels, M=N immediately
  before final initial normalisation and M=1 afterwards, including empty trees.
  Verify three reservoir ping-pong rounds with distinct per-round RNG offsets.
- Verify the chosen tree's path metadata and replay seed survive merging;
  compare no-reuse ReSTIR ensemble means to PT on a small scene within sampling
  uncertainty, including visible emission and primary misses. Check 1 versus
  many trees for brightness/normalisation errors.
- Repeat the same output seed after different prior seeds, warmups and a fresh
  process. Require bitwise identical raw RGB within the frozen runtime, showing
  that temporal/history state does not affect this offline estimate.
- Record sampled proposal addresses and rejection rates in separate diagnostics
  to establish the six-proposal semantics. No additional compatibility heuristic.
- Native smoke at both tree counts: audit resolution, camera, RGB output,
  effective properties, memory and disabled temporal/accumulation paths.

The timed graph is VBufferRT -> PathTracer -> raw `PathTracer.color`, with the
vbuffer, viewW and mvec edges connected as in the normal ReSTIR example. PT uses
the same graph and primary measurement, with ReSTIR disabled. No AccumulatePass
in any estimate/timing graph. Existing normal renderer work, including any
history-buffer copy still performed with temporal reuse off, remains timed.

## New single-view reference

Generate two independent 2048-SPP conventional PT halves with identical camera,
transport and pixel-centre primary rays; their arithmetic mean is the initial
4096-SPP reference. Use 128 independent 16-SPP frames per half and CPU float64
accumulation, or an equivalently validated reduction. No reuse. Stream batches
and retain the two halves, combined reference, seeds, settings and hashes rather
than keeping every intermediate frame on disk. Reference-generation time is
reported separately and excluded from estimate budgets.

The existing LF reference must not be reused. Freeze this new reference for
both tree-count comparisons. Use reference seeds 40000000+j for half A and
80000000+j for half B, j=0..127, with disjoint subsequent ranges on extension.

Estimate combined-reference RMS noise as `RMSE(A-B)/2`, and relative RMS noise
using the combined reference's fixed denominator. Require each to be <=5% of
the smallest corresponding measured method error. Re-score against each half
as a sensitivity check; an asserted MAPE ordering must agree across halves.
If these checks fail, extend both halves symmetrically to total 8192, then 16384
SPP, without changing or rerendering the benchmark estimates or selecting PT
SPP from errors. Recompute the shared denominator and all scores. If still
unstable, report the reference limitation and no decisive ordering. This is a
noise check, not a proof that either estimator is unbiased.

## Matched-time procedure

Use headless D3D12 Release, one frozen runtime, the same physical GPU and driver,
one rendering process at a time. Freeze binaries, shaders (including dirty and
untracked source), worker/controller, scene dependencies, settings and seeds.

1. Measure each ReSTIR arm in three independent processes. Each process uses
   two seconds of untimed workload preconditioning, followed by 24 untimed
   warmup estimates and 16 timed fresh estimates. Measure wall time
   around `renderFrame()` plus `device.wait()`. Set the seed before the timer;
   fence before each series. Report milliseconds per complete graph estimate.
   Compile/load/capture/CPU scoring time is separate. Profiler and optional
   diagnostics/readbacks are off. Warmups change seeds but build no sample history.
2. Use median of process medians as the budget. Search integer PT SPP from
   timing only, three processes per probed SPP. Select n such that `t_PT(n) <=
   t_ReSTIR < t_PT(n+1)`. Do this separately for 1 and 32 trees; do not import
   LF PT21/PT24 or multiply one-tree timing by 32. Check measured monotonicity;
   retime reversals rather than assuming the noisy measurements are monotone.
3. Before quality, run three rotating order repeats per tree arm:
   `[ReSTIR, PT(n), PT(n+1)]`, `[PT(n), PT(n+1), ReSTIR]`,
   `[PT(n+1), ReSTIR, PT(n)]`. Require <=5% CV of process medians and the bracket
   above. Adjust n from timing only if needed, up to three calibration attempts.
   If measurement uncertainty prevents a stable integer boundary, report an
   unresolved match rather than claiming a precise winner.
4. Capture eight independent single-frame outputs per arm using seed labels
   `100000 + 104729*i`, i=0..7. Four quality workers, eight images each. Alternate
   ReSTIR/PT order between the two comparisons. Seed labels pair trials, but
   different estimators need not consume identical random paths.
5. Repeat the same nine-process rotating timing check for each tree arm after
   quality. Require the bracket still holds, <=5% CV and <=5% median timing drift
   from calibration. Never conceal a failed bracket by retaining a convenient
   earlier timing. Keep failed attempts and mark them partial. Recalibration is
   based only on timing, with any affected final comparison explicitly rerun.

Report actual budget utilization `t_PT/t_ReSTIR` and both times; integer-SPP
matching normally leaves some PT budget unused. These are two matched-budget
comparisons, not a common-time comparison of 1-tree versus 32-tree ReSTIR.
Dedicated stage profiling may be added later as a diagnostic, not used as the
primary frame-time measurement.

Process count depends on PT search and validation. Each comparison needs three
initial ReSTIR timing processes, three per PT probe, nine interleaved calibration
processes, two quality processes and nine final timing processes. References,
smokes, additional boundary attempts and convergence extensions are additional.
Do not promise a fixed 78-process count or duration before the timing probes.

## Metrics and reporting

Score raw full RGB, float64 arithmetic, over all pixels/channels, excluding alpha.
No tone mapping, clipping, denoising, emitter exclusion or per-method masking.
Reject non-finite output; record any renderer-internal sanitisation discovered
in diagnostics. `R` is the shared reference, `I_s` one output at seed s, and
`epsilon = max(0.01 * mean(R), 1e-20)` is fixed for that reference.

```
RMSE_s    = sqrt(mean((I_s - R)^2))
relRMSE_s = sqrt(mean(((I_s - R) / (R + epsilon))^2))
MAPE_s    = mean(abs(I_s - R) / (R + epsilon))
TE_E      = t_ms * mean_s(E_s^2)
```

MAPE is stored as a ratio and displayed as a percentage. Compute squared-error
products from the per-seed scores, not the square of the mean score. Lower is
better. RMSE time-error is time*MSE; the MAPE product is a descriptive heuristic.
Report actual ReSTIR/PT timing ratios and time-error ratios for all three errors.

Provide each seed's score, mean, sample SD, SE and paired ReSTIR-minus-PT mean
differences with 95% Student-t intervals (df=7, multiplier 2.364624251). These
intervals describe seed variation conditional on the shared finite reference;
they do not include systematic bias or timing uncertainty. Report timing spread
separately. Do not declare an overall winner from one favourable metric or from
an inconclusive interval. Use the same exposure for visual comparisons, with
reference, estimates and fixed-scale absolute/relative error images.

A result table has four rows (the two ReSTIR arms and their own PT matches):
effective trees/SPP, rounds/proposals/radius, frame time, PT budget utilization,
RMSE, relRMSE, MAPE%, and each of the three time-error products. Include reference
noise checks and validation status. Old LF error magnitudes are context only:
their ray measurements, targets and filter differ from this single RGB view.

## Storage and execution boundary

Future artifacts: `build/single-view-restir-equal-time/<UTC-stamp>` on C:.
Reserve the measured frozen-runtime size plus 8 GiB for estimates, references,
logs, small diagnostics and images. Thirty-two uncompressed native RGBA32F
estimates occupy about 1.76 GiB; budget extra for derived outputs. Check free
space again before execution and before a reference extension. At design time
C: has about 180.7 GiB free; D: has about 12.5 MiB, so do not use D:.

Deliver protocol/plan, source/deploy provenance, reference and split-reference
hashes, raw estimates, effective settings/camera/device records, frame timings,
per-seed metrics, timing brackets, validation results and a final report.
The executable harness is `tests/light_field/single_view_equal_time.py`; the
worker is `render_single_view_equal_time.py`. Isolated GPU instrumentation is
`diagnose_single_view_equal_time.py`. Prerequisite renders are recorded separately.

## Local code basis

- `Source/RenderPasses/PathTracer/Params.slang`: normal SPP cap and indexing.
- `Source/RenderPasses/PathTracer/PathTracer.cpp`: cap validation/resources/resolve.
- `Source/Modules/ReSTIRPathTracing/ReSTIRPT.slang::populateReservoir`: tree merge.
- `Source/Modules/ReSTIRPathTracing/ReSTIRPathTracing.cpp`: round scheduling,
  neighbour texture generation and unconditional paired-resource initialization.
- `Source/Modules/ReSTIRPathTracing/GenerateRetraceWorkload.cs.slang` and
  `ResamplingCommon.slang`: native proposal validity and geometry rejection.
- `scripts/PathTracerReSTIRPT.py`: VBufferRT graph layout, not a benchmark preset.
- `tests/light_field/gris_32_tree_epi_uniform_equal_time.py` and
  `gris_32_tree_equal_time.py`: existing timing/search/scoring procedure to adapt.

## Timing revision from execution

The original 24-frame warmup allowed a clock-ramp transient into PT1 timing
(4–5 ms dropping to about 1.2 ms; process-median CV 62.6%). Timing revision 2
adds two seconds of untimed workload preconditioning for every method before
the same 24-frame warmup. All final timing searches and checks restart under
`timing-v2`; earlier attempts are retained and excluded. Renderer, reference,
estimator settings and metric definitions are unchanged.

The warmed 1-tree comparison crossed the PT21/PT22 integer boundary between
checks. Its final PT22 median was only 0.0153 ms below ReSTIR. Preserve the
failed strict bracket and report the boundary as unresolved; capture PT22 as
a sensitivity arm alongside the originally selected PT21. Do not relabel the
result as a uniquely verified integer match or pool timing attempts. This
reporting fallback also applies to a later comparison if it has the same
stable-CV/stable-drift but unresolved-integer-boundary outcome.

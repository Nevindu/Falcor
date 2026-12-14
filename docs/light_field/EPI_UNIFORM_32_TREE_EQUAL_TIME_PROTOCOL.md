# Prepared benchmark: 32-tree uniform EPI versus matched-time PT

Status: completed on October 12, 2026. The accepted run is
`build/lf-epi-uniform-32tree-equal-time/20261012T161241Z`, using the recorded
boundary-drift recovery below. EPI measured 239.633 ms; matched PT70 measured
239.228 ms and had lower RMSE, relRMSE and MAPE on all eight seeds. See that
run's `REPORT.md` and `results.json` for full results and retained partial runs.
`plan` and `check` inspect existing files only; `run` launches a fresh campaign.

## Question and fixed workload

Does the current uniform EPI selector improve error over conventional LF PT
when both receive approximately the same time for one offline output?

This follows the existing [SSAT 32-tree protocol](GRIS_32_TREE_EQUAL_TIME_PROTOCOL.md)
and uses its scorer, timing summary and measured integer-SPP search. The accepted
historical SSAT run at `D:/Falcor9-Benchmarks/gris_32tree_equal_time/20260930T230031Z`
measured 250.651 ms reuse and 249.670 ms PT at 73 SPP. Those timings and that SPP
are historical context only: this campaign measures a fresh EPI budget and PT
match using one frozen current renderer. SSAT is not a third arm of this test.

| Setting | Uniform EPI | PT baseline |
|---|---|---|
| Scene | Cornell box, static saved camera | Same |
| Resolution | Native Go 1440 x 2560 | Same |
| Measurement | DirectInterlaced, Gaussian filter, LegacyClamp | Same |
| Fresh work | 32 RIS trees per physical subpixel | Measured integer SPP per physical subpixel |
| Reuse | Three direct chained joint rounds | None |
| Neighbours | Six unique addresses per round, where available | None |
| Candidate pool | Eight bins, three rows, two bracket endpoints: at most 48 addresses | None |
| Temporal reuse / repurposing | Off / off | Off / off |
| Accumulation / denoising | Off / off | Off / off |
| Path limits | Three surface/diffuse/specular/transmission bounces; RR on | Same |
| Lighting / shifting | Existing Power emissive sampler, sampleDI on, Reconnection | Same lighting configuration; no reuse shifts |

Pin NEE, MIS (Balance), BSDF sampling, sample generator and RTXDI settings from
the saved effective uniform configuration, and audit them in both arms.
The historical `retraceScheduleType` and `useReservoirCompression` JSON keys
are not serialized by the current renderer. The runner omits those keys and
retains the source defaults Compact/false, rejecting nondefault requests.

32 trees means 32 fresh complete path trees reduced into one initial reservoir
per physical subpixel, followed by three reuse rounds. It does not mean 32
averaged EPI frames or retracing 32 trees in each reuse round. At native size,
11,059,200 targets generate 353,894,400 fresh trees per output. This is the
repository's GRIS-style offline workload, not an implementation of the paper's
exact estimator.

EPI controls are `epiScoreMode="Uniform"`, `epiCompatibilityAlpha=0`,
`epiNeighbors=6`, `epiSourceViewBudget=8`, `angularRadius=4`, `epiRowRadius=1`,
`epiLookup="Arithmetic"`, `epiGuidance="PrimaryHit"`, `epiSharedCandidates=True`,
`epiDistanceCutoff=0`, `jointNeighborSelection="Weighted"`, `ssatSampler="Race"`.
Each distinct admitted candidate has weight one. Sigmas remain 1/1 but are unused
by Uniform scoring. The Gaussian LF measurement filter is separate from
neighbour selection. Use the current production heap, with no shader patches
or occupied-period-skipping variant.

The existing primary guide comes from fresh tree zero, before any RIS winner
is known (`PathTracer.slang`, `path.getSampleIdx() == 0`). It remains fixed for
the three rounds, whose races are independently keyed. All primary tracing,
RIS reduction, candidate construction/selection, cache traffic, path shifts,
reservoir combination and final resolve count toward frame time. No nominal
compatibility guide pass is enabled. The test measures this current sampled-
primary EPI implementation; it does not establish its unbiasedness.

## Inputs and static preparation

Use the completed 48-address uniform configuration in
`build/lf-epi-compatibility/20261011/campaign-specialized/uniform-run1`.
The saved 4096-SPP PT reference has SHA-256
`0d1d10099067553a1e5ffb7bccf1f1214a84bb1b213f60bc136a33b85a61ef13`.
Require identical camera, resolution, LF calibration, measurement filter,
boundary and transport options. Preserve reference noise estimates, without
subtracting them from scores. The static check recomputes one saved uniform
image's scores and verifies the reference's float64 pixel hash and metric schema.

Eight paired seed labels: 100000, 204729, 309458, 414187, 518916, 623645,
728374, 833103. A seed produces one independent output; score each separately.
The methods have different random-variable usage, so identical seed labels do
not imply identical complete paths or a guaranteed variance reduction.

## Execution sequence, only on `run`

1. Freeze the Release runtime, shaders, source snapshots, scene script,
   calibration, reference, runner/worker/protocol and hashes in a fresh C: folder.
   Record Git state, GPU/driver information and effective settings. Force
   `FALCOR_DEVMODE=0` to use the frozen deployed shaders.
2. In two small 65 x 33 processes, check 32-tree EPI and 32-SPP PT on two seeds.
   Check finite, nonnegative, nonblank images, exact tree counts, and zero
   EPI transport failures with nonzero inverse-check coverage. These smoke
   tests are outside all native timing and quality measurements.
3. Measure native EPI: three fresh headless D3D12 processes, three initial
   compilation/setup frames, then 24 warmups and 16 measured frames per process.
   Each timed frame changes the fixed seed. Time `renderFrame()` plus
   `device.wait()`; disable profiler, optional diagnostic atomics, readbacks,
   image capture, accumulation and denoising. Mandatory production work remains.
4. Measure PT at 1 SPP, predict an initial SPP probe, then bracket and integer-
   search using actual measurements. Each PT candidate uses the same three-
   process timing protocol. Select the largest measured under-budget SPP and
   verify its adjacent successor is over budget. Fail if 1 SPP cannot fit or
   128 SPP still fits, or measured PT times are not monotonic with SPP.
   Never extrapolate an unmeasured PT result.
5. In separate quality processes, capture eight raw native linear EXRs each
   for EPI and the selected PT SPP. No temporal history, accumulation across
   seeds, exposure adjustment or denoising. Capture and statistics readback
   occur outside timing measurements. Validate 32 trees, six reuse slots,
   three rounds, no temporal domains, no repurposing shifts, and arithmetic
   EPI with no compatibility hit buffer or indexed lookup buffer.
6. After quality, verify timings in nine fresh processes. Each of three
   repeats includes EPI, chosen PT and next-SPP PT, rotating the order. Report
   these final medians as the headline timings. Require process-median CV <=5%
   for all three; require <=5% drift from calibration; require the PT boundary
   still brackets EPI. Otherwise retain a partial run and do not claim an
   accepted equal-time comparison. Do not retune SPP based on image errors.

Final time is the median of three process medians. This is a discrete
**under-budget matched-time** test; report actual times, utilization and unused
milliseconds. Timing startup, shader compilation, scene loading, EXR writing
and scoring are excluded. No concurrent Mogwai/FalcorTest job is allowed.

There are `16 + 3P` native processes, where P is the number of distinct PT SPP
probes: two smokes, three initial EPI timings, 3P PT timings, two quality
processes, nine verification processes. P is determined by measured timing,
so a fixed process count or precise duration is not claimed in advance.

## Metrics and report

Use `interlaced-physical-subpixel-v2`. Each of the RGB lanes is a physical LF
subpixel; do not combine views into luminance before computing the primary
metrics. For estimate I, reference R and all 11,059,200 lanes:

```text
epsilon = max(0.01 * mean(R), 1e-20) = 0.008456253378533818
RMSE    = sqrt(mean((I-R)^2))
relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2))
MAPE    = mean(abs(I-R)/(R+epsilon))
time-error(E) = median_frame_ms * mean_over_seeds(E_seed^2)
```

For each method report per-seed scores, mean, sample SD and SE. Report paired
EPI-minus-PT differences, SE and descriptive 95% Student-t intervals (7 degrees
of freedom), number of improving seeds, error ratios and time-error ratios.
Use MAPE ratios in products and label MAPE percentages in the table. Confidence
intervals do not include uncertainty in the shared finite reference or timing.
The MAPE time-error product is heuristic; the actual matched-budget images
are the primary comparison. Do not report metrics of an across-seed mean image.

Save manifest, complete configuration/effective settings, GPU identity,
raw EXRs and SHA-256 hashes, every timing trial and tested PT SPP, smoke
statistics, reference noise estimates, results JSON and a Markdown report.
Acceptance also requires clean native exits, unchanged source/runtime/input
hashes and camera/calibration parity. Failed campaigns remain `partial` and
are never silently resumed or overwritten.

## Storage and commands

Default output is `Falcor/build/lf-epi-uniform-32tree-equal-time/<UTC-stamp>`
on C:. On preparation, D: had only about 13 MB free and C: about 206 GB free.
Do not put this campaign on D: without first checking capacity. The preflight
requires the runtime's measured copy size plus 8 GiB for images, logs and
headroom. No reference or runtime copy is made by `plan` or `check`.

From the Falcor checkout, use Python with NumPy and OpenEXR:

```powershell
python tests/light_field/gris_32_tree_epi_uniform_equal_time.py check
python tests/light_field/gris_32_tree_epi_uniform_equal_time.py plan --plan-file build/epi32-equal-time-plan.json
# Only when a native campaign is requested:
python tests/light_field/gris_32_tree_epi_uniform_equal_time.py run
```

`--output-root` can select another destination; free space is checked again
at execution. Keep the completed protocol and recorded plan with the report.
No renderer source, shader or default setting is changed by this benchmark.

## Recorded boundary-drift recovery

The first two full campaigns on October 12 passed rendering/quality checks but
failed the final integer-SPP gate: their initial EPI timings selected 69-SPP PT,
while later interleaved timing showed 70-SPP PT also fit. Both remain partial.
This is a timing-boundary failure, not a change to the image-error metric.

`--boundary-from <partial-campaign>` supports a documented fresh follow-up.
It verifies the recorded failure and unchanged renderer hashes, then proposes
the previous next SPP (70 here) based solely on recorded timing. Before any new
quality captures, measure EPI/PT70/PT71 in three rotating-order repeats. Require
the same under-budget/next-over-budget gate and <=5% CV. Recapture all eight
quality seeds in each arm, then repeat the identical interleaved timing schedule
and the original drift/boundary gates. No images or timings from a partial run
are merged into the new result. The parent and timing hashes are recorded.

This follow-up has 22 processes: two smokes, nine calibration, two quality, nine
verification. There is no automatic SPP search driven by image quality and no
relaxation of the final acceptance gate. The original unmodified timing-search
workflow remains the default when this option is omitted.

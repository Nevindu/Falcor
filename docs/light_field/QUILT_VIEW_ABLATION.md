# Quilt EPI disk view-window ablation

Approved experiment: Cornell box, native 4092 x 4092 quilt, all 66 views rendered
in every arm (11 x 6 tiles, 372 x 682 pixels each). Compare `quiltViewCount`
8, 32, and 66 at `spatialRadius=10`. Each target draws six fixed proposals total
from Falcor's disk sequence and the EPI-aligned view window. Windows include the
target view and shift at the angular endpoints to retain the requested count.

Use Point filtering, Hybrid shifts, one initial path per pixel, one reuse round,
temporal reuse off, repurposing off, six surface/diffuse/specular/transmission
bounces, Russian roulette, power-sampled emitters, and identical calibrated
cameras. Use the preset's direct-light sampling and primary-emission behavior.
The LF reuse dispatch schedule is Direct; the Hybrid retrace scheduler keeps its
Compact C++ default. No production code or interlaced configuration changes.

## Execution

Controller: `tests/light_field/benchmark_quilt_view_ablation.py`.
Worker: `tests/light_field/render_quilt_view_ablation.py`.
Run using Python with numpy, OpenEXR, and matplotlib:

```text
python tests/light_field/benchmark_quilt_view_ablation.py --output build/lf-quilt-view-ablation/20261022
```

The controller checks source/deployed shader equality and hashes the renderer
before and after every worker. Scene, calibration, worker, effective properties,
camera, adapter, seeds, and raw results are saved. Completed workers are reused
only if their configurations match; incomplete workers are retained on failure.

Validate Hybrid transport at reduced resolution and verify that double-precision
reference accumulation equals the average of two independent raw PT outputs.
Native diagnostic runs check six proposal slots, source-view windows, and temporal
inactivity. All scored images are checked for finite, nonnegative RGB values.
Transport validation tolerances are unchanged.

## Timing and quality

Time complete native quilt frames with `renderFrame()` followed by device wait.
Exclude compilation, seed assignment, captures, and statistics readback. Disable
the profiler and optional success counters. Each process uses two seconds of
preconditioning, 24 warmup frames, and 16 measured frames. Rotate the three reuse
arms across three repetitions. Headline latency is the median of process medians;
also report pooled p90 and coefficient of variation of process medians.

For each reuse arm, find the largest measured integer PT spp whose median frame
latency fits that arm. Measure the next integer spp to establish the boundary;
report the remaining timing gap rather than interpolate images. Timing checks
of PT settings also use three processes and the same warmup/measurement counts.

Capture eight independent raw images per selected method using paired seeds
27182819 + 104729*i, i=0..7. No denoising or accumulation in measured methods.
Compare full RGB in linear HDR. RMSE is sqrt(mean((I-R)^2)); relative RMSE is
sqrt(mean(((I-R)/(R+epsilon))^2)), epsilon=0.01*mean(R). Report the mean of
per-seed errors and RMSE for each of the 66 views. Preserve at least one full
raw EXR per method and matching view/corner/occlusion crops.

Generate a fresh conventional PT quilt reference using two independent 1024-spp
halves, each accumulated from sixteen 64-spp frames. The combined reference is
(A+B)/2 and estimated reference noise is (A-B)/2. Use disjoint reference seeds.
Double reference samples until estimated noise is at most 5% of the smallest
measured error in both metrics. Reference generation time is reported separately.
Do not subtract estimated reference noise from measured errors.

Run three native seeds separately with neighbor-selection capture and positive
shift counters. Report valid address proposal rates and positive forward-target
shift rates, with their distinct denominators. These diagnostic runs are not
used for headline timing. Proposal validity is measured on a deterministic
sample of up to 4096 targets, while positive-shift counters cover the full quilt.

Deliver a numerical table, error-by-view plot, shared-tone-map view comparisons,
and error crops. This single static scene measures spatial/angular reuse without
temporal history; it does not establish results for other scenes or animation.

# Single-view-style neighbor selection over LF subpixels

This experiment compares three LF selectors while keeping the rendering target,
transport, initial RIS and reservoir estimator fixed:

1. Original PrunedRace: spatial sigma 3, angular sigma 0.5, X/Y query offsets
   `{-1,0,+1}`, 63 queries, historical +/-2 guarded enumeration envelope.
2. Spatial disk with the ordinary single-view offset sequence, without a geometry gate.
3. The identical disk proposals with the ordinary single-view geometry gate.

## New options

```python
lightFieldOptions = dict(
    representation='DirectInterlaced', filter='Point', repurposing=False,
    neighbors='RandomScreenDisk', spatialNeighbors=6, angularNeighbors=0,
    spatialRadius=10., rounds=3,
    jointPoolBuilder='Analytic', jointNeighborSelection='RankedPool',
    ssatSampler='Race', ssatPrunedViewCutoff=6,
    randomDiskGuiding='None', randomDiskSampling='SingleView',
    randomDiskGeometry='SingleView',  # 'None' for the ungated control
)
```

`randomDiskSampling='Distinct'` and `randomDiskGeometry='None'` preserve the old
disk defaults. SingleView proposals currently require Point primary sampling,
no repurposing, and no other disk guiding. Geometry rejection requires SingleView
proposals. These constraints prevent mixing this experiment with the existing
weighted disk candidate-pool heuristic.

The sampler reads the same 8192-entry RG8Snorm unit-disk texture as ordinary
single-view ReSTIR. Each subpixel chooses a random starting index and six
consecutive entries, with wraparound. Offsets are multiplied by `(3*r, r)` and
truncated to integer coordinates on a `3*width` by `height` physical-subpixel
grid. Radius is in panel pixels: horizontal subpixels are one third of a pixel
apart. Self proposals and duplicates are retained, as in the single-view sampler.
Out-of-bounds and geometry-rejected proposals remain invalid; there is no refill.
Thus six proposals does not mean six accepted neighbors. Every round uses a
different randomized selection. All LF views and color channels are eligible.

The geometry gate reads world position and shading normal saved from the first
initial primary hit, before path sampling or RIS selection. Misses are explicitly
zeroed. The 24-byte record per physical subpixel is refreshed once per frame and
reused unchanged across rounds. No additional ray query is issued. Native storage
is 265,420,800 bytes (253.125 MiB), allocated only when this gate is enabled.

A proposed source passes when both hits are valid and:

```text
dot(N_target, N_source) >= 0.5
abs(d_target - d_source) < 0.1 * d_target
```

Here `d = distance(base_camera_origin, hit_position)`, matching the ordinary
unpaired single-view geometry test's common-camera convention. No color,
material, reservoir weight or path-shift success is used in the gate. This is a
selection heuristic; it does not turn LF subpixels into a single shared view.

## Benchmark protocol

Native CornellBox 1440x2560, Point primary sampling, one luminance-target initial
RIS tree, three reuse rounds, six proposal slots, Reconnection shifts. Primary
direct lighting bypasses reservoirs and remains in the final image. Temporal
reuse, repurposing, explicit decoupled shading, denoising and accumulation are off.

Each selector is compared with its own largest measured under-budget integer PT
SPP. Initial calibration and final checks rotate selector/PT/PT+1 process order.
Each process preconditions for two seconds, warms for 24 frames and measures 16
frames. Use the median of three process medians; require process-median CV <=5%.
If the final timing boundary moves, retain the evidence and use a conservative
under-budget PT result. Also report adjacent-SPP quality and budget utilization.
Compilation, seed assignment, captures and diagnostic readbacks are not timed.

Eight independent raw frames use seeds `100000 + 104729*i`. Reuse the validated
16,384-SPP Point reference only after fresh original-PrunedRace and PT21 captures
are bitwise identical to the previous campaign. Report reference split noise
relative to the smallest measured RMSE and relRMSE, using the existing 5% gate.
No reference-noise subtraction is applied.

Metrics retain the existing physical-subpixel definitions:

```text
epsilon = 0.01 * mean(reference)
RMSE = sqrt(mean((image-reference)^2))
relRMSE = sqrt(mean(((image-reference)/(reference+epsilon))^2))
MAPE = mean(abs(image-reference)/(reference+epsilon))
time-error = frame_ms * mean(per-seed metric^2)
```

The primary table averages per-seed metrics. MAPE is a fraction in the time-error
product; that product is heuristic. No luminance conversion is made.

Separate diagnostic runs capture acceptance, geometry rejection, boundary
rejection, forward/reverse positive-shift rates, and sampled neighbor IDs and
geometry. Both disk arms must have identical proposals: the gate may only remove
them. A small image captures every target's primary geometry, allowing a CPU
oracle to check every accepted and rejected proposal. Native captures additionally
verify retained IDs and accepted-source geometry. Instrumentation is off for
quality and timing runs.

The raw `neighborOutOfBounds` counter records proposals that were invalid before
the gate. For these disk modes it measures panel-boundary rejection; for
PrunedRace it can also include slots without an available candidate.

The controller freezes the runtime and source hashes and audits effective
settings, camera, dimensions and GPU. All outputs go to C:, because D: lacks
space. Run explicitly with:

```text
python tests/light_field/benchmark_lf_singleview_disk.py run --output build/lf-singleview-disk/20261013/campaign-v2
```

The `validate` phase runs only small renderer checks. `run` resumes completed
processes whose settings match exactly, retaining all calibration attempts.

# EPI occupied periods and uniform selection

The arithmetic EPI selector now skips inverse periods certified to contain no
matching physical subpixel. Pure uniform EPI and PrunedRace can also use random
priorities directly instead of evaluating logarithms. Both changes preserve the
candidate support and select distinct neighbours independently in each round.

## Controls

`epiOccupiedPeriods=true` enables skipping for arithmetic EPI. Layout creation
builds a bitset for each row and raw view bin; the temporary CPU row index is
discarded. The GPU uses bit scans to find the next occupied period inside the
original search limit, then performs the same authoritative forward-map check.
No per-frame candidate list or reservoir content is stored in this metadata.
Changing camera geometry still refreshes the existing per-frame EPI guidance.
Set this option false to retain the previous arithmetic traversal, or select
`epiLookup="Indexed"` for the independent bracket oracle.

`uniformNeighborFastPath=true` specializes pure uniform sampling:

- EPI ranks `-u` instead of `log(-log(u))`, using the same open-interval hash draw.
- Uniform PrunedRace ranks `u` instead of `-log(1-u)`, using the same sample generator.

These are monotonic transformations for equal candidate weights, so the
distribution remains uniform sampling without replacement. The same per-round
seed streams, heap capacity, distinctness rules and final source-ID ordering
remain in place. Rounded logarithms can merge neighbouring floating-point keys;
removing them can therefore change individual tie outcomes. Distribution checks
and image metrics accompany deterministic regression checks.

Gaussian weights and EPI compatibility weights retain the weighted races.
Grouped/repurposed EPI also retains its existing race and ownership handling.
Set `uniformNeighborFastPath=false` to select the logarithmic reference path.

Uniform PrunedRace is now a serialized production option, `ssatScoreMode="Uniform"`,
rather than an archived shader patch. Its support parameters are
`ssatUniformSpatialStep` (1 or 3) and `ssatUniformAngularCutoff` (2 or 6). The
defaults, 3 and 2, reproduce the previous full-X/Y uniform benchmark. They retain
seven angular offsets, radius-one gathers and the previous guarded angular
eligibility intervals. Uniform gives every distinct admitted address weight one;
the Gaussian sigma values do not affect its weights. Gaussian SSAT defaults and
coverage are unchanged.

## Validation

The EPI lookup fixture compares indexed and arithmetic brackets, with skipping
both disabled and enabled, at small and native resolutions and in both view
directions. The uniform PrunedRace fixture compares pruned selection against an
exhaustive guarded-support oracle for both stencils, both cutoffs, both key paths,
small/native/edge layouts, 1/3/8 rounds, and multiple retained capacities.

`LightFieldUniformSelection` runs 65,536 independent trials for each key path.
It checks that selecting two of five gives each candidate the expected 2/5
inclusion frequency, that selections are distinct, and that rounds use different draws.
Small Cornell renders check valid source addresses, distinct selections,
round-specific draws, finite HDR output and transport diagnostics.

## Native experiment

`tests/light_field/benchmark_uniform_selector_optimizations.py` separates the two
optimizations into six variants:

| Selector | Occupied periods | Uniform priorities |
| --- | --- | --- |
| EPI control | Off | Off |
| EPI periods | On | Off |
| EPI priority | Off | On |
| EPI combined | On | On |
| PrunedRace control | N/A | Off |
| PrunedRace priority | N/A | On |

All use CornellBox at 1440 x 2560, one initial RIS tree, three reuse rounds, six
neighbours, no temporal reuse and no repurposing. EPI retains eight bins, three
rows, primary-hit guidance, shared candidate construction, uniform weights and
no residual-distance cutoff. PrunedRace retains X/Y offsets {-3,0,+3}, seven
angular offsets {-3,...,+3}, radius-one gathers and the guarded +/-2 angular cutoff.
Both retain the archived Reconnection shifts, three-bounce limits and Gaussian
display reconstruction filter; uniform refers to neighbour selection weights.

Each variant has eight fixed quality seeds and three independently launched
timing processes in rotated order. Each timing process uses 24 warm-up frames
and 16 measured frames. Diagnostic sampling and GPU profiling are disabled for
headline synchronized wall-frame timing; a separate profiler measurement records
stage costs. Frame time is the median of the three process medians. It excludes
startup, shader compilation and layout metadata construction. The 4096-SPP PT
reference, camera, physical-subpixel metric definitions and seeds match the
archived comparisons.

The controls are checked bitwise against the archived uniform renders and
sampled neighbour IDs. EPI skipping is checked bitwise against its corresponding
non-skipping variant for both sampling paths. The run records RMSE, relRMSE,
MAPE and `frame_ms * mean(error_per_seed**2)` for each metric. This is a
fixed-workload optimization ablation, not a new matched-time PT campaign.

Run the small check first, then the native experiment, using different output
directories on a drive with adequate free space:

```powershell
python tests/light_field/benchmark_uniform_selector_optimizations.py --smoke --output <smoke-directory>
python tests/light_field/benchmark_uniform_selector_optimizations.py --output <native-directory>
```

The harness freezes the runtime, checks source/deployed shader provenance, and
refuses to run alongside another Mogwai or FalcorTest GPU process. `--resume`
retains completed renders and permits re-analysis of a completed process.

## Measured result, 2026-10-12

On the RTX PRO 6000 Blackwell, EPI changed from 88.892 ms to 80.302 ms with
period skipping alone, 88.660 ms with uniform priorities alone, and 80.058 ms
with both (9.94% less frame time). Uniform PrunedRace changed from 91.538 ms
to 91.157 ms (0.42%). The large benefit comes from skipping periods; removing
logarithms alone has a small effect on this workload.

All eight HDR images and all 196,464 sampled round/target neighbour lists per
variant were bitwise unchanged, so RMSE, relRMSE and MAPE were unchanged.
The corresponding time-times-squared-error metrics improve in proportion to
frame time. Occupancy adds 5,416,964 bytes (5.166 MiB) of GPU layout metadata.
Nineteen CPU/D3D12/Vulkan test executions, six small render processes and all
18 native benchmark processes passed.

See the [full report](../../build/lf-uniform-selector-optimizations/20261012-integration/report.md),
[raw results](../../build/lf-uniform-selector-optimizations/20261012-integration/native/results.json)
and [test manifest](../../build/lf-uniform-selector-optimizations/20261012-integration/validation.json).

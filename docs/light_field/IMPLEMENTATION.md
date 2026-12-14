# LF ReSTIR port — implementation notes

This port extends Falcor 9's PathTracer and ReSTIRPathTracing. The sibling Reservoir-Splatting checkout is a read-only behavioral reference, including its uncommitted source. Its path tracer and connection-density estimator are not used here.

## Current status

`jointPoolBuilder="SSAT"` adds finite-query weighted selection for interlaced
repurposing OFF: 3×3 unit-pixel spatial offsets at seven view offsets, local 3×3
physical-pixel gathers, aggregate geometry weights and distinct weighted choices.
It shares enumeration across reuse rounds and allocates no view/cell index. See
[SSAT_QUERY_NEIGHBORS.md](SSAT_QUERY_NEIGHBORS.md) for configuration and the distinction
from SSAT radiance reconstruction. Existing Analytic/Indexed defaults are unchanged.

`neighbors="RandomScreenDisk"` adds a view-agnostic control for DirectInterlaced
with repurposing OFF. It uniformly selects distinct physical subpixels within a
panel-space disk, retaining the existing LF shifts and estimator. Native radius
4/8/16, one/three-round quality and timing comparisons against RankedPool/Weighted
are in [RANDOM_SCREEN_DISK.md](RANDOM_SCREEN_DISK.md), including the unchanged
4,096-spp PT reference, original physical-subpixel metrics, and focused checks.

Interlaced joint pools now use a continuous analytic EPI/ellipse builder by
default. It retains complete-group scores and existing indexed eligibility,
including deterministic ranking and subset RNG. Conservative broad intervals
use the existing forward mapping/support test as final authority; difficult
numeric inputs fall back to the indexed builder. See
[ANALYTIC_JOINT_POOL.md](ANALYTIC_JOINT_POOL.md) for bounds, verification and
moving-camera measurements. Native builder ablations and fallback/operation counts
are documented in [JOINT_BUILDER_PROFILE.md](JOINT_BUILDER_PROFILE.md). Nominal misses
now bypass the conservative expansion-size cutoff; see
[MISS_ANALYTIC_UPDATE.md](MISS_ANALYTIC_UPDATE.md) for validation and updated timing.
Coordinate reuse, tighter angular enumeration and pool-scan changes subsequently
reduce native moving-frame time to about 292 ms; see
[POOL_REBUILD_OPTIMIZATION.md](POOL_REBUILD_OPTIMIZATION.md).
Exact-guidance selective rebuilding and representative group scoring reduce the
same moving-camera workload further to about 226 ms; see
[SELECTIVE_JOINT_REBUILD.md](SELECTIVE_JOINT_REBUILD.md).
An optional `jointNeighborSelection="Weighted"` mode now samples distinct neighbors
directly from geometry weights. It reduces cache storage but is slower in the
matched three-round native workload; see [WEIGHTED_NEIGHBORS.md](WEIGHTED_NEIGHBORS.md).
Ranked joint construction now uses a bounded heap and one final sort, preserving
the exact prior selections. Native moving-camera repurposing-OFF time improves
from 207 to 152 ms; see [RANKED_POOL_HEAP.md](RANKED_POOL_HEAP.md).
Weighted repurposing-OFF selection now shares candidate traversal/scoring across
rounds and specializes singleton groups, preserving exact choices and HDR. The
matched moving-camera workload improves from 340 to 240 ms, with 759 MiB of
additional selected-ID storage; see [WEIGHTED_SHARED_ROUNDS.md](WEIGHTED_SHARED_ROUNDS.md).

Same-frame reuse now defaults to `Direct` candidate dispatch, including random-anchor
repurposing. Optional Compact selection builds compact queues in the same
pass when needed; queue entries are four-byte pair/direction tokens. Singleton
selection skips group/anchor lookup while retaining the original random stream.
See [REUSE_EXECUTION_PERFORMANCE.md](REUSE_EXECUTION_PERFORMANCE.md) for current
measurements, focused validation, and the FP32 fusion retest.

The current LF transport uses FP32 geometry and tangent-form GGX, preserving the precise interlaced calibration arithmetic. Pure Reconnection skips redundant primary shading preparation. The user explicitly accepts expected small recursive-glass identity/inverse failures with FP32; validation thresholds and failure reporting remain unchanged. See [FP32_PERFORMANCE.md](FP32_PERFORMANCE.md). The acceptance campaigns and timings below describe earlier versions.

Conventional LF PT, measurement/addressing, calibrated filters, same-view grouping, categorical repurposing, spatial/angular/joint reuse, chained rounds, and recursive temporal gathering are implemented. The earlier Vulkan acceptance campaign passed nine mathematical/unit cases, 40 transport/reset/support cases, eleven matched-reference convergence comparisons, four native-resolution cases, and six non-LF image regressions. Subsequent performance iterations use focused checks; this full campaign has not been repeated after the mixed-precision change. See [ACCEPTANCE.md](ACCEPTANCE.md) for historical evidence and [FORWARD_REUSE_PERFORMANCE.md](FORWARD_REUSE_PERFORMANCE.md) for current changes and targeted validation. [CONFIGURATION.md](CONFIGURATION.md) describes the presets and property interface.

Historical iterations reduced native Cornell timing from 29.902 s to 1.182 s with the original settings, then to 921 ms with matched older controls, and subsequently to 290 ms and 187 ms. These are superseded by the FP32 and reuse-execution measurements linked above. See [FORWARD_REUSE_PERFORMANCE.md](FORWARD_REUSE_PERFORMANCE.md) and [SCHEDULING_PERFORMANCE.md](SCHEDULING_PERFORMANCE.md) for those earlier changes. Temporal-enabled native rendering has not been rebenchmarked in the current iteration.

An expanded 321 x 193 Cornell/Hybrid/Gaussian probe exposed rare identity/inverse tolerance failures in the pre-scheduling-optimization renderer. The retained evidence is `build/lf-validation/scheduling-20260927T024133Z/joint-Hybrid-tail/`; one grazing connection produces identity Jacobian 1.001628637 instead of 1. The existing tolerance has not changed. Passing the original fixed acceptance suite is not acceptance of this expanded probe; its transport issue remains separate from exact before/after scheduling equivalence.

## Measurement and addressing

`lightFieldOptions.representation` is Disabled (default), DirectInterlaced, or Quilt. Interlaced target IDs are `3 * (y * width + x) + channel`; quilt IDs are `y * width + x`. The framebuffer keeps its physical dimensions. The minimal-payload tracing scheduler dispatches three target lanes for interlaced and one for quilt. Channel identity is separate from the packed path sample index.

The primary hit is traced internally with the calibrated LF ray. Full camera U/V/W/origin snapshots preserve camera roll. Point measurements have exactly zero filter displacement. Box and Gaussian offsets use normalized filter coordinates independent of Falcor's film/lens samples. The calibrated 3D Gaussian is ball-truncated; quilt Pixel2D Gaussian uses separable axis truncation. Quilt's aspect ratio comes from the per-view dimensions unless overridden, never from the atlas dimensions.

The binary32 operation boundaries of calibration arithmetic are explicit. On the tested Vulkan compiler/backend, `precise` alone permits both contraction and approximate division that change some phases at native coordinates. Binary64 intermediates followed by explicit binary32 rounding preserve the CPU calibration arithmetic. GPU tests check it exactly, including all channel identities and reverse ordering.

## Estimator and transport

Fresh canonical sources retain Falcor's shared RGB target and normalized reservoir weight. Interlaced target reservoirs use the owning channel, and quilt uses RGB. Group selection is categorical and independent of transport. The initial estimator applies `1 / (groupSize * anchorProbability)` and uses the same cached anchor-to-member shift for forward and reverse terms. Failed shifts remain zero proposals. Empty target realizations retain confidence one.

`LFShift.slang` constructs the actual destination ray and primary hit, then calls Falcor's `TraceReplayedPath` and `shiftPath`. Replay receives the actual LF ray origin for the primary footprint. Primary emission and environment contributions participate in LF reservoirs even with Point filtering. The old LF connection-PDF ratios are not transplanted.

LF ray construction now uses shared FP32 helpers with explicit operation order. Triangle-position reconstruction and connection geometry retain double intermediates: changing these too caused recursive-glass identity failures. The accepted mixed-precision version retains the original tolerance. Calibration phase arithmetic remains unchanged. LF GGX evaluation uses tangent components instead of the cancellation-prone `1 - cos²(theta)` expression. Replay reconstructs the light-sampling hemisphere flags at every vertex. Punctual-light shifts keep a unit discrete-measure Jacobian and apply inverse-square falloff in the integrand. LF shifts reject invalid throughput before further connection shading and reject invalid final contributions before visibility queries.

Pure Reconnection retains Falcor's partial connection support: a delta event beside the selected connection produces a zero proposal, including for an identical camera domain. Validation classifies this case from the stored path flags, asserts exact rejection, and reports it separately from successful identity/inverse tests. Hybrid replays such prefixes and is the default. A central fresh sample is still represented through categorical reverse compensation when its outgoing shifts fail.

The compact queue reuses Falcor's wave-level counter reservation. Each 16-byte item has explicit source and destination target IDs and source/mapping tags. Queue capacity covers the largest batch and is bounded at 2,097,152 items (32 MiB plus a counter), independent of native target count. Initial anchor-to-member cache storage is linear in the number of targets.

Spatial/angular scratch is bounded to 1,048,576 candidate/shift pairs. Compact stores a 20-byte forward result (integrand, mapping Jacobian, and updated connection geometry), reconstructing unchanged path fields from immutable sources; candidates use 16 bytes. Temporal gathering retains separate full-reservoir scratch. Combined candidate/result/temporal scratch is capped at 84 MiB. Optional `reuseSchedule=Fused` commits candidates and queues reverse shifts together, then shifts and merges forward proposals locally, without a per-candidate forward buffer. Only requested candidate slots are compiled and scheduled. Batch size adapts to that slot count, up to 262,144 targets; J6 uses 174,720 targets per full batch. Empty proposals within requested slots retain their estimator role. A view-and-spatial-cell CSR index includes every group member; selection deduplicates groups. Ranking averages continuous member scores with anchor probabilities in the first round and uniform member weights in later rounds. Joint mode uses the depth-sheared spatial/angular metric, ranks 25 groups, and commits a random subset before transport. These scores never enter the estimator. Forward and reverse shifts use the exact committed candidate IDs. No ordinary 2D reciprocal LUT is used.

Temporal reuse and each neighbor round submit asynchronously. GPU resource barriers order scratch reuse and bank transitions; there are no CPU waits inside LF stages. Scene/resource bindings are established once per stage/round, with only offsets changed between batches. LF event counters use wave-aggregated atomics while retaining exact counts; transport-failure diagnostics remain enabled by their existing option. Reservoir banks remain linear in target count: approximately 4.25 GB for the panel and 6.43 GB for the quilt, separately from scene resources and the bounded scratch.

Joint reuse now persists nominal depth guidance and the sorted 25-group pool per target. A static frame only draws a new subset with the existing frame/round RNG; anchors and path outcomes are never cached in this pool. Camera origin/U/V/W changes, dimensions, scene/transport updates, explicit reset, recompilation, and LF option changes invalidate it. Unit anchor weights share one pool across rounds; non-unit weights retain separate fresh and later-round pools to preserve both policies and their rounding. At native interlaced resolution one pool plus guidance is 1,194,393,600 bytes; two variants are 2,300,313,600 bytes. This is persistent group-ID storage, separate from bounded path-shift scratch. `cacheJointNeighbors=false` retains the uncached algorithm for GPU equivalence checks.

Profiler scopes distinguish the inclusive LF reservoir pipeline, initialization, temporal reuse, and spatial/angular reuse. `profileReuseStages=true` additionally times neighbor selection, compact queue generation, shifts, and gather separately. These per-dispatch timers have overhead; stage-profile runs are reported separately from headline frame timings.

Round one imports immutable fresh shared-RGB anchors. Later rounds import immutable preceding-round targets, with owning-channel target functions and unit MIS confidence. The pairwise estimator divides by the number of techniques, independently of history confidence. Quilt imports post-temporal RGB reservoirs and retains fixed-slot normalization, including unavailable slots. Fresh paths and temporal gathering run once per frame.

Point temporal gathering performs a deterministic bounded nearest-domain search with the calibrated profile metric, without overlap or density ratios. Interlaced area gathering commits overlapping domains before looking at their samples, interpolates a normalized mixture, transfers filter coordinates locally, preserves exact cardinal alignment, and compensates missing reverse support. Quilt Fast uses the existing four same-view bilinear domains; Nearest/Clamped snap to one pixel. Empty historical realizations retain their confidence. Final reservoirs become recursive history. Transport changes and unsupported camera motion reset history; only horizontal-parallax motion is currently accepted.

Slang 2025.13.2 crashes on the full RT program when a static member boolean is initialized with `USE_AREA_RESERVOIRS || USE_LIGHT_FIELD`. The same value is selected using preprocessor branches instead; this also preserves the non-LF specialization.

## Validation tools

- Native FalcorTest cases: LightFieldOptions, LightFieldGrouping, LightFieldGroupIndex, LightFieldCamera, LightFieldFilterNormalization, LightFieldNativeAddressing, LightFieldCategoricalEstimator, LightFieldReuseEstimator, LightFieldTemporalDomains, and LightFieldJointNeighborDraw.
- `tests/light_field/render_validation.py`: headless raw HDR render; environment variables choose representation, filter, shift, seed, dimensions, and transport validation.
- `lightFieldOptions.validateTransport`: checks actual initial path identity, repeated identity, and successful forward/inverse shifts against `1e-5 + 1e-3 * abs(expected)`. Failures are counters, never suppressed or accepted by increasing tolerance.
- `PathTracer.readLightFieldStatistics()`: explicit synchronous readback for tests; reports fresh paths, grouping, shifts, transport failures, reservoir storage, and bounded queue storage.
- `tests/light_field/run_validation.py`: transport, native, and convergence suites. Convergence uncertainty is estimated from independent run means, including uncertainty in the conventional PT reference; correlated frames are not treated as independent observations.
- `tests/light_field/run_joint_cache.py`: cached/uncached raw HDR equivalence, transport checks, and cache invalidation under motion and configuration changes. `LightFieldJointNeighborDraw` checks repeatability, distinct selections, and round-dependent sampling on GPU.
- `tests/light_field/run_scheduling.py --reference DIRECTORY`: exact before/after HDR and per-frame event-counter comparisons, including partial batches, 16 candidates, zero neighbors with temporal reuse, quilt seams, unequal repurposing, and recursive glass. This is scheduling equivalence, separate from transport acceptance.
- `tests/light_field/run_benchmark.py`: retained native Cornell timing artifacts. `--workload original` reproduces the initial Hybrid/temporal six-bounce workload; `--workload legacy` matches the older Gaussian J6x3 controls (18 mm reverse profile, Reconnection, three bounces, 8-pixel/4-view joint support, temporal OFF). `--profile-stages` is a separate diagnostic run.

Presets: `PathTracerLF.py`, `PathTracerAreaLF.py`, `PathTracerQuiltLF.py`, and `PathTracerQuiltAreaLF.py` are conventional references. `ReSTIRPTLF.py`, `AreaReSTIRLF.py`, `ReSTIRPTQuiltLF.py`, and `AreaReSTIRQuiltLF.py` enable reuse. LF options control neighbor selection independently of the ordinary 2D spatial options. ReSTIR options control temporal enablement, history cap, and shift mapping. All presets use equal bounce limits, TinyUniform, Hybrid, compact queues, and a history cap of 20.

Both D3D12 and Vulkan are compiled into the Windows Release build (`build/windows-ninja-msvc`). After enabling Windows Developer Mode, D3D12 device creation succeeds on this workstation. LF now uses explicitly padded camera/filter constant data on both backends, scalar FP64 dot products on D3D12, and a compensated calibration quotient on D3D12 to preserve the established phase arithmetic. Select the API with `Mogwai --device-type d3d12` or `vulkan`; the benchmark and validation drivers expose the same `--device-type` option. The focused checks and 164.59 ms native interlaced result are documented in [DirectX 12 bring-up](DIRECTX12.md). All generated captures and logs are under `build/lf-*`.

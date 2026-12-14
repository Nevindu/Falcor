# World space ReSTIR PT implementation plan for direct interlaced LF

Implement world-space donor discovery for the existing Falcor 9 direct interlaced ReSTIR PT pipeline. The first deliverable replaces panel/EPI neighbor lookup with a spatial index of existing LF source IDs while retaining calibrated measurements, path payloads, Hybrid shifts, target evaluation, pairwise MIS, and physical-channel resolve.

Scope is **DirectInterlaced only**. Quilt work is excluded. A persistent world-space path cache and indexing stochastic reconnection vertices are separate research projects, outside this implementation.

The expected benefit is simpler cross-view donor discovery and potentially better reuse. Performance acceptance depends on total frame cost and equal-time quality, including guide tracing and index construction.

## Initial implementation contract

The first supported configuration is Point filtering, one spatial round, full sampling with `repurposing=false`, temporal reuse disabled, `initialRISTarget="Luminance"`, `interlacedReuseTarget="OwningChannel"`, and `reuseSchedule="Direct"`. Keep `shiftMapping="Hybrid"`, one sample per pixel, and the existing lighting/path settings. The ReSTIR retrace schedule and LF reuse schedule are separate options; the initial preset can retain `retraceScheduleType="Compact"`.

Each index record identifies an existing singleton source domain, including its original physical target ID. Its reservoir retains the source target, replay seeds, LF measurement sample, reconnection state, and contribution weight. The world-space index does not average radiance or replace a bucket with a light reservoir.

The following requirements govern every milestone:

1. Generate guide geometry independently of transport samples, filter jitter, lens/time samples, selected anchors, reservoir weights, and shift success. Use the calibrated nominal measurement ray, with an explicit fixed lens/time convention and deterministic guide visibility. Point filtering alone is insufficient evidence of independence. Approximate guide geometry may affect efficiency; it must never replace the actual transport geometry.
2. Select at most `K` distinct donor IDs, excluding the receiver, using a dedicated selection RNG. Freeze the list before reading reservoirs or tracing shifts. Its actual length `k` is the estimator's donor count.
3. Preserve both path-mapping directions for each committed pair, their targets and Jacobians, the existing forward MIS and reverse compensation, and normalization by `k + 1`. Preserve the receiver's canonical contribution and support.
4. A valid guide remains indexable even when its reservoir realization is empty. An empty donor or failed forward shift remains a committed slot. Evaluate the reverse mapping independently; zero forward contribution does not imply full reverse compensation. The existing reverse-target calculation determines that compensation.
5. Missing guides and geometry rejection occur before commitment. Empty neighborhoods return the canonical result. No post-commit refill, deletion, or reduction of `k` based on transport outcomes is allowed.
6. Keep source banks immutable throughout the round and write to a separate output bank. Verify the exact source-domain interpretation at the binding boundary.
7. Do not introduce an automatic inverse hash-selection probability. Conditional on an independently selected donor set, the existing pairwise partition is the proposed estimator basis. Its validity still requires correct conditional source weights, support, and mappings. Record that argument and test it before enabling the mode.

## Index and query design

Use a GPU count, exclusive-scan, and scatter index. Falcor already supplies a GPU `PrefixSum`; its CPU total argument must remain null to avoid a synchronization. Existing `BitonicSort` is not a suitable general global sort dependency for this feature.

Let `N` be the number of singleton owners, `H` the hash-bucket count, `R` the world-space search radius, `P` the maximum query probes, and `K` the requested donor limit. Initially use cell width `R`, so a radius query visits at most 27 neighboring cells. Use world position for the cell key and apply a normal test during lookup. Direction or material guidance can follow profiling; neither is needed to define the first estimator.

### Build once per frame

1. Trace and store nominal position, normal, and validity for each owner. Derive a signed integer cell coordinate with `floor(position / R)`. Reject nonfinite values and unsafe coordinate conversions, reserving room for neighboring-cell offsets. Store full cell keys or deterministically recompute them from the stored guide with the same helper.
2. Clear `H + 1` bucket counts and `H` scatter cursors. Each valid owner increments exactly one bucket; the final count entry stays zero.
3. Exclusive-scan the counts. The final offset is the total number of valid entries.
4. Scatter owner IDs into contiguous bucket ranges. Allocate `N` ID slots, so every valid owner fits without a per-cell cap. Insert each owner exactly once.
5. Establish count-to-scan, scan-to-scatter, and scatter-to-query GPU ordering. Associate the index with the current frame and owner-map version.

Hash collisions share a bucket but never establish geometric compatibility. Verify full cell coordinates, radius, and normal agreement when admitting a donor. Dense cells require longer ranges, not silent truncation.

Use 64-bit host arithmetic for allocation sizes and check the shader's 32-bit index/count limits. Report all new buffers, scan scratch, and guide storage in the memory estimate before allocation. ID storage is `4N` bytes; offsets and cursors require approximately `8H` bytes plus sentinels, with optional separate counts adding another `4H`. Reuse compatible existing guide buffers where possible. Fail explicitly on allocation or bounds errors; do not silently reduce the source population.

### Bounded production query

1. For a valid receiver guide, enumerate the 27 neighboring cells and deduplicate their hash-bucket IDs.
2. Form cumulative lengths for the distinct bucket ranges. An empty union returns no donors.
3. Draw indices uniformly from this union using the dedicated selection stream, with at most `P` attempts. Draws may repeat; duplicate owners are discarded before commitment.
4. Check exact cell membership, Euclidean distance within `R`, normal agreement, and self-exclusion. Accept distinct eligible owners until reaching `K` or exhausting `P`.
5. Freeze the accepted IDs and pass them to the existing source conversion and shift/gather path. Unfilled slots stay invalid; only committed IDs contribute to `k`.

This is a defined bounded proposal-set sampler. It does **not** claim uniform selection among every geometrically eligible neighbor. Hash collisions waste probes and can change the selected-set distribution; counters must expose that cost. The set distribution is independent of transport outcomes.

Atomic scatter order can change fixed-seed donor identities. Tests of the bounded sampler must replay captured bucket order or compare distributions and invariants. Do not promise bitwise replay from a seed alone. A brute-force geometry oracle and a full traversal sampler belong in small synthetic tests, not in the default native-resolution path.

### Proposed configuration

These new names are design choices, not existing APIs:

| Option | Initial policy |
| --- | --- |
| `neighbors="WorldSpace"` | Explicit opt-in; existing presets keep their defaults. |
| `spatialNeighbors` | Reuse as `K`; support 0 through 8, provisional pilot value 3. |
| `angularNeighbors=0` | One world-space donor budget; no additional panel/angular quota. |
| `worldSpaceRadius` | Required finite positive value in scene units; also the cell width. |
| `worldSpaceNormalCosine` | Finite threshold in [0, 1]; choose and record the pilot value. |
| `worldSpaceProbeBudget` | `P`; provisional pilot value 64, with an explicit supported bound. |
| `worldSpaceBucketCount` | Zero derives a documented power-of-two size from owner count; positive values support collision/load diagnostics. |

Exclude panel-neighborhood settings from this mode's active controls. Treat radius and normal threshold as scene-dependent guidance parameters, not transport filters. Keep the initial radius fixed within a workload; defer adaptive/multiscale cells until the basic method is measured.

## Code changes

Paths below are relative to the Falcor checkout. New filenames are proposed.

| File or area | Change |
| --- | --- |
| `Source/Modules/ReSTIRPathTracing/LightField.h` | Add options and serialization. |
| `LightField.cpp` | Add the neighbor choice and narrow configuration validation; permit relevant diagnostics for WorldSpace. |
| `Source/RenderPasses/PathTracer/PathTracer.cpp` | Validate cross-module restrictions such as temporal OFF for the initial version. |
| `ReSTIRPathTracing.h` | Declare world index buffers, build passes, scan utility, lifecycle and diagnostics. |
| `ReSTIRPathTracingLF.cpp` | Allocate in `prepareLightFieldResources()`, compile in `compileLightFieldPasses()`, bind in `bindLightFieldReuse()`, and build before transport from the nominal-guide preparation near `selectLightFieldAnchors()`. |
| `ReSTIRPathTracingLF.cpp` group/cache setup | Skip panel-space group/search-index and joint-pool construction for WorldSpace. Share the nominal-guide stage without invoking the old candidate builder. |
| New `LFWorldSpaceBuild.cs.slang` | Clear/count/scatter kernels, validity and bounds diagnostics. |
| New `LFWorldSpace.slang` | Cell/hash helpers, exact eligibility, bounded query and dedicated selection RNG. |
| `LFReuse.cs.slang` | Add a selector branch emitting original source IDs through `gCandidates`; retain existing shifts and gather. Verify committed-count handling throughout this DirectInterlaced branch. |
| Host slot count and shader requested count | Make `lfReuseSlots()` and the corresponding shader count agree on `K`, including the zero-neighbor case. |
| Module `CMakeLists.txt` | Register new shaders using existing deployment rules. |
| New `LFWorldSpaceTests.cpp` and `.cs.slang` under `Source/Tools/FalcorTest/Tests/Rendering` | Synthetic geometry, index, query and integration tests; register in FalcorTest CMake. |
| Existing `LFEstimatorTests.cs.slang` and test entry points | Extend independent oracle comparisons for the committed-pair edge cases. |
| New `scripts/ReSTIRPTWorldSpaceLF.py` | Explicit direct interlaced pilot configuration; do not change the shared default scripts. |
| New `tests/light_field/validate_world_space.py` | Bounded validation driver with a required output directory. |
| `docs/light_field/CONFIGURATION.md` and `IMPLEMENTATION.md` | Document only configurations actually admitted by completed gates. |

Keep `PathReservoir`, `LFShift`, `LFEstimator`, and physical-channel resolve unchanged for the initial implementation unless the contract audit identifies a necessary correction. Any estimator correction gets a separate rationale and test.

Existing option updates recreate the ReSTIR module. Include new fields in serialization so dimension, calibration and option changes follow that lifecycle. Rebuild guides and the index every frame initially, including after camera/scene changes; optimize caching only after measuring its cost. Release new resources when the feature is disabled.

## Milestones and acceptance gates

### 1 Establish the contract and option boundary

Record the donor-domain and count semantics above beside the implementation. Add the opt-in mode, serialization, validation and explicit initial preset. Verify the initial source bank is fresh and immutable for the supported single round. Preserve the existing target mode, DI policy, transport RNG and merge RNG when changing only the selector.

**Gate:** option round trips and invalid combinations are tested; the feature is disabled by default; existing modes keep their configuration and dispatch behavior. No unsupported mode silently falls back to another algorithm.

### 2 Implement and verify the geometry index

Implement independent nominal guides, count/scan/scatter, exact key checks and resource lifetime. Start with synthetic positions/normals before scene tracing.

**Gate:** every valid owner is stored exactly once; ranges are contiguous and bounded; misses/nonfinite geometry are omitted consistently; negative coordinates, cell boundaries, dense cells and deliberately colliding keys pass an independent CPU oracle. Allocation arithmetic and the `N`-entry capacity invariant are checked. Test both supported graphics backends where available, recording any backend limitation.

### 3 Connect bounded selection to existing LF reuse

Implement the bounded query and feed frozen IDs into the existing selector interface. Retain the forward/reverse mapping and gathering code. Add opt-in counters for valid guides, bucket occupancy, probes, collision rejects, normal/radius rejects, duplicate/self rejects, committed `k`, and empty queries. Corrupt IDs, impossible range overflow and exhausted transport work queues are errors, not ordinary rejection.

**Gate:** changes to reservoir contents or transport seeds cannot alter guides or selected IDs when guide data, index ordering and the dedicated selection seed are held fixed. A fixed committed-pair fixture produces the same shifts, reverse targets and output through the old and new dispatch paths. Failed transport never changes the committed list or `k`.

### 4 Validate the estimator and rendered measurements

Use independent finite-domain CPU expectations, plus a non-unit-Jacobian analytic or quadrature case, to test the estimator assumptions. Cover unequal targets, partial support, channel-selective contributions, empty donor realizations, independent forward/reverse failure, `k=0`, variable `k`, and nonuniform donor-set selection. Compare production GPU calculations to those expectations. Include a deliberately outcome-dependent selector as a negative control so the test can detect the prohibited conditioning.

After renderer authorization, use small direct interlaced scenes covering diffuse overlap, glossy cross-view transport, thin occluders, background misses, channel-selective illumination, and a transmissive stress case. Compare ensemble means against matched conventional LF PT references using independent seeds. Predeclare error tolerances and uncertainty calculations. Preserve existing identity/inverse tolerances; do not relax them to pass the new selector. Separate pre-existing failures reproduced by controls from new regressions.

**Gate:** synthetic expectations and integration checks pass; rendered checks show no new unexplained systematic error; old modes pass relevant regression checks. Statistical agreement is evidence for the tested cases, not a universal unbiasedness proof.

### 5 Measure the initial direct interlaced implementation

Use two native workloads first: a diffuse scene and a textured glossy scene. Compare matched conventional LF PT, the current production LF selector, and WorldSpace. Add a fixed-donor-budget selector comparison where the existing modes allow it; retain a separate comparison against their actual production settings.

Select radius from at most three predeclared values in a small screening workload, then freeze it before native confirmation. Start with `K=3`, `P=64`; change these only in a labeled follow-up if occupancy/probe diagnostics justify it. Use a predeclared set of independent paired seeds for quality and separate repeated timing processes with fixed warmup, synchronization and execution-order rules.

Report total frame time, guide/build/query/shift/gather breakdown, actual GPU memory, committed-donor distribution, successful shifts, and raw linear physical-channel error. Compare equal-time quality and fixed-budget quality. Inspect spatial and angular consistency where calibrated reconstruction permits, using the same reconstruction for every arm. Keep diagnostic readbacks and expensive validation counters out of headline timings.

**Gate:** the feature is useful only if total equal-time quality improves for the declared workload, or a measured quality/engineering tradeoff justifies retaining it as an option. A faster query alone is insufficient. Retain results that lose and investigate the measured bottleneck before expanding the design.

### 6 Extend direct interlaced LF features one at a time

| Extension | Required change and gate |
| --- | --- |
| Common RGB reuse target | Admit the existing Point `LuminanceRGB` mode while preserving its luminance-initial, singleton and Direct-schedule restrictions. Check physical-channel reconstruction and zero-channel support separately. |
| Box and Gaussian measurements | Keep independent nominal guides; preserve actual filter variables, densities and shift terms. Validate filter footprints spanning multiple surfaces and views against matching references. |
| Repurposing with `repurposingMode="Shift"` | Index deterministic group descriptors or a deterministic union of member guides; deduplicate group IDs before selecting the random source member. Preserve `1 / (groupSize * anchorProbability)`. Test unequal anchor weights and groups spanning different surfaces. |
| Multiple spatial rounds | Specify fresh-source versus recursive-source bank semantics explicitly; use independent per-round selection streams and immutable round inputs. Measure ancestry/correlation and repeat the estimator checks. |
| Existing temporal reuse | Keep target-owned history and its current reconstruction. Audit source-bank changes, calibrated camera motion, filter support and reset conditions. Then validate supported dynamic-scene behavior separately. |

Each row is its own implementation and validation gate. Do not enable the full combination matrix at once. Compact `AnchorRGBCopy`/`AnchorRGBShift` modes currently have additional selector restrictions and need a dedicated design before admission.

## Deferred research decisions

Persistent world-space PT history needs an explicit source measure, source-frame/view/filter provenance, replay validity, lifetime and scene-version policy, fresh-sample injection, and update weights. Existing previous-frame handling does not establish arbitrary-aged history validity.

Indexing sampled reconnection vertices or suffix anchors conditions selection on a random path. It needs a separate conditional-estimator derivation. It may help mirror/glass prefixes, where nominal first-hit proximity is a weak predictor, but it is not an index-only optimization.

Adaptive cells, directional/material guidance, deterministic scatter ordering, and cached static guides should be driven by the measured limitations of the initial design. ReGIR/Yuan light caches remain complementary NEE projects rather than substitutes for this PT donor selector.

## Evidence and execution protocol

Before future experiments, consult the workspace [benchmark index](../../../benchmarks/INDEX.md), [catalog](../../../benchmarks/catalog.json), and [storage rules](../../../benchmarks/README.md). Renderer execution requires user authorization under the workspace AGENTS instructions.

Allocate each new campaign from the workspace root:

```text
python benchmarks/manage.py refresh
python benchmarks/manage.py allocate world-space-lf-pilot --project falcor9
```

Route new output, private runtimes, references, captures and large scratch data to the returned `D:\Falcor9-Benchmarks` run. Require the output path in the new driver; do not use older controllers with their hard-coded/default C: destinations. Do not change existing input/reference paths or completed campaigns. If D: is unavailable, stop the run setup without a C: fallback.

Record exact scene/material/light policy, calibration, target/filter settings, radius/probe/bucket settings, source-bank semantics, seeds, source and binary/shader hashes, timing protocol, metric definitions, worker exits and campaign completion evidence. Refresh the catalog afterward. Keep screening, strict validation and performance evidence separately labeled.

## Source anchors

- [Research memory](../../../Papers/World-Space-ReSTIR/MEMORY.md) and [methodology](../../../Papers/World-Space-ReSTIR/METHODOLOGY.md): distinguish PT suffix reuse from light caches and preserve paper/code qualifications.
- [LF orchestration](../../Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp): geometry preparation, source banks and select/shift/gather boundaries.
- [LF reuse](../../Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang), [estimator](../../Source/Modules/ReSTIRPathTracing/LFEstimator.slang), and [shift adapter](../../Source/Modules/ReSTIRPathTracing/LFShift.slang): committed-pair behavior and measurement-aware transport.
- [GPU prefix sum](../../Source/Falcor/Utils/Algorithm/PrefixSum.h): scan interface and synchronization distinction.
- [Current LF options](../../Source/Modules/ReSTIRPathTracing/LightField.cpp) and [test patterns](../../Source/Tools/FalcorTest/Tests/Rendering/LightFieldTests.cpp): supported combinations and existing test infrastructure.

The first usable deliverable is milestones 1 through 5: an opt-in, measured direct interlaced world-space donor selector. Later feature gates extend that implementation without changing its core independence and commitment requirements.

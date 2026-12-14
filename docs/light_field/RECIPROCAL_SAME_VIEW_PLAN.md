# Reciprocal same-view reuse for interlaced ReSTIR PT

## Implemented virtual-grid variant

Set `lightFieldOptions.sameViewPairing` to `Off` (default), `Reference` or `Shared`. For SSA6, use `rounds=3`, `epiDirectSpatialRounds=2`, `spatialNeighbors=epiNeighbors=6` and the existing nominal EPIDirect angular selector. Increasing the spatial prefix repeats the same operation with a fresh pattern transform per round, within the existing eight-round limit. Pure SameViewRect spatial schedules use the grid for every round.

The implementation requires DirectInterlaced, DiscreteNominal, Point, full sampling, Direct scheduling, SameViewRect, initial Luminance and LuminanceRGB reuse. Use ordinary full pairwise MIS without guiding, final neighbor overrides, fork/variance probes or transport validation. Each padded view must fit the shift batch. A capacity error is explicit.

1. [LFReciprocalGrid.h](../../Source/Modules/ReSTIRPathTracing/LFReciprocalGrid.h) groups the calibrated target IDs by nominal view. A view occupies one batch. The default `Classic` pattern orders targets in bands of five physical rows by physical stripe and spreads empty cells evenly. The measured Go calibration uses 340 × 512 cells per view.
2. Generate six disjoint perfect matchings on a periodic 128 × 128 lattice using bounded edge switches. Translate, reflect and optionally transpose the tile consistently within each view and round. [LFReuse.cs.slang](../../Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang) rejects padding, off-grid partners and pairs outside the physical SameViewRect radii. There is no wrap at view boundaries or refill. This changes the proposal distribution relative to Off.
3. Preserve each receiver's geometry gate and remember the opposite slot before gating. Shared can use the other endpoint's forward result for its reverse MIS term. When only one side accepts the link, compute the reverse shift it still needs. Each endpoint keeps its own weight, counts, RNG and merge. Reference uses identical slots but evaluates both directions explicitly.

### Dense patterns and reverse scalar writes

For the denser layout and the direct reverse MIS write, use the following in the existing interlaced SameViewRect configuration.

```python
lightFieldOptions.update(
    sameViewPairing="Shared",
    sameViewPattern="Dense",
    sameViewGather="Scatter",
)
```

`Dense` sets the width to the minimum that fits the largest view at the existing grid height. Each view is divided in physical row order into blocks of four virtual rows, with proportional populations. Within a block, sort by stripe, then order each short column vertically. Empty cells stay at the right edge. The Go grid uses 328 × 512 cells per view.

Spatial rounds alternate between six short and six wide perfect matchings. The largest absolute displacement component is 1–2 cells in odd-numbered rounds and 3–5 in even-numbered rounds. A target cannot pair with the same partner in consecutive rounds, including after random reflections or transposition. Edge switches first randomize the pattern, then favor separation between neighbors. Grid edges, padding, radius checks and geometry rejection can still leave fewer than six proposals.

In `Shared`, the original `Pull` path reads the paired RGB integrand and Jacobian during gather. With `Scatter`, each active shift writes its reverse MIS scalar into the opposite candidate's z component. The same-slot inverse guarantees a unique writer. Selection clears z before the shift dispatch, and gather reads it after the dispatch barrier. Source and peer IDs in x and w remain immutable. The central reservoir must still be active for its reverse contribution to count. This uses the existing scratch buffers.

To check equivalence, keep `sameViewPattern` fixed and compare `Reference` with `Shared`. Comparing `Classic` with `Dense` measures a change in the proposals, so their renders can differ.

## Angular pairing

Keep spatial settings fixed, for example `sameViewPairing="Shared"`, `sameViewPattern="Dense"` and `sameViewGather="Scatter"`. Change only `lightFieldOptions.angularPairing`.

| Selector | Independent reverse shifts | Share mutual shifts |
|---|---|---|
| Existing Floyd sampling | `Off` (default) | `Opportunistic` |
| Common pair priorities | `CoordinatedReference` | `CoordinatedShared`, `CoordinatedPrecomputed`, `CoordinatedCompacted`, `CoordinatedPacked`, `CoordinatedFused`, `CoordinatedBatch` |

Use one final uniform nominal EPIDirect A6 round, geometry gating enabled, after at least one reciprocal spatial round. Use rank tiles, at most four view steps and one row on either side. Streamed bands, row masks, representative or projected cells, stratification and final overrides are unsupported. Coordinated selection requires target IDs below 2²⁴.

[LFEPINominal.slang](../../Source/Modules/ReSTIRPathTracing/LFEPINominal.slang) walks each receiver’s actual depth-dependent spans. Coordinated selection hashes the ordered minimum and maximum IDs packed into 48 bits, salted by the frame seed and zero-based round. It keeps the six lowest priorities, skips self and sorts by physical ID before the usual directional geometry rejection. There is no refill. Priorities can correlate the choices of different receivers. Only compare bit equality within a table row.

[LFReuse.cs.slang](../../Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang) searches all six committed donor slots of the other endpoint in the same batch. For a mutual pair, the active forward shift writes the reverse target times Jacobian into the opposite slot. A zero-weight source leaves the cleared value intact. The opposite reverse thread skips that evaluation. Both directions read the same input bank after the spatial prefix. Unmatched and cross-batch slots still evaluate their own reverse shifts. The scratch layout and full MIS weights stay unchanged.

### Angular execution

- `CoordinatedShared` checks for reciprocal slots in the shift kernel.
- `CoordinatedPrecomputed` runs `matchAngular` after selection. It writes the reciprocal slot index or an invalid sentinel into each candidate's w component. The reverse thread can exit before fetching the source reservoir.
- `CoordinatedCompacted` adds a local queue to that same matching pass. Each 128-target group reserves space for one count and 768 original pair indices in the existing retrace buffer. A wave prefix sum and one shared counter reservation per wave pack all unmatched reverse shifts from positive-weight receivers. This includes one-sided gates and cross-batch links. Unused lanes return after checking the count. Forward slots retain their original indices. Wave order can vary because each reverse scalar has a single writer and gather reads slots in their original order.

Keep the reverse budget at zero on paired rounds. For an angular-only 6+2 control on DenseShared SSA6 use `angularPairing="Off"`, `stochasticReverseSamples=2`, `stochasticReverseRound=3`. This samples the post-gate reverse terms in the final pass. Both spatial rounds retain full MIS.

### Packed lookup and batch scheduling

Each mode below includes the preceding changes. Compare all three against `CoordinatedReference` with identical seeds and spatial settings.

1. `CoordinatedPacked` keeps the 128-target queues. Selection emits a `uint2` per receiver. Each word contains three 9-bit signed displacements encoded as dx + 255, with 511 reserved. Bits 27–29 store the exclusive ends of the previous and current rows across the two words. Sorting by physical ID before rejection preserves the row ranges even with holes. Bit 30 of the first word records positive reservoir weight. Bit 30 of the second flags wide offsets. The matcher uses the full candidate IDs for those slots, so a displacement beyond ±255 subpixel columns never removes a valid match. It stores six one-based 3-bit return slots in a separate word, with zero for unmatched edges. Extra storage is 12 bytes per batch target.
2. `CoordinatedFused` also enumerates each exact EPI interval directly in the selector. It maintains the six lowest unordered priorities, compares both 32-bit halves lexicographically and restores physical order with a six-input sorting network. Gating, directional shifts and gather retain their original slot order. This option is independent of the LF reuse schedule, which stays Direct.
3. `CoordinatedBatch` additionally reserves a contiguous reverse range per 128-target group in one batch-wide queue. Selection resets the counter and indirect arguments once per batch. Matching publishes the maximum end offset rounded up to 64-thread groups. Ordinary indirect dispatch includes all forward slots followed by only the packed reverse range. Profiling dispatches forwards directly and reverses indirectly. The argument buffer costs 12 bytes. Final padding checks the actual count.

For this six-slot schedule, `profileReuseStages` separates forward and reverse dispatches in the final angular pass. The parent shift time includes dispatch overhead. Matching and queue construction share one dispatch. Compare unprofiled frame times with profiling disabled. The [CPU tests](../../tests/light_field/test_lf_angular_packed.py) exercise the lookup layout and indirect dispatch sizing.

The standalone [C++17 test](../../tests/light_field/test_lf_reciprocal_grid.cpp) checks coverage, padding, capacity, both distance ranges and every packed displacement. The original proposal below describes design alternatives including a different grouping scheme.

### Reservoir lifetimes

Two independent `lightFieldOptions` switches default to `false`. They require temporal reuse off, full-sampling interlaced Point targets, luminance initial RIS, LuminanceRGB reuse and a reciprocal SameViewRect spatial prefix followed by exactly one EPIDirect round. Set `neighborDiagnosticSamples` to zero and leave variance probes and final forks disabled. Both switches leave neighbor selection, shifts, MIS and the display channel mapping intact.

* `fusePointInitialization` skips the initialization dispatch and its separate reservoir bank. Each singleton is its own anchor, so the Jacobian, MIS weight and categorical correction are one. The first spatial gather repeats the original seeded merge, normalization and confidence assignment for its center, including empty proposals. Reverse shifts that read a center do the same. Fresh donors retain the original unnormalized input to that operation. Later spatial rounds read the preceding round's reservoir as usual.
* `colorOnlyFinalGather` keeps the final conditional RGB sum including its central term, the zero-neighbor fallback and separate emission at resolve. With no history consumer, the angular gather can omit winner selection, payload retrieval, reservoir normalization, output writes and the final bank swap. Every spatial round still produces a reservoir. The target function remains LuminanceRGB.

To check equivalence, compare raw RGB32F hashes for identical seeds under all four settings and check forward and reverse counters. With fusion the GPU profile omits `LF initialize targets`. Include the first spatial round in the cost comparison because it now performs normalization. For the color-only switch compare the final `LF reservoir gather` event. Use separate unprofiled runs for end-to-end timing.

The [saved-run validator](../../tests/light_field/validate_lf_reservoir_lifetimes.py) accepts the benchmark directory as its only argument. It checks matched settings, per-seed hashes and counters, retained frame bits, allocated bank sizes and the presence or absence of the initialization dispatch.

## Original design

Proposed implementation. The unit of reuse is a physical display target in a particular nominal camera. Apply one reusable spatial pass to every eligible round. Each invocation reads the previous round's immutable reservoirs, writes the next bank, and releases its temporary shift results before the following round starts.

## What the optimization shares

For targets A and B paired in the same slot, compute each directed path shift once when both consumers use the same input path and transport mapping.

| Directed shift | Forward use | Reverse use |
|---|---|---|
| B → A | A gathers B's candidate | B evaluates its central path at A |
| A → B | B gathers A's candidate | A evaluates its central path at B |

The result to share comprises the shifted RGB integrand, the mapping Jacobian and the reconnection Jacobian. Each receiver evaluates its own MIS terms using its own valid count, source weight, proposal correction and target function. Preserve the existing confidence update, reservoir draws, conditional final shading and normalization. In particular, a failed transport mapping and a rejected neighbor have different roles in the estimator.

An accepted pair with two active paths can go from four directed evaluations to two. One-sided acceptance still needs both directions for the accepting endpoint. Savings depend on how many evaluations have two consumers, how many paths are active and how much the new memory access pattern costs.

## 1. Make the spatial mode independent of the schedule

Add a serialized LF option named `sameViewPairing` in `LightField.h` with validation in `LightField.cpp`. Keep the existing single-view `usePairedNeighbors` setting scoped to its existing renderer.

| Proposed value | Proposal generation | Shift execution |
|---|---|---|
| `Off` (default) | Existing same-view sampler | Existing execution |
| `Reference` | New reciprocal proposals | Both shifts independently for each accepted candidate |
| `Shared` | Identical proposals and order to Reference | Share equivalent directed shifts between endpoints |

Start with full-sampling DirectInterlaced, Point, DiscreteNominal, Direct execution and unguided SameViewRect. Use the configured rectangle radii and spatial slot count. Support the current LuminanceRGB mode first. Audit OwningChannel separately because its initial and reuse targets can differ. Validate incompatible modes explicitly. Defer guided sampling, repurposed anchors, continuous cameras, non-Point filters and specialized fork/variance diagnostics until each has its own transport and sampling checks.

In `ReSTIRPathTracingLF.cpp`, derive a round descriptor inside the existing reuse loop. Include the kind of round, logical index, random stream index, number of slots, input-bank relationship and whether this is the final shading pass. A standalone RandomScreenDisk + SameViewRect schedule uses same-view pairing for every spatial pass. In a mixed EPIDirect or supported SSAT schedule, the existing spatial prefix uses it. Subsequent angular queries use their existing code. Pairing depends on the round kind, so future schedules can interleave pass kinds. Keep temporal reprojection outside this loop.

Compile a small set of kernels by algorithm and slot count. Pass the logical round and seed at runtime. Rebind the current input/output banks once per round. Preserve final conditional shading even when a spatial pass is last. Allocate scratch for the largest batch and reuse it across all rounds.

```text
spatialIndex = 0
for logicalIndex in [0, totalRounds):
    pass = describeRound(options, logicalIndex, currentBanks)
    if pass.kind == SameViewSpatial and pairingEnabled:
        layout = chooseLayout(frameSeed, spatialIndex)
        for batch in layout.batches:
            selectReciprocalSlots(pass, batch, frameSeed, spatialIndex)
            evaluateShifts(pass, batch, executionMode)
            gather(pass, batch, shadeFinal = pass.isLast)
        spatialIndex += 1
    else:
        dispatchExistingRound(pass)
    swapInputAndOutputBanks()
```

The shared loop owns the swap for both branches. Use the logical round index for existing merge RNG and diagnostic records. Use the spatial index for matching diversity. Maintain distinct physical-target, batch-lane and local-slot indices in both the shader and the test oracle.

**Round count.** The current host caps EPIDirect at three total rounds and LF generally at eight. Start by covering the legal range. Then let the paired path express N same-view rounds plus the existing supported angular suffix. Validate the angular suffix count independently of N. Update the UI in `PathTracer.cpp`, option validation and any preset checks together. Use checked 64-bit arithmetic for allocation sizes, diagnostic strides and aggregate counts. Stream optional captures and counters per round when needed. Keep specialized diagnostic ladders restricted to their supported schedules. Avoid a compile-time array, shader variant, graph copy or full-panel capture allocation per spatial round. Exercise N above both existing limits before advertising extended counts.

**Reverse sampling.** Use full reverse MIS in paired spatial passes for the first implementation. Allow stochastic reverse sampling on an explicitly disjoint angular pass. Report an overlapping request clearly instead of silently changing its sample budget. A later combined mode can use each receiver's existing sampled reverse mask and K/m scaling when deciding which directed results have consumers.

## 2. Build calibration-aware groups and complete batches

Use `LightField::buildEPINominalIndex()` in `LightFieldGrouping.cpp` as the authoritative physical target to camera map. Share preparation and invalidation with `prepareLFSameViewRect()`. For an RGB horizontal panel, the target ID is `y * (3 * width) + n`, where `n = 3 * x + channel`. Same-camera membership comes from the calibrated lookup, including reversed views and panel edges.

Proposed first prototype in `LFReciprocalSameView.h` and `LFReciprocalSameView.slang`:

1. Partition physical coordinates into rectangles of width `radiusN + 1` and height `radiusY + 1`. Within each rectangle, group members by nominal camera. This bounds every pair's componentwise displacement by the existing radii. Clip boundaries without wrapping. Include every target exactly once.
2. Start with four layouts offset by zero or half a cell on each axis. Schedule the layout with a frame-seeded permutation and rotate through it by spatial invocation. All endpoints use the same layout for a given invocation. Vary the matching within each group separately. Test for isolated groups and repeated edges across rounds.
3. Flatten groups in spatial order. Store the physical ID and the member's local rank and group size. With two packed 16-bit fields plus a 32-bit ID the initial layout costs 8 bytes per target, about 84.4 MiB per Go layout or 337.5 MiB for four, plus batch descriptors. Check packing limits. Share the GPU camera map construction and avoid uploading unused legacy proposal tables. Profile layout count, build time, VRAM and locality before deciding on compression.
4. Pack whole groups into batches using the current slot capacity and maximum target count. For six slots the current capacity allows 174,720 targets before packing losses. Close a batch before the next group would overflow. Check that each group fits. Use an explicit valid count per batch, including the last one. Never split a reciprocal edge across batches.
5. Build layouts only on changes to physical dimensions, calibration, camera mapping, rectangle size or layout policy. Repack batch descriptors if the slot capacity changes. Frame, scene motion, seed and round choose work from cached layouts. Geometry stays dynamic.

The new layout changes the proposal distribution. The current rectangle sampler chooses a uniform subset from each target's full neighborhood. Cell membership favors some offsets, and a finite collection of layouts can exclude others. Measure per-target reachable neighbors, spatial offsets, edge coverage, same-path repetition and error. If coverage is poor, revise the layouts or add a bounded ordinary proposal path before tuning the shift kernel. Exact sharing for a given graph establishes a different property from the image quality of that graph.

## 3. Generate distinct reversible partners

For a group of size M, add one dummy rank if M is odd. Let L be this even size and P = L − 1. For M below two, emit only invalid slots. Otherwise choose up to `min(requested, P)` distinct matching indices c from `[0, P)` using the same random stream for every member of the group. Key that stream by frame seed, actual spatial invocation, layout and stable group ID. Keep it independent of path tracing and reservoir sampling. The existing bounded integer draw and subset logic provide a starting point.

For each slot and rank i use the following round-robin matching.

```text
if i == P   return c
if i == c   return P
return (2*c + P - i) % P
```

The selected rank maps back to i under the same matching. Distinct indices give distinct partners. A dummy partner or trailing slot is invalid. Preserve slot order between the two implementations. If physical sorting is added, store the inverse slot permutation too. Keep rejected or dummy slots invalid. For a six-member group, c = 1 yields pairs (0, 2), (1, 5) and (3, 4). The next slot selects a different matching index.

## 4. Share transport within a batch

Refactor `LFReuse.cs.slang` so selection, shifting and gather distinguish physical target IDs from local batch lanes. Use physical IDs for reservoir access, ray generation, geometry, RNG, diagnostics and color. Use the local lane for scratch addresses. Keep shared transport in `LFShift.slang` and pairwise weights in `LFEstimator.slang`.

**Select.** Compute `peerLane = lane - rank + partnerRank`. Store the raw peer lane even if the receiver rejects the proposal. Store the receiver's valid donor ID or invalid sentinel separately. Keep both directional decisions from `LFCompatibility.slang`. Its depth tolerance is relative to the receiver, so acceptance can differ. Keep one writer per candidate slot and preserve the barrier before shifting.

**Shift.** Lane A, slot s owns B → A. Lane B, slot s owns A → B. A computes B → A if A accepts B or B accepts A, subject to the corresponding source's activity and input identity. Write one `LFForwardResult` per local slot, including an explicit zero when skipped. The raw peer mapping supplies B's physical ID even if A rejected B. Each thread writes only to its own slot. Synchronize before gather.

| A accepts B | B accepts A | Work for two active, equivalent sources |
|---|---|---|
| Yes | Yes | Two directed evaluations serving four requests |
| Yes | No | Two evaluations for A's forward and reverse terms |
| No | Yes | Two evaluations for B's forward and reverse terms |
| No | No | Zero evaluations |

**Gather.** If A accepted B, read the forward result at `lane * stride + s` and the reverse result at `peerLane * stride + s`. Compute the reverse scalar using the existing target channel at B and the reverse result's Jacobian. Reuse the existing merge code with A's accepted K, including failed shifts, denominator K+1 and copy-through at K=0. Preserve the existing early-outs, winner payload, channel write and history. After all batches complete, swap reservoir banks once and advance the logical round.

For the full reverse implementation, keep the existing candidate record's valid physical ID and correction in x/y. Reserve z for the Reference path's separately evaluated reverse scalar and w for the reciprocal local slot address, with an explicit invalid sentinel. Recover the raw physical partner ID through the layout even on one-sided acceptance. The stochastic mask and proximity diagnostics already use w in their own specializations. Guard those combinations at validation and compilation. Keep the paired kernel's stride equal to its own spatial slot count even when the final angular pass has a different count.

**Source identity.** For a shift B → A, the forward request reads the donor at B. The reverse request reads the central path at B. When both bindings refer to the same immutable reservoir bank and mapping, they share directly. Treat source activity independently from geometry acceptance.

- On a first spatial pass with fresh donors, `gSources` can read `mpLFFresh` while `gCentral` reads `mpReservoirs`. Point identity initialization still performs normalization and may change activity. Start with Reference execution where equivalence is unproven. Implement the first-pass fast path as a dedicated milestone.
- Trace the singleton identity path through `LFInitial.cs.slang`, `PathReservoir.slang`, `LFShift.slang` and `Shift.slang`. Verify all transport inputs, including path flags, seeds, payload, destination ray, Jacobian convention and cache mode. Prove the active path is preserved by construction or carry an initialization provenance bit. Handle zero-weight and one-consumer cases explicitly. Use separate evaluations when two live consumers need different mappings. Each gather still uses its own bank for weights and confidence.
- Temporal history, resets and camera cuts can change the actual bindings. Classify the banks from the same logic as `bindLightFieldReuse()` on each invocation. Verify every source case against independent shifts. Expose actual fallback counts.

## 5. Validation and rollout

| Milestone | Verification before proceeding |
|---|---|
| CPU builder and matching oracle | Compare against the renderer's camera map. Check membership, radii, self-exclusion, slot reciprocity, uniqueness, odd sizes, partial cells, clipped edges, multiple calibrations, reverse views and batch boundaries. |
| GPU proposals and Reference | Compare CPU/GPU peer IDs, gate masks, accepted counts and deterministic seeds. Inspect coverage against Off before and after gating. |
| Shared transport | Replay the same proposals, gates, order and RNG against Reference. Compare directed integrands, Jacobians, reverse scores, winners, weights, confidence, intermediate reservoir payloads and final linear output. Require bitwise parity for deterministic matched work and investigate any discrepancy. |
| General schedules | Exercise one, two, several and extended spatial counts, pure spatial and mixed schedules, K=3 and K=6, fresh donors, temporal warmup, valid history and reset, and a final spatial shading pass. Confirm stable scratch allocation as N grows. |
| Performance and rendering | Compare Off, Reference and Shared on the same build. Use Off versus Reference for selection quality and Reference versus Shared for execution cost. Report end-to-end time versus Off. |

For a future authorized benchmark, begin with the existing static Cornell diffuse Go setup, paired seeds, LuminanceRGB and the 16,384 spp reference. Use the original timing protocol with profiling disabled and separate GPU captures. Record selection, shift, gather, complete rounds, frame time, layout preprocessing and peak memory. Count requested directions, unique executed shifts, one-sided gates, fallback evaluations, repeated pairings and valid K. Measure linear and tone-mapped RMSE, coverage and cross-seed variance. Follow with temporal motion and difficult visibility or glossy cases before generalizing.

Save per-seed metrics and hashes as each frame is scored. Retain one matched render per configuration and the reference. Follow the benchmark catalog and D-drive storage procedure for future runs.

## Design checks completed

An in-memory arithmetic check exercised 5,691,392 directed rank/partner mappings for groups of size 2 through 257 and spot-checked larger packed ranks. All 16 combinations of two directional gates and two active flags produced the expected consumers under a common input bank. Renderer integration, GPU output equivalence, coverage, memory traffic and performance remain to be tested.

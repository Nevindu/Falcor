# PrunedRace three-round preselection: row ownership masks

## Change

The radius-one SSAT PrunedRace path now forms each family's two pruned address
intervals as a 15-bit mask for the five covered pixel columns. In each row it
intersects that mask with earlier valid query windows, assigning each address
to the first containing family. This replaces a per-address scan of earlier
`queries.contains()` calls. The assignment still uses earlier *windows*, not
only earlier pruned ranges: an address can be owned by a family whose angular
range did not enumerate it. The subsequent family and address iteration order,
exact weight calculation, three independent exponential races, top-six heaps,
transport, and estimator are unchanged.

The implementation is in `Source/Modules/ReSTIRPathTracing/LFNeighbors.slang`.
The repeatable native runner is
`tests/light_field/profile_pruned_race_preselection.py`.

## Matched native A/B

Falcor 9 Release, D3D12, RTX PRO 6000 Blackwell, Cornell 1440x2560 DirectInterlaced,
one initial path tree, six joint weighted neighbors, three direct reuse rounds,
PrunedRace, repurposing and temporal reuse off. Each variant was deployed and
run in three fresh Mogwai processes. Each process used 24 warmups and 16
unprofiled `renderFrame()+device.wait` timing samples; the headline is the
median of process medians. Separate instrumented runs supply the preselection
GPU event. Capture and readback occur outside timed intervals.

| Variant | Whole frame | Preselection GPU stage |
| --- | ---: | ---: |
| Original per-address owner scan | 107.262 ms | 54.932 ms |
| Row ownership masks | 92.235 ms | 40.112 ms |

The frame improves by 15.027 ms (14.01%), and preselection improves by
14.821 ms (26.98%). The stage measurements come from a separate profiled run
and should not be subtracted from the unprofiled frame timings. This A/B
isolates the row-mask change; no PT matching or cache change was made.

## Exactness and records

- `LightFieldSSATPruned`, `LightFieldWeightedRounds`, and
  `LightFieldWeightedNeighborSampling` pass on D3D12 after deployment.
- All eight single-frame native HDR captures with seeds 100000 through 833103
  match the saved accepted 1-tree PrunedRace outputs bit for bit. The runner
  also checks one seed in each subsequent timing process. At fixed settings,
  the previously reported error metrics therefore remain identical.
- Deployed and source `LFNeighbors.slang` hashes match. The retained shader's
  SHA-256 is `8f2bf746cd507b05726b071c32554c5d6f36f1c959b0e712a96eca64b1b08a89`.

Native logs, frozen shaders and worker, timing vectors, event records, and EXRs:

- `D:\Falcor9-Benchmarks\pruned_race_preselection\20261001T001843Z\original`
- `D:\Falcor9-Benchmarks\pruned_race_preselection\20261001T001534Z\row_mask`

The prior one-tree equal-time PT match used the old 107 ms reuse budget. A new
equal-time comparison should remeasure the lower budget and choose a new PT SPP.

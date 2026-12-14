# Optional nominal-camera EPIDirect CSR selector

Implemented 2026-11-11. This is an optional **Point + DiscreteNominal + full-sampling** selector. Enable `epiDirectNominal`; it defaults to false. Continuous EPIDirect keeps its existing implementation and camera model.

## Algorithm and contract

The GPU exports the integer camera ID used by `LightField.center()` for every physical subpixel, including view reversal. A stable host bucket construction makes sorted physical-address lists for each `(row, nominal camera)` pair. The lists partition the panel exactly. Upload packed uint16 addresses, uint32 list offsets, and packed uint8 camera IDs. At native Go resolution these persistent resources total **33,853,444 bytes (32.285 MiB)**. Construction, GPU readback and upload occur during resource preparation; scene depth and frame seed do not rebuild them. Resolution changes rebuild groups, and changing light-field options recreates the ReSTIR module.

For a target, a candidate is eligible when it is in the panel, is not the target itself, and satisfies:

```text
abs(row - targetRow) <= epiRowRadius
abs(cameraID - targetCameraID) <= epiDirectViewRadius
h     = FP32(3 * guide.w)
shift = FP32(h * FP32(cameraID - targetCameraID))
rho   = FP32(FP32(float(stripe) - guide.x) - shift)
isfinite(shift) && isfinite(rho)
abs(rho) <= FP32(3 * epiDirectResidualRadius)
```

`guide.w` remains the renderer's signed **panel pixels per camera step**; `h` is subpixel-address units per step. `guide.x` retains the actual primary-guide coordinate, including its film-coordinate round trip. The target camera ID comes from the authoritative map, not from flooring a continuous coordinate. View differences never wrap. All RGB addresses, including same-view neighbours, participate.

Within one camera list, shift is constant and the FP32 residual is monotone in stripe address. Two predicate-based binary searches identify the exact eligible slice. The selector then:

1. Computes each candidate camera's shift once and reuses it across rows.
2. Stores at most 27 packed slice descriptors, counts their members, and records the target's raw rank if present.
3. Uses Floyd sampling with unbiased bounded integer draws to select distinct global ranks.
4. Sorts the ranks, lifts them past the excluded target, and decodes them in one forward pass over slice descriptors.
5. Sorts the final physical IDs and pads unused slots with `0xffffffff`.

No candidate-by-candidate enumeration, period construction, calibration verification, or address reservoir occurs at selection time. There are still list searches and memory reads. The static table build enumerates the panel once. The shader's source-level scratch sizes are not compiler register/spill measurements.

Every eligible address has inclusion probability `min(1, requested / population)` under independent uniform bounded draws. Fill is `min(requested, population)`. Each reuse round has a separately keyed RNG; old enumeration seed-to-ID parity is intentionally not required. Physical-address sorting is retained for merge order.

## Configuration

Example `lightFieldOptions` fragment (lighting and transport options are deliberately unspecified):

```python
{
    'representation': 'DirectInterlaced',
    'interlacedViewMode': 'DiscreteNominal',
    'filter': 'Point',
    'repurposing': False,
    'neighbors': 'JointSpatioAngular',
    'jointPoolBuilder': 'EPIDirect',
    'jointNeighborSelection': 'Weighted',  # Existing EPIDirect dispatch name.
    'epiDirectNominal': True,              # This selector is uniform.
    'epiDirectEnumeration': False,
    'epiDirectIntervalRanks': False,
    'epiDirectCellEnumeration': False,
    'epiDirectRandomOrder': False,
    'epiGuidance': 'PrimaryHit',
    'epiNeighbors': 6,
    'epiDirectViewRadius': 4,
    'epiRowRadius': 1,
    'epiDirectResidualRadius': 8,           # Logical pixels, not subpixels.
    'epiGeometryGate': False,
    'rounds': 3,
    'reuseSchedule': 'Direct',
}
```

Current specialization: requested count 0..8, integer view radius 0..4, row radius 0..1, one to three reuse rounds. Unsupported larger bands fail validation; they are not truncated. Current-frame SameViewTableR10 spatial prefixes are accepted under the existing six-neighbour prefix constraints. Nominal EPIDirect temporal reuse is not enabled. Filtered or repurposed modes are rejected.

`epiSourceViewBudget`, EPI Gaussian sigmas and EPIDirect geometric retry controls do not define this population. The three band radii above do. A separate postselection normal/depth gate can reduce accepted fill; it was disabled in this validation/profile. Transport shifting, Jacobians, visibility, reservoir MIS and final physical-channel shading are unchanged.

## Validation and selector profile

Evidence: `D:\Falcor9-Benchmarks\epi-direct-nominal-csr\20261112T011747991924Z` (`REPORT.md`, `protocol.json`, `manifest.json`, validation/frequency/profile JSON, logs and raw outputs).

- All 11,059,200 native camera assignments and CSR partition/order checked in both view orders; actual nominal ray reconstruction matches bitwise.
- Known points on the nominal rays reproject consistently with the signed EPI shear on both sides of the convergence plane (0.003 logical-pixel tolerance).
- 113,640 GPU exhaustive support cases pass; independent CPU selection reproduces every output ID. Cases include saved Cornell shears, both view orders, three rounds, noninteger guides, boundaries, counts 0/1/3/6/8 and nonfinite/extreme inputs.
- 131,072 additional sampling-frequency calls pass exact CPU RNG replay and address/pair frequency checks.
- All 66,328,662 valid nominal-profile output IDs pass membership and uniqueness checks. Mean fill 5.997600/6. Every one of the 11,550 underfilled targets has its complete population and selected IDs verified independently on CPU.
- Existing `LightFieldEPIDirectOptions`, `LightFieldEPIDirectCells`, and `LightFieldEPISelection` regression tests pass.

One selector dispatch over 11,059,200 distinct native targets, six slots, Point DiscreteNominal:

| Selector | Mean ms | Range of three process means, ms |
|---|---:|---:|
| Nominal EPIDirect CSR | 3.847658 | 3.835390–3.866071 |
| Ordinary uniform EPI, arithmetic | 14.009030 | 13.999121–14.028691 |
| Ordinary uniform EPI, indexed | 14.699699 | 14.690629–14.711276 |

Three processes, 12 rotated forward/reverse timing blocks per process, two dispatches per timestamp interval, 72 measurements per arm. Ordinary EPI uses eight queried bins and three rows, with cutoff disabled. Its indexed/arithmetic outputs match bitwise. The new selector uses the exact ±4-view/±1-row/±8-pixel-residual population; **its support differs from ordinary EPI**. It reduces this isolated selection cost by about 72.5% versus the arithmetic EPI control.

These are compute-only timings on the RTX PRO 6000 Blackwell, not frame times or a comparison against Continuous EPIDirect. The native profile tiles saved Cornell *shears* across unique physical target addresses; these are numerical fixtures, not newly recorded nominal-scene primary hits. Initialization, guide capture, path shifts, merges, static table construction and image error are outside the timing. Ordinary EPI's shared multi-round optimization is not measured by this one-round profile. No register/spill counts or full-render speedup are claimed.

No image renders or PT references were generated. Before quality claims, run the intended nominal scene/policy and score against a matching DiscreteNominal PT reference; retain Continuous mode as a separate camera-model control.

## Reproduction

Allocate a new D: run using the workspace benchmark manager. Run `validate_epi_nominal_csr.py prepare`, build with `build_nominal_csr.cmd <allocated-run>`, then run phases `freeze`, `gpu`, `regression`, `profile`, `analyze-profile`, `report`, each with `--out <allocated-run>`. The profile requires an idle GPU and never stops other jobs. All these phases are compute tests/profile or file analysis; none renders a scene. Refresh the workspace benchmark catalog after completion.

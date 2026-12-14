# Neighbor-selection diagnostic

Run from the Falcor checkout after building the Release PathTracer plugin:

```powershell
& 'C:\Users\nevi\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' tests/light_field/compare_neighbor_selections.py
```

`--smoke` runs two seeds at 65 × 33. The full run uses the Cornell scene at 1440 × 2560 with the same eight seeds used by the equal-time benchmarks. Both modes use one fresh tree per physical subpixel, no temporal reuse or repurposing, three joint spatio-angular rounds, and six requested neighbors per round. Indexed uses its cached 25-entry RankedPool with radius 8 pixels and angular radius 4. PrunedRace uses the SSAT joint builder with the benchmark's Gaussian parameters and no compatibility guiding. The controller loads the saved Indexed equal-time configuration, then checks each renderer's effective properties and seed schedule.

The renderer writes each selected **source target ID** just before transport shifts. This distinguishes selection from later shift failures and reservoir merges. For each seed, the binary layout is little-endian `uint32[round][sample][slot]`; `0xffffffff` means no candidate. `target-ids.u32` gives the target IDs. The sampled targets are uniformly spaced through the physical-subpixel target buffer, with a stride that rotates through RGB channels. Cached Indexed pool IDs and counts are also captured before the six-slot draw in `*.pool.u32`.

The controller validates bounds, excludes self-neighbors, checks cached-pool membership and uniqueness, and reports set overlap, invalid or repeated slots, screen distance, and calibrated view-coordinate distance. Set overlap counts each ID once, even if a method repeats it in multiple slots. View-coordinate distance is reconstructed from the saved calibration and is descriptive; it does not replace a shader eligibility check. The capture is opt-in through `neighborDiagnosticSamples` and should remain disabled (`0`) in timing benchmarks. The diagnostic does not measure error or matched PT time.

The explicit `writeLightFieldNeighborSelections()` call also writes a
`*.guidance.f32` sidecar when native joint guidance is available. It contains
little-endian `float32[sample][3]`: horizontal EPI shear, nominal-miss flag,
and calibrated view coordinate. This readback happens only on the explicit
diagnostic call; it has no work in the normal frame loop. It reads the full
guidance buffer into CPU memory before retaining the sampled rows.
`analyze_neighbor_distribution.py CAPTURE` uses it to measure depth-aligned
residuals, Indexed-pool membership, stencil coverage, and diversity across
rounds, and to produce distribution plots and a panel map. See
[the controlled distribution investigation](NEIGHBOR_DISTRIBUTION_GAP.md).

Results, effective properties, raw captures, logs, source hashes, and a report are saved under `D:\Falcor9-Benchmarks\neighbor_selection_diagnostic\<UTC timestamp>`. A run is accepted only if both renderer workers finish and source/deployed shader hashes remain unchanged.

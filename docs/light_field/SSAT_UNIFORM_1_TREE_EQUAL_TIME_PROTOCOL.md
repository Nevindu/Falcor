# One-tree uniform PrunedRace versus matched-time PT

Authorized October 12, 2026. Use Cornell Box at native Go 1440x2560,
DirectInterlaced physical RGB subpixels, one fresh RIS tree per target,
three directly chained joint reuse rounds and six distinct neighbours per round
where available. There are 11,059,200 targets and fresh trees per native output.
Temporal reuse, repurposing, compatibility guidance, accumulation and denoising
are off. PT uses no reuse. Both arms share the frozen camera, Gaussian LF
measurement filter, LegacyClamp boundary, calibration, lighting and transport.
Surface/diffuse/specular/transmission bounce limits are three; RR, NEE and MIS on.

Candidate support is the accepted full X/Y {-3,0,+3} configuration with seven
angular query offsets {-3,...,+3}, hence 63 SSAT queries. Radius-one gathers use
full query support in all rounds; the hard angular cutoff is +/-2 view units
per query, retaining the 1/32-subpixel inverse guard. Each distinct admitted
candidate has weight one regardless of query overlap. PrunedRace uses its
validated uniform upper bound. Saved sigma properties 6/2 are retained for
configuration continuity, but the frozen shader's Gaussian weight functions
are replaced by constant one.

Uniform scoring is an isolated shader variant, not a current serialized renderer
mode. Copy the accepted runtime from
`D:/Falcor9-Benchmarks/ssat_uniform/20261011-quick-full-xy3/runtime` into a new
C: output folder. Check its plugin and LFSSAT/LFNeighbors/oracle shaders against
the source campaign hashes. Both benchmark arms use this identical frozen runtime
with FALCOR_DEVMODE=0. Never patch the shared checkout or deployed renderer.
Record archived-runtime provenance separately from the current benchmark scripts.

First rerun the exhaustive GPU selection, eligibility and uniform weight-bound
oracle. Then run two 65x33 smoke processes with two seeds each. The reuse smoke
requires 6,435 fresh trees, 63 queries, six slots, nonzero inverse-check coverage
and zero transport failures. Configuration/effective properties and GPU identity
are audited after every process.

Measure a fresh native reuse budget and integer PT-SPP search. Each setting has
three fresh processes, three setup frames, 24 warmups and 16 measured frames.
Time renderFrame plus device.wait; exclude startup/compilation, capture,
statistics readbacks and optional profiling or diagnostics. Use the median of
process medians. Select the largest measured PT SPP under budget, with its
adjacent successor over budget. Before quality capture, run three rotating-order
reuse/PT/PT-next repeats. If the boundary moved, adjust one SPP using timing only
and repeat, up to three calibration attempts. Require process-median CV <=5%.

Capture eight raw native HDR outputs per arm using seeds 100000, 204729, 309458,
414187, 518916, 623645, 728374 and 833103. All eight PrunedRace images must match
the saved uniform-1 images bitwise; no archived image is substituted into the
new results. Score each separately against the same 4096-SPP reference with SHA
`0d1d10099067553a1e5ffb7bccf1f1214a84bb1b213f60bc136a33b85a61ef13`.
Use physical-subpixel RMSE, relRMSE and MAPE with reference+0.008456253378533818
relative denominators. Report mean, SD, SE, paired differences and descriptive
95% Student-t intervals. Retain shared finite-reference noise without subtracting
it. Time-error is `t_ms * mean(error_seed^2)`; MAPE uses ratios and its product is
heuristic. Do not score an averaged image.

After quality, repeat nine rotating-order timing processes. Require the same
integer-SPP bracket, <=5% CV and <=5% drift from pre-quality calibration.
Headline times come from final verification. Accept only clean exits and
unchanged runtime, inputs and archived-source/script hashes. Preserve failures
as partial, and do not retune SPP using image quality. Save raw captures, hashes,
all timings/settings, scores, provenance and the pre-run protocol.

The total is 26+3P native processes, including the GPU oracle; P is the number of
initial PT SPP probes. Each additional pre-quality boundary adjustment adds nine.
Reserve archived-runtime copy size plus 8 GiB on C:. The shared EPI timing code
is reused with explicit PrunedRace configuration and worker callbacks; EPI
statistics and image-control checks are not used for this selector.

```powershell
python tests/light_field/gris_1_tree_ssat_uniform_equal_time.py check
python tests/light_field/gris_1_tree_ssat_uniform_equal_time.py run
```

Output: `build/lf-ssat-uniform-1tree-equal-time/<UTC-stamp>`.

Completed October 12, 2026: [accepted campaign report](../../build/lf-ssat-uniform-1tree-equal-time/20261012T191648Z/REPORT.md).
The accepted campaign completed 56 processes. Uniform PrunedRace took 91.381 ms;
PT25 took 91.201 ms (99.803% utilization); PT26 exceeded the budget at 94.807 ms.
PrunedRace had 15.045% lower mean MAPE, 4.552 times PT's RMSE and 7.955% higher
relRMSE; each direction held on all eight seeds. All PrunedRace captures matched
the archived uniform control bitwise. GPU oracle, transport smoke, frozen-input
and provenance checks passed. Two preliminary smoke-only attempts are retained
with their harness fixes documented in the report. The campaign stores its
pre-run protocol, raw captures, all timing trials and paired uncertainty.

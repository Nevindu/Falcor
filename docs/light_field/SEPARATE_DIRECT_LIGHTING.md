# Separate direct lighting for LF

Set `reSTIRPathTracingOptions.sampleDI=false` with
`lightFieldOptions.repurposing=false`. The final image contains full lighting;
this is not an indirect-only output mode. The default is still `sampleDI=true`.

Primary-hit next-event estimation and the corresponding BSDF-hit emitter or
environment contributions retain the existing light/BSDF MIS weights and enter
`pathL0`. Directly visible surface emission and background also enter that buffer
in LF separate-DI mode. Contributions after an additional surface bounce remain
in the path reservoir. Later-bounce light sampling is unchanged.

The tracer averages `pathL0` into the existing per-target `lfTargetColor` buffer
over the initial trees. LF resolve adds that value to the final indirect
reservoir contribution, then selects the physical target channel. The direct
term is not shifted, temporally reused, or multiplied by the number of rounds.
No additional ray pass or new buffer allocation is required. Non-LF primary
emission handling remains unchanged.

Repurposed anchors cannot supply an independent direct estimate for every target,
so that combination is rejected. RTXDI and LF decoupled shading remain outside
the supported configurations. The current validation covers static CornellBox,
with temporal reuse off, at one and 32 initial trees. Benchmark results use one
tree and the original Luminance initial-RIS target; Channel is used only as a
validation tool to eliminate the final channel-resampling variance in the
no-reuse partition-equivalence test.

Additional tests cover directly visible emissive surfaces and a constant
environment background at one and 32 trees, plus a CornellBox/environment
partition comparison. The separate direct estimator is the fresh primary
light/BSDF estimate, not a separate ReSTIR DI reservoir.

## Original PrunedRace U2 preset

Use `ssatScoreMode="Gaussian"`, `ssatSpatialSigma=3`, `ssatAngularSigma=0.5`,
`ssatPrunedViewCutoff=2`, and `ssatSampler="PrunedRace"`. The X/Y query offsets
are {-1,0,+1}, the angular offsets are {-3,...,+3}, and each query has a
radius-one gather: 63 query locations before overlap removal.

`ssatPrunedViewCutoff` selects the guarded inverse-enumeration envelope, matching
the historical U2 shader experiment. The default remains six views. Two views
intentionally removes some nonzero Gaussian tails. It does not change the
Gaussian sigma or truncate each family's contribution when evaluating the
full query-sum weight of an admitted address. Numerical inverse guards and
admission through overlapping families still apply. This option is distinct
from `ssatUniformAngularCutoff`.

## Reproducible validation and benchmark

`tests/light_field/benchmark_lf_separate_di.py validate --output <directory>`
freezes the renderer and inputs, tests partition equivalence with no reuse at
one and 32 trees, checks direct-only invariance across one and three reuse
rounds, and exercises production transport validation.

`tests/light_field/validate_lf_direct_emission.py --output <same-directory>`
adds the primary-emitter and environment validation cases.

`tests/light_field/benchmark_lf_separate_di.py run --output <same-directory>`
runs the native 1440x2560 CornellBox equal-time campaign. Three timing processes
per setting use 24 warmup and 16 measured frames. Rotating-order calibration and
verification require PT SPP to fit and SPP+1 to exceed the ReSTIR budget. Eight
independent raw HDR frames per arm are scored against the established full-light
4096-SPP reference using physical-subpixel RMSE, relRMSE and MAPE. Time-error is
frame milliseconds times mean squared per-seed error; its MAPE version is
heuristic. Compilation, capture, profiling and readback are excluded from timing.

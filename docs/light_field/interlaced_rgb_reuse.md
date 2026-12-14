# Interlaced common RGB reservoir-target control

`lightFieldOptions.interlacedReuseTarget` selects `OwningChannel` (unchanged default)
or `LuminanceRGB`. This is independent of `initialRISTarget`: the control requires
the existing `Luminance` initial RIS target and changes the subsequent reservoir
target throughout initialization and every spatial/angular reuse round.

The supported control is full-sampling DirectInterlaced, Point filtering, Direct
reuse scheduling and temporal reuse disabled. It retains RGB path transport and
the physical subpixel cameras. It does not restrict candidates to the same colour
or change candidate generation, gates, neighbour RNG, or proposal-slot handling.

For LuminanceRGB, initialization and forward/reverse pairwise MIS use the same
`PathRISState::toScalar()` target (0.299R + 0.587G + 0.114B). Every intermediate
reservoir is selected and normalized with that target. In the final round the
renderer evaluates the conditional RGB contribution of the reservoir draw, using
the actual MIS/Jacobian/correction merge weights and the existing count+1 divisor.
Only the destination's physical colour component is written to a float buffer.
The resolve pass adds retained primary emission/separate DI once and assembles
the three physical subpixel outputs. A dedicated per-target buffer avoids racing
three shader invocations on one float4 output pixel.

Final conditional shading is intrinsic to this control, regardless of the
separate single-view/quilt `useDecoupledShading` preference. With zero requested
reuse slots, the initial reservoir resolves normally and no conditional buffer
is allocated. The default OwningChannel estimator is unchanged.

Diagnostics expose `reuseTargetFunction`, `conditionalPhysicalChannelShading`
and `conditionalColorBytes`. Explicit neighbour readback also exports
`.conditional-channel.f32`, in native panel Y/X/RGB order, for a CPU resolve check.

Validation includes `LightFieldInterlacedRGBReuseOptions`, the existing
`LightFieldDecoupledRGB` finite-domain final-winner oracle, initial RIS tests,
native repeated-seed checks, sampled neighbour-ID parity, and native buffer-to-
image reconstruction. Final-channel scalar cancellation does not imply that
changing the reservoir target in preceding rounds leaves path selections intact.

Run `tests/light_field/benchmark_ssa_rgb_target.py --run` for the explicit native
Cornell control. It freezes its runtime and retains the verified diffuse emitter
override from the preceding SSA benchmark. It compares owning-channel and common
RGB targets at three bounces, then independently at six bounces to align the
saved diffuse quilt transport truncation. Each depth has its own PT reference
and matched-SPP bracket; the six-bounce alignment does not equalize quilt and
interlaced sampling lattices or gates. Results are written under
`output/ssa-rgb-target-control` at the workspace root.

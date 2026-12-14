# Channel-specific initial RIS for DirectInterlaced LF

Set `lightFieldOptions.initialRISTarget` to `"Channel"` to use the physical
subpixel's channel as the initial RIS target. `"Luminance"` remains the default.
The mode requires `representation="DirectInterlaced"` and `repurposing=false`;
unsupported combinations fail validation. Quilt and shared-anchor repurposing
have not been adapted to this mode.

```python
lightFieldOptions = dict(
    representation="DirectInterlaced",
    repurposing=False,
    initialRISTarget="Channel",
    # Keep the existing EPI or SSAT/PrunedRace options here.
)
```

This changes the target used by initial NEE, BSDF-hit and camera-visible
emitter/environment candidate insertion, and by the initial-tree reducer's
normalization. It does not change RGB transport, BSDF or light proposal
sampling, roulette, neighbor generation, coverage, or round-specific neighbor
draws. One and multiple initial trees use the same policy. No extra member is
added to the path or reservoir payload.

Fresh-source forward and reverse MIS evaluate the actual initial target. For
example, a green source reused at a red destination is normalized using its
green source target and evaluated in red at the destination. A source whose
own channel is zero can be empty even when another channel is positive; its
proposal is retained and reverse compensation must still be computed. Later
reuse already targets the owning subpixel channel. Full RGB path information
is retained for shifting between colors. This is a scalar estimation policy,
not a grayscale conversion of the scene or a scalar-only transport renderer.

The shader specialization `LF_INITIAL_RIS_CHANNEL` is supplied by the owner
PathTracer to both tracing and LF compute passes. Changing properties rebuilds
the programs and resets the existing reservoir pipeline. Default single-view
and LF luminance selection retain their previous target.

## Validation and quick experiment

`LightFieldChannelInitialRIS` exercises the production NEE, BSDF-hit and
visible-emitter insertions and the production 1/2/16/32-tree reducer for all
three channels. It includes unequal source densities, mixed and zero channel
support, all-empty trees, RGB retention and selected-tree replay metadata.
`LightFieldChannelInitialReuse` checks cross-color forward/reverse compensation
with empty sources and failed shifts. Existing initial-tree and categorical/
reuse estimator tests cover the default mode. `LightFieldOptions` checks the
new option and rejects unsupported combinations.

The quick harness is `tests/light_field/benchmark_initial_channel_ris.py`:

```text
python tests/light_field/benchmark_initial_channel_ris.py smoke --output <folder>
python tests/light_field/benchmark_initial_channel_ris.py native --output <folder>
```

Both commands render. The harness freezes the deployed runtime, asserts source/
deployment agreement, and supports resuming completed workers. Native work
requires a passing smoke run. It compares Luminance/Channel for uniform EPI
and uniform SSAT PrunedRace at 1 and 32 trees. Native Cornell remains
1440x2560, three reuse rounds, six neighbors, repurposing and temporal off,
full lighting in the reservoir, and no decoupled shading. EPI retains eight
bins and three rows; PrunedRace retains the integrated historical uniform
coverage. Both use the production uniform-selector optimizations.

Four matched quality seeds produce raw single-frame EXRs per arm. Neighbor
IDs must match bitwise across initial-target modes. One-tree Luminance images
must match the previous integrated selector benchmark bitwise. Two processes
per arm run in reversed order; each excludes 24 warmup frames, then times 32
frames with `renderFrame + device.wait`. Profiling and neighbor readback are
disabled for those timed frames.

Errors are measured on individual physical subpixel values against the
existing 4096-SPP reference. RMSE, relRMSE and MAPE use the unchanged
`interlaced-physical-subpixel-v2` schema. Results average per-image errors,
not the errors of a four-image average. Time-error is the median of the two
process median times multiplied by mean squared per-image error, for each
metric. This is a quick A/B efficiency comparison; it does not render a new
matched-SPP PT baseline or five-second accumulated images. Finite reference
noise and the small trial count limit fine distinctions.

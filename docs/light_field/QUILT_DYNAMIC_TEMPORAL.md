# Point quilt motion and dynamic temporal reuse

Point quilts with ReSTIR PT temporal reuse allocate an `RG32Float` motion texture.
The default `ReSTIRPTQuiltLF.py` graph enables rigid dynamic-scene reuse through
the existing option:

```python
"reSTIRPathTracingOptions": {
    "useTemporalResampling": True,
    "temporalUpdateForDynamicScene": True,
    "shiftMapping": "Hybrid",  # Reconnection is also supported.
    "retraceScheduleType": "Compact",
    "useAreaReservoirs": False,
},
"lightFieldOptions": {
    "representation": "Quilt",
    "filter": "Point",
    "repurposing": False,
}
```

The dynamic option is now serialized, so Python properties and saved graphs
actually retain it. Its default remains false for existing configurations.
Interlaced rendering and filtered quilts retain their existing localization,
history-reset policy, and transport. They reject dynamic temporal reuse.

## Motion convention and allocation

Each atlas pixel stores two FP32 values: **previous UV minus current UV**, in
normalized **view-local** coordinates, with positive y downward. Multiply by
the tile dimensions to obtain pixel displacement. The atlas is storage only;
reprojection always keeps the target's view ID and rejects out-of-tile donors.
Invalid projections (including behind-camera points) contain NaN and are rejected
before conversion to integer coordinates.

Initial tracing writes the vector from sample zero's nominal primary hit, before
RIS selection. No additional primary visibility ray is required for localization.
Hits use Falcor's `Scene.getPrevPosW()` and each view's previous off-axis camera;
misses project the environment direction. Camera translation, rotation, and FOV
changes use the saved LF camera basis. No central-camera V-buffer is used.

Only one current motion texture is needed, with no ping-pong copy. At 4092×4092
its payload is 133,955,712 bytes (127.7501 MiB). It is allocated only for Point
quilt temporal reuse and released when that path is disabled. This is additional
to reservoir, geometry, and acceleration-structure storage.

Explicit diagnostic readback is available after rendering:

```python
metadata = renderer.writeLightFieldMotionVectors("absolute/path/motion.f32")
stats = renderer.readLightFieldStatistics()
# quiltMotionVectorBytes, quiltMotionVectorFormat, quiltDynamicTemporal
```

The binary file is tightly packed little-endian float32 `[atlasY][atlasX][xy]`.
Readback is synchronous and is never performed during ordinary rendering.

## Dynamic transport and supported changes

Temporal lookup selects the previous nearest pixel in the same view. The forward
mapping evaluates the old path in the current scene; the reverse MIS mapping
evaluates the fresh path in the previous scene. Both use Falcor's existing
`TraceTemporalUpdate`, previous transforms/TLAS, shading, visibility, prefix
replay, and suffix reevaluation. This updates indirect lighting and occlusion even
when the visible receiver itself has zero motion. Temporal reuse runs before the
existing spatial/angular passes; the six-neighbor quilt sampler is unchanged.

History is retained for **rigid triangle-mesh animation**, with Falcor's scene
animation enabled, plus camera motion. Animation enable/disable transitions,
material/light changes, mesh deformation/skinning, topology changes, procedural
geometry motion, render-option changes, and resizing reset history. The previous
TLAS shares current BLAS geometry; it is not a valid snapshot of deforming meshes.
Scenes containing procedural geometry therefore reset on geometry motion too.
These fallbacks render fresh estimates instead of reusing stale transport.
Light-tile RIS replay and central-camera specular/disocclusion vectors are rejected.

## Validation

`LightFieldQuiltMotionProjection` compares GPU vectors and donor addresses with
an independent off-axis projection oracle for all 66 views, both view orders,
camera rotation/translation, depth-changing motion, and background directions.
`LightFieldQuiltMotionInvalid` checks behind-camera, nonfinite, degenerate, and
out-of-view projections.

`tests/light_field/validate_quilt_motion.py --output <fresh-directory>` runs
animated-plane readback/projection checks, history retention/reset checks, and
moving-occluder comparisons against independent 8-spp PT realizations for Hybrid
and Reconnection. It compares four local-view regions across all 66 views using
standard errors across independent runs, not correlated temporal frames.
Existing strict transport tolerances are unchanged.

Validated on D3D12 / RTX PRO 6000 Blackwell on 2026-10-27:

- Both GPU motion tests passed. Animated-plane vectors, including reversed
  ordering and camera rotation, matched the independent oracle within 0.00013 px.
- Both temporal directions remained active during rigid motion. Material edits,
  explicit resets, animation toggles, and resize invalidated history as intended.
- With 32 independent runs per method, the largest regional discrepancy from
  8-spp PT was 1.061 standard errors for Hybrid and 1.137 for Reconnection.
  This is a focused dynamic-scene regression, not a general convergence proof.
- A 4092×4092 two-frame animated test produced the expected 133,955,712-byte
  finite motion buffer and 16,154,768 forward/reverse temporal shifts.
- Interlaced Point camera-motion and Gaussian emitter captures were bitwise
  identical to the saved pre-change images; all existing statistics matched.
  The filtered-quilt camera-motion transport regression also passed.

Full evidence: `build/lf-quilt-dynamic-temporal/20261027/final-validation.json`.

# Compatibility-guided random disk reuse

Set `neighbors="RandomScreenDisk"` and `randomDiskGuiding="PositionNormal"` to
adapt the neighbor selection in Junkins et al., *Compatibility-Guided Neighbor
Selection for ReSTIR* (2026), Sections 4.3 and 5, to this Falcor 9 light-field
renderer. Uniform disk selection remains the default.

```python
lightFieldOptions=dict(
    representation="DirectInterlaced", filter="Gaussian",
    repurposing=False, neighbors="RandomScreenDisk",
    spatialNeighbors=6, angularNeighbors=0, spatialRadius=8.0,
    randomDiskGuiding="PositionNormal", randomDiskCandidates=32,
    randomDiskEarlyStop=True,
    ssatCompatibilitySolidAngle=0.05,
    ssatCompatibilityNormalPower=8.0,
    rounds=3, reuseSchedule="Direct",
)
```

For each target, up to K distinct physical subpixels are sampled uniformly
from the configured panel-space disk. Each candidate receives the paper's
nominal-primary-hit weight

`exp(-distance(p_i,p_j)/s_i) * max(dot(n_i,n_j),0)^beta`, where
`s_i = distance(p_i,eye_i) * sqrt(Omega/pi)`.

The defaults are `Omega=0.05` steradians and `beta=8`. A hit/miss pair has
weight zero; two misses have weight one. The target and candidate geometry is
cached from one nominal ray query per physical subpixel each frame, including
animated scenes. No path sample, reservoir weight, radiance, or shift outcome
influences selection. Each reuse round uses a separate selection RNG stream.

The shader assigns exponential keys to the K candidates and takes the M
smallest positive-weight keys, implementing A-ES weighted sampling without
replacement. If fewer than M candidates have positive weight, zero-weight
candidates fill the remaining slots in random order. It can terminate the
candidate draw early once more than M distinct candidates have compatibility
above 0.5. The paper also uses R2 disk proposals and a precomputed offset
table; this implementation retains Falcor's uniform discrete offset table and
samples it without replacement. It is an adaptation of the paper's guiding
rule, not a reproduction of its exact proposal sequence.

The existing pairwise LF reuse estimator and transport are unchanged. Geometry
guided selection is independent of the path samples, but this implementation
does not by itself establish an image-quality or equal-time improvement. Use
paired seeds, the same reference, and a fresh matched-PT search for evaluation.

## Verification

The Release PathTracer and FalcorTest targets build. `LightFieldOptions`,
`LightFieldRandomScreenDisk`, and `LightFieldGuidedRandomScreenDisk` pass;
the guided GPU test checks the A-ES distribution, unique selections, and
zero-weight fallback. A two-frame 65×33 Cornell D3D12 render with an 8-pixel
disk, K=32, M=6, three rounds, and transport validation completed. It produced
finite nonzero HDR output, one fresh path per target, and zero reuse identity
or inverse failures. The configuration, output, and statistics are in
`D:\Falcor9-Benchmarks\guided_random_disk_smoke\20260930`.

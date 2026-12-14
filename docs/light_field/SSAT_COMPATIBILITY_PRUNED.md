# Compatibility-guided PrunedRace

Set `ssatCompatibility="PositionNormal"` to combine [Junkins et al.'s
compatibility heuristic](https://doi.org/10.1145/3820024) with
the existing joint spatio-angular SSAT
weight. This is an opt-in mode of `ssatSampler="PrunedRace"`; the default is
`"None"`. It does not change the path estimator or reuse transport.

```python
lightFieldOptions=dict(
    representation="DirectInterlaced", filter="Gaussian", repurposing=False,
    neighbors="JointSpatioAngular", jointPoolBuilder="SSAT",
    jointNeighborSelection="Weighted", ssatSampler="PrunedRace",
    ssatCompatibility="PositionNormal",
    ssatCompatibilitySolidAngle=0.05,
    ssatCompatibilityNormalPower=8.0,
    ssatGatherRadius=1, ssatSpatialSigma=3.0, ssatAngularSigma=0.5,
    spatialNeighbors=6, angularNeighbors=0, rounds=3,
    reuseSchedule="Direct",
)
```

For target `i` and candidate `j`, the race weight is

`w(i,j) = wSSAT(i,j) * exp(-distance(p_i,p_j)/s_i) * max(dot(n_i,n_j),0)^beta`,

where `s_i = distance(p_i,eye_i) * sqrt(Omega/pi)`. The defaults `Omega=0.05`
and `beta=8` follow the paper. `p` is the nominal primary-hit world position,
`n` the normalized geometric face normal, and `eye_i` the target's nominal
view-ray origin. Two nominal misses receive compatibility one; a hit/miss pair
receives zero. Opposing normals receive zero when `beta > 0`. Selection reads no path sample, reservoir
weight, radiance, or shift outcome.

The existing seven SSAT query families, candidate enumeration, keyed
exponential race, six-slot heap, and independent round seeds remain in place.
Each retained candidate's key is `E/w`. The old SSAT upper bound is still valid
because compatibility is at most one. After the first bound test, the shader
reads one cached candidate hit, tightens the bound by compatibility, and only
then evaluates the full SSAT weight if the candidate can still enter a heap.
The full-enumeration SSAT path supports the same weight as an oracle for the
focused GPU test. The paper's bounded random candidate pool and early stopping
are not part of this mode.

The checked-in SSAT enumeration retains its six-view cutoff. The earlier
two-view cutoff experiment can use this compatibility option as well, but that
cutoff remains a separate experimental change to candidate eligibility.

One nominal ray query per physical-subpixel target writes hit position and
normal into a 24-byte-per-target buffer. The same pass also computes the
existing depth-guided shear, avoiding a second ray query during preselection.
The cache is refreshed every frame, including when the camera is static, so
animated geometry is not reused from an earlier frame. At 1440x2560
interlaced resolution, the hit buffer is 265,420,800 bytes, in addition to
the existing 132,710,400-byte guidance buffer. `readLightFieldStatistics()`
reports `compatibilityHitBytes` and the effective parameters. The build and
cache reads belong in total frame timing for equal-time comparisons.

`LightFieldSSATCompatibilityPruned` compares the selected IDs from the pruned
race with full SSAT enumeration under synthetic hit positions, normals, and
misses, in both view orders. A small headless Cornell render validates the
native pipeline. Neither check establishes a quality or time improvement;
compare this mode against SSAT-only PrunedRace using the same reference and
seed protocol, with PT freshly matched to each measured runtime.

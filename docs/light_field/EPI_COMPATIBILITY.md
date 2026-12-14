# Uniform EPI with position/normal compatibility

This opt-in EPI selection mode blends a uniform weight with the position/normal
heuristic in Junkins et al., [Compatibility-Guided Neighbor Selection for
ReSTIR](https://doi.org/10.1145/3820024), Section 4.3. It keeps the analytical EPI
candidate construction, neighbor budget, path shifts, and reservoir estimator.

```python
lightFieldOptions=dict(
    representation="DirectInterlaced", filter="Gaussian", repurposing=False,
    neighbors="JointSpatioAngular", jointNeighborSelection="Weighted",
    jointPoolBuilder="EPI", ssatSampler="Race", epiGuidance="PrimaryHit",
    epiLookup="Arithmetic", epiSharedCandidates=True,
    epiNeighbors=6, epiSourceViewBudget=8, angularRadius=4, epiRowRadius=1,
    epiScoreMode="Uniform", epiDistanceCutoff=0., rounds=3,
    epiCompatibilityAlpha=0.5,
    epiCompatibilitySolidAngle=0.05,
    epiCompatibilityNormalPower=8.,
)
```

For target i and candidate j, the selection weight is

`w(i,j) = (1-alpha) + alpha * h(i,j)`

`h(i,j) = exp(-length(p_i-p_j)/s_i) * max(dot(n_i,n_j),0)^beta`

`s_i = max(length(p_i-eye_i) * sqrt(Omega/pi), 1e-6)`.

`epiCompatibilityAlpha` is in [0,1], defaults to zero, and blends weights rather
than fixing a count of uniform versus guided selections. Alpha zero preserves
the original uniform race and disables the additional geometry work. The solid
angle must be positive and finite; normal power must be nonnegative and finite.
These settings require EPI, a Uniform base score, and repurposing OFF. The LF
measurement filter can still be Gaussian: it is separate from selection weights.

Two nominal ray misses have compatibility one; a hit/miss pair has compatibility
zero. Orthogonal or opposing normals have compatibility zero for positive beta.
At alpha one, a lexicographic race ranks all positive-weight candidates ahead of
exact zeros. If fewer than the requested number have positive weight, the
remaining slots are filled uniformly without replacement from zero-weight
candidates. Pure compatibility is computed in log space so small positive
weights do not underflow into the fallback tier. This uniform floor and fallback
are explicit adaptations, not a reproduction of the paper's complete algorithm.

## Geometry and three rounds

Compatibility uses nominal LF primary-hit world positions and normalized
geometric face normals, not a reservoir's selected path. The existing nominal
hit pass traces one guide ray per physical subpixel each frame and writes a
24-byte hit record. That data is shared by all rounds. An EPI candidate's score
is computed once when `epiSharedCandidates=True`; each round still receives a
separate keyed race. Static-camera frames refresh hits to handle scene animation.

The captured, jittered initial primary ray remains the EPI candidate guide when
`epiGuidance="PrimaryHit"`. That guide is held fixed across all benchmark
variants. The added compatibility data is independent of filter and path RNG,
but this does not establish unbiasedness of the existing sample-dependent EPI
candidate construction. Setting `epiGuidance="Nominal"` also makes candidate
construction use the nominal guide, and changes the candidate-pool experiment.

The primary-hit EPI buffer alone has neither the world normal nor independent
geometry, and the LF pipeline has no separate per-subpixel nominal V-buffer.
Consequently the guide queries are an explicit additional cost in this version.
At 1440x2560, the nominal cache adds 265,420,800 bytes for hits and 132,710,400
bytes for the existing guidance buffer. Total frame timing must include tracing,
cache writes, candidate reads, and compatibility scoring. This mode does not
perform an image-wide candidate search or additional per-candidate ray queries.

## Validation and benchmark

`LightFieldEPICompatibilityDistribution` checks two-neighbor inclusion
probabilities against an independently derived sequential-draw distribution in
three rounds. It covers position and normal terms, misses, all-zero and partial
fallback, and very small positive weights. Existing EPI lookup, projection,
reservoir, selection, and option tests remain applicable.

`tests/light_field/benchmark_epi_compatibility.py --output <new-directory>` runs
alpha 0, 0.5, 0.75 and 1 on the same native Cornell camera and 48-address stencil,
with eight paired seeds, three timing processes each, and two native indexed
checks at both alpha 0.5 and alpha 1. The frozen runtime, captures, settings,
checksums, error metrics, time-error products, stage times, and selected-neighbor
diagnostics are retained in the new directory. It requires the existing frozen
4096-spp reference and a freshly built renderer.

The benchmark's alpha-zero images and IDs must match the earlier uniform EPI
campaign exactly. Nominal target-hit captures must match across seeds and
compatibility settings. Opt-in hit diagnostics are excluded from timed frames.

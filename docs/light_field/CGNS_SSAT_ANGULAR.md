# CGNS geometry with SSAT-style angular compatibility

Opt-in selector for the existing Point/DiscreteNominal EPIDirect rank-tile
pipeline, including its SameViewRect spatial prefix. This is a proposed LF
adaptation, not the CGNS paper's tested heuristic or SSAT reconstruction.

Add these settings to an existing SSA(6), SA(6), or SA(3) configuration:

```python
nominalGuiding="PositionNormalSSAT",
nominalGuidingCandidates=32,
nominalGuidingSolidAngle=0.05,
nominalGuidingNormalPower=8.0,
```

`nominalGuiding="None"` is the unchanged default. `"PositionNormal"` uses the
same candidate pool/race and geometric weights with the angular factor disabled,
providing a matched geometry-only control. These settings do not enable temporal
reuse or change the number of initial trees, shifts, or reservoir merge slots.
The mode supports exactly 3 or 6 selected neighbors; K may range from M to 32.

## Weight

For a target i and candidate j:

```
radius_i = max(distance(primaryPosition_i, nominalCameraOrigin_i)
               * sqrt(solidAngle / pi), 1e-6)
geometry = exp(-distance(primaryPosition_i, primaryPosition_j) / radius_i)
           * max(dot(geometricNormal_i, geometricNormal_j), 0)^normalPower
angularSpan = 2 * atan((viewCount-1) * viewSpacing / (2*convergenceDistance))
sigmaViews = max(1, roughness_i^2 * (viewCount-1) / angularSpan)
angular = responsive_i ? exp(-0.5 * ((view_j-view_i)/sigmaViews)^2) : 1
weight = geometry * angular
```

The Gaussian uses receiver roughness and nominal view-index separation, matching
the simpler rule in LFStudio `stationary_aperture_weights.cuh:30-44`. It includes
the one-view minimum bandwidth. It does **not** use reflected lobe-axis separation,
average donor/receiver roughness, integrated specular reflectance, Fresnel blending,
or a learned material score. Roughness remains Falcor's evaluated floating-point
value (rather than copying LFStudio's eight-bit storage quantization).

The angular span above is derived from the endpoints of Falcor's uniformly spaced
camera line at the convergence plane. The Gaussian remains in view-index units;
it is not an assertion that these cameras have uniform physical angular spacing.
This convention is explicit so a later actual-angle ablation cannot silently
replace it.

## Material classification and geometry

A separate nominal ray query each frame obtains the primary hit and material
properties at texture LOD 0. No reservoir-selected lobe, random continuation,
path contribution, weight, or transport outcome is read.

The receiver is responsive if it has an enabled specular/delta reflection lobe
with nonzero F0, or an enabled transmission lobe on a transmissive material.
Otherwise it receives the diffuse angular factor 1. Mixed diffuse/glossy materials
receive the full glossy factor; there is no continuous diffuse/specular blend.
This is an explicit mapping from Falcor material properties to the SSAT-style
classes. Falcor StandardBSDF advertises a specular lobe even at F0=0, so testing
the lobe flag alone would misclassify the diffuse benchmark. A transmission
classification uses this same roughness heuristic, not a refraction-aware model.

Position/normal weighting uses geometric face normals. The existing post-selection
shading-normal/depth rejection, including its no-refill behavior, remains separate.
Two misses have geometric weight 1; a hit/miss pair or opposing normals at positive
normal exponent have weight 0. Angular information is neutral on misses.

## Selection and cost

The existing rectangle or EPI population supplies K distinct, uniform candidates
without replacement. An independent exponential race chooses M=3 or M=6 from
them, with stable physical-address order for merging. Positive scores are kept
in log space. If fewer than M candidates have positive weight, uniformly ranked
zero-weight candidates fill the remaining slots. Small positive scores do not
underflow into this fallback tier. A population smaller than M still underfills.
There is no candidate-search early stopping in this first version.

Only donor selection changes. Radiance, path shifts, Jacobians, MIS, reservoir
weights, and final shading are not multiplied by the compatibility score. These
properties alone do not constitute a proof of the entire LF estimator's unbiasedness.

The first version adds a 32-byte nominal guide per physical subpixel, plus the
existing 12-byte nominal guidance cache, and one nominal primary query per target
per frame. At 1440x2560 this totals 486,604,800 bytes, approximately 464 MiB, beyond
the pre-existing buffers of the baseline configuration. Material evaluation is
only compiled for PositionNormalSSAT. Include guide generation, candidate reads,
and weighted selection in eventual timings. There are no extra path continuations.

## Validation

`LightFieldCGNSOptions` checks opt-in validation and the unchanged default.
`LightFieldCGNSWeights` checks diffuse neutrality, receiver-roughness Gaussian,
one-view floor, geometric weights, and incompatible pairs against CPU formulas.
`LightFieldCGNSDistribution` checks 3/6-donor subset frequencies against exact
sequential sampling probabilities, uniqueness, stable ordering, and all-zero or
partially zero fallback. `LightFieldCGNSProposals` compares 32-candidate rectangle
and nominal EPI draws with an independently enumerated population, including both
streamed and non-streamed rank decoding and image edges. Production compilation
is checked separately without rendering frames.

No quality, performance, temporal-reuse, or rendered-image unbiasedness result is
implied by these tests. The requested implementation does not launch a benchmark.

# Combined quilt spatial + angular reuse

Enable this opt-in policy through `lightFieldOptions`:

```python
{
    "representation": "Quilt",
    "repurposing": False,
    "neighbors": "QuiltEPIDisk",
    "quiltCombinedSA": True,
    "quiltPureEPI": False,
    "spatialNeighbors": 3,
    "angularNeighbors": 3,
    "spatialRadius": 10.0,
    "quiltAngularViewCount": 8,
    "rounds": 1,
}
```

Each round reads one input reservoir population and performs one shared update.
The first `spatialNeighbors` slots use consecutive entries from Falcor's disk
sequence, with a random starting index, in the target view only. The remaining
`angularNeighbors` slots use distinct other views at the rounded EPI projection,
without a spatial offset. Both counts support 0–8 (up to 16 total); zero total
skips reuse. Defaults are 3 spatial and 3 angular donors.

`quiltAngularViewCount` caps the number of eligible **other** views, not the
number of donors. Zero uses all in-bounds other views (up to 65 for a 66-view
quilt). A nonzero cap makes a centered contiguous window inside the in-bounds
view interval, retaining the target before removing it from angular eligibility.
The window shifts at interval endpoints to retain the requested support where
available. For an odd number of other views, the extra side is the lower-index
side away from boundaries. `quiltViewCount` is ignored by combined SA.

Spatial boundary misses, duplicates and self hits are retained as fixed proposals.
Unavailable angular slots remain empty. There is no refill based on visibility,
reservoir weight or shift success. The existing path shift, full Jacobian, pairwise
MIS and optional decoupled shading use the combined requested slot count.

The GUI exposes these controls under **Quilt EPI reuse → Combined spatial +
angular**. Enabling it disables the mutually exclusive pure-angular policy.
Existing disk × views and pure-EPI modes retain their six-slot behavior when
`quiltCombinedSA` is false. Interlaced selection is unchanged; enabling this flag
for an interlaced representation is rejected.

Validation consists of `LightFieldQuiltCombinedSAOptions`,
`LightFieldQuiltCombinedSA`, the existing quilt selector GPU tests, and the small
capture script `tests/light_field/validate_quilt_sa.py --output <directory>`.
The capture script checks eight single-frame 176×96 cases, including exact
six-spatial/zero-angular and zero-spatial/six-angular parity with existing modes.
It collects no timing or quality benchmark results. These are selection and
integration checks, not a proof of transport correctness or a quality comparison.

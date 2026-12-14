# Deferred repurposing estimator investigation

Recorded 13 October 2026 at the user's request. This is a possible future
change for repurposing ON, especially `AnchorRGBShift`. It is deferred while
the main investigation evaluates full sampling (`repurposing=false`), joint
spatio-angular selection, random disk selection, and matched-time PT.

The candidate change is to rebalance the final anchor expansion MIS weights
while preserving partition of unity, support compensation, Jacobians, and
categorical anchor-probability correction. No replacement formula has been
validated or implemented.

The current estimator gives a three-member group with identical integrands,
unit Jacobians, and uniform anchor probabilities coefficients 5/3 at the
chosen anchor and 2/3 at the other members. Averaging over anchor choices gives
one, but the coefficient variance is 2/9 even in that ideal case. Two-member
groups give 3/2 and 1/2, with variance 1/4. This can increase image variance
without violating the simple identical-member expectation check.

Two native diagnostic seeds showed owning-channel RMSE at actual anchors of
0.168965 before expansion weighting and 0.316375 after it; PT4 at the same
locations measured 0.182064. Anchors comprised 36.72% of physical targets but
about 71.6% of total squared error. These are conditional location diagnostics,
not complete replacement images or proof of bias. Summing final-round RGB
contributions instead of selecting one RGB path lowered pre-expansion anchor
RMSE to 0.157778, a separate effect.

Removing the final coefficient offline is not an acceptable fix. Across the
two probes it reduced mean overall RMSE from 0.226629 to 0.182110 but increased
mean relRMSE from 0.655092 to 0.867785; support failures and large shifted
contributions still require careful weighting. A conditional RGB mean is also
not a transportable path and must not be shifted using one selected path's
metadata.

Any future implementation must derive and test the new estimator for unequal
anchor probabilities, group sizes one through three, unequal integrands,
non-unit Jacobians, failed shifts, and reservoir normalization. Validate means
and variance independently, retain original behavior as a control, then repeat
the same native eight-seed quality and uninstrumented timing comparison.

This mechanism is specific to final expansion in the repurposing-ON experiment.
It does not explain the existing repurposing-OFF joint-selector results.

Evidence: [diagnostic results](../../build/lf-anchor-shift-diagnosis/20261013/results.json),
[diagnostic script](../../tests/light_field/diagnose_anchor_shift_variance.py),
[current MIS functions](../../Source/Modules/ReSTIRPathTracing/LFEstimator.slang),
and [final expansion](../../Source/Modules/ReSTIRPathTracing/LFFinalAnchorShift.cs.slang).

# One-tree compatibility-guided PrunedRace, two-view cutoff: equal-time PT

Use the timing, PT matching, eight-seed quality, scoring, provenance, and
acceptance rules in `GRIS_1_TREE_EQUAL_TIME_PROTOCOL.md`. This variant uses
one fresh path tree per pixel, three direct chained joint spatio-angular reuse
rounds, six weighted neighbor selections per round, no temporal reuse, and no
repurposing. It selects neighbors by PrunedRace with `ssatCompatibility` set
to `PositionNormal`, `ssatCompatibilitySolidAngle` 0.05 sr, and
`ssatCompatibilityNormalPower` 8. The comparison PT pass has compatibility
disabled, no reuse, one frame, and no accumulation.

The experimental SSAT enumeration cutoff is `phase ± 2/views` rather than
the retained `phase ± 6/views`. This restricts the candidate set. Position
and normal compatibility changes the PrunedRace selection weight within that
set. Both alter the neighbor-selection distribution; these results alone do
not establish estimator unbiasedness. Match PT SPP afresh to this variant's
measured time, using PT@1 for an initial SPP estimate and verifying the
integer SPP timing bracket. Score the same eight paired seeds against the
frozen 4096-SPP PT reference.

Run `tests/light_field/run_gris_1_tree_u2_compat_equal_time.py`. It checks
source/deployed shader parity, temporarily deploys the two-view variant,
runs the controller on `D:\Falcor9-Benchmarks\gris_1tree_u2_compat_equal_time`,
then restores and verifies the six-view shader. The campaign saves both
shader variants, scripts, configurations, source hashes, reference,
calibration, timings, raw EXRs, per-seed metrics, and restoration audit.

# Random screen-space subpixel reuse control

`lightFieldOptions.neighbors="RandomScreenDisk"` selects distinct physical
subpixels uniformly from a panel-space disk. It is a control for evaluating the
benefit and cost of LF/EPI-aware candidate selection. It supports DirectInterlaced
with repurposing OFF or ON; other representations are rejected.

```python
"lightFieldOptions": {
    "representation": "DirectInterlaced",
    "filter": "Gaussian",
    "repurposing": False,
    "neighbors": "RandomScreenDisk",
    "spatialNeighbors": 6,
    "angularNeighbors": 0,
    "spatialRadius": 8.0,
    "rounds": 3,
    "reuseSchedule": "Direct",
}
```

Radius is in panel pixels, with horizontal subpixel spacing of one third pixel.
It must be positive and at most 256. `spatialNeighbors` controls the requested
count (up to eight). `angularNeighbors` must be zero, and `Weighted` joint
selection is rejected outside JointSpatioAngular. The joint builder, angular
radius, and EPI guidance do not participate in disk selection.

## Sampling and estimator

A small CPU-built offset table contains every nonzero integer `(dx,dy)` satisfying
`dx*dx + 9*dy*dy <= 9*radius*radius`. `dx` is in physical subpixel units, and `dy`
in panel pixels. All targets share this table; it contains no geometry, view IDs,
or radiance. Framebuffer dimensions and target addressing are unchanged.

The shader samples offset indices uniformly, rejects out-of-panel locations and
duplicates, and returns the requested number of distinct targets when available.
The bounded-integer draw uses rejection to avoid modulo bias, with bijective
integer mixing to avoid exposing the TinyUniform LCG's low-bit patterns.
After 64 proposal attempts, a bounded scan uniformly samples remaining targets
one at a time. This handles tiny panels or disks with fewer eligible targets
without hanging or changing the ordered without-replacement distribution.
Unavailable slots remain invalid; an empty disk retains the central reservoir.

Selection uses a dedicated RNG stream keyed by destination, frame seed, and round.
All RGB channels and views are eligible. No calibration lookup, depth guidance,
EPI search, ranking, radiance test, or outcome-dependent retry occurs in selection.
The ordinary LF transport still uses calibrated source/destination rays,
forward/reverse shifts, support handling, and owning-channel target weights.
With repurposing OFF, round one imports fresh canonical paths, as before. With
repurposing ON, anchor-to-target shifting first initializes every physical
subpixel reservoir; disk reuse then draws physical subpixel IDs directly from
that initialized target bank. There is no group remapping or additional
categorical correction during disk reuse. Later rounds import prior-round
targets in both modes. The pairwise estimator uses the source's owning-channel
target function for ON disk reuse, including reverse support. A failed
anchor-to-target shift can leave an initialized target reservoir empty; disk
selection still treats it as a proposal and does not retry based on its weight.

`measureReuseSuccess=true` adds two optional diagnostic counters:
`reuseForwardPositive` and `reuseReversePositive`. They count attempted shifts
whose Jacobian and shifted target function are both positive. Dividing by the
corresponding attempted-shift count gives a useful-proposal rate, not a general
geometric visibility or transport-correctness rate. Reverse first-round targets
use the shared-RGB policy, matching the estimator. Counters are compiled out by
default and are disabled during timing measurements.

## Focused checks

- `LightFieldRandomScreenDisk`: GPU checks for membership, no self/duplicate
  targets, full/partial/empty neighborhoods, fractional radius, panel boundaries,
  native corner addressing, and uniform first-choice/ordered-pair frequencies.
  Includes the bounded scan on a one-pixel panel with only two eligible subpixels.
- `LightFieldOptions`: accepts interlaced repurposing ON/OFF and rejects quilt,
  nonzero angular count, and excessive disk radius.
- `LightFieldReuseEstimator`: existing GPU constant-field, empty-proposal,
  owning-channel, categorical-weight and reverse-support checks pass unchanged.
- Three-frame 65 x 33 Gaussian disk probes, repurposing/temporal OFF, six neighbors
  and three rounds, pass under Reconnection and Hybrid. Reconnection checks 6,176
  fresh identities and 67,707 reuse inverse/identity mappings; Hybrid checks 6,176
  and 65,936 respectively. All reported failures are zero at the existing
  `1e-5 + 1e-3 * abs(expected)` integrand tolerance. These are focused Cornell
  probes, not a renewed acceptance of all FP32 transport cases.
- Native comparison retains eight independent single-frame captures for each
  radius (4, 8, 16) and round count (1, 3), with the existing 4,096-spp PT reference.
  Joint RankedPool and Weighted are rerun with the same build and seeds.

The driver `tests/light_field/run_disk_comparison.py` records physical-subpixel
MAPE, RMSE, and relRMSE using Reservoir-Splatting's original v2 scorer; useful-shift
rates; and separate static-camera and horizontally moving-camera timings.
Quality captures have no temporal reuse or accumulation. Timings have diagnostic
success counters disabled, stage profiling enabled, six warmups, and three
measured frames, excluding capture and statistics readback from timed intervals.
The moving-camera timings are not scored against the static PT reference.

The older Reservoir-Splatting checkout is read-only; imported CPU scorers do not
write bytecode there. No quilt or broad convergence campaign is required by this
control.

The Windows Release PathTracer/FalcorTest build and the three focused unit/GPU
tests passed. Build/test logs, probe HDR and per-frame statistics are retained in
`build/lf-random-disk/20260928T004005Z/`. Transport and native render processes
completed and were reaped.

## Native comparison results

Measured September 27, 2026 (local time), D3D12 on RTX PRO 6000 Blackwell. Cornell box, 1440 x 2560 interlaced panel (11,059,200 physical-subpixel targets), Gaussian LF filter, repurposing OFF, temporal OFF, Reconnection shifts, three surface bounces, Direct reuse dispatch. All methods request six neighbors per round. Each image has one fresh path sample per physical subpixel; three reuse rounds do not mean three fresh spp.

Quality values below are means over the same eight independent, unaccumulated single-frame seeds, against the saved matched 4,096-spp PT reference. MAPE and relRMSE are ratios, not percentages. Timings are synchronized renderFrame + device.wait means over three frames after six warmups, with GPU stage profiling enabled and success diagnostics disabled. These are short iteration measurements, not an exhaustive timing campaign. Static timings include steady-state cache reuse; moving timings translate the camera horizontally by 0.00025 world units each frame.

| Selection | Rounds | MAPE | RMSE | relRMSE | Static ms | Moving ms | Positive forward shifts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Disk radius 4 | 1 | 0.397902 | 0.555947 | 0.879669 | 28.65 | 28.24 | 87.19% |
| Disk radius 4 | 3 | 0.245362 | 0.620299 | 0.587861 | 57.10 | 55.50 | 86.84% |
| Disk radius 8 | 1 | 0.391715 | 0.554880 | 0.860685 | 27.29 | 27.14 | 87.88% |
| Disk radius 8 | 3 | 0.228092 | 0.612249 | 0.545420 | 57.78 | 57.37 | 87.42% |
| Disk radius 16 | 1 | 0.396262 | 0.560104 | 0.871842 | 26.67 | 27.49 | 87.08% |
| Disk radius 16 | 3 | 0.233672 | 0.607967 | 0.568171 | 58.39 | 56.91 | 86.69% |
| RankedPool | 1 | 0.324980 | 0.522607 | 0.638658 | 28.92 | 120.49 | 99.07% |
| RankedPool | 3 | 0.159080 | 0.591019 | 0.318706 | 61.44 | 152.73 | 99.03% |
| Weighted | 1 | 0.315934 | 0.502623 | 0.611977 | 95.71 | 96.21 | 99.25% |
| Weighted | 3 | 0.190069 | 0.581990 | 0.373339 | 239.58 | 240.59 | 99.23% |

Radius 8 has the lowest MAPE and relRMSE among the disk controls in this scene. At three rounds radius 16 has slightly lower absolute RMSE, but higher relative errors. RankedPool reduces relRMSE versus radius-8 disk by 25.8% at one round and 41.6% at three rounds. Its static frame time is only about 1.06x the disk control; moving-camera time is about 4.44x / 2.66x at one / three rounds because guidance changes trigger pool rebuilding. Weighted improves both relative metrics over disk, but costs substantially more in these measurements.

This supports the quality benefit of LF-aware selection at equal fresh-path and neighbor budgets. It does not establish an equal-time accumulated-image winner: quality captures use the static reference camera, and moving-camera frames were timed but not scored. The three-round absolute RMSE increase is also present in the earlier joint comparison; large errors around the bright emitter dominate that metric even when relative errors improve.

The positive-shift fraction counts a positive Jacobian and positive shifted target function among attempted shifts from positive-weight sources. It is a proposal-usefulness diagnostic, not a transport-correctness test. Reverse fractions and raw counts are retained in report.json.

### Selected GPU stage costs

Values are milliseconds summed over the reuse rounds within a frame. GPU scopes exclude some frame work and host synchronization, so these columns are not expected to sum to wall time. The build/preselection column uses the joint-candidate-search event for RankedPool and weighted neighbor preselection for Weighted. A zero for disk means that stage is absent.

| Selection | Rounds | Camera | Guidance | Build/preselection | Select | Forward/reverse shifts | Gather |
|---|---:|---|---:|---:|---:|---:|---:|
| Disk radius 8 | 1 | static | 0.000 | 0.000 | 0.876 | 10.104 | 3.013 |
| Disk radius 8 | 1 | moving | 0.000 | 0.000 | 0.878 | 10.098 | 3.018 |
| Disk radius 8 | 3 | static | 0.000 | 0.000 | 2.625 | 30.529 | 9.050 |
| Disk radius 8 | 3 | moving | 0.000 | 0.000 | 2.629 | 30.613 | 9.060 |
| RankedPool | 1 | static | 0.000 | 0.000 | 2.482 | 9.977 | 3.095 |
| RankedPool | 1 | moving | 0.970 | 92.256 | 2.493 | 10.011 | 3.078 |
| RankedPool | 3 | static | 0.000 | 0.000 | 7.461 | 30.131 | 9.134 |
| RankedPool | 3 | moving | 0.972 | 91.948 | 7.467 | 30.241 | 9.278 |
| Weighted | 1 | static | 0.000 | 69.252 | 0.817 | 9.908 | 3.022 |
| Weighted | 1 | moving | 0.568 | 69.652 | 0.818 | 9.947 | 3.070 |
| Weighted | 3 | static | 0.000 | 183.877 | 2.427 | 30.130 | 9.104 |
| Weighted | 3 | moving | 0.569 | 184.795 | 2.429 | 30.092 | 9.247 |

### Metric protocol and provenance

The original Reservoir-Splatting v2 physical-subpixel scorer is used without modifications. For raw linear RGB scalars I and reference R, epsilon = 0.01 * mean(R) = 0.008456253378533818: 

- MAPE = mean(abs(I - R) / (R + epsilon)).
- RMSE = sqrt(mean((I - R)^2)).
- relRMSE = sqrt(mean(((I - R) / (R + epsilon))^2)).

All 32 RankedPool/Weighted images are bit-identical to their previous captures with the same seeds. The saved reference, calibration, scorer, deployed shaders, and binaries are hash checked. No measurement/PT/transport shader changed for this control. All ten render processes exited successfully and were reaped. Raw HDR captures are finite and nonblank at native resolution.

Full per-seed metrics and standard errors, attempted/positive shift counts, wall-time samples, and GPU events are in report.json. Each case has its configuration, HDR captures, process log, and timings.json. manifest.json identifies the unchanged dense reference and scoring protocol. The reference finite-sample uncertainty was estimated in the earlier campaign (RMSE 0.01007, relRMSE 0.02147); it is not subtracted from these errors.

Evidence directory: `Falcor/build/lf-disk-comparison/20260928T004424Z/`.

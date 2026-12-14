# LF port acceptance — 2026-09-26

**Historical results:** the current version uses the user-requested [FP32 performance policy](FP32_PERFORMANCE.md), with expected recursive-glass precision failures. The all-pass results below do not establish strict transport acceptance of that version; tolerances and failure counters have not been relaxed.

The implemented interlaced and quilt Point/Gaussian modes pass the configured
correctness gates on Vulkan, using an RTX PRO 6000 Blackwell and driver 596.71.
Box/Extend, quilt Pixel2D, unequal anchors, repurposing disabled, joint/chained
reuse, and pure Reconnection glass behavior have additional coverage. These are
correctness results for the recorded scenes and settings, not performance claims
or a proof for every scene.

The working tree is based on `759aad033ff610fb0d82c74f7e0a508d0096d5f2`.
The older Reservoir-Splatting checkout, including its dirty and untracked files,
was used only as a read-only reference.

## Gates

| Gate | Result |
| --- | --- |
| Release PathTracer and FalcorTest build | Pass |
| CPU options, grouping, group-index tests | 3 pass |
| GPU camera, filters, native addressing, categorical estimator, reuse estimator, temporal domains | 6 pass |
| Generation, S/A/combined/joint/chained reuse, temporal motion, emission/environment/analytic light, glass, reset and support cases | 40 pass |
| Filter-matched conventional PT comparisons | 11 pass |
| Native raw HDR and resource checks | 4 pass |
| Existing non-LF PT/ReSTIR PT/AreaReSTIR captures | 6 pass, PNG MSE exactly zero |
| Deployed shader/binary provenance and process cleanup | Pass; no Mogwai/FalcorTest processes remain |

Across the 40 transport cases, validation executed 208,715 valid-domain identity
tests, 167,326 initial inverse tests, 3,070,421 reuse inverse tests, and 1,872
delta-connection rejection tests. All failure counters are zero. Identity uses
`1e-5 + 1e-3 * abs(expected)` and the Jacobian checks use `0.00101`; neither
tolerance was relaxed. Successful reused samples also undergo repeated-shift
checks. The twelve-frame recursive closed-glass regression passes with Hybrid.

## Independent-run convergence

Each comparison uses 16 image regions and separate physical RGB target channels.
Uncertainty combines the variance of independent run means from both the LF PT
reference and ReSTIR. Temporally correlated frames are never counted as independent
observations. References use eight samples per target per frame; ReSTIR uses one.
All comparisons use the same `maxZ < 5` gate.

| Representation / measurement / variant | Independent runs × frames | Maximum Z |
| --- | --- | ---: |
| Interlaced Point | 8 × 128 | 2.9804 |
| Interlaced Gaussian | 8 × 128 | 2.4884 |
| Quilt Point | 8 × 128 | 3.2598 |
| Quilt Gaussian | 8 × 128 | 2.1666 |
| Interlaced Point, three rounds, unequal anchors | 8 × 128 | 2.8624 |
| Interlaced Gaussian, joint, three rounds, unequal anchors | 32 × 512 | 2.0332 |
| Interlaced Gaussian, repurposing disabled | 8 × 128 | 2.5244 |
| Interlaced Box, Extend | 8 × 128 | 2.3688 |
| Quilt Gaussian, Pixel2D | 8 × 128 | 1.9242 |
| Interlaced Point, Reconnection, closed glass | 8 × 128 | 2.5017 |
| Interlaced Gaussian, Reconnection, closed glass | 8 × 128 | 3.1435 |

The eight-run, 128-frame joint/three-round/unequal-anchor pilot failed at
`maxZ=6.2047`. The renderer was unchanged for the larger, predetermined 32-run,
512-frame follow-up. Its substantial run variance is why this case now has the
larger minimum sample budget in the harness. The failed pilot log and comparison
record remain under `build/`; the passing longer experiment is under
`build/lf-validation/convergence-r32-f512/`.

## Native resolution

Point and Gaussian each render two frames with spatial and temporal reuse. Raw
HDR captures have their requested dimensions, finite nonnegative values, and
nonblank output. Fresh-path counts equal group counts. Reuse and temporal counters
are nonzero on the second frame.

| Representation | Resolution | Targets | Fresh paths/frame | Four reservoir banks |
| --- | --- | ---: | ---: | ---: |
| Interlaced | 1440 × 2560 | 11,059,200 | 4,061,247 | 4,246,732,800 bytes |
| Quilt | 4092 × 4092 | 16,744,464 | 16,744,464 | 6,429,874,176 bytes |

Each uses a 4,194,308-byte compact queue including its counter and 14,680,064 bytes
of reuse scratch, independent of native target count. These numbers exclude scene
resources and other linear target/index buffers. Command submission is also batched.

## Investigated failures and regression boundary

- Grazing glass exposed RT/compute arithmetic differences. LF now reconstructs
  calibrated rays, triangle positions, and connection geometry consistently, and
  evaluates sharp GGX lobes without subtractive cancellation.
- Full replay needed the light-sampling hemisphere flags reconstructed at every
  vertex. Punctual-light shifts needed discrete-measure Jacobians and distance
  falloff in the integrand.
- Native quilt reuse required bounded command submissions as well as bounded GPU
  scratch. Native checks were rerun successfully after this change.
- Pure Reconnection cannot connect across delta events. The first glass validator
  incorrectly demanded identity on that unsupported domain. The corrected test
  classifies support from stored flags before checking results, requires exact
  zero proposals there, and retains strict identity checks elsewhere. No copied
  radiance, outcome-dependent retry, or alternate transport mapper was introduced.

The existing `test_PathTracer.py`, `test_PathTracerReSTIRPT.py`, and
`test_PathTracerAreaReSTIR.py` ran their default and Arcade captures at frame 64.
The regression compares HEAD and working shader sets using the same host binary;
it is not a comparison against a separately rebuilt historical executable. All
six PNG comparisons meet the repository's established zero-MSE tolerance.
Deployed shaders were restored and verified after the comparison.

The final support-classification change modifies diagnostics and their counter
storage only. The affected Reconnection cases, Hybrid generation, joint reuse,
recursive glass, units, and all four native cases were rerun afterward. Earlier
unaffected cases retain their own recorded shader hashes; the consolidated audit
confirms that only the diagnostic shader differs from the final source set.

## Evidence and limits

`build/lf-validation/acceptance.json` consolidates results and links per-case
directories. Those directories retain settings, per-frame counters, raw EXRs,
process logs, and source/deployment SHA-256 manifests. GPU and CPU XML reports are
under `build/lf-*.xml`. Reproduction commands are in [CONFIGURATION.md](CONFIGURATION.md).

Validation used Vulkan. The workstation's existing D3D12 device-startup failure
prevented a D3D12 run. General 6-DoF temporal localization, thin-lens DoF, motion
blur, dynamic suffix refresh, specular motion correspondence, LF denoising, and
comparative performance campaigns remain outside this port's accepted scope.

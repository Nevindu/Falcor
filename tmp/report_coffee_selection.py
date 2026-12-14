"""Report the completed native Falcor 9 CoffeeMaker comparison."""
from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/'build/lf-coffee-selection/20260929T011239Z'
assert json.loads((out/'complete.json').read_text())['complete']
result=json.loads((out/'results.json').read_text())
rows=sorted(result['rows'],key=lambda r:(r['rounds'],['Disk16','PrunedRace','Envelope'].index(r['method'])))
keys=['mape_subpixel','rmse_subpixel','relrmse_subpixel']
rng=np.random.default_rng(735901)
indices=rng.integers(0,8,size=(10000,8))
comparisons=[]
for row in rows:
    baseline=next(r for r in rows if r['method']=='Disk16' and r['rounds']==row['rounds'])
    row['percentProductChangeVsDisk']={k:100*(row['timeErrorSquared'][k]/baseline['timeErrorSquared'][k]-1) for k in keys}
    if row['method']=='Disk16': continue
    comparison=dict(method=row['method'],rounds=row['rounds'],metrics={})
    for k in keys:
        a=np.array([s[k] for s in row['perSeed']]); b=np.array([s[k] for s in baseline['perSeed']])
        ratio=row['fullFrameMs']*a[indices].mean(axis=1)**2/(baseline['fullFrameMs']*b[indices].mean(axis=1)**2)
        comparison['metrics'][k]=dict(productRatio=row['timeErrorSquared'][k]/baseline['timeErrorSquared'][k],
            pairedSeedBootstrap95CI=list(np.quantile(ratio,[.025,.975])),
            limitation='Timing and shared-reference uncertainty excluded; 8 seed pairs, 10000 bootstrap resamples.')
    comparisons.append(comparison)
result['rows']=rows
result['diskComparisons']=comparisons
(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
m=result['manifest']
text='''# CoffeeMaker: Falcor 9 static Hybrid selection comparison

All results below were newly rendered with Falcor 9 on D3D12, NVIDIA RTX PRO
6000 Blackwell Workstation Edition. The Reservoir-Splatting checkout supplied
read-only CoffeeMaker assets, the Go presentation preset, profile derivation and
the original physical-subpixel metric implementation. Its renderer and results
were not used. Scene/source/deployed hashes and Git state are saved alongside.

## Matched configuration

- Native 1440x2560 DirectInterlaced (11,059,200 physical RGB subpixel targets).
- Static source camera with the harness's 35-degree vertical Go FOV; 66 reversed
  views over a 53-degree cone. Convergence at the target, distance 0.806078027657189;
  per-view spacing 0.012366020899872604. Gaussian LF filter, LegacyClamp.
- Six equal surface/diffuse/specular/transmission bounce limits, RR OFF,
  emissive-geometry lighting (zero analytic lights), Power light sampling.
- Falcor 9 Hybrid shift: roughness threshold 0.25, near-field threshold 0.01;
  remaining mapping settings use Falcor defaults. These are Falcor's transport
  kernels, not the older renderer's mapper. Effective properties are recorded.
- Repurposing OFF, temporal OFF, one fresh path per subpixel, six neighbors per
  round, Direct scheduling. One and three rounds; fresh paths traced once/frame.
- PrunedRace / Envelope use EPI Stencil + Weighted, a 3x3 gather, spatial sigma
  3 and angular sigma 0.5. Envelope uses 35 slots with deletion, fixed proposals
  OFF. Disk control uses radius 16 physical panel pixels without view filtering.

## New measurements

Errors are means over eight independent, unaccumulated, single-frame seed
captures against a new 4,096-spp conventional Falcor 9 LF PT reference. PT uses
the same camera, filter and fresh-transport settings, with no reservoir reuse.
Double accumulation is explicitly reset after warmup. Metrics are on raw linear
RGB physical subpixels; no tone mapping, luminance mixing, masking or denoising.
MAPE and relRMSE are ratios, not percentages. Lower is better in every column.

Timing is the synchronized full-frame `renderFrame + device.wait` mean of three
frames after six warmups. GPU stage profiling is enabled; diagnostic atomics,
HDR captures and statistics readbacks are excluded from timed frames. These are
short iteration timings, not a broad hardware benchmark.

| Method | Rounds | MAPE | RMSE | relRMSE | Full frame ms | t RMSE^2 | t relRMSE^2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''
for r in rows:
    q=r['metrics']; p=r['timeErrorSquared']
    text+=f"| {r['method']} | {r['rounds']} | {q['mape_subpixel']['mean']:.6f} | {q['rmse_subpixel']['mean']:.6f} | {q['relrmse_subpixel']['mean']:.6f} | {r['fullFrameMs']:.3f} | {p['rmse_subpixel']:.4f} | {p['relrmse_subpixel']:.4f} |\n"
text+='''
Products use milliseconds times the square of the unrounded mean error, matching
the previous Cornell comparison. This differs from time times mean squared
error; that alternative is also recorded in results.json. These products are
summaries, not a measured equal-time accumulation contest.

Change in products relative to disk at the same round count (negative is better):

| Method | Rounds | t RMSE^2 change | t relRMSE^2 change |
| --- | ---: | ---: | ---: |
'''
for r in rows:
    if r['method']=='Disk16': continue
    d=r['percentProductChangeVsDisk']
    text+=f"| {r['method']} | {r['rounds']} | {d['rmse_subpixel']:+.2f}% | {d['relrmse_subpixel']:+.2f}% |\n"
text+='\n## Error uncertainty\n\nStandard errors across the eight frame scores:\n\n| Method | Rounds | MAPE SE | RMSE SE | relRMSE SE |\n| --- | ---: | ---: | ---: | ---: |\n'
for r in rows:
    text+=f"| {r['method']} | {r['rounds']} | "+' | '.join(f"{r['metrics'][k]['standardError']:.6f}" for k in keys)+' |\n'
noise=m['referenceNoiseEstimate']
text+=f'''
The saved 2048/4096-spp nested-reference difference estimates full-reference
noise at RMSE {noise['rmse_subpixel']:.6f}, relRMSE {noise['relrmse_subpixel']:.6f}.
It is not subtracted. Each row also has half-reference sensitivity measurements.
Seed standard errors and the optional paired-bootstrap product-ratio intervals
in results.json exclude shared-reference and timing uncertainty. A small number
of seeds or finite reference cannot establish renderer unbiasedness.

Scorer: interlaced-physical-subpixel-v2, epsilon
`max(0.01 * mean(reference), 1e-20)` = {m['metricProtocol']['mape_floor']:.12g}.
RMSE = sqrt(mean((I-R)^2)); MAPE = mean(abs(I-R)/(R+epsilon));
relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2)).

## Selected GPU stage means

| Method | Rounds | Fresh tracing ms | Selection ms | Forward/reverse shifts ms | Gather ms |
| --- | ---: | ---: | ---: | ---: | ---: |
'''
def stage(r,name):
    matches=[v for k,v in r['gpuEvents'].items() if k.endswith('/'+name+'/gpu_time')]
    assert len(matches)<=1
    return matches[0] if matches else 0.
for r in rows:
    selection=stage(r,'LF weighted neighbor preselection')+stage(r,'LF neighbor selection')
    text+=f"| {r['method']} | {r['rounds']} | {stage(r,'tracePass'):.3f} | {selection:.3f} | {stage(r,'LF path shifts'):.3f} | {stage(r,'LF reservoir gather'):.3f} |\n"
text+='''
GPU stages are within full-frame time and omit other frame work/host overhead.
The static guidance cache is warm for the reported timings.

## Checks and scope

Camera, FOV, shift mode, bounce limits, RR, reuse mode and native dimensions were
checked from recorded effective/configured state. All 48 raw candidate frames
and the PT reference are finite, nonnegative and nonblank. Fresh-path counts are
11,059,200; repurposing and temporal counters are zero. Envelope diagnostic
captures have zero bound violations. Every renderer process exited and was
reaped; source/deployed hashes stayed unchanged. The older checkout inputs
were unchanged. This run did not repeat full shader/transport acceptance tests;
previously noted FP32 transport limitations are not resolved by these metrics.

`results.json` retains per-seed errors, standard errors, products, comparisons,
half-reference sensitivity and all GPU timings. `timing-summary.json` retains
the raw wall samples. `manifest.json`, `provenance.json`, scene statistics and
per-case effective-properties.json preserve setup and source provenance. Raw
HDRs are in each case folder; PT/ contains 1, 2048 and 4096-spp captures.
The common-exposure preview is illustrative only and is not a metric input.
'''
(out/'README.md').write_text(text)
print(text)

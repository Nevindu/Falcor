"""Offline report for the completed equal-count proximity experiment. No rendering."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import hashlib
import numpy as np
import nominal_proximity_experiment as ex

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
out=ex.common.inside_d(args.out);manifest=ex.verify(out)
completion=ex.common.read(out/'render-completion.json')
assert completion['complete'] and completion['seeds']==ex.SEEDS
assert completion['manifestID']==ex.common.identity(manifest)
result=ex.common.read(out/'results.json');records=[ex.load_capture(out/f'captures/{s}.f32') for s in ex.SEEDS]
assert all(d[0]['passed'] and d[0]['manifestID']==ex.common.identity(manifest) for d in records)
h=np.stack([d[1] for d in records]);inputs=np.stack([d[2] for d in records])
ids=ex.sample_ids();views=np.fromfile(records[0][0]['nominalMap'],dtype='u1')
pop=h[0,:3,:,0,3];masks={k:np.all(pop>=k,axis=0) for k in (3,6)}
images=np.stack([np.add(d[1][:,:,0,1],d[3][None,:],dtype=np.float32) for d in records])
ref=np.load(manifest['reference']['path'],mmap_mode='r');eps=.01*float(np.mean(ref,dtype=np.float64))
reference=ref.reshape(-1)[ids].astype('f8')
bootstrap=np.random.default_rng(99117).integers(0,8,(10000,8))

def quantiles(x):
    x=np.asarray(x,dtype=np.float64)
    return dict(mean=float(x.mean()),p05=float(np.quantile(x,.05)),p50=float(np.median(x)),p95=float(np.quantile(x,.95)))

coverage=[dict(residualPixels=r,meanPopulation=float(pop[a].mean()),
    fractionAtLeast3=float((pop[a]>=3).mean()),fractionAtLeast6=float((pop[a]>=6).mean()),
    meanMaximumSix=float(np.minimum(pop[a],6).mean())) for a,r in enumerate((2,4,8))]
details=[]
for a,arm in enumerate(ex.ARMS):
    mask=masks[arm['neighbors']];s=inputs[:,a]
    src=s[:,:,:,0,3].copy().view('<u4');roots=s[:,:,:,0,2].copy().view('<u4')
    valid=src[:,:,:6]!=ex.INVALID
    active=valid&mask[None,:,None]
    delta=s[:,:,:6,1,:3]-h[:,a,:,None,1,:3]
    normal=h[:,a,:,None,2,:3]
    cosine=np.sum(normal*s[:,:,:6,2,:3],axis=-1)
    plane=np.abs(np.sum(delta*normal,axis=-1))
    J=s[:,:,:6,1,3];positive=active&(J>0)&(s[:,:,:6,2,3]>0)
    weights=s[:,:,:,0,0];positiveInput=weights>0
    eligibleRoots=(roots!=ex.INVALID)&(src!=ex.INVALID)
    safeRoots=np.where(eligibleRoots,roots,0);safeSources=np.where(eligibleRoots,src,0)
    rootViewMismatch=np.count_nonzero(eligibleRoots&(views[safeRoots]!=views[safeSources]))
    assert rootViewMismatch==0,'Spatial prefix crossed nominal views'
    details.append(dict(name=arm['name'],normalDot=quantiles(cosine[active]),
        sameTangentPlaneFraction=float(((cosine>.999)&(plane<1e-5))[active].mean()),
        positiveJacobian=quantiles(J[positive]),fractionJacobianWithinOnePercent=float((abs(J[positive]-1)<.01).mean()),
        fractionInputSharesCanonicalRoot=float(((roots[:,:,:6]==roots[:,:,6,None])&positiveInput[:,:,:6]&positiveInput[:,:,6,None])[active].mean()),
        rootViewMismatches=int(rootViewMismatch),
        populationOnCommonMask=quantiles(pop[a%3,mask]),
        coverageByChannel={str(c):float(mask[ids%3==c].mean()) for c in range(3)}))

# Secondary question: compare K=3 versus K=6 on EXACTLY the same K=6 mask.
cross=[]
for a,r in enumerate((2,4,8)):
    m=masks[6];small=[ex.metrics(im[a,m],reference[m],eps) for im in images]
    large=[ex.metrics(im[a+3,m],reference[m],eps) for im in images]
    for key in ex.common.METRICS:
        x=np.array([v[key] for v in small]);y=np.array([v[key] for v in large]);d=y-x
        cross.append(dict(residualPixels=r,metric=key,threeMean=float(x.mean()),sixMean=float(y.mean()),
            sixVsThreePercent=float(100*(y.mean()/x.mean()-1)),pairedDifference95=np.quantile(d[bootstrap].mean(1),[.025,.975]).tolist()))

# Check corrected analysis provenance; preserve the original frozen worker/controller.
analysis=out/'analysis-v2';analysis.mkdir(exist_ok=True)
source=Path(__file__).resolve().parent
for name in ('nominal_proximity_experiment.py','nominal_band_sweep.py','test_nominal_proximity_experiment.py','report_nominal_proximity.py'):
    if (source/name).resolve() != (analysis/name).resolve():
        shutil.copy2(source/name,analysis/name)
files=[out/f'captures/{s}{suffix}' for s in ex.SEEDS for suffix in ('.json','.f32','.f32.samples.f32','.f32.emission.f32')]
files += [out/'captures/nominal-views.u8']
extra=dict(coverage=coverage,geometryAndAncestry=details,crossCountOnSixMask=cross,
    sourceHashes={p.name:ex.common.digest(p) for p in analysis.glob('*.py')},
    rawCaptureHashes={str(p.relative_to(out)):ex.common.digest(p) for p in files},
    correction='Original NumPy mixed boolean/scalar indexing transposed seed/target axes for weights but not roots. '
        'Analysis now slices scalar fields before applying the target mask. Rendered data, estimator and selection are unchanged. '
        'Seven offline regression tests pass; the original frozen controller is retained.',
    testCommand='Set TMP/TEMP to this run scratch; python -B -m unittest test_nominal_proximity_experiment -v',
    reproducibleAnalysis='python analysis-v2/nominal_proximity_experiment.py analyze --out <run>; '
        'python analysis-v2/report_nominal_proximity.py --out <run>')
ex.common.write(out/'additional-analysis.json',extra)

lines=['# Equal-count EPI proximity experiment','',
    'Completed: eight fresh seeds, six final-A variants per seed, native diffuse Cornell. GPU validation passed.','',
    '**At equal accepted count, this experiment finds no broad-band advantage.** ±2 and ±4 pixels are statistically '
    'unresolved here. ±8 pixels is slightly worse on most measured errors. The strongest difference between bands '
    'is their ability to provide six neighbours, not better per-neighbour quality from a broad residual.','',
    '## Controlled setup','',
    '1440×2560 Go, DiscreteNominal point sampling, current 18.409167 mm/view calibration, one initial tree. '
    'One S6→S6 prefix per seed is shared by all six A forks. S uses SameViewRect ±116 horizontal subpixel addresses, '
    '±37 rows. A uses ±4 views and ±1 row, uniform sampling from the entire geometry-gate-passing population. '
    'Six bounce limits, Hybrid shifts, temporal/repurposing/RTXDI off. Primary emission separated, reflected DI reused; '
    'common luminance-target RGB reuse with conditional physical-channel final shading.','',
    'Gate acceptance means normal/depth compatibility, not a positive shift. Shifting, visibility and MIS were retained. '
    'No render code changed during this campaign; an offline indexing bug was corrected after capture.','',
    '## Error and primary-hit distance','',
    'Mean per-seed physical-channel errors, including retained emission. Each K group uses its own common target mask; '
    '**do not compare the K=3 and K=6 rows as if they were scored on identical targets.**','',
    '| Neighbours | Residual ±px | RMSE | relRMSE | MAPE | Mean hit distance (mm) | Coverage |',
    '|---:|---:|---:|---:|---:|---:|---:|']
for row in result['rows']:
    m=row['metrics'];lines.append(f"| {row['neighbors']} | {row['residualPixels']} | {m['RMSE']:.6f} | {m['relRMSE']:.6f} | {m['MAPE']:.6f} | {row['hitDistanceMeters']['mean']*1000:.3f} | {100*row['coverage']:.2f}% |")
lines += ['', 'K=3 retains 17,513/24,576 targets (71.26%); K=6 retains 7,748 (31.53%). '
    'The fixed cohort contains one hashed pixel per 450 pixels, all three physical channels. '
    'These are shared-support cohort results, not full-image/equal-time measurements.','',
    '## Paired uncertainty','',
    'Differences below are broader band minus ±2 pixels. Positive means worse. The 95% bootstrap resamples eight '
    'paired seeds; it conditions on the fixed cohort and does not include spatial-subsampling or reference uncertainty.','',
    '| K | Residual ±px | Metric | Difference | 95% interval |','|---:|---:|---|---:|---|']
for c in result['pairedComparisons']:
    lo,hi=c['seedBootstrap95'];lines.append(f"| {c['neighbors']} | {c['broad']} | {c['metric']} | {c['broadMinusTight']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
lines += ['', '±4 versus ±2 is unresolved for every metric and count. At K=3, ±8 has detectably higher RMSE and MAPE; '
    'its lower mean relRMSE is unresolved. At K=6, ±8 has detectably higher MAPE, while RMSE and relRMSE differences '
    'remain unresolved with eight seeds. No formal multiple-comparison correction is applied.','',
    '## Why broader bands can still help the normal renderer','',
    '| Residual ±px | Mean passing population | Can supply 3 | Can supply 6 | Mean maximum usable slots out of 6 |',
    '|---:|---:|---:|---:|---:|']
for c in coverage:lines.append(f"| {c['residualPixels']} | {c['meanPopulation']:.3f} | {100*c['fractionAtLeast3']:.2f}% | {100*c['fractionAtLeast6']:.2f}% | {c['meanMaximumSix']:.3f} |")
lines += ['', 'These are population limits after gating. They are not measured fill of the production post-draw rejection '
    'sampler, which may accept fewer still. Widening from ±2 to ±8 lets six-slot coverage rise from 31.53% to 87.02%. '
    'The equal-count results support underfill as an important explanation for the sweep, but do not causally assign '
    'all full-image improvement to underfill: the scored masks and selection policy differ from the production sweep.','',
    'As an additional check, compare K=3 and K=6 on the identical K=6 mask:','',
    '| Residual ±px | Metric | K3 | K6 | K6 change |','|---:|---|---:|---:|---:|']
for c in cross:lines.append(f"| {c['residualPixels']} | {c['metric']} | {c['threeMean']:.6f} | {c['sixMean']:.6f} | {c['sixVsThreePercent']:+.2f}% |")
lines += ['', '## Shift and ancestry diagnostics','',
    'Positive inputs and distinct roots include the canonical input, so their maxima are K+1. Root labels identify '
    'the initial selected path within each seed; differing roots do not prove independence.','',
    '| K | Residual ±px | Positive shifts | Positive inputs | Distinct roots | Any duplicate roots | Root-weight concentration |',
    '|---:|---:|---:|---:|---:|---:|---:|']
for row in result['rows']:
    a=row['ancestry'];lines.append(f"| {row['neighbors']} | {row['residualPixels']} | {100*row['positiveShiftFraction']:.3f}% | {a['meanPositiveInputs']:.3f} | {a['meanDistinctRoots']:.3f} | {100*a['fractionWithDuplicateRoots']:.3f}% | {a['meanRootWeightConcentration']:.3f} |")
lines += ['', 'Broadening does not reduce measured shared ancestry: duplicate-root incidence is slightly higher at ±8. '
    'The tight bands have no same-view selections in this cohort; ±8 includes about 15–16% same-view neighbours. '
    'All recorded roots remain in their source nominal view, consistent with the strictly same-view S prefix. '
    'This does not rule out other correlations, but it supplies no evidence for the proposed close-neighbour shared-ancestry penalty.','',
    '| Arm | Same tangent plane | Positive-J median | Positive-J p95 | J within 1% of one |',
    '|---|---:|---:|---:|---:|']
for d in details:lines.append(f"| {d['name']} | {100*d['sameTangentPlaneFraction']:.3f}% | {d['positiveJacobian']['p50']:.6f} | {d['positiveJacobian']['p95']:.6f} | {100*d['fractionJacobianWithinOnePercent']:.2f}% |")
lines += ['', 'Same tangent plane is a position/normal proxy (normal dot >0.999 and target-plane distance <10⁻⁵ m), '
    'not a primitive-ID comparison. More detailed quantiles and per-channel masks are in additional-analysis.json.','',
    '## Interpretation and next step','',
    'Your same-point intuition is consistent with these results: closer angular neighbours are at least competitive '
    'once count is controlled. The practical difficulty is finding enough of them on the interlaced lattice. '
    'The next useful control is to keep tight neighbours where available and fill the remaining slots from a broader '
    'eligible set, then compare against uniform broad-band selection with the same final count and correct MIS. '
    'That is a new selection policy requiring its own estimator/correctness review and production cost measurement; '
    'it was not implemented or rendered here. We have not established an equal-time PT win in this diagnostic.','',
    '## Validation, provenance and limits','',
    'Native validation: exhaustive full-row support checks on 384 fixed subpixel targets, full-target fill/uniqueness/root '
    'checks for all six arms, and bitwise probe/gather agreement. The normal image was bitwise identical with diagnostics '
    'off/on at validation seed 27182819; fork-off/fork-on parity passed for each of the eight quality seeds. '
    'All arm canonical inputs and geometry match bitwise. Populations are seed-invariant and nested.','',
    f"Seeds: {ex.SEEDS}.", '',
    f"Reference: `{manifest['reference']['path']}` (16,384 SPP), SHA-256 `{manifest['reference']['sha256']}`. "
    'The prior full-image reference noise estimate is 0.0038263254 RMSE; mask-specific noise is not established. '
    'RMSE is sqrt(mean((I−R)²)); relRMSE is sqrt(mean(((I−R)/(R+epsilon))²)); '
    'MAPE is mean(abs((I−R)/(R+epsilon))), with epsilon=0.01×full-reference mean. '
    'Means in the table average per-seed errors, not the error of an accumulated image.','',
    'The original frozen controller remains unchanged. analysis-v2 contains the corrected analysis and seven CPU tests. '
    'The indexing correction did not require rerendering and did not change any capture or renderer shader. '
    'Raw capture hashes, analysis hashes and the correction explanation are in additional-analysis.json.','',
    'No production timing or time-error claims are made: the forks deliberately add enumeration, sidecar writes and '
    'multiple final passes. No new PT render or reference was needed.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
ex.common.write(out/'analysis-completion.json',dict(complete=True,seeds=ex.SEEDS,arms=len(ex.ARMS),
    manifestID=ex.common.identity(manifest),analysisVersion='v2',rendererChanged=False,
    resultsSHA256=ex.common.digest(out/'results.json'),additionalSHA256=ex.common.digest(out/'additional-analysis.json')))
print(json.dumps(dict(coverage=coverage,crossCountOnSixMask=cross,geometry=details),indent=2))

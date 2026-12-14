"""Summarize the completed stratified-primary experiment; no rendering."""
import json
from pathlib import Path
import numpy as np
from single_view_equal_time import read,write,sha
import benchmark_lf_primary_stratified as q

O=q.O
m=read(O/'manifest.json')
assert m['status']=='complete' and m['componentStatus']=='complete'
d=read(O/'results.json');c=read(O/'components/results.json')
res=d['results'];methods=c['methods']
x,z=res['lhs'],res['iid']
v,w=methods['lhs']['regions']['all']['variance'],methods['iid']['regions']['all']['variance']
findings=dict(frameChangePercent=100*(x['frameMs']/z['frameMs']-1),
    errorChangePercent={k:100*(x['means'][k]/z['means'][k]-1) for k in q.b.METRICS},
    timeErrorChangePercent={k:100*(x['timeError'][k]/z['timeError'][k]-1) for k in q.b.METRICS},
    varianceRatios={k:v[k]/w[k] for k in ['primary','remaining','full']},
    covariance=dict(iid=w['covariance'],lhs=v['covariance']),
    regionalMseRatios={k:methods['lhs']['regions'][k]['MSE']['full']/methods['iid']['regions'][k]['MSE']['full'] for k in methods['lhs']['regions']},
    maxTimingProcessRangeFraction=max((max(a['processMedians'])-min(a['processMedians']))/a['frameMs'] for a in res.values()),
    referenceNoiseFraction=d['referenceNoiseFraction'],maxComponentReferenceNoiseFraction=c['maxReferenceNoiseFraction'],
    comparisons=d['comparisons'])
gaps={}
for family in q.FAMILIES:
    pt=d['matching']['matches']['lhs/'+family]['ptName']
    a=methods['lhs']['regions']['all']['MSE'];b=methods[pt]['regions']['all']['MSE']
    delta={k:a[k]-b[k] for k in ['primary','remaining','twiceErrorCross','full']}
    gaps[pt]=dict(deltaMSE=delta,primaryFractionOfExcessMSE=delta['primary']/delta['full'],
        remainingTimeMseRatio=res['lhs']['frameMs']*a['remaining']/(res[pt]['frameMs']*b['remaining']))
findings['remainingGap']=gaps
for arm in ['iid','lhs']:
    for row in read(O/'quality'/arm/'samples.json'):
        s=row['statistics']
        assert s['freshPaths']==4*3*1440*2560
        assert not s['pointPrimaryHitCacheEnabled']
for rel,h in m['runtimeHashes'].items():assert sha(q.b.BASE/'runtime'/rel)==h,rel
for rel,h in m['sourceRuntimeHashes'].items():assert sha(Path(m['sourceRuntime'])/rel)==h,rel
for p,h in m['inputs'].items():assert sha(Path(p))==h,p
write(O/'findings.json',findings)

def pct(x):return f'{x:+.2f}%'
lines=['Gaussian primary stratification — native Cornell, 14 October 2026','',
    m['settings'],'',
    'The opt-in lightFieldOptions.primarySampling="GaussianLHS4" stratifies the initial primary filter coordinates. The default remains "Independent". EPI weights remain uniform; Gaussian is the measurement filter.', '',
    f"Compared with independent EPI, LHS4 changes frame time by {pct(findings['frameChangePercent'])}, RMSE by {pct(findings['errorChangePercent']['RMSE'])}, relRMSE by {pct(findings['errorChangePercent']['relRMSE'])}, and MAPE by {pct(findings['errorChangePercent']['MAPE'])}.", '',
    '| Method | Frame ms | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |',
    '|---|---:|---:|---:|---:|---:|---:|---:|']
for name,a in res.items():
    e,t=a['means'],a['timeError']
    lines.append(f"| {name} | {a['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
lines+=['','iid/lhs denote EPI with independent/stratified primary sampling. pt-iid and pt-lhs are PT with the corresponding sampler. All PT counts are rerendered and retimed.', '',
    '| EPI arm / PT sampler | Matched PT | Stable boundary in both timing blocks | MSE ratio | 95% paired-seed interval | RMSE time-error ratio |',
    '|---|---|---|---:|---|---:|']
for name,a in d['matching']['matches'].items():
    metric=d['comparisons'][name]['RMSE']
    lo,hi=metric['pairedSeed95']
    lines.append(f"| {name} | {a['ptName']} | {a['boundaryStable']} | {metric['squaredErrorRatio']:.4f} | [{lo:.4f}, {hi:.4f}] | {metric['timeErrorRatio']:.4f} |")
lines+=['',
    'Ratios below one favor EPI. Adjacent PT counts are retained in the main table and results.json. Confidence intervals include seed uncertainty only, not timing or reference uncertainty.', '',
    'Stratified EPI still loses full-image RMSE to both matched PT samplers on all eight seeds, while winning relRMSE and MAPE on all eight. Its RMSE time-error improves 36.75% over independent EPI; relRMSE and MAPE time-errors worsen 2.36% and 1.12% respectively. This is a substantial absolute-error improvement, not an equal-time RMSE win.', '',
    m['timing'],'',m['metrics'],'',m['seedPolicy'],'',
    'Component measurements','',
    '| Method | Primary RMSE | Remaining RMSE | Primary variance | Remaining variance | Covariance | Full variance |',
    '|---|---:|---:|---:|---:|---:|---:|']
for name,a in methods.items():
    e=a['means'];v=a['regions']['all']['variance']
    lines.append(f"| {name} | {e['primary']['RMSE']:.6f} | {e['remaining']['RMSE']:.6f} | {v['primary']:.8f} | {v['remaining']:.8f} | {v['covariance']:.8f} | {v['full']:.8f} |")
lines+=['',c['covariance'],'',
    'Primary is camera-visible emission/background. Remaining contains reflected direct and indirect illumination, plus resolve rounding residual. Component relative metrics use the full-reference denominator. MSE and variance/covariance closures are verified.', '',
    'LHS4 / independent variance ratios: '+json.dumps(findings['varianceRatios'])+'.', '',
    'The improvement is a reduction in retained-emission variance, with reflected-light variance nearly unchanged and small positive covariance. Against matched stratified PT21, primary emission accounts for essentially all the remaining full-image MSE gap. Remaining-lighting time-MSE is approximately tied. Exact decompositions: '+json.dumps(gaps)+'.', '',
    'Regional full-MSE ratios: '+json.dumps(findings['regionalMseRatios'])+'. The filter-change mask is the unchanged subset where Gaussian and Point references differ by more than one radiance unit; it is not a complete emitter mask.', '',
    'Sampler and validation','',
    'Each complete group of four samples visits four equal-probability intervals in each untruncated normal coordinate. Random affine permutations modulo four are independently keyed by target, frame and group for each coordinate. Falcor erfinv maps these uniforms to normal variates; the existing calibration then produces the correlated 3D measurement filter.', '',
    'A first proposal outside the existing radius-three sphere falls back to unconditional independent truncated-Gaussian sampling. Retrying within its assigned stratum would bias the distribution because sphere acceptance differs by stratum. Marginally, accepted first proposals and fallback samples both have the desired truncated distribution. Rejection (about 2.93%) weakens stratification. Incomplete groups use independent sampling; PT receives the same optimization for every complete group of four.', '',
    'The filter PDF, support, covariance, radiance estimator, emission-separation policy and transport RNG stream are unchanged. Primary coordinates change, so reflected paths and the first-primary EPI guide can change too. This is not an emission-only experiment holding reflected transport fixed.', '',
    'Three focused CPU/GPU tests passed: option validation; existing filter normalization; per-index LHS4 marginal moments, pre-rejection quartile coverage, support/rejection rate and exact independent-tail RNG behavior. LHS4 transport identity/inverse checks passed on approximately 1.88 million inverse tests per validation capture. All quality methods repeat their first seed bitwise. Independent native EPI and PT images reproduce historical images bitwise.', '',
    'Full-image replays with component instrumentation are bitwise identical. Historical independent component captures are reused only after fresh full-image parity. All component instrumentation was excluded from timing and restored. Frozen runtime, original runtime, scene, calibration and implementation input hashes pass.', '',
    'Full-image reference-noise fractions: '+json.dumps(d['referenceNoiseFraction'])+'. Maximum component reference-noise fraction: '+str(c['maxReferenceNoiseFraction'])+'. Reference noise is estimated, not subtracted; eight seeds do not establish unbiasedness.', '',
    f"Maximum timing-process range/median: {100*findings['maxTimingProcessRangeFraction']:.2f}%.", '',
    'Reproduction: tests/light_field/benchmark_lf_primary_stratified.py prepare|validate|run|components; finalize_lf_primary_stratified.py reduces and verifies completed artifacts. Raw timing, images, effective properties, source snapshots and hashes are retained here. No denoising, luminance conversion, repurposing, temporal reuse or accumulated-time comparison.']
lines+=['','The next targeted experiment should increase primary-emission visibility samples without tracing additional full paths, retaining four RIS trees and independently accounting for the extra ray cost. Apply any primary-sampling improvement to the PT control as appropriate, retime, and score full illumination. No separate visibility budget was implemented in this experiment.']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
m.update(finalizerSHA256=sha(Path(__file__)),sourceRuntimeUnchanged=True,finalAuditPassed=True)
write(O/'manifest.json',m)
import shutil
shutil.copy2(Path(__file__),O/Path(__file__).name)
print(json.dumps({k:v for k,v in findings.items() if k!='comparisons'},indent=2))

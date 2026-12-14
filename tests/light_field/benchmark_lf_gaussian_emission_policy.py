"""Native Gaussian EPI primary-emission ON/OFF, with fresh matched PT timings.

Uses the same frozen runtime, filter, seeds and reference as the preceding
Gaussian campaign. Component exports run separately, after all timed work.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import benchmark_lf_current_equal_time as b

P = b.R / 'build/lf-gaussian-two-round-equal-time/20261014'
O = b.R / 'build/lf-gaussian-emission-policy/20261014'
b.O = O
BASE_ANALYZE = b.analyze


def prepare():
    O.mkdir(parents=True, exist_ok=True)
    if (O/'manifest.json').exists():
        m=b.read(O/'manifest.json')
        assert m['controllerSHA256']==b.sha(Path(__file__))
        assert m['baseControllerSHA256']==b.sha(Path(b.__file__))
        return
    parent=b.read(P/'manifest.json')
    assert parent['status']=='complete'
    assert shutil.disk_usage(O).free>8*2**30
    for rel,h in parent['runtimeHashes'].items():
        assert b.sha(b.BASE/'runtime'/rel)==h,rel
    old=b.read(P/'configs.json')
    configs={'on':copy.deepcopy(old['epi']),'off':copy.deepcopy(old['epi']),'pt':old['pt']}
    configs['off']['options']['lightFieldOptions']['separatePrimaryEmission']=False
    assert configs['on']['options']['reSTIRPathTracingOptions']['sampleDI']
    b.write(O/'configs.json',configs)
    for source in [P/'worker.py',Path(__file__),Path(b.__file__)]:
        shutil.copy2(source,O/source.name)
    b.write(O/'manifest.json',dict(status='prepared',parent=str(P),
        parentManifestSHA256=b.sha(P/'manifest.json'),runtime=parent['runtime'],
        runtimeHashes=parent['runtimeHashes'],inputs=parent['inputs'],
        reference=parent['reference'],referenceSHA256=parent['referenceSHA256'],
        referenceMetadata=parent['referenceMetadata'],arms=['on','off'],ptPilotSPP=22,
        seeds=b.SEEDS,heldOut=False,
        seedPolicy='Same eight fixed seeds as prior Gaussian benchmark; one-factor ON/OFF comparison, no tuning.',
        settings='Native Cornell 1440x2560; 4 RIS trees; 2 rounds; 6 uniform EPI neighbours; 8 bins/3 rows; calibrated 3D Gaussian/LegacyClamp; Hybrid; repurposing/temporal OFF; DI reused. Only primary-emission separation changes between EPI arms.',
        timing=parent['timing'],metrics=parent['metrics'],
        controllerSHA256=b.sha(Path(__file__)),baseControllerSHA256=b.sha(Path(b.__file__)),
        workerSHA256=b.sha(O/'worker.py'),
        componentPlan='Separate untimed diagnostic runtime. ON exports retained primary; OFF exports primary weighted contributions before final channel-target resampling. PT exports primary radiance. Verify full images unchanged; keep covariance and floating-point remainder.'))


def validate():
    if (O/'validation.json').exists():
        assert b.read(O/'validation.json')['passed']
        return
    checks=[]
    old=P/'quality/epi'
    c=b.cfg('on',seeds=[b.SEEDS[0]])
    f=b.launch('validation/on-replay',c)
    a=b.rgb(f/b.read(f/'samples.json')[0]['image'])
    z=b.rgb(old/b.read(old/'samples.json')[0]['image'])
    assert np.array_equal(a.view('u4'),z.view('u4'))
    checks.append(dict(case='native-ON-historical-replay',bitwiseEqual=True))
    for arm in ['on','off']:
        c=b.cfg(arm,seeds=[100000,204729,100000])
        c['dimensions']=[144,256]
        c['options']['lightFieldOptions']['validateTransport']=True
        f=b.launch('validation/transport-'+arm,c)
        rows=b.read(f/'samples.json')
        for row in rows:
            s=row['statistics']
            for k in ['identityFailures','inverseFailures','repeatedIdentityFailures',
                      'reuseInverseFailures','reuseIdentityFailures','rejectedDeltaConnectionFailures']:
                assert s[k]==0,(arm,k,s[k])
            assert s['reuseInverseTests']>0
            assert not s['pointPrimaryHitCacheEnabled']
        ims=[b.rgb(f/r['image']) for r in rows]
        assert np.array_equal(ims[0].view('u4'),ims[-1].view('u4'))
        assert not np.array_equal(ims[0],ims[1])
        checks.append(dict(case='Gaussian-'+arm+'-transport',passed=True,
                           inverseTests=[r['statistics']['reuseInverseTests'] for r in rows]))
    b.write(O/'validation.json',dict(passed=True,checks=checks))


def analyze():
    BASE_ANALYZE()
    m=b.read(O/'manifest.json'); data=b.read(O/'results.json'); res=data['results']
    idx=np.random.default_rng(20261014).integers(0,8,(20000,8))
    def compare(a,z):
        out={}
        for k in b.METRICS:
            av=np.array([v[k]**2 for v in res[a]['errors']]); zv=np.array([v[k]**2 for v in res[z]['errors']])
            out[k]=dict(squaredErrorRatio=float(av.mean()/zv.mean()),
                pairedSeed95=np.quantile(av[idx].mean(1)/zv[idx].mean(1),[.025,.975]).tolist(),
                timeErrorRatio=res[a]['timeError'][k]/res[z]['timeError'][k],
                lowerErrorSeeds=int((av<zv).sum()))
        return out
    data['offVsOn']=compare('off','on')
    data['adjacentComparisons']={a:compare(a,'pt'+str(x['ptSpp']+1)) for a,x in data['matching'].items()}
    data['referenceNoiseFraction']={k:m['referenceMetadata']['noise'][k]/min(x['means'][k] for x in res.values()) for k in ['RMSE','relRMSE']}
    data['referenceNoiseThresholdPassed']=max(data['referenceNoiseFraction'].values())<=.05
    for a in ['on','off']:
        for row in b.read(O/'quality'/a/'samples.json'):
            s=row['statistics']
            assert s['freshPaths']==4*3*1440*2560
            assert not s['pointPrimaryHitCacheEnabled']
    historical=[]
    for name in res:
        old=P/'quality'/('epi' if name=='on' else name)
        if old.exists():
            fresh=O/'quality'/name
            for x,z in zip(b.read(fresh/'samples.json'),b.read(old/'samples.json')):
                assert x['seed']==z['seed']
                assert np.array_equal(b.rgb(fresh/x['image']).view('u4'),b.rgb(old/z['image']).view('u4')),(name,x['seed'])
            historical.append(name)
    data['historicalReplayBitwise']=historical
    for p,h in m['inputs'].items(): assert b.sha(Path(p))==h,p
    b.write(O/'results.json',data)
    m.update(status='benchmark-complete',componentStatus='pending')
    b.write(O/'manifest.json',m)
    lines=['Gaussian EPI primary-emission policy benchmark — 14 October 2026','',m['settings'],'',m['timing'],'',
        '| Method | Frame ms | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,x in res.items():
        e,t=x['means'],x['timeError']
        lines.append(f"| {name} | {x['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
    lines+=['','ON/OFF refer to primary-emission separation. Both retain full illumination and reuse first-surface DI.','',
        'PT matches: '+json.dumps({a:dict(spp=x['ptSpp'],boundaryStable=x['boundaryStable']) for a,x in data['matching'].items()}), '',
        m['metrics'],'',m['seedPolicy'],'',
        'Reference noise fractions: '+json.dumps(data['referenceNoiseFraction'])+'; 5% gate passed: '+str(data['referenceNoiseThresholdPassed']), '',
        'All quality arms repeat their first seed bitwise. Historical native ON and overlapping PT images reproduce exactly: '+', '.join(historical)+'.', '',
        'No denoising, luminance conversion, temporal reuse or accumulated-time comparison. Seed confidence intervals exclude timing/reference uncertainty. Shader instrumentation and component captures are excluded from timing.']
    (O/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    b.progress('Emission-policy matched-frame benchmark complete; component capture next')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['prepare','validate','run','analyze']); a=p.parse_args()
    prepare()
    if a.stage=='prepare': pass
    elif a.stage=='validate': validate()
    elif a.stage=='analyze': analyze()
    else:
        b.prepare=lambda:None; b.validate=validate; b.analyze=analyze
        b.run()

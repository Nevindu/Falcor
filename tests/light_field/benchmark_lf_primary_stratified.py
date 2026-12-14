"""Native Gaussian EPI LHS4 primary sampling, independent control and two PT baselines.

Fresh timing brackets for both PT samplers. Component exports are untimed and
must preserve the full image. Resumable; completed artifacts are never replaced.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess

import numpy as np
import benchmark_lf_current_equal_time as b
from single_view_equal_time import files, IGNORE
import diagnose_lf_gaussian_primary as d

R = b.R
P = R/'build/lf-gaussian-emission-policy/20261014'
O = R/'build/lf-primary-stratified/20261014'
OLD_BASE = b.BASE
b.O = O
b.BASE = O/'frozen'
DEPLOY = R/'build/windows-ninja-msvc/bin/Release'
TRACE, RESOLVE = d.TRACE, d.RESOLVE
ARMS = ['iid', 'lhs']
FAMILIES = ['pt-iid', 'pt-lhs']


def prepare():
    if (O/'manifest.json').exists():
        assert b.read(O/'manifest.json')['controllerSHA256'] == b.sha(Path(__file__))
        return
    O.mkdir(parents=True, exist_ok=True)
    parent=b.read(P/'manifest.json')
    assert parent['status']=='complete'
    assert shutil.disk_usage(O).free > 8*2**30
    source=Path(parent['runtime'])
    for rel,h in parent['runtimeHashes'].items(): assert b.sha(source/rel)==h,rel
    shutil.copytree(source,b.BASE/'runtime',ignore=IGNORE)
    for rel in ['plugins/PathTracer.dll','shaders/ReSTIRPathTracing/LightField.slang',TRACE]:
        shutil.copy2(DEPLOY/rel,b.BASE/'runtime'/rel)
    for name in ['configuration.json','device.json']:
        dest=b.BASE/'profile/lf-epi-0'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(OLD_BASE/'profile/lf-epi-0'/name,dest)
    shutil.copy2(P/'worker.py',O/'worker.py')
    old=b.read(P/'configs.json')
    configs={a:copy.deepcopy(old['on']) for a in ARMS}
    configs.update({a:copy.deepcopy(old['pt']) for a in FAMILIES})
    for a,c in configs.items():
        c['options']['lightFieldOptions']['primarySampling']='GaussianLHS4' if 'lhs' in a else 'Independent'
    b.write(O/'configs.json',configs)
    hashes={str(p.relative_to(b.BASE/'runtime')):b.sha(p) for p in files(b.BASE/'runtime')}
    inputs=dict(parent['inputs'])
    changed=['Source/Modules/ReSTIRPathTracing/LightField.h','Source/Modules/ReSTIRPathTracing/LightField.cpp',
             'Source/Modules/ReSTIRPathTracing/LightField.slang','Source/RenderPasses/PathTracer/PathTracer.cpp',
             'Source/RenderPasses/PathTracer/PathTracer.slang',
             'Source/Tools/FalcorTest/Tests/Rendering/LightFieldTests.cpp',
             'Source/Tools/FalcorTest/Tests/Rendering/LightFieldTests.cs.slang']
    for rel in changed:
        dst=O/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(R/rel,dst)
        inputs[str(R/rel)]=b.sha(R/rel)
    shutil.copy2(Path(__file__),O/Path(__file__).name)
    b.write(O/'manifest.json',dict(status='prepared',runtime=str(b.BASE/'runtime'),runtimeHashes=hashes,
        sourceRuntime=str(source),sourceRuntimeHashes=parent['runtimeHashes'],inputs=inputs,
        reference=parent['reference'],referenceSHA256=parent['referenceSHA256'],referenceMetadata=parent['referenceMetadata'],
        controllerSHA256=b.sha(Path(__file__)),workerSHA256=b.sha(O/'worker.py'),seeds=b.SEEDS,
        settings='Native Cornell 1440x2560; 4 RIS trees; 2 rounds; 6 uniform EPI neighbours; 8 bins/3 rows; Gaussian/LegacyClamp; Hybrid; full sampling; primary emission separation ON; DI reused; temporal OFF.',
        sampler='GaussianLHS4: randomized affine four-stratum permutations independently per normal coordinate, inverse CDF via Falcor erfinv; rejected first proposals use unconditional independent truncated-Gaussian sampling; incomplete PT groups remain independent.',
        timing=parent['timing'],metrics=parent['metrics'],
        seedPolicy='Same eight fixed seeds as prior Gaussian experiments; one predeclared sampler, no tuning. Intervals exclude reference/timing uncertainty.'))


def config(name,phase='quality',seeds=None):
    if name in ARMS: family=name;n=None
    else: family,n=name.rsplit('-',1);n=int(n)
    c=b.cfg(family,phase,n,seeds)
    return c


def launch(label,c): return b.launch(label,c)


def timer(name,block,i):
    f=launch(f'timing/{block}/{name}-{i}',config(name,'timing',[]))
    t=b.read(f/'timing.json')
    assert len(t['samplesMs'])==16 and not t['profilerEnabled']
    return st.median(t['samplesMs'])


def timing(name,block):
    v=[timer(name,block,i) for i in range(3)]
    return dict(ms=st.median(v),processMedians=v)


def quality(name):
    return launch('quality/'+name,config(name,seeds=b.SEEDS+[b.SEEDS[0]]))


def validate():
    if (O/'validation.json').exists():
        assert b.read(O/'validation.json')['passed'];return
    checks=[]
    for name,oldname in [('iid','on'),('pt-iid-22','pt22')]:
        f=launch('validation/'+name,config(name,seeds=[b.SEEDS[0]]))
        old=P/'quality'/oldname
        a=b.rgb(f/b.read(f/'samples.json')[0]['image'])
        z=b.rgb(old/b.read(old/'samples.json')[0]['image'])
        assert np.array_equal(a.view('u4'),z.view('u4')),name
        checks.append(dict(test=name+'-historical-parity',bitwiseEqual=True))
    c=config('lhs',seeds=[100000,204729,100000]);c['dimensions']=[144,256]
    c['options']['lightFieldOptions']['validateTransport']=True
    f=launch('validation/lhs-transport',c)
    rows=b.read(f/'samples.json')
    for row in rows:
        s=row['statistics']
        for k in ['identityFailures','inverseFailures','repeatedIdentityFailures','reuseInverseFailures','reuseIdentityFailures','rejectedDeltaConnectionFailures']:
            assert s[k]==0,(k,s[k])
        assert s['reuseInverseTests']>0 and not s['pointPrimaryHitCacheEnabled']
    a=[b.rgb(f/r['image']) for r in rows]
    assert np.array_equal(a[0].view('u4'),a[-1].view('u4'))
    assert not np.array_equal(a[0],a[1])
    checks.append(dict(test='lhs-transport-and-repeat',passed=True,inverseTests=[r['statistics']['reuseInverseTests'] for r in rows]))
    for name in ['unit-primary.log','unit-options.log','unit-filter.log']:
        text=(O/name).read_text()
        assert '[  PASSED  ] 1 test.' in text and '[  FAILED  ]' not in text,name
    b.write(O/'validation.json',dict(passed=True,checks=checks,unitTests=3))


def run():
    validate()
    for i in range(3):
        for a in ARMS[::1 if i%2==0 else -1]:timer(a,'pre',i)
    before={a:timing(a,'pre') for a in ARMS};ptpre={};initial={}
    for family in FAMILIES:
        pilot=22;key=family+'-'+str(pilot);ptpre[key]=timing(key,'pre')
        for a in ARMS:
            n=max(1,int(pilot*before[a]['ms']/ptpre[key]['ms']))
            for _ in range(12):
                for z in [n,n+1]:
                    name=family+'-'+str(z)
                    if name not in ptpre:ptpre[name]=timing(name,'pre')
                if ptpre[family+'-'+str(n)]['ms']<=before[a]['ms']<ptpre[family+'-'+str(n+1)]['ms']:break
                n+=1 if ptpre[family+'-'+str(n+1)]['ms']<=before[a]['ms'] else -1
                assert 1<=n<128
            else:raise RuntimeError('PT bracket unstable')
            initial[a+'/'+family]=n
    b.write(O/'pre-match.json',dict(reuse=before,pt=ptpre,selected=initial))
    names=sorted({k.split('/')[1]+'-'+str(n+d) for k,n in initial.items() for d in [0,1]})
    for name in ARMS+names:quality(name)
    jobs=ARMS+names
    for i in range(3):
        order=jobs[i:]+jobs[:i]
        if i==1:order=order[::-1]
        for name in order:timer(name,'post',i)
    after={a:timing(a,'post') for a in ARMS};ptpost={n:timing(n,'post') for n in names};matched={}
    for k,n in initial.items():
        a,family=k.split('/')
        for _ in range(12):
            for z in [n,n+1]:
                name=family+'-'+str(z)
                if name not in ptpre:ptpre[name]=timing(name,'pre')
                if name not in ptpost:ptpost[name]=timing(name,'post')
            fits=lambda z:ptpre[family+'-'+str(z)]['ms']<=before[a]['ms'] and ptpost[family+'-'+str(z)]['ms']<=after[a]['ms']
            if not fits(n):n-=1;continue
            if fits(n+1):n+=1;continue
            break
        else:raise RuntimeError('Final PT bracket unstable')
        for z in [n,n+1]:quality(family+'-'+str(z))
        matched[k]=dict(ptName=family+'-'+str(n),adjacentName=family+'-'+str(n+1),ptSpp=n,
            before=before[a],after=after[a],
            boundaryStable=ptpre[family+'-'+str(n+1)]['ms']>before[a]['ms'] and ptpost[family+'-'+str(n+1)]['ms']>after[a]['ms'])
    b.write(O/'matching.json',dict(matches=matched,before={**before,**ptpre},after={**after,**ptpost}))
    analyze()


def analyze():
    m=b.read(O/'manifest.json');match=b.read(O/'matching.json')
    assert b.sha(Path(m['reference']))==m['referenceSHA256']
    ref=np.load(m['reference']).astype('f8');eps=float(.01*ref.mean())
    names=ARMS+sorted({v[k] for v in match['matches'].values() for k in ['ptName','adjacentName']})
    results={}
    for name in names:
        times=match['before'][name]['processMedians']+match['after'][name]['processMedians'];t=st.median(times)
        rows=b.errors(O/'quality'/name,ref,eps)
        results[name]=dict(frameMs=t,processMedians=times,errors=rows,
            means={k:st.mean(r[k] for r in rows) for k in b.METRICS},
            timeError={k:t*st.mean(r[k]**2 for r in rows) for k in b.METRICS})
    idx=np.random.default_rng(20261014).integers(0,8,(20000,8))
    def compare(a,z):
        out={}
        for k in b.METRICS:
            av=np.array([r[k]**2 for r in results[a]['errors']]);zv=np.array([r[k]**2 for r in results[z]['errors']])
            out[k]=dict(squaredErrorRatio=float(av.mean()/zv.mean()),pairedSeed95=np.quantile(av[idx].mean(1)/zv[idx].mean(1),[.025,.975]).tolist(),
                timeErrorRatio=results[a]['timeError'][k]/results[z]['timeError'][k],lowerErrorSeeds=int((av<zv).sum()))
        return out
    comparisons={'lhs/iid':compare('lhs','iid')}
    for k,v in match['matches'].items():
        a=k.split('/')[0]
        comparisons[k]=compare(a,v['ptName'])
        comparisons[k+'/adjacent']=compare(a,v['adjacentName'])
    noise={k:m['referenceMetadata']['noise'][k]/min(v['means'][k] for v in results.values()) for k in ['RMSE','relRMSE']}
    assert max(noise.values())<.05,noise
    for rel,h in m['runtimeHashes'].items():assert b.sha(b.BASE/'runtime'/rel)==h,rel
    for p,h in m['inputs'].items():assert b.sha(Path(p))==h,p
    # The disabled mode must preserve every historical seed, not just one.
    for name in names:
        oldname='on' if name=='iid' else 'pt'+name.rsplit('-',1)[1] if name.startswith('pt-iid-') else ''
        old=P/'quality'/oldname
        if oldname and old.exists():
            d.check_replay(O/'quality'/name,old)
    b.write(O/'results.json',dict(results=results,matching=match,comparisons=comparisons,epsilon=eps,referenceNoiseFraction=noise))
    m.update(status='benchmark-complete',componentStatus='pending');b.write(O/'manifest.json',m)
    report()
    b.progress('Matched-frame quality and timing complete')


def components():
    """Use the same private runtime after all timings; restore both shaders."""
    m=b.read(O/'manifest.json');res=b.read(O/'results.json')['results']
    originals={rel:(b.BASE/'runtime'/rel).read_bytes() for rel in [TRACE,RESOLVE]}
    modified=d.diagnostic_trace(originals[TRACE].decode('utf-8'))
    primary=d.primary_resolve(originals[RESOLVE].decode('utf-8').replace('\r\n','\n'))
    try:
        for name in res:
            if name=='iid' or name.startswith('pt-iid-'):
                # Existing exact historical component captures may be reused
                # only after every corresponding fresh full image matched.
                oldname='on' if name=='iid' else 'pt'+name.rsplit('-',1)[1]
                old=P/'components/primary'/oldname
                if old.exists() and (O/'quality'/name/'replay.json').exists():
                    dest=O/'components/primary'/name
                    if not dest.exists():shutil.copytree(old,dest,ignore=IGNORE)
                    b.write(dest/'reused.json',dict(source=str(old),fullHistoricalReplayBitwise=True))
                    continue
            (b.BASE/'runtime'/TRACE).write_text(modified,encoding='utf-8')
            (b.BASE/'runtime'/RESOLVE).write_bytes(originals[RESOLVE])
            c=config(name,seeds=b.SEEDS+[b.SEEDS[0]])
            full=launch('components/full/'+name,c)
            d.check_replay(full,O/'quality'/name)
            (b.BASE/'runtime'/RESOLVE).write_text(primary,encoding='utf-8')
            launch('components/primary/'+name,c)
    finally:
        for rel,raw in originals.items():(b.BASE/'runtime'/rel).write_bytes(raw)
    for rel,h in m['runtimeHashes'].items():assert b.sha(b.BASE/'runtime'/rel)==h,rel
    b.write(O/'components/captures.json',dict(complete=True,runtimeRestored=True,arms=list(res)))
    analyze_components()


def analyze_components():
    import analyze_lf_gaussian_primary as a
    a.O=O/'components';a.P=O
    refroot=R/'build/lf-gaussian-primary-diagnosis/20261014'
    meta=b.read(refroot/'reference.json')
    rf=np.load(meta['full']).reshape(-1).astype('f8')
    rp=np.load(meta['components']['primary']['path']).reshape(-1).astype('f8')
    rr=rf-rp;denom=rf+meta['epsilon']
    point=np.load(R/'build/lf-singleview-disk/20261013/campaign-v2/reference-16384spp.npy').reshape(-1)
    mask=abs(rf-point)>1
    masks=dict(all=None,filter_change_gt1=mask,filter_change_le1=~mask)
    parent=b.read(O/'results.json')['results'];methods={}
    for name in parent:
        b.progress('Analyzing component variance: '+name)
        methods[name]=a.analyze_arm(name,(rf,rp,rr,denom),masks,parent)
    maximum=max(meta['noise'][c][k]/v['means'][c][k] for v in methods.values() for c in ['primary','remaining','full'] for k in ['RMSE','relRMSE'])
    b.write(O/'components/results.json',dict(methods=methods,reference=meta,maxReferenceNoiseFraction=maximum,
        covariance='Unbiased sample variance/covariance per physical component across 8 seeds, then spatial mean. Var(F)=Var(P)+Var(R)+2Cov(P,R).',
        masks={k:None if v is None else dict(count=int(v.sum()),fraction=float(v.mean())) for k,v in masks.items()}))
    m=b.read(O/'manifest.json');m.update(status='complete',componentStatus='complete',runtimeRestored=True)
    b.write(O/'manifest.json',m);report();b.progress('Stratified-primary campaign complete')


def report():
    m=b.read(O/'manifest.json');data=b.read(O/'results.json');res=data['results']
    lines=['Gaussian primary stratification — 14 October 2026','',m['settings'],'',m['sampler'],'',m['seedPolicy'],'',m['timing'],'',
        '| Method | Frame ms | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,v in res.items():
        e,t=v['means'],v['timeError'];lines.append(f"| {name} | {v['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
    lines+=['','iid/lhs are EPI independent/LHS4 primary sampling, with emission separation ON in both. pt-iid/pt-lhs use corresponding primary samplers. EPI neighbour weighting remains uniform. Gaussian refers to the measurement filter.', '',
        'Matches: '+json.dumps({k:dict(pt=v['ptName'],boundaryStable=v['boundaryStable']) for k,v in data['matching']['matches'].items()}),'',m['metrics'],'',
        'Reference noise fractions: '+json.dumps(data['referenceNoiseFraction']), '',
        'Paired mean-squared-error comparisons:','```json',json.dumps(data['comparisons'],indent=2),'```','',
        'Independent-mode native images reproduce the preceding experiment bitwise. LHS4 transport identity/inverse and repeated-seed checks pass. GPU distribution tests check every indexed marginal, spherical support, quartile coverage before rejection, rejection rate, and unchanged incomplete-group sampling. All quality arms repeat the first seed bitwise.']
    if (O/'components/results.json').exists():
        comp=b.read(O/'components/results.json')
        lines+=['','Component diagnostics','',comp['covariance'],'',
            '| Method | Primary RMSE | Remaining RMSE | Var(primary) | Var(remaining) | Covariance | Var(full) |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for name,x in comp['methods'].items():
            e=x['means'];v=x['regions']['all']['variance']
            lines.append(f"| {name} | {e['primary']['RMSE']:.6f} | {e['remaining']['RMSE']:.6f} | {v['primary']:.8f} | {v['remaining']:.8f} | {v['covariance']:.8f} | {v['full']:.8f} |")
        lines+=['','Component captures are untimed. Instrumented full images replay bitwise. Existing independent components are reused only when fresh full-image historical replay passes. Full-image physical-subpixel errors retain all illumination; no luminance conversion.', '',
            'Maximum component reference-noise fraction: '+str(comp['maxReferenceNoiseFraction']), '',
            'Changing initial primary coordinates also changes the traced reflected paths and the first-primary EPI guide. This is a sampling-policy experiment, not an emission-only change holding all remaining paths fixed. Four CDF strata are guaranteed before spherical rejection; fallback samples weaken that guarantee. The random permutation family is affine, not all 24 permutations. Finite-seed checks do not prove unbiasedness.']
    (O/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','validate','run','analyze','components','analyze-components']);args=p.parse_args()
    prepare()
    {'prepare':lambda:None,'validate':validate,'run':run,'analyze':analyze,'components':components,'analyze-components':analyze_components}[args.stage]()

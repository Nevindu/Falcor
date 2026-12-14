"""Exact temporal calibrated-view cache: native parity, diagnostics and timing.

Run only in a catalog-allocated D: folder. The private host build must exist;
the prior completed run supplies immutable controls and worker infrastructure.
"""
import argparse,hashlib,importlib.util,json,os,shutil,statistics,subprocess,time
from pathlib import Path
ROOT=Path('C:/Users/nevi/workspace/Light field rendering/Falcor')
PRIOR=Path('D:/Falcor9-Benchmarks/coffee-temporal-collection-opt/20261104T010157841950Z')
PROFILE=Path('D:/Falcor9-Benchmarks/coffee-interlaced-tsa6-profile/20261103T232245569119Z')
SEEDS=[27182819,27287548]
LOOKUP='shaders/ReSTIRPathTracing/LFTemporalLookup.slang'
TEMPORAL='shaders/ReSTIRPathTracing/LFTemporal.cs.slang'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,indent=2))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(out):
    assert out.drive.upper()=='D:' and (out/'benchmark-registration.json').exists()
    if (out/'manifest.json').exists():return
    assert shutil.disk_usage(out).free>15*2**30
    (out/'scratch').mkdir(exist_ok=True)
    shutil.copy2(PRIOR/'calibration.json',out/'calibration.json')
    runtime=out/'runtime'
    shutil.copytree(PRIOR/'runtime-both',runtime,ignore=shutil.ignore_patterns('*.pdb','*.log','*.nv-gpudmp','.shadercache','__pycache__'))
    shutil.copy2(out/'private-build/PathTracer.dll',runtime/'plugins/PathTracer.dll')
    for name in ['LFTemporalLookup.slang','LFTemporalViewCache.cs.slang']:
        shutil.copy2(ROOT/'Source/Modules/ReSTIRPathTracing'/name,runtime/'shaders/ReSTIRPathTracing'/name)
    worker=(PRIOR/'worker.py').read_text()
    worker=worker.replace("if diagnostic:\n            stats=", "if diagnostic or cfg['phase']=='validation':\n            stats=")
    worker=worker.replace("assert stats['temporalInverseFailures']==0", "assert stats['temporalInverseFailures']==0")
    (out/'worker.py').write_text(worker)
    shutil.copy2(__file__,out/Path(__file__).name)
    write(out/'manifest.json',dict(scene='CoffeeMaker original materials',dimensions=[1440,2560],
        scope='Exact temporal view-cache optimization; no matched PT/reference/quality rerender',
        configuration='Continuous Point; full sampling;1 tree;Hybrid;6 bounces;RRoff;DI reused;primary emission separated;RTXDIoff;common LuminanceRGB target;1mm/frame horizontal motion after4 stationary frames;T-only or T->S6->A6',
        settingsSources=[str(PROFILE/'t-settings.json'),str(PROFILE/'tsa6-settings.json')],
        seeds=SEEDS,timing='3 rotated process repetitions per variant and arm;64 profiler-off fenced frames plus separate32 GPU-timestamp frames per process;no image readback in timing windows',
        parity='Saved pre-cache images, plus new binary off/on at frames0,3,4,35; every live lookup ID/check-count/score-bit diagnostic',
        runtimeHashes={rel:sha(runtime/rel) for rel in [LOOKUP,TEMPORAL,'shaders/ReSTIRPathTracing/LFTemporalViewCache.cs.slang','plugins/PathTracer.dll','Mogwai.exe']},
        prior=str(PRIOR),productionBinaryModified=False))
    print('PREPARED',out,flush=True)

def diagnostic_runtime(out):
    dst=out/'runtime-diagnostic'
    if dst.exists():return dst
    shutil.copytree(out/'runtime',dst,ignore=shutil.ignore_patterns('.shadercache'))
    old=(out/'source-before/LFTemporalLookup.slang').read_text()
    old=old.replace('LFTemporalWindow','LFTemporalReferenceWindow').replace('lfTemporal','lfTemporalReference')
    (dst/'shaders/ReSTIRPathTracing/LFTemporalLookupReference.slang').write_text(old)
    p=dst/TEMPORAL;t=p.read_text().replace('import LFTemporalLookup;','import LFTemporalLookup;\nimport LFTemporalLookupReference;')
    marker='        if (selected != 0xffffffffu)\n        {\n            domains.ids[0] = selected;'
    code='''        float referenceScore; uint referenceChecks;
        uint referenceID = lfTemporalReferenceArithmeticSA(gLF, gLF.channel(id), query, gTemporalSigma, referenceScore, referenceChecks);
        lfCountWave(gReSTIR.lfStatistics, 104, 1u);
        lfCountWave(gReSTIR.lfStatistics, 108, uint(referenceID != selected || referenceChecks != checks || asuint(referenceScore) != asuint(score)));
'''
    assert t.count(marker)==1;t=t.replace(marker,code+marker)
    marker2='    uint id = gBatchBase + local, channel = temporalTargetChannel(id);\n    float3 query;'
    table='''    uint id = gBatchBase + local, channel = temporalTargetChannel(id);
    // Private full-panel validation, including targets that cannot localize.
#if LF_TEMPORAL_FAST_SCORE
    float expectedView = lfTemporalReferenceFastCenter(gLF, gLF.pixel(id), gLF.channel(id), 1.0 / double(gLF.params.lineCount)).z;
#else
    float expectedView = gLF.center(id).z;
#endif
    lfCountWave(gReSTIR.lfStatistics, 12, 1u);
    lfCountWave(gReSTIR.lfStatistics, 16, uint(asuint(expectedView) != asuint(gLFTemporalViews[id])));
    lfCountWave(gReSTIR.lfStatistics, 28, uint(asuint(gLF.center(id).z) != asuint(gLFTemporalViews[id])));
    float3 query;'''
    assert t.count(marker2)==1;t=t.replace(marker2,table);p.write_text(t)
    return dst

def launch(out,variant,phase,arm='t',repeat=0):
    prepare(out);dst=out/f'{arm}-{variant}-{phase}-{repeat}'
    if (dst/'completion.json').exists() and (dst/'exit.json').exists():
        assert read(dst/'exit.json')['code']==0;return dst
    assert not dst.exists(),f'Inspect incomplete run {dst}'
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),busy.stdout
    c=read(PROFILE/f'{arm}-settings.json');c.update(arm=arm,variant=variant,phase=phase,seeds=SEEDS if phase!='profile' else SEEDS[:1])
    f=c['options']['lightFieldOptions'];f.update(calibrationProfile=str(out/'calibration.json'),cacheTemporalViews=variant=='on',profileReuseStages=phase=='profile',measureReuseSuccess=False,validateTransport=False)
    dst.mkdir();write(dst/'settings.json',c)
    runtime=diagnostic_runtime(out) if phase=='diagnostic' else out/'runtime'
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_TS_','FALCOR_'))}
    overrides=dict(LF_EQUAL_TIME_OUTPUT=str(dst),LF_EQUAL_TIME_SETTINGS=str(dst/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',TMP=str(out/'scratch'),TEMP=str(out/'scratch'),LF_TEMPORAL_PROFILE_SPLIT='0')
    env.update(overrides)
    cmd=[str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(out/'worker.py')]
    write(dst/'launch.json',dict(command=cmd,environmentOverrides=overrides,cwd=str(ROOT),runtimeDLLsha256=sha(runtime/'plugins/PathTracer.dll')))
    write(out/'progress.json',dict(active=dst.name));print('RUN',dst.name,flush=True);start=time.perf_counter()
    with (dst/'stdout.log').open('w') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);write(dst/'process.json',dict(pid=p.pid));code=p.wait(timeout=900)
    write(dst/'exit.json',dict(code=code,seconds=time.perf_counter()-start))
    assert code==0 and (dst/'completion.json').exists(),dst
    assert '(Error)' not in (dst/'stdout.log').read_text(errors='replace'),dst
    print('DONE',dst.name,flush=True);return dst

def parity(out,dst):
    import numpy as np
    from benchmark_lf_joint_primary_equal_time import rgb
    c=read(dst/'settings.json');refs=[PRIOR/f"{c['arm']}-both-validation-0"]
    if c['variant']=='on':refs.append(out/f"{c['arm']}-off-validation-0")
    allchecks=[]
    for ref in refs:
        old=read(ref/'validation.json');checks=[]
        for row in read(dst/'validation.json'):
            match=next(x for x in old if x['seed']==row['seed'] and x['frame']==row['frame'])
            a,b=rgb(dst/row['image']),rgb(ref/match['image'])
            checks.append(dict(seed=row['seed'],frame=row['frame'],differentComponents=int(np.count_nonzero(a.view('u4')!=b.view('u4'))),maxAbs=float(np.max(abs(a-b)))))
        allchecks.append(dict(reference=str(ref),checks=checks))
    result=dict(passed=all(x['differentComponents']==0 for r in allchecks for x in r['checks']),comparisons=allchecks)
    write(dst/'parity.json',result);assert result['passed'],result
    counts=read(dst/'counts.json')
    if c['phase']=='diagnostic':
        assert all(r['statistics']['identityFailures']==0 for r in counts),'Cached view differs from uncached scoring calibration'
        write(dst/'cache-table-parity.json',dict(tests=sum(r['statistics']['identityTests'] for r in counts),
            scoringBitMismatches=sum(r['statistics']['identityFailures'] for r in counts),
            authoritativeBitMismatches=sum(r['statistics']['repeatedIdentityFailures'] for r in counts)))
    if c['variant']=='on':
        builds=[r['statistics']['temporalViewCacheBuilds'] for r in counts]
        assert all(b==1 for b in builds),builds
    print('PARITY PASS',dst.name,flush=True)

def summarize(out):
    rows=[]
    for d in out.glob('*-profile-*'):
        if not (d/'completion.json').exists():continue
        c,t,p=read(d/'settings.json'),read(d/'timing.json'),read(d/'profile.json')
        gpu={k[:-9]:statistics.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')}
        def one(label):
            a=[v for k,v in gpu.items() if k.endswith('/'+label)];assert len(a)==1,(label,a);return a[0]
        rows.append(dict(folder=d.name,arm=c['arm'],variant=c['variant'],repeat=int(d.name.rsplit('-',1)[1]),
            frameMs=statistics.median(t['beforeMs']+t['afterMs']),beforeMs=statistics.median(t['beforeMs']),afterMs=statistics.median(t['afterMs']),
            collectMs=one('LF temporal collect history'),shiftMs=one('LF temporal path shifts'),mergeMs=one('LF temporal reservoir merge'),temporalMs=one('LF temporal reuse')))
    ag=[]
    for arm in ('t','tsa6'):
        for v in ('off','on'):
            r=[x for x in rows if x['arm']==arm and x['variant']==v]
            if r:ag.append(dict(arm=arm,variant=v,processes=len(r),**{k:statistics.mean(x[k] for x in r) for k in ('frameMs','collectMs','shiftMs','mergeMs','temporalMs')},frameRange=[min(x['frameMs'] for x in r),max(x['frameMs'] for x in r)]))
    write(out/'timing-analysis.json',dict(processes=rows,aggregates=ag));print(json.dumps(ag,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','parity','campaign','summarize']);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variant',choices=['off','on'],default='on');p.add_argument('--phase',choices=['validation','diagnostic','profile'],default='validation');p.add_argument('--arm',choices=['t','tsa6'],default='t');p.add_argument('--repeat',type=int,default=0);a=p.parse_args()
    if a.action=='prepare':prepare(a.out)
    elif a.action=='launch':launch(a.out,a.variant,a.phase,a.arm,a.repeat)
    elif a.action=='parity':parity(a.out,a.out/f'{a.arm}-{a.variant}-{a.phase}-{a.repeat}')
    elif a.action=='summarize':summarize(a.out)
    else:
        for arm in ('t','tsa6'):
            for v in ('off','on'):parity(a.out,launch(a.out,v,'validation',arm))
            parity(a.out,launch(a.out,'on','diagnostic',arm))
        for repeat,order in enumerate([('off','on'),('on','off'),('off','on')]):
            for arm in ('t','tsa6'):
                for v in order:launch(a.out,v,'profile',arm,repeat)
        summarize(a.out);write(a.out/'campaign-complete.json',dict(complete=True))

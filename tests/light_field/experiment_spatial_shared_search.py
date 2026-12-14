"""Private exact S6 shared-search validation and fixed-workload GPU timing."""
import argparse,hashlib,json,os,shutil,statistics,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PRIOR=Path('D:/Falcor9-Benchmarks/coffee-temporal-view-cache/20261104T013450026161Z')
SETTINGS=Path('D:/Falcor9-Benchmarks/coffee-interlaced-tsa6-profile/20261103T232245569119Z')
REL='shaders/ReSTIRPathTracing/LFSameViewTable.slang'
SEEDS=[27182819,27287548]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,indent=2))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(out):
    assert out.drive.upper()=='D:' and (out/'benchmark-registration.json').exists()
    if (out/'manifest.json').exists():return
    assert shutil.disk_usage(out).free>12*2**30
    (out/'scratch').mkdir(exist_ok=True)
    shutil.copy2(PRIOR/'calibration.json',out/'calibration.json')
    baseline=(out/'source-before/LFSameViewTable.slang').read_text()
    assert baseline==(PRIOR/'runtime'/REL).read_text()
    for variant in ['old','shared']:
        dst=out/('runtime-'+variant)
        shutil.copytree(PRIOR/'runtime',dst,ignore=shutil.ignore_patterns('*.pdb','*.log','*.nv-gpudmp','.shadercache','__pycache__'))
        if variant=='shared':
            for name in ['LFSameViewTable.slang','LFSameViewR10Prefix.slangh']:
                shutil.copy2(ROOT/'Source/Modules/ReSTIRPathTracing'/name,dst/'shaders/ReSTIRPathTracing'/name)
    # Diagnostics preserve the original compiled helper and its RNG stream.
    dst=out/'runtime-diagnostic';shutil.copytree(out/'runtime-shared',dst,ignore=shutil.ignore_patterns('.shadercache'))
    old=baseline.replace('lfSameView','lfSameViewReference')
    (dst/'shaders/ReSTIRPathTracing/LFSameViewTableReference.slang').write_text(old)
    shutil.copy2(ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFSameViewSharedPrefixTests.cs.slang',dst/'shaders/ReSTIRPathTracing/LFSameViewSharedPrefixTests.cs.slang')
    reuse=dst/'shaders/ReSTIRPathTracing/LFReuse.cs.slang';t=reuse.read_text()
    t='import LFSameViewTableReference;\n'+t
    for requested in ['gNeighbors.requestedCount()','kLFCandidateSlots']:
        line=f'lfSameViewSelect(gLF, id, {requested}, diskRng, groups);'
        assert t.count(line)==1
        replacement='''SampleGenerator referenceRng = diskRng;
        '''+line+'''
        uint referenceGroups[16];
        lfSameViewReferenceSelect(gLF, id, '''+requested+''', referenceRng, referenceGroups);
        uint differences = 0u;
        for (uint k = 0; k < 16; ++k) differences += uint(groups[k] != referenceGroups[k]);
        SampleGenerator afterNew = diskRng;
        for (uint k = 0; k < 4; ++k) differences += uint(afterNew.next() != referenceRng.next());
        lfCountWave(gReSTIR.lfStatistics, 12, 1u);
        lfCountWave(gReSTIR.lfStatistics, 16, differences);'''
        t=t.replace(line,replacement)
    reuse.write_text(t)
    worker=(PRIOR/'worker.py').read_text().replace("assert stats['temporalInverseFailures']==0", "assert stats['identityFailures']==0")
    (out/'worker.py').write_text(worker);shutil.copy2(__file__,out/Path(__file__).name)
    write(out/'manifest.json',dict(configuration='Native CoffeeMaker original materials; Continuous Point;full sampling;1 tree;Hybrid;6 bounces;DI reused;primary emission separated;RTXDI off;no accumulation;camera-right1mm/frame after4 stationary frames',
        arms=['S6 only','T->S6->A6'],temporalViewCache=True,source=str(PRIOR/'runtime'),seeds=SEEDS,
        scope='Shared spatial prefix counts only; unchanged offsets, radius, gates, RNG and estimator; no matched PT run',
        validation='Full integer residue domain, GPU IDs and post-selection RNG, bitwise full-render trajectories and live same-view comparisons',
        timing='3 alternating process repetitions;64 profiler-off fenced frames and separate32 GPU timestamp frames each',
        runtimeHashes={v:{r:sha(out/('runtime-'+v)/r) for r in [REL,'shaders/ReSTIRPathTracing/LFSameViewR10.slangh','plugins/PathTracer.dll','Mogwai.exe']} for v in ['old','shared']},productionModified=False))
    print('PREPARED',out,flush=True)

def unit(out,numpy_dir):
    prepare(out)
    assert numpy_dir is not None and numpy_dir.exists(),'Specify embedded-Python-compatible NumPy with --numpy-dir'
    dst=out/'gpu-unit';dst.mkdir(exist_ok=True)
    assert not (dst/'completion.json').exists(),'Preserve completed unit validation'
    runtime=out/'runtime-diagnostic'
    shutil.copy2(ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFSameViewSharedPrefixTests.cs.slang',runtime/'shaders/ReSTIRPathTracing/LFSameViewSharedPrefixTests.cs.slang')
    worker=out/'validate_sameview_prefix_gpu.py';shutil.copy2(ROOT/'tests/light_field/validate_sameview_prefix_gpu.py',worker)
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),busy.stdout
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_TS_','FALCOR_'))}
    env.update(LF_SPATIAL_UNIT_OUTPUT=str(dst),LF_SPATIAL_SOURCE=str(ROOT),LF_SPATIAL_NUMPY=str(numpy_dir),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',TEMP=str(out/'scratch'),TMP=str(out/'scratch'))
    cmd=[str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(worker)]
    write(dst/'launch.json',dict(command=cmd,source=str(ROOT),numpyDirectory=str(numpy_dir)))
    with (dst/'stdout.log').open('w') as log:p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    write(dst/'exit.json',dict(code=p.returncode))
    assert p.returncode==0 and (dst/'completion.json').exists(),dst
    assert '(Error)' not in (dst/'stdout.log').read_text(errors='replace'),dst
    print('GPU UNIT PASS',flush=True)

def launch(out,variant,phase,arm='tsa6',repeat=0):
    prepare(out);dst=out/f'{arm}-{variant}-{phase}-{repeat}'
    if (dst/'completion.json').exists() and (dst/'exit.json').exists():assert read(dst/'exit.json')['code']==0;return dst
    assert not dst.exists(),f'Inspect incomplete run {dst}'
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),busy.stdout
    c=read(SETTINGS/f'{arm}-settings.json');c.update(phase=phase,variant=variant,arm=arm,seeds=SEEDS if phase=='validation' else SEEDS[:1])
    f=c['options']['lightFieldOptions'];f.update(calibrationProfile=str(out/'calibration.json'),cacheTemporalViews=True,profileReuseStages=phase=='profile',measureReuseSuccess=False,validateTransport=False)
    dst.mkdir();write(dst/'settings.json',c)
    runtime=out/('runtime-diagnostic' if phase=='diagnostic' else 'runtime-'+variant)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_TS_','FALCOR_'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(dst),LF_EQUAL_TIME_SETTINGS=str(dst/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',TEMP=str(out/'scratch'),TMP=str(out/'scratch'))
    cmd=[str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(out/'worker.py')]
    write(dst/'launch.json',dict(command=cmd,cwd=str(ROOT),tableSHA256=sha(runtime/REL),pluginSHA256=sha(runtime/'plugins/PathTracer.dll')))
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
    c=read(dst/'settings.json');ref=out/f"{c['arm']}-old-validation-0";old=read(ref/'validation.json');checks=[]
    for row in read(dst/'validation.json'):
        match=next(x for x in old if x['seed']==row['seed'] and x['frame']==row['frame'])
        a,b=rgb(dst/row['image']),rgb(ref/match['image'])
        checks.append(dict(seed=row['seed'],frame=row['frame'],differentComponents=int(np.count_nonzero(a.view('u4')!=b.view('u4'))),maxAbs=float(np.max(abs(a-b)))))
    result=dict(reference=str(ref),passed=all(x['differentComponents']==0 for x in checks),checks=checks)
    write(dst/'parity.json',result);assert result['passed'],result
    if c['phase']=='diagnostic':
        counts=read(dst/'counts.json');r=dict(targetSelections=sum(x['statistics']['identityTests'] for x in counts),slotOrRNGMismatches=sum(x['statistics']['identityFailures'] for x in counts))
        write(dst/'live-parity.json',r);assert r['slotOrRNGMismatches']==0,r
    print('PARITY PASS',dst.name,flush=True)

def summarize(out):
    rows=[]
    for d in out.glob('*-profile-*'):
        if not (d/'completion.json').exists():continue
        c,t,p=read(d/'settings.json'),read(d/'timing.json'),read(d/'profile.json')
        gpu={k[:-9]:statistics.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')}
        def one(label,parent=''):
            a=[v for k,v in gpu.items() if k.endswith('/'+label) and (not parent or '/'+parent+'/' in k)];assert len(a)==1,(label,parent,a);return a[0]
        row=dict(folder=d.name,arm=c['arm'],variant=c['variant'],repeat=int(d.name.rsplit('-',1)[1]),frameMs=statistics.median(t['beforeMs']+t['afterMs']),
            spatialSelectionMs=one('LF neighbor selection','LF spatial round'),spatialShiftMs=one('LF path shifts','LF spatial round'),
            spatialTotalMs=one('LF spatial round'),gpuEvents=gpu)
        rows.append(row)
    ag=[]
    for arm in ['s6','tsa6']:
        for v in ['old','shared']:
            r=[x for x in rows if x['arm']==arm and x['variant']==v]
            if r:ag.append(dict(arm=arm,variant=v,processes=len(r),**{k:statistics.mean(x[k] for x in r) for k in ['frameMs','spatialSelectionMs','spatialShiftMs','spatialTotalMs']},frameRange=[min(x['frameMs'] for x in r),max(x['frameMs'] for x in r)]))
    write(out/'timing-analysis.json',dict(processes=rows,aggregates=ag));print(json.dumps(ag,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','unit','launch','parity','campaign','summarize']);p.add_argument('--out',type=Path,required=True);p.add_argument('--variant',choices=['old','shared'],default='shared');p.add_argument('--phase',choices=['validation','diagnostic','profile'],default='validation');p.add_argument('--arm',choices=['s6','tsa6'],default='tsa6');p.add_argument('--repeat',type=int,default=0);p.add_argument('--numpy-dir',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare(a.out)
    elif a.action=='unit':unit(a.out,a.numpy_dir)
    elif a.action=='launch':launch(a.out,a.variant,a.phase,a.arm,a.repeat)
    elif a.action=='parity':parity(a.out,a.out/f'{a.arm}-{a.variant}-{a.phase}-{a.repeat}')
    elif a.action=='summarize':summarize(a.out)
    else:
        assert (a.out/'gpu-unit/completion.json').exists(),'Run the GPU unit checks first'
        for arm in ['s6','tsa6']:
            launch(a.out,'old','validation',arm)
            parity(a.out,launch(a.out,'shared','validation',arm))
        parity(a.out,launch(a.out,'shared','diagnostic','tsa6'))
        for repeat,order in enumerate([('old','shared'),('shared','old'),('old','shared')]):
            for arm in ['s6','tsa6']:
                for v in order:launch(a.out,v,'profile',arm,repeat)
        summarize(a.out);write(a.out/'campaign-complete.json',dict(complete=True))

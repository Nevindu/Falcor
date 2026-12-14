"""Opt-in bitwise-preserving temporal collection experiment; allocated D: runs only.

Keeps a frozen baseline, tests two source transformations independently, and
uses a separate diagnostic shader to compare every live lookup with the old
lookup. Diagnostic counters and image readback never enter timing windows.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
PRIOR = Path('D:/Falcor9-Benchmarks/coffee-interlaced-tsa6-profile/20261103T232245569119Z')
VARIANTS = ('baseline', 'cardinal', 'alignment', 'both')
SEEDS = [27182819 + 104729*i for i in range(2)]
LOOKUP = 'shaders/ReSTIRPathTracing/LFTemporalLookup.slang'
TEMPORAL = 'shaders/ReSTIRPathTracing/LFTemporal.cs.slang'

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, x): Path(p).write_text(json.dumps(x, indent=2), encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def transform(lookup, temporal, variant):
    if variant in ('cardinal', 'both'):
        old = '    id=lf.targetID(uint2(p),channel);\n    return all(lf.center(id)==q);'
        new = '''    id=lf.targetID(uint2(p),channel);
    // Interlaced centers have integer physical-stripe/row coordinates. A
    // mismatching position cannot be cardinal, regardless of calibrated view.
    // Keep the ID assignment above and the authoritative view comparison below.
    [branch] if (lf.params.representation == 1 && any(float2(3*p.x+int(channel),p.y) != q.xy)) return false;
    return all(lf.center(id)==q);'''
        assert lookup.count(old) == 1
        lookup = lookup.replace(old, new)
    if variant in ('alignment', 'both'):
        old = '    bool aligned = domains.count == 1 && all(query == gLF.center(domains.ids[0]));\n    bool point = gLF.params.filter == 0;'
        new = '''    bool point = gLF.params.filter == 0;
    bool aligned = false;
    // Point mode already takes the direct history branch and has full support;
    // aligned only affects filtered reconstruction, so do not recalibrate here.
    [branch] if (!point) aligned = domains.count == 1 && all(query == gLF.center(domains.ids[0]));'''
        assert temporal.count(old) == 1
        temporal = temporal.replace(old, new)
    return lookup, temporal

TAIL = r'''
def reset_history():
    pose(0);renderer.reset()

def trajectory(seed,profile=False,images=False,diagnostic=False):
    reset_history();times=[];captures=[];counts=[]
    for frame in range(37 if profile else 36):
        if profile and frame==4:m.profiler.start_capture(33)
        times.append(estimate(frame_seed(seed,frame),offset(frame)))
        if diagnostic:
            stats=renderer.readLightFieldStatistics()
            counts.append(dict(seed=seed,frame=frame,statistics=stats))
            assert stats['temporalInverseFailures']==0, ('lookup parity failed',seed,frame,stats)
        if images and frame in [0,3,4,35]:
            captures.append(dict(seed=seed,frame=frame,image=capture(f'seed-{seed}-frame-{frame}')))
    if profile:
        p=m.profiler.end_capture();assert p['frame_count']==32,p['frame_count'];save('profile.json',p)
    return times,captures,counts

start=time.perf_counter();i=0
while time.perf_counter()-start<2 or i<24:
    estimate(700000+7919*i,1+i%24);i+=1
if cfg['phase'] in ['validation','diagnostic']:
    rows=[];counts=[]
    for seed in cfg['seeds']:
        _,caps,cs=trajectory(seed,images=True,diagnostic=cfg['phase']=='diagnostic')
        rows+=caps;counts+=cs;save('validation.json',rows);save('counts.json',counts)
else:
    before,_,_=trajectory(cfg['seeds'][0])
    m.profiler.enabled=True
    for i in range(12):estimate(800000+7919*i,1+i%12)
    profiled,_,_=trajectory(cfg['seeds'][0],profile=True)
    m.profiler.enabled=False
    after,_,_=trajectory(cfg['seeds'][0])
    save('timing.json',dict(beforeMs=before[4:],afterMs=after[4:],profiledMs=profiled[4:36]))
save('completion.json',dict(complete=True));print('TEMPORAL_COLLECTION_DONE',cfg['variant'],cfg['phase'],flush=True);exit()
'''

def prepare(out):
    assert out.drive.upper() == 'D:' and (out/'benchmark-registration.json').exists()
    if (out/'manifest.json').exists(): return
    assert shutil.disk_usage(out).free > 15*2**30
    (out/'scratch').mkdir(exist_ok=True)
    shutil.copy2(PRIOR/'calibration.json', out/'calibration.json')
    source = PRIOR/'runtime-markers'
    old_l = (source/LOOKUP).read_text(); old_t = (source/TEMPORAL).read_text()
    # This campaign changes current temporal sources only when they still match
    # the frozen runtime; never silently benchmark a stale implementation.
    for rel in (LOOKUP, TEMPORAL):
        current = ROOT/'Source/Modules'/Path(rel).relative_to('shaders')
        assert current.read_text() == (source/rel).read_text(), current
    (out/'baseline-LFTemporalLookup.slang').write_text(old_l)
    (out/'baseline-LFTemporal.cs.slang').write_text(old_t)
    runtime_hashes = {}
    for variant in VARIANTS:
        dst = out/('runtime-'+variant)
        shutil.copytree(source, dst, ignore=shutil.ignore_patterns('*.pdb','*.log','*.nv-gpudmp','__pycache__','.shadercache','ShaderCache'))
        l,t = transform(old_l,old_t,variant)
        (dst/LOOKUP).write_text(l); (dst/TEMPORAL).write_text(t)
        runtime_hashes[variant] = {rel:sha(dst/rel) for rel in (LOOKUP,TEMPORAL,'plugins/PathTracer.dll','Mogwai.exe')}
    prefix = (PRIOR/'worker.py').read_text().split('\n# SDK0.9',1)[0]
    worker=prefix+'\n'+TAIL;compile(worker,'worker.py','exec');(out/'worker.py').write_text(worker)
    write(out/'manifest.json',dict(source=str(source),runtimeHashes=runtime_hashes,seeds=SEEDS,
        variants=list(VARIANTS),dimensions=[1440,2560],scene='CoffeeMaker original materials',
        scope='Temporal collection optimization only; no PT/reference/quality benchmark',
        configuration='Continuous Point,full sampling,1tree,DI reused,primary emission separated,Hybrid,6bounces,RRoff,RTXDIoff,1mm/frame camera motion after4 stationary frames',
        timing='Rotated process order;64 fenced profiler-off frames and separate32 GPU-timestamp frames per process;identical seed trajectories',
        validation='Two seeds at frames0,3,4,35. Separate every-live-query old/new ID/check-count/score-bit comparison using unused diagnostic counters104/108;transport validation stays disabled.',
        productionModified=False))
    shutil.copy2(__file__,out/Path(__file__).name)
    print('PREPARED',out,flush=True)

def diagnostic_runtime(out, variant):
    dst=out/('runtime-'+variant+'-diagnostic')
    if dst.exists(): return dst
    shutil.copytree(out/('runtime-'+variant),dst,ignore=shutil.ignore_patterns('.shadercache'))
    old=(out/'baseline-LFTemporalLookup.slang').read_text()
    old=old.replace('LFTemporalWindow','LFTemporalReferenceWindow').replace('lfTemporal','lfTemporalReference')
    (dst/'shaders/ReSTIRPathTracing/LFTemporalLookupReference.slang').write_text(old)
    p=dst/TEMPORAL;t=p.read_text().replace('import LFTemporalLookup;','import LFTemporalLookup;\nimport LFTemporalLookupReference;')
    marker='        if (selected != 0xffffffffu)\n        {\n            domains.ids[0] = selected;'
    assert t.count(marker)==1
    code='''        // Private validation only: compare every live query against the old
        // shader algorithm. Reuses unused transport-diagnostic counters.
        float referenceScore; uint referenceChecks;
        uint referenceID = lfTemporalReferenceArithmeticSA(gLF, gLF.channel(id), query, gTemporalSigma, referenceScore, referenceChecks);
        lfCountWave(gReSTIR.lfStatistics, 104, 1u);
        lfCountWave(gReSTIR.lfStatistics, 108, uint(referenceID != selected || referenceChecks != checks || asuint(referenceScore) != asuint(score)));
'''
    t=t.replace(marker,code+marker);p.write_text(t)
    return dst

def launch(out,variant,phase,arm='t',repeat=0):
    prepare(out);label=f'{arm}-{variant}-{phase}-{repeat}';dst=out/label
    if (dst/'completion.json').exists() and (dst/'exit.json').exists():
        assert read(dst/'exit.json')['code']==0;return dst
    assert not dst.exists(),f'Inspect incomplete output {dst}'
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),busy.stdout
    c=read(PRIOR/f'{arm}-settings.json');c.update(phase=phase,variant=variant,seeds=SEEDS if phase!='profile' else SEEDS[:1])
    f=c['options']['lightFieldOptions'];f.update(calibrationProfile=str(out/'calibration.json'),profileReuseStages=phase=='profile',measureReuseSuccess=False,validateTransport=False)
    dst.mkdir();write(dst/'settings.json',c)
    runtime=diagnostic_runtime(out,variant) if phase=='diagnostic' else out/('runtime-'+variant)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_TS_','FALCOR_'))}
    overrides=dict(LF_EQUAL_TIME_OUTPUT=str(dst),LF_EQUAL_TIME_SETTINGS=str(dst/'settings.json'),
        FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',TMP=str(out/'scratch'),TEMP=str(out/'scratch'),LF_TEMPORAL_PROFILE_SPLIT='0')
    env.update(overrides)
    cmd=[str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(out/'worker.py')]
    write(dst/'launch.json',dict(command=cmd,environmentOverrides=overrides,cwd=str(ROOT),
        shaderHashes={rel:sha(runtime/rel) for rel in (LOOKUP,TEMPORAL)},runtimeDLLsha256=sha(runtime/'plugins/PathTracer.dll')))
    write(out/'progress.json',dict(active=label));print('RUN',label,flush=True);start=time.perf_counter()
    with (dst/'stdout.log').open('w') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(dst/'process.json',dict(pid=p.pid));code=p.wait(timeout=600)
    write(dst/'exit.json',dict(code=code,seconds=time.perf_counter()-start))
    assert code==0 and (dst/'completion.json').exists(),dst
    assert '(Error)' not in (dst/'stdout.log').read_text(errors='replace'),dst
    print('DONE',label,flush=True);return dst

def parity(out, dst):
    import numpy as np
    from benchmark_lf_joint_primary_equal_time import rgb
    c=read(dst/'settings.json');ref=out/f"{c['arm']}-baseline-validation-0";old=read(ref/'validation.json');checks=[]
    for row in read(dst/'validation.json'):
        match=next(x for x in old if x['seed']==row['seed'] and x['frame']==row['frame'])
        a,b=rgb(dst/row['image']),rgb(ref/match['image'])
        checks.append(dict(seed=row['seed'],frame=row['frame'],differentComponents=int(np.count_nonzero(a.view('u4')!=b.view('u4'))),maxAbs=float(np.max(abs(a-b)))))
    result=dict(reference=str(ref),passed=all(x['differentComponents']==0 for x in checks),checks=checks)
    write(dst/'parity.json',result);assert result['passed'],result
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
    aggregates=[]
    for arm in ('t','tsa6'):
        for v in VARIANTS:
            r=[x for x in rows if x['arm']==arm and x['variant']==v]
            if r:aggregates.append(dict(arm=arm,variant=v,processes=len(r),**{k:statistics.mean(x[k] for x in r) for k in ('frameMs','collectMs','shiftMs','mergeMs','temporalMs')},frameRange=[min(x['frameMs'] for x in r),max(x['frameMs'] for x in r)]))
    write(out/'timing-analysis.json',dict(processes=rows,aggregates=aggregates))
    print(json.dumps(aggregates,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','parity','screen','summarize']);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--variant',choices=VARIANTS,default='baseline');p.add_argument('--phase',choices=['validation','diagnostic','profile'],default='validation')
    p.add_argument('--arm',choices=['t','tsa6'],default='t');p.add_argument('--repeat',type=int,default=0);a=p.parse_args()
    if a.action=='prepare':prepare(a.out)
    elif a.action=='launch':launch(a.out,a.variant,a.phase,a.arm,a.repeat)
    elif a.action=='parity':parity(a.out,a.out/f'{a.arm}-{a.variant}-{a.phase}-{a.repeat}')
    elif a.action=='summarize':summarize(a.out)
    else:
        for v in VARIANTS:
            dst=launch(a.out,v,'validation');parity(a.out,dst)
        for v in ('cardinal','both'):
            dst=launch(a.out,v,'diagnostic');parity(a.out,dst)
        for repeat,order in enumerate([VARIANTS,tuple(reversed(VARIANTS)),('alignment','baseline','both','cardinal')]):
            for v in order:launch(a.out,v,'profile',repeat=repeat)
        summarize(a.out);write(a.out/'screen-complete.json',dict(complete=True))

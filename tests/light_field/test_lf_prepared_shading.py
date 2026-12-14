"""Isolated baseline/variant test for prepared primary shading in LF Hybrid shifts."""
import argparse, copy, os, shutil, statistics as st, subprocess
from pathlib import Path
import numpy as np
import diagnose_lf_joint_gap as d

ROOT=d.ROOT; SOURCE=ROOT/'build/epi-tree-screen/20261014'
OUT=ROOT/'build/lf-prepared-shading/20261014'
SHADER='shaders/ReSTIRPathTracing/LFShift.slang'

def prepare():
    if (OUT/'manifest.json').exists():return
    m=d.read(SOURCE/'manifest.json')
    for rel,h in m['runtimeHashes'].items():assert d.sha(SOURCE/'runtime'/rel)==h,rel
    assert d.sha(OUT/'baseline.slang')==d.sha(SOURCE/'runtime'/SHADER)
    shutil.copytree(SOURCE/'runtime',OUT/'runtime',ignore=d.j.b.IGNORE)
    shutil.copy2(SOURCE/'worker.py',OUT/'worker.py')
    shutil.copy2(ROOT/'Source/Modules/ReSTIRPathTracing/LFShift.slang',OUT/'prepared.slang')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    d.write(OUT/'manifest.json',dict(status='prepared',source=str(SOURCE),matchedPTRun=False,
        runtimeHashes=m['runtimeHashes'],baselineSHA256=d.sha(OUT/'baseline.slang'),preparedSHA256=d.sha(OUT/'prepared.slang')))

def config(case,phase):
    c=copy.deepcopy(d.read(SOURCE/'quality/trees-4-0/settings.json'))
    c.update(phase=phase,seeds=d.SEEDS if case=='native' else d.SEEDS[:2])
    lf=c['options']['lightFieldOptions']
    lf.update(neighborDiagnosticSamples=8192 if phase=='quality' else 0,
        measureReuseSuccess=phase=='quality',profileReuseStages=phase=='profile')
    if phase=='profile':c['seeds']=[]
    if case!='native':c['dimensions']=[144,256]
    if case=='gaussian':lf['filter']='Gaussian'
    if case=='reconnection':c['options']['reSTIRPathTracingOptions']['shiftMapping']='Reconnection'
    if case=='glass':c['scene']=str(ROOT/'data/light_field/validation_glass.pyscene')
    return c

def launch(kind,case,phase,repeat=0):
    label=f'{case}/{phase}/{kind}-{repeat}';f=OUT/label;c=config(case,phase)
    if (f/'completion.json').exists():assert d.read(f/'settings.json')==c;return f
    assert not f.exists(),f
    assert shutil.disk_usage(OUT).free>10*(1<<30)
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),'another GPU process is running'
    shutil.copy2(OUT/(kind+'.slang'),OUT/'runtime'/SHADER)
    f.mkdir(parents=True);d.write(f/'settings.json',c);d.write(f/'shader-hash.json',dict(sha256=d.sha(OUT/'runtime'/SHADER)))
    d.write(OUT/'progress.json',dict(active=label));print('START',label,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(f),LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    with (f/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    assert p.returncode==0 and (f/'completion.json').exists(),f
    assert '(Error)' not in (f/'process.log').read_text(errors='replace')
    d.j.b.subset(d.read(f/'effective-properties.json'),{k:v for k,v in c['options'].items() if k!='fixedSeed'})
    print('DONE',label,flush=True);return f

def compare(case):
    a=OUT/f'{case}/quality/baseline-0';b=OUT/f'{case}/quality/prepared-0';rows=[]
    for x,y in zip(d.read(a/'samples.json'),d.read(b/'samples.json')):
        assert x['seed']==y['seed']
        ix=d.rgb(a/x['image']);iy=d.rgb(b/y['image'])
        assert np.isfinite(ix).all() and np.isfinite(iy).all()
        r=dict(seed=x['seed'],imageBitwise=np.array_equal(ix.view('u1'),iy.view('u1')),
            maxAbsDifference=float(np.max(abs(ix-iy))),banksBitwise=x['sidecarHashes']==y['sidecarHashes'],
            neighborsBitwise=(a/Path(x['neighbors']['path']).name).read_bytes()==(b/Path(y['neighbors']['path']).name).read_bytes())
        rows.append(r)
    d.write(OUT/f'{case}/parity.json',rows)
    assert len(rows)==(8 if case=='native' else 2)
    assert all(r['imageBitwise'] and r['banksBitwise'] and r['neighborsBitwise'] for r in rows),(case,rows)
    print('PARITY',case,len(rows),'PASS',flush=True)

def report():
    rows=[]
    for kind in ['baseline','prepared']:
        samples=[];stages=[]
        for rep in [0,1]:
            f=OUT/f'native/profile/{kind}-{rep}';w=d.read(f/'wall-times.json');p=d.read(f/'profile.json')
            assert p['frame_count']==32
            samples.append(st.median(w['beforeMs']+w['afterMs']))
            stages.append({k:st.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')})
        g={k:st.mean(s[k] for s in stages) for k in stages[0]}
        rows.append(dict(kind=kind,frameMs=st.mean(samples),processMedians=samples,gpuMs=g,
            shiftMs=next(v for k,v in g.items() if k.endswith('/LF path shifts/gpu_time'))))
    checks={case:d.read(OUT/f'{case}/parity.json') for case in ['point','gaussian','reconnection','glass','native']}
    assert all(r['imageBitwise'] and r['banksBitwise'] and r['neighborsBitwise'] for c in checks.values() for r in c)
    refPath=Path(d.read(SOURCE/'manifest.json')['reference']);ref=np.load(refPath).astype('f8');eps=.01*ref.mean()
    errors=[];f=OUT/'native/quality/prepared-0';archived=SOURCE/'quality/trees-4-0'
    old=d.read(archived/'samples.json')[:4]
    for i,r in enumerate(d.read(f/'samples.json')):
        image=d.rgb(f/r['image'])
        if i<4:
            assert r['seed']==old[i]['seed']
            assert np.array_equal(image.view('u1'),d.rgb(archived/old[i]['image']).view('u1'))
        assert r['statistics']['freshPaths']==4*11059200
        assert r['statistics']['neighborAcceptedSlots']==199065600
        err=image.astype('f8')-ref
        errors.append(dict(seed=r['seed'],RMSE=float(np.sqrt(np.mean(err**2))),relRMSE=float(np.sqrt(np.mean((err/(ref+eps))**2))),MAPE=float(np.mean(abs(err)/(ref+eps)))))
    errorMean={k:st.mean(e[k] for e in errors) for k in ['RMSE','relRMSE','MAPE']}
    for r in rows:r['timeError']={k:r['frameMs']*st.mean(e[k]**2 for e in errors) for k in errorMean}
    result=dict(timings=rows,validation=checks,errorMean=errorMean,errors=errors,reference=str(refPath),referenceSHA256=d.sha(refPath),
        frameReduction=1-rows[1]['frameMs']/rows[0]['frameMs'],shiftReduction=1-rows[1]['shiftMs']/rows[0]['shiftMs'],matchedPTRun=False)
    d.write(OUT/'results.json',result)
    lines=['# LF prepared primary shading experiment','',
        'Native Cornell 1440x2560, four initial RIS trees, full sampling, Point, Hybrid, three rounds, six neighbours, uniform EPI eight bins/three rows. Primary emission separate, DI reused, temporal off. Isolated renderer changes only LFShift.slang.','',
        '| Variant | Frame ms | Shift GPU ms | Process frame medians ms |','|---|---:|---:|---|']
    for r in rows:lines.append(f"| {r['kind']} | {r['frameMs']:.3f} | {r['shiftMs']:.3f} | {r['processMedians']} |")
    lines+=['',f"Frame reduction: {100*result['frameReduction']:.2f}%; shift reduction: {100*result['shiftReduction']:.2f}%.",'',
        '## Validation','',
        'Eight native seeds have bitwise-identical decoded float32 RGB images, complete final reservoir/emission hashes and sampled neighbour IDs across all rounds. The first four native images also match the earlier four-tree screen bitwise. Two small seeds per case pass the same checks for Point Hybrid, Gaussian Hybrid, Point Reconnection and Point Hybrid glass. Fresh-tree and accepted-neighbour counters match the intended configuration.','',
        'The fast path requires a nominal point ray in the current camera, a triangle primary hit, Hybrid shifting and reconnection vertex length one. It reuses the existing prepared shading data and avoids the second preparation. Replayed prefixes, misses, other geometry, filtered samples and previous-camera queries retain the general path. It allocates no persistent cache.','',
        '| Variant | RMSE | relRMSE | MAPE % | t RMSE squared | t relRMSE squared | t MAPE squared |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        e=errorMean;t=r['timeError']
        lines.append(f"| {r['kind']} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
    lines+=['','Frame time averages two fresh-process medians in reversed baseline/variant order. Each process records 32 profiler-off fenced wall frames and separately 32 GPU timestamp records. Captures, hashes and statistics readback are untimed. GPU scopes are instrumented and do not exactly sum to wall time.','',
        'Errors use all physical LF channels against the existing 16,384-SPP Point reference; epsilon=.01*mean(reference). Time-error is frame milliseconds times mean squared per-seed error (MAPE as a fraction). Eight seeds are replay validation, not held-out quality tuning. No matched PT was run. This validates equivalence on the tested cases, not general unbiasedness or all scene geometry.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('RESULT',rows[0]['frameMs'],rows[1]['frameMs'],rows[0]['shiftMs'],rows[1]['shiftMs'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['small','native','profile','report']);args=p.parse_args()
    prepare()
    try:
        if args.phase in ['small','native']:
            for case in (['point','gaussian','reconnection','glass'] if args.phase=='small' else ['native']):
                for kind in ['baseline','prepared']:launch(kind,case,'quality')
                compare(case)
        elif args.phase=='profile':
            for rep,order in enumerate([['baseline','prepared'],['prepared','baseline']]):
                for kind in order:launch(kind,'native','profile',rep)
            report()
        else:report()
    finally:shutil.copy2(OUT/'baseline.slang',OUT/'runtime'/SHADER)

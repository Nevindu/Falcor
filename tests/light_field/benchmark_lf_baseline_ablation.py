"""Frozen Continuous/Point Cornell baseline ablation. Explicit invocation only.

Runs EPI and gated disk at four baseline scales, with independent references,
matched-frame PT and separate diagnostic captures. Never edits production files.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess
import time
import traceback

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/lf-baseline-ablation/20261021-continuous'
DEPLOY = ROOT / 'build/windows-ninja-msvc/bin/Release'
HISTORY = ROOT / 'build/lf-current-equal-time/20261014'
OLDREF = ROOT / 'build/lf-singleview-disk/20261013/campaign-v2'
SCALES = {'full': 1., 'half': .5, 'quarter': .25, 'near-zero': 1./65536}
SEEDS = [27182819 + 104729*i for i in range(8)]
METRICS = ('RMSE', 'relRMSE', 'MAPE')
IGNORE = shutil.ignore_patterns('*.log', '*.pdb', '*.lib', '*.exp', '*.pyc', '__pycache__', '.shadercache')


def read(p): return json.loads(Path(p).read_text())
def write(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str)+'\n')
    os.replace(tmp, p)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def rgb(p):
    with OpenEXR.File(str(p)) as f:
        ch = f.channels()
        a = ch.get('RGB', ch.get('RGBA'))
        x = a.pixels[..., :3].copy() if a is not None else np.stack([ch[c].pixels for c in 'RGB'], -1)
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() > 0, p
    return x
def status(message, **kw):
    print(message, flush=True)
    write(OUT/'progress.json', dict(message=message, utc=datetime.now(timezone.utc).isoformat(), **kw))
def subset(actual, expected, path=''):
    for k, v in expected.items():
        if k == 'fixedSeed': continue
        if isinstance(v, dict): subset(actual[k], v, path+k+'.')
        else: assert actual[k] == v, (path+k, actual.get(k), v)
def idle():
    r = subprocess.run(['powershell', '-NoProfile', '-Command',
        '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
    assert not r.stdout.strip(), 'Another renderer is active: '+r.stdout
def hashes(folder):
    return {str(p.relative_to(folder)): sha(p) for p in folder.rglob('*')
            if p.is_file() and p.suffix.lower() in ('.dll','.exe','.slang','.slangh','.py','.json')}


def prepare():
    if (OUT/'manifest.json').exists(): return
    idle()
    OUT.mkdir(parents=True, exist_ok=False)
    assert shutil.disk_usage(OUT).free > 25*2**30
    status('Freezing current runtime and Continuous-mode camera configuration')
    shutil.copytree(DEPLOY, OUT/'runtime', ignore=IGNORE)
    for folder in ('Source/Modules/ReSTIRPathTracing','Source/RenderPasses/PathTracer'):
        shutil.copytree(ROOT/folder, OUT/'source'/folder, ignore=IGNORE)
    for rel in ['Source/Falcor/Core/API/GpuTimer.cpp','Source/Falcor/Core/API/GpuTimer.h']:
        dest=OUT/'source'/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(ROOT/rel,dest)
    base = read(HISTORY/'configs.json')
    scene = Path(base['epi']['scene'])
    shutil.copy2(scene, OUT/'cornell_box.pyscene')
    source_profile = Path(base['epi']['options']['lightFieldOptions']['calibrationProfile'])
    profile = read(source_profile)
    profiles={}
    configs={}
    for level,scale in SCALES.items():
        p=copy.deepcopy(profile)
        p['camera']['viewSpacing'] = profile['camera']['viewSpacing']*scale
        p['camera']['totalBaseline'] = p['optics']['viewCount']*p['camera']['viewSpacing']
        if level!='full':
            p['profileId'] = profile['profileId']+'-baseline-'+level
            p['provenance'].update(baselineScale=scale, originalProfileSHA256=sha(source_profile))
            # The benchmark consumes camera/optical fields. Do not retain a stale digest.
            p.pop('integrity',None)
        write(OUT/f'profiles/{level}.json',p)
        profiles[level]=dict(scale=scale, spacing=p['camera']['viewSpacing'],
            continuousBaseline=p['camera']['totalBaseline'], nominalCenterBaseline=65*p['camera']['viewSpacing'],
            sha256=sha(OUT/f'profiles/{level}.json'))
        for arm in ['epi','disk','pt']:
            c=copy.deepcopy(base[arm]); c.update(scene=str(OUT/'cornell_box.pyscene'),seeds=SEEDS,
                phase='quality',validationCapture=False)
            lf=c['options']['lightFieldOptions']
            lf.update(calibrationProfile=str(OUT/f'profiles/{level}.json'),interlacedViewMode='Continuous',
                filter='Point',rounds=2,profileReuseStages=False,neighborDiagnosticSamples=0,
                measureReuseSuccess=False,repurposing=False,primarySampling='Independent')
            if arm!='pt': c['options']['samplesPerPixel']=4
            else:
                c['options']['samplesPerPixel']=20
                lf.update(neighbors='None',rounds=1,separatePrimaryEmission=False)
            configs[level+'/'+arm]=c
    write(OUT/'configs.json',configs)
    worker=(ROOT/'tests/light_field/render_lf_singleview_disk.py').read_text()
    from profile_lf_singleview_disk import PROTOCOL
    worker=worker.replace("if cfg['phase'] == 'timing':", PROTOCOL.replace('CAPTURE_CODE',
        "save('validation.json',dict(image=capture('validation')))"))
    # Profiling can optionally use a batched-frame cadence; benchmark frame timing remains fenced.
    worker=worker.replace("m.profiler.enabled = True", "m.profiler.enabled = True")
    (OUT/'worker.py').write_text(worker)
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    write(OUT/'manifest.json',dict(status='prepared',createdUTC=datetime.now(timezone.utc).isoformat(),
        mode='Continuous',filter='Point',levels=profiles,seeds=SEEDS,
        camera=read(HISTORY/'two-round-confirmation/validation/epi/configuration.json')['camera'],
        settings='Native Cornell 1440x2560; 4 trees; 2 rounds; 6 proposal slots; Hybrid; full sampling; '
            'temporal OFF; primary emission separate, DI reused; EPI uniform 8 bins x 3 rows, angularRadius4; '
            'gated SingleView disk radius8, normal dot>=.5, relative radial depth<.1, no refill.',
        runtimeHashes=hashes(OUT/'runtime'),sourceHashes=hashes(OUT/'source'),
        controllerSHA256=sha(Path(__file__)),workerSHA256=sha(OUT/'worker.py'),
        reference='Per-baseline 16384 SPP from two independent 8192 halves, extend if needed. Full reference reused only after native PT replay.',
        timing='3 rotated processes before and after quality; 2s preconditioning,24warmup,16fenced profiler-OFF frames. Median of six process medians. Separate PT match for each selector, adjacent SPP shown.',
        metrics='Physical subpixel full illumination. epsilon=.01*mean(reference). Both ms*mean(per-seed E squared) and ms*(mean per-seed E)^2. 20000 paired-seed bootstrap draws; excludes timing/reference uncertainty.',
        initialFreeBytes=shutil.disk_usage(OUT).free))


def config(level,arm,phase='quality',spp=None,seeds=None,rounds=None,diagnostic=False):
    c=copy.deepcopy(read(OUT/'configs.json')[level+'/'+arm]);c.update(phase=phase,seeds=SEEDS if seeds is None else seeds)
    if spp is not None:c['options']['samplesPerPixel']=spp
    lf=c['options']['lightFieldOptions']
    if rounds is not None:lf['rounds']=rounds
    if diagnostic:lf.update(neighborDiagnosticSamples=8192,measureReuseSuccess=True)
    if phase=='profile':lf.update(profileReuseStages=True);c['validationCapture']=True
    return c


def launch(label,c,runtime=None):
    folder=OUT/label
    if (folder/'completion.json').exists():
        assert read(folder/'settings.json')==c,label
        return folder
    assert not folder.exists(), 'Inspect incomplete process before resuming: '+str(folder)
    idle(); assert shutil.disk_usage(OUT).free > 8*2**30
    folder.mkdir(parents=True);write(folder/'settings.json',c)
    status('Running '+label,active=label)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME','FALCOR_'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),
        FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    start=time.perf_counter()
    with (folder/'process.log').open('w') as log:
        p=subprocess.run([str((runtime or OUT/'runtime')/'Mogwai.exe'),'--headless','--device-type','d3d12',
            '--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
    write(folder/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    observed=read(folder/'configuration.json');m=read(OUT/'manifest.json')
    assert observed['camera']==m['camera'] and observed['dimensions']==[1440,2560],folder
    subset(read(folder/'effective-properties.json'),c['options'])
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),folder
    if c['phase']=='timing':
        t=read(folder/'timing.json');assert len(t['samplesMs'])==16 and not t['profilerEnabled']
    return folder


def validate():
    if (OUT/'validation.json').exists():assert read(OUT/'validation.json')['passed'];return
    checks=[]
    for arm,spp,old in [('epi',None,HISTORY/'two-round-confirmation/validation/epi'),
                        ('pt',14,OLDREF/'quality/pt-14')]:
        f=launch('validation/full-'+arm,config('full',arm,spp=spp,seeds=[100000,204729,100000]))
        rows=read(f/'samples.json');a=rgb(f/rows[0]['image']);b=rgb(f/rows[2]['image'])
        historical=read(old/'samples.json')[0]
        assert np.array_equal(a.view('u4'),rgb(old/historical['image']).view('u4')),arm+' historical differs'
        assert np.array_equal(a,b) and not np.array_equal(a,rgb(f/rows[1]['image']))
        checks.append(dict(arm=arm,nativeHistoricalBitwise=True,deterministicReplay=True))
    # Every altered camera must survive a native finite-image and deterministic replay test.
    for level in SCALES:
        for arm in ['epi','disk']:
            if level=='full' and arm=='epi':continue
            f=launch('validation/'+level+'-'+arm,config(level,arm,seeds=[100000,100000]))
            rows=read(f/'samples.json');assert np.array_equal(rgb(f/rows[0]['image']),rgb(f/rows[1]['image']))
            checks.append(dict(level=level,arm=arm,finite=True,deterministicReplay=True))
    write(OUT/'validation.json',dict(passed=True,checks=checks))


def reference(level):
    f=OUT/f'references/{level}'
    if (f/'metadata.json').exists():return
    f.mkdir(parents=True,exist_ok=True)
    if level=='full':
        assert read(OUT/'validation.json')['passed']
        old=read(OLDREF/'reference.json');src=OLDREF/'reference-16384spp.npy'
        assert sha(src)==old['sha256']
        shutil.copy2(src,f/'reference.npy')
        write(f/'metadata.json',dict(spp=old['spp'],path=str(f/'reference.npy'),sha256=sha(f/'reference.npy'),
            noise=old['noise'],provenance=str(OLDREF/'reference.json'),nativePTReplayBitwise=True))
        return
    halves=[]
    for half in range(2):
        c=config(level,'pt','reference',spp=64,seeds=[50000000+half*100000000+1000003*i for i in range(128)])
        d=launch(f'references/{level}/half-{half}',c)
        halves.append(rgb(d/read(d/'reference.json')['image']).astype('f8'))
    ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2
    eps=.01*ref.mean();denom=ref+eps
    metrics=dict(rmse_subpixel=float(np.sqrt(np.mean(noise*noise))),
        relrmse_subpixel=float(np.sqrt(np.mean((noise/denom)**2))),
        mape_subpixel=float(np.mean(abs(noise)/denom)))
    np.save(f/'reference.npy',ref)
    write(f/'metadata.json',dict(spp=16384,path=str(f/'reference.npy'),sha256=sha(f/'reference.npy'),noise=metrics,
        estimator='A,B independent 8192-SPP averages; R=(A+B)/2; noise=(A-B)/2',epsilon=float(eps)))


def timer(level,arm,block,i,spp=None):
    name=arm if spp is None else f'pt{spp}'
    f=launch(f'{level}/timing/{block}/{name}-{i}',config(level,arm,'timing',spp,seeds=[]))
    return st.median(read(f/'timing.json')['samplesMs'])
def timing(level,arm,block,spp=None):
    med=[timer(level,arm,block,i,spp) for i in range(3)]
    return dict(ms=st.median(med),processMedians=med)
def quality(level,arm,spp=None):
    name=arm if spp is None else f'pt{spp}'
    return launch(f'{level}/quality/{name}',config(level,arm,spp=spp,seeds=SEEDS+[SEEDS[0]]))


def run_level(level):
    if (OUT/level/'matching.json').exists():return
    for i in range(3):
        for arm in (['epi','disk'] if i%2==0 else ['disk','epi']):timer(level,arm,'pre',i)
    pre={a:timing(level,a,'pre') for a in ['epi','disk']}
    pp={20:timing(level,'pt','pre',20)};initial={}
    for arm in ['epi','disk']:
        n=max(1,int(20*pre[arm]['ms']/pp[20]['ms']))
        for _ in range(24):
            for z in [n,n+1]:
                if z not in pp:pp[z]=timing(level,'pt','pre',z)
            if pp[n]['ms']<=pre[arm]['ms']<pp[n+1]['ms']:break
            n+=1 if pp[n+1]['ms']<=pre[arm]['ms'] else -1
            assert 1<=n<=128
        else:raise RuntimeError('PT pre bracket unstable')
        initial[arm]=n
    write(OUT/level/'pre-match.json',dict(reuse=pre,pt=pp,initial=initial))
    for arm in ['epi','disk']:quality(level,arm)
    counts=sorted({n+k for n in initial.values() for k in [0,1]})
    for n in counts:quality(level,'pt',n)
    jobs=[('epi',None),('disk',None)]+[('pt',n) for n in counts]
    for i in range(3):
        order=jobs[i:]+jobs[:i]
        if i==1:order=order[::-1]
        for arm,n in order:timer(level,arm,'post',i,n)
    post={a:timing(level,a,'post') for a in ['epi','disk']}
    pq={n:timing(level,'pt','post',n) for n in counts};matched={}
    for arm in ['epi','disk']:
        n=initial[arm]
        for _ in range(24):
            for z in [n,n+1]:
                if z not in pp:pp[z]=timing(level,'pt','pre',z)
                if z not in pq:pq[z]=timing(level,'pt','post',z)
            fits=lambda z:pp[z]['ms']<=pre[arm]['ms'] and pq[z]['ms']<=post[arm]['ms']
            if not fits(n):n-=1;continue
            if fits(n+1):n+=1;continue
            break
        else:raise RuntimeError('PT final bracket unstable')
        for z in [n,n+1]:quality(level,'pt',z)
        matched[arm]=dict(ptSPP=n,before=pre[arm],after=post[arm],ptBefore=pp[n],ptAfter=pq[n],
            adjacentBefore=pp[n+1],adjacentAfter=pq[n+1],
            boundaryStable=pp[n+1]['ms']>pre[arm]['ms'] and pq[n+1]['ms']>post[arm]['ms'])
    write(OUT/level/'matching.json',matched)
    analyze_level(level)


def score_folder(folder,ref):
    rows=read(folder/'samples.json');assert len(rows)==9
    assert np.array_equal(rgb(folder/rows[0]['image']),rgb(folder/rows[-1]['image']))
    eps=.01*ref.mean();denom=ref+eps;result=[]
    for row in rows[:-1]:
        im=rgb(folder/row['image']).astype('f8');err=im-ref
        result.append(dict(seed=row['seed'],RMSE=float(np.sqrt(np.mean(err*err))),
            relRMSE=float(np.sqrt(np.mean((err/denom)**2))),MAPE=float(np.mean(abs(err)/denom))))
    return result


def analyze_level(level):
    refmeta=read(OUT/f'references/{level}/metadata.json');ref=np.load(refmeta['path']).astype('f8')
    assert sha(refmeta['path'])==refmeta['sha256']
    matching=read(OUT/level/'matching.json');rows={}
    for a,m in matching.items():
        for name,pre,post in [(a,m['before'],m['after']),(f"pt{m['ptSPP']}",m['ptBefore'],m['ptAfter']),
                              (f"pt{m['ptSPP']+1}",m['adjacentBefore'],m['adjacentAfter'])]:
            if name in rows:continue
            times=pre['processMedians']+post['processMedians'];t=st.median(times)
            e=score_folder(OUT/level/'quality'/name,ref)
            rows[name]=dict(frameMs=t,processMedians=times,errors=e,
                mean={k:st.mean(x[k] for x in e) for k in METRICS},
                timeMeanSquare={k:t*st.mean(x[k]**2 for x in e) for k in METRICS},
                timeSquareMean={k:t*st.mean(x[k] for x in e)**2 for k in METRICS},
                processCV=st.stdev(times)/st.mean(times),prePostDrift=post['ms']/pre['ms']-1)
    ids=np.random.default_rng(20261021).integers(0,8,(20000,8))
    def compare(a,b):
        r={}
        for k in METRICS:
            av=np.array([x[k] for x in rows[a]['errors']]);bv=np.array([x[k] for x in rows[b]['errors']])
            r[k]=dict(errorRatio=float(av.mean()/bv.mean()),
                squaredErrorRatio=float(np.mean(av**2)/np.mean(bv**2)),
                pairedMSE95=np.quantile((av[ids]**2).mean(1)/(bv[ids]**2).mean(1),[.025,.975]).tolist(),
                timeErrorRatio=rows[a]['timeMeanSquare'][k]/rows[b]['timeMeanSquare'][k],
                lowerErrorSeeds=int((av<bv).sum()))
        return r
    comps={a:compare(a,f"pt{m['ptSPP']}") for a,m in matching.items()}
    comps['epi_vs_disk']=compare('epi','disk')
    gate={k:refmeta['noise'][{'RMSE':'rmse_subpixel','relRMSE':'relrmse_subpixel','MAPE':'mape_subpixel'}[k]]/
          min(r['mean'][k] for r in rows.values()) for k in METRICS}
    write(OUT/level/'results.json',dict(level=level,rows=rows,comparisons=comps,matching=matching,
        reference=refmeta,referenceNoiseFraction=gate,referencePasses5Percent=all(v<=.05 for v in gate.values())))
    report()


def report():
    collected={s:read(OUT/s/'results.json') for s in SCALES if (OUT/s/'results.json').exists()}
    write(OUT/'results.json',collected)
    lines=['# Continuous Point LF baseline ablation','',read(OUT/'manifest.json')['settings'],'',
        'Matched-frame comparisons; eight independent seeds. Each spacing has its own PT reference. '
        'Near-zero retains the LF estimator and is not ordinary single-view RGB.','',
        '| Spacing | Method | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t (mean RMSE)² | t mean(relRMSE²) | t (mean relRMSE)² |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for level,data in collected.items():
        for name,r in data['rows'].items():
            e=r['mean'];a=r['timeMeanSquare'];b=r['timeSquareMean']
            lines.append(f"| {level} | {name} | {r['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {a['RMSE']:.6f} | {b['RMSE']:.6f} | {a['relRMSE']:.6f} | {b['relRMSE']:.6f} |")
    lines+=['','Time uses milliseconds; MAPE time-error uses the fractional error. All metrics and both time-error conventions, '
        'paired 95% intervals, timing variation, adjacent PT counts and reference-noise estimates are in results.json.',
        '',f'Completed main comparisons: {len(collected)}/4. Diagnostics and verified stage profiles are separate.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','validate','references','main','analyze'])
    args=parser.parse_args();prepare()
    if args.phase=='prepare':return
    if args.phase=='analyze':
        for s in SCALES:
            if (OUT/s/'matching.json').exists():analyze_level(s)
        return
    validate()
    if args.phase=='validate':return
    for s in SCALES:reference(s)
    if args.phase=='references':return
    for s in SCALES:run_level(s)
    status('Main comparisons complete; reuse diagnostics and verified stage profiles remain')


if __name__=='__main__':
    try:main()
    except Exception:
        status('Campaign stopped for inspection',traceback=traceback.format_exc())
        raise

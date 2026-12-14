"""Controlled native Point LF / single-view DI-policy matched-frame campaign.

No production renderer edits. Reuses compatible archived references after native
PT replay validation. Diagnostic shader copies export separate DI outside timing.
"""
import argparse
import copy
from datetime import datetime, timezone
import difflib
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess
import time
import traceback

import numpy as np
from single_view_equal_time import read, write, sha, files, rgb, subset, IGNORE

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'build/di-policy-equal-time/20261013'
LF = ROOT / 'build/lf-singleview-disk/20261013/campaign-v2'
SV = ROOT / 'build/single-view-separate-di-1tree/20261013'
SV_HIGH = ROOT / 'build/single-view-restir-accumulated/20261012-cornell-5s'
ANCHOR = ROOT / 'build/lf-anchor-rgb-shift/20261013/campaign-v2'
SEEDS = [100000 + 104729*i for i in range(8)]
ARMS = ['lf-inside', 'lf-separate', 'sv-inside', 'sv-separate']
METRICS = ['RMSE', 'relRMSE', 'MAPE']


def progress(message, **extra):
    print(message, flush=True)
    write(OUT/'progress.json', dict(message=message, utc=datetime.now(timezone.utc).isoformat(), **extra))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'manifest.json').exists():
        assert sha(Path(__file__)) == read(OUT/'manifest.json')['controllerSHA256']
        return
    assert shutil.disk_usage(OUT).free > 20*(1 << 30)
    progress('Freezing renderer, workers, settings and reference provenance')
    shutil.copytree(ROOT/'build/windows-ninja-msvc/bin/Release', OUT/'runtime', ignore=IGNORE)
    shutil.copytree(ROOT/'Source', OUT/'source', ignore=IGNORE)
    for source, name in [(HERE/'render_lf_singleview_disk.py','lf-worker.py'),
                         (HERE/'render_single_view_equal_time.py','sv-worker.py'),
                         (LF/'cornell_box.pyscene','cornell_box.pyscene'),
                         (LF/'calibration.json','calibration.json'),
                         (Path(__file__),Path(__file__).name)]:
        shutil.copy2(source, OUT/name)
    plan = read(SV/'SINGLE_VIEW_RESTIR_EQUAL_TIME_PLAN.json')
    configs = {}
    for arm in ARMS:
        inside = arm.endswith('inside')
        if arm.startswith('lf'):
            cfg = read(ANCHOR/'quality/baseline/settings.json')
            cfg['options']['lightFieldOptions']['calibrationProfile'] = str(OUT/'calibration.json')
        else:
            opt = copy.deepcopy(plan['commonPathTracerOptions'])
            opt.update(samplesPerPixel=1, fixedSeed=900000, useReSTIRPT=True,
                       reSTIRPathTracingOptions=copy.deepcopy(plan['reSTIRPathTracingOptions']))
            opt['reSTIRPathTracingOptions']['useDecoupledShading'] = True
            cfg = dict(options=opt, camera=plan['camera'], vbufferOptions=plan['vbufferOptions'],
                       dimensions=plan['dimensions'], streaming=False, preconditioningSeconds=2)
        cfg.update(phase='quality', method='reuse', seeds=SEEDS, scene=str(OUT/'cornell_box.pyscene'))
        cfg['options']['reSTIRPathTracingOptions']['sampleDI'] = inside
        configs[arm] = cfg
    for kind in ('lf','sv'):
        cfg = copy.deepcopy(configs[kind+'-separate'])
        cfg['method'] = 'pt'
        cfg['options']['useReSTIRPT'] = False
        if kind == 'lf':
            cfg['options']['lightFieldOptions'].update(neighbors='None', rounds=1, randomDiskGeometry='None',
                randomDiskSampling='Distinct', cachePointPrimaryHits=False)
        configs[kind+'-pt'] = cfg
    write(OUT/'configs.json', configs)
    refs = dict(lf=dict(path=str(LF/'reference-16384spp.npy'), spp=16384,
                       noise=dict(zip(METRICS[:2], [read(LF/'reference.json')['noise'][k]
                           for k in ('rmse_subpixel','relrmse_subpixel')]))),
                sv=dict(path=str(SV_HIGH/'reference/1048576/reference.npy'), spp=1048576,
                        halves=[str(SV_HIGH/f'reference/1048576/half{i}.npy') for i in range(2)]))
    for r in refs.values():
        r['sha256'] = sha(Path(r['path']))
        r['halfHashes'] = {p:sha(Path(p)) for p in r.get('halves',[])}
    write(OUT/'references.json', refs)
    frozen = {str(p.relative_to(OUT)):sha(p) for name in ('runtime','source') for p in files(OUT/name)}
    for name in ('configs.json','references.json','lf-worker.py','sv-worker.py','cornell_box.pyscene','calibration.json'):
        frozen[name] = sha(OUT/name)
    write(OUT/'manifest.json', dict(status='prepared', controllerSHA256=sha(Path(__file__)),
        frozenHashes=frozen, seeds=SEEDS, initialFreeBytes=shutil.disk_usage(OUT).free,
        settings='Cornell native 1440x2560, Point/center primary, 1 tree, 3 rounds, 6 gated disk proposals, radius 10, Reconnection, temporal OFF, LF repurposing OFF; SV decoupled shading ON.',
        timing='Per process: 2s preconditioning, 24 warmups, 16 fenced frames. Three rotating processes per setting before and after quality. Profiler/readback/capture excluded.',
        quality='Eight independent raw frames; per-channel full images, direct illumination always retained.',
        timeError='ms * mean(per-seed metric squared); MAPE fractional and its time product is heuristic.',
        provenance='Production binaries and shaders copied without modifications. Separate diagnostic runtime exports DI only; never timed.'))


def config(arm, phase='quality', spp=None, seeds=None):
    key = arm.split('-pt')[0]+'-pt' if '-pt' in arm else arm
    cfg = copy.deepcopy(read(OUT/'configs.json')[key])
    cfg.update(phase=phase, seeds=SEEDS if seeds is None else seeds)
    if spp is not None: cfg['options']['samplesPerPixel'] = spp
    return cfg


def launch(label, cfg, kind, diagnostic=False):
    folder = OUT/label
    if not (folder/'completion.json').exists():
        assert not folder.exists(), f'Incomplete worker retained: {folder}'
        assert shutil.disk_usage(OUT).free > 8*(1 << 30)
        busy = subprocess.run(['powershell','-NoProfile','-Command',
            '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
        assert not busy.stdout.strip(), 'Another renderer is active'
        folder.mkdir(parents=True)
        write(folder/'settings.json', cfg)
        prefix = 'LF_EQUAL_TIME' if kind == 'lf' else 'SV_EQUAL_TIME'
        env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
        env.update({prefix+'_OUTPUT':str(folder), prefix+'_SETTINGS':str(folder/'settings.json'),
                    'FALCOR_DEVMODE':'0','PYTHONDONTWRITEBYTECODE':'1'})
        progress('Running '+label, active=label)
        start=time.monotonic()
        runtime=OUT/('di-runtime' if diagnostic else 'runtime')
        with (folder/'process.log').open('w') as log:
            result=subprocess.run([str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12',
                '--script',str(OUT/(kind+'-worker.py'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        write(folder/'process-result.json',dict(code=result.returncode, seconds=time.monotonic()-start))
        assert result.returncode==0 and (folder/'completion.json').exists(), folder
    assert read(folder/'settings.json')==cfg
    subset(read(folder/'effective-properties.json'), {k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
    state=read(folder/'configuration.json')
    subset(state,dict(dimensions=[1440,2560],scene=cfg['scene'],accumulation='None',profilerEnabled=False))
    assert read(folder/'device.json')['api']=='Direct3D 12'
    if kind=='sv':
        subset(state['camera'],cfg['camera'])
        subset(read(folder/'vbuffer-properties.json'),cfg['vbufferOptions'])
    else:
        assert state['camera']==read(LF/'quality/gated-1/configuration.json')['camera']
    log=(folder/'process.log').read_text(errors='replace')
    assert '(Error)' not in log and 'Traceback (most recent call last)' not in log, folder
    if cfg['phase']=='timing':
        t=read(folder/'timing.json')
        assert len(t['samplesMs'])==16 and t['warmupTrials']==24 and t['preconditioningSeconds']==2
    else:
        assert [x['seed'] for x in read(folder/'samples.json')]==cfg['seeds']
    return folder


def first_image(folder):
    return rgb(folder/read(folder/'samples.json')[0]['image'],[1440,2560])


def validate():
    if (OUT/'validation.json').exists(): return
    checks=[]
    for kind,spp,historical in [('lf',14,LF/'quality/pt-14'),
        ('sv',21,ROOT/'build/single-view-restir-equal-time/20261012-cornell/timing-v2/trees-1/quality-pt')]:
        f=launch('validation/'+kind+'-pt',config(kind+'-pt',spp=spp,seeds=[100000]),kind)
        assert np.array_equal(first_image(f),first_image(historical)), f'{kind} PT replay differs'
        checks.append(dict(kind=kind,ptSpp=spp,historical=str(historical),bitwiseEqual=True))
    f=launch('validation/lf-separate',config('lf-separate',seeds=[100000,204729,100000]),'lf')
    assert np.array_equal(first_image(f),first_image(LF/'quality/gated-1'))
    rows=read(f/'samples.json')
    assert np.array_equal(first_image(f),rgb(f/rows[-1]['image']))
    # Existing non-decoupled single-view control also checks the updated runtime.
    cfg=config('sv-separate',seeds=[100000])
    cfg['options']['reSTIRPathTracingOptions']['useDecoupledShading']=False
    f=launch('validation/sv-control',cfg,'sv')
    historical=SV/'timing-v2/trees-1/quality-reuse'
    assert np.array_equal(first_image(f),first_image(historical))
    checks.append(dict(lfSeparateReplay=True,singleViewNondecoupledReplay=True))
    write(OUT/'validation.json',dict(passed=True,checks=checks,
        referenceNote='Native PT replay matches archived reference-compatible renderer; LF separate and SV non-decoupled control replay also bitwise equal. SV high-SPP reference inherits the same center camera/PT measurement.'))


def time_setting(arm, block, repeat, spp=None):
    name=arm+(str(spp) if spp is not None else '')
    f=launch(f'timing/{block}/{name}-{repeat}',config(arm,'timing',spp=spp,seeds=[]),arm[:2])
    return float(st.median(read(f/'timing.json')['samplesMs']))


def timing(arm,block,spp=None):
    values=[time_setting(arm,block,i,spp) for i in range(3)]
    return dict(ms=st.median(values),processMedians=values,cv=st.stdev(values)/st.mean(values))


def capture_quality(arm,spp=None):
    return launch('quality/'+arm+(str(spp) if spp is not None else ''),config(arm,spp=spp),arm[:2])


def run():
    validate()
    # Rotate modality/policy order to avoid always measuring one arm later.
    for i in range(3):
        order=ARMS[i:]+ARMS[:i]
        for arm in order: time_setting(arm,'pre',i)
    before={a:timing(a,'pre') for a in ARMS}
    pt_before={k:{} for k in ('lf','sv')}
    initial={}
    for arm in ARMS:
        kind=arm[:2]
        n=14 if kind=='lf' else 18
        for _ in range(64):
            for s in (n,n+1):
                if s not in pt_before[kind]: pt_before[kind][s]=timing(kind+'-pt','pre',s)
            if pt_before[kind][n]['ms']<=before[arm]['ms']<pt_before[kind][n+1]['ms']:
                initial[arm]=n; break
            n += 1 if pt_before[kind][n+1]['ms']<=before[arm]['ms'] else -1
            assert 1<=n<128
        else: raise RuntimeError('No PT timing bracket')
    write(OUT/'pre-match.json',dict(reuse=before,pt=pt_before,selected=initial))
    for arm in ARMS: capture_quality(arm)
    for kind in ('lf','sv'):
        for n in sorted({initial[a]+d for a in ARMS if a.startswith(kind) for d in (0,1)}):
            capture_quality(kind+'-pt',n)
    jobs=[(a,None) for a in ARMS]
    for kind in ('lf','sv'):
        jobs.extend((kind+'-pt',n) for n in sorted({initial[a]+d for a in ARMS if a.startswith(kind) for d in (0,1)}))
    for i in range(3):
        order=jobs[i:]+jobs[:i]
        if i==1: order=list(reversed(order))
        for arm,spp in order: time_setting(arm,'post',i,spp)
    after={a:timing(a,'post') for a in ARMS}
    pt_after={k:{} for k in ('lf','sv')}
    matched={}
    for arm in ARMS:
        kind=arm[:2];n=initial[arm]
        # Conservative integer when the boundary moved: it must fit BOTH blocks.
        for _ in range(8):
            for s in (n,n+1):
                if s not in pt_before[kind]:pt_before[kind][s]=timing(kind+'-pt','pre',s)
                if s not in pt_after[kind]:pt_after[kind][s]=timing(kind+'-pt','post',s)
            fits=lambda s:all(pt[s]['ms']<=r[arm]['ms'] for pt,r in [(pt_before[kind],before),(pt_after[kind],after)])
            if not fits(n):n-=1;continue
            if fits(n+1):n+=1;continue
            break
        else: raise RuntimeError('Unstable timing bracket')
        for s in (n,n+1):capture_quality(kind+'-pt',s)
        matched[arm]=dict(ptSpp=n,boundaryStable=all(pt[n+1]['ms']>r[arm]['ms'] for pt,r in [(pt_before[kind],before),(pt_after[kind],after)]),
            before=before[arm],after=after[arm],ptBefore=pt_before[kind][n],ptAfter=pt_after[kind][n],
            adjacentBefore=pt_before[kind][n+1],adjacentAfter=pt_after[kind][n+1])
    write(OUT/'matching.json',matched)
    diagnose()
    analyze()


def diagnose():
    runtime=OUT/'di-runtime'
    if not runtime.exists():
        progress('Preparing isolated DI-output diagnostics; these are not timed')
        shutil.copytree(OUT/'runtime',runtime,ignore=IGNORE)
        patches=[]
        for rel,old,new in [
            ('shaders/RenderPasses/PathTracer/ResolveLightField.cs.slang',
             'return gTargetColor[id].xyz + r.integrand * r.weight;',
             'return gTargetColor[id].xyz + r.integrand * r.weight * (gLF.params.frameDim.x == 0 ? 1.f : 0.f);'),
            ('shaders/ReSTIRPathTracing/SpatialResampling.cs.slang',
             'outputColor[pixel].rgb += outColor;',
             'outputColor[pixel].rgb += outColor * (gSpatialRoundId > restirpt.numSpatialRounds ? 1.f : 0.f);')]:
            p=runtime/rel
            if not p.exists():
                found=list(runtime.rglob(Path(rel).name)); assert len(found)==1; p=found[0]
            before=p.read_text();assert before.count(old)==1
            after=before.replace(old,new);p.write_text(after)
            patches.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=rel,tofile='DI-only/'+rel))
        (OUT/'diagnostic-only.patch').write_text(''.join(patches))
    for kind in ('lf','sv'):
        launch('diagnostic/'+kind+'-di',config(kind+'-separate'),kind,diagnostic=True)


def score(image,reference,epsilon):
    delta=image.astype('f8')-reference
    relative=delta/(reference+epsilon)
    return dict(RMSE=float(np.sqrt(np.mean(delta*delta))),relRMSE=float(np.sqrt(np.mean(relative*relative))),
                MAPE=float(np.mean(abs(relative))))


def quality(folder,reference,epsilon,ms):
    per=[];mean=None;m2=None
    for i,row in enumerate(read(folder/'samples.json')):
        image=rgb(folder/row['image']).astype('f8')
        per.append(dict(seed=row['seed'],**score(image,reference,epsilon)))
        if i==0:mean=image.copy();m2=np.zeros_like(image)
        else:
            delta=image-mean;mean+=delta/(i+1);m2+=delta*(image-mean)
    metrics={k:dict(mean=st.mean(x[k] for x in per),sd=st.stdev(x[k] for x in per),
                   timeError=ms*st.mean(x[k]**2 for x in per)) for k in METRICS}
    return dict(frameMs=ms,metrics=metrics,perSeed=per,
                spatialMeanSampleVariance=float(m2.mean()/(len(per)-1)),ensembleMeanMetrics=score(mean,reference,epsilon))


def mean_ms(a,b):
    return st.median(a['processMedians']+b['processMedians'])


def variance_components(kind):
    full=OUT/'quality'/f'{kind}-separate';di=OUT/'diagnostic'/f'{kind}-di'
    rows=read(full/'samples.json');dirows=read(di/'samples.json')
    dm=im=None;dv=iv=cv=None
    for n,(a,b) in enumerate(zip(rows,dirows),1):
        assert a['seed']==b['seed']
        d=rgb(di/b['image']).astype('f8');total=rgb(full/a['image']).astype('f8');ind=total-d
        assert ind.min()>-2e-5, (kind,float(ind.min()))
        if n==1:
            dm=d.copy();im=ind.copy();dv=np.zeros_like(d);iv=np.zeros_like(d);cv=np.zeros_like(d)
        else:
            dd=d-dm;ii=ind-im;dm+=dd/n;im+=ii/n
            dv+=dd*(d-dm);iv+=ii*(ind-im);cv+=dd*(ind-im)
    direct=float(dv.mean()/(n-1));indirect=float(iv.mean()/(n-1));cross=float(2*cv.mean()/(n-1))
    return dict(seeds=n,directVariance=direct,indirectVariance=indirect,twiceCovariance=cross,
                totalVariance=direct+indirect+cross,directFraction=direct/(direct+indirect+cross),
                directRMSNoise=float(np.sqrt(direct)),scope='Separate-DI arm only; final DI contribution exported from an isolated shader copy without altering sampling.')


def analyze():
    refs=read(OUT/'references.json');matches=read(OUT/'matching.json');results={};cache={}
    for kind in ('lf','sv'):
        meta=refs[kind];assert sha(Path(meta['path']))==meta['sha256']
        ref=np.load(meta['path']);eps=.01*float(ref.mean())
        if 'halves' in meta:
            a,b=[np.load(p) for p in meta['halves']];delta=(a-b)/2
            meta['noise']={k:v for k,v in score(ref+delta,ref,eps).items() if k!='MAPE'}
            del a,b,delta
        meta['epsilon']=eps
        for arm in [a for a in ARMS if a.startswith(kind)]:
            match=matches[arm];n=match['ptSpp']
            times=[mean_ms(match['before'],match['after']),mean_ms(match['ptBefore'],match['ptAfter']),mean_ms(match['adjacentBefore'],match['adjacentAfter'])]
            rows={}
            for name,label,ms,spp in [('reuse',arm,times[0],1),('pt',kind+'-pt'+str(n),times[1],n),('adjacent',kind+'-pt'+str(n+1),times[2],n+1)]:
                if label not in cache:cache[label]=quality(OUT/'quality'/label,ref,eps,ms)
                rows[name]=copy.deepcopy(cache[label]);rows[name].update(frameMs=ms,spp=spp)
                for k in METRICS:rows[name]['metrics'][k]['timeError']=ms*st.mean(x[k]**2 for x in rows[name]['perSeed'])
            ratios={}
            for k in METRICS:
                x=rows['reuse'];y=rows['pt'];diff=[a[k]-b[k] for a,b in zip(x['perSeed'],y['perSeed'])]
                avg=st.mean(diff);ci=2.364624251*st.stdev(diff)/np.sqrt(len(diff))
                ratios[k]=dict(error=x['metrics'][k]['mean']/y['metrics'][k]['mean'],
                    timeError=x['metrics'][k]['timeError']/y['metrics'][k]['timeError'],
                    pairedDifferenceCI95=[avg-ci,avg+ci],reuseWins=sum(d<0 for d in diff))
            noise={k:meta['noise'][k]/min(r['metrics'][k]['mean'] for r in rows.values()) for k in ('RMSE','relRMSE')}
            cv=max(x['cv'] for x in match.values() if isinstance(x,dict) and 'cv' in x)
            drift=max(abs(match[b]['ms']/match[a]['ms']-1) for a,b in [('before','after'),('ptBefore','ptAfter'),('adjacentBefore','adjacentAfter')])
            results[arm]=dict(rows=rows,ratios=ratios,matching=match,referenceNoiseFractions=noise,
                referencePasses5Percent=all(v<.05 for v in noise.values()),timingMaxCV=cv,timingMaxDrift=drift,
                timingPasses5Percent=cv<=.05 and drift<=.05)
    components={kind:variance_components(kind) for kind in ('lf','sv')}
    for kind,v in components.items():
        assert abs(v['totalVariance']/results[kind+'-separate']['rows']['reuse']['spatialMeanSampleVariance']-1)<1e-8
    result=dict(arms=results,references=refs,separateDIComponents=components)
    write(OUT/'results.json',result)
    report(result)
    progress('Verifying frozen runtime, source and reference hashes')
    manifest=read(OUT/'manifest.json')
    for rel,digest in manifest['frozenHashes'].items():assert sha(OUT/rel)==digest,rel
    manifest.update(status='complete',frozenInputsUnchanged=True,finishedUTC=datetime.now(timezone.utc).isoformat())
    write(OUT/'manifest.json',manifest)
    progress('Complete',status='complete')


def report(result):
    lines=['# Controlled DI-policy matched-frame comparison','',read(OUT/'manifest.json')['settings'],'',
        'All images retain direct lighting. LF uses full per-subpixel sampling, no repurposing. Single-view decoupled shading is ON in both main arms. No accumulated comparison was run.','',
        '| Method | Trees / SPP | Frame ms | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in result['arms'].items():
        for name,a in r['rows'].items():
            label=arm if name=='reuse' else arm+': '+name+' PT'
            e=a['metrics']
            lines.append(f"| {label} | {a['spp']} | {a['frameMs']:.4f} | {e['RMSE']['mean']:.6f} | {e['relRMSE']['mean']:.6f} | {100*e['MAPE']['mean']:.4f} | {e['RMSE']['timeError']:.6f} | {e['relRMSE']['timeError']:.6f} | {e['MAPE']['timeError']:.6f} |")
    lines+=['','Eight independent raw frames per row. Errors are per-component physical LF subpixel values or ordinary single-view RGB values; no interlaced luminance conversion. RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)); epsilon=0.01*mean(R). Time-error=frame ms*mean(per-seed metric squared); MAPE uses fractions and that product is heuristic. No reference-noise subtraction.','',
        'Timing includes the full graph and device.wait(), with profiling, captures and statistics readback disabled: 2 s preconditioning, 24 warmups, 16 measured frames per process. Three rotated processes before and after quality, reported median across six process medians. PT is the highest tested integer fitting both blocks; the adjacent integer is reported for sensitivity.','',
        '| Arm | PT SPP | Stable boundary | Max timing CV / drift | Reference noise/error RMSE / relRMSE | RMSE / relRMSE / MAPE time-error ratios |',
        '|---|---:|---|---|---|---|']
    for arm,r in result['arms'].items():
        ratios=' / '.join(f"{r['ratios'][k]['timeError']:.3f}" for k in METRICS)
        noise=r['referenceNoiseFractions']
        lines.append(f"| {arm} | {r['matching']['ptSpp']} | {r['matching']['boundaryStable']} | {100*r['timingMaxCV']:.2f}% / {100*r['timingMaxDrift']:.2f}% | {100*noise['RMSE']:.2f}% / {100*noise['relRMSE']:.2f}% | {ratios} |")
    lines+=['','Ratios below one favor ReSTIR. A boundary marked false moved across the budget; the selected PT count conservatively fits both timing blocks. Uncertainty and all eight paired errors are in results.json.','',
        '| Separate-DI variance decomposition | Direct | Indirect | Twice covariance | Total | DI share | DI RMS noise |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for kind,v in result['separateDIComponents'].items():
        lines.append(f"| {kind} | {v['directVariance']:.8f} | {v['indirectVariance']:.8f} | {v['twiceCovariance']:.8f} | {v['totalVariance']:.8f} | {100*v['directFraction']:.2f}% | {v['directRMSNoise']:.6f} |")
    lines+=['','Variance uses eight independent frames at each component, averaged spatially, with sample-variance denominator n-1. DI is exported by isolated untimed shader copies; indirect is full image minus DI. Their variance plus covariance reproduces the ordinary full-image variance. DI-inside arms expose the combined resampled estimator, so no unsupported DI/indirect attribution is made there; total variances are available in results.json.','',
        'References: LF existing 16,384-SPP Point reference, single-view existing 1,048,576-SPP center-ray reference. Native PT replays and historical control images must match bitwise before reuse; references and production runtime are hashed. LF and single-view are different measurements: compare each against its own PT, rather than interpreting absolute cross-modality RMSE as an estimator ranking.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['run','analyze'])
    args=parser.parse_args()
    try:
        prepare()
        run() if args.phase=='run' else analyze()
    except BaseException:
        write(OUT/'failure.json',dict(traceback=traceback.format_exc()))
        raise

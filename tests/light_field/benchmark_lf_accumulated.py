"""Two-arm Cornell LF Point five-second benchmark: 32-tree EPI and PT only.

Uses the hash-verified Continuous baseline runtime. No renderer modifications.
Run explicitly; completed worker folders are audited and reusable on resume.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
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
BASE = ROOT / 'build/lf-baseline-ablation/20261021-continuous'
OUT = ROOT / 'build/lf-epi-32tree-accumulated/20261021-point-5s'
HERE = Path(__file__).resolve().parent
WORKER = HERE / 'render_lf_accumulated.py'
METRICS = ('RMSE', 'relRMSE', 'MAPE')


def read(p): return json.loads(Path(p).read_text())
def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    os.replace(tmp, p)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def rgb(p):
    with OpenEXR.File(str(p)) as f:
        ch = f.channels(); a = ch.get('RGB', ch.get('RGBA'))
        im = a.pixels[..., :3].copy() if a is not None else np.stack([ch[c].pixels for c in 'RGB'], -1)
    assert np.isfinite(im).all() and im.min() >= 0 and im.max() > 0, p
    return im
def status(message, **kw):
    print(message, flush=True)
    write(OUT/'progress.json', dict(message=message, utc=datetime.now(timezone.utc).isoformat(), **kw))
def subset(actual, expected, path=''):
    for k,v in expected.items():
        if k == 'fixedSeed': continue
        if isinstance(v, dict): subset(actual[k], v, path+k+'.')
        else: assert actual[k] == v, (path+k, actual.get(k), v)
def idle():
    r = subprocess.run(['powershell','-NoProfile','-Command',
        '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
    assert not r.stdout.strip(), 'Another renderer is active: '+r.stdout


def prepare():
    if (OUT/'manifest.json').exists():
        m=read(OUT/'manifest.json')
        assert sha(Path(__file__)) == m['controllerSHA256'], 'Controller changed after freeze'
        assert sha(WORKER) == m['workerSHA256'], 'Worker changed after freeze'
        return
    idle(); OUT.mkdir(parents=True, exist_ok=False)
    assert shutil.disk_usage(OUT).free > 12*2**30
    status('Verifying frozen Continuous renderer and preparing two-arm accumulation campaign')
    previous = read(BASE/'manifest.json')
    for rel, digest in previous['runtimeHashes'].items():
        assert sha(BASE/'runtime'/rel) == digest, rel
    for rel, digest in previous['sourceHashes'].items():
        assert sha(BASE/'source'/rel) == digest, rel
    shutil.copy2(BASE/'cornell_box.pyscene',OUT/'cornell_box.pyscene')
    shutil.copy2(BASE/'profiles/full.json',OUT/'calibration.json')
    (OUT/'scripts').mkdir()
    for path in [Path(__file__),WORKER]: shutil.copy2(path,OUT/'scripts'/path.name)
    configs = {}
    base = read(BASE/'configs.json')
    for arm in ['epi32','pt']:
        c=copy.deepcopy(base['full/epi' if arm=='epi32' else 'full/pt'])
        c.update(scene=str(OUT/'cornell_box.pyscene'),budgetMs=5000,
            accumulationOptions=dict(enabled=True,precisionMode='Double',autoReset=False,
                                     maxFrameCount=0,outputFormat='RGBA32Float'))
        c['options']['samplesPerPixel']=32
        c['options']['lightFieldOptions']['calibrationProfile']=str(OUT/'calibration.json')
        configs[arm]=c
    write(OUT/'configs.json',configs)
    plan=dict(arms=['epi32','pt'],budgetMs=5000,trials=8,toleranceFraction=.05,
        ptPilotCandidatesSPP=[32,64,128],ptPilotRepeats=3,
        ptSelection='lowest median pilot milliseconds per SPP; no quality examined',
        trialSeedStarts=[710000000+100000*i for i in range(8)],
        retrySeedOffset=20000,referenceHalfSeedStarts=[1100000000,1500000000],
        referenceTotalSPPStages=[262144,524288,1048576,2097152],referenceBlockSPP=65536,
        referencePolicy='Extend until independent-half estimated noise is <=5% of each smallest measured RMSE/relRMSE/MAPE; report a limitation if cap reached.',
        settings='Cornell1440x2560 Continuous Point; original18.409167mm/view;32trees;2rounds;6neighbours;uniformEPI8bins3rows;Hybrid;full sampling;temporalOFF;primary emission separate, reflectedDIreused;geometry gateOFF.',
        timing='complete LF render graph + GPU double accumulation + completion wait; fixed frame count from separate pilot; startup/warmup/pilots/capture excluded',
        metrics='physical subpixel full illumination; epsilon=.01mean(reference); no luminance; errors measured after accumulation; mean(trialMs*E^2) and mean(trialMs)*(meanE)^2 both reported')
    write(OUT/'plan.json',plan)
    write(OUT/'manifest.json',dict(status='prepared',createdUTC=datetime.now(timezone.utc).isoformat(),
        base=str(BASE),baseManifestSHA256=sha(BASE/'manifest.json'),verifiedRuntimeFiles=len(previous['runtimeHashes']),
        runtimeHashes=previous['runtimeHashes'],sourceHashes=previous['sourceHashes'],
        controllerSHA256=sha(Path(__file__)),workerSHA256=sha(WORKER),
        camera=previous['camera'],device=read(BASE/'validation/full-epi/device.json'),
        sceneSHA256=sha(OUT/'cornell_box.pyscene'),calibrationSHA256=sha(OUT/'calibration.json'),
        configsSHA256=sha(OUT/'configs.json'),planSHA256=sha(OUT/'plan.json'),initialFreeBytes=shutil.disk_usage(OUT).free))


def config(arm,phase,spp=None,**kw):
    c=copy.deepcopy(read(OUT/'configs.json')[arm]); c.update(phase=phase,**kw)
    if spp is not None: c['options']['samplesPerPixel']=spp
    return c


def audit(folder,c):
    subset(read(folder/'effective-properties.json'),c['options'])
    observed=read(folder/'configuration.json'); m=read(OUT/'manifest.json')
    expected_camera=dict(m['camera'])
    expected_camera['aspectRatio']=float(np.float32(c['dimensions'][0]/c['dimensions'][1]))
    subset(observed,dict(dimensions=c['dimensions'],scene=c['scene'],profilerEnabled=False,
                        accumulation=c['accumulationOptions']))
    subset(observed['camera'],expected_camera)
    assert read(folder/'device.json')==m['device']
    log=(folder/'process.log').read_text(errors='replace')
    assert '(Error)' not in log and 'Traceback (most recent call last)' not in log, folder
    if c['phase'] not in ('validate','pilot'):
        r=read(folder/'result.json')
        assert r['frames']==len(r['frameTimesMs']) and min(r['frameTimesMs'])>0
        assert r['seedStart']==c['seedStart'] and math.isclose(r['renderMs'],sum(r['frameTimesMs']))
        im=rgb(folder/r['images']['AccumulatePass.output'])
        assert im.shape==(c['dimensions'][1],c['dimensions'][0],3)


def worker(label,c):
    folder=OUT/label
    if (folder/'completion.json').exists():
        assert read(folder/'settings.json')==c,label
        audit(folder,c); return folder
    assert not folder.exists(), 'Inspect incomplete worker before resume: '+str(folder)
    idle(); assert shutil.disk_usage(OUT).free > 5*2**30
    folder.mkdir(parents=True);write(folder/'settings.json',c)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
    env.update(LF_ACCUM_OUTPUT=str(folder),LF_ACCUM_SETTINGS=str(folder/'settings.json'),
               FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    status('Running '+label,active=label)
    start=time.perf_counter()
    with (folder/'process.log').open('w') as log:
        p=subprocess.Popen([str(BASE/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12',
            '--script',str(OUT/'scripts'/WORKER.name)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',dict(pid=p.pid,startUTC=datetime.now(timezone.utc).isoformat()))
        try: code=p.wait(timeout=3600)
        except BaseException:
            p.terminate();p.wait(timeout=30);raise
    write(folder/'process-result.json',dict(code=code,seconds=time.perf_counter()-start))
    assert code==0 and (folder/'completion.json').exists(),folder
    audit(folder,c);return folder


def validate():
    if (OUT/'validation.json').exists(): assert read(OUT/'validation.json')['passed'];return
    checks=[]
    for size,dims,seeds in [('small',[65,33],[610000000+i for i in range(4)]),
                            ('native',[1440,2560],[610100000+i for i in range(2)])]:
        for arm in ['epi32','pt']:
            f=worker(f'validation/{size}-{arm}',config(arm,'validate',dimensions=dims,seeds=seeds))
            rows=read(f/'validation-frames.json');sequences=[];maxdiff=0.
            for sequence in range(2):
                total=None;images=[]
                for row in [r for r in rows if r['sequence']==sequence]:
                    raw=rgb(f/row['images']['PathTracer.color']).astype('f8')
                    total=raw if total is None else total+raw
                    average=rgb(f/row['images']['AccumulatePass.output'])
                    expected=(total/(row['index']+1)).astype('f4')
                    np.testing.assert_allclose(average,expected,rtol=3e-7,atol=2e-7)
                    maxdiff=max(maxdiff,float(np.max(abs(average-expected))))
                    images.append(average)
                sequences.append(images)
            for a,b in zip(*sequences): np.testing.assert_array_equal(a.view('u4'),b.view('u4'))
            assert not np.array_equal(sequences[0][0],sequences[0][-1]),'Seed sequence did not change output'
            checks.append(dict(size=size,arm=arm,cpuMeanMatchesGPU=True,resetReplayBitwise=True,maxAbsoluteDifference=maxdiff))
    write(OUT/'validation.json',dict(passed=True,checks=checks))
    status('Native and small-image accumulation/reset validation passed')


def render_quality():
    plan=read(OUT/'plan.json')
    candidates={s:[] for s in plan['ptPilotCandidatesSPP']}
    for rep in range(plan['ptPilotRepeats']):
        order=plan['ptPilotCandidatesSPP'][rep:]+plan['ptPilotCandidatesSPP'][:rep]
        for spp in order:
            f=worker(f'pilots/pt{spp}-{rep}',config('pt','pilot',spp=spp))
            candidates[spp].append(read(f/'calibration.json')['meanMs']/spp)
    spp=min(candidates,key=lambda n:st.median(candidates[n]))
    write(OUT/'pt-selection.json',dict(chosenSPP=spp,processMillisecondsPerSPP=candidates,
        medianMillisecondsPerSPP={s:st.median(v) for s,v in candidates.items()},qualityUsed=False))
    selected={}
    for trial,seed in enumerate(plan['trialSeedStarts']):
        for arm in (['epi32','pt'] if trial%2==0 else ['pt','epi32']):
            count=None
            for attempt in range(3):
                c=config(arm,'quality',spp=spp if arm=='pt' else 32,
                    seedStart=seed+plan['retrySeedOffset']*attempt,frameCount=count)
                f=worker(f'quality/trial{trial}/{arm}-attempt{attempt}',c)
                r=read(f/'result.json');fraction=abs(r['renderMs']/plan['budgetMs']-1)
                if fraction <= plan['toleranceFraction']:break
                count=max(1,round(r['frames']*plan['budgetMs']/r['renderMs']))
            assert fraction <= plan['toleranceFraction'],(arm,r['renderMs'])
            selected.setdefault(arm,[]).append(str(f.relative_to(OUT)))
            write(OUT/'quality-selection.json',selected)
            status(f'{arm}: trial {trial+1}/8 complete, {r["frames"]} frames in {r["renderMs"]/1000:.3f}s')


def metrics(im,ref):
    d=im-ref;den=ref+.01*ref.mean()
    return dict(RMSE=float(np.sqrt(np.mean(d*d))),relRMSE=float(np.sqrt(np.mean((d/den)**2))),
                MAPE=float(np.mean(abs(d)/den)))


def reference(total_spp):
    target=OUT/f'reference/{total_spp}'
    if (target/'metadata.json').exists():
        return [np.load(target/(name+'.npy')) for name in ['reference','half0','half1']]
    plan=read(OUT/'plan.json');spp=read(OUT/'pt-selection.json')['chosenSPP']
    count=plan['referenceBlockSPP']//spp
    blocks=total_spp//2//plan['referenceBlockSPP'];records=[]
    for block in range(blocks):
        for half in range(2):
            seed=plan['referenceHalfSeedStarts'][half]+block*10000
            f=worker(f'reference/blocks/half{half}-block{block}',
                     config('pt','reference',spp=spp,frameCount=count,seedStart=seed))
            r=read(f/'result.json')
            records.append(dict(half=half,block=block,folder=str(f.relative_to(OUT)),renderMs=r['renderMs']))
    halves=[]
    for half in range(2):
        total=None
        for block in range(blocks):
            f=OUT/f'reference/blocks/half{half}-block{block}'
            im=rgb(f/read(f/'result.json')['images']['AccumulatePass.output']).astype('f8')
            total=im if total is None else total+im
        halves.append(total/blocks)
    ref=(halves[0]+halves[1])*.5;target.mkdir(parents=True,exist_ok=True)
    for name,im in zip(['reference','half0','half1'],[ref,*halves]):np.save(target/(name+'.npy'),im)
    noise=(halves[0]-halves[1])*.5
    write(target/'metadata.json',dict(totalSPP=total_spp,halfSPP=total_spp//2,noiseRMSE=float(np.sqrt(np.mean(noise*noise))),
        records=records,referenceSHA256=sha(target/'reference.npy'),
        arithmetic='GPU double within equal-SPP blocks, CPU float64 across blocks and halves'))
    return ref,*halves


def score(total_spp,ref,a,b):
    rows={}
    for arm,folders in read(OUT/'quality-selection.json').items():
        trials=[]
        for folder in folders:
            f=OUT/folder;r=read(f/'result.json');im=rgb(f/r['images']['AccumulatePass.output']).astype('f8')
            met=metrics(im,ref)
            trials.append(dict(folder=folder,frames=r['frames'],samplesPerFrame=r['samplesPerFrame'],
                seedStart=r['seedStart'],initialPathsPerSubpixel=r['initialPathsPerSubpixel'],
                renderMs=r['renderMs'],metrics=met,halfA=metrics(im,a),halfB=metrics(im,b),
                splitReferenceMSE=float(np.mean((im-a)*(im-b))),timeError={k:r['renderMs']*met[k]**2 for k in METRICS}))
        mt=st.mean(t['renderMs'] for t in trials);means={k:st.mean(t['metrics'][k] for t in trials) for k in METRICS}
        rows[arm]=dict(trials=trials,meanTimeMs=mt,mean=means,
            sd={k:st.stdev(t['metrics'][k] for t in trials) for k in METRICS},
            timeError={k:st.mean(t['timeError'][k] for t in trials) for k in METRICS},
            timeSquareMean={k:mt*means[k]**2 for k in METRICS},
            splitReferenceRMSE=math.sqrt(max(0,st.mean(t['splitReferenceMSE'] for t in trials))))
    noise=(a-b)*.5;den=ref+.01*ref.mean()
    nm=dict(RMSE=float(np.sqrt(np.mean(noise*noise))),relRMSE=float(np.sqrt(np.mean((noise/den)**2))),
            MAPE=float(np.mean(abs(noise)/den)))
    fractions={k:nm[k]/min(row['mean'][k] for row in rows.values()) for k in METRICS}
    comparison={};rng=np.random.default_rng(20261021);indices=rng.integers(0,8,size=(20000,8))
    for k in METRICS:
        e=np.array([t['metrics'][k] for t in rows['epi32']['trials']]);p=np.array([t['metrics'][k] for t in rows['pt']['trials']])
        te=np.array([t['timeError'][k] for t in rows['epi32']['trials']]);tp=np.array([t['timeError'][k] for t in rows['pt']['trials']])
        comparison[k]=dict(errorRatio=float(e.mean()/p.mean()),timeErrorRatio=float(te.mean()/tp.mean()),
            errorRatio95=np.quantile(e[indices].mean(1)/p[indices].mean(1),[.025,.975]).tolist(),
            timeErrorRatio95=np.quantile(te[indices].mean(1)/tp[indices].mean(1),[.025,.975]).tolist(),
            lowerErrorTrials=int((e<p).sum()),halfOrdering=[rows['epi32']['mean'][k]<rows['pt']['mean'][k]])
        comparison[k]['halfOrdering']=[st.mean(t[half][k] for t in rows['epi32']['trials'])<
            st.mean(t[half][k] for t in rows['pt']['trials']) for half in ['halfA','halfB']]
    result=dict(reference=dict(totalSPP=total_spp,estimatedNoise=nm,noiseFractionOfBestError=fractions,
        passes5Percent=all(x<=.05 for x in fractions.values())),arms=rows,comparisons=comparison,
        uncertainty='20000 paired-trial bootstrap resamples; excludes reference and platform timing uncertainty; timing retries use disjoint fresh seed blocks',
        formulas='epsilon=.01mean(R); per physical subpixel RMSE/relRMSE/MAPE; timeError=mean(trialMs*E^2); timeSquareMean=mean(trialMs)*(meanE)^2')
    write(OUT/f'results-{total_spp}.json',result);write(OUT/'results.json',result)
    return result


def report(result):
    lines=['# Five-second accumulated LF EPI32 versus PT','',read(OUT/'plan.json')['settings'],'',
        'Eight independent accumulated trials per method. Complete frame costs and GPU double accumulation included. '+
        'Timing pilots, warmup, startup, compilation and capture excluded. No four-tree arm was rendered.','',
        '| Method | Mean seconds | Frames per image | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for arm,row in result['arms'].items():
        mean=row['mean'];te=row['timeError'];frames=[t['frames'] for t in row['trials']]
        lines.append(f'| {arm} | {row["meanTimeMs"]/1000:.4f} | {min(frames)}–{max(frames)} | {mean["RMSE"]:.8f} | {mean["relRMSE"]:.8f} | {100*mean["MAPE"]:.5f} | {te["RMSE"]:.6f} | {te["relRMSE"]:.6f} | {te["MAPE"]:.6f} |')
    lines+=['','| Metric | EPI/PT error ratio | EPI/PT time-error ratio | Paired-trial 95% error-ratio interval | Lower-error EPI trials |',
            '|---|---:|---:|---|---:|']
    for k,c in result['comparisons'].items():
        lines.append(f'| {k} | {c["errorRatio"]:.6f} | {c["timeErrorRatio"]:.6f} | {c["errorRatio95"]} | {c["lowerErrorTrials"]}/8 |')
    lines+=['','Ratios below one favor EPI. Errors are computed on final averages, over all physical LF subpixels; full illumination, no luminance conversion. '+
        'Time-error uses mean(actual trial milliseconds × error²), with fractional MAPE. The separate presentation convention mean(time) × mean(error)² is retained in JSON.',
        '',f'Reference: {result["reference"]}', '',result['uncertainty'], '',
        'GPU accumulation checked against CPU float64 averaging at small and native resolution; reset/replay is bitwise. '+
        'Frozen baseline runtime hashes verified before and after the campaign. Production renderer code unchanged.',
        '',f'Frozen runtime: {BASE / "runtime"}',f'PT timing choice: {read(OUT/"pt-selection.json")}']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def main(mode):
    prepare();validate()
    if mode=='validate':return
    render_quality()
    for total_spp in read(OUT/'plan.json')['referenceTotalSPPStages']:
        ref,a,b=reference(total_spp);result=score(total_spp,ref,a,b);del ref,a,b
        status(f'Reference {total_spp} SPP scored',reference=result['reference'])
        if result['reference']['passes5Percent']:break
    m=read(OUT/'manifest.json')
    for rel,digest in m['runtimeHashes'].items(): assert sha(BASE/'runtime'/rel)==digest,rel
    m.update(status='complete',completedUTC=datetime.now(timezone.utc).isoformat(),runtimePostVerified=True,
             finalReference=result['reference'],finalFreeBytes=shutil.disk_usage(OUT).free)
    write(OUT/'manifest.json',m);report(result)
    status('Completed two-arm LF five-second benchmark',reference=result['reference'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['validate','run'])
    try: main(parser.parse_args().mode)
    except BaseException:
        if OUT.exists():status('Stopped with error',traceback=traceback.format_exc())
        raise

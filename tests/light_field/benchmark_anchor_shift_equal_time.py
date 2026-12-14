"""Frozen native Point Cornell AnchorRGBShift versus matched-SPP PT."""
import argparse
import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess
import time
import numpy as np
import benchmark_lf_anchor_rgb_shift as anchor
from benchmark_lf_point_primary_cache import runtime_hashes, IGNORE, rgb
from gris_1_tree_equal_time import SEEDS, METRICS, PrimaryScorer, read_json as read, write_json as write, sha
from gris_32_tree_equal_time import summarize_timing, metric_summary
from gris_32_tree_epi_uniform_equal_time import check_subset
from benchmark_lf_separate_di import idle

ROOT=anchor.ROOT
OUT=ROOT/'build/lf-anchor-rgb-shift-equal-time/20261013'
PARENT=anchor.OUT
REFERENCE=anchor.common.ORIGINAL
WORKER=ROOT/'tests/light_field/render_lf_singleview_disk.py'


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'manifest.json').exists():
        assert shutil.disk_usage(OUT).free>12*1024**3
        old=read(PARENT/'manifest.json')
        assert old['runtimeHashes']==runtime_hashes(PARENT/'runtime')
        shutil.copytree(PARENT/'runtime',OUT/'runtime',ignore=IGNORE)
        for name in ('calibration.json','cornell_box.pyscene','reference.json','reference-16384spp.npy'):
            shutil.copy2(REFERENCE/name,OUT/name)
        shutil.copy2(WORKER,OUT/'worker.py')
        base=read(PARENT/'quality/shift/settings.json')
        base['scene']=str(OUT/'cornell_box.pyscene')
        base['options']['lightFieldOptions']['calibrationProfile']=str(OUT/'calibration.json')
        write(OUT/'base.json',base)
        write(OUT/'manifest.json',dict(status='prepared',createdUTC=datetime.now(timezone.utc).isoformat(),
            parent=str(PARENT),runtimeHashes=runtime_hashes(OUT/'runtime'),workerSHA256=sha(OUT/'worker.py'),
            camera=read(PARENT/'quality/shift/configuration.json')['camera'],
            device=read(PARENT/'quality/shift/device.json'),seeds=list(SEEDS),
            condition='Cornell native 1440x2560 Point LF; AnchorRGBShift, 1 RGB luminance RIS tree, 3 rounds, 6 gated disk proposals, radius 10, Reconnection, separate DI, temporal OFF.',
            matching='Pilot boundary then three independent rotating processes each for reuse, under-budget PT SPP and adjacent PT SPP. Median of process medians; CV <= 5%.',
            timing='2 seconds preconditioning; 24 warmup and 16 measured frames; synchronized renderFrame plus device.wait. Compilation, seed assignment, captures and statistics excluded.',
            quality='Eight independent raw frames, physical-subpixel-v2 RMSE/relRMSE/MAPE. No luminance conversion.'))
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    return read(OUT/'manifest.json')


def config(method,phase,spp=1):
    c=read(OUT/'base.json');c.update(method=method,variant=method,phase=phase)
    o=c['options'];o.update(samplesPerPixel=1 if method=='reuse' else spp,useReSTIRPT=method=='reuse')
    lf=o['lightFieldOptions'];lf.update(validateTransport=False,measureReuseSuccess=False,neighborDiagnosticSamples=0,profileReuseStages=False)
    if method=='pt':
        lf.update(repurposing=False,repurposingMode='Shift',neighbors='None',rounds=1,
            randomDiskGeometry='None',randomDiskSampling='Distinct')
    return c


def audit(folder,c):
    check_subset(read(folder/'effective-properties.json'),{k:v for k,v in c['options'].items() if k!='fixedSeed'})
    m=read(OUT/'manifest.json');observed=read(folder/'configuration.json')
    assert observed['dimensions']==c['dimensions'] and observed['scene']==c['scene']
    assert observed['camera']==m['camera']
    assert not observed['profilerEnabled'] and observed['accumulation']=='None'
    assert read(folder/'device.json')==m['device']


def launch(label,c):
    folder=OUT/label
    if not (folder/'completion.json').exists():
        assert not folder.exists(),'Inspect incomplete run: '+str(folder)
        idle();folder.mkdir(parents=True)
        write(folder/'settings.json',c)
        write(OUT/'progress.json',dict(status='running',active=label,utc=datetime.now(timezone.utc).isoformat()))
        print('START',label,flush=True)
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_'))}
        env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0')
        start=time.perf_counter()
        with (folder/'process.log').open('w') as log:
            p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        write(folder/'process-result.json',dict(exitCode=p.returncode,seconds=time.perf_counter()-start))
        assert p.returncode==0 and read(folder/'completion.json')['complete'],folder
        print('DONE',label,flush=True)
    assert read(folder/'settings.json')==c
    audit(folder,c)
    return folder


def timing(label,method,spp):
    f=launch(label,config(method,'timing',spp));r=read(f/'timing.json')
    assert len(r['samplesMs'])==16 and not r['profilerEnabled'] and not r['statisticsReadback']
    return r['samplesMs']


def score(method,spp,scorer):
    f=launch(f'quality/{method}-{spp}',config(method,'quality',spp));rows=[]
    samples=read(f/'samples.json');assert [s['seed'] for s in samples]==list(SEEDS)
    old=read(PARENT/'quality/shift/samples.json')
    for i,s in enumerate(samples):
        image=rgb(f/s['image'])
        if method=='reuse':
            assert np.array_equal(image,rgb(PARENT/'quality/shift'/old[i]['image']))
            stats=s['statistics'];assert stats['reuseTargets']==stats['freshPaths']==4061247
            assert stats['targets']==11059200 and stats['reuseCandidateSlots']==6 and stats['temporalDomains']==0
        rows.append(dict(seed=s['seed'],capture=str(f/s['image']),sha256=sha(f/s['image']),**scorer(image)))
    write(OUT/f'quality-{method}-{spp}.json',rows)
    return rows


def matched():
    setup()
    ref=read(OUT/'reference.json');assert sha(OUT/'reference-16384spp.npy')==ref['sha256']
    scorer=PrimaryScorer(np.load(OUT/'reference-16384spp.npy'),ref['protocol'])
    # Recheck conventional PT against captures that validated this reference.
    c=config('pt','quality',15);c['seeds']=list(SEEDS[:2])
    f=launch('validation/pt15-regression',c)
    old=read(REFERENCE/'quality/pt-15/samples.json')
    for i,s in enumerate(read(f/'samples.json')):
        assert np.array_equal(rgb(f/s['image']),rgb(REFERENCE/'quality/pt-15'/old[i]['image']))
    write(OUT/'validation.json',dict(ptRegressionBitwiseEqual=True,
        inheritedAnchorValidation=str(PARENT/'validation.json'),inheritedEstimatorTests=str(PARENT/'delivery-audit.json')))
    budget=st.median(timing('timing/pilot/reuse','reuse',1))
    spp=5;probes={}
    for attempt in range(8):
        for s in (spp,spp+1):
            if s not in probes:probes[s]=st.median(timing(f'timing/pilot/pt-{s}','pt',s))
        if probes[spp]<=budget<probes[spp+1]:break
        spp+=-1 if probes[spp]>budget else 1
        assert 1<=spp<128
    else:raise AssertionError('No pilot PT boundary')
    write(OUT/'pilot.json',dict(reuseMs=budget,ptMs=probes,selectedSpp=spp))
    quality={'reuse':score('reuse',1,scorer)};pts={}
    for attempt in range(5):
        for s in (spp,spp+1):
            if s not in pts:pts[s]=score('pt',s,scorer)
        choices=[('reuse','reuse',1),('pt','pt',spp),('next','pt',spp+1)]
        trials={a:[] for a,_,_ in choices}
        for i in range(3):
            for a,m,s in choices[i:]+choices[:i]:
                trials[a].append(timing(f'timing/final-{attempt}/{i}-{a}',m,s))
        t={a:summarize_timing(v) for a,v in trials.items()}
        write(OUT/f'timing/final-{attempt}/summary.json',dict(spp=spp,rows=t))
        assert all(v['processMedianCv']<=.05 for v in t.values()),'Unstable matching measurements'
        if t['pt']['robustMedianMs']<=t['reuse']['robustMedianMs']<t['next']['robustMedianMs']:break
        spp+=-1 if t['pt']['robustMedianMs']>t['reuse']['robustMedianMs'] else 1
        assert 1<=spp<128
    else:raise AssertionError('No stable final PT boundary')
    rows={}
    for a,q in [('reuse',quality['reuse']),('pt',pts[spp]),('next',pts[spp+1])]:
        ms=t[a]['robustMedianMs']
        rows[a]=dict(spp=1 if a=='reuse' else spp+(a=='next'),frameMs=ms,perSeed=q,metrics=metric_summary(q),
            timeMeanSquaredError={k:ms*st.mean(x[k]**2 for x in q) for k in METRICS})
    fractions={k:ref['noise'][k]/min(x['metrics'][k]['mean'] for x in rows.values()) for k in ('rmse_subpixel','relrmse_subpixel')}
    result=dict(ptSpp=spp,rows=rows,timing=t,reference=ref,referenceNoiseErrorFraction=fractions,
        referencePasses5Percent=all(v<=.05 for v in fractions.values()),
        utilizationPercent=100*rows['pt']['frameMs']/rows['reuse']['frameMs'],nextPtExceedsBudget=True,
        paired={k:dict(reuseOverPT=rows['reuse']['metrics'][k]['mean']/rows['pt']['metrics'][k]['mean'],
            ptWins=sum(a[k]>b[k] for a,b in zip(quality['reuse'],pts[spp])),
            timeErrorReuseOverPT=rows['reuse']['timeMeanSquaredError'][k]/rows['pt']['timeMeanSquaredError'][k]) for k in METRICS})
    write(OUT/'matched-results.json',result)
    m=read(OUT/'manifest.json');assert m['runtimeHashes']==runtime_hashes(OUT/'runtime')
    assert sha(OUT/'worker.py')==m['workerSHA256']
    m.update(status='matched-complete',runtimeUnchanged=True);write(OUT/'manifest.json',m)
    write(OUT/'progress.json',dict(status='matched-complete'))
    print('MATCHED COMPLETE',spp,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','matched']);a=p.parse_args()
    setup()
    if a.phase=='matched':matched()

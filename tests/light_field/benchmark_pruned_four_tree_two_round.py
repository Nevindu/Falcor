"""Two native Point/Continuous PrunedRace matched-frame comparisons.

Explicit invocation only. Reuses the frozen baseline runtime and the validated
million-SPP reference; does not edit the renderer or render EPI/disk controls.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess
import time
import traceback

import numpy as np
import benchmark_lf_current_equal_time as b
from benchmark_lf_baseline_ablation import read, write, sha, rgb, subset, idle

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'build/lf-baseline-ablation/20261021-continuous'
ACC = ROOT/'build/lf-epi-32tree-accumulated/20261021-point-5s'
OUT = ROOT/'build/lf-pruned-four-tree-two-round/20261021-point-quick'
ARMS = ['gaussian', 'uniform']
SEEDS = [810000000 + 104729*i for i in range(8)]
METRICS = ['RMSE', 'relRMSE', 'MAPE']


def status(message, **extra):
    print(message, flush=True)
    write(OUT/'progress.json', dict(message=message, utc=datetime.now(timezone.utc).isoformat(), **extra))


def prepare():
    if (OUT/'manifest.json').exists():
        m = read(OUT/'manifest.json')
        for path, digest in m['controllerSources'].items():
            assert sha(Path(path)) == digest, path
        return
    idle()
    assert shutil.disk_usage(ROOT).free > 8*2**30
    original = read(BASE/'manifest.json')
    for rel, digest in original['runtimeHashes'].items():
        assert sha(BASE/'runtime'/rel) == digest, rel
    previous = read(ACC/'manifest.json')
    assert previous['status'] == 'complete' and previous['runtimePostVerified']
    OUT.mkdir(parents=True, exist_ok=False)
    shutil.copy2(BASE/'worker.py', OUT/'worker.py')
    shutil.copy2(BASE/'cornell_box.pyscene', OUT/'cornell_box.pyscene')
    shutil.copy2(BASE/'profiles/full.json', OUT/'calibration.json')
    inputs = read(BASE/'configs.json')
    configs = {}
    for arm in ARMS + ['pt']:
        c = copy.deepcopy(inputs['full/pt' if arm == 'pt' else 'full/epi'])
        c.update(scene=str(OUT/'cornell_box.pyscene'), seeds=SEEDS, phase='quality', validationCapture=False)
        lf = c['options']['lightFieldOptions']
        lf.update(calibrationProfile=str(OUT/'calibration.json'), filter='Point', interlacedViewMode='Continuous',
                  primarySampling='Independent', repurposing=False, profileReuseStages=False,
                  neighborDiagnosticSamples=0, measureReuseSuccess=False)
        if arm != 'pt':
            c['options']['samplesPerPixel'] = 4
            lf.update(rounds=2, neighbors='JointSpatioAngular', jointPoolBuilder='SSAT',
                      jointNeighborSelection='Weighted', spatialNeighbors=3, angularNeighbors=3,
                      ssatSampler='PrunedRace', ssatGatherRadius=1, ssatSpatialSigma=3., ssatAngularSigma=.5,
                      ssatScoreMode='Gaussian' if arm == 'gaussian' else 'Uniform',
                      ssatPrunedViewCutoff=2 if arm == 'gaussian' else 6,
                      ssatUniformSpatialStep=3, ssatUniformAngularCutoff=2,
                      ssatCompatibility='None', uniformNeighborFastPath=True,
                      randomDiskGeometry='None', randomDiskSampling='Distinct',
                      separatePrimaryEmission=True, angularRefill=False)
        configs[arm] = c
    write(OUT/'configs.json', configs)
    reference = ACC/'reference/1048576/reference.npy'
    refmeta = read(ACC/'reference/1048576/metadata.json')
    assert sha(reference) == refmeta['referenceSHA256']
    controllers = [Path(__file__), Path(b.__file__), ROOT/'tests/light_field/benchmark_lf_baseline_ablation.py',
                   ROOT/'tests/light_field/single_view_equal_time.py', ROOT/'tests/light_field/gris_32_tree_equal_time.py']
    for path in controllers:
        shutil.copy2(path, OUT/path.name)
    write(OUT/'manifest.json', dict(status='prepared', arms=ARMS, seeds=SEEDS, ptPilotSPP=24,
        createdUTC=datetime.now(timezone.utc).isoformat(), runtime=str(BASE/'runtime'),
        runtimeHashes=original['runtimeHashes'], controllerSources={str(p):sha(p) for p in controllers},
        inputHashes={name:sha(OUT/name) for name in ['configs.json','worker.py','cornell_box.pyscene','calibration.json']},
        camera=original['camera'], device=read(BASE/'validation/full-pt/device.json'),
        reference=str(reference), referenceSHA256=refmeta['referenceSHA256'], referenceSPP=1048576,
        referenceNoise=read(ACC/'results.json')['reference']['estimatedNoise'],
        settings='Cornell1440x2560; Continuous Point; original18.409167mm/view;4trees;2rounds;6neighbours;'
                 'Hybrid;fullsampling;temporalOFF;primaryemissionseparate;DIreused.',
        gaussian='sigma spatial3/angular0.5;XY{-1,0,+1};Gaussian PrunedRace cutoff2',
        uniform='Uniform;XY{-3,0,+3};ssatUniformAngularCutoff2. ssatPrunedViewCutoff6 is unused in Uniform mode.',
        timing='Three rotated timing processes before and after quality;2s precondition,24warmup,16fenced frames;'
               'profiler/capture/readback OFF. Fresh matched PT for each arm; adjacent integer also scored.',
        scope='Only two requested PrunedRace arms plus their matched/adjacent PT controls. No accumulation or new reference render.'))


def launch(label, c):
    f = OUT/label
    if not (f/'completion.json').exists():
        assert not f.exists(), 'Inspect incomplete worker: '+str(f)
        idle()
        assert shutil.disk_usage(OUT).free > 6*2**30
        f.mkdir(parents=True)
        write(f/'settings.json', c)
        status('Running '+label, active=label)
        env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME','FALCOR_'))}
        env.update(LF_EQUAL_TIME_OUTPUT=str(f), LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),
                   FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
        started = time.perf_counter()
        with (f/'process.log').open('w') as log:
            proc = subprocess.run([str(BASE/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12',
                '--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        write(f/'process-result.json',dict(code=proc.returncode,seconds=time.perf_counter()-started))
        assert proc.returncode == 0 and (f/'completion.json').exists(), f
    assert read(f/'settings.json') == c
    m = read(OUT/'manifest.json')
    observed = read(f/'configuration.json')
    assert observed['camera'] == m['camera'] and observed['dimensions'] == [1440,2560], f
    assert read(f/'device.json') == m['device'], f
    subset(read(f/'effective-properties.json'), c['options'])
    assert '(Error)' not in (f/'process.log').read_text(errors='replace'), f
    return f


def validate():
    if (OUT/'validation.json').exists():
        assert read(OUT/'validation.json')['passed']
        return
    checks=[]
    for arm in ARMS:
        c=b.cfg(arm,seeds=[100000,204729,100000])
        c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=8192,measureReuseSuccess=True)
        f=launch('validation/'+arm,c)
        rows=read(f/'samples.json'); images=[rgb(f/r['image']) for r in rows]
        assert np.array_equal(images[0].view('u4'),images[2].view('u4'))
        assert not np.array_equal(images[0],images[1])
        fill=[]
        for row in rows:
            assert row['statistics']['reuseCandidateSlots']==6
            desc=row['neighbors']; ids=np.fromfile(f/Path(desc['path']).name,dtype='<u4').reshape(desc['rounds'],desc['sampleCount'],desc['slots'])
            assert ids.shape[0]==2 and ids.shape[2]==6
            valid=ids!=0xffffffff
            assert valid.any() and np.all(ids[valid]<1440*2560*3)
            ordered=np.sort(ids,axis=-1)
            assert not np.any((ordered[...,1:]==ordered[...,:-1]) & (ordered[...,1:]!=0xffffffff))
            assert not np.array_equal(ids[0],ids[1])
            fill.append(float(valid.mean()))
        checks.append(dict(arm=arm,replayBitwise=True,seedChangesImage=True,twoRandomRounds=True,
                           neighborIDsValidAndUnique=True,selectedSlotFill=fill))
    f=launch('validation/pt',b.cfg('pt',spp=32,seeds=[610100000]))
    old=ACC/'validation/native-pt'; saved=read(old/'validation-frames.json')[0]
    actual=rgb(f/read(f/'samples.json')[0]['image'])
    expected=rgb(old/saved['images']['PathTracer.color'])
    assert np.array_equal(actual.view('u4'),expected.view('u4'))
    checks.append(dict(arm='pt',nativeReferenceCampaignReplayBitwise=True,source=str(old)))
    write(OUT/'validation.json',dict(passed=True,checks=checks))


def analyze():
    m=read(OUT/'manifest.json'); assert sha(Path(m['reference']))==m['referenceSHA256']
    ref=np.load(m['reference']).astype('f8'); eps=.01*ref.mean()
    matching=read(OUT/'matching.json'); rows={}
    for arm,match in matching.items():
        for name,pre,post in [(arm,match['before'],match['after']),
                (f"pt{match['ptSpp']}",match['ptBefore'],match['ptAfter']),
                (f"pt{match['ptSpp']+1}",match['adjacentBefore'],match['adjacentAfter'])]:
            if name in rows:continue
            times=pre['processMedians']+post['processMedians']; t=st.median(times)
            errors=b.errors(OUT/'quality'/name,ref,eps)
            means={k:st.mean(e[k] for e in errors) for k in METRICS}
            rows[name]=dict(frameMs=t,processMedians=times,mean=means,errors=errors,
                timeMeanSquare={k:t*st.mean(e[k]**2 for e in errors) for k in METRICS},
                timeSquareMean={k:t*means[k]**2 for k in METRICS},
                timingCV=st.stdev(times)/st.mean(times),prePostDrift=post['ms']/pre['ms']-1)
    indices=np.random.default_rng(20261022).integers(0,8,(20000,8))
    def compare(a,p):
        result={}
        for k in METRICS:
            av=np.array([e[k] for e in rows[a]['errors']]); pv=np.array([e[k] for e in rows[p]['errors']])
            ratio=av[indices].mean(1)/pv[indices].mean(1)
            result[k]=dict(errorRatio=float(av.mean()/pv.mean()),errorRatio95=np.quantile(ratio,[.025,.975]).tolist(),
                timeErrorRatio=rows[a]['timeMeanSquare'][k]/rows[p]['timeMeanSquare'][k],lowerErrorSeeds=int((av<pv).sum()))
        return result
    comps={a:compare(a,f"pt{x['ptSpp']}") for a,x in matching.items()}
    adjacent={a:compare(a,f"pt{x['ptSpp']+1}") for a,x in matching.items()}
    noise={k:m['referenceNoise'][k]/min(r['mean'][k] for r in rows.values()) for k in METRICS}
    assert all(v<.05 for v in noise.values())
    for rel,digest in m['runtimeHashes'].items():assert sha(BASE/'runtime'/rel)==digest,rel
    for rel,digest in m['inputHashes'].items():assert sha(OUT/rel)==digest,rel
    write(OUT/'results.json',dict(rows=rows,matching=matching,comparisons=comps,adjacentComparisons=adjacent,
        referenceSPP=m['referenceSPP'],referenceNoiseFraction=noise,referencePasses5Percent=True,
        epsilon=float(eps),metrics='Physical subpixels; RMSE, relRMSE, MAPE;epsilon=.01mean(R);fullillumination;no luminance.',
        uncertainty='20000 paired-seed bootstrap draws; excludes reference/timing uncertainty.'))
    lines=['# Four-tree/two-round PrunedRace versus matched PT','',m['settings'],'',m['gaussian'],m['uniform'],'',
        'Eight fresh independent frames per method, plus deterministic first-seed replay. This is a matched-frame experiment, not five-second accumulation. '+m['timing'],'',
        '| Method | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in rows.items():
        e=r['mean']; te=r['timeMeanSquare']
        lines.append(f'| {name} | {r["frameMs"]:.4f} | {e["RMSE"]:.8f} | {e["relRMSE"]:.8f} | {100*e["MAPE"]:.5f} | {te["RMSE"]:.7f} | {te["relRMSE"]:.7f} | {te["MAPE"]:.7f} |')
    lines+=['','| Arm | Matched PT SPP | Stable boundary | RMSE ratio | relRMSE ratio | MAPE ratio |','|---|---:|---|---:|---:|---:|']
    for a,x in matching.items():
        lines.append(f'| {a} | {x["ptSpp"]} | {x["boundaryStable"]} | '+ ' | '.join(f'{comps[a][k]["errorRatio"]:.6f}' for k in METRICS)+' |')
    lines+=['','Ratios below one favor PrunedRace. All time-error tables use milliseconds and fractional MAPE. '+
        'The JSON includes both t*mean(E²) and t*(mean(E))², paired-seed confidence intervals, timing variability, and adjacent PT comparisons.',
        '', '## Presentation time-error convention','', '| Method | t (mean RMSE)² | t (mean relRMSE)² | t (mean MAPE)² |','|---|---:|---:|---:|']
    for name,r in rows.items():lines.append('| '+name+' | '+' | '.join(f'{r["timeSquareMean"][k]:.9f}' for k in METRICS)+' |')
    lines+=['','Reference: reused validated 1,048,576-SPP Continuous/Point reference; native PT replay is bitwise. '+
        'Reference estimated noise fractions of the smallest errors: '+json.dumps(noise)+'.',
        '', 'Full illumination scored over physical subpixels; no luminance conversion or denoising. epsilon=.01mean(reference).',
        '', 'Two-round neighbor validity, uniqueness, randomness and deterministic replay passed. Effective options, camera and GPU audited. '+
        'Frozen runtime and input hashes unchanged. No production renderer code changed. No EPI or disk arm rendered.',
        '', 'Source reference: '+m['reference'], 'Frozen runtime: '+str(BASE/'runtime'),'']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
    m.update(status='complete',runtimeUnchanged=True,completedUTC=datetime.now(timezone.utc).isoformat())
    write(OUT/'manifest.json',m);status('Completed both PrunedRace comparisons')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('phase',choices=['validate','run','analyze'])
    args=parser.parse_args()
    b.O=OUT; b.BASE=BASE; b.SEEDS=SEEDS
    b.prepare=prepare; b.validate=validate; b.launch=launch; b.analyze=analyze
    try:
        if args.phase=='run':b.run()
        elif args.phase=='validate':prepare();validate()
        else:prepare();analyze()
    except BaseException:
        if OUT.exists():status('Stopped for inspection',traceback=traceback.format_exc())
        raise

"""Run the five-second single-view Cornell accumulated-image comparison.

Uses the prior frozen renderer without changing its inputs or results. Every
reported error is computed after averaging fresh RGB image estimates.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import traceback
import numpy as np
from single_view_equal_time import Campaign, read, write, rgb, exr, sha, subset

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'build/single-view-restir-equal-time/20261012-cornell'
OUT = ROOT / 'build/single-view-restir-accumulated/20261012-cornell-5s'
HERE = Path(__file__).resolve().parent
WORKER = HERE / 'render_single_view_accumulated.py'
METRICS = ('RMSE', 'relRMSE', 'MAPE')
ARMS = {
    'original-1': (True, 1, {}),
    'original-32': (True, 32, {}),
    'decoupled-1': (True, 1, dict(useDecoupledShading=True)),
    'decoupled-32': (True, 32, dict(useDecoupledShading=True)),
    'separateDI-decoupled-32': (True, 32, dict(useDecoupledShading=True, sampleDI=False, spatialGatherRadius=10)),
}


def progress(message, **extra):
    write(OUT / 'progress.json', dict(timeUTC=datetime.now(timezone.utc).isoformat(), message=message, **extra))
    print(message, flush=True)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = dict(budgetMs=5000, trials=4, dimensions=[1440,2560], arms=ARMS,
        ptPilotCandidatesSPP=[32,64,128], ptSelection='lowest pilot mean milliseconds per SPP; quality not examined',
        frameCount='nearest integer budget/pilot mean, chosen before scored seeds',
        budgetToleranceFraction=.05, timing='renderFrame + GPU wait, including GPU accumulation',
        exclusions=['process startup', 'shader compilation', 'warmup/pilot', 'EXR readback/write'],
        referenceTotalSPPStages=[262144,1048576], referenceSPPPerFrame=128,
        referenceNoiseMSETargetFraction=.01, originalReferenceRMSGate=.05,
        referencePolicy='Extend if estimated reference noise MSE exceeds 1% of best measured MSE; cap at 1048576 SPP. Report original 5% RMS gate separately.',
        metrics=dict(channels='all RGB values, alpha excluded',
            epsilon='.01 * mean(reference RGB)', RMSE='sqrt(mean((I-R)^2))',
            relRMSE='sqrt(mean(((I-R)/(R+epsilon))^2))', MAPE='mean(abs(I-R)/(R+epsilon))',
            timeError='mean_over_trials(actual_render_ms * metric^2)',
            splitReferenceMSE='mean((I-halfA)*(I-halfB)); additional absolute-MSE diagnostic only'),
        temporalReuse=False, cameraJitter=False, denoising=False,
        accumulation=dict(enabled=True, precisionMode='Double', autoReset=False, maxFrameCount=0, outputFormat='RGBA32Float'),
        independentTrialSeedStarts=[200000000 + 1000000*i for i in range(4)],
        referenceHalfSeedStarts=[300000000,400000000], sourceCampaign=str(BASE))
    path = OUT / 'plan.json'
    if path.exists():
        assert read(path) == read_jsonable(plan), 'Existing plan differs'
    else:
        write(path, plan)
    for p in (WORKER, Path(__file__), HERE / 'single_view_equal_time.py', HERE / 'gris_32_tree_equal_time.py'):
        target = OUT / 'scripts' / p.name
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            assert sha(target) == sha(p), 'Frozen harness differs: ' + p.name
        else:
            shutil.copy2(p, target)
    manifest = OUT / 'manifest.json'
    if not manifest.exists():
        progress('Verifying the prior frozen runtime and source hashes')
        frozen = read(BASE / 'manifest.json')['frozenHashes']
        for rel, expected in frozen.items():
            assert sha(BASE / rel) == expected, rel
        write(manifest, dict(createdUTC=datetime.now(timezone.utc).isoformat(),
            baseManifest=str(BASE / 'manifest.json'), baseManifestSHA256=sha(BASE / 'manifest.json'),
            verifiedBaseFiles=len(frozen), scripts={p.name:sha(p) for p in (OUT/'scripts').iterdir()},
            planSHA256=sha(path), freeBytes=shutil.disk_usage(OUT).free))
    return Campaign(BASE), read(path)


def read_jsonable(value):
    import json
    return json.loads(json.dumps(value))


def config(c, plan, arm, phase, *, small=False, **kwargs):
    reuse, spp, overrides = arm
    cfg = c.config(reuse, spp, phase, small=small)
    cfg['options']['reSTIRPathTracingOptions'].update(overrides)
    cfg.update(accumulationOptions=plan['accumulation'], budgetMs=plan['budgetMs'], **kwargs)
    cfg.pop('streaming', None)
    return cfg


def audit(folder, cfg):
    subset(read(folder/'effective-properties.json'), {k:v for k,v in cfg['options'].items() if k != 'fixedSeed'})
    subset(read(folder/'vbuffer-properties.json'), cfg['vbufferOptions'])
    state = read(folder/'configuration.json')
    subset(state, dict(dimensions=cfg['dimensions'], scene=cfg['scene'], profilerEnabled=False,
                       accumulation=cfg['accumulationOptions']))
    subset(state['camera'], cfg['camera'])
    assert read(folder/'device.json') == read(BASE/'device.json')
    if cfg['dimensions'] == [1440,2560]:
        assert state['camera'] == read(BASE/'camera.json')
    log = (folder/'process.log').read_text(errors='replace')
    assert '(Error)' not in log and 'Traceback (most recent call last)' not in log, folder
    if cfg['phase'] not in ('pilot','validate'):
        r = read(folder/'result.json')
        assert r['frames'] == len(r['frameTimesMs']) and min(r['frameTimesMs']) > 0
        assert r['seedStart'] == cfg['seedStart']
        assert math.isclose(sum(r['frameTimesMs']), r['renderMs'])
        rgb(folder/r['images']['AccumulatePass.output'], cfg['dimensions'])


def worker(label, cfg):
    folder = OUT / label
    if (folder/'completion.json').exists():
        assert read(folder/'settings.json') == cfg
        audit(folder, cfg)
        return folder
    if folder.exists():
        raise RuntimeError('Incomplete worker retained: ' + str(folder))
    assert shutil.disk_usage(OUT).free > 8 << 30
    busy = subprocess.run(['powershell','-NoProfile','-Command',
        '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
    assert not busy.stdout.strip(), 'Another renderer is active'
    folder.mkdir(parents=True)
    write(folder/'settings.json',cfg)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME','SV_ACCUM'))}
    env.update(SV_ACCUM_OUTPUT=str(folder), SV_ACCUM_SETTINGS=str(folder/'settings.json'),
               FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
    progress('Running ' + label)
    start = time.monotonic()
    with (folder/'process.log').open('w') as log:
        p = subprocess.Popen([str(BASE/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12',
            '--script',str(OUT/'scripts'/WORKER.name)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',dict(pid=p.pid,startedUTC=datetime.now(timezone.utc).isoformat()))
        try:
            while p.poll() is None:
                if time.monotonic()-start > 3600:
                    raise TimeoutError(label)
                time.sleep(.5)
        except BaseException:
            p.terminate(); p.wait(timeout=30)
            raise
    assert p.returncode == 0 and (folder/'completion.json').exists(), 'Worker failed: '+str(folder)
    write(folder/'elapsed.json',dict(wallSeconds=time.monotonic()-start))
    audit(folder,cfg)
    return folder


def validate(c, plan):
    target = OUT/'validation.json'
    if target.exists():
        assert read(target)['passed']
        return
    results = []
    for name,arm in [('pt128',(False,128,{})), *ARMS.items()]:
        cfg = config(c,plan,arm,'validate',small=True,seeds=[510000000,510000001,510000002,510000003])
        folder = worker('validation/'+name,cfg)
        rows = read(folder/'validation-frames.json')
        max_difference = 0.
        images_by_sequence = []
        for sequence in range(2):
            total = None
            outputs = []
            for row in [r for r in rows if r['sequence']==sequence]:
                raw = rgb(folder/row['images']['PathTracer.color']).astype(np.float64)
                total = raw if total is None else total + raw
                avg = rgb(folder/row['images']['AccumulatePass.output'])
                expected = total/(row['index']+1)
                np.testing.assert_allclose(avg,expected,rtol=3e-7,atol=2e-7)
                max_difference = max(max_difference,float(np.max(np.abs(avg-expected))))
                outputs.append(avg)
            images_by_sequence.append(outputs)
        for a,b in zip(*images_by_sequence):
            np.testing.assert_array_equal(a,b)
        results.append(dict(arm=name,maxAbsoluteRGBRoundoff=max_difference,
                            cpuMeanMatchesGPU=True,resetAndReplayBitwise=True))
    write(target,dict(passed=True,checks=results,scope='small-image accumulation, explicit reset, warmup exclusion and deterministic replay; previous campaign supplied native renderer validation'))
    progress('GPU accumulation and reset validation passed')


def render(c, plan):
    candidates = {}
    for spp in plan['ptPilotCandidatesSPP']:
        folder = worker(f'pilots/pt{spp}',config(c,plan,(False,spp,{}),'pilot'))
        candidates[spp] = read(folder/'calibration.json')['meanMs']/spp
    spp = min(candidates,key=candidates.get)
    write(OUT/'pt-selection.json',dict(millisecondsPerSPP=candidates,chosenSPP=spp,qualityUsed=False))
    arms = dict(ARMS, PT=(False,spp,{}))
    selected = {}
    for trial,seed in enumerate(plan['independentTrialSeedStarts']):
        names = list(arms)
        names = names[trial:] + names[:trial]
        for name in names:
            cfg = config(c,plan,arms[name],'quality',seedStart=seed)
            for attempt in range(3):
                folder = worker(f'quality/trial{trial}/{name}-attempt{attempt}',cfg)
                result = read(folder/'result.json')
                fraction = abs(result['renderMs']/plan['budgetMs']-1)
                if fraction <= plan['budgetToleranceFraction']:
                    break
                cfg['frameCount'] = max(1,round(result['frames']*plan['budgetMs']/result['renderMs']))
            assert fraction <= plan['budgetToleranceFraction'], (name,result['renderMs'])
            selected.setdefault(name,[]).append(str(folder.relative_to(OUT)))
            write(OUT/'quality-selection.json',selected)
            progress(f'{name} trial {trial+1}/4: {result["frames"]} estimates in {result["renderMs"]/1000:.3f}s')


def error_metrics(image, reference):
    delta = image-reference
    den = reference + .01 * reference.mean()
    return dict(RMSE=float(np.sqrt(np.mean(delta*delta))),
                relRMSE=float(np.sqrt(np.mean((delta/den)**2))),
                MAPE=float(np.mean(np.abs(delta)/den)))


def make_reference(c,plan,total_spp):
    target = OUT/f'reference/{total_spp}'
    if (target/'reference.json').exists():
        return np.load(target/'reference.npy'), np.load(target/'half0.npy'), np.load(target/'half1.npy')
    # Independent 131072-SPP blocks bound interruption loss to about 90 sec.
    blocks = total_spp//2//131072
    halves = []
    records = []
    for half,start in enumerate(plan['referenceHalfSeedStarts']):
        total = None
        for block in range(blocks):
            cfg = config(c,plan,(False,128,{}),'reference',frameCount=1024,seedStart=start+block*1024)
            folder = worker(f'reference/blocks/half{half}-block{block}',cfg)
            r = read(folder/'result.json')
            im = rgb(folder/r['images']['AccumulatePass.output']).astype(np.float64)
            total = im if total is None else total + im
            records.append(dict(half=half,block=block,folder=str(folder.relative_to(OUT)),renderMs=r['renderMs']))
        halves.append(total/blocks)
    target.mkdir(parents=True,exist_ok=True)
    reference = (halves[0]+halves[1])*.5
    for name,im in [('reference',reference),('half0',halves[0]),('half1',halves[1])]:
        np.save(target/(name+'.npy'),im)
    exr(target/'reference.exr',reference)
    noise = (halves[0]-halves[1])*.5
    write(target/'reference.json',dict(totalSPP=total_spp,halfSPP=total_spp//2,
        noiseRMSE=float(np.sqrt(np.mean(noise*noise))), records=records,
        arithmetic='GPU double accumulation within 1024-frame blocks; CPU float64 across blocks'))
    return reference,*halves


def score(total_spp,reference,a,b):
    noise = (a-b)*.5
    noise_mse = float(np.mean(noise*noise))
    rows = {}
    for name,folders in read(OUT/'quality-selection.json').items():
        trials = []
        for rel in folders:
            folder = OUT/rel
            r = read(folder/'result.json')
            im = rgb(folder/r['images']['AccumulatePass.output']).astype(np.float64)
            met = error_metrics(im,reference)
            trials.append(dict(folder=rel,frames=r['frames'],initialPathsPerPixel=r['initialPathsPerPixel'],
                renderMs=r['renderMs'],metrics=met,halfAMetrics=error_metrics(im,a),halfBMetrics=error_metrics(im,b),
                splitReferenceMSE=float(np.mean((im-a)*(im-b))),
                timeError={k:r['renderMs']*met[k]**2 for k in METRICS}))
        rows[name]=dict(trials=trials,meanTimeMs=statistics.mean(x['renderMs'] for x in trials),
            mean={k:statistics.mean(x['metrics'][k] for x in trials) for k in METRICS},
            sd={k:statistics.stdev(x['metrics'][k] for x in trials) for k in METRICS},
            timeError={k:statistics.mean(x['timeError'][k] for x in trials) for k in METRICS},
            splitReferenceRMSE=math.sqrt(max(0,statistics.mean(x['splitReferenceMSE'] for x in trials))))
    best_mse=min(statistics.mean(x['metrics']['RMSE']**2 for x in row['trials']) for row in rows.values())
    ref_stats=dict(totalSPP=total_spp,noiseRMSE=math.sqrt(noise_mse),noiseMSEFractionOfBest=noise_mse/best_mse,
                   originalFivePercentRMSGatePassed=math.sqrt(noise_mse/best_mse)<=.05)
    for name,row in rows.items():
        row['timeErrorRatioVsPT']={k:row['timeError'][k]/rows['PT']['timeError'][k] for k in METRICS}
        row['halfOrderingVsPT']={}
        for k in METRICS:
            row['halfOrderingVsPT'][k]=[statistics.mean(x[half][k] for x in row['trials']) <
                 statistics.mean(x[half][k] for x in rows['PT']['trials']) for half in ('halfAMetrics','halfBMetrics')]
    result=dict(reference=ref_stats,arms=rows)
    write(OUT/f'results-{total_spp}.json',result)
    return result


def main(mode):
    c,plan=prepare()
    validate(c,plan)
    if mode=='validate':return
    render(c,plan)
    for total_spp in plan['referenceTotalSPPStages']:
        reference,a,b=make_reference(c,plan,total_spp)
        result=score(total_spp,reference,a,b)
        fraction=result['reference']['noiseMSEFractionOfBest']
        progress(f'Reference {total_spp} SPP: estimated noise contributes {100*fraction:.2f}% of best measured MSE')
        del reference,a,b
        if fraction <= plan['referenceNoiseMSETargetFraction']:
            break
    write(OUT/'results.json',result)
    progress('Five-second accumulated rendering and scoring complete',reference=result['reference'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['validate','run'])
    args=parser.parse_args()
    try:
        main(args.mode)
    except BaseException:
        progress('Stopped with error',traceback=traceback.format_exc())
        raise

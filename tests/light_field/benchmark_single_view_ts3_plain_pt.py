"""Normal-PT control for the completed native CoffeeMaker T-S3 experiment.

Explicit run only. Reuses the frozen renderer, T-S3 images and same-ray references.
Scores completed quality trajectories while the worker runs, retaining seed 0
and recording hashes before removing only this control's other temporary EXRs.
"""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import benchmark_single_view_ts3 as original
import single_view_equal_time as b
import benchmark_lf_baseline_ablation as common

BASE = original.OUT
OUT = BASE / 'plain-pt'
WORKER = BASE / 'scripts-final/render_single_view_ts3.py'
SEEDS = b.read(BASE / 'manifest.json')['seeds']
FRAMES = [4, 35]
KEYS = original.KEYS
REFS = {}


def prepare():
    common.idle()
    manifest = b.read(BASE / 'manifest.json')
    assert common.hashes(BASE / 'runtime') == manifest['runtimeHashes']
    assert b.sha(WORKER) == b.read(BASE / 'final-audit.json')['finalScriptHashes']['render_single_view_ts3.py']
    for record in json.loads((BASE / 'scene-input-hashes.json').read_text(encoding='utf-8-sig')):
        assert b.sha(Path(record['path'])) == record['sha256'], record['path']
    OUT.mkdir(exist_ok=True)
    for frame in FRAMES:
        meta = b.read(BASE / f'references/frame-{frame}/reference.json')
        assert b.sha(Path(meta['path'])) == meta['sha256']
        REFS[frame] = (meta, np.load(meta['path']).astype('f8'))
    if not (OUT / 'manifest.json').exists():
        b.write(OUT / 'manifest.json', dict(
            parent=str(BASE), runtime=str(BASE / 'runtime'), worker=str(WORKER), workerSHA256=b.sha(WORKER),
            seeds=SEEDS, checkpoints=FRAMES, initialFreeBytes=shutil.disk_usage(OUT).free,
            protocol='Only the PT control changes: useRTXDI=false,useReSTIRPT=false; ordinary NEE+MIS direct and indirect lighting. Native1440x2560 point, original CoffeeMaker materials/camera,6 bounces,RR off. Same horizontal trajectories and seeds. T-S3 retains ReSTIR DI and its saved quality images.',
            timing='Refresh three T-S3 process medians. Measure three process medians for PT integer-SPP bracket; score both adjacent counts. Profiler off, fenced moving frames4-35, same warmup.',
            scoring='Identical per-pixel RGB RMSE,relRMSE,MAPE and grayscale-denominator paperMAPE. Time-error=ms*(mean per-seed error)^2. Paired20k bootstrap95% intervals.',
            storage='Reuse runtime and8192SPP references. Stream each trajectory into per-seed scores; retain first-seed images and native replay; delete only other new PT captures after saved metrics and hashes. Stop new workers below2.5GiB free.',
            priorResultsSHA256=b.sha(BASE / 'results.json'), priorMatchingSHA256=b.sha(BASE / 'matching.json'),
            references={str(f):REFS[f][0] for f in FRAMES}))
        shutil.copy2(Path(__file__), OUT / Path(__file__).name)


def config(kind, phase, spp=1, seeds=None):
    source = 'ts31-quality' if kind == 'ts3' else 'pt6-quality'
    cfg = b.read(BASE / 'campaign' / source / 'settings.json')
    cfg.update(method=kind, phase=phase, seeds=SEEDS if seeds is None else seeds)
    cfg['options']['samplesPerPixel'] = spp
    if kind == 'plainpt':
        cfg['options'].update(useReSTIRPT=False, useRTXDI=False, useNEE=True, useMIS=True)
        cfg['options']['reSTIRPathTracingOptions'].update(useTemporalResampling=False, useSpatialResampling=False)
    return cfg


def ingest(folder, cfg):
    path = folder / 'trajectories.json'
    if not path.exists():
        return
    ledger_path = folder / 'streamed-metrics.json'
    ledger = b.read(ledger_path) if ledger_path.exists() else dict(trajectories=[])
    seen = {row['seed'] for row in ledger['trajectories']}
    for trajectory in b.read(path):
        if trajectory['seed'] in seen:
            continue
        rows = []
        remove = []
        for capture in trajectory['frames']:
            image_path = (folder / capture['image']).resolve()
            assert image_path.parent == folder.resolve() and image_path.suffix == '.exr'
            im = b.rgb(image_path, cfg['dimensions'])
            meta, ref = REFS[capture['frame']]
            metrics = original.metrics(im, ref)
            retained = trajectory['seed'] == SEEDS[0]
            rows.append(dict(frame=capture['frame'], image=capture['image'], imageSHA256=b.sha(image_path),
                             retained=retained, metrics=metrics, referenceSHA256=meta['sha256']))
            if not retained:
                remove.append(image_path)
        ledger['trajectories'].append(dict(seed=trajectory['seed'], frames=rows))
        b.write(ledger_path, ledger)
        for image_path in remove:
            image_path.unlink()
        print('SCORED', folder.name, len(ledger['trajectories']), '/', len(cfg['seeds']), flush=True)


def launch(label, cfg, stream=False):
    folder = OUT / 'campaign' / label
    if (folder / 'controller-completion.json').exists():
        assert b.read(folder / 'settings.json') == cfg
        return folder
    assert not folder.exists(), 'Incomplete worker retained: ' + str(folder)
    assert shutil.disk_usage(OUT).free > 2.5 * 2**30, 'C space guard reached'
    common.idle()
    folder.mkdir(parents=True)
    b.write(folder / 'settings.json', cfg)
    shutil.copy2(WORKER, folder / WORKER.name)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_', 'SV_', 'FALCOR_'))}
    env.update(SV_TS_OUTPUT=str(folder), SV_TS_SETTINGS=str(folder / 'settings.json'),
               FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
    print('RUN', label, flush=True)
    b.write(OUT / 'progress.json', dict(active=label))
    started = time.monotonic()
    with (folder / 'process.log').open('w') as log:
        p = subprocess.Popen([str(BASE / 'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12',
                              '--script', str(folder / WORKER.name)], cwd=b.ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                assert time.monotonic()-started < 7200, 'Worker timeout'
                assert shutil.disk_usage(OUT).free > 2**30, 'Live C space guard reached'
                if stream:
                    ingest(folder, cfg)
                time.sleep(.25)
            if stream:
                ingest(folder, cfg)
        except BaseException:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=30)
            raise
    b.write(folder / 'process-result.json', dict(code=p.returncode, seconds=time.monotonic()-started))
    assert p.returncode == 0 and b.read(folder / 'completion.json')['complete'], folder
    assert '(Error)' not in (folder / 'process.log').read_text(errors='replace'), folder
    b.subset(b.read(folder / 'effective-properties.json'), {k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
    b.subset(b.read(folder / 'configuration.json')['camera'], cfg['camera'])
    if stream:
        assert [r['seed'] for r in b.read(folder / 'streamed-metrics.json')['trajectories']] == cfg['seeds']
    b.write(folder / 'controller-completion.json', dict(passed=True))
    print('DONE', label, flush=True)
    return folder


def timing(kind, spp):
    values = []
    for repeat in range(3):
        folder = launch(f'{kind}{spp}-timing-{repeat}', config(kind, 'timing', spp, [SEEDS[repeat]]))
        values.append(float(np.median(b.read(folder / 'timing.json')['samplesMs'])))
    return dict(ms=float(np.median(values)), processMedians=values)


def match():
    if (OUT / 'matching.json').exists():
        return b.read(OUT / 'matching.json')
    ts3 = timing('ts3', 1)
    pt = {}
    def get(n):
        if str(n) not in pt:
            pt[str(n)] = timing('plainpt', n)
        return pt[str(n)]['ms']
    pivot = 6
    if get(pivot) <= ts3['ms']:
        lo, hi = pivot, 8
        while get(hi) <= ts3['ms']:
            lo, hi = hi, hi*2
            assert hi <= 256
    else:
        lo, hi = 1, pivot
        assert get(lo) <= ts3['ms'], 'PT1 exceeds the T-S3 budget'
    while hi-lo > 1:
        mid = (hi+lo)//2
        if get(mid) <= ts3['ms']:
            lo = mid
        else:
            hi = mid
    closest = min([lo, hi], key=lambda n:abs(pt[str(n)]['ms']-ts3['ms']))
    result = dict(ts3=ts3, originalTS3=b.read(BASE/'matching.json')['ts3'], ptTimings=pt,
                  lowerSPP=lo, upperSPP=hi, closestSPP=closest)
    b.write(OUT / 'matching.json', result)
    return result


def analyze(matching):
    saved = b.read(BASE / 'results.json')
    result = dict(matching=matching, configuration=b.read(OUT/'manifest.json')['protocol'], frames={})
    for frame in FRAMES:
        meta, _ = REFS[frame]
        ts3 = copy.deepcopy(saved['frames'][str(frame)]['arms']['ts3'])
        ts3['timing'] = matching['ts3']
        ts3['timeError'] = {k:matching['ts3']['ms']*ts3['mean'][k]**2 for k in KEYS}
        arms, comparisons = dict(ts3=ts3), {}
        for spp in [matching['lowerSPP'], matching['upperSPP']]:
            name = f'plainpt{spp}'
            ledger = b.read(OUT / 'campaign' / f'{name}-quality' / 'streamed-metrics.json')
            rows = [dict(seed=t['seed'], **next(c for c in t['frames'] if c['frame']==frame)['metrics'])
                    for t in ledger['trajectories']]
            mean = {k:float(np.mean([r[k] for r in rows])) for k in KEYS}
            tm = matching['ptTimings'][str(spp)]
            arms[name] = dict(mean=mean, perSeed=rows, timing=tm, timeError={k:tm['ms']*mean[k]**2 for k in KEYS},
                              referenceNoiseFractions={k:meta['noise'][k]/min(r[k] for r in rows) for k in KEYS})
            idx = np.random.default_rng(20261103).integers(0, len(SEEDS), (20000, len(SEEDS)))
            comp = {}
            for k in KEYS:
                a = np.array([r[k] for r in ts3['perSeed']]); d = np.array([r[k] for r in rows])
                comp[k] = dict(changePercent=100*(a.mean()/d.mean()-1),
                               ci95Percent=(100*(np.quantile(a[idx].mean(1)/d[idx].mean(1), [.025,.975])-1)).tolist(),
                               timeErrorRatio=ts3['timeError'][k]/arms[name]['timeError'][k])
            comparisons[name] = comp
        result['frames'][str(frame)] = dict(arms=arms, comparisons=comparisons, reference=meta)
    result['referenceAccepted'] = max(x for f in result['frames'].values() for a in f['arms'].values()
                                      for x in a['referenceNoiseFractions'].values()) <= .05
    b.write(OUT / 'results.json', result)
    return result


def report(result):
    mt = result['matching']
    lines = ['# CoffeeMaker: single-view T-S3 plus ReSTIR DI versus normal PT', '',
             b.read(OUT / 'manifest.json')['protocol'], '',
             'Direct lighting remains in both images. Normal PT computes it with conventional NEE and MIS; both RTXDI and ReSTIR PT are disabled on the PT side. T-S3 is the previously measured method, with its ReSTIR DI and winner shading retained. Its timing was measured again with the same frozen renderer; quality data and references were reused without alteration.', '',
             'Sixteen independent seed trajectories; native 1440x2560; point sampling; frames4 and35 at camera-right offsets1mm and32mm. Error uses full linear RGB. paperMAPE uses a Rec709 grayscale-reference denominator, not grayscale image errors. Time-error=milliseconds times the square of the mean per-seed error.', '',
             f"Closest integer-SPP control: PT{mt['closestSPP']}. The adjacent lower/upper SPP counts bracket the T-S3 budget.", '',
             '| Frame | Method | ms | RMSE | relRMSE | MAPE | paperMAPE | t RMSE^2 | t relRMSE^2 | t MAPE^2 | t paperMAPE^2 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for frame,f in result['frames'].items():
        for name,a in f['arms'].items():
            label = 'T-S3 + ReSTIR DI' if name=='ts3' else 'Normal PT '+name.replace('plainpt','')+' SPP'
            lines.append('| '+' | '.join([frame,label,f"{a['timing']['ms']:.3f}",
                          *[f"{a['mean'][k]:.6f}" for k in KEYS],*[f"{a['timeError'][k]:.6f}" for k in KEYS]])+' |')
    lines += ['', '## T-S3 change relative to normal PT', '',
              '| Frame | PT control | Metric | Error change | Paired 95% CI | Time-error change |',
              '|---|---|---|---:|---|---:|']
    for frame,f in result['frames'].items():
        for control, comp in f['comparisons'].items():
            for k,x in comp.items():
                lines.append(f"| {frame} | {control} | {k} | {x['changePercent']:+.2f}% | [{x['ci95Percent'][0]:+.2f}%, {x['ci95Percent'][1]:+.2f}%] | {100*(x['timeErrorRatio']-1):+.2f}% |")
    lines += ['', 'The bootstrap covers trajectory sampling, excluding timing and reference uncertainty.', '',
              f"Reference noise passes the planned 5% gate: {result['referenceAccepted']}. Both poses use the existing 8192-SPP conventional-PT reference.", '',
              f"Prior T-S3 process medians: {mt['originalTS3']['processMedians']}. New medians: {mt['ts3']['processMedians']}.", '']
    for n,t in sorted(mt['ptTimings'].items(), key=lambda x:int(x[0])):
        lines.append(f"- Normal PT{n}: {t['ms']:.3f} ms; process medians {t['processMedians']}.")
    lines += ['', 'Full-precision results: results.json. Native deterministic replay: native-parity.json. Each streamed-metrics.json retains all per-seed scores and original image hashes. First-seed captures and their native replays remain on disk; other new captures were removed only after scoring. Existing campaign images were not modified.', '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf8')


def run():
    prepare()
    matching = match()
    checks = []
    for spp in [matching['lowerSPP'], matching['upperSPP']]:
        folder = launch(f'plainpt{spp}-quality', config('plainpt','quality',spp), stream=True)
        replay = launch(f'plainpt{spp}-native-replay', config('plainpt','quality',spp,[SEEDS[0]]))
        a = b.read(folder/'trajectories.json')[0]['frames']; d = b.read(replay/'trajectories.json')[0]['frames']
        for x,y in zip(a,d):
            n = int(np.count_nonzero(b.rgb(folder/x['image']).view('u4') != b.rgb(replay/y['image']).view('u4')))
            assert n == 0, (spp,x['frame'],n)
            checks.append(dict(spp=spp, frame=x['frame'], differentComponents=n))
    b.write(OUT / 'native-parity.json', checks)
    result = analyze(matching)
    report(result)
    b.write(OUT / 'progress.json', dict(complete=True,referenceAccepted=result['referenceAccepted'],
                                      remainingFreeBytes=shutil.disk_usage(OUT).free))
    print('NORMAL_PT_COMPLETE', flush=True)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','prepare']);args=parser.parse_args()
    prepare() if args.action=='prepare' else run()

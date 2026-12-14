"""Quick controlled LF initial-target experiment; explicit smoke/native commands render.

RGB transport, geometry selectors, coverage and RNG keys are retained. Scoring
is per physical subpixel against the established 4096-SPP Cornell reference.
"""
import argparse
import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess

import numpy as np
from gris_1_tree_equal_time import ROOT, DEPLOY, OLD_MANIFEST, METRICS, SEEDS, PrimaryScorer, provenance, read_json, write_json, sha
from benchmark_uniform_selector_optimizations import check_ids, read_rgb

PREVIOUS = ROOT / 'build/lf-uniform-selector-optimizations/20261012-integration/native'
BASELINES = {'epi': PREVIOUS / 'epi-combined-r1', 'prunedrace': PREVIOUS / 'ssat-priority-r1'}
ARMS = [(method, trees, target) for trees in (1, 32) for method in BASELINES for target in ('Luminance', 'Channel')]


def idle_gpu():
    p = subprocess.run(['powershell', '-NoProfile', '-Command',
        'Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id'], capture_output=True, text=True)
    assert not p.stdout.strip(), 'Another renderer is active: ' + p.stdout


def configuration(out, arm, smoke, repeat):
    method, trees, target = arm
    cfg = copy.deepcopy(read_json(BASELINES[method] / 'settings.json'))
    cfg.update(initialTrees=trees, rounds=3, seeds=list(SEEDS[:2] if smoke else SEEDS[:4]) if repeat == 0 else [],
               qualityProfile=False, unprofiledTiming=not smoke, timingWarmup=24, timingFrames=32)
    if smoke:
        cfg['baseConfiguration']['dimensions'] = [97, 53]
    cfg['baseConfiguration']['options']['lightFieldOptions']['calibrationProfile'] = str(out / 'calibration.json')
    cfg['lightFieldOverrides'].update(initialRISTarget=target, validateTransport=smoke,
        neighborDiagnosticSamples=8192 if cfg['seeds'] else 0,
        profileReuseStages=False, measureReuseSuccess=False)
    return cfg


def prepare(out):
    manifest = out / 'manifest.json'
    if manifest.exists():
        saved = read_json(manifest)
        assert saved['rendererProvenance'] == provenance(), 'Renderer changed since preparation'
        frozen = out / Path(__file__).name
        if sha(frozen) != sha(Path(__file__)):
            saved.setdefault('analysisHarnessRevisions', []).append(dict(previousSHA256=sha(frozen), newSHA256=sha(Path(__file__))))
            shutil.copy2(__file__, frozen)
            saved['scriptHashes'][frozen.name] = sha(frozen)
            write_json(manifest, saved)
        return
    out.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(out).free > 8 << 30
    shutil.copytree(DEPLOY, out / 'runtime', ignore=shutil.ignore_patterns('*.pdb', '*.lib', '*.exp', '*.log', '__pycache__', '.shadercache'))
    shutil.copy2(ROOT / 'tests/light_field/render_selection_quality.py', out / 'render.py')
    shutil.copy2(__file__, out / Path(__file__).name)
    cfg = read_json(BASELINES['epi'] / 'settings.json')
    calibration = Path(cfg['baseConfiguration']['options']['lightFieldOptions']['calibrationProfile'])
    shutil.copy2(calibration, out / 'calibration.json')
    old = read_json(OLD_MANIFEST)
    ref = Path(old['reference'])
    assert sha(ref) == old['referenceSHA256']
    write_json(manifest, dict(createdUTC=datetime.now(timezone.utc).isoformat(),
        rendererProvenance=provenance(), reference=str(ref), referenceSHA256=sha(ref),
        metricSchema=old['protocol'], referenceNoiseEstimate=old['referenceNoiseEstimate'],
        seeds=list(SEEDS[:4]), arms=ARMS, dimensions=[1440,2560],
        timing='Two reversed-order processes per arm, 24 warmup and 32 measured renderFrame+GPU-wait frames per process; no profiling/capture in intervals.',
        metricAggregation='Mean of four individual raw-frame metrics, not error of an averaged image.',
        timeError='median of process median frame milliseconds * mean(per-seed metric squared)',
        scope='Quick initial-target A/B; no newly matched PT render and no five-second accumulation campaign.',
        scriptHashes={p.name:sha(p) for p in (out/'render.py', out/Path(__file__).name)},
        calibrationSHA256=sha(out/'calibration.json')))


def invoke(out, folder, cfg):
    if (folder / 'completion.json').exists():
        assert read_json(folder / 'settings.json') == cfg
        return
    assert not folder.exists(), 'Incomplete worker retained: ' + str(folder)
    idle_gpu()
    folder.mkdir(parents=True)
    write_json(folder/'settings.json',cfg)
    env = {k:v for k,v in os.environ.items() if not k.startswith('LF_')}
    env.update(LF_QUALITY_OUTPUT=str(folder), LF_QUALITY_SETTINGS=str(folder/'settings.json'),
               PYTHONDONTWRITEBYTECODE='1', FALCOR_DEVMODE='0')
    with (folder/'process.log').open('w') as log:
        p = subprocess.run([str(out/'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12', '--script', str(out/'render.py')],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    assert p.returncode == 0 and (folder/'completion.json').exists(), 'Worker failed: ' + str(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'smoke', 'native'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    prepare(out)
    if args.phase == 'prepare':
        return
    smoke = args.phase == 'smoke'
    if not smoke:
        assert read_json(out/'smoke/results.json')['status'] == 'complete'
    folder = out / args.phase
    folder.mkdir(exist_ok=True)
    manifest = read_json(out/'manifest.json')
    scorer = None if smoke else PrimaryScorer(read_rgb(Path(manifest['reference'])), manifest['metricSchema'])
    results = dict(status='running', arms={}, comparisons={}, phase=args.phase)
    orders = [ARMS] if smoke else [ARMS, list(reversed(ARMS))]
    for repeat, order in enumerate(orders):
        for arm in order:
            method, trees, target = arm
            key = f'{method}-{trees}-{target}'
            label = f'{key}-r{repeat+1}'
            print('START', args.phase, label, flush=True)
            write_json(out/'progress.json',dict(phase=args.phase, active=label, completed=sum(len(v['runs']) for v in results['arms'].values())))
            cfg = configuration(out, arm, smoke, repeat)
            worker = folder / label
            invoke(out, worker, cfg)
            props = read_json(worker/'effective-properties.json')
            for k,v in cfg['lightFieldOverrides'].items():
                assert props['lightFieldOptions'][k] == v, (key,k)
            assert props['samplesPerPixel'] == trees
            assert props['reSTIRPathTracingOptions']['sampleDI']
            assert not props['reSTIRPathTracingOptions']['useTemporalResampling']
            actual = read_json(worker/'configuration.json')
            dims = cfg['baseConfiguration']['dimensions']
            assert actual['dimensions'] == dims
            if not smoke:
                assert actual['camera'] == read_json(BASELINES[method]/'configuration.json')['camera']
                timing_props = read_json(worker/('timing-effective-properties.json' if cfg['seeds'] else 'effective-properties.json'))
                assert timing_props['lightFieldOptions']['neighborDiagnosticSamples'] == 0
            row = results['arms'].setdefault(key, dict(runs=[], perSeed=[], validation=[]))
            samples = read_json(worker/'samples.json') if cfg['seeds'] else []
            assert [s['seed'] for s in samples] == cfg['seeds']
            for i,sample in enumerate(samples):
                stats = sample['statistics']
                count = 3*dims[0]*dims[1]
                assert stats['freshPaths'] == count*trees and stats['targets'] == count
                assert stats['reuseCandidateSlots'] == 6 and stats['anchorShifts'] == stats['temporalDomains'] == 0
                for k in ('reuseInverseFailures','reuseIdentityFailures','identityFailures','inverseFailures'):
                    assert stats[k] == 0, (key,k,stats[k])
                ids = check_ids(worker,sample,count)
                image_path = worker/f'sample-{i:02d}.PathTracer.color.0.exr'
                image = read_rgb(image_path)
                assert image.shape == (dims[1],dims[0],3) and np.isfinite(image).all() and (image>=0).all()
                record = dict(seed=sample['seed'], imageSHA256=sha(image_path))
                if target == 'Channel':
                    control = folder/f'{method}-{trees}-Luminance-r1'
                    control_samples = read_json(control/'samples.json')
                    assert (worker/sample['binary']).read_bytes() == (control/control_samples[i]['binary']).read_bytes(), (key,'Neighbor coverage/draw changed')
                    record['neighborsBitwiseEqualToLuminance'] = True
                elif trees == 1 and not smoke:
                    baseline = BASELINES[method]
                    assert np.array_equal(image,read_rgb(baseline/image_path.name)), (key,'Default image changed')
                    record['imageBitwiseEqualToPreviousDefault'] = True
                valid = ids != 0xffffffff
                target_ids = np.arange(sample['metadata']['sampleCount'])*sample['metadata']['sampleStride']
                record['crossColorNeighborFraction'] = float(np.mean((ids%3 != target_ids[None,:,None]%3)[valid]))
                row['validation'].append(record)
                if scorer:
                    row['perSeed'].append(dict(**record,**scorer(image)))
            if not smoke:
                times = read_json(worker/'unprofiled-timings.json')['wallSamplesMs']
                assert len(times) == 32 and np.isfinite(times).all() and min(times)>0
                row['runs'].append(dict(folder=label,medianMs=st.median(times),samplesMs=times))
                row['frameMs'] = st.median(r['medianMs'] for r in row['runs'])
                row['metrics'] = {m:st.mean(s[m] for s in row['perSeed']) for m in METRICS}
                row['timeError'] = {m:row['frameMs']*st.mean(s[m]**2 for s in row['perSeed']) for m in METRICS}
            else:
                row['runs'].append(dict(folder=label))
            write_json(folder/'results.json',results)
            print('PASS',label, row.get('frameMs'),flush=True)
    if not smoke:
        for method in BASELINES:
            for trees in (1,32):
                a,b = (results['arms'][f'{method}-{trees}-{target}'] for target in ('Luminance','Channel'))
                results['comparisons'][f'{method}-{trees}'] = dict(
                    frameTimeRatio=b['frameMs']/a['frameMs'],
                    metricRatio={m:b['metrics'][m]/a['metrics'][m] for m in METRICS},
                    timeErrorRatio={m:b['timeError'][m]/a['timeError'][m] for m in METRICS},
                    allFourSeedsImprove={m:all(x[m]<y[m] for x,y in zip(b['perSeed'],a['perSeed'])) for m in METRICS})
    assert manifest['rendererProvenance'] == provenance()
    results['status']='complete'
    write_json(folder/'results.json',results)
    write_json(out/'progress.json',dict(phase=args.phase,status='complete'))
    print('COMPLETE', args.phase, flush=True)


if __name__=='__main__':
    main()

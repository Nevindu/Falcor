"""Controlled native uniform-selector ablation; no renderer shader patching.

Separate occupancy and random-priority changes, with the historical candidate
coverage fixed. Run --smoke first; the native campaign uses eight quality seeds
and three rotating-order timing processes per variant. Writes only to --output.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st

import numpy as np
import OpenEXR
from experiment_ssat_coverage import invoke, idle_gpu
from gris_1_tree_equal_time import (
    ROOT, DEPLOY, SEEDS, METRICS, OLD_MANIFEST, PrimaryScorer,
    read_json, write_json, sha, provenance,
)

EPI = Path('D:/Falcor9-Benchmarks/epi_sigma_ablation/20261011-sweep/uniform-run1')
SSAT = Path('D:/Falcor9-Benchmarks/ssat_uniform/20261011-quick-full-xy3/uniform-1')
VARIANTS = {
    'epi-control': ('epi', False, False),
    'epi-periods': ('epi', True, False),
    'epi-priority': ('epi', False, True),
    'epi-combined': ('epi', True, True),
    'ssat-control': ('ssat', False, False),
    'ssat-priority': ('ssat', False, True),
}


def read_rgb(path):
    with OpenEXR.File(str(path)) as image:
        return next(iter(image.channels().values())).pixels[..., :3].copy()


def config(name, smoke, repeat):
    method, periods, fast = VARIANTS[name]
    cfg = copy.deepcopy(read_json((EPI if method == 'epi' else SSAT) / 'settings.json'))
    cfg.update(initialTrees=1, rounds=3, mode='Weighted',
               seeds=list(SEEDS[:2] if smoke else SEEDS) if repeat == 0 else [],
               qualityProfile=not smoke and repeat == 0, unprofiledTiming=True,
               timingWarmup=24, timingFrames=16, timingPhases=['static'], captureTimingPhases=[])
    if smoke:
        cfg['baseConfiguration']['dimensions'] = [97, 53]
    cfg['lightFieldOverrides'].update(
        epiOccupiedPeriods=periods, uniformNeighborFastPath=fast,
        ssatScoreMode='Uniform' if method == 'ssat' else 'Gaussian',
        ssatUniformSpatialStep=3, ssatUniformAngularCutoff=2,
        neighborDiagnosticSamples=8192 if cfg['seeds'] else 0,
        epiCompatibilityAlpha=0., ssatCompatibility='None',
        validateTransport=smoke, measureReuseSuccess=False, profileReuseStages=False)
    return cfg


def check_ids(folder, sample, count):
    meta = sample['metadata']
    ids = np.fromfile(folder / sample['binary'], dtype='<u4').reshape(meta['rounds'], meta['sampleCount'], meta['slots'])
    assert meta['rounds'] == 3 and meta['slots'] == 6
    valid = ids != 0xffffffff
    assert np.all(ids[valid] < count)
    target = np.arange(meta['sampleCount']) * meta['sampleStride']
    assert not np.any(ids == target[None, :, None])
    sorted_ids = np.sort(ids, axis=-1)
    assert not np.any((sorted_ids[..., 1:] == sorted_ids[..., :-1]) & (sorted_ids[..., 1:] != 0xffffffff))
    assert not np.array_equal(ids[0], ids[1])
    return ids


def summarize(data):
    for row in data['records'].values():
        if row['runs']:
            row['frameMs'] = st.median(r['median'] for r in row['runs'])
            row['processMedianCV'] = st.stdev(r['median'] for r in row['runs']) / row['frameMs'] if len(row['runs']) > 1 else None
        if row['perSeed']:
            row['metrics'] = {m: dict(mean=st.mean(s[m] for s in row['perSeed']),
                                      standardError=st.stdev(s[m] for s in row['perSeed']) / len(row['perSeed'])**.5)
                              for m in METRICS}
            if row['runs']:
                row['timeMeanSquaredError'] = {m: row['frameMs'] * st.mean(s[m]**2 for s in row['perSeed']) for m in METRICS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    idle_gpu()
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
        shutil.copytree(DEPLOY, out / 'runtime', ignore=shutil.ignore_patterns('*.pdb', '*.lib', '*.exp', '*.log', '__pycache__', '.shadercache'))
        worker = (ROOT / 'tests/light_field/render_selection_quality.py').read_text()
        worker = worker.replace('measureReuseSuccess=False, profileReuseStages=True)',
                                'measureReuseSuccess=False, profileReuseStages=True, neighborDiagnosticSamples=0)')
        (out / 'render.py').write_text(worker)
        shutil.copy2(__file__, out / Path(__file__).name)
        write_json(out / 'provenance.json', provenance())
        write_json(out / 'results.json', dict(status='running', smoke=args.smoke,
                   startedUTC=datetime.now(timezone.utc).isoformat(), records={}, completed=[]))
    data = read_json(out / 'results.json')
    assert data['smoke'] == args.smoke
    data.pop('failure', None)
    data['status'] = 'running'
    shutil.copy2(__file__, out / Path(__file__).name)
    expected_provenance = read_json(out / 'provenance.json')
    manifest = read_json(OLD_MANIFEST)
    reference = Path(manifest['reference'])
    assert sha(reference) == manifest['referenceSHA256']
    scorer = PrimaryScorer(read_rgb(reference), manifest['protocol']) if not args.smoke else None
    names = list(VARIANTS)
    orders = [names] if args.smoke else [names, list(reversed(names)), names[3:] + names[:3]]
    try:
        for repeat, order in enumerate(orders):
            for name in order:
                label = f'{name}-r{repeat + 1}'
                if label in data['completed']:
                    continue
                idle_gpu()
                assert provenance() == expected_provenance, 'Renderer changed during campaign'
                cfg = config(name, args.smoke, repeat)
                folder = out / label
                print('START', label, flush=True)
                if args.resume and (folder / 'completion.json').exists():
                    assert read_json(folder / 'completion.json')['complete']
                    assert read_json(folder / 'settings.json') == cfg
                    values = read_json(folder / 'unprofiled-timings.json')['wallSamplesMs']
                    timing = dict(median=st.median(values), samples=values)
                else:
                    timing = invoke(out / 'runtime', folder, out / 'render.py', cfg)
                actual = read_json(folder / 'configuration.json')
                dims = cfg['baseConfiguration']['dimensions']
                assert actual['dimensions'] == dims
                baseline = EPI if VARIANTS[name][0] == 'epi' else SSAT
                if not args.smoke:
                    assert actual['camera'] == read_json(baseline / 'configuration.json')['camera']
                props = read_json(folder / 'effective-properties.json')['lightFieldOptions']
                for k, v in cfg['lightFieldOverrides'].items():
                    assert props[k] == v, (name, k, props[k], v)
                row = data['records'].setdefault(name, dict(runs=[], perSeed=[], validation=[]))
                if cfg['seeds']:
                    # A previous attempt may have failed midway through analysis
                    # after the renderer completed. Reanalyse without duplicates.
                    row['perSeed'] = []
                    row['validation'] = []
                    samples = read_json(folder / 'samples.json')
                    assert [s['seed'] for s in samples] == cfg['seeds']
                    for i, sample in enumerate(samples):
                        stats = sample['statistics']; count = 3 * dims[0] * dims[1]
                        assert stats['freshPaths'] == stats['targets'] == count
                        assert stats['reuseCandidateSlots'] == 6 and stats['anchorShifts'] == stats['temporalDomains'] == 0
                        for k in ('reuseInverseFailures', 'reuseIdentityFailures', 'identityFailures', 'inverseFailures'):
                            assert stats[k] == 0, (name, k)
                        check_ids(folder, sample, count)
                        image = folder / f'sample-{i:02d}.PathTracer.color.0.exr'
                        rgb = read_rgb(image)
                        assert rgb.shape == (dims[1], dims[0], 3) and np.isfinite(rgb).all() and (rgb >= 0).all()
                        control = out / ('epi-control-r1' if VARIANTS[name][0] == 'epi' else 'ssat-control-r1')
                        if name == 'epi-combined':
                            exact_control = out / 'epi-priority-r1'
                        elif name == 'epi-periods':
                            exact_control = control
                        elif name.endswith('control') and not args.smoke:
                            exact_control = baseline
                        else:
                            exact_control = None
                        if exact_control:
                            assert np.array_equal(rgb, read_rgb(exact_control / image.name)), (label, i, 'HDR regression')
                            assert (folder / sample['binary']).read_bytes() == (exact_control / sample['binary']).read_bytes(), (label, i, 'ID regression')
                        matches = dict(seed=sample['seed'], exactControl=str(exact_control) if exact_control else None)
                        if control.exists():
                            matches['controlHDRBitwiseEqual'] = np.array_equal(rgb, read_rgb(control / image.name))
                            matches['controlIDsBitwiseEqual'] = (folder / sample['binary']).read_bytes() == (control / sample['binary']).read_bytes()
                        row['validation'].append(matches)
                        if scorer:
                            row['perSeed'].append(dict(seed=sample['seed'], imageSHA256=sha(image), **scorer(rgb)))
                if not args.smoke:
                    assert len(timing['samples']) == 16
                    rec = dict(folder=label, **timing)
                    if cfg['qualityProfile']:
                        events = read_json(folder / 'timings.json')['static']['profiler']['events']
                        rec['gpuMs'] = {k: st.mean(v['records']) for k, v in events.items() if k.endswith('/gpu_time')}
                    row['runs'].append(rec)
                data['completed'].append(label); summarize(data)
                write_json(out / 'results.json', data)
                print('PASS', label, timing.get('median'), flush=True)
        data['status'] = 'complete'
    except BaseException as error:
        data.update(status='partial', failure=repr(error))
        raise
    finally:
        data['sourceUnchangedDuringCampaign'] = provenance() == expected_provenance
        data['referenceSHA256'] = sha(reference)
        data['metricSchema'] = manifest['protocol']
        summarize(data); write_json(out / 'results.json', data)


if __name__ == '__main__':
    main()

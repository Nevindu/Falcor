"""Four-tree/two-round EPI vs PT with the calibrated 3D Gaussian LF filter.

Uses the frozen runtime from the Point confirmation without modifying it.
Reference, validation and timing/quality captures are resumable and independent.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import benchmark_lf_current_equal_time as b

PARENT = b.O / 'two-round-confirmation'
b.O = b.R / 'build/lf-gaussian-two-round-equal-time/20261014'
O = b.O
ORIGINAL_ANALYZE = b.analyze


def prepare():
    O.mkdir(parents=True, exist_ok=True)
    if (O / 'manifest.json').exists():
        m = b.read(O / 'manifest.json')
        assert m['controllerSHA256'] == b.sha(Path(__file__))
        assert m['baseControllerSHA256'] == b.sha(Path(b.__file__))
        for p, h in m['runtimeHashes'].items():
            assert b.sha(b.BASE / 'runtime' / p) == h, p
        return
    assert shutil.disk_usage(O).free > 8 * 2**30
    parent = b.read(PARENT / 'manifest.json')
    assert parent['status'] == 'complete'
    for p, h in parent['runtimeHashes'].items():
        assert b.sha(b.BASE / 'runtime' / p) == h, p
    configs = b.read(PARENT / 'configs.json')
    for c in configs.values():
        c['options']['lightFieldOptions']['filter'] = 'Gaussian'
    # Keep the configured cache flag: its Point-only guard must disable it.
    # Retain the same filter calibration, camera, scene and transport settings.
    lf = configs['epi']['options']['lightFieldOptions']
    calibration = b.read(Path(lf['calibrationProfile']))
    shutil.copy2(PARENT / 'worker.py', O / 'worker.py')
    shutil.copy2(Path(__file__), O / Path(__file__).name)
    shutil.copy2(Path(b.__file__), O / Path(b.__file__).name)
    b.write(O / 'configs.json', configs)
    b.write(O / 'manifest.json', dict(
        status='prepared', parent=str(PARENT), runtime=parent['runtime'],
        runtimeHashes=parent['runtimeHashes'], arms=['epi'], ptPilotSPP=28,
        seeds=b.SEEDS, heldOut=False,
        seedPolicy='Same eight previously held-out seeds as Point confirmation; no tuning for this filter.',
        settings='Native Cornell 1440x2560; 4 RIS trees; 2 rounds; 6 neighbours; uniform EPI 8 bins x 3 rows; calibrated 3D Gaussian/LegacyClamp; Hybrid; full sampling; primary emission separate; DI reused; temporal off.',
        filter=calibration['filter'],
        inputs={str(p): b.sha(p) for p in [Path(configs['epi']['scene']), Path(lf['calibrationProfile'])]},
        controllerSHA256=b.sha(Path(__file__)), baseControllerSHA256=b.sha(Path(b.__file__)),
        workerSHA256=b.sha(O / 'worker.py'),
        timing=parent['timing'], metrics=parent['metrics'],
        referencePlan='Fresh Gaussian PT: two independent 8192-SPP halves initially; double if split-noise RMS exceeds 5% of the smallest measured RMSE or relRMSE, up to 65536 total SPP.',
        interpretation='Gaussian measurement filter, not Gaussian neighbour weights. Point-only caches, cached-view scheduling and deferred gather are ineligible. Primary emission is now sampled over the filter and retained outside reservoirs.'
    ))


def validate():
    if (O / 'validation.json').exists():
        assert b.read(O / 'validation.json')['passed']
        return
    checks = []
    c = copy.deepcopy(b.read(PARENT / 'configs.json')['epi'])
    c['seeds'] = [100000]
    f = b.launch('validation/point-replay', c)
    old = PARENT / 'validation/epi'
    a = b.rgb(f / b.read(f / 'samples.json')[0]['image'])
    z = b.rgb(old / b.read(old / 'samples.json')[0]['image'])
    assert np.array_equal(a.view('u4'), z.view('u4'))
    checks.append(dict(case='previous-winning-Point-preset', bitwiseEqual=True))

    c = b.cfg('epi', seeds=[100000, 204729, 100000])
    c['dimensions'] = [144, 256]
    c['options']['lightFieldOptions']['validateTransport'] = True
    f = b.launch('validation/gaussian-transport', c)
    rows = b.read(f / 'samples.json')
    for row in rows:
        s = row['statistics']
        for k in ('identityFailures', 'inverseFailures', 'repeatedIdentityFailures',
                  'reuseInverseFailures', 'reuseIdentityFailures', 'rejectedDeltaConnectionFailures'):
            assert s[k] == 0, (k, s[k])
        assert s['reuseInverseTests'] > 0
        assert not s['pointPrimaryHitCacheEnabled'] and s['pointPrimaryHitCacheBytes'] == 0
    images = [b.rgb(f / x['image']) for x in rows]
    assert np.array_equal(images[0].view('u4'), images[-1].view('u4'))
    assert not np.array_equal(images[0], images[1])
    checks.append(dict(case='Gaussian-Hybrid-transport-and-repeat', passed=True,
                       inverseTests=[r['statistics']['reuseInverseTests'] for r in rows],
                       pointCacheDisabled=True))

    c = b.cfg('pt', spp=64, seeds=[40000000, 40104729])
    c['dimensions'] = [144, 256]
    f = b.launch('validation/pt-raw', c)
    raw = [b.rgb(f / x['image']).astype('f8') for x in b.read(f / 'samples.json')]
    c['phase'] = 'reference'
    f = b.launch('validation/pt-accumulated', c)
    actual = b.rgb(f / b.read(f / 'reference.json')['image'])
    expected = (raw[0] + raw[1]) * .5
    assert np.allclose(actual, expected, rtol=2e-7, atol=1e-7)
    checks.append(dict(case='Gaussian-PT-accumulation', maxAbs=float(abs(actual - expected).max())))
    b.write(O / 'validation.json', dict(passed=True, checks=checks))


def reference(chunks=1):
    """Each independent half contains chunks of 128 frames at 64 SPP."""
    meta_path = O / 'reference.json'
    if meta_path.exists() and b.read(meta_path)['chunksPerHalf'] == chunks:
        return
    halves = []
    sources = []
    for half in range(2):
        total = None
        for chunk in range(chunks):
            # Disjoint frame-seed sequences; independent of quality/timing seeds.
            start = (40000000 if half == 0 else 180000000) + chunk * 14000000
            c = b.cfg('pt', 'reference', spp=64, seeds=[start + 104729 * i for i in range(128)])
            f = b.launch(f'reference/half-{half}-chunk-{chunk}', c)
            p = f / b.read(f / 'reference.json')['image']
            im = b.rgb(p).astype('f8')
            total = im if total is None else total + im
            sources.append(dict(path=str(p), sha256=b.sha(p), spp=8192))
        halves.append(total / chunks)
    ref = (halves[0] + halves[1]) * .5
    spp = 16384 * chunks
    p = O / f'reference-{spp}spp.npy'
    np.save(p, ref)
    eps = .01 * float(ref.mean())
    noise = (halves[0] - halves[1]) * .5
    meta = dict(spp=spp, chunksPerHalf=chunks, path=str(p), sha256=b.sha(p),
                estimator='reference=(A+B)/2; estimated reference noise=(A-B)/2',
                noise=dict(RMSE=float(np.sqrt(np.mean(noise**2))),
                           relRMSE=float(np.sqrt(np.mean((noise/(ref+eps))**2))),
                           MAPE=float(np.mean(abs(noise)/(ref+eps)))),
                epsilon=eps, sources=sources, filter='Gaussian',
                dimensions=[1440, 2560], physicalSubpixelMetrics=True)
    b.write(meta_path, meta)
    m = b.read(O / 'manifest.json')
    m.update(reference=str(p), referenceSHA256=meta['sha256'], referenceMetadata=meta)
    b.write(O / 'manifest.json', m)


def analyze():
    ORIGINAL_ANALYZE()
    m = b.read(O / 'manifest.json')
    data = b.read(O / 'results.json')
    res = data['results']
    rng = np.random.default_rng(20261014)
    idx = rng.integers(0, 8, (20000, 8))
    adjacent = 'pt' + str(data['matching']['epi']['ptSpp'] + 1)
    data['adjacentComparisons'] = {}
    for k in b.METRICS:
        av = np.array([r[k]**2 for r in res['epi']['errors']])
        bv = np.array([r[k]**2 for r in res[adjacent]['errors']])
        data['adjacentComparisons'][k] = dict(
            squaredErrorRatio=float(av.mean()/bv.mean()),
            pairedSeed95=np.quantile(av[idx].mean(1)/bv[idx].mean(1), [.025, .975]).tolist(),
            timeErrorRatio=res['epi']['timeError'][k]/res[adjacent]['timeError'][k],
            lowerErrorSeeds=int((av < bv).sum()))
    fractions = {k: m['referenceMetadata']['noise'][k] / min(x['means'][k] for x in res.values())
                 for k in ('RMSE', 'relRMSE')}
    data['referenceNoiseFractionOfSmallestError'] = fractions
    data['referenceNoiseThresholdPassed'] = max(fractions.values()) <= .05
    for p, h in m['inputs'].items():
        assert b.sha(Path(p)) == h, p
    for row in b.read(O / 'quality/epi/samples.json'):
        assert not row['statistics']['pointPrimaryHitCacheEnabled']
        assert row['statistics']['freshPaths'] == 4 * 3 * 1440 * 2560
    b.write(O / 'results.json', data)
    lines = ['Gaussian LF four-tree/two-round equal-time benchmark — 14 October 2026', '',
             m['settings'], '', m['timing'], '',
             '| Method | Frame ms | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, x in res.items():
        e, t = x['means'], x['timeError']
        lines.append(f"| {name} | {x['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {e['MAPE']*100:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
    match = data['matching']['epi']
    lines += ['', f"Conservative matched PT: {match['ptSpp']} SPP; pre/post boundary stable: {match['boundaryStable']}.", '',
              'Matched comparison (ratios below one favour EPI):', '', json.dumps(data['comparisons'], indent=2), '',
              'Adjacent PT comparison:', '', json.dumps(data['adjacentComparisons'], indent=2), '',
              m['metrics'], '', m['seedPolicy'], '',
              f"Fresh filtered PT reference: {m['referenceMetadata']['spp']:,} SPP in two independent halves. Estimated split noise: {m['referenceMetadata']['noise']}.",
              f"Reference noise / smallest measured error: {fractions}; 5% threshold passed: {data['referenceNoiseThresholdPassed']}.", '',
              m['interpretation'], '',
              'The Gaussian changes the rendering target, so raw errors cannot be directly compared with the Point-reference errors. Primary-emission separation remains enabled; its filtered contribution is estimated from the four initial trees.', '',
              'Point winner replay matched bitwise; Gaussian identity/inverse and deterministic replay checks passed; GPU reference accumulation agreed with the CPU mean. Every quality arm repeats its first seed bitwise. All effective options, camera, device, scene/calibration and frozen runtime hashes were audited. No production renderer changes.', '',
              'Full-illumination physical-subpixel metrics. No luminance conversion, denoising, temporal reuse, repurposing or accumulated-time comparison. Confidence intervals cover seed variation only, not timing/reference uncertainty.']
    (O / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['validate', 'reference', 'run', 'analyze'])
    args = parser.parse_args()
    prepare()
    if args.stage == 'analyze':
        analyze()
        return
    validate()
    if args.stage == 'validate':
        return
    reference()
    if args.stage == 'reference':
        return
    b.prepare = lambda: None
    b.validate = lambda: None
    b.analyze = analyze
    b.run()
    for chunks in (2, 4):
        if b.read(O / 'results.json')['referenceNoiseThresholdPassed']:
            break
        b.progress('Extending filtered reference to ' + str(16384 * chunks) + ' SPP')
        reference(chunks)
        analyze()
    b.progress('Gaussian equal-time benchmark complete')


if __name__ == '__main__':
    main()

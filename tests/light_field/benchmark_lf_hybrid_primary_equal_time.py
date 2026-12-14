"""LF Hybrid/Reconnection x radius 8/10 with retained primary emission.

Full sampling, native Point Cornell, one tree, three rounds, six gated disk
proposals. Reuse the validated renderer, not its historical timings. No renderer
edits, accumulated rendering, repurposing, or selector changes are made here.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st
import traceback

import numpy as np
import benchmark_primary_emission_shift_radius as p

b = p.b
ROOT = b.ROOT
HISTORY = ROOT / 'build/primary-emission-shift-radius/20261013'
OUT = ROOT / 'build/lf-hybrid-primary-equal-time/20261013'
ARMS = ['lf-hybrid8', 'lf-reconnection8', 'lf-hybrid10', 'lf-reconnection10']
b.OUT = p.OUT = OUT
b.ARMS = p.ARMS = ARMS
read, write, sha, rgb = b.read, b.write, b.sha, b.rgb


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'manifest.json').exists():
        m = read(OUT / 'manifest.json')
        for path, digest in m['controllerSources'].items():
            assert sha(Path(path)) == digest, path
        return
    assert shutil.disk_usage(OUT).free > 20 * (1 << 30)
    b.progress('Freezing validated primary-emission renderer and LF Hybrid factorial')
    history = read(HISTORY / 'manifest.json')
    assert history['status'] == 'complete' and history['frozenInputsUnchanged']
    for rel, digest in history['frozenHashes'].items():
        assert sha(HISTORY / rel) == digest, rel
    for name in ['runtime', 'source']:
        shutil.copytree(HISTORY / name, OUT / name, ignore=b.IGNORE)
    for name in ['lf-worker.py', 'cornell_box.pyscene', 'calibration.json']:
        shutil.copy2(HISTORY / name, OUT / name)
    write(OUT / 'references.json', {'lf': read(HISTORY / 'references.json')['lf']})
    previous = read(HISTORY / 'configs.json')
    configs = {}
    for arm in ARMS + ['lf-pt']:
        cfg = copy.deepcopy(previous['lf-pt' if arm == 'lf-pt' else 'lf-primary'])
        cfg['scene'] = str(OUT / 'cornell_box.pyscene')
        lf = cfg['options']['lightFieldOptions']
        lf['calibrationProfile'] = str(OUT / 'calibration.json')
        if arm != 'lf-pt':
            lf['spatialRadius'] = 8.0 if arm.endswith('8') else 10.0
            cfg['options']['reSTIRPathTracingOptions']['shiftMapping'] = (
                'Hybrid' if 'hybrid' in arm else 'Reconnection')
            assert lf['separatePrimaryEmission'] and not lf['repurposing']
            assert cfg['options']['reSTIRPathTracingOptions']['sampleDI']
        configs[arm] = cfg
    write(OUT / 'configs.json', configs)
    controllers = [Path(__file__), Path(p.__file__), Path(b.__file__),
                   Path(b.__file__).with_name('single_view_equal_time.py'),
                   Path(b.__file__).with_name('diagnose_di_policy_regions.py')]
    for path in controllers:
        shutil.copy2(path, OUT / path.name)
    frozen = {str(path.relative_to(OUT)): sha(path)
              for name in ['runtime', 'source'] for path in b.files(OUT / name)}
    for name in ['lf-worker.py', 'configs.json', 'references.json',
                 'cornell_box.pyscene', 'calibration.json']:
        frozen[name] = sha(OUT / name)
    write(OUT / 'manifest.json', dict(
        status='prepared', controllerSHA256=sha(Path(__file__)),
        controllerSources={str(path): sha(path) for path in controllers},
        frozenHashes=frozen, seeds=b.SEEDS,
        inheritedRenderer=str(HISTORY), inheritedValidation=read(HISTORY / 'validation.json'),
        initialFreeBytes=shutil.disk_usage(OUT).free,
        conditions='Cornell native 1440x2560; Point; full LF sampling (repurposing OFF); '
                   '1 tree; 3 rounds; 6 gated disk proposals; temporal OFF; '
                   'Hybrid/Reconnection x radii 8/10; point primary-hit cache ON. '
                   'Primary emission retained outside reservoirs; first-surface DI reused.',
        timing='2s preconditioning, 24 warmups + 16 fenced frames per process. '
               'Three rotated processes before and after quality; median of six process medians. '
               'PT is the largest integer fitting both timing blocks, with adjacent SPP reported. '
               'Profiler, captures, statistics readback, and seed assignment excluded.',
        quality='Eight independent raw frames per setting. Physical LF component errors; '
                'no luminance conversion, accumulation, denoising, or reference-noise subtraction.'))


def validate():
    if (OUT / 'validation.json').exists():
        assert read(OUT / 'validation.json')['passed']
        return
    checks = []
    for arm in ['lf-hybrid8', 'lf-hybrid10', 'lf-reconnection10']:
        cfg = b.config(arm, seeds=[100000, 204729, 100000])
        cfg['dimensions'] = [144, 256]
        lf = cfg['options']['lightFieldOptions']
        lf.update(neighborDiagnosticSamples=65536, measureReuseSuccess=True, validateTransport=True)
        on = p.launch('validation/' + arm + '-cache-on', cfg, 'lf')
        resolve = p.oracle(on)
        ims = p.images(on)
        assert all(np.isfinite(im).all() and im.min() >= 0 for im in ims)
        assert np.array_equal(ims[0], ims[2]) and not np.array_equal(ims[0], ims[1])
        lf['cachePointPrimaryHits'] = False
        off = p.launch('validation/' + arm + '-cache-off', cfg, 'lf')
        assert all(np.array_equal(x, y) for x, y in zip(ims, p.images(off)))
        stats = []
        for a, z in zip(read(on / 'samples.json'), read(off / 'samples.json')):
            for key, value in a['statistics'].items():
                if 'Failure' in key or 'Checks' in key:
                    assert value == z['statistics'][key], (arm, key)
            stats.append(dict(seed=a['seed'], statistics=a['statistics']))
        checks.append(dict(arm=arm, cacheBitwiseEqual=True, seedReplayBitwiseEqual=True,
                           finiteNonnegative=True, resolve=resolve, transportStatistics=stats))
    for arm, old, spp in [('lf-reconnection10', 'lf-primary', None), ('lf-pt', 'lf-pt15', 15)]:
        folder = p.launch('validation/replay-' + arm,
                          b.config(arm, spp=spp, seeds=[100000]), 'lf')
        prior = HISTORY / 'quality' / old
        assert np.array_equal(p.images(folder)[0], p.images(prior)[0]), arm
        checks.append(dict(arm=arm, nativeHistoricalBitwiseEqual=True, historical=str(prior)))
    write(OUT / 'validation.json', dict(passed=True, checks=checks,
        note='Transport counters are preserved for inspection; cache equivalence is checked '
             'for counters as well as images. Existing renderer unit and estimator tests are inherited.'))
    b.progress('LF Hybrid validation complete', status='validated')


def report(results, regions):
    lines = ['# LF Hybrid with primary-emission separation', '',
             read(OUT / 'manifest.json')['conditions'], '',
             'Primary emission/environment stays in the final image outside reservoirs. '
             'First-surface direct lighting and indirect illumination remain in reservoirs.', '',
             '| Method | Frame ms | PT SPP / ms | RMSE / PT | relRMSE / PT | MAPE % / PT | '
             'Time-error ratios RMSE / relRMSE / MAPE |',
             '|---|---:|---|---|---|---|---|']
    for arm, r in results.items():
        x, y = r['rows']['reuse'], r['rows']['pt']
        e, q = x['metrics'], y['metrics']
        ratios = ' / '.join(f"{r['ratios'][k]['timeError']:.3f}" for k in b.METRICS)
        lines.append(f"| {arm} | {x['frameMs']:.4f} | {y['spp']} / {y['frameMs']:.4f} | "
                     f"{e['RMSE']['mean']:.6f} / {q['RMSE']['mean']:.6f} | "
                     f"{e['relRMSE']['mean']:.6f} / {q['relRMSE']['mean']:.6f} | "
                     f"{100*e['MAPE']['mean']:.4f} / {100*q['MAPE']['mean']:.4f} | {ratios} |")
    lines += ['', 'Eight independent raw frames; lower is better. Ratios below 1 favor ReSTIR. '
              'RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); '
              'MAPE=mean(abs(I-R)/(R+epsilon)), epsilon=.01*mean(R). '
              'Time-error is frame ms * mean(per-seed error squared); MAPE is fractional '
              'and its time product is heuristic.', '', read(OUT / 'manifest.json')['timing'], '',
              '| Arm | Stable PT boundary | Max timing CV / drift | Reference noise / error RMSE, relRMSE | '
              'RMSE difference from PT, paired 95% CI |', '|---|---|---|---|---|']
    for arm, r in results.items():
        noise = r['referenceNoiseFractions']
        ci = r['ratios']['RMSE']['pairedDifferenceCI95']
        lines.append(f"| {arm} | {r['matching']['boundaryStable']} | "
                     f"{100*r['timingMaxCV']:.2f}% / {100*r['timingMaxDrift']:.2f}% | "
                     f"{100*noise['RMSE']:.2f}% / {100*noise['relRMSE']:.2f}% | "
                     f"[{ci[0]:.6f}, {ci[1]:.6f}] |")
    lines += ['', 'A moved integer boundary uses the conservative PT count fitting both blocks. '
              'Adjacent-SPP sensitivity and all per-seed results are in results.json.', '',
              '| Arm | Emitter-region share of MSE | Emitter-region RMS | Other-region RMS |',
              '|---|---:|---:|---:|']
    for arm, r in regions['lf'].items():
        bright, other = r['regions']['bright'], r['regions']['other']
        lines.append(f"| {arm} | {100*bright['fractionOfTotalSquaredError']:.2f}% | "
                     f"{bright['rmsOverSeeds']:.6f} | {other['rmsOverSeeds']:.6f} |")
    lines += ['', 'Diagnostic emitter mask: reference component >=10. This brightness mask '
              'does not alter headline full-image metrics. Masked RMS pools squared error across seeds.', '',
              'Hybrid versus Reconnection at the same radius:', '',
              '| Radius | Frame-time change | RMSE change | relRMSE change | MAPE change |',
              '|---|---:|---:|---:|---:|']
    comparisons = {}
    for radius in [8, 10]:
        h = results[f'lf-hybrid{radius}']['rows']['reuse']
        r = results[f'lf-reconnection{radius}']['rows']['reuse']
        change = dict(frameMs=h['frameMs']/r['frameMs']-1,
                      **{k:h['metrics'][k]['mean']/r['metrics'][k]['mean']-1 for k in b.METRICS})
        comparisons[str(radius)] = change
        lines.append('| ' + str(radius) + ' | ' + ' | '.join(f'{100*v:+.2f}%' for v in change.values()) + ' |')
    historical = read(HISTORY / 'results.json')['arms']
    lines += ['', 'Archived single-view context (previous campaign, not freshly retimed):', '',
              '| Method | Frame ms | PT SPP | RMSE / PT RMSE | RMSE time-error ratio |',
              '|---|---:|---:|---|---:|']
    for arm in ['sv-hybrid8', 'sv-hybrid10', 'sv-reconnection8', 'sv-reconnection10']:
        r = historical[arm]; x, y = r['rows']['reuse'], r['rows']['pt']
        lines.append(f"| {arm} | {x['frameMs']:.4f} | {y['spp']} | "
                     f"{x['metrics']['RMSE']['mean']:.6f} / {y['metrics']['RMSE']['mean']:.6f} | "
                     f"{r['ratios']['RMSE']['timeError']:.3f} |")
    lines += ['', 'The LF and single-view camera domains differ. Compare each with its own PT; '
              'raw cross-domain error is not an estimator ranking. LF uses the validated 16,384-SPP '
              'Point reference; historical single-view uses its 1,048,576-SPP center-ray reference.', '',
              'Validation: Hybrid at both radii and Reconnection at radius 10 reproduce images '
              'bitwise with primary-hit caching disabled; repeated seeds replay exactly. '
              'Retained emission plus the reservoir product reproduces final physical components '
              'bitwise. Native Reconnection and PT15 replay the archived reference-compatible images. '
              'No production shader or binary changes were made.', '']
    write(OUT / 'shift-comparison.json', comparisons)
    (OUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['validate', 'run', 'analyze'])
    args = parser.parse_args()
    try:
        prepare()
        b.launch = p.launch; b.validate = validate; b.diagnose = lambda: None
        b.analyze = p.analyze; p.report = report
        if args.phase == 'validate':
            validate()
        elif args.phase == 'run':
            b.run()
        else:
            p.analyze()
    except BaseException:
        write(OUT / 'failure.json', dict(traceback=traceback.format_exc(),
                                       utc=datetime.now(timezone.utc).isoformat()))
        raise

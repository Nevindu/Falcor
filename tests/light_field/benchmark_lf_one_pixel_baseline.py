"""Explicitly authorized 69.696 mm Continuous/Point Cornell matched-frame campaign.

Reuse the archived protocol and binaries from the completed four-baseline study.
Only the new campaign's calibration/configuration and private diagnostic shaders
are written. The production checkout and the previous campaign remain unchanged.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'build/lf-baseline-ablation/20261021-continuous'
OUT = ROOT / 'build/lf-baseline-ablation/20261021-69p696mm'
LEVEL = '69p696mm'
SPACING = 0.001056

# Import the archived, audited controller rather than a potentially edited copy.
sys.path.insert(0, str(PRIOR / 'tools'))
import benchmark_lf_baseline_ablation as b
b.ROOT = ROOT
b.OUT = OUT
b.SCALES = {LEVEL: SPACING / 0.018409167}
import diagnose_lf_baseline_ablation as diagnostics
import extend_baseline_references as refinement


def prepare():
    if (OUT / 'manifest.json').exists():
        assert b.read(OUT / 'manifest.json')['spacingMeters'] == SPACING
        return
    b.idle()
    assert not OUT.exists(), 'Inspect partial preparation before retrying'
    assert shutil.disk_usage(ROOT).free > 25 * 2**30
    OUT.mkdir(parents=True)
    b.status('Preparing frozen 69.696 mm benchmark')
    old_manifest = b.read(PRIOR / 'manifest.json')
    assert old_manifest['status'] == 'complete'
    for name in ['runtime', 'diagnostic-runtime', 'profile-runtime']:
        shutil.copytree(PRIOR / name, OUT / name, ignore=b.IGNORE)
    for name in ['worker.py', 'cornell_box.pyscene', 'diagnostic-LFReuse.slang',
                 'diagnostic.patch', 'diagnostic-manifest.json']:
        shutil.copy2(PRIOR / name, OUT / name)
    for name in ['diagnostic-build/result.json', 'diagnostic-build/geometry-option.patch',
                 'timer-build/result.json', 'timer-build/timer.patch']:
        dest = OUT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PRIOR / name, dest)
    profile = b.read(PRIOR / 'profiles/full.json')
    profile['camera']['viewSpacing'] = SPACING
    profile['camera']['totalBaseline'] = SPACING * profile['optics']['viewCount']
    profile['profileId'] += '-baseline-' + LEVEL
    profile['provenance'].update(baselineScale=b.SCALES[LEVEL], sourceCampaign=str(PRIOR),
                                 originalProfileSHA256=b.sha(PRIOR / 'profiles/full.json'))
    profile.pop('integrity', None)
    b.write(OUT / f'profiles/{LEVEL}.json', profile)
    configs = {}
    previous = b.read(PRIOR / 'configs.json')
    for arm in ['epi', 'disk', 'pt']:
        cfg = copy.deepcopy(previous['full/' + arm])
        cfg['scene'] = str(OUT / 'cornell_box.pyscene')
        lf = cfg['options']['lightFieldOptions']
        lf['calibrationProfile'] = str(OUT / f'profiles/{LEVEL}.json')
        assert lf['interlacedViewMode'] == 'Continuous' and lf['filter'] == 'Point'
        assert not lf['repurposing'] and (arm == 'pt' or lf['rounds'] == 2)
        configs[LEVEL + '/' + arm] = cfg
    b.write(OUT / 'configs.json', configs)
    archive = OUT / 'tools'
    archive.mkdir()
    for name in ['benchmark_lf_baseline_ablation.py', 'diagnose_lf_baseline_ablation.py',
                 'extend_baseline_references.py']:
        shutil.copy2(PRIOR / 'tools' / name, archive / name)
    shutil.copy2(Path(__file__), archive / Path(__file__).name)
    current_hashes = b.hashes(OUT / 'runtime')
    assert current_hashes == old_manifest['runtimeHashes'], 'Frozen renderer differs'
    b.write(OUT / 'manifest.json', dict(
        status='prepared', createdUTC=datetime.now(timezone.utc).isoformat(),
        sourceCampaign=str(PRIOR), sourceManifestSHA256=b.sha(PRIOR / 'manifest.json'),
        spacingMeters=SPACING, continuousBaselineMeters=66 * SPACING,
        requestedBaseline='69.7 mm rounded; explicit requested spacing 1.056 mm sets exact span 69.696 mm',
        levels={LEVEL: dict(scale=b.SCALES[LEVEL], spacing=SPACING,
            continuousBaseline=66 * SPACING, nominalCenterBaseline=65 * SPACING,
            sha256=b.sha(OUT / f'profiles/{LEVEL}.json'))},
        mode='Continuous', filter='Point', camera=old_manifest['camera'],
        settings=old_manifest['settings'], timing=old_manifest['timing'],
        metrics=old_manifest['metrics'], seeds=b.SEEDS, runtimeHashes=current_hashes,
        controllerSHA256=b.sha(Path(__file__)), workerSHA256=b.sha(OUT / 'worker.py'),
        reference='Independent 16384-SPP reference, doubled if the same 5% noise gate fails; maximum 65536 SPP.',
        initialFreeBytes=shutil.disk_usage(OUT).free))


def validate():
    if (OUT / 'validation.json').exists():
        assert b.read(OUT / 'validation.json')['passed']
        return
    checks = []
    for arm in ['epi', 'disk', 'pt']:
        folder = b.launch('validation/' + LEVEL + '-' + arm,
                          b.config(LEVEL, arm, spp=20 if arm == 'pt' else None,
                                   seeds=[100000, 204729, 100000]))
        rows = b.read(folder / 'samples.json')
        images = [b.rgb(folder / row['image']).view('u4') for row in rows]
        assert np.array_equal(images[0], images[2]), (arm, 'replay')
        assert not np.array_equal(images[0], images[1]), (arm, 'seed variation')
        checks.append(dict(arm=arm, nativeFinite=True, deterministicReplayBitwise=True,
                           seedVariation=True))
    b.write(OUT / 'validation.json', dict(passed=True, checks=checks))


def report():
    path = OUT / LEVEL / 'results.json'
    if not path.exists():
        return
    data = b.read(path)
    b.write(OUT / 'results.json', {LEVEL: data})
    lines = ['# Cornell: 69.696 mm Continuous baseline equal-time benchmark', '',
        'Native 1440 x 2560; 66-view Continuous domain; point sampling; view spacing 1.056 mm; '
        'convergence 1.2 m; unchanged camera FOV. Four initial RIS trees, two reuse rounds, '
        'six proposal slots, Hybrid shifts, full sampling, temporal OFF. Primary emission '
        'separated; reflected direct lighting reused. Uniform EPI: eight bins, three rows. '
        'Gated disk: single-view disk sequence, radius eight panel pixels, normal/depth gating, no refill.', '',
        'Same frozen renderer, worker, quality seeds, timing protocol and error formulas as the '
        'completed four-baseline campaign. Each selector has its own matched PT count. '
        'PT SPP must fit in both pre-quality and post-quality timing blocks. Adjacent SPP is retained.', '',
        '| Method | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    flat = []
    for name, row in data['rows'].items():
        e = row['mean']; te = row['timeMeanSquare']
        lines.append(f"| {name} | {row['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {te['RMSE']:.6f} | {te['relRMSE']:.6f} | {te['MAPE']:.6f} |")
        flat.append(dict(method=name, frameMs=row['frameMs'], **e,
            **{'t_mean_'+k+'_squared':te[k] for k in b.METRICS},
            **{'t_square_of_mean_'+k:row['timeSquareMean'][k] for k in b.METRICS}))
    with (OUT / 'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines += ['', 'Time uses milliseconds. Errors score all 11,059,200 physical subpixel values '
        'in linear full illumination, without luminance conversion. epsilon = 0.01 mean(reference). '
        'RMSE = sqrt(mean((I-R)^2)); relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2)); '
        'MAPE = mean(abs(I-R)/(R+epsilon)). MAPE time-error uses fractions.', '',
        'The table uses t mean(per-seed E²). JSON/CSV also contain t (mean per-seed E)², '
        'the presentation convention. These are distinct.', '',
        '| Reuse | Matched PT SPP | RMSE ratio | relRMSE ratio | MAPE ratio | RMSE time-error ratio | relRMSE time-error ratio | MAPE time-error ratio |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    boundary_notes = []
    for arm in ['epi', 'disk']:
        c = data['comparisons'][arm]; m = data['matching'][arm]
        vals = [c[k]['errorRatio'] for k in b.METRICS] + [c[k]['timeErrorRatio'] for k in b.METRICS]
        lines.append(f"| {arm} | {m['ptSPP']} | " + ' | '.join(f'{v:.6f}' for v in vals) + ' |')
        if not m['boundaryStable']:
            boundary_notes.append(f"**{arm} timing boundary is not stable across blocks; inspect adjacent PT sensitivity.**")
    for note in boundary_notes:
        lines += ['', note]
    lines += ['', 'Ratios below one favor reuse. Paired bootstrap intervals in JSON cover seed variation, '
        'not timing or reference uncertainty.', '',
        f"Reference: {data['reference']['spp']:,} SPP. Estimated noise/error fractions: " +
        ', '.join(f'{k}={100*v:.3f}%' for k,v in data['referenceNoiseFraction'].items()) +
        f". Passes 5% gate: {data['referencePasses5Percent']}."]
    if 'adjacentComparisons' in data:
        lines += ['', '| Reuse | Adjacent PT | PT time relative to reuse | RMSE ratio | RMSE time-error ratio |',
            '|---|---:|---:|---:|---:|']
        for arm, adj in data['adjacentComparisons'].items():
            lines.append(f"| {arm} | {adj['ptSPP']} | {100*(adj['ptTimeOverReuseTime']-1):+.3f}% | {adj['metrics']['RMSE']['errorRatio']:.6f} | {adj['metrics']['RMSE']['timeErrorRatio']:.6f} |")
        a = data['rows']['epi']; d = data['rows']['disk']
        lines += ['', 'For this camera configuration, gated disk has '
            f"{100*(1-d['mean']['RMSE']/a['mean']['RMSE']):.2f}% lower RMSE than EPI while taking "
            f"{100*(1-d['frameMs']/a['frameMs']):.2f}% less frame time. "
            'The near-equal-time PT23 and PT19 comparisons are useful alongside the strict '
            'both-block matches PT22 and PT18.']
        for arm, adj in data['adjacentComparisons'].items():
            reductions = ', '.join(f"{k} {100*(1-adj['metrics'][k]['errorRatio']):.2f}%" for k in b.METRICS)
            ci = adj['metrics']['RMSE']['pairedMSE95']
            lines += ['', f"{arm} versus PT{adj['ptSPP']} error reductions: {reductions}. "
                f"Paired MSE ratio 95% interval: [{ci[0]:.6f}, {ci[1]:.6f}]. "
                'This interval excludes timing and reference uncertainty.']
    if (OUT / 'stage-profiles.json').exists():
        stages = b.read(OUT / 'stage-profiles.json')['summary'][LEVEL]
        lines += ['', '| Method | Initial ms | Selection ms | Shift ms | Merge ms | Profiled GPU frame ms |',
                  '|---|---:|---:|---:|---:|---:|']
        for arm, v in stages.items():
            lines.append('| '+arm+' | '+' | '.join(f'{v[k]:.3f}' for k in ['initialMs','selectionMs','shiftMs','mergeMs','gpuFrameMs'])+' |')
        lines += ['', 'Private verified timer build, two reversed-order processes per selector; '
            'profile images match the uninstrumented controls bitwise. Headline frame times above '
            'use the frozen uninstrumented build. Stage scopes need not sum to fenced frame time.']
    if (OUT / 'reuse-diagnostics.json').exists():
        diag = b.read(OUT / 'reuse-diagnostics.json')[LEVEL]
        lines += ['', '| Method | Round | Filled slots | Positive forward shifts % | Reconnection occlusion % | Median surface separation mm | RMSE (4 seeds) |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for arm, v in diag.items():
            for r in v['rounds']:
                lines.append(f"| {arm} | {r['round']} | {r['globalMeanFilled']:.4f} | {100*r['forwardPositiveFraction']:.3f} | {100*r['occludedFractionOfSegmentQueries']:.3f} | {1000*r['geometry']['surfaceDistanceMedianMeters']:.4f} | {r['errors']['RMSE']:.6f} |")
        lines += ['', 'Four-seed untimed diagnostics: image parity, exact one-round neighbour prefix, '
            'and reservoir-plus-primary-emission reconstruction checks. Filled slots are addresses, '
            'not necessarily active shifts. Geometry uses regularly sampled targets.']
    lines += ['', 'This is a matched-frame comparison, not a five-second accumulation test. '
        'Changing baseline changes the target light field; its reference was rendered independently. '
        'The +/-1 pixel criterion concerns finite Cornell surfaces per view unit, not miss rays '
        'or displacement over the whole camera array.', '', 'Source campaign: '+str(PRIOR),
        'Frozen controller and helpers: tools/. Full precision: results.json and results.csv.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


b.report = report


def finalize():
    data = b.read(OUT / LEVEL / 'results.json')
    ids = np.random.default_rng(20261021).integers(0, 8, (20000, 8))
    data['adjacentComparisons'] = {}
    for arm, match in data['matching'].items():
        a = data['rows'][arm]; p = data['rows'][f"pt{match['ptSPP']+1}"]
        metrics = {}
        for k in b.METRICS:
            av = np.array([x[k] for x in a['errors']]); pv = np.array([x[k] for x in p['errors']])
            metrics[k] = dict(errorRatio=float(av.mean()/pv.mean()),
                timeErrorRatio=a['timeMeanSquare'][k]/p['timeMeanSquare'][k],
                timeErrorRatioSquareOfMean=a['timeSquareMean'][k]/p['timeSquareMean'][k],
                pairedMSE95=np.quantile((av[ids]**2).mean(1)/(pv[ids]**2).mean(1), [.025,.975]).tolist())
        data['adjacentComparisons'][arm] = dict(ptSPP=match['ptSPP']+1,
            ptTimeOverReuseTime=p['frameMs']/a['frameMs'], metrics=metrics)
    b.write(OUT / LEVEL / 'results.json', data)
    manifest = b.read(OUT / 'manifest.json')
    assert b.hashes(OUT / 'runtime') == manifest['runtimeHashes']
    assert b.sha(OUT / f'profiles/{LEVEL}.json') == manifest['levels'][LEVEL]['sha256']
    for arm in ['epi', 'disk']:
        analysis = b.read(OUT / f'{LEVEL}/diagnostics/{arm}-r2/analysis.json')
        assert len(analysis['rows']) == 4 and all(r['productionImageBitwise'] for r in analysis['rows'])
    assert (OUT / 'stage-profiles.json').exists()
    report()
    manifest.update(status='complete', completedUTC=datetime.now(timezone.utc).isoformat(),
                    frozenRuntimeUnchanged=True, referencePasses5Percent=data['referencePasses5Percent'])
    b.write(OUT / 'manifest.json', manifest)
    b.status('69.696 mm benchmark complete', report=str(OUT / 'REPORT.md'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['prepare', 'validate', 'main', 'diagnostics', 'profiles', 'finalize', 'all'])
    phase = p.parse_args().phase
    prepare()
    if phase == 'prepare': return
    validate()
    if phase == 'validate': return
    if phase in ['main', 'all']:
        b.reference(LEVEL)
        b.run_level(LEVEL)
        refinement.main()
        report()
    if phase in ['diagnostics', 'all']: diagnostics.run_diagnostics()
    if phase in ['profiles', 'all']: diagnostics.profiles()
    if phase in ['finalize', 'all']: finalize()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if OUT.exists(): b.status('69.696 mm campaign stopped for inspection', traceback=traceback.format_exc())
        raise

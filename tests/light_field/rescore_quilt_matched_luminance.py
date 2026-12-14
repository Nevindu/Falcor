"""Rescore the two saved, non-temporal SSA-8/PT quilt campaigns. No rendering."""
from datetime import datetime, timezone
from pathlib import Path
import html
import os

import numpy as np

from analyze_quilt_ssa8_matched_pt import reference
from analyze_quilt_schedules import paired
from single_view_equal_time import read, write, rgb, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'build/lf-quilt-lambertian-support/20261028'
OUT = BASE / 'non-temporal-luminance-analysis'
COEFFICIENTS = {
    'Rec709': np.array([.2126, .7152, .0722], dtype='f8'),
    'reservoirTarget': np.array([.299, .587, .114], dtype='f8'),
}
CAMPAIGNS = {
    'single': dict(folder='ssa8-matched-pt', label='Single frame, 1 initial tree, SSA-8', arms=['reuse', 'pt']),
    'offline': dict(folder='ssa8-offline5s-32tree', label='Offline five-second budget, 32 initial trees, SSA-8', arms=['SSA-8', 'PT']),
}


def sums(error, noise):
    """Scalar conversion precedes squaring; chunked FP64 accumulation."""
    totals = {name: np.zeros(3, dtype='f8') for name in ['RGB', *COEFFICIENTS]}
    for start in range(0, error.shape[0], 64):
        e = error[start:start+64]
        n = noise[start:start+64]
        totals['RGB'] += [np.sum(e*e), np.sum(n*n), np.sum(e*n)]
        for name, w in COEFFICIENTS.items():
            es = np.einsum('...c,c->...', e, w)
            ns = np.einsum('...c,c->...', n, w)
            totals[name] += [np.sum(es*es), np.sum(ns*ns), np.sum(es*ns)]
    pixels = error.shape[0]*error.shape[1]
    return {name: dict(zip(['mse', 'referenceNoiseMSE', 'cross'], (v/(pixels*(3 if name == 'RGB' else 1))).tolist()))
            for name, v in totals.items()}


def score_campaign(key, cfg, emitter):
    folder = BASE/cfg['folder']
    saved = read(folder/'analysis/scores.json')
    summary = read(folder/'analysis/summary.json')
    level = read(folder/'reference-level.json')
    assert sha(folder/'reference-level.json') == saved['referenceLevelSHA256']
    assert sha(folder/'matching.json') == saved['matchingSHA256']
    print(f'{key}: reading and checking {level["spp"]}-spp reference', flush=True)
    ref, noise, inputs = reference(level)
    expected = {r['path']: r['sha256'] for r in saved['referenceInputs']}
    assert len(inputs) == len(expected)
    for row in inputs:
        assert row['sha256'] == expected[row['path']]
    assert ref.shape == (4092, 4092, 3)
    assert np.max(abs(ref.reshape(-1, 3)[emitter]-[85., 60., 20.])) < 1e-5
    ref.reshape(-1, 3)[emitter] = 0
    noise.reshape(-1, 3)[emitter] = 0
    result = dict(label=cfg['label'], campaign=str(folder), referenceSPP=level['spp'],
                  seeds=saved['seeds'], referenceInputs=inputs, arms={}, comparisons={},
                  sourceHashes={str(folder/p): sha(folder/p) for p in [
                      'analysis/scores.json', 'analysis/summary.json', 'reference-level.json', 'matching.json']})
    assert len(saved['seeds']) == 16
    for arm in cfg['arms']:
        old = saved['arms'][arm]
        old_mses = old['regions']['full']['perSeedMSE'] if key == 'single' else old['perSeedMSE']
        assert [r['seed'] for r in old['inputs']] == saved['seeds']
        scores = {name: [] for name in ['RGB', *COEFFICIENTS]}
        deviations = []
        props = []
        for i, row in enumerate(old['inputs']):
            p = Path(row['path'])
            assert sha(p) == row['sha256'], p
            prop_path = p.parent/'effective-properties.json'
            if prop_path.exists() and str(prop_path) not in props:
                prop = read(prop_path)
                assert prop['reSTIRPathTracingOptions']['useTemporalResampling'] is False
                props.append(str(prop_path))
            image = rgb(p, [4092, 4092]).astype('f8')
            values = image.reshape(-1, 3)[emitter]
            assert np.array_equal(values.min(0), values.max(0))
            expected_light = np.array(old['primaryEmissionAudit']['measuredPerSeed'][i])
            assert np.array_equal(values[0], expected_light)
            image.reshape(-1, 3)[emitter] = 0
            image -= ref
            measured = sums(image, noise)
            del image, values
            deviation = abs(measured['RGB']['mse']-old_mses[i])
            assert deviation < 1e-12, (key, arm, i, deviation)
            deviations.append(deviation)
            for name, r in measured.items():
                scores[name].append(dict(seed=row['seed'], MSE=r['mse'],
                    halfA=r['mse']+r['referenceNoiseMSE']-2*r['cross'],
                    halfB=r['mse']+r['referenceNoiseMSE']+2*r['cross']))
            print(f'{key}/{arm}: rescored {i+1}/16, Rec709 MSE {measured["Rec709"]["mse"]:.8g}', flush=True)
        time_row = next(r for r in summary['rows'] if r.get('key', r.get('arm')) == arm)
        seconds = time_row['timeMs']/1000 if key == 'single' else time_row['meanSeconds']
        metrics = {}
        for name, rows in scores.items():
            mse = float(np.mean([r['MSE'] for r in rows]))
            floor = measured[name]['referenceNoiseMSE']
            metrics[name] = dict(MSE=mse, RMSE=float(np.sqrt(mse)), perSeed=rows,
                                 referenceNoiseMSE=floor, referenceNoiseFraction=floor/mse,
                                 referenceNoiseSubtractedMSE=mse-floor, secondsTimesMSE=seconds*mse)
        result['arms'][arm] = dict(metrics=metrics, seconds=seconds, originalTiming=time_row,
            maxOriginalRGBDeviation=max(deviations), inputs=old['inputs'], effectivePropertiesChecked=props)
    reuse, pt = [result['arms'][a] for a in cfg['arms']]
    for name in ['RGB', *COEFFICIENTS]:
        a, b = reuse['metrics'][name], pt['metrics'][name]
        c = paired([r['MSE'] for r in a['perSeed']], [r['MSE'] for r in b['perSeed']], 2)
        c['referenceHalves'] = [paired([r[h] for r in a['perSeed']], [r[h] for r in b['perSeed']], 2) for h in ['halfA', 'halfB']]
        sign = lambda r: -1 if r['ci95'][1] < 0 else 1 if r['ci95'][0] > 0 else 0
        c['halfConclusionStable'] = all(sign(r) == sign(c) for r in c['referenceHalves'])
        c['reuseOverPT'] = a['MSE']/b['MSE']
        c['timeMSEReuseOverPT'] = a['secondsTimesMSE']/b['secondsTimesMSE']
        c['noiseSubtractedReuseOverPT'] = a['referenceNoiseSubtractedMSE']/b['referenceNoiseSubtractedMSE']
        result['comparisons'][name] = c
    write(OUT/f'{key}.json', result)
    return result


def report(results):
    def link(path, label):
        return f'<a href="{html.escape(Path(os.path.relpath(path, OUT)).as_posix())}">{html.escape(label)}</a>'
    content = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>Non-temporal quilt matched PT: luminance rescore</title>',
        '<style>body{font:16px/1.6 system-ui;max-width:1150px;margin:36px auto;padding:0 24px;color:#233747}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #d1dce4;padding:10px}td:first-child,th:first-child{text-align:left}th{background:#edf3f7}.scroll{overflow:auto}h2{margin-top:36px}a{color:#086e9d}.note{background:#fff3d9;padding:16px}</style>',
        '<h1>Non-temporal quilt reuse, rescored in luminance</h1>',
        '<p>Falcor 9 · Lambertian Cornell with emission-only light · 4092×4092, 66 views · 18.409167 mm/view · SSA-8: two radius-10 spatial rounds, then one Pure EPI-8 round, six neighbors per round · temporal reuse off.</p>',
        '<p>Saved images only: no new rendering, timing, sampling-target change or decoupled shading. Both accepted campaigns are included. Each original set of sixteen seeds is scored independently against its original reference, with the original fixed primary-emission mask. Black/padding and emitter pixels remain in the whole-quilt denominator, matching the original RGB metric.</p>',
        '<p>Rec.709 luminance: Y = 0.2126R + 0.7152G + 0.0722B, applied to linear HDR before squaring errors. Reservoir-target diagnostic: 0.299R + 0.587G + 0.114B. No tone mapping, gamma conversion or averaging across seeds before scoring. RGB MSE averages three channel squared errors; scalar MSE averages one scalar squared error. Compare methods within a metric, not absolute MSE magnitudes across metrics.</p>']
    for key, r in results.items():
        arms = CAMPAIGNS[key]['arms']
        content += [f'<h2>{html.escape(r["label"])}</h2>',
                    f'<p>Reference: {r["referenceSPP"]:,} spp. Original measured times: SSA {r["arms"][arms[0]]["seconds"]:.6f} s, PT {r["arms"][arms[1]]["seconds"]:.6f} s. '+link(Path(r['campaign'])/'analysis/report.html', 'Original benchmark report')+'</p>',
                    '<div class="scroll"><table><tr><th>Metric</th><th>SSA MSE</th><th>PT MSE</th><th>SSA change vs PT</th><th>SSA wins / 16</th><th>Adjusted difference CI, scaled by PT mean</th></tr>']
        for name, label in [('RGB', 'RGB'), ('Rec709', 'Rec.709 luminance'), ('reservoirTarget', 'Reservoir target (diagnostic)')]:
            a, b = [r['arms'][arm]['metrics'][name] for arm in arms]
            c = r['comparisons'][name]
            content.append(f'<tr><td>{label}</td><td>{a["MSE"]:.9g}</td><td>{b["MSE"]:.9g}</td><td>{c["relativePercent"]:+.2f}%</td><td>{c["seedsLower"]}</td><td>[{c["relativeCI95"][0]:+.2f}%, {c["relativeCI95"][1]:+.2f}%]</td></tr>')
        content += ['</table></div>', '<p>Negative change favors SSA. These are exploratory paired t(15) intervals, Bonferroni-adjusted for the two campaign comparisons within each metric. The percentage interval scales the MSE-difference interval by the observed PT mean; it is not a ratio confidence interval.</p>',
                    '<table><tr><th>Metric</th><th>Reference noise / SSA MSE</th><th>Reference noise / PT MSE</th><th>Both half-reference conclusions stable?</th><th>Time×MSE SSA/PT</th></tr>']
        for name in ['RGB', *COEFFICIENTS]:
            a, b = [r['arms'][arm]['metrics'][name] for arm in arms]
            c = r['comparisons'][name]
            content.append(f'<tr><td>{name}</td><td>{100*a["referenceNoiseFraction"]:.2f}%</td><td>{100*b["referenceNoiseFraction"]:.2f}%</td><td>{c["halfConclusionStable"]}</td><td>{c["timeMSEReuseOverPT"]:.4f}</td></tr>')
        content += ['</table>', '<p>'+link(OUT/f'{key}.json', 'Per-seed metrics, uncertainty, hashes and original timing')+'</p>']
    content += ['<h2>Interpretation and validation</h2>',
        '<p>Luminance answers whether scalar light intensity is accurate; RGB includes visible color errors. The renderer has not changed. Choosing a different evaluation metric can change the ranking but cannot remove colored speckles. These results should accompany the original RGB comparisons. A luminance win is not evidence that the rendered color image is better.</p>',
        '<p>All 64 scored capture hashes and all reference input hashes match the archived records. Every per-seed RGB MSE is reproduced within 1e−12. Primary-emission values match their original audits. Each reference is reconstructed from its original independent equal-sample halves. Their half-difference estimates the full reference noise; headline MSE retains that noise. Noise-subtracted values are sensitivity estimates only. A large reference-floor fraction limits claims about absolute error, even if the paired difference and half-reference conclusions are stable.</p>',
        '<p>'+link(OUT/'results.json', 'Combined results and definitions')+' · '+link(Path(__file__), 'Reproducible analysis script')+'</p></html>']
    (OUT/'report.html').write_text('\n'.join(content), encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True)
    maskpath = BASE/'analysis/primary-emitter-mask.npz'
    emitter = np.load(maskpath)['mask']
    result = dict(createdUTC=datetime.now(timezone.utc).isoformat(), renderProcessesLaunched=0,
        primaryMetric='Rec709 luminance MSE; original RGB retained; reservoir target exploratory',
        scalarCoefficients={k: v.tolist() for k, v in COEFFICIENTS.items()},
        scoring='Average per-seed full-quilt emission-separated MSE. Linear HDR scalar conversion before squared error. Original timing retained.',
        confidence='Paired seed differences, t(15), family of two campaign comparisons per metric; post-hoc exploratory reanalysis.',
        mask=dict(path=str(maskpath), sha256=sha(maskpath)), scriptSHA256=sha(Path(__file__)), campaigns={})
    for key, cfg in CAMPAIGNS.items():
        result['campaigns'][key] = score_campaign(key, cfg, emitter)
    write(OUT/'results.json', result)
    report(result['campaigns'])
    (OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    for key, r in result['campaigns'].items():
        print(key, {m: r['comparisons'][m]['relativePercent'] for m in r['comparisons']}, flush=True)
    print(OUT/'report.html', flush=True)


if __name__ == '__main__':
    main()

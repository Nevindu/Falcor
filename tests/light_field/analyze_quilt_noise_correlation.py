"""Measure noise covariance from the saved strict Lambertian quilt captures.

No renderer is launched. Pair locations depend only on the saved geometry.
Means are removed per pixel across seeds, never across scene locations.
Uncertainty resamples the eight whole-frame seeds, not individual pixels.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from single_view_equal_time import read, write, rgb, sha
from analyze_quilt_lambertian_support import geometry, student_t_quantile
from benchmark_quilt_lambertian_support import OUT, ARMS, PARENT

W, TW, TH = 4092, 372, 682
LUMA = np.array([.299, .587, .114], dtype='f8')
ANGULAR_LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 65]
SPATIAL_LAGS = [1, 2, 4, 8, 10, 16, 32]
COHORTS = ['surface_pairs', 'same_plane', 'all65_same_plane']
LABELS = dict(zip(ARMS, ['Spatial-only', 'EPI-6', 'EPI-12', 'EPI-32', 'EPI-65']))
DEST = OUT / 'analysis/noise-correlation'


def pixel_id(x, y, view):
    return ((5-view//11)*TH+y)*W + (view % 11)*TW+x


def moment_matrices(a, b):
    """a,b: [seed, observation]; float64 and per-location centering."""
    a = np.asarray(a, dtype='f8'); b = np.asarray(b, dtype='f8')
    a = a-a.mean(axis=0); b = b-b.mean(axis=0)
    return np.stack([a@a.T, b@b.T, a@b.T])


def estimate(matrices, observations, indices=None):
    n = matrices.shape[-1]
    if indices is not None:
        matrices = matrices[:, indices][:, :, indices]
        n = len(indices)
    # Re-center the selected seeds as well: needed by delete-one jackknife.
    moments = (np.trace(matrices, axis1=1, axis2=2)-matrices.sum(axis=(1, 2))/n)/((n-1)*observations)
    va, vb, cov = (float(v) for v in moments)
    assert va > 0 and vb > 0, moments
    rho = cov / math.sqrt(va*vb)
    assert abs(rho) <= 1+1e-10, rho
    return dict(rho=rho, covariance=cov, varianceA=va, varianceB=vb)


def with_uncertainty(matrices, observations):
    n = matrices.shape[-1]; indices = np.arange(n)
    result = estimate(matrices, observations)
    leave = [estimate(matrices, observations, indices[indices != i]) for i in indices]
    result['leaveOneSeedOut'] = leave
    t = student_t_quantile(.975, n-1)
    for metric in ('rho', 'covariance'):
        v = np.array([r[metric] for r in leave])
        se = float(np.sqrt((n-1)/n*np.sum((v-v.mean())**2)))
        result[metric+'JackknifeSE'] = se
        result[metric+'CI95'] = [result[metric]-t*se, result[metric]+t*se]
    result['fourSeedHalves'] = [estimate(matrices, observations, indices[:n//2]),
                               estimate(matrices, observations, indices[n//2:])]
    return result


def self_checks():
    rng = np.random.default_rng(20261028)
    x = rng.normal(size=(8, 100000)); z = rng.normal(size=x.shape)
    y = .6*x+.8*z
    moments = moment_matrices(x, y)
    estimate_full = estimate(moments, x.shape[1])
    assert abs(estimate_full['rho']-.6) < .01
    assert abs(estimate(moment_matrices(x, z), x.shape[1])['rho']) < .01
    pattern = rng.normal(size=x.shape[1])*100
    assert np.allclose(moments, moment_matrices(x+pattern, y-pattern*3), rtol=1e-10, atol=1e-8)
    idx = np.array([0, 1, 3, 4, 5, 6, 7])
    sub = estimate(moments, x.shape[1], idx)
    direct = estimate(moment_matrices(x[idx], y[idx]), x.shape[1])
    assert all(np.isclose(sub[k], direct[k], rtol=1e-12) for k in sub)
    assert np.isclose(estimate(moment_matrices(x, x), x.shape[1])['rho'], 1.)
    assert np.isclose(estimate(moment_matrices(x, 2*y), x.shape[1])['rho'], estimate_full['rho'])
    return dict(passed=True, syntheticRho06=estimate_full['rho'],
                independentRho=estimate(moment_matrices(x, z), x.shape[1])['rho'],
                checks=['independent noise', 'known correlation', 'per-pixel static-signal invariance',
                        'delete-one recentering versus direct computation', 'self correlation', 'scale invariance'])


def make_pairs():
    module, g, masks = geometry()
    depth, obj, pos, normal = module.hit(g['target'])
    surface = (obj > 0) & (obj != 8) & ~g['miss']
    valid_depth = surface & np.isfinite(depth) & np.isfinite(g['depth'])
    validation = dict(targetCount=len(obj), surfaceTargets=int(surface.sum()),
                      hitMismatch=int(np.sum((obj != 0) != ~g['miss'])),
                      maxDepthError=float(np.max(abs(depth[valid_depth]-g['depth'][valid_depth]))))
    assert validation['hitMismatch'] < 10 and validation['maxDepthError'] < 1e-3
    groups = []
    for kind, lags in [('angular', ANGULAR_LAGS), ('horizontal', SPATIAL_LAGS), ('vertical', SPATIAL_LAGS)]:
        for lag in lags:
            parts = []
            for direction in [-1, 1]:
                view = g['view'] + (direction*lag if kind == 'angular' else 0)
                x, y = g['x'].copy(), g['y'].copy()
                if kind == 'angular':
                    # Match the shader's FP32 EPI projection and nearest-pixel rule.
                    x = np.floor(x.astype('f4')+g['shear']*np.float32(direction*lag)+np.float32(.5)).astype('i8')
                elif kind == 'horizontal':
                    x += direction*lag
                else:
                    y += direction*lag
                inside = surface & (view >= 0) & (view < 66) & (x >= 0) & (x < TW) & (y >= 0) & (y < TH)
                source = np.flatnonzero(inside)
                q = pixel_id(x[inside], y[inside], view[inside])
                _, qo, qp, qn = module.hit(q)
                valid = (qo > 0) & (qo != 8)
                source, q, qo, qp, qn = source[valid], q[valid], qo[valid], qp[valid], qn[valid]
                same = (qo == obj[source]) & (np.sum(qn*normal[source], axis=1) > .999)
                all65 = same & masks['all65_same_plane'][source]
                distance = np.linalg.norm(qp-pos[source], axis=1)
                parts.append((g['target'][source], q, same, all65, distance, source))
            p, q, same, all65, distance, source = [np.concatenate([part[i] for part in parts]) for i in range(6)]
            assert len(p) and np.all(p != q)
            px, py, pv = module.coords(p); qx, qy, qv = module.coords(q)
            if kind == 'angular':
                assert np.all(abs(pv-qv) == lag) and np.all(py == qy)
            else:
                assert np.all(pv == qv)
                assert np.all(abs(px-qx)+abs(py-qy) == lag)
            groups.append(dict(key=f'{kind}_{lag}', kind=kind, lag=lag, p=p, q=q,
                               masks=dict(surface_pairs=np.ones(len(p), bool), same_plane=same, all65_same_plane=all65),
                               distance=distance, source=source))
    ids = np.unique(np.concatenate([r[k] for r in groups for k in ('p', 'q')]))
    for r in groups:
        r['pi'] = np.searchsorted(ids, r.pop('p'))
        r['qi'] = np.searchsorted(ids, r.pop('q'))
    metadata = {}
    for r in groups:
        metadata[r['key']] = dict(kind=r['kind'], lag=r['lag'], cohorts={})
        for cohort, mask in r['masks'].items():
            metadata[r['key']]['cohorts'][cohort] = dict(
                pairCount=int(mask.sum()), uniqueAnchorCount=int(len(np.unique(r['source'][mask]))),
                medianWorldSeparationMeters=float(np.median(r['distance'][mask])),
                p90WorldSeparationMeters=float(np.percentile(r['distance'][mask], 90)))
    metadata['spatial_1'] = dict(kind='spatial', lag=1, cohorts={c:dict(pairCount=sum(
        metadata[k]['cohorts'][c]['pairCount'] for k in ('horizontal_1', 'vertical_1'))) for c in COHORTS})
    # Compact exact pair provenance; no pixel values or renderer data are changed.
    arrays = dict(sampledPixelIDs=ids, targetIDs=g['target'])
    for r in groups:
        arrays[r['key']+'_p'] = r['pi'].astype('u4'); arrays[r['key']+'_q'] = r['qi'].astype('u4')
        arrays[r['key']+'_same'] = r['masks']['same_plane']; arrays[r['key']+'_all65'] = r['masks']['all65_same_plane']
    np.savez_compressed(DEST/'pairs.npz', **arrays)
    return groups, ids, metadata, validation


def measure_arm(arm, groups, ids, metadata, seeds):
    start = time.monotonic(); folder = OUT/'quality'/arm
    rows = read(folder/'samples.json')
    assert [r['seed'] for r in rows] == seeds
    frames = np.empty((len(rows), len(ids), 3), 'f4')
    files = []
    for i, row in enumerate(rows):
        path = folder/row['image']
        frame = rgb(path, (W, W))
        frames[i] = frame.reshape(-1, 3)[ids]
        files.append(dict(path=str(path), seed=row['seed'], bytes=path.stat().st_size, sha256=sha(path)))
        del frame
        print(f'Read {arm} seed {i+1}/{len(rows)}', flush=True)
    # Primary emission is deterministic and disappears under seed centering;
    # emitter/miss endpoints were also explicitly excluded using geometry.
    luminance = frames.astype('f8')@LUMA
    moments = {}; results = {}
    for r in groups:
        key = r['key']; results[key] = {}
        for cohort, mask in r['masks'].items():
            p, q = r['pi'][mask], r['qi'][mask]
            results[key][cohort] = {}
            for channel in ['luminance', 'rgb']:
                values = luminance if channel == 'luminance' else frames
                a = values[:, p].reshape(len(rows), -1)
                b = values[:, q].reshape(len(rows), -1)
                m = moment_matrices(a, b)
                name = f'{key}__{cohort}__{channel}'; moments[name] = m
                results[key][cohort][channel] = with_uncertainty(m, a.shape[1])
    for cohort in COHORTS:
        results.setdefault('spatial_1', {})[cohort] = {}
        for channel in ['luminance', 'rgb']:
            m = sum(moments[f'{kind}_1__{cohort}__{channel}'] for kind in ['horizontal', 'vertical'])
            observations = metadata['spatial_1']['cohorts'][cohort]['pairCount']*(3 if channel == 'rgb' else 1)
            moments[f'spatial_1__{cohort}__{channel}'] = m
            results['spatial_1'][cohort][channel] = with_uncertainty(m, observations)
    np.savez_compressed(DEST/f'{arm}-moments.npz', **moments)
    output = dict(arm=arm, files=files, results=results, wallSeconds=time.monotonic()-start,
                  analyzerSHA256=sha(Path(__file__)))
    write(DEST/f'{arm}.json', output)
    print(f'Completed {arm} in {output["wallSeconds"]:.1f}s', flush=True)
    return output


def comparison(a, b, adjusted=False):
    n = len(a['leaveOneSeedOut'])
    result = {}
    for metric in ('rho', 'covariance'):
        difference = a[metric]-b[metric]
        leave = np.array([x[metric]-y[metric] for x, y in zip(a['leaveOneSeedOut'], b['leaveOneSeedOut'])])
        se = float(np.sqrt((n-1)/n*np.sum((leave-leave.mean())**2)))
        t = student_t_quantile(1-.05/(2*(8 if adjusted else 1)), n-1)
        halves = [x[metric]-y[metric] for x, y in zip(a['fourSeedHalves'], b['fourSeedHalves'])]
        result[metric] = dict(difference=difference, jackknifeSE=se, ci95=[difference-t*se, difference+t*se],
                              leaveOneOutRange=[float(leave.min()), float(leave.max())], fourSeedHalfDifferences=halves,
                              familyAdjusted=adjusted)
    return result


def make_report(protocol, arms, metadata):
    primary = {}; all_comparisons = {}
    for arm in ARMS[1:]:
        all_comparisons[arm] = {}
        for key in arms[arm]['results']:
            all_comparisons[arm][key] = {}
            for cohort in COHORTS:
                all_comparisons[arm][key][cohort] = {}
                for channel in ['luminance', 'rgb']:
                    headline = key in ['angular_1', 'spatial_1'] and cohort == 'same_plane' and channel == 'luminance'
                    a = arms[arm]['results'][key][cohort][channel]
                    b = arms['spatial_r10']['results'][key][cohort][channel]
                    c = comparison(a, b, headline)
                    all_comparisons[arm][key][cohort][channel] = c
                    if headline: primary.setdefault(arm, {})[key] = c
    rows = []
    old = read(OUT/'analysis/summary.json')['rows']
    for arm, quality in zip(ARMS, old):
        assert quality['arm'] == arm
        row = dict(arm=arm, MSE=quality['MSE'], MSEChangePercent=quality['MSEChangePercent'])
        for key in ['angular_1', 'spatial_1', 'horizontal_1', 'vertical_1']:
            row[key] = arms[arm]['results'][key]['same_plane']['luminance']
        rows.append(row)
    conclusions = dict(
        allAngularPrimaryDifferencesPositive=all(c['angular_1']['rho']['ci95'][0] > 0 for c in primary.values()),
        allSpatialPrimaryDifferencesNegative=all(c['spatial_1']['rho']['ci95'][1] < 0 for c in primary.values()),
        interpretation='EPI reuse increases final-output angular noise correlation and reduces within-view correlation. Wider support reduces adjacent-view correlation but extends its angular reach. This does not measure dependence among incoming donors or establish that correlation caused the MSE ranking.')
    summary = dict(createdUTC=datetime.now(timezone.utc).isoformat(), protocol=protocol, rows=rows,
                   primaryComparisons=primary, comparisons=all_comparisons, pairMetadata=metadata,
                   inputCaptureCount=sum(len(a['files']) for a in arms.values()), newRenderCount=0,
                   conclusions=conclusions, analyzerSHA256=sha(Path(__file__)))
    write(DEST/'summary.json', summary)
    colors = ['#555e6b', '#2563eb', '#0891b2', '#7c3aed', '#db2777']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, kind, lags, title, xlabel in zip(axes, ['angular', 'horizontal', 'vertical'],
        [ANGULAR_LAGS, SPATIAL_LAGS, SPATIAL_LAGS],
        ['Across views · EPI correspondence', 'Within view · horizontal', 'Within view · vertical'],
        ['View separation', 'Pixel separation', 'Pixel separation']):
        for arm, color in zip(ARMS, colors):
            stats = [arms[arm]['results'][f'{kind}_{lag}']['same_plane']['luminance'] for lag in lags]
            y = np.array([s['rho'] for s in stats]); se = np.array([s['rhoJackknifeSE'] for s in stats])
            ax.plot(lags, y, marker='o', ms=3.5, label=LABELS[arm], color=color)
            ax.fill_between(lags, y-student_t_quantile(.975, 7)*se, y+student_t_quantile(.975, 7)*se,
                            alpha=.09, color=color)
        ax.axhline(0, color='black', lw=.7); ax.set_xscale('log', base=2)
        ticks = [1, 2, 4, 8, 16, 32] + ([65] if kind == 'angular' else [])
        ax.set_xticks(ticks, labels=ticks); ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel); ax.grid(alpha=.18)
        if kind != 'angular':
            ax.set_ylim(-.008, .035)
            ax.set_ylabel('Correlation ρ · expanded scale')
    axes[0].set_ylabel('Pooled luminance noise correlation ρ')
    axes[0].legend(fontsize=8)
    fig.suptitle('Lambertian Cornell · 18.409 mm/view · same-surface pairs', fontsize=13)
    fig.text(.5, .015, '8 saved seeds · 1 reuse round · temporal off · vertical scales differ · shading: approximate pointwise 95% intervals',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .95)); fig.savefig(DEST/'correlation.png', dpi=180); plt.close(fig)
    table = ''
    for r in rows:
        table += f'<tr><td>{LABELS[r["arm"]]}</td><td>{r["angular_1"]["rho"]:.5f}</td><td>{r["spatial_1"]["rho"]:.5f}</td><td>{r["horizontal_1"]["rho"]:.5f}</td><td>{r["vertical_1"]["rho"]:.5f}</td><td>{r["MSEChangePercent"]:+.2f}%</td></tr>'
    contrasts = ''
    for arm, bykey in primary.items():
        for key, value in bykey.items():
            d = value['rho']; low, high = d['ci95']
            contrasts += f'<tr><td>{LABELS[arm]}</td><td>{key}</td><td>{d["difference"]:+.5f}</td><td>[{low:+.5f}, {high:+.5f}]</td></tr>'
    covariance = ''
    for r in rows:
        a, s = r['angular_1'], r['spatial_1']
        covariance += f'<tr><td>{LABELS[r["arm"]]}</td><td>{a["covariance"]:.6g}</td><td>{math.sqrt(a["varianceA"]*a["varianceB"]):.6g}</td><td>{s["covariance"]:.6g}</td><td>{math.sqrt(s["varianceA"]*s["varianceB"]):.6g}</td></tr>'
    pairtable = ''.join(f'<tr><td>{k}</td><td>{m["cohorts"]["surface_pairs"]["pairCount"]:,}</td><td>{m["cohorts"]["same_plane"]["pairCount"]:,}</td><td>{m["cohorts"]["all65_same_plane"]["pairCount"]:,}</td></tr>' for k, m in metadata.items())
    text = f'''<!doctype html><html><head><meta charset="utf-8"><title>Quilt noise correlation</title>
<style>body{{font:16px/1.5 system-ui;margin:40px auto;max-width:1100px;padding:0 24px;color:#202832}}table{{border-collapse:collapse;margin:20px 0;font-variant-numeric:tabular-nums}}th,td{{padding:8px 14px;border-bottom:1px solid #d7dce2;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{max-width:100%}}code{{background:#f2f4f7;padding:2px 5px}}h1,h2{{line-height:1.2}}</style></head><body>
<h1>Angular and within-view noise correlation</h1>
<p>All 40 existing Lambertian benchmark captures were reused. No new rendering. Eight paired seeds, one fresh path tree per pixel, six donor slots, one reuse round, temporal reuse off. Primary-emission and miss endpoints are excluded by geometry.</p>
<p><b>Every EPI method increases angular noise correlation and reduces within-view correlation relative to spatial-only.</b> All eight primary paired differences exclude zero under the approximate adjusted intervals below, and keep their sign in both four-seed halves and all delete-one-seed checks. Wider support lowers adjacent-view correlation while extending its reach across views. RGB-vector correlations and the all-65-same-plane cohort give the same qualitative conclusion.</p>
<p>EPI-6 has the lowest original MSE and the strongest adjacent-view correlation. Thus improved per-pixel error can coexist with shared noise across views. The support-dependent curves are consistent with overlapping donor pools: narrow pools share many candidates between nearby views; broad pools overlap less strongly nearby but can share candidates across much larger separations. This is an implementation-based interpretation, not a causal decomposition of covariance.</p>
<img src="correlation.png" alt="Noise correlation versus angular and spatial separation">
<h2>Nearest-pair comparison</h2><p>Same-surface-plane pairs, common to every method. Angular: one-view EPI projection. Within-view: one-pixel horizontal and vertical pairs pooled together. These are different pair populations; compare methods within each column.</p>
<table><tr><th>Method</th><th>Angular ρ</th><th>Within-view ρ</th><th>Horizontal ρ</th><th>Vertical ρ</th><th>Original MSE change</th></tr>{table}</table>
<h2>Paired changes versus spatial-only</h2><p>Approximate paired delete-one-seed jackknife intervals with Student-t(7) multiplier, Bonferroni-adjusted over the eight primary contrasts. Eight seeds limit calibration; pixels and overlapping pairs are not treated as independent trials. Curves and other cohorts are exploratory.</p>
<table><tr><th>Method</th><th>Pair type</th><th>Δρ</th><th>Family-adjusted 95% interval</th></tr>{contrasts}</table>
<h2>Covariance and variance</h2><p>ρ = covariance / geometric mean of endpoint noise variances. Reporting both prevents a reduction in variance alone from being mistaken for increased shared noise.</p>
<table><tr><th>Method</th><th>Angular covariance</th><th>Angular variance scale</th><th>Spatial covariance</th><th>Spatial variance scale</th></tr>{covariance}</table>
<h2>Estimator and pair selection</h2><p>For pixel p, subtract its own eight-seed mean: eₛ(p) = Lₛ(p) − meanₛ Lₛ(p). Pool eₛ(p)eₛ(q) across seeds and geometry-selected pairs, and normalize by the pooled endpoint variances. This is a variance-weighted pooled correlation, not the average of noisy eight-sample per-pixel Pearson coefficients. Luminance uses the benchmark weights (0.299, 0.587, 0.114); linear-RGB vector correlations are also saved.</p>
<p>Subtracting a fixed PT reference or deterministic primary emission gives exactly the same centered residuals. Thus finite PT reference noise and shared scene brightness cannot create these correlations; systematic bias is not measured. Same-surface pairs require matching object and face normal after nearest-pixel projection. Projection is not interpolated. Spatial pairs never cross tile boundaries. Geometry sampling uses the benchmark's 65,154 fixed anchors at stride 257, in both offset directions. Pair sets are fixed across methods and seeds, independent of radiance or reservoir acceptance. Pair counts are directed observations, not independent sample counts.</p>
<p>Three cohorts are saved: all in-bounds pairs with two non-emissive surface hits; pairs on the same surface plane; and same-plane pairs whose target additionally sees that plane in all 65 other views. The last cohort matches the prior benchmark diagnostic. Full variance, covariance, per-seed jackknife and independent four-seed-half sensitivity are in the JSON data.</p>
<table><tr><th>Pair type</th><th>Surface pairs</th><th>Same plane</th><th>All-65 cohort</th></tr>{pairtable}</table>
<h2>Scope</h2><p>These are final-output correlations, not direct measurements of dependence between the six incoming donor paths. Same-point donor distributions can remain useful even when reuse makes outputs share noise. This single-round experiment cannot establish behavior after repeated rounds, temporal reuse, denoising, or display reconstruction.</p>
<p><a href="summary.json">Results and comparisons</a> · <a href="protocol.json">Protocol and checks</a> · <a href="../report.html">Original error/timing benchmark</a> · <a href="analyze_quilt_noise_correlation.py">Analysis source</a> · <a href="measurement-source.py">Source frozen when measurements were made</a></p></body></html>'''
    (DEST/'report.html').write_text(text, encoding='utf-8')
    print(json.dumps([dict(arm=r['arm'], angular=r['angular_1']['rho'], withinView=r['spatial_1']['rho']) for r in rows], indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--report-only', action='store_true'); args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        protocol = read(DEST/'protocol.json'); metadata = read(DEST/'pair-metadata.json')
        arms = {a:read(DEST/f'{a}.json') for a in ARMS}
    else:
        (DEST/'measurement-source.py').write_bytes(Path(__file__).read_bytes())
        checks = self_checks(); groups, ids, metadata, validation = make_pairs()
        seeds = [r['seed'] for r in read(OUT/'quality'/ARMS[0]/'samples.json')]
        assert len(seeds) == len(set(seeds)) == 8
        protocol = dict(createdUTC=datetime.now(timezone.utc).isoformat(), captureRoot=str(OUT),
            arms=ARMS, seeds=seeds, angularLags=ANGULAR_LAGS, spatialLags=SPATIAL_LAGS,
            cohorts=COHORTS, primary=['angular_1/same_plane/luminance', 'spatial_1/same_plane/luminance'],
            primaryContrastCount=8, statistic='pooled seed-centered covariance / sqrt(pooled endpoint variances)',
            uncertainty='paired delete-one-whole-seed jackknife; t(7); primary eight-contrast Bonferroni; approximate with eight seeds',
            luminanceWeights=LUMA.tolist(), geometryValidation=validation, selfChecks=checks,
            sampledPixelCount=len(ids), pairArchiveSHA256=sha(DEST/'pairs.npz'),
            geometryInputHashes={str(p):sha(p) for p in [PARENT/'eligible-views.npz', PARENT/'investigation-existing/analyze.py',
                PARENT/'investigation-existing/eligible65-visibility.npz', OUT/'calibration.json', OUT/'cornell_box.pyscene']},
            emissionPolicy='exclude primary emitter/miss endpoints; deterministic primary emission also cancels under per-pixel seed centering',
            analyzerSHA256=sha(Path(__file__)))
        write(DEST/'protocol.json', protocol); write(DEST/'pair-metadata.json', metadata)
        print(f'Geometry ready: {len(ids):,} distinct pixels; reading 40 saved captures', flush=True)
        arms = {a:measure_arm(a, groups, ids, metadata, seeds) for a in ARMS}
    make_report(protocol, arms, metadata)
    (DEST/Path(__file__).name).write_bytes(Path(__file__).read_bytes())


if __name__ == '__main__':
    main()

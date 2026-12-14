"""Audit, summarize and plot the completed 18.409167 mm quilt experiment."""
import copy
import csv
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmark_quilt_18mm import BASE, OLD, OUT, ARMS, SPACING
from benchmark_quilt_view_ablation import provenance, FAILURES, ROOT, SEEDS
from single_view_equal_time import read, write, sha, subset, rgb


def run():
    completion = read(OUT / 'completion.json')
    assert completion['complete']
    manifest = read(OUT / 'manifest.json')
    results = read(OUT / 'quality-metrics.json')
    timings = read(OUT / 'timings.json')
    pairs = read(OUT / 'paired-comparisons.json')
    diagnostics = read(OUT / 'diagnostics.json')
    reference = read(OUT / 'reference.json')
    gate = read(OUT / 'reference-noise-check.json')
    assert gate['passed']
    profile, old_profile = read(OUT / 'calibration.json'), read(BASE / 'calibration.json')
    assert profile['optics'] == old_profile['optics']
    assert profile['camera']['viewSpacing'] == SPACING
    assert profile['camera']['totalBaseline'] == 66 * SPACING
    old_camera = copy.deepcopy(old_profile['camera'])
    old_camera.update(viewSpacing=SPACING, totalBaseline=66 * SPACING)
    assert profile['camera'] == old_camera
    assert profile['camera']['convergenceDistance'] == 1.2
    assert not profile['optics']['reverseViews']
    assert sha(OUT / 'cornell_box.pyscene') == sha(BASE / 'cornell_box.pyscene')
    assert read(OUT / 'native-device-camera.json') == read(OLD / 'native-device-camera.json')
    assert provenance() == manifest['rendererHashes']
    for name, digest in manifest['inputHashes'].items():
        assert sha(OUT / name) == digest
    assert sha(OUT / 'reference.exr') == reference['sha256']

    baseline = read(OLD / 'quality/quilt1/settings.json')
    summaries, image_hashes, diagnostic_summary = [], {}, {}
    for arm in ARMS:
        folder = OUT / 'quality' / arm
        cfg = read(folder / 'settings.json')
        expected = copy.deepcopy(baseline)
        expected.update(arm=arm, scene=str(OUT / 'cornell_box.pyscene'))
        expected['options']['lightFieldOptions'].update(calibrationProfile=str(OUT / 'calibration.json'),
            quiltViewCount=int(arm[5:]))
        assert cfg == expected, arm
        subset(read(folder / 'effective-properties.json'), {k: v for k, v in cfg['options'].items() if k != 'fixedSeed'})
        assert [s['seed'] for s in results[arm]['samples']] == SEEDS
        for sample in results[arm]['samples']:
            digest = sha(OUT / sample['image'])
            assert digest == sample['sha256']
            image_hashes[sample['image']] = digest
        for repetition in range(3):
            t = OUT / f'timing/{arm}/{repetition}'
            tc = copy.deepcopy(cfg)
            tc.update(phase='timing', seeds=[])
            assert read(t / 'settings.json') == tc
            obs = read(t / 'timing.json')
            assert obs['samplesMs'] == timings[arm]['samplesMs'][repetition]
            assert len(obs['samplesMs']) == 16 and obs['warmupTrials'] == 24
            assert not any(obs[k] for k in ('profilerEnabled', 'captureEnabled', 'statisticsReadback'))
        r, t = results[arm], timings[arm]
        summaries.append(dict(views=int(arm[5:]), RMSE=r['RMSE'], relRMSE=r['relRMSE'],
            meanMSE=r['regions']['all']['mse'], nonEmitterRMSE=r['regions']['non_emitter']['rmse'],
            medianMs=t['medianMs'], p90Ms=t['p90Ms'], processMedianCV=t['processMedianCV'],
            timeTimesMSE=t['medianMs'] * r['regions']['all']['mse']))
        rows = diagnostics[arm]
        counters = {k: sum(r['statistics'][k] for r in rows) for k in (
            'targets', 'neighborProposalSlots', 'neighborAcceptedSlots', 'neighborOutOfBounds',
            'reuseForwardShifts', 'reuseForwardPositive')}
        assert counters['neighborProposalSlots'] == 6 * counters['targets']
        diagnostic_summary[arm] = dict(counters=counters,
            validAddressPercent=100 * counters['neighborAcceptedSlots'] / counters['neighborProposalSlots'],
            positiveForwardPerTarget=counters['reuseForwardPositive'] / counters['targets'],
            positiveFractionOfAttemptedShifts=counters['reuseForwardPositive'] / counters['reuseForwardShifts'],
            sampledMeanAbsViewOffset=float(np.mean([r['sampledMeanAbsViewOffset'] for r in rows])),
            sampledSameViewFraction=float(np.mean([r['sampledSameViewFraction'] for r in rows])))
    write(OUT / 'summary.json', summaries)
    write(OUT / 'diagnostic-summary.json', diagnostic_summary)
    with (OUT / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with (OUT / 'per-view-rmse.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view'] + ARMS)
        writer.writerows([v] + [results[a]['perViewRMSE'][v] for a in ARMS] for v in range(66))

    colors = ['#3b454f', '#247fad', '#e6a12b', '#a54872']
    labels = ['1 (same view)', '8', '32', '66']
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), layout='constrained')
    ratios = [1.] + [pairs[a + '/quilt1']['all']['mseRatio'] for a in ARMS[1:]]
    intervals = [[1., 1.]] + [pairs[a + '/quilt1']['all']['ci95'] for a in ARMS[1:]]
    for i, (ratio, interval) in enumerate(zip(ratios, intervals)):
        axes[0].bar(i, 100 * (ratio - 1), width=.63, color=colors[i])
        axes[0].errorbar(i, 100 * (ratio - 1), fmt='none', color='#222222', capsize=4,
            yerr=[[100 * (ratio - interval[0])], [100 * (interval[1] - ratio)]])
        axes[0].annotate(f'{100*(ratio-1):+.2f}%', (i, 100*(interval[1]-1)),
            xytext=(0, 5), textcoords='offset points', ha='center', va='bottom', fontsize=9)
    axes[0].axhline(0, color='#666666', linewidth=.7)
    axes[0].set_xticks(range(4), labels)
    axes[0].set(xlabel='Eligible source views', ylabel='RGB MSE change versus 1 view (%)',
        title=f"Error against fresh {reference['spp']}-spp PT reference")
    for i, arm in enumerate(ARMS):
        axes[1].scatter(np.array([-.1, 0, .1]) + i, timings[arm]['processMediansMs'], color=colors[i], s=23, alpha=.65)
        axes[1].plot([i - .25, i + .25], [timings[arm]['medianMs']] * 2, color=colors[i], linewidth=2.5)
        axes[2].plot(np.arange(66), results[arm]['perViewRMSE'], color=colors[i], label=labels[i], linewidth=1.5)
    axes[1].set_xticks(range(4), labels)
    axes[1].set(xlabel='Eligible source views', ylabel='Synchronized whole-quilt frame time (ms)',
        title='Fresh timings: 3 process medians')
    axes[2].set(xlabel='Calibrated target view', ylabel='Mean RGB RMSE across 8 seeds',
        title='Error in each of the 66 rendered views')
    axes[2].legend(title='Source views', fontsize=8)
    for ax in axes:
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle('18.409167 mm per view: 10 px radius, 6 proposals, primary emission separated')
    fig.savefig(OUT / 'comparison.png', dpi=180)
    fig.savefig(OUT / 'comparison.svg')
    plt.close(fig)

    # Normalize to the same-view control separately within each camera baseline.
    old_pairs = read(OLD / 'paired-comparisons.json')
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout='constrained')
    for offset, source, color, name in [(-.18, old_pairs, '#8c969e', '5 mm per view'),
                                      (.18, pairs, '#247fad', '18.409167 mm per view')]:
        for i, arm in enumerate(ARMS[1:]):
            p = source[arm + '/quilt1']['all']
            value = 100 * (p['mseRatio'] - 1)
            ax.bar(i + offset, value, width=.34, color=color, label=name if i == 0 else None)
            ax.errorbar(i + offset, value, fmt='none', color='#222222', capsize=4,
                yerr=[[100 * (p['mseRatio'] - p['ci95'][0])], [100 * (p['ci95'][1] - p['mseRatio'])]])
            ax.annotate(f'{value:+.2f}%', (i + offset, value),
                xytext=(0, 7 if value >= 0 else -7), textcoords='offset points',
                ha='center', va='bottom' if value >= 0 else 'top', fontsize=8)
    ax.axhline(0, color='#666666', linewidth=.7)
    ax.set_xticks(range(3), ['8 views', '32 views', '66 views'])
    ax.set(ylabel='RGB MSE change from same-view reuse (%)', xlabel='Eligible source views',
        title='Effect of camera spacing on the benefit of angular reuse')
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    ax.legend()
    lower, upper = ax.get_ylim()
    ax.set_ylim(min(-4., lower), upper * 1.03)
    fig.savefig(OUT / 'baseline-comparison.png', dpi=180)
    fig.savefig(OUT / 'baseline-comparison.svg')
    plt.close(fig)

    # Show identical target views and seed with a shared tone map.
    displayed = [('PT reference', OUT / 'reference.exr')] + [
        (labels[i] + ' source views', OUT / results[a]['samples'][0]['image']) for i, a in enumerate(ARMS)]
    fig, axes = plt.subplots(3, 5, figsize=(12, 12.8), layout='constrained')
    for col, (name, path) in enumerate(displayed):
        frame = rgb(path)
        for row, view in enumerate((0, 32, 65)):
            x, y = (view % 11) * 372, (5 - view // 11) * 682
            tile = frame[y:y + 682, x:x + 372]
            axes[row, col].imshow(np.clip(tile / (1 + tile), 0, 1)**(1 / 2.2))
            axes[row, col].set_title(f'{name}\nTarget view {view}', fontsize=9)
            axes[row, col].axis('off')
    fig.suptitle('18.409167 mm spacing: same seed, shared tone map (L/(1+L))^(1/2.2)')
    fig.savefig(OUT / 'view-comparison.png', dpi=140)
    plt.close(fig)

    best = min(summaries, key=lambda r: r['meanMSE'])['views']
    p8 = pairs['quilt8/quilt1']['all']
    change = 100 * (p8['mseRatio'] - 1)
    effect = 'increases' if change > 0 else 'reduces'
    lines = ['# Quilt reuse at 18.409167 mm adjacent-view spacing', '',
        f"Using eight eligible views {effect} mean RGB MSE by {abs(change):.3f}% relative to the one-view spatial-disk control. The lowest whole-image MSE among the four tested windows is N={best}.", '',
        '## Configuration', '',
        f"All 66 views are rendered in every frame: native 4092 x 4092 quilt, 11 x 6 tiles of 372 x 682. Adjacent-view spacing is {SPACING*1000:.6f} mm, giving {65*SPACING:.9f} m between the first and last camera centers. The profile's 66-times-spacing convention is {66*SPACING:.9f} m. Convergence remains 1.2 m. reverseViews remains false, as in the previous quilt run; this isolates spacing rather than adopting the older interlaced preset's reversed ordering.", '',
        'Radius 10 per-view pixels, six proposals total, one fresh path per target, one reuse round, Point filtering, Hybrid shifts, primary emission separated, reflected direct-light reuse enabled, temporal reuse and repurposing disabled. The only camera/rendering change from the emission-separated 5 mm quilt control is spacing. Each arm has eight fresh paired quality seeds. Renderer and scene hashes match the earlier quilt experiment.', '',
        '## Results', '',
        '| Eligible views | RGB RMSE | Relative RMSE | Median ms | P90 ms | Process median CV | ms x mean MSE |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['views']} | {r['RMSE']:.6f} | {r['relRMSE']:.6f} | {r['medianMs']:.3f} | {r['p90Ms']:.3f} | {100*r['processMedianCV']:.2f}% | {r['timeTimesMSE']:.5f} |")
    lines += ['', 'Lower is better. Errors are mean per-seed RMSE across eight seeds; efficiency uses mean per-seed MSE, not the square of mean RMSE. Each timing arm has three rotated process runs, each with 2 s preconditioning, 24 warmups and 16 fenced measured frames; captures, profiling and statistics readback are excluded. Reported latency is the median of process medians. Time times MSE is a summary, not a separately rendered equal-time image comparison.', '',
        '| Comparison | Full-image MSE change | Paired-seed 95% interval | Non-emitter MSE change | Seeds won | Target views won |',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS[1:]:
        p, n = pairs[arm + '/quilt1']['all'], pairs[arm + '/quilt1']['non_emitter']
        wins = int(np.sum(np.array(results[arm]['perViewRMSE']) < results['quilt1']['perViewRMSE']))
        lines.append(f"| {arm[5:]} / 1 | {100*(p['mseRatio']-1):+.3f}% | {100*(p['ci95'][0]-1):+.3f}% to {100*(p['ci95'][1]-1):+.3f}% | {100*(n['mseRatio']-1):+.3f}% | {p['seedsWon']}/8 | {wins}/66 |")
    lines += ['', 'Confidence intervals use 20,000 bootstrap resamples of eight paired seeds. They describe this fixed scene, omit finite-reference and timing uncertainty, and are not a claim about other scenes. Non-emitter pixels use a fixed reference-derived max(RGB) <= 20 mask.', '',
        '![Current comparison](comparison.png)', '', '## Comparison with 5 mm spacing', '',
        '| Eligible views | MSE change versus N=1 at 5 mm | MSE change versus N=1 at 18.409167 mm |',
        '|---|---:|---:|']
    for arm in ARMS[1:]:
        lines.append(f"| {arm[5:]} | {100*(old_pairs[arm+'/quilt1']['all']['mseRatio']-1):+.3f}% | {100*(pairs[arm+'/quilt1']['all']['mseRatio']-1):+.3f}% |")
    lines += ['', 'Each spacing uses its own matching PT reference and same-view control. Absolute errors across different camera baselines are not measures of performance on identical images.', '',
        '![Spacing comparison](baseline-comparison.png)', '', '## Reference and verification', '',
        f"Fresh PT reference: {reference['spp']} spp, independent equal-SPP halves. Estimated reference-noise/error ratios are {100*gate['fractions']['RMSE']:.3f}% for RGB RMSE and {100*gate['fractions']['relRMSE']:.3f}% for relative RMSE, both below the 5% gate. Reference construction used {reference['renderSeconds']:.3f} seconds of measured rendering, excluding startup/export. Relative error denominator is reference + {reference['epsilon']:.12g}; no noise subtraction is applied.", '',
        'All four arms passed the strict three-seed small-quilt Hybrid transport checks with the original tolerances. All 32 fresh native quality images are finite and nonnegative. Three native diagnostic seeds per arm verify the six source slots, requested view windows and absence of temporal reuse. For N=1 all valid sampled sources are in the target view and within the 10-pixel disk.', '',
        '| Eligible views | Valid source addresses | Mean absolute view offset (sampled) | Positive forward shifts / target |',
        '|---|---:|---:|---:|']
    for arm in ARMS:
        d = diagnostic_summary[arm]
        lines.append(f"| {arm[5:]} | {d['validAddressPercent']:.3f}% | {d['sampledMeanAbsViewOffset']:.3f} | {d['positiveForwardPerTarget']:.3f} |")
    lost = 100 * (1 - diagnostic_summary['quilt66']['positiveForwardPerTarget'] / diagnostic_summary['quilt1']['positiveForwardPerTarget'])
    lines += ['', f"The six-proposal budget is fixed. At 66 views, more EPI-aligned proposals fall outside their source tile, and the number of positive forward shifts per target is {lost:.2f}% lower than for same-view reuse. This is consistent with the degradation, but these measurements do not isolate how much of the error increase it causes.", '',
        'Valid-address and positive-shift counts cover the full quilt. Offsets use 4095 deterministic sampled targets per seed. Positive forward shifts count positive destination target values, not final reservoir wins or independent effective samples. The diagnostic worker only adds post-export deletion of unused full reservoir/emission buffers; selected IDs, counters, metadata and deletion inventories remain saved. Timing and quality use the unchanged original worker.', '',
        '![Selected target views](view-comparison.png)', '',
        '## Evidence', '', '- [Protocol](protocol.json)', '- [Summary CSV](summary.csv)',
        '- [Quality metrics and hashes](quality-metrics.json)', '- [Paired comparisons](paired-comparisons.json)',
        '- [Timing samples](timings.json)', '- [Neighborhood diagnostics](diagnostic-summary.json)',
        '- [Reference noise gate](reference-noise-check.json)', '- [Verification](verification.json)',
        '- [Frozen controller](controller.py)', '- [Frozen diagnostic worker](diagnostics/worker.py)',
        '- [Previous 5 mm control](../../lf-quilt-one-view-control/20261022/report.md)']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    validation = read(OUT / 'validation.json')
    assert validation['passed'] and len(validation['checks']) == 4
    assert all(all(all(v == 0 for v in t['failures'].values()) for t in c['tests']) for c in validation['checks'])
    frozen = OUT / 'reporter.py'
    if frozen.exists():
        assert sha(frozen) == sha(Path(__file__))
    else:
        shutil.copy2(Path(__file__), frozen)
    write(OUT / 'verification.json', dict(passed=True, spacingMeters=SPACING,
        onlyCameraSpacingChanged=True, viewOrderingUnchanged=True, rendererUnchanged=True,
        qualityImages=32, pairedSeeds=SEEDS, timingProcesses=12, measuredTimingFrames=192,
        referenceSHA256=reference['sha256'], referenceNoiseGatePassed=True, imageHashes=image_hashes,
        artifactHashes={name: sha(OUT / name) for name in ('report.md', 'reporter.py', 'comparison.png',
            'baseline-comparison.png', 'view-comparison.png', 'summary.csv', 'paired-comparisons.json')}))
    print(summaries)
    print('QUILT_18MM_REPORT_VERIFIED')


if __name__ == '__main__':
    run()

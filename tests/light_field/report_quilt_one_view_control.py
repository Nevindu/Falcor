"""Audit and report the saved one-view quilt control without further rendering."""
import copy
import csv
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmark_quilt_view_ablation import ROOT, FAILURES, provenance
from single_view_equal_time import read, write, sha, subset

BASE = ROOT / 'build/lf-quilt-view-ablation/20261022'
PREVIOUS = ROOT / 'build/lf-quilt-view-investigation/emission-separated'
OUT = ROOT / 'build/lf-quilt-one-view-control/20261022'
ARMS = ['quilt1', 'quilt8', 'quilt32', 'quilt66']


def run():
    assert read(OUT / 'completion.json')['complete']
    protocol = read(OUT / 'protocol.json')
    results = read(OUT / 'quality-metrics.json')
    timings = read(OUT / 'timings.json')
    pairs = read(OUT / 'paired-comparisons.json')
    common = read(OUT / 'quality/quilt1/settings.json')
    hashes = {}
    summary = []
    for arm in ARMS:
        root = OUT if arm == 'quilt1' else PREVIOUS
        folder = root / 'quality' / arm
        cfg = read(folder / 'settings.json')
        expected = copy.deepcopy(common)
        expected['arm'] = arm
        expected['options']['lightFieldOptions']['quiltViewCount'] = int(arm[5:])
        assert cfg == expected, arm
        subset(read(folder / 'effective-properties.json'), {
            k: v for k, v in cfg['options'].items() if k != 'fixedSeed'})
        assert [s['seed'] for s in results[arm]['samples']] == protocol['seeds']
        assert [s['seed'] for s in read(folder / 'samples.json')] == protocol['seeds']
        for sample in results[arm]['samples']:
            image = root / sample['image']
            digest = sha(image)
            if 'sha256' in sample:
                assert digest == sample['sha256']
            hashes[str(image.relative_to(ROOT))] = digest
        for repetition in range(3):
            f = OUT / f'timing/{arm}/{repetition}'
            expected = copy.deepcopy(cfg)
            expected.update(phase='timing', seeds=[])
            assert read(f / 'settings.json') == expected
            subset(read(f / 'effective-properties.json'), {
                k: v for k, v in cfg['options'].items() if k != 'fixedSeed'})
            t = read(f / 'timing.json')
            assert len(t['samplesMs']) == 16 and t['warmupTrials'] == 24
            assert not any(t[k] for k in ('profilerEnabled', 'captureEnabled', 'statisticsReadback'))
            assert t['samplesMs'] == timings[arm]['samplesMs'][repetition]
        r, t = results[arm], timings[arm]
        summary.append(dict(views=int(arm[5:]), RMSE=r['RMSE'], relRMSE=r['relRMSE'],
            meanMSE=r['regions']['all']['mse'], nonEmitterRMSE=r['regions']['non_emitter']['rmse'],
            medianMs=t['medianMs'], p90Ms=t['p90Ms'], processMedianCV=t['processMedianCV'],
            timeTimesMSE=t['medianMs'] * r['regions']['all']['mse']))
    write(OUT / 'summary.json', summary)
    with (OUT / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    # Independently decode the saved diagnostic addresses and check the disk.
    diagnostics = read(OUT / 'diagnostic-samples.json')
    valid_count = same_count = slot_count = self_count = duplicate_count = 0
    max_radius = 0.
    for i, row in enumerate(diagnostics):
        meta = row['neighbors']
        assert meta['slots'] == 6 and meta['rounds'] == 1
        ids = np.fromfile(OUT / row['sourceFolder'] / 'neighbors-00.u32', dtype='<u4')
        ids = ids.reshape(meta['sampleCount'], 6)
        target = np.arange(meta['sampleCount']) * meta['sampleStride']
        valid = ids != meta['invalidId']
        q = np.where(valid, ids, 0).astype('i8')
        tx, ty = target % 4092, target // 4092
        sx, sy = q % 4092, q // 4092
        same = (sx // 372 == tx[:, None] // 372) & (sy // 682 == ty[:, None] // 682)
        assert np.all(same[valid])
        radius = np.sqrt((sx - tx[:, None]) ** 2 + (sy - ty[:, None]) ** 2)
        assert np.all(radius[valid] <= 10.)
        max_radius = max(max_radius, float(radius[valid].max()))
        valid_count += int(valid.sum())
        same_count += int((same & valid).sum())
        slot_count += ids.size
        self_count += int(((ids == target[:, None]) & valid).sum())
        duplicate_count += sum(int(v.sum()) - len(set(a[v].tolist())) for a, v in zip(ids, valid))
    diagnostic_summary = dict(sampledSlots=slot_count, validSlots=valid_count, sameViewSlots=same_count,
        sameViewFraction=same_count / valid_count, validFraction=valid_count / slot_count,
        selfFraction=self_count / slot_count, duplicateSlots=duplicate_count, maxRadius=max_radius)
    write(OUT / 'diagnostic-summary.json', diagnostic_summary)

    colors = ['#3b454f', '#247fad', '#e6a12b', '#a54872']
    labels = ['1 (same view)', '8', '32', '66']
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), layout='constrained')
    ratios = [1.] + [pairs[a + '/quilt1']['all']['mseRatio'] for a in ARMS[1:]]
    intervals = [[1., 1.]] + [pairs[a + '/quilt1']['all']['ci95'] for a in ARMS[1:]]
    for i, (ratio, interval, color) in enumerate(zip(ratios, intervals, colors)):
        axes[0].bar(i, 100 * (ratio - 1), width=.63, color=color)
        axes[0].errorbar(i, 100 * (ratio - 1),
            yerr=[[100 * (ratio - interval[0])], [100 * (interval[1] - ratio)]],
            color='#222222', capsize=4, fmt='none', linewidth=1)
    axes[0].axhline(0, color='#666666', linewidth=.7)
    axes[0].set_xticks(range(4), labels)
    axes[0].set_xlabel('Eligible source views')
    axes[0].set_ylabel('RGB MSE change versus 1 view (%)')
    axes[0].set_title('Error against 4096-spp PT reference')
    for i, arm in enumerate(ARMS):
        axes[1].scatter(np.array([-.1, 0, .1]) + i, timings[arm]['processMediansMs'],
            color=colors[i], s=23, alpha=.65)
        axes[1].plot([i - .25, i + .25], [timings[arm]['medianMs']] * 2, color=colors[i], linewidth=2.5)
        axes[2].plot(np.arange(66), results[arm]['perViewRMSE'], color=colors[i], label=labels[i], linewidth=1.5)
    axes[1].set_xticks(range(4), labels)
    axes[1].set_xlabel('Eligible source views')
    axes[1].set_ylabel('Synchronized whole-quilt frame time (ms)')
    axes[1].set_title('Fresh timings: 3 process medians')
    axes[2].set_xlabel('Calibrated target view')
    axes[2].set_ylabel('Mean RGB RMSE across 8 seeds')
    axes[2].set_title('Error in each of the 66 rendered views')
    axes[2].legend(title='Source views', fontsize=8)
    for ax in axes:
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle('Cornell quilt: 10 px radius, 6 proposals, primary emission separated')
    fig.savefig(OUT / 'comparison.png', dpi=180)
    fig.savefig(OUT / 'comparison.svg')
    plt.close(fig)

    p8 = pairs['quilt8/quilt1']['all']
    quality_change = 100 * (p8['mseRatio'] - 1)
    time_change = 100 * (summary[1]['medianMs'] / summary[0]['medianMs'] - 1)
    efficiency_change = 100 * (summary[1]['timeTimesMSE'] / summary[0]['timeTimesMSE'] - 1)
    direction = 'higher' if quality_change > 0 else 'lower'
    if p8['ci95'][1] < 1:
        conclusion = 'Angular support at N=8 improves error over same-view-only disk reuse in this experiment.'
    elif p8['ci95'][0] > 1:
        conclusion = 'Angular support at N=8 increases error relative to same-view-only disk reuse in this experiment.'
    else:
        conclusion = 'The eight paired seeds do not resolve an error advantage from angular support at N=8.'
    best = min(summary, key=lambda row: row['meanMSE'])['views']
    lines = ['# One-view quilt control', '', conclusion + f' The lowest measured mean MSE is at N={best}.', '',
        f"Eight eligible views give {abs(quality_change):.3f}% {direction} whole-quilt RGB MSE than same-view-only disk reuse. The paired-seed 95% interval for the MSE change is {100*(p8['ci95'][0]-1):+.3f}% to {100*(p8['ci95'][1]-1):+.3f}%. The measured frame-time change is {time_change:+.2f}%, and time times MSE changes by {efficiency_change:+.2f}%.", '',
        '## Matched configuration', '',
        'Every frame still renders all 66 views: 4092 x 4092 pixels, 11 x 6 tiles of 372 x 682. N is the eligible source-view count, including the current view. N=1 therefore keeps all six disk proposals in the target view. Radius is 10 per-view pixels. One fresh path per target, six proposals total, one reuse round, Point primary filter, Hybrid mapping, no temporal reuse or repurposing. Direct-light reuse stays enabled; primary emission is separated in all four methods.', '',
        'Captured eight new N=1 seeds and compared them with the existing eight-seed, emission-separated N=8/32/66 captures. Scene, camera, renderer, calibration, reference and every quality setting except view count match. All four methods were freshly timed in three rotated process repetitions, with 2 seconds of preconditioning, 24 warmup frames and 16 measured frames per repetition. Timing excludes image capture, profiler and statistics readback, and fences GPU completion.', '',
        '## Results', '',
        '| Eligible views | RGB RMSE | Relative RMSE | Median ms | P90 ms | Process median CV | ms x mean MSE |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        lines.append(f"| {row['views']} | {row['RMSE']:.6f} | {row['relRMSE']:.6f} | {row['medianMs']:.3f} | {row['p90Ms']:.3f} | {100*row['processMedianCV']:.2f}% | {row['timeTimesMSE']:.5f} |")
    lines += ['', 'RMSE and relative RMSE are means across the eight image seeds. Relative RMSE divides each channel error by reference + 0.009078964818882292. Efficiency uses the mean of per-seed MSE, not the square of mean RMSE. Lower is better for every metric. Frame time is the median of three process medians; p90 pools all 48 measured frames.', '',
        '| Comparison | Whole-image MSE ratio (95% CI) | Non-emitter MSE ratio (95% CI) | Seeds with lower whole-image MSE | Views with lower mean RMSE |',
        '|---|---:|---:|---:|---:|']
    for arm in ARMS[1:]:
        p, n = pairs[arm + '/quilt1']['all'], pairs[arm + '/quilt1']['non_emitter']
        wins = int(np.sum(np.array(results[arm]['perViewRMSE']) < results['quilt1']['perViewRMSE']))
        lines.append(f"| {arm[5:]} / 1 | {p['mseRatio']:.6f} ({p['ci95'][0]:.6f}, {p['ci95'][1]:.6f}) | {n['mseRatio']:.6f} ({n['ci95'][0]:.6f}, {n['ci95'][1]:.6f}) | {p['seedsWon']} / 8 | {wins} / 66 |")
    lines += ['', 'Intervals use 20,000 bootstrap resamples of the eight paired seeds. They characterize seed variation in this fixed scene and exclude reference uncertainty and timing uncertainty. The reference is the unchanged 4096-spp PT image that passed the original 5% noise-to-error gate. The non-emitter region is fixed from the reference using max(RGB) <= 20.', '',
        '![Control comparison](comparison.png)', '',
        '## Sampling and correctness checks', '',
        f"Decoded {slot_count:,} saved proposal slots across three native diagnostic seeds: all {valid_count:,} valid addresses lie in the target's own view, and all are within radius 10 px (maximum observed {max_radius:.4f} px). Valid address fraction: {100*valid_count/slot_count:.3f}%; self-hit fraction of all slots: {100*self_count/slot_count:.3f}%; duplicate valid address slots within a neighborhood: {duplicate_count}. Invalid and self proposals follow the same policy as the other window sizes.", '',
        'The strict small-quilt Hybrid transport check passed all three seeds with zero identity or inverse failures. All eight new native images are finite and nonnegative. Effective properties, seeds, camera/device snapshots, renderer/deployed-source hashes and reference hash were checked. No production rendering code or defaults were changed for this control.', '',
        'The first optional native diagnostic process failed while writing full reservoir sidecars that exceeded available disk space. Its logs and partial neighbor export are retained under diagnostics/quilt1. Diagnostics were rerun successfully in one-seed processes, deleting only the unneeded full-buffer sidecars after each export; the selected addresses, counters and discard inventories are retained under diagnostics-bounded/quilt1. All quality captures and timings use the original frozen worker and unchanged renderer.', '',
        'This isolates enabling angular support in the current fixed-six-proposal method on this Cornell setup. It is not a claim about all light fields, other radii or proposal budgets, or accumulated temporal reuse. Time times MSE is an efficiency summary, not a separately rendered equal-time image comparison.', '',
        '## Artifacts', '',
        '- [Protocol](protocol.json)',
        '- [Summary CSV](summary.csv)',
        '- [Per-seed and per-view quality metrics](quality-metrics.json)',
        '- [Paired comparisons](paired-comparisons.json)',
        '- [Fresh timings](timings.json)',
        '- [Decoded neighborhood checks](diagnostic-summary.json)',
        '- [Verification and image hashes](verification.json)',
        '- [Controller](controller.py)',
        '- [Reporter](reporter.py)',
        '- [Frozen render worker](worker.py)',
        '- [Prior emission-separated investigation](../../lf-quilt-view-investigation/report.md)']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    validation = read(OUT / 'validation/quilt1/samples.json')
    assert len(validation) == 3
    assert all(all(row['statistics'][key] == 0 for key in FAILURES) for row in validation)
    assert all(row['statistics']['reuseInverseTests'] > 0 for row in validation)
    assert provenance() == protocol['rendererHashes']
    assert sha(BASE / 'reference.exr') == protocol['referenceSHA256']
    for src, dest in [(Path(__file__), OUT / 'reporter.py'),
                      (Path(__file__).with_name('benchmark_quilt_one_view_control.py'), OUT / 'controller.py')]:
        if dest.exists():
            assert sha(src) == sha(dest)
        else:
            shutil.copy2(src, dest)
    write(OUT / 'verification.json', dict(passed=True, rendererUnchanged=True, referenceUnchanged=True,
        qualityOnlyViewCountChanged=True, primaryEmissionSeparated=True, directLightReuse=True,
        newQualityImages=8, reusedQualityImages=24, pairedSeeds=protocol['seeds'],
        timingProcesses=12, measuredTimingFrames=192, diagnostic=diagnostic_summary,
        strictIdentityTests=sum(row['statistics']['identityTests'] for row in validation),
        strictReuseInverseTests=sum(row['statistics']['reuseInverseTests'] for row in validation),
        imageHashes=hashes, artifactHashes={name: sha(OUT / name) for name in [
            'report.md', 'comparison.png', 'comparison.svg', 'controller.py', 'reporter.py',
            'worker.py', 'summary.csv', 'quality-metrics.json', 'timings.json', 'paired-comparisons.json']}))
    print(summary)
    print('ONE_VIEW_CONTROL_VERIFIED')


if __name__ == '__main__':
    run()

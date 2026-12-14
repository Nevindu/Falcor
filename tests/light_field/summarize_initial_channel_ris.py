"""Summarize the completed initial-RIS target A/B without rendering."""
import argparse
from pathlib import Path
import statistics as st
import numpy as np
from gris_1_tree_equal_time import read_json, write_json
from benchmark_uniform_selector_optimizations import read_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve()
    data = read_json(out/'native/results.json')
    smoke = read_json(out/'smoke/results.json')
    manifest = read_json(out/'manifest.json')
    assert data['status'] == smoke['status'] == 'complete'
    assert len(data['arms']) == len(smoke['arms']) == 8
    assert len(data['comparisons']) == 4
    conclusions=[]
    metrics=('rmse_subpixel','relrmse_subpixel','mape_subpixel')
    if all(c['metricRatio']['rmse_subpixel'] < 1 for c in data['comparisons'].values()):
        conclusions.append('Channel reduces absolute RMSE in all four comparisons.')
    if all(data['comparisons'][f'{method}-32']['metricRatio'][m] < 1 for method in ('epi','prunedrace') for m in metrics):
        conclusions.append('At 32 trees both selectors improve all three errors; the improvement is modest and there is no established frame-time speedup.')
    if all(data['comparisons'][f'{method}-1']['metricRatio'][m] > 1 for method in ('epi','prunedrace') for m in ('relrmse_subpixel','mape_subpixel')):
        conclusions.append('At one tree both selectors worsen relRMSE and MAPE. Keep the mode optional rather than replacing the luminance default.')
    lines = ['# LF initial RIS: channel target versus luminance', '',
        'Native Cornell 1440 x 2560, uniform EPI and uniform SSAT PrunedRace, 1/32 initial trees, three reuse rounds, six neighbors. Repurposing and temporal reuse are off. Full lighting remains in the reservoir; decoupled shading is off.', '',
        'The new option is `lightFieldOptions.initialRISTarget="Channel"`. The default remains `"Luminance"`. RGB transport and mixed-color neighbor coverage are retained.', '',
        ' '.join(conclusions), '',
        '## Measured results', '',
        'Mean error of four matched, independent raw-frame seeds. Frame time is the median of two process medians, each with 24 warmup and 32 measured frames. Lower is better.', '',
        '| Selector | Trees | Initial target | Frame ms | RMSE | relRMSE | MAPE |',
        '|---|---:|---|---:|---:|---:|---:|']
    for method in ('epi','prunedrace'):
        for trees in (1,32):
            for target in ('Luminance','Channel'):
                row=data['arms'][f'{method}-{trees}-{target}']
                assert len(row['runs']) == 2 and len(row['perSeed']) == 4
                m=row['metrics']
                lines.append(f'| {method} | {trees} | {target} | {row["frameMs"]:.3f} | {m["rmse_subpixel"]:.6f} | {m["relrmse_subpixel"]:.6f} | {100*m["mape_subpixel"]:.3f}% |')
    lines += ['', '## Channel / luminance ratios', '',
        'Ratios below 1 favor the channel target. Time-error uses measured frame milliseconds times the mean of squared per-seed errors, not the square of the mean error.', '',
        '| Selector / trees | Time | RMSE | relRMSE | MAPE | Time x RMSE² | Time x relRMSE² | Time x MAPE² |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,c in data['comparisons'].items():
        ratios=[c['frameTimeRatio']]+[c['metricRatio'][m] for m in ('rmse_subpixel','relrmse_subpixel','mape_subpixel')]+[c['timeErrorRatio'][m] for m in ('rmse_subpixel','relrmse_subpixel','mape_subpixel')]
        lines.append('| '+name+' | '+' | '.join(f'{v:.4f}' for v in ratios)+' |')
    lines += ['', '## Timing repeat detail', '',
        '| Arm | First process median ms | Second process median ms |', '|---|---:|---:|']
    for name,row in data['arms'].items():
        lines.append(f'| {name} | {row["runs"][0]["medianMs"]:.3f} | {row["runs"][1]["medianMs"]:.3f} |')
    lines += ['', 'Absolute frame times vary between the two process passes. Small differences between target modes should not be interpreted as established speedups; the per-pass ratios below show the timing sensitivity.', '',
        '| Selector / trees | Channel / luminance time, pass 1 | Pass 2 |', '|---|---:|---:|']
    for method in ('epi','prunedrace'):
        for trees in (1,32):
            a,b=(data['arms'][f'{method}-{trees}-{target}'] for target in ('Luminance','Channel'))
            ratios=[b['runs'][i]['medianMs']/a['runs'][i]['medianMs'] for i in range(2)]
            lines.append(f'| {method}-{trees} | {ratios[0]:.4f} | {ratios[1]:.4f} |')
    validation = dict(smokeArms=len(smoke['arms']), nativeArms=len(data['arms']), qualityImages=32,
        timingProcesses=16, measuredTimingFrames=512, channelNeighborIDsMatch=True, defaultOneTreeRegressionBitwise=True,
        crossColorNeighborFraction={name:st.mean(v['crossColorNeighborFraction'] for v in row['validation']) for name,row in data['arms'].items()},
        allFourSeedsImprove={k:v['allFourSeedsImprove'] for k,v in data['comparisons'].items()})
    reference = read_rgb(Path(manifest['reference'])).astype(np.float64)
    epsilon = max(.01*float(reference.mean()), 1e-20)
    diagnostics = dict(referenceMeanRGB=reference.mean(axis=(0,1)).tolist(), arms={})
    for name,row in data['arms'].items():
        trials=[]
        worker=out/'native'/row['runs'][0]['folder']
        for index in range(4):
            im=read_rgb(worker/f'sample-{index:02d}.PathTracer.color.0.exr').astype(np.float64)
            d=im-reference
            trials.append(dict(meanRGB=im.mean(axis=(0,1)).tolist(),
                meanErrorRGB=d.mean(axis=(0,1)).tolist(),
                rmseRGB=np.sqrt(np.mean(d*d,axis=(0,1))).tolist(),
                relrmseRGB=np.sqrt(np.mean((d/(reference+epsilon))**2,axis=(0,1))).tolist(),
                mapeRGB=np.mean(np.abs(d)/(reference+epsilon),axis=(0,1)).tolist()))
        diagnostics['arms'][name]=dict(trials=trials,
            mean={k:np.mean([t[k] for t in trials],axis=0).tolist() for k in trials[0]},
            meanErrorStandardErrorRGB=(np.std([t['meanErrorRGB'] for t in trials],axis=0,ddof=1)/2).tolist())
    write_json(out/'channel-diagnostics.json',diagnostics)
    for name,row in data['arms'].items():
        if name.endswith('Channel'):
            assert all(v['neighborsBitwiseEqualToLuminance'] for v in row['validation'])
        if name.endswith('-1-Luminance'):
            assert all(v['imageBitwiseEqualToPreviousDefault'] for v in row['validation'])
    lines += ['', '## Validation and interpretation', '',
        '- The build and targeted GPU/CPU estimator tests passed. Initial candidate tests include NEE, BSDF hits, visible emitters, unequal source densities, all three channels, zero support, RGB retention, and 1/2/16/32-tree normalization. Cross-color MIS tests include empty sources and failed shifts.',
        '- All eight smoke configurations passed image and transport checks. Neighbor IDs match bitwise between target modes, across all captured seeds and all three rounds. Native one-tree Luminance captures match the previous production uniform-selector benchmark bitwise.',
        '- Timed intervals exclude startup, compilation, warmup, capture, statistics readback and diagnostics. Timing processes run serially and reverse arm order on the second pass.',
        '- The 4096-SPP LF reference and established physical-subpixel v2 metrics are reused. No raw interlaced luminance metric is used. The reference has finite noise and this is a four-seed screening experiment.',
        '- No newly matched PT baseline or five-second accumulated images were rendered. Time-error ratios indicate relative efficiency under these settings; they are not a replacement for a new accumulated equal-time comparison.',
        '- Channel mode currently requires DirectInterlaced with repurposing off. Default Luminance behavior remains available.', '',
        'Per-color errors and mean-brightness diagnostics are recorded in `channel-diagnostics.json`. These are spatial averages over each color\'s own LF measurements; they do not combine different views into luminance. Four-frame mean-brightness agreement is only a diagnostic, not proof of unbiasedness.', '',
        'Primary formulas: epsilon = max(0.01 * mean(reference subpixels), 1e-20); RMSE = sqrt(mean((I-R)^2)); relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE = mean(abs(I-R)/(R+epsilon)).', '',
        f'Reference: `{manifest["reference"]}`',
        f'Reference SHA256: `{manifest["referenceSHA256"]}`', '',
        'Full per-seed results, neighbor validation, timing samples and ratios: `native/results.json`. Configuration and provenance: `manifest.json`. The implementation-only diff against the pre-change working files is `implementation.diff`.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(out/'validation-summary.json',validation)
    print((out/'REPORT.md').read_text(encoding='utf-8'))


if __name__=='__main__':
    main()

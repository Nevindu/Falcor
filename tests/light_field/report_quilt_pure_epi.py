"""Analyze the completed frozen quilt sampler campaign, without rendering."""
from pathlib import Path
import importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from benchmark_quilt_pure_epi import OUT, SPACINGS, ARMS, b
from single_view_equal_time import read, write, rgb, sha


def geometry_diagnostics(labels=SPACINGS):
    destination = OUT / 'geometry-audit.json'
    if destination.exists(): return read(destination)
    # Reuse the independent Cornell plane/box ray tracer from the previous audit.
    # Save the exact analysis source and adapt only its list of benchmark arms.
    source = b.ROOT / 'build/lf-quilt-wide-investigation/audit_geometry.py'
    snapshot = OUT / 'audit_geometry.py'
    original = source.read_text()
    marker = "for arm in ['quilt1','quilt8','quilt32','quilt66']:"
    assert original.count(marker) == 1
    snapshot.write_text(original.replace(marker, 'for arm in ' + repr(ARMS) + ':'))
    spec = importlib.util.spec_from_file_location('quilt_pure_epi_geometry', snapshot)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = {}
    for label in labels:
        partial = OUT / label / 'geometry-audit.json'
        if partial.exists(): result[label] = read(partial)
        else:
            result[label] = module.audit(OUT / label, SPACINGS[label])
            write(partial, result[label])
    if set(labels) == set(SPACINGS): write(destination, result)
    write(OUT / 'geometry-provenance.json', dict(original=str(source), originalSHA256=sha(source),
        analysisSHA256=sha(snapshot), adaptation='Only benchmark arm names changed. CPU analysis; no renderer changes.'))
    return result


def half_sensitivity(folder):
    destination = folder / 'reference-half-sensitivity.json'
    if destination.exists(): return read(destination)
    halves = []
    for half in range(2):
        batches = sorted((folder / 'reference' / f'half{half}').glob('batch*'))
        arrays = [rgb(p / read(p / 'reference.json')['image']).astype('f8') for p in batches]
        halves.append(sum(arrays) / len(arrays))
        del arrays
    ref = (halves[0] + halves[1]) * .5
    noise = (halves[0] - halves[1]) * .5
    noise_mse = float(np.mean(noise * noise))
    del halves
    metrics = {}
    for arm in ARMS:
        rows = []
        for row in read(folder / 'quality' / arm / 'samples.json'):
            err = rgb(folder / 'quality' / arm / row['image']).astype('f8') - ref
            mse = float(np.mean(err * err))
            cross = float(np.mean(err * noise))
            rows.append([mse, mse + noise_mse - 2 * cross, mse + noise_mse + 2 * cross])
        metrics[arm] = np.mean(rows, axis=0)
        print('Half sensitivity', folder.name, arm, flush=True)
    ratios = {a: (metrics[a] / metrics['spatial']).tolist() for a in ARMS}
    result = dict(columns=['combinedReference', 'halfA', 'halfB'], mseRatiosToSpatial=ratios,
                  note='Separate reference halves have twice the reference variance; no noise subtraction.')
    write(destination, result)
    return result


def main():
    assert read(OUT / 'completion.json')['complete']
    lines = ['# Pure EPI quilt sampling: results', '',
        'Native 4092 x 4092 Cornell quilt; 66 views; six fixed proposal slots; '
        'one fresh path; Point/Hybrid; primary emission separated; direct-light reuse on; '
        'temporal reuse off; radius 10 for disk samplers. Eight paired seeds. '
        'Every arm and both fresh PT references use the same frozen runtime.', '',
        'MSE change is relative to spatial-only at the same spacing (negative is better). '
        'Confidence intervals are paired-seed bootstrap intervals. '
        'Timing is the median of three process medians, each using 16 fenced frames after warmup.', '']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False, layout='constrained')
    geometry = geometry_diagnostics()
    summary = {}
    for ax, (label, spacing) in zip(axes, SPACINGS.items()):
        folder = OUT / label
        scores = read(folder / 'quality-metrics.json')
        times = read(folder / 'timings.json')
        pairs = read(folder / 'paired-comparisons.json')
        diag = read(folder / 'diagnostics.json')
        half = half_sensitivity(folder)
        ref = read(folder / 'reference.json')
        gate = read(folder / 'reference-noise-check.json')
        lines += [f'## Adjacent view spacing: {1000*spacing:.6g} mm', '',
            '| Method | RGB RMSE | Relative RMSE | MSE change [95% CI] | ms/frame | time x MSE change |',
            '|---|---:|---:|---:|---:|---:|']
        rows = {}
        for arm in ARMS:
            ratio = 1. if arm == 'spatial' else pairs[arm+'/spatial']['mse']['ratio']
            ci = [1., 1.] if arm == 'spatial' else pairs[arm+'/spatial']['mse']['ci95']
            proxy = ratio * times[arm]['medianMs'] / times['spatial']['medianMs']
            description = 'baseline' if arm == 'spatial' else f'{100*(ratio-1):+.3f}% [{100*(ci[0]-1):+.3f}, {100*(ci[1]-1):+.3f}]'
            lines.append(f"| {arm} | {scores[arm]['RMSE']:.6f} | {scores[arm]['relRMSE']:.6f} | {description} | {times[arm]['medianMs']:.3f} | {100*(proxy-1):+.3f}% |")
            rows[arm] = dict(mseRatioToSpatial=ratio, ci95=ci, timeMSEProxyRatio=proxy,
                ms=times[arm]['medianMs'], p90Ms=times[arm]['p90Ms'], processMedianCV=times[arm]['processMedianCV'],
                RMSE=scores[arm]['RMSE'], relRMSE=scores[arm]['relRMSE'],
                validFraction=float(np.mean([x['validFraction'] for x in diag[arm]])),
                fullFrameValidFraction=float(np.mean([x['statistics']['neighborAcceptedSlots'] /
                    x['statistics']['neighborProposalSlots'] for x in diag[arm]])),
                duplicateFraction=float(np.mean([x['duplicateFraction'] for x in diag[arm]])),
                selfFraction=float(np.mean([x['selfFraction'] for x in diag[arm]])),
                sameViewFraction=float(np.mean([x['sameViewFraction'] for x in diag[arm]])),
                meanForwardPositive=float(np.mean([x['statistics']['reuseForwardPositive'] / (4092**2) for x in diag[arm]])))
        lines += ['', 'Pure EPI versus disk x views at the same window:', '',
            '| Window | MSE change [95% CI] | Seeds improved | Views improved |', '|---|---:|---:|---:|']
        for n in (8, 32, 66):
            pair = pairs[f'epi{n}/disk{n}']; p = pair['mse']; ci = p['ci95']
            lines.append(f"| {n} | {100*(p['ratio']-1):+.3f}% [{100*(ci[0]-1):+.3f}, {100*(ci[1]-1):+.3f}] | {p['seedsWon']}/8 | {pair['viewsWon']}/66 |")
        non_emitter_changes = [100*(pairs[f'epi{n}/spatial']['nonEmitterMSE']['ratio']-1) for n in (8,32,66)]
        lines += ['', 'For the non-emitter mask (reference max RGB <= 20), pure EPI at 8/32/66 views '
            'changes MSE versus spatial by ' + ', '.join(f'{v:+.3f}%' for v in non_emitter_changes) + '.', '',
            'Native donor diagnostics (three independent seeds; fixed six-slot denominator). '
            'Valid-address and positive-shift counts cover the full frame; repeated/self fractions use '
            '4,095 sampled target locations per seed:', '',
            '| Method | Valid addresses | Repeated donor slots | Self slots | Positive forward shifts / target |',
            '|---|---:|---:|---:|---:|']
        for arm, row in rows.items():
            lines.append(f"| {arm} | {100*row['fullFrameValidFraction']:.3f}% | {100*row['duplicateFraction']:.3f}% | {100*row['selfFraction']:.3f}% | {row['meanForwardPositive']:.4f} |")
        lines += ['', 'Independent CPU geometry audit of the actual selected donor addresses:', '',
            '| Method | Same face among both-hit pairs | Mean same-face hit separation | Exact target point occluded from donor eye |',
            '|---|---:|---:|---:|']
        for arm in ARMS:
            g = geometry[label][arm]
            lines.append(f"| {arm} | {100*g['sameFaceAmongBothHitsFraction']:.3f}% | "
                f"{1000*g['sameFacePositionDistanceMeters']['mean']:.3f} mm | {100*g['exactTargetPointOccludedFraction']:.3f}% |")
        lines += ['', 'These geometry statistics use sampled valid addresses and an independent reconstruction '
            'of the saved Cornell planes/boxes and cameras. They are geometric diagnostics, not measured '
            'path contribution or a causal attribution of the MSE difference. The CPU model uses double precision; '
            'subpixel rounding near half-pixel boundaries can select an adjacent lattice pixel to the FP32 GPU calculation.']
        lines += ['', f"Fresh PT reference: {ref['spp']} spp, {ref['renderSeconds']:.3f} s summed fenced render time "
            '(compilation/capture excluded). Estimated reference-noise / method-error fractions: '
            f"RGB {gate['fractions']['RMSE']:.5f}, relative {gate['fractions']['relRMSE']:.5f}; both <= 0.05.", '',
            'Reference-half sensitivity (MSE change versus spatial, combined / half A / half B):', '']
        for arm in ARMS[1:]:
            ratios = half['mseRatiosToSpatial'][arm]
            lines.append(f"* {arm}: " + ' / '.join(f'{100*(x-1):+.3f}%' for x in ratios))
        lines.append('')
        summary[label] = rows
        names = ARMS[1:]
        values = np.array([100*(rows[a]['mseRatioToSpatial']-1) for a in names])
        cis = np.array([100*(np.array(rows[a]['ci95'])-1) for a in names]).T
        ax.barh(names, values, color=['#777777' if a.startswith('disk') else '#167c9c' for a in names])
        ax.errorbar(values, np.arange(len(names)), xerr=np.maximum(0, np.vstack([values-cis[0], cis[1]-values])),
                    fmt='none', color='black', capsize=3)
        ax.axvline(0, color='black', linewidth=.8)
        ax.invert_yaxis(); ax.set_title(f'{1000*spacing:.3g} mm between views')
        ax.set_xlabel('RGB MSE change vs spatial-only (%)\nNegative is better; 95% paired-seed CI')
        ax.grid(axis='x', alpha=.2)
    fig.suptitle('Six-neighbor quilt reuse: disk x views (gray) and pure EPI (blue)')
    fig.savefig(OUT/'comparison.png', dpi=180)
    plt.close(fig)
    findings = []
    for label, spacing in SPACINGS.items():
        rows = summary[label]
        best = min(rows, key=lambda a: rows[a]['mseRatioToSpatial'])
        efficient = min(rows, key=lambda a: rows[a]['timeMSEProxyRatio'])
        findings.append(f"At {1000*spacing:.6g} mm, the lowest RGB MSE is {best} "
            f"({100*(rows[best]['mseRatioToSpatial']-1):+.3f}% versus spatial, {rows[best]['ms']:.3f} ms). "
            f"The lowest time x MSE proxy is {efficient} ({100*(rows[efficient]['timeMSEProxyRatio']-1):+.3f}%).")
    lines[2:2] = [' '.join(findings), '',
        'Pure EPI beats disk x views at every matching window in this experiment. It beats spatial-only '
        'at all three windows with 5 mm spacing, and at the 8-view window with 18.409167 mm spacing. '
        'The wider 32/66-view windows at the larger spacing remain worse in RGB MSE than spatial-only.', '']
    lines += ['', '## Interpretation and limits', '',
        'Pure EPI projects to the nominal target surface with no residual disk offset and excludes the target view. '
        'The current disk sampler includes that view and adds Falcor disk offsets. Both use the same six stratified '
        'proposal slots and pairwise MIS; repeats and invalid projections are retained. The comparison therefore '
        'tests these complete sampling policies, not just the effect of changing disk radius.', '',
        'The retained stratified sampler is not sampling without replacement. For pure EPI, '
        'repeating a view repeats its single projected donor. Before bounds rejection, the expected '
        'repeated-slot fractions are about 11.90%, 0.607%, and 0.138% for the 8-, 32-, and '
        '66-view windows respectively (7, 31, and 65 eligible views). These are computed sampling '
        'expectations; the measured address diagnostics above include bounds rejection. Disk jitter '
        'usually gives different donor pixels when a view repeats. A distinct-view sampler would '
        'be a separate ablation, not the implementation measured here.', '',
        'Valid addresses do not guarantee matching surfaces or successful path transport. Positive shifts combine '
        'source reservoir availability and transport success; they are not a direct visibility-only measurement. '
        'Wider angular windows also increase disocclusions and out-of-bounds projections. Diagnostics support '
        'interpretation but do not isolate each cause.', '',
        'Time x MSE is an efficiency proxy, not an actual equal-time image comparison. '
        'Bootstrap intervals cover eight paired seeds on this static Cornell scene; they do not establish '
        'general performance on other materials, geometry, animation or temporal reuse.', '',
        'Validation: CPU options and three D3D12 selector tests passed. Default disk and interlaced '
        'before/after images are bitwise equal for three seeds. Every arm passed three strict reduced-resolution '
        'transport checks with unchanged tolerances. Native diagnostics verify six slots, view windows, '
        'and no same-view or vertical-offset proposals in pure EPI mode.', '']
    (OUT/'report.md').write_text('\n'.join(lines))
    write(OUT/'summary.json', summary)
    print('Report:', OUT/'report.md', flush=True)


if __name__ == '__main__': main()

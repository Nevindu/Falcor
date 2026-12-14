"""Read-only image audit and paired/region reductions for the LF Hybrid test."""
from pathlib import Path
import statistics as st
import numpy as np
import benchmark_lf_hybrid_primary_equal_time as t
import diagnose_di_policy_regions as region

b, OUT = t.b, t.OUT
read, write = t.read, t.write


def paired(x, y, key):
    assert [a['seed'] for a in x] == [a['seed'] for a in y]
    d = [a[key] - z[key] for a, z in zip(x, y)]
    m = st.mean(d); half = 2.364624251 * st.stdev(d) / np.sqrt(len(d))
    return dict(meanDifference=m, ci95=[m-half, m+half], negativeSeeds=sum(v < 0 for v in d))


def main():
    result = read(OUT / 'results.json')
    refs = result['references']['lf']
    assert t.sha(Path(refs['path'])) == refs['sha256']
    reference = np.load(refs['path'])
    masks = dict(all=np.ones(reference.shape, bool), bright=reference >= 10, other=reference < 10)
    regions = read(OUT / 'region-diagnosis.json')['results']['lf']
    quality_audit = {}
    # Check every native raw frame, including the adjacent PT sensitivity arms.
    for folder in sorted((OUT / 'quality').iterdir()):
        if not folder.is_dir():
            continue
        rows = read(folder / 'samples.json')
        assert [r['seed'] for r in rows] == b.SEEDS, folder
        lo = float('inf'); hi = -float('inf')
        for row in rows:
            image = t.rgb(folder / row['image'])
            assert image.shape == reference.shape and np.isfinite(image).all(), folder
            lo = min(lo, float(image.min())); hi = max(hi, float(image.max()))
        assert lo >= 0, (folder, lo)
        quality_audit[folder.name] = dict(frames=len(rows), minimum=lo, maximum=hi,
                                         finiteNonnegative=True, seeds=b.SEEDS)
        if folder.name not in regions:
            regions[folder.name] = region.reduce(folder, reference, masks)
    comparisons = {}
    for radius in [8, 10]:
        hn, rn = f'lf-hybrid{radius}', f'lf-reconnection{radius}'
        h, r = result['arms'][hn], result['arms'][rn]
        hr, rr = h['rows']['reuse'], r['rows']['reuse']
        mse_changes = {}
        for mask in masks:
            hm, rm = [regions[a]['regions'][mask]['meanFrameMSE'] for a in [hn, rn]]
            fraction = regions[hn]['regions'][mask]['fraction']
            mse_changes[mask] = dict(hybrid=hm, reconnection=rm,
                                    relativeChange=hm/rm-1, contributionToMSEDecrease=(rm-hm)*fraction)
        total_drop = mse_changes['all']['contributionToMSEDecrease']
        comparisons[str(radius)] = dict(
            frameTimeChange=hr['frameMs']/rr['frameMs']-1,
            paired={k:paired(hr['perSeed'], rr['perSeed'], k) for k in b.METRICS},
            regionMSE=mse_changes,
            emitterFractionOfMSEDecrease=mse_changes['bright']['contributionToMSEDecrease']/total_drop,
            timeErrorChange={k:hr['metrics'][k]['timeError']/rr['metrics'][k]['timeError']-1
                             for k in b.METRICS})
    transport = []
    for check in read(OUT / 'validation.json')['checks']:
        for row in check.get('transportStatistics', []):
            if row['seed'] == 100000 and any(x['arm'] == check['arm'] and x['seed'] == 100000 for x in transport):
                continue
            s = row['statistics']
            transport.append(dict(arm=check['arm'], seed=row['seed'],
                **{k:s[k] for k in ['identityTests', 'identityFailures', 'repeatedIdentityFailures',
                                    'reuseInverseTests', 'reuseInverseFailures', 'reuseIdentityFailures']}))
    gates = dict(timing=all(r['timingPasses5Percent'] for r in result['arms'].values()),
                 reference=all(r['referencePasses5Percent'] for r in result['arms'].values()))
    adjacency = {arm:{k:r['rows']['reuse']['metrics'][k]['mean'] < r['rows']['adjacent']['metrics'][k]['mean']
                      for k in b.METRICS} for arm, r in result['arms'].items()}
    report = dict(qualityAudit=quality_audit, shiftComparisons=comparisons, regions=regions,
                  transportDiagnostics=transport, gates=gates, reuseWinsAgainstAdjacentPT=adjacency,
                  timingProcesses=len(list((OUT / 'timing').rglob('completion.json'))),
                  qualityFrames=sum(x['frames'] for x in quality_audit.values()),
                  validationProcesses=len(list((OUT / 'validation').rglob('completion.json'))))
    write(OUT / 'findings.json', report)
    lines = ['## Paired comparison and validation audit', '',
             '**Conclusion:** Hybrid improves same-radius LF RMSE by about 9% but costs about '
             '17% more frame time. Both Hybrid arms still lose RMSE, relRMSE, MAPE, and all '
             'three time-error products to matched PT18 and adjacent PT19. Hybrid radius 8 '
             'is the best tested disk setting by RMSE time-error, at 2.393 times PT18. '
             'The result does not establish that joint LF reuse can never beat PT.', '',
             'About 85-87% of Hybrid\'s MSE decrease is in the emitter region. Elsewhere MSE '
             'falls only 2.8%; 98.1% of remaining Hybrid MSE lies outside the emitter mask. '
             'The historical single-view Reconnection result had about 55% of its MSE in '
             'that region, versus about 16% for LF with the new emission policy. Thus an '
             'emitter-focused improvement has a much smaller effect on total LF error. '
             'This accounting does not identify the specific material or transport mechanism.', '',
             'Next, compare joint EPI/PrunedRace selection against disk with the primary-emission '
             'policy and shift mapping held fixed, retaining both the Hybrid-8 and cheaper '
             'Reconnection-8 controls. Focus diagnostics on non-emitter error. No selector '
             'experiments were run in this campaign.', '',
             f"Completed {report['timingProcesses']} timing processes, {report['qualityFrames']} native quality frames, "
             f"and {report['validationProcesses']} validation processes. All native images are finite and nonnegative. "
             f"5% timing gate: {gates['timing']}; 5% reference-noise gate: {gates['reference']}.", '',
             '| Radius | Hybrid RMSE difference vs Reconnection, paired 95% CI | '
             'Emitter share of MSE decrease | Other-region MSE change | '
             'RMSE / relRMSE / MAPE time-error change vs Reconnection |',
             '|---|---|---:|---:|---|']
    for radius, c in comparisons.items():
        ci = c['paired']['RMSE']['ci95']
        changes = ' / '.join(f'{100*v:+.2f}%' for v in c['timeErrorChange'].values())
        lines.append(f"| {radius} | [{ci[0]:.6f}, {ci[1]:.6f}] | "
                     f"{100*c['emitterFractionOfMSEDecrease']:.2f}% | "
                     f"{100*c['regionMSE']['other']['relativeChange']:+.2f}% | {changes} |")
    lines += ['', 'Transport diagnostic caveat: small validation renders contain rare initial-identity '
              'and inverse-shift failures in both Hybrid and Reconnection. They repeat identically '
              'with caching on/off. Some initial failures reject a nonzero contribution, so these '
              'are not claimed to be harmless rounding differences or a proof of unbiasedness. '
              'Exact counts are retained below and in findings.json; no failures are hidden by relaxing tolerances.', '',
              '| Arm / seed | Initial identity failures / tests | Reuse inverse failures / tests | '
              'Reuse identity failures |', '|---|---:|---:|---:|']
    for s in transport:
        lines.append(f"| {s['arm']} / {s['seed']} | {s['identityFailures']} / {s['identityTests']} | "
                     f"{s['reuseInverseFailures']} / {s['reuseInverseTests']} | {s['reuseIdentityFailures']} |")
    lines += ['', 'These diagnostics were untimed. The measured production settings disable '
              'transport instrumentation and neighbor readback. Primary-emission mode, materials, '
              'camera, bounce limits, seeds and the gated disk selector are otherwise unchanged.', '']
    path = OUT / 'REPORT.md'
    original = path.read_text(encoding='utf-8').split('## Paired comparison and validation audit')[0].rstrip()
    path.write_text(original + '\n\n' + '\n'.join(lines), encoding='utf-8')
    print(dict(gates=gates, comparisons=comparisons,
               timingProcesses=report['timingProcesses'], qualityFrames=report['qualityFrames']), flush=True)


if __name__ == '__main__':
    main()

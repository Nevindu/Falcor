"""Summarize the selection-preserving native heap/period-skip experiment."""
import argparse
import statistics
from pathlib import Path
from investigate_epi_cost import BASE, read
from gris_1_tree_equal_time import write_json, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    out = args.experiment.resolve()
    report = read(out / 'report.json')
    assert report['status'] == 'complete' and report['sharedProvenanceUnchanged']
    baseline = read(BASE / 'results.json')['results']['EPI-baseline']
    metrics = baseline['metrics']
    summary = dict(settings=dict(dimensions=[1440, 2560], scene='Cornell Box', initialRISTrees=1,
        rounds=3, selectedNeighborsPerRound=6, repurposing=False, temporal=False,
        epiViewBudget=8, epiRowRadius=1, epiSigmas=[1, 1]), methods={},
        metricProvenance='All eight raw HDR images equal the previous reference-scored captures bitwise; exact metrics inherited.',
        referenceCampaign=str(BASE), periodSkippingProductionEnabled=False,
        isolatedPluginSHA256=sha(out / 'build/PathTracer.dll'),
        device=read(out / 'heap-1/device.json'))
    labels = {'linear':'Original linear selection', 'heap':'Production singleton heap', 'skip':'Heap + occupied periods (isolated)'}
    for method in labels:
        rows = [r for r in report['runs'] if r['label'].startswith(method + '-')]
        assert len(rows) == 3 and len(rows[0]['seeds']) == 8
        assert all(all(r['hdrBitwiseEqual']) for r in rows)
        for run in rows:
            folder = out / run['label']
            assert read(folder / 'process-result.json')['exitCode'] == 0
            props = read(folder / 'effective-properties.json')
            timed = read(folder / 'timing-effective-properties.json')
            expected = dict(epiSourceViewBudget=8, epiRowRadius=1, epiNeighbors=6,
                epiSigmaX=1, epiSigmaY=1, rounds=3, repurposing=False,
                epiGuidance='PrimaryHit', epiSharedCandidates=True, epiLookup='Arithmetic')
            for properties in (props, timed):
                assert properties['samplesPerPixel'] == 1
                assert not properties['reSTIRPathTracingOptions']['useTemporalResampling']
                assert all(properties['lightFieldOptions'][k] == v for k,v in expected.items())
            assert timed['lightFieldOptions']['neighborDiagnosticSamples'] == 0
            assert not timed['lightFieldOptions']['profileReuseStages']
            assert not timed['lightFieldOptions']['measureReuseSuccess']
        if method != 'linear':
            assert all(r['selectedIDsBitwiseEqual'] for r in rows)
        frame = statistics.median(r['frameMs'] for r in rows)
        select = statistics.median(next(v for k, v in r['gpuMs'].items() if k.endswith('/LF weighted neighbor preselection/gpu_time')) for r in rows)
        samples = read(out / (method + '-1') / 'samples.json')
        summary['methods'][method] = dict(label=labels[method], frameMs=frame, preselectionGPUms=select,
            processMediansMs=[r['frameMs'] for r in rows], metrics=metrics,
            periodMetadataBytes=samples[0]['statistics']['epiRowIndexBytes'],
            timeErrorSquared={k: frame * v['mean'] ** 2 for k,v in metrics.items()},
            timeMeanSquaredError={k:frame * statistics.mean(s[k] ** 2 for s in baseline['perSeed']) for k in metrics})
    ref = summary['methods']['linear']
    heap = summary['methods']['heap']
    for value in summary['methods'].values():
        value['frameChangePercentVsOriginal'] = 100 * (value['frameMs'] / ref['frameMs'] - 1)
        value['preselectionChangePercentVsOriginal'] = 100 * (value['preselectionGPUms'] / ref['preselectionGPUms'] - 1)
        value['frameChangePercentVsHeap'] = 100 * (value['frameMs'] / heap['frameMs'] - 1)
    write_json(out / 'summary.json', summary)
    lines = ['# EPI singleton heap and occupied-period experiment', '',
        'Native Cornell: 1440 x 2560, one RIS tree, three reuse rounds, six joint neighbours per round. '
        'Repurposing and temporal reuse OFF. Original EPI coverage: eight bins, three rows, sigmas 1/1, '
        'angular radius 4, no distance cutoff. Captured primary-hit guidance and shared geometry remain enabled. '
        f"Timing device: {summary['device']['adapter']}, {summary['device']['api']}.", '',
        '| Variant | Frame ms | Preselection GPU ms | Frame change |', '|---|---:|---:|---:|']
    for row in summary['methods'].values():
        lines.append(f"| {row['label']} | {row['frameMs']:.3f} | {row['preselectionGPUms']:.3f} | {row['frameChangePercentVsOriginal']:+.2f}% |")
    lines += ['', 'Each method ran in three fresh processes, rotated through all three run-order positions. '
        'Each process used 24 warmup frames and 16 measured renderFrame()+device.wait frames. '
        'Table values are medians of process medians. GPU stage times come from separate three-frame profiling runs. '
        'Diagnostic captures, readbacks, shader compilation and initialization are excluded from timing.', '',
        'All eight paired raw HDR captures are bitwise identical across all three variants and the previous EPI baseline. '
        'Sampled selected IDs also match bitwise across all three rounds. Independent random selection per round is preserved.', '',
        f"Therefore accuracy is unchanged: RMSE {metrics['rmse_subpixel']['mean']:.9f}, "
        f"relRMSE {metrics['relrmse_subpixel']['mean']:.9f}, MAPE {100 * metrics['mape_subpixel']['mean']:.6f}%. "
        'These are means over eight seeds against the existing 4096-spp reference, in raw physical RGB subpixels. '
        'Relative errors use reference + epsilon, epsilon=0.008456253378533818.', '',
        '| Variant | ms x mean(RMSE)^2 | ms x mean(relRMSE)^2 | ms x mean(MAPE)^2 |', '|---|---:|---:|---:|']
    for row in summary['methods'].values():
        values = row['timeErrorSquared']
        lines.append(f"| {row['label']} | {values['rmse_subpixel']:.6f} | {values['relrmse_subpixel']:.6f} | {values['mape_subpixel']:.6f} |")
    skip = summary['methods']['skip']
    lines += ['', 'Time-error products are efficiency proxies, not equal-time renders. MAPE uses a ratio in its product; '
        'that product is heuristic. The JSON also records time times mean squared per-seed error.', '',
        'The production heap specializes singleton ownership only. It preserves random keys and sorted IDs, '
        'while grouped/repurposed ownership retains maximum-score deduplication.', '',
        f"The isolated period-skipping variant adds {skip['periodMetadataBytes']:,} bytes "
        f"({skip['periodMetadataBytes']/2**20:.3f} MiB) of immutable calibration metadata. "
        'It records which inverse intervals contain at least one authoritative same-bin stripe, including guarded phase wraps. '
        'The shader uses bit scans to skip empty intervals, then applies the unchanged endpoint validation, '
        'scoring and original period search limit. No extra rays or per-frame pixel enumeration are introduced. '
        'Calibration setup still enumerates the finite layout on the CPU to construct and certify the metadata; '
        'that one-time work is excluded from steady-state frame timing.', '',
        'Validation: the focused CPU/D3D12/Vulkan suite passed, including a heap-versus-linear oracle covering capacities 0..8, '
        'empty/short/full streams, reverse order and nonfinite scores. The production rendering validation passed all 15 cases. '
        'The isolated lookup oracle passed on D3D12 and Vulkan for 1x1, 7x9, 65x17 and native 1440x2560 layouts, '
        'including every native physical subpixel, +/-0.25 stripe probes, out-of-panel predictions and both view directions.', '',
        'Only the singleton heap is integrated into production. Occupied-period skipping remains an isolated experiment, '
        'with its source, DLL, shader, test executable and logs retained under this directory. '
        'The copied runtime was restored after benchmarking, and production source/binary provenance stayed unchanged.', '',
        'Reproduce from the repository:', '', '```powershell',
        'python tests/light_field/experiment_epi_occupied_periods.py --output <new-directory>',
        'python tests/light_field/summarize_epi_occupied_periods.py <new-directory>', '```', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(out / 'report.md')


if __name__ == '__main__':
    main()

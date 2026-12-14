"""Native Cornell EPI uniform/compatibility blend, using an immutable runtime."""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st

import numpy as np
from experiment_ssat_coverage import invoke, idle_gpu
from gris_1_tree_equal_time import ROOT, DEPLOY, SEEDS, METRICS, read_json, write_json, sha, provenance, PrimaryScorer, read_rgb
from benchmark_ssat_uniform import summarize
from benchmark_ssat_uniform_xy1 import compare
from run_epi_sigma_ablation import diagnostics

BASE = Path('D:/Falcor9-Benchmarks/epi_sigma_ablation/20261011-sweep')
VARIANTS = {'uniform': 0., 'blend-050': .5, 'blend-075': .75, 'compatibility': 1.}


def save(out, data):
    for row in data['records'].values():
        if not row['runs'] or len(row['perSeed']) != len(SEEDS):
            continue
        row['frameMs'] = st.median(r['median'] for r in row['runs'])
        row['metrics'] = {k: summarize([s[k] for s in row['perSeed']]) for k in METRICS}
        row['timeMeanSquaredError'] = {k: row['frameMs'] * st.mean(s[k]**2 for s in row['perSeed']) for k in METRICS}
        if 'metrics' in data['records'].get('uniform', {}):
            row['vsUniform'] = compare(row, data['records']['uniform'])
    write_json(out/'results.json', data)
    lines = ['# EPI uniform and compatibility blend', '', f"Status: {data['status']}.", '',
        'Native Cornell 1440x2560, one RIS tree, three reuse rounds, six neighbours per round, eight bins, angular radius four, three rows, at most 48 addresses. Uniform EPI base score; no residual cutoff. Production heap, arithmetic lookup, shared candidate geometry. Repurposing and temporal reuse OFF.', '',
        'The candidate pool retains the existing sampled-primary EPI guide. Only compatibility uses independent nominal hits, refreshed each frame. This isolates the added weighting; it is not a proof of unbiasedness for the existing sampled-primary candidate construction.', '',
        'w=(1-alpha)+alpha*h, h=exp(-worldDistance/s)*max(normalDot,0)^8, s=targetDistance*sqrt(0.05/pi). For alpha=1 all positive weights outrank exact zeros; missing slots are filled uniformly from zero-weight candidates. Tiny positive weights remain positive through log-space scoring.', '',
        'Headline times include nominal guide tracing, cache writes and reads, and selection. Alpha=0 disables this extra work. Eight paired raw linear HDR seeds, frozen 4096-spp reference; three fresh timing processes per setting, each 24 warmups and 16 synchronized frames without profiling or diagnostics. Separate GPU stage timings are diagnostic.', '',
        '| Alpha | Runs | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) | Distinct IDs / 18 slots |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in data['records'].values():
        if 'metrics' not in row:
            continue
        m, e = row['metrics'], row['timeMeanSquaredError']
        lines.append(f"| {row['alpha']:g} | {len(row['runs'])} | {row['frameMs']:.3f} | {m['rmse_subpixel']['mean']:.6f} | {m['relrmse_subpixel']['mean']:.6f} | {100*m['mape_subpixel']['mean']:.4f} | {e['rmse_subpixel']:.5f} | {e['relrmse_subpixel']:.5f} | {e['mape_subpixel']:.5f} | {st.mean(s['distinctAcrossRounds'] for s in row['selection']):.3f} |")
    lines += ['', 'Time-error products use milliseconds and MAPE ratios. These are efficiency proxies, not measured equal-time renders; the MAPE product is heuristic. Relative metrics divide by reference + 0.008456253378533818. Seed-wise paired differences and standard errors are in results.json. Reference uncertainty is shared. Distinct source IDs do not measure independent path ancestry.', '',
        'The uniform control must match the prior campaign bitwise for all eight images and selected-ID captures. The 0.5 and 1.0 variants also compare arithmetic versus indexed lookup on two native seeds. Cached nominal target hits must be identical across seeds and variants for this static scene.', '',
        'Implementation parameters: epiScoreMode="Uniform", epiCompatibilityAlpha=alpha, epiCompatibilitySolidAngle=0.05, epiCompatibilityNormalPower=8. Geometry is sampled independently of reservoir contents and radiance; no outcome-dependent retries are used.']
    (out/'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quality-control', type=Path, help='Require every setting to match an earlier eight-seed campaign bitwise')
    args = parser.parse_args()
    out, runtime = args.output.resolve(), args.output.resolve()/'runtime'
    idle_gpu()
    assert not out.exists()
    assert shutil.disk_usage(out.parent).free > 8 * 1024**3
    out.mkdir(parents=True)
    shared = provenance()
    plan = read_json(BASE/'plan.json')
    reference = Path(plan['quality']['reference'])
    assert sha(reference) == plan['quality']['referenceSHA256']
    manifest = dict(status='running', startedUtc=datetime.now(timezone.utc).isoformat(),
        baseline=str(BASE), runtime=str(runtime), reference=str(reference), referenceSHA256=sha(reference),
        variants=VARIANTS, sharedProvenance=shared, seeds=SEEDS, dimensions=[1440,2560],
        rounds=3, neighbors=6, initialTrees=1, bins=8, rows=3, maximumAddresses=48,
        candidateGeometry='CapturedPrimaryHit', compatibilityGeometry='NominalPerFrame',
        compatibilitySolidAngle=.05, compatibilityNormalPower=8.,
        timingProcessesPerConfiguration=3, warmupFrames=24, measuredFrames=16,
        schedule='Four settings x three timing processes, plus two indexed validation processes',
        extraValidation='Two native seeds each at alpha=0.5 and alpha=1: arithmetic versus indexed',
        rendererVariant='Production heap, no occupied-period skipping; compiled compatibility blend')
    manifest['additionalQualityControl'] = str(args.quality_control.resolve()) if args.quality_control else None
    write_json(out/'manifest.json', manifest)
    shutil.copytree(BASE/'runtime', runtime,
        ignore=shutil.ignore_patterns('*.pdb', '*.lib', '*.exp', '*.log', '__pycache__', '.shadercache'))
    for name in ['Mogwai.exe', 'Falcor.dll', 'FalcorTest.exe', 'plugins/PathTracer.dll']:
        shutil.copy2(DEPLOY/name, runtime/name)
    for folder in ['ReSTIRPathTracing', 'RenderPasses/PathTracer', 'Tests/Rendering']:
        shutil.copytree(DEPLOY/'shaders'/folder, runtime/'shaders'/folder, dirs_exist_ok=True)
    for name in ['render.py', 'calibration.json']:
        shutil.copy2(BASE/name, out/name)
    shutil.copy2(Path(plan['quality']['metricSchema']), out/'metric-schema.json')
    for name in [Path(__file__).name, 'experiment_ssat_coverage.py', 'gris_1_tree_equal_time.py',
                 'benchmark_ssat_uniform.py', 'benchmark_ssat_uniform_xy1.py', 'run_epi_sigma_ablation.py',
                 'compare_neighbor_selections.py', 'investigate_epi_cost.py']:
        shutil.copy2(ROOT/'tests/light_field'/name, out/name)
    files = [runtime/'Mogwai.exe', runtime/'Falcor.dll', runtime/'plugins/PathTracer.dll']
    files += list((runtime/'shaders/ReSTIRPathTracing').glob('*.slang'))
    manifest['runtimeHashes'] = {str(p.relative_to(runtime)): sha(p) for p in files}
    write_json(out/'manifest.json', manifest)
    cfg = read_json(BASE/'uniform-run1/settings.json')
    cfg['baseConfiguration']['options']['lightFieldOptions']['calibrationProfile'] = str(out/'calibration.json')
    scorer = PrimaryScorer(read_rgb(reference), read_json(out/'metric-schema.json'))
    expected_camera = read_json(BASE/'uniform-run1/configuration.json')['camera']
    data = dict(status='running', records={}, validations={})
    nominal_digest = None
    schedule = [(name, 0, False) for name in VARIANTS]
    schedule += [(name, 0, True) for name in ['blend-050', 'compatibility']]
    schedule += [(name, 1, False) for name in reversed(VARIANTS)]
    schedule += [(name, 2, False) for name in VARIANTS]
    try:
        for name, repeat, check in schedule:
            idle_gpu()
            assert provenance() == shared, 'Source/deployment changed during campaign'
            alpha = VARIANTS[name]
            folder = out/(f'{name}-indexed' if check else f'{name}-run{repeat+1}')
            settings = copy.deepcopy(cfg)
            settings.update(seeds=list(SEEDS[:2] if check else SEEDS) if repeat == 0 else [],
                qualityProfile=not check, unprofiledTiming=True, timingWarmup=24, timingFrames=16)
            settings['lightFieldOverrides'].update(epiSourceViewBudget=8, angularRadius=4, epiRowRadius=1,
                epiNeighbors=6, epiScoreMode='Uniform', epiLookup='Indexed' if check else 'Arithmetic',
                epiDistanceCutoff=0., epiCompatibilityAlpha=alpha, epiCompatibilitySolidAngle=float(np.float32(.05)),
                epiCompatibilityNormalPower=8., neighborDiagnosticSamples=8192 if settings['seeds'] else 0)
            print('START', folder.name, flush=True)
            timing = invoke(runtime, folder, out/'render.py', settings)
            config = read_json(folder/'configuration.json')
            assert config['dimensions'] == [1440,2560] and config['camera'] == expected_camera
            effective = read_json(folder/'effective-properties.json')['lightFieldOptions']
            assert effective['rounds'] == 3 and effective['epiNeighbors'] == 6
            assert not effective['repurposing'] and effective['epiSharedCandidates'] and effective['epiGuidance'] == 'PrimaryHit'
            captured = []
            if settings['seeds']:
                samples = read_json(folder/'samples.json')
                assert [s['seed'] for s in samples] == settings['seeds']
                for i, sample in enumerate(samples):
                    stats = sample['statistics']
                    assert stats['freshPaths'] == stats['targets'] == stats['groups'] == 11059200
                    assert stats['reuseCandidateSlots'] == 6 and (stats['epiRowIndexBytes'] > 0) == check
                    assert stats['epiCompatibilityAlpha'] == alpha
                    assert stats['compatibilityHitBytes'] == (265420800 if alpha else 0)
                    image = folder/f'sample-{i:02d}.PathTracer.color.0.exr'
                    rgb = read_rgb(image)
                    assert np.isfinite(rgb).all()
                    m = sample['metadata']
                    ids = np.fromfile(folder/f'seed-{i:02d}.u32', dtype='<u4').reshape(m['rounds'],m['sampleCount'],m['slots'])
                    assert np.all(ids < 11059200), 'Expected six valid neighbours for this Cornell configuration'
                    target = np.arange(m['sampleCount'])*m['sampleStride']
                    assert not np.any(ids == target[None,:,None])
                    assert np.all(np.diff(np.sort(ids.astype(np.int64),axis=-1),axis=-1) > 0)
                    assert not np.array_equal(ids[0], ids[1])
                    guide = folder/f'seed-{i:02d}.u32.epi-guide.f32'
                    assert guide.read_bytes() == (BASE/'uniform-run1'/guide.name).read_bytes()
                    if alpha:
                        nominal = folder/f'seed-{i:02d}.u32.compat-target.f32'
                        assert np.isfinite(np.fromfile(nominal,dtype='<f4')).all()
                        if nominal_digest is None: nominal_digest = sha(nominal)
                        assert sha(nominal) == nominal_digest, 'Nominal guide depends on seed or variant'
                    if alpha == 0 or check:
                        control = BASE/'uniform-run1' if alpha == 0 else out/f'{name}-run1'
                        assert np.array_equal(rgb, read_rgb(control/image.name)), 'HDR oracle mismatch'
                        assert (folder/f'seed-{i:02d}.u32').read_bytes() == (control/f'seed-{i:02d}.u32').read_bytes(), 'Selected-ID oracle mismatch'
                    if args.quality_control and not check:
                        control = args.quality_control/f'{name}-run1'
                        assert np.array_equal(rgb, read_rgb(control/image.name)), 'Previous implementation HDR mismatch'
                        assert (folder/f'seed-{i:02d}.u32').read_bytes() == (control/f'seed-{i:02d}.u32').read_bytes(), 'Previous implementation ID mismatch'
                    captured.append(dict(seed=sample['seed'], sha256=sha(image), **scorer(rgb)))
            if check:
                data['validations'][name+'ArithmeticVsIndexed'] = dict(seeds=list(SEEDS[:2]),hdrBitwiseEqual=True,selectedIDsBitwiseEqual=True)
            else:
                row = data['records'].setdefault(name, dict(alpha=alpha, runs=[], perSeed=[]))
                if captured:
                    row['perSeed'] = captured
                    row['selection'] = diagnostics(folder, out/'uniform-run1', read_json(out/'calibration.json')['optics'])
                    for s in row['selection']: s['samePrimaryGuideViewBinFraction'] = s.pop('sameViewFraction')
                    if alpha == 0: data['validations']['uniformControl'] = 'All eight HDR images and selected IDs match prior uniform baseline bitwise'
                events = read_json(folder/'timings.json')['static']['profiler']['events']
                row['runs'].append(dict(folder=folder.name, **timing,
                    gpuMs={k: st.mean(v['records']) for k,v in events.items() if k.endswith('/gpu_time')}))
            save(out, data)
            print('COMPLETE', folder.name, timing['median'], flush=True)
        data['validations']['staticNominalTargetGeometrySHA256'] = nominal_digest
        if args.quality_control:
            data['validations']['previousImplementation'] = 'All 32 native HDR images and selected-ID captures match bitwise'
        data['status'] = 'complete'
    except BaseException as error:
        data.update(status='failed', failure=repr(error))
        raise
    finally:
        data['sharedProvenanceUnchanged'] = provenance() == shared
        data['runtimeUnchanged'] = all(sha(runtime/p) == digest for p,digest in manifest['runtimeHashes'].items())
        save(out, data)
        manifest.update(status=data['status'], finishedUtc=datetime.now(timezone.utc).isoformat(),
            sharedProvenanceUnchanged=data['sharedProvenanceUnchanged'], runtimeUnchanged=data['runtimeUnchanged'],
            scriptsSHA256={p.name: sha(p) for p in out.glob('*.py')})
        write_json(out/'manifest.json', manifest)
    print('BENCHMARK COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()

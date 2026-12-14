"""Quick isolated uniform-weight PrunedRace benchmark on accepted full XY3 support."""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st
import subprocess

import numpy as np
from experiment_ssat_coverage import idle_gpu, invoke
from gris_1_tree_equal_time import PrimaryScorer, read_rgb, sha, write_json, read_json, ROOT, SEEDS, METRICS

BASE = Path('D:/Falcor9-Benchmarks/ssat_full_xy3/20261001T131740Z')
EPI = Path('D:/Falcor9-Benchmarks/epi_sigma_ablation/20261011-sweep/results.json')
UNIFORM_TWO = Path('D:/Falcor9-Benchmarks/ssat_uniform/20261011-quick-full-xy3')


def replace_body(text, signature, body):
    assert text.count(signature) == 1
    start = text.index('{', text.index(signature))
    end, depth = start + 1, 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[:start] + '{\n' + body + '\n    }' + text[end:]


def uniform_shader(source):
    # Eligibility and duplicate ownership remain in the builders. Weight each
    # distinct admitted candidate once, regardless of overlapping query count.
    for signature in ['float horizontalShearRowWeight(int y)',
                      'float weightFromAngularRow(float3 candidate, int2 pixel, float wy, float angularWeights[7])',
                      'float weight(float3 candidate, int2 pixel)']:
        source = replace_body(source, signature, '        return 1.f; // Uniform over the admitted candidate union.')
    return replace_body(source,
        'float weightUpperBound(float3 candidate, int2 pixel, float wy, out float angularWeights[7])',
        '        for (uint i = 0; i < 7; ++i) angularWeights[i] = 0.f;\n'
        '        return 1.f; // Exact bound; a Gaussian bound would be unsafe here.')


def summarize(values):
    return dict(mean=st.mean(values), standardError=st.stdev(values) / len(values)**.5)


def cutoff_shader(source, cutoff):
    # Update both the analytic ranges and the independent exhaustive predicate.
    # With 27 stripes, pitch 18.449, and cutoff <= 6, at most two nonempty
    # angular intervals fit. The GPU oracle checks the compact two-run result.
    assert cutoff in (2, 6)
    if cutoff == 2:
        return source
    assert source.count('phase - 2.f / views') == 2
    assert source.count('phase + 2.f / views') == 2
    source = source.replace('phase - 2.f / views', f'phase - {cutoff}.f / views')
    source = source.replace('phase + 2.f / views', f'phase + {cutoff}.f / views')
    return source.replace('// Experimental fixed two-view support for angular-kernel ablation.\n'
                          '        // Small nonzero Gaussian tails are excluded for every sigma.',
                          f'// Experimental fixed +/-{cutoff}-view support for uniform sampling.\n'
                          '        // Eligibility is a hard cutoff, independent of Gaussian weights.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cutoff', type=int, choices=(2, 6), default=2)
    args = parser.parse_args()
    out, cutoff = args.output, args.cutoff
    control_label = 'gaussian-control' if cutoff == 2 else 'cutoff2-control'
    control_folder = BASE/'full_x3_y3' if cutoff == 2 else UNIFORM_TWO/'uniform-1'
    control_name = 'gaussian-same-support' if cutoff == 2 else 'uniform-cutoff2'
    idle_gpu()
    out.mkdir(parents=True, exist_ok=False)
    previous = read_json(BASE/'manifest.json')
    assert previous['status'] == 'accepted'
    shared = {p: sha(Path(p)) for p in previous['sharedHashes']}
    manifest = dict(status='running', startedUtc=datetime.now(timezone.utc).isoformat(),
        support=previous['coverage'], spatialOffsets=previous['spatialOffsets']['full_x3_y3'],
        angularOffsets=previous['angularOffsets'], angularCutoff=cutoff, weighting='one per distinct eligible candidate',
        reference=previous['reference'], referenceSha256=previous['referenceSha256'],
        seeds=SEEDS, sharedHashes=shared, sourceCampaign=str(BASE), uniformTimingProcesses=3,
        controlTimingProcesses=1, controlSeeds=list(SEEDS[:2]), controlFolder=str(control_folder),
        controlLabel=control_label)
    write_json(out/'manifest.json', manifest)
    runtime = out/'runtime'
    shutil.copytree(BASE/'runtime', runtime,
        ignore=shutil.ignore_patterns('*.pdb', '*.lib', '*.exp', '*.log', '__pycache__', '.shadercache'))
    assert sha(runtime/'plugins/PathTracer.dll') == previous['experimentalPluginSha256']
    for name in ['calibration.json', 'metric-schema.json']:
        shutil.copy2(BASE/name, out/name)
    source = (BASE/'LFSSAT-full_x3_y3.slang').read_text()
    uniform_two = uniform_shader(source)
    uniform = cutoff_shader(uniform_two, cutoff)
    control_shader = source if cutoff == 2 else uniform_two
    (out/'LFSSAT-gaussian.slang').write_text(source)
    (out/'LFSSAT-uniform.slang').write_text(uniform)
    (out/'LFSSAT-control.slang').write_text(control_shader)
    shutil.copy2(BASE/'LFNeighbors-full_x3_y3.slang', out/'LFNeighbors.slang')
    worker = out/'render.py'
    worker.write_text((ROOT/'tests/light_field/render_selection_quality.py').read_text().replace(
        'measureReuseSuccess=False, profileReuseStages=True)',
        'measureReuseSuccess=False, profileReuseStages=True, neighborDiagnosticSamples=0)'))
    shutil.copy2(__file__, out/Path(__file__).name)
    for name in ['experiment_ssat_coverage.py', 'gris_1_tree_equal_time.py']:
        shutil.copy2(ROOT/'tests/light_field'/name, out/name)
    dst = runtime/'shaders/ReSTIRPathTracing/LFSSAT.slang'
    shutil.copy2(out/'LFNeighbors.slang', runtime/'shaders/ReSTIRPathTracing/LFNeighbors.slang')
    dst.write_text(uniform)
    oracle = (BASE/'Oracle-full_x3_y3.slang').read_text()
    needle = 'errors.w += asuint(original) != asuint(optimized) || upper < original ? 1u : 0u;'
    assert oracle.count(needle) == 1
    oracle = oracle.replace(needle, needle + '\n                    errors.w += original != 1.f || upper != 1.f ? 1u : 0u;')
    (out/'Oracle-uniform.slang').write_text(oracle)
    (runtime/'shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang').write_text(oracle)
    data = dict(status='running', runs=[], perSeed=[])
    try:
        print('START GPU oracle', flush=True)
        with (out/'oracle.log').open('w') as log:
            done = subprocess.run([str(runtime/'FalcorTest.exe'), '--device-type', 'd3d12',
                '--test-case', 'LightFieldSSATPruned'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        assert done.returncode == 0 and '[  PASSED  ] 1 test.' in (out/'oracle.log').read_text(errors='replace')
        data['exhaustiveGPUOraclePassed'] = True
        print('PASS GPU oracle', flush=True)
        assert sha(Path(previous['reference'])) == previous['referenceSha256']
        scorer = PrimaryScorer(read_rgb(Path(previous['reference'])), read_json(out/'metric-schema.json'))
        cfg = read_json(BASE/'full_x3_y3/settings.json')
        cfg['baseConfiguration']['options']['lightFieldOptions']['calibrationProfile'] = str(out/'calibration.json')
        cfg.update(qualityProfile=True, unprofiledTiming=True, timingWarmup=24, timingFrames=16)
        camera = read_json(BASE/'full_x3_y3/configuration.json')['camera']
        # Small matched control validates continuity of this frozen runtime.
        for label, seeds, weighting in [(control_label, list(SEEDS[:2]), control_shader),
                ('uniform-1', list(SEEDS), uniform), ('uniform-2', [], uniform), ('uniform-3', [], uniform)]:
            assert all(sha(Path(p)) == digest for p,digest in shared.items())
            dst.write_text(weighting)
            settings = copy.deepcopy(cfg)
            settings['seeds'] = seeds
            settings['lightFieldOverrides']['neighborDiagnosticSamples'] = 8192 if seeds else 0
            folder = out/label
            print('START', label, flush=True)
            timing = invoke(runtime, folder, worker, settings)
            actual = read_json(folder/'configuration.json')
            assert actual['camera'] == camera and actual['dimensions'] == [1440,2560]
            props = read_json(folder/'effective-properties.json')['lightFieldOptions']
            assert props['rounds'] == 3 and props['spatialNeighbors'] + props['angularNeighbors'] == 6
            assert not props['repurposing'] and props['ssatSampler'] == 'PrunedRace'
            if seeds:
                samples = read_json(folder/'samples.json')
                assert [s['seed'] for s in samples] == seeds
                for i, sample in enumerate(samples):
                    image = folder/f'sample-{i:02d}.PathTracer.color.0.exr'
                    rgb = read_rgb(image)
                    assert np.isfinite(rgb).all()
                    stats = sample['statistics']
                    assert stats['freshPaths'] == stats['targets'] == 11059200 and stats['reuseCandidateSlots'] == 6
                    ids = np.fromfile(folder/f'seed-{i:02d}.u32', dtype='<u4')
                    if label == control_label:
                        assert np.array_equal(rgb, read_rgb(control_folder/image.name))
                        assert (folder/f'seed-{i:02d}.u32').read_bytes() == (control_folder/f'seed-{i:02d}.u32').read_bytes()
                    else:
                        meta = sample['metadata']
                        ids = ids.reshape(meta['rounds'],meta['sampleCount'],meta['slots'])
                        assert np.all((ids == 0xffffffff) | (ids < 11059200))
                        ordered = np.sort(ids, axis=-1)
                        assert not np.any((ordered[...,1:] == ordered[...,:-1]) & (ordered[...,1:] != 0xffffffff))
                        assert not np.array_equal(ids[0], ids[1])
                        data['perSeed'].append(dict(seed=sample['seed'],sha256=sha(image),**scorer(rgb)))
                if label == control_label: data['controlBitwiseEqual'] = True
            events = read_json(folder/'timings.json')['static']['profiler']['events']
            data['runs'].append(dict(label=label, **timing, gpuMs={k:st.mean(v['records']) for k,v in events.items() if k.endswith('/gpu_time')}))
            write_json(out/'results.json', data)
            print('COMPLETE', label, timing['median'], flush=True)
        data['frameMs'] = st.median(r['median'] for r in data['runs'] if r['label'].startswith('uniform'))
        old = (next(r for r in read_json(BASE/'results.json')['records'] if r['name'] == 'full_x3_y3')
               if cutoff == 2 else read_json(UNIFORM_TWO/'results.json'))
        epi = read_json(EPI)['records']['uniform']
        data['metrics'] = {k:summarize([a[k] for a in data['perSeed']]) for k in METRICS}
        data['timeMeanSquaredError'] = {k:data['frameMs']*st.mean(a[k]**2 for a in data['perSeed']) for k in METRICS}
        data['comparisons'] = {}
        for name, rows, t in [(control_name, old['perSeed'], data['runs'][0]['median']),
                              ('epi-uniform-prior-campaign', epi['perSeed'], epi['frameMs'])]:
            assert [a['seed'] for a in rows] == list(SEEDS)
            data['comparisons'][name] = dict(frameMs=t, metrics={k:summarize([a[k] for a in rows]) for k in METRICS},
                timeMeanSquaredError={k:t*st.mean(a[k]**2 for a in rows) for k in METRICS},
                pairedDifferences={k:summarize([a[k]-b[k] for a,b in zip(data['perSeed'],rows)]) for k in METRICS})
        data['status'] = 'complete'
        lines = ['# Uniform PrunedRace quick benchmark', '',
            'Native Cornell 1440x2560, one RIS tree, three rounds, six neighbours. Full X/Y offsets {-3,0,3}, seven angular query offsets {-3,...,3}, radius-one gathers. '
            f'Fixed guarded angular cutoff +/-{cutoff} per query. Temporal reuse, repurposing and compatibility OFF.', '',
            'Uniform assigns weight 1 once per distinct eligible candidate. Spatial support and per-round random-key generation are unchanged. GPU exhaustive selection, membership and bound tests passed. '
            f'Two {control_label} seeds reproduce saved images and selected IDs bitwise.', '',
            'Eight paired quality seeds use the same frozen 4096-spp reference. Tested uniform timing is the median of three fresh-process medians; the quick control has one fresh timing process. Each uses 24 warmup and 16 measured synchronized frames with diagnostics and profiling disabled. GPU profiling is separate. EPI timing is from the prior campaign.', '',
            '| Method | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name, row in [(f'PrunedRace uniform cutoff {cutoff}',data), *data['comparisons'].items()]:
            m,e=row['metrics'],row['timeMeanSquaredError']
            lines.append(f"| {name} | {row['frameMs']:.3f} | {m['rmse_subpixel']['mean']:.6f} | {m['relrmse_subpixel']['mean']:.6f} | {100*m['mape_subpixel']['mean']:.4f} | {e['rmse_subpixel']:.5f} | {e['relrmse_subpixel']:.5f} | {e['mape_subpixel']:.5f} |")
        lines += ['', 'Time-error products use milliseconds and MAPE ratios; they are efficiency proxies, not equal-time renders. The MAPE product is heuristic. The exploratory result is specific to this scene, camera and candidate support. Shared reference uncertainty is not subtracted. Raw seeds, settings, images, selections, timing samples, hashes and paired standard errors are retained.']
        (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    except BaseException as error:
        data.update(status='failed', failure=repr(error))
        raise
    finally:
        data['sharedSourcesUnchanged'] = all(sha(Path(p)) == digest for p,digest in shared.items())
        write_json(out/'results.json', data)
        manifest.update(status=data['status'],finishedUtc=datetime.now(timezone.utc).isoformat(),
            sharedSourcesUnchanged=data['sharedSourcesUnchanged'],
            artifactsSHA256={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.slang','.py')},
            pluginSHA256=sha(runtime/'plugins/PathTracer.dll'))
        write_json(out/'manifest.json', manifest)
    print('BENCHMARK COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()

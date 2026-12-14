"""Uniform PrunedRace: X/Y {-1,0,1}, angular cutoffs 2 and 6, isolated runtime."""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st
import subprocess

import numpy as np
from benchmark_ssat_uniform import BASE, UNIFORM_TWO, uniform_shader, cutoff_shader, summarize
from experiment_ssat_coverage import idle_gpu, invoke
from gris_1_tree_equal_time import PrimaryScorer, read_rgb, sha, write_json, read_json, ROOT, SEEDS, METRICS

PRIOR = {2: UNIFORM_TWO, 6: Path('D:/Falcor9-Benchmarks/ssat_uniform/20261011-cutoff6-full-xy3')}


def replace(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old), count)
    return text.replace(old, new)


def narrow_shaders(source, neighbors, oracle):
    source = replace(source, '// X/Y offsets {-3,0,3}, radius-one gathers, seven view offsets {-3..3}.',
                     '// X/Y offsets {-1,0,1}, radius-one gathers, seven view offsets {-3..3}.')
    source = replace(source, 'float pad = float(radius + 4u);', 'float pad = float(radius + 2u);')
    source = replace(source, '// Radius-one windows at {-3,0,3} tile a contiguous nine-column/nine-row support.',
                     '// Radius-one windows at {-1,0,1} overlap to form five-column/five-row support.')
    source = replace(source, 'int(radius + 3u)', 'int(radius + 1u)', 2)
    source = replace(source, 'abs(y - bases[query].y) > 4', 'abs(y - bases[query].y) > 2')
    for index in ('query', 'i'):
        for sign in ('-', '+'):
            source = replace(source, f'bases[{index}].x {sign} 4', f'bases[{index}].x {sign} 2')
    source = replace(source, ' - 3 * d)', ' - d)', 2)
    source = replace(source, 'float(3 * d)', 'float(d)', 2)
    neighbors = replace(neighbors,
        '// Experimental full XY3 support has nine columns: 27 physical-subpixel addresses.',
        '// Uniform XY1 support has five columns: 15 physical-subpixel addresses.')
    neighbors = replace(neighbors, 'min(last - base, 26)', 'min(last - base, 14)')
    neighbors = replace(neighbors, 'return abs(dy) <= 4;', 'return abs(dy) <= 2;')
    neighbors = replace(neighbors, 'int2(ssatGatherRadius + 3u, ssatGatherRadius + 3u)',
                         'int2(ssatGatherRadius + 1u, ssatGatherRadius + 1u)')
    neighbors = replace(neighbors,
        'max(0, targetY - 4); y <= min(int(lf.params.frameDim.y) - 1, targetY + 4)',
        'max(0, targetY - 2); y <= min(int(lf.params.frameDim.y) - 1, targetY + 2)')
    neighbors = replace(neighbors, 'queries.bases[i].x - 4', 'queries.bases[i].x - 2', 2)
    neighbors = replace(neighbors, 'queries.bases[previous].x - 4', 'queries.bases[previous].x - 2')
    neighbors = replace(neighbors, 'abs(y - queries.bases[previous].y) > 4',
                         'abs(y - queries.bases[previous].y) > 2')
    neighbors = replace(neighbors, 'previousBase + 26', 'previousBase + 14')
    oracle = replace(oracle, 'int2(4, 4)', 'int2(2, 2)', 2)
    return source, neighbors, oracle


def compare(a, b):
    result = dict(frameChangePercent=100*(a['frameMs']/b['frameMs']-1), metrics={})
    assert [v['seed'] for v in a['perSeed']] == [v['seed'] for v in b['perSeed']]
    for key in METRICS:
        deltas = [x[key]-y[key] for x,y in zip(a['perSeed'],b['perSeed'])]
        result['metrics'][key] = dict(**summarize(deltas),
            changePercent=100*(a['metrics'][key]['mean']/b['metrics'][key]['mean']-1),
            improvedSeeds=sum(v < 0 for v in deltas),
            timeErrorChangePercent=100*(a['timeMeanSquaredError'][key]/b['timeMeanSquaredError'][key]-1))
    return result


def save(out, data):
    for row in data['records'].values():
        if not row['runs'] or len(row['perSeed']) < 2:
            continue
        row['frameMs'] = st.median(t['median'] for t in row['runs'])
        row['metrics'] = {k:summarize([v[k] for v in row['perSeed']]) for k in METRICS}
        row['timeMeanSquaredError'] = {k:row['frameMs']*st.mean(v[k]**2 for v in row['perSeed']) for k in METRICS}
    write_json(out/'results.json', data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    args = parser.parse_args()
    out, runtime = args.output, args.runtime
    idle_gpu()
    assert not out.exists() and not runtime.exists()
    out.mkdir(parents=True)
    prior_manifest = read_json(BASE/'manifest.json')
    shared = {p:sha(Path(p)) for p in prior_manifest['sharedHashes']}
    manifest = dict(status='running', startedUtc=datetime.now(timezone.utc).isoformat(),
        runtime=str(runtime), sourceRuntime=str(BASE/'runtime'), sharedHashes=shared,
        reference=prior_manifest['reference'], referenceSHA256=prior_manifest['referenceSha256'],
        spatialOffsets=[-1,0,1], angularOffsets=list(range(-3,4)), queryCount=63,
        angularCutoffs=[2,6], gatherRadius=1, rounds=3, neighbors=6, initialTrees=1,
        dimensions=[1440,2560], qualitySeeds=SEEDS, timingProcessesPerTest=3,
        freshTimingProcessesPerWideControl=1, warmupFrames=24, measuredFrames=16,
        controlCampaigns=PRIOR)
    write_json(out/'manifest.json', manifest)
    # Place the shared experimental runtime on C: to conserve D: capture space.
    shutil.copytree(BASE/'runtime', runtime,
        ignore=shutil.ignore_patterns('*.pdb','*.lib','*.exp','*.log','__pycache__','.shadercache'))
    assert sha(runtime/'plugins/PathTracer.dll') == prior_manifest['experimentalPluginSha256']
    for name in ['calibration.json','metric-schema.json']:
        shutil.copy2(BASE/name, out/name)
    for name in [Path(__file__).name,'benchmark_ssat_uniform.py','experiment_ssat_coverage.py','gris_1_tree_equal_time.py']:
        shutil.copy2(ROOT/'tests/light_field'/name, out/name)
    worker = out/'render.py'
    shutil.copy2(UNIFORM_TWO/'render.py', worker)
    wide_source = uniform_shader((BASE/'LFSSAT-full_x3_y3.slang').read_text())
    wide_neighbors = (BASE/'LFNeighbors-full_x3_y3.slang').read_text()
    oracle_source = (UNIFORM_TWO/'Oracle-uniform.slang').read_text()
    variants = {}
    for cutoff in (2,6):
        source, neighbors, oracle = narrow_shaders(cutoff_shader(wide_source,cutoff), wide_neighbors, oracle_source)
        label = f'xy1-cutoff{cutoff}'
        variants[label] = (source,neighbors,oracle)
        variants[f'xy3-cutoff{cutoff}'] = (cutoff_shader(wide_source,cutoff),wide_neighbors,oracle_source)
    for label, sources in variants.items():
        for name, text in zip(('LFSSAT','LFNeighbors','Oracle'),sources):
            (out/f'{name}-{label}.slang').write_text(text,encoding='utf-8')
    def deploy(label):
        idle_gpu()
        assert all(sha(Path(p)) == value for p,value in shared.items())
        s,n,t = variants[label]
        (runtime/'shaders/ReSTIRPathTracing/LFSSAT.slang').write_text(s)
        (runtime/'shaders/ReSTIRPathTracing/LFNeighbors.slang').write_text(n)
        (runtime/'shaders/Tests/Rendering/LFSSATOptimizedTests.cs.slang').write_text(t)
    data = dict(status='running', records={}, oracles=[], controls={})
    try:
        for cutoff in (2,6):
            label = f'xy1-cutoff{cutoff}'
            deploy(label)
            print('ORACLE',label,flush=True)
            with (out/f'oracle-{label}.log').open('w') as log:
                p = subprocess.run([str(runtime/'FalcorTest.exe'),'--device-type','d3d12',
                    '--test-case','LightFieldSSATPruned'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600)
            assert p.returncode == 0 and '[  PASSED  ] 1 test.' in (out/f'oracle-{label}.log').read_text(errors='replace')
            data['oracles'].append(label)
            print('ORACLE PASS',label,flush=True)
        assert sha(Path(manifest['reference'])) == manifest['referenceSHA256']
        scorer = PrimaryScorer(read_rgb(Path(manifest['reference'])),read_json(out/'metric-schema.json'))
        cfg = read_json(BASE/'full_x3_y3/settings.json')
        cfg['baseConfiguration']['options']['lightFieldOptions']['calibrationProfile'] = str(out/'calibration.json')
        cfg.update(qualityProfile=True,unprofiledTiming=True,timingWarmup=24,timingFrames=16)
        expected_camera = read_json(BASE/'full_x3_y3/configuration.json')['camera']
        # Alternate test order between timing batches, with matched wide controls.
        schedule = [('xy3-cutoff2',0),('xy1-cutoff2',0),('xy1-cutoff6',0),('xy3-cutoff6',0),
                    ('xy1-cutoff6',1),('xy1-cutoff2',1),('xy1-cutoff2',2),('xy1-cutoff6',2)]
        for label,repeat in schedule:
            deploy(label)
            cutoff = int(label[-1])
            control = label.startswith('xy3')
            settings = copy.deepcopy(cfg)
            settings['seeds'] = list(SEEDS[:2] if control else SEEDS) if repeat == 0 else []
            settings['lightFieldOverrides']['neighborDiagnosticSamples'] = 8192 if settings['seeds'] else 0
            folder = out/f'{label}-run{repeat+1}'
            print('START',folder.name,flush=True)
            timing = invoke(runtime,folder,worker,settings)
            config = read_json(folder/'configuration.json')
            assert config['camera'] == expected_camera and config['dimensions'] == [1440,2560]
            properties = read_json(folder/'effective-properties.json')['lightFieldOptions']
            assert properties['rounds'] == 3 and properties['spatialNeighbors'] + properties['angularNeighbors'] == 6
            assert not properties['repurposing'] and properties['ssatSampler'] == 'PrunedRace'
            row = data['records'].setdefault(label,dict(offsets=3 if control else 1,cutoff=cutoff,runs=[],perSeed=[]))
            if repeat == 0:
                samples = read_json(folder/'samples.json')
                assert [s['seed'] for s in samples] == settings['seeds']
                for i,sample in enumerate(samples):
                    image = folder/f'sample-{i:02d}.PathTracer.color.0.exr'
                    rgb = read_rgb(image)
                    assert np.isfinite(rgb).all()
                    stats = sample['statistics']
                    assert stats['freshPaths'] == stats['targets'] == 11059200 and stats['reuseCandidateSlots'] == 6
                    ids = np.fromfile(folder/f'seed-{i:02d}.u32',dtype='<u4')
                    if control:
                        prior = PRIOR[cutoff]/'uniform-1'
                        assert np.array_equal(rgb,read_rgb(prior/image.name))
                        assert (folder/f'seed-{i:02d}.u32').read_bytes() == (prior/f'seed-{i:02d}.u32').read_bytes()
                    else:
                        m = sample['metadata']
                        ids = ids.reshape(m['rounds'],m['sampleCount'],m['slots'])
                        assert np.all((ids == 0xffffffff) | (ids < 11059200))
                        sorted_ids = np.sort(ids,axis=-1)
                        assert not np.any((sorted_ids[...,1:] == sorted_ids[...,:-1]) & (sorted_ids[...,1:] != 0xffffffff))
                        assert not np.array_equal(ids[0],ids[1])
                        row['perSeed'].append(dict(seed=sample['seed'],sha256=sha(image),**scorer(rgb)))
                if control:
                    data['controls'][label] = 'two seeded images and selected IDs bitwise equal'
                    row['perSeed'] = read_json(PRIOR[cutoff]/'results.json')['perSeed']
            events = read_json(folder/'timings.json')['static']['profiler']['events']
            row['runs'].append(dict(folder=folder.name,**timing,
                gpuMs={k:st.mean(v['records']) for k,v in events.items() if k.endswith('/gpu_time')}))
            save(out,data)
            print('COMPLETE',folder.name,timing['median'],flush=True)
        data['comparisons'] = {f'xy1-vs-xy3-cutoff{u}':compare(data['records'][f'xy1-cutoff{u}'],data['records'][f'xy3-cutoff{u}']) for u in (2,6)}
        data['comparisons']['xy1-cutoff6-vs-cutoff2'] = compare(data['records']['xy1-cutoff6'],data['records']['xy1-cutoff2'])
        data['status'] = 'complete'
        lines = ['# Uniform PrunedRace: X/Y offsets {-1,0,1}', '',
            'Native Cornell 1440x2560; one initial RIS tree; three rounds; six selected neighbours per round. Uniform weight 1 per distinct eligible candidate. X/Y offsets {-1,0,1} and seven angular offsets {-3,...,3}: 63 queries, radius-one gathers covering five columns and five rows per angular family. Angular cutoffs +/-2 and +/-6 include the existing 1/32-subpixel inverse guard. Repurposing, temporal reuse and compatibility are OFF.', '',
            'Eight paired seeds and the same frozen 4096-spp reference. Each narrow-layout setting has three fresh timing processes (median of process medians); each wider-layout control has one fresh timing process and reuses eight saved quality seeds after two images/selected-ID captures reproduce bitwise. All timing processes use 24 warmup and 16 measured synchronized frames with profiling and diagnostics off. GPU stage timings are captured separately.', '',
            '| X/Y offsets | Angular cutoff | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for label in ['xy3-cutoff2','xy1-cutoff2','xy3-cutoff6','xy1-cutoff6']:
            r = data['records'][label]; m,e = r['metrics'],r['timeMeanSquaredError']; offset = r['offsets']
            lines.append(f"| -{offset},0,+{offset} | ±{r['cutoff']} | {r['frameMs']:.3f} | {m['rmse_subpixel']['mean']:.6f} | {m['relrmse_subpixel']['mean']:.6f} | {100*m['mape_subpixel']['mean']:.4f} | {e['rmse_subpixel']:.5f} | {e['relrmse_subpixel']:.5f} | {e['mape_subpixel']:.5f} |")
        lines += ['', 'Time-error products use milliseconds and MAPE ratios; these are efficiency proxies, not equal-time renders. MAPE products are heuristic. Results are exploratory and specific to this scene/camera. Both exhaustive GPU selector/membership/bound checks passed; both wide-layout controls passed bitwise continuity checks. Source hashes, per-seed errors, paired standard errors, actual settings, captures and raw timings are retained. The copied runtime resides on C: to conserve D: space.']
        (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    except BaseException as error:
        data.update(status='failed',failure=repr(error))
        raise
    finally:
        data['sharedSourcesUnchanged'] = all(sha(Path(p)) == value for p,value in shared.items())
        save(out,data)
        manifest.update(status=data['status'],finishedUtc=datetime.now(timezone.utc).isoformat(),
            sharedSourcesUnchanged=data['sharedSourcesUnchanged'],pluginSHA256=sha(runtime/'plugins/PathTracer.dll'),
            artifactsSHA256={p.name:sha(p) for p in out.iterdir() if p.suffix in ('.py','.slang')})
        write_json(out/'manifest.json',manifest)
    print('BENCHMARK COMPLETE',out,flush=True)


if __name__ == '__main__':
    main()

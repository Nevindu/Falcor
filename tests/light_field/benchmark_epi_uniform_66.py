"""Uniform EPI: maximum 48 versus 66 addresses, native Cornell, frozen runtime."""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st

import numpy as np
from experiment_ssat_coverage import invoke, idle_gpu
from gris_1_tree_equal_time import ROOT, SEEDS, METRICS, read_json, write_json, sha, provenance, PrimaryScorer, read_rgb
from benchmark_ssat_uniform import summarize
from benchmark_ssat_uniform_xy1 import compare
from run_epi_sigma_ablation import diagnostics

BASE = Path('D:/Falcor9-Benchmarks/epi_sigma_ablation/20261011-sweep')


def save(out, data):
    for row in data['records'].values():
        if not row['runs'] or len(row['perSeed']) != len(SEEDS):
            continue
        row['frameMs'] = st.median(r['median'] for r in row['runs'])
        row['metrics'] = {k:summarize([s[k] for s in row['perSeed']]) for k in METRICS}
        row['timeMeanSquaredError'] = {k:row['frameMs']*st.mean(s[k]**2 for s in row['perSeed']) for k in METRICS}
    write_json(out/'results.json',data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--runtime',type=Path,required=True)
    args = parser.parse_args()
    out,runtime = args.output,args.runtime
    idle_gpu()
    assert not out.exists() and not runtime.exists()
    out.mkdir(parents=True)
    shared = provenance()
    plan = read_json(BASE/'plan.json')
    reference = Path(plan['quality']['reference'])
    assert sha(reference) == plan['quality']['referenceSHA256']
    variants = {'48-address':dict(epiSourceViewBudget=8,angularRadius=4),
                '66-address':dict(epiSourceViewBudget=11,angularRadius=5)}
    manifest = dict(status='running',startedUtc=datetime.now(timezone.utc).isoformat(),
        baseline=str(BASE),runtime=str(runtime),reference=str(reference),
        referenceSHA256=sha(reference),sharedProvenance=shared,variants=variants,
        rowRadius=1,rows=3,bracketEndpoints=2,scoreMode='Uniform',epiDistanceCutoff=0,
        seeds=SEEDS,rounds=3,neighbors=6,initialTrees=1,dimensions=[1440,2560],
        timingProcessesPerConfiguration=3,warmupFrames=24,measuredFrames=16,
        extraValidation='Two native 66-address seeds: arithmetic versus indexed lookup',
        rendererVariant='Frozen production singleton heap; no occupied-period skipping')
    write_json(out/'manifest.json',manifest)
    shutil.copytree(BASE/'runtime',runtime,
        ignore=shutil.ignore_patterns('*.pdb','*.lib','*.exp','*.log','__pycache__','.shadercache'))
    for name in ['render.py','calibration.json']:
        shutil.copy2(BASE/name,out/name)
    shutil.copy2(Path(plan['quality']['metricSchema']),out/'metric-schema.json')
    for name in [Path(__file__).name,'experiment_ssat_coverage.py','gris_1_tree_equal_time.py',
                 'benchmark_ssat_uniform.py','benchmark_ssat_uniform_xy1.py','run_epi_sigma_ablation.py',
                 'compare_neighbor_selections.py','investigate_epi_cost.py']:
        shutil.copy2(ROOT/'tests/light_field'/name,out/name)
    frozen_files = [runtime/'Mogwai.exe',runtime/'plugins/PathTracer.dll']
    frozen_files += list((runtime/'shaders/ReSTIRPathTracing').glob('*.slang'))
    manifest['runtimeHashes'] = {str(p.relative_to(runtime)):sha(p) for p in frozen_files}
    write_json(out/'manifest.json',manifest)
    cfg = read_json(BASE/'uniform-run1/settings.json')
    cfg['baseConfiguration']['options']['lightFieldOptions']['calibrationProfile'] = str(out/'calibration.json')
    scorer = PrimaryScorer(read_rgb(reference),read_json(out/'metric-schema.json'))
    expected_camera = read_json(BASE/'uniform-run1/configuration.json')['camera']
    data = dict(status='running',records={},validations={})
    schedule = [('48-address',0),('66-address',0),('indexed-check',0),
                ('66-address',1),('48-address',1),('48-address',2),('66-address',2)]
    try:
        for name,repeat in schedule:
            idle_gpu()
            assert provenance() == shared
            check = name == 'indexed-check'
            variant = '66-address' if check else name
            folder = out/(name if check else f'{name}-run{repeat+1}')
            settings = copy.deepcopy(cfg)
            settings.update(seeds=list(SEEDS[:2] if check else SEEDS) if repeat == 0 else [],
                            qualityProfile=not check,unprofiledTiming=True,timingWarmup=24,timingFrames=16)
            settings['lightFieldOverrides'].update(variants[variant],epiRowRadius=1,epiScoreMode='Uniform',
                epiLookup='Indexed' if check else 'Arithmetic',epiDistanceCutoff=0.,epiNeighbors=6,
                neighborDiagnosticSamples=8192 if settings['seeds'] else 0)
            print('START',folder.name,flush=True)
            timing = invoke(runtime,folder,out/'render.py',settings)
            config = read_json(folder/'configuration.json')
            assert config['dimensions'] == [1440,2560] and config['camera'] == expected_camera
            effective = read_json(folder/'effective-properties.json')['lightFieldOptions']
            assert effective['rounds'] == 3 and effective['epiNeighbors'] == 6
            assert not effective['repurposing'] and effective['epiSharedCandidates'] and effective['epiGuidance'] == 'PrimaryHit'
            captured = []
            if settings['seeds']:
                samples = read_json(folder/'samples.json')
                assert [s['seed'] for s in samples] == settings['seeds']
                for i,sample in enumerate(samples):
                    stats = sample['statistics']
                    assert stats['freshPaths'] == stats['targets'] == stats['groups'] == 11059200
                    assert stats['reuseCandidateSlots'] == 6
                    assert (stats['epiRowIndexBytes'] > 0) == check
                    image = folder/f'sample-{i:02d}.PathTracer.color.0.exr'
                    rgb = read_rgb(image)
                    assert np.isfinite(rgb).all()
                    m = sample['metadata']
                    ids = np.fromfile(folder/f'seed-{i:02d}.u32',dtype='<u4').reshape(m['rounds'],m['sampleCount'],m['slots'])
                    valid = ids != 0xffffffff
                    target = np.arange(m['sampleCount'])*m['sampleStride']
                    assert np.all((ids < 11059200) | ~valid)
                    assert not np.any((ids == target[None,:,None]) & valid)
                    sorted_ids = np.sort(ids,axis=-1)
                    assert not np.any((sorted_ids[...,1:] == sorted_ids[...,:-1]) & (sorted_ids[...,1:] != 0xffffffff))
                    assert not np.array_equal(ids[0],ids[1])
                    guide = folder/f'seed-{i:02d}.u32.epi-guide.f32'
                    assert guide.read_bytes() == (BASE/'uniform-run1'/guide.name).read_bytes()
                    if name == '48-address' or check:
                        control = BASE/'uniform-run1' if name == '48-address' else out/'66-address-run1'
                        assert np.array_equal(rgb,read_rgb(control/image.name)), 'HDR oracle mismatch'
                        assert (folder/f'seed-{i:02d}.u32').read_bytes() == (control/f'seed-{i:02d}.u32').read_bytes(), 'Selected-ID oracle mismatch'
                    captured.append(dict(seed=sample['seed'],sha256=sha(image),**scorer(rgb)))
            if check:
                data['validations']['66AddressArithmeticVsIndexed'] = dict(seeds=list(SEEDS[:2]),hdrBitwiseEqual=True,selectedIDsBitwiseEqual=True)
            else:
                row = data['records'].setdefault(name,dict(**variants[name],maximumAddresses=48 if name=='48-address' else 66,runs=[],perSeed=[]))
                if captured:
                    row['perSeed'] = captured
                    row['selection'] = diagnostics(folder,out/'48-address-run1',read_json(out/'calibration.json')['optics'])
                    # The inherited metric compares against the filtered primary
                    # ray's bin, not the physical target center's owning bin.
                    for s in row['selection']:
                        s['samePrimaryGuideViewBinFraction'] = s.pop('sameViewFraction')
                    if name == '48-address': data['validations']['48AddressControl'] = 'All eight HDR images and selected IDs match saved uniform baseline bitwise'
                events = read_json(folder/'timings.json')['static']['profiler']['events']
                row['runs'].append(dict(folder=folder.name,**timing,
                    gpuMs={k:st.mean(v['records']) for k,v in events.items() if k.endswith('/gpu_time')}))
            save(out,data)
            print('COMPLETE',folder.name,timing['median'],flush=True)
        data['comparison66Vs48'] = compare(data['records']['66-address'],data['records']['48-address'])
        data['status'] = 'complete'
        lines = ['# Uniform EPI: maximum 48 versus 66 candidate addresses', '',
            'Native Cornell 1440x2560, one RIS tree, three reuse rounds, six selected neighbours per round. Primary-hit guidance, shared candidate geometry, arithmetic lookup, production singleton heap, uniform weights and no residual cutoff. Repurposing and temporal reuse OFF.', '',
            'Baseline: 8 view bins, angular radius 4, 3 rows, 2 bracket endpoints = at most 48 addresses. Test: 11 view bins, angular radius 5, 3 rows, 2 endpoints = at most 66 addresses. Counts are upper limits before boundaries, coincident endpoints and self exclusion. This changes angular coverage, not just an abstract pool-size cap. The 11-bin stencil is symmetric away from boundaries; the original 8-bin budget has a one-sided outer-bin preference.', '',
            'Eight paired raw HDR seeds against the same frozen 4096-spp reference. Frame time is the median of three fresh-process medians, each with 24 warmup and 16 synchronized measured frames. Diagnostics and profiling are disabled during frame timing; GPU profiling is separate. Uniform baseline images/selected IDs match the earlier campaign bitwise across all eight seeds. Two native test seeds match indexed lookup bitwise, including all sampled rounds.', '',
            '| Maximum addresses | Frame ms | RMSE | relRMSE | MAPE % | t mean(RMSE²) | t mean(relRMSE²) | t mean(MAPE²) | Distinct IDs / 3 rounds |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in data['records'].values():
            m,e=row['metrics'],row['timeMeanSquaredError']
            lines.append(f"| {row['maximumAddresses']} | {row['frameMs']:.3f} | {m['rmse_subpixel']['mean']:.6f} | {m['relrmse_subpixel']['mean']:.6f} | {100*m['mape_subpixel']['mean']:.4f} | {e['rmse_subpixel']:.5f} | {e['relrmse_subpixel']:.5f} | {e['mape_subpixel']:.5f} | {st.mean(s['distinctAcrossRounds'] for s in row['selection']):.3f} |")
        lines += ['', 'Time-error products use milliseconds and MAPE ratios. These are efficiency proxies, not measured equal-time renders; MAPE products are heuristic. All results are specific to this scene/camera. Distinct source IDs do not measure independent path ancestry. Relative metrics use reference + 0.008456253378533818; finite reference uncertainty is shared and not subtracted.', '',
            'Runtime is on C: to conserve D: capture space. Settings, raw images, selected IDs/guides, timing samples, paired error differences and hashes are retained. Shared renderer files are checked for changes before every process.']
        (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    except BaseException as error:
        data.update(status='failed',failure=repr(error))
        raise
    finally:
        data['sharedProvenanceUnchanged'] = provenance() == shared
        data['runtimeUnchanged'] = all(sha(runtime/p)==digest for p,digest in manifest['runtimeHashes'].items())
        save(out,data)
        manifest.update(status=data['status'],finishedUtc=datetime.now(timezone.utc).isoformat(),
            sharedProvenanceUnchanged=data['sharedProvenanceUnchanged'],runtimeUnchanged=data['runtimeUnchanged'],
            scriptsSHA256={p.name:sha(p) for p in out.glob('*.py')})
        write_json(out/'manifest.json',manifest)
    print('BENCHMARK COMPLETE',out,flush=True)


if __name__ == '__main__':
    main()

"""Native single-frame SSAT/Indexed Weighted error comparison against the saved 4096-spp PT."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / 'build/windows-ninja-msvc/bin/Release'
BASE = ROOT / 'build/lf-selection-quality/20260928T000256Z'
out = ROOT / 'build/lf-ssat-indexed-quality' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out.mkdir(parents=True, exist_ok=False)
print('ERROR_BENCHMARK_DIRECTORY', out, flush=True)
settings = json.loads((BASE / 'settings.json').read_text())
assert settings['referenceSPP'] == 4096 and len(settings['seeds']) == 8
script = ROOT / 'tests/light_field/render_selection_quality.py'
(out / 'runner.py').write_bytes(Path(__file__).read_bytes())
(out / 'render.py').write_bytes(script.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def provenance():
    hashes = {}
    for folder, prefix in (('Source/Modules/ReSTIRPathTracing', 'ReSTIRPathTracing'),
                           ('Source/RenderPasses/PathTracer', 'RenderPasses/PathTracer')):
        for source in (ROOT / folder).glob('*.slang'):
            assert source.read_bytes() == (DEPLOY / 'shaders' / prefix / source.name).read_bytes(), source
            hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ('Rendering/Materials/IsotropicGGX.slang', 'Rendering/Materials/BSDFs/SpecularMicrofacet.slang',
                 'Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang'):
        source = ROOT / 'Source/Falcor' / name
        assert source.read_bytes() == (DEPLOY / 'shaders' / name).read_bytes(), source
        hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ('Mogwai.exe', 'Falcor.dll', 'plugins/PathTracer.dll'):
        hashes[name] = sha(DEPLOY / name)
    return hashes

def read(path):
    with OpenEXR.File(str(path)) as file:
        image = next(iter(file.channels().values())).pixels[..., :3].copy()
    assert image.shape == (2560, 1440, 3) and np.isfinite(image).all() and np.all(image >= 0) and np.any(image > 0), path
    return image

hashes = provenance()
old_hashes = json.loads((BASE / 'provenance.json').read_text())
changed = [name for name, digest in old_hashes.items() if name.endswith('.slang') and hashes[name] != digest]
assert all(Path(name).name in ('LFNeighbors.slang', 'LFReuse.cs.slang') for name in changed), changed
(out / 'provenance.json').write_text(json.dumps(hashes, indent=2))
calibration = Path(settings['baseConfiguration']['options']['lightFieldOptions']['calibrationProfile'])
assert calibration.read_bytes() == (BASE / 'calibration.json').read_bytes()
(out / 'calibration.json').write_bytes(calibration.read_bytes())
(out / 'git-state.txt').write_text(subprocess.check_output(['git', 'status', '--short', '--untracked-files=all'], cwd=ROOT, text=True))

sys.dont_write_bytecode = True
scorer_dir = ROOT.parent / 'Reservoir-Splatting/tools/area_restir_lf'
sys.path.insert(0, str(scorer_dir))
from fast_primary_metrics import PrimaryScorer

reference_path = next((BASE / 'PT').glob('pt-4096spp.*.exr'))
scorer = PrimaryScorer(read(reference_path))
old_metrics = json.loads((BASE / 'metrics-reservoir-splatting-v2.json').read_text())
assert scorer.metadata == old_metrics['protocol']
for name, digest in old_metrics['scorerSHA256'].items():
    assert sha(scorer_dir / name) == digest
reference_config = json.loads((BASE / 'PT/configuration.json').read_text())
manifest = dict(reference=str(reference_path), referenceSHA256=sha(reference_path), referenceSPP=4096,
    candidateFreshSPP=1, seeds=settings['seeds'], protocol=scorer.metadata,
    scorerSHA256=old_metrics['scorerSHA256'], referenceNoiseEstimate=old_metrics['referenceNoiseEstimate'],
    changedExistingShadersSinceReference=changed,
    notes='Raw single-frame physical-subpixel scores; no temporal reuse or accumulation. Eight independent seeds per configuration.')
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
keys = ('mape_subpixel', 'rmse_subpixel', 'relrmse_subpixel')
rows = []
for builder in ('SSAT', 'Indexed'):
    for rounds in (1, 3):
        name = f'{builder}-Weighted-{rounds}round'
        directory = out / name
        directory.mkdir()
        case = copy.deepcopy(settings)
        case.update(mode='Weighted', rounds=rounds, qualityProfile=False)
        case['baseConfiguration']['options']['lightFieldOptions'].update(
            jointPoolBuilder=builder, measureReuseSuccess=False,
            ssatGatherRadius=1, ssatSpatialSigma=3., ssatAngularSigma=.5)
        settings_file = directory / 'settings.json'
        settings_file.write_text(json.dumps(case, indent=2))
        env = {k: v for k, v in os.environ.items() if not k.startswith('LF_')}
        env.update(LF_QUALITY_OUTPUT=str(directory), LF_QUALITY_SETTINGS=str(settings_file))
        print('START', name, flush=True)
        start = time.perf_counter()
        with (directory / 'process.log').open('w') as log:
            p = subprocess.run([str(DEPLOY / 'Mogwai.exe'), '--headless', '--device-type', 'd3d12',
                '--script', str(out / 'render.py')], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        (directory / 'process-result.json').write_text(json.dumps(dict(exitCode=p.returncode,
            processReaped=True, seconds=time.perf_counter()-start), indent=2))
        assert p.returncode == 0, directory / 'process.log'
        completion = json.loads((directory / 'completion.json').read_text())
        assert completion['complete'] and completion['realizations'] == 8
        config = json.loads((directory / 'configuration.json').read_text())
        assert config['camera'] == reference_config['camera']
        expected = json.loads((BASE / f'Weighted-{rounds}round/configuration.json').read_text())
        actual_options = copy.deepcopy(config['options'])
        actual_lf = actual_options['lightFieldOptions']
        assert actual_lf.pop('jointPoolBuilder') == builder
        for key in ('ssatGatherRadius', 'ssatSpatialSigma', 'ssatAngularSigma', 'measureReuseSuccess'):
            actual_lf.pop(key)
        expected_options = copy.deepcopy(expected['options'])
        expected_options['lightFieldOptions'].pop('jointPoolBuilder')
        assert actual_options == expected_options, 'Unmatched measurement/transport options'
        samples = json.loads((directory / 'samples.json').read_text())
        assert [x['seed'] for x in samples] == settings['seeds']
        for sample in samples:
            stat = sample['statistics']
            assert stat['freshPaths'] == stat['targets'] == 11059200
            assert stat['anchorShifts'] == stat['temporalDomains'] == 0
        values = []
        identical_to_analytic = True
        for index, seed in enumerate(settings['seeds']):
            path = next(directory.glob(f'sample-{index:02d}.*.exr'))
            image = read(path)
            values.append(dict(seed=seed, capture=path.name, sha256=sha(path), **scorer(image)))
            if builder == 'Indexed':
                old_image = read(next((BASE / f'Weighted-{rounds}round').glob(f'sample-{index:02d}.*.exr')))
                identical_to_analytic &= np.array_equal(image, old_image)
        summary = {key: dict(mean=float(np.mean([v[key] for v in values])),
            standardError=float(np.std([v[key] for v in values], ddof=1)/np.sqrt(len(values)))) for key in keys}
        rows.append(dict(builder=builder, selection='Weighted', rounds=rounds, metrics=summary, perSeed=values,
            matchesHistoricalAnalyticRGB=identical_to_analytic if builder == 'Indexed' else None))
        (out / 'metrics.json').write_text(json.dumps(dict(manifest=manifest, results=rows), indent=2))
        print('COMPLETE', name, json.dumps(summary), flush=True)

assert provenance() == hashes
paired = {}
for rounds in (1, 3):
    a = next(row for row in rows if row['builder']=='SSAT' and row['rounds']==rounds)
    b = next(row for row in rows if row['builder']=='Indexed' and row['rounds']==rounds)
    paired[rounds] = {}
    for key in keys:
        delta = np.array([x[key]-y[key] for x,y in zip(a['perSeed'], b['perSeed'])])
        paired[rounds][key] = dict(ssatMinusIndexed=float(delta.mean()), pairedStandardError=float(delta.std(ddof=1)/np.sqrt(len(delta))))
(out / 'paired.json').write_text(json.dumps(paired, indent=2))
lines = ['# SSAT + Weighted versus Indexed + Weighted: error benchmark', '',
    'Native 1440×2560 Cornell, D3D12, Gaussian LF filter, repurposing OFF, temporal OFF, '
    'Reconnection, three bounce limits, six neighbors per round, Direct scheduling. '
    'Same static camera, calibration and eight seeds as the earlier Analytic + Weighted comparison.', '',
    'Each score is computed on one raw unaccumulated 1-fresh-spp frame against the saved '
    '4,096-spp conventional LF PT reference. Reported values average eight individual frame scores; '
    'the images are not averaged before scoring. MAPE and relRMSE are dimensionless ratios, not percentages. '
    'All RGB components are independent physical-subpixel targets.', '',
    '| Method | Rounds | MAPE | RMSE | relRMSE |', '| --- | ---: | ---: | ---: | ---: |']
for row in rows:
    lines.append(f"| {row['builder']} + Weighted | {row['rounds']} | " + ' | '.join(f"{row['metrics'][k]['mean']:.6f}" for k in keys) + ' |')
lines += ['', '## Standard errors across the eight frame scores', '',
    '| Method | Rounds | MAPE SE | RMSE SE | relRMSE SE |', '| --- | ---: | ---: | ---: | ---: |']
for row in rows:
    lines.append(f"| {row['builder']} | {row['rounds']} | " + ' | '.join(f"{row['metrics'][k]['standardError']:.6f}" for k in keys) + ' |')
lines += ['', '## Protocol and checks', '',
    'The original read-only Reservoir-Splatting PrimaryScorer implements interlaced-physical-subpixel-v2. '
    'For raw estimate I and reference R, epsilon=max(0.01*mean(R),1e-20)=0.008456253378533818:', '',
    '- MAPE = mean(abs(I-R)/(R+epsilon)).', '- RMSE = sqrt(mean((I-R)^2)).',
    '- relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2)).', '',
    'No tone mapping, luminance mixing, resizing, target masking or temporal accumulation is used. '
    'The reference finite-sample noise estimate remains RMSE 0.0100705 and relRMSE 0.0214741; '
    'it is not subtracted from the measured errors. Frame-score standard errors do not include '
    'uncertainty from the shared reference.', '',
    'SSAT uses 63 continuous queries, 3×3 physical-pixel gathers, sigmaX=3 and sigmaU=0.5. '
    'Indexed uses the previous 8-pixel / 4-view EPI support. Both select six distinct weighted '
    'neighbors but intentionally have different distributions.', '',
    'All 32 captures are current native renders and are finite, nonnegative and nonblank. '
    'Camera and measurement/transport settings match the existing reference. Calibration and '
    'scorer hashes match the baseline. Existing shaders changed since the reference are limited '
    'to LFNeighbors.slang and LFReuse.cs.slang; camera/PT transport shaders match. '
    'Deployed/source shader hashes match and the deployment remained unchanged throughout. '
    'All processes completed and were reaped. No timing run, broad test suite or PT reference rerender was performed.', '',
    'Indexed one/three-round RGB captures match the earlier Analytic captures bit-for-bit: ' +
        str(all(r['matchesHistoricalAnalyticRGB'] for r in rows if r['builder']=='Indexed')) + '.', '',
    'Per-seed scores, standard errors and hashes: metrics.json. Paired SSAT-minus-Indexed '
    'differences and their standard errors: paired.json. Reference/scorer provenance: manifest.json. '
    'Each case retains eight EXRs, configuration, counters and process logs.', '']
(out / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
print('ERROR_BENCHMARK_COMPLETE', out, flush=True)

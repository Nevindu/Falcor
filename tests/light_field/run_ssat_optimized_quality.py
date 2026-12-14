"""Eight native single-frame seeds: PrunedRace versus Envelope, saved 4096-spp PT."""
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
OLD = ROOT / 'build/lf-ssat-indexed-quality/20260928T152721Z'
out = ROOT / 'build/lf-ssat-optimized-quality' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out.mkdir(parents=True, exist_ok=False)
print('ERROR_BENCHMARK_DIRECTORY', out, flush=True)
old_manifest = json.loads((OLD/'manifest.json').read_text())
script = ROOT/'tests/light_field/render_selection_quality.py'
(out/'render.py').write_bytes(script.read_bytes())
(out/'runner.py').write_bytes(Path(__file__).read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def provenance():
    hashes = {}
    for folder, prefix in [('Source/Modules/ReSTIRPathTracing', 'ReSTIRPathTracing'),
                           ('Source/RenderPasses/PathTracer', 'RenderPasses/PathTracer')]:
        for source in (ROOT/folder).glob('*.slang'):
            assert source.read_bytes() == (DEPLOY/'shaders'/prefix/source.name).read_bytes(), source
            hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ['Rendering/Materials/IsotropicGGX.slang', 'Rendering/Materials/BSDFs/SpecularMicrofacet.slang',
                 'Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang']:
        source = ROOT/'Source/Falcor'/name
        assert source.read_bytes() == (DEPLOY/'shaders'/name).read_bytes(), source
        hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ['Mogwai.exe', 'Falcor.dll', 'plugins/PathTracer.dll']:
        hashes[name] = sha(DEPLOY/name)
    return hashes

def read(path):
    with OpenEXR.File(str(path)) as image:
        rgb = next(iter(image.channels().values())).pixels[..., :3].copy()
    assert rgb.shape == (2560,1440,3) and np.isfinite(rgb).all() and np.all(rgb >= 0) and np.any(rgb > 0), path
    return rgb

hashes = provenance()
previous = json.loads((OLD/'provenance.json').read_text())
changed = [name for name,digest in previous.items() if name.endswith('.slang') and hashes[name] != digest]
assert all(Path(name).name in ('LFNeighbors.slang','LFReuse.cs.slang','LFSSAT.slang') for name in changed), changed
(out/'provenance.json').write_text(json.dumps(hashes,indent=2))
(out/'git-state.txt').write_text(subprocess.check_output(['git','status','--short','--untracked-files=all'], cwd=ROOT, text=True))
sys.dont_write_bytecode = True
scorer_dir = ROOT.parent/'Reservoir-Splatting/tools/area_restir_lf'
sys.path.insert(0, str(scorer_dir))
from fast_primary_metrics import PrimaryScorer
reference_path = Path(old_manifest['reference'])
assert sha(reference_path) == old_manifest['referenceSHA256']
for name,digest in old_manifest['scorerSHA256'].items(): assert sha(scorer_dir/name) == digest
scorer = PrimaryScorer(read(reference_path))
assert scorer.metadata == old_manifest['protocol']
reference_config = json.loads((reference_path.parent/'configuration.json').read_text())
manifest = dict(old_manifest, changedExistingShadersSincePreviousSSAT=changed,
    notes='Current raw native captures; eight single-frame seeds per sampler/round count. Repurposing OFF, temporal OFF. Mean of individual frame metrics, not metrics of an averaged image. Original PT reference reused without rerendering.')
(out/'manifest.json').write_text(json.dumps(manifest, indent=2))
keys = ('mape_subpixel','rmse_subpixel','relrmse_subpixel')
rows = []
for sampler in ('PrunedRace','Envelope'):
    for rounds in (1,3):
        name = f'{sampler}-{rounds}round'
        directory = out/name; directory.mkdir()
        historical = OLD/f'SSAT-Weighted-{rounds}round'
        case = json.loads((historical/'settings.json').read_text())
        assert case['referenceSPP'] == 4096 and case['seeds'] == old_manifest['seeds']
        case.update(mode='Weighted', rounds=rounds, qualityProfile=False)
        lf = case['baseConfiguration']['options']['lightFieldOptions']
        lf.update(ssatSampler=sampler, measureReuseSuccess=False)
        calibration = Path(lf['calibrationProfile'])
        assert calibration.read_bytes() == (OLD/'calibration.json').read_bytes()
        settings_file = directory/'settings.json'; settings_file.write_text(json.dumps(case,indent=2))
        env = {k:v for k,v in os.environ.items() if not k.startswith('LF_')}
        env.update(LF_QUALITY_OUTPUT=str(directory), LF_QUALITY_SETTINGS=str(settings_file))
        print('START', name, flush=True)
        start = time.perf_counter()
        with (directory/'process.log').open('w') as log:
            process = subprocess.run([str(DEPLOY/'Mogwai.exe'),'--headless','--device-type','d3d12',
                '--script',str(out/'render.py')], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        (directory/'process-result.json').write_text(json.dumps(dict(exitCode=process.returncode,
            processReaped=True, seconds=time.perf_counter()-start),indent=2))
        assert process.returncode == 0, directory/'process.log'
        complete = json.loads((directory/'completion.json').read_text())
        assert complete['complete'] and complete['realizations'] == 8
        config = json.loads((directory/'configuration.json').read_text())
        assert config['camera'] == reference_config['camera']
        actual_options = copy.deepcopy(config['options'])
        assert actual_options['lightFieldOptions'].pop('ssatSampler') == sampler
        expected_config = json.loads((historical/'configuration.json').read_text())
        assert actual_options == expected_config['options'], 'Unmatched measurement/transport settings'
        samples = json.loads((directory/'samples.json').read_text())
        assert [s['seed'] for s in samples] == case['seeds']
        for s in samples:
            st = s['statistics']
            assert st['freshPaths'] == st['targets'] == 11059200
            assert st['anchorShifts'] == st['temporalDomains'] == 0
            assert st['ssatSampler'] == sampler and st['neighborIndexBytes'] == 0
        values = []; identical = True
        for index,seed in enumerate(case['seeds']):
            path = next(directory.glob(f'sample-{index:02d}.*.exr'))
            rgb = read(path)
            values.append(dict(seed=seed,capture=path.name,sha256=sha(path),**scorer(rgb)))
            if sampler == 'PrunedRace':
                baseline = read(next(historical.glob(f'sample-{index:02d}.*.exr')))
                identical &= bool(np.array_equal(rgb,baseline))
        if sampler == 'PrunedRace': assert identical, 'Pruning changed a historical seeded image'
        summary = {k:dict(mean=float(np.mean([v[k] for v in values])),
            standardError=float(np.std([v[k] for v in values],ddof=1)/np.sqrt(len(values)))) for k in keys}
        rows.append(dict(sampler=sampler, rounds=rounds, metrics=summary, perSeed=values,
            matchesOriginalRaceRGB=identical if sampler == 'PrunedRace' else None))
        (out/'metrics.json').write_text(json.dumps(dict(manifest=manifest,results=rows),indent=2))
        print('COMPLETE', name, json.dumps(summary), flush=True)
assert provenance() == hashes
paired = {}
for rounds in (1,3):
    a = next(r for r in rows if r['sampler']=='PrunedRace' and r['rounds']==rounds)
    b = next(r for r in rows if r['sampler']=='Envelope' and r['rounds']==rounds)
    paired[rounds] = {}
    for k in keys:
        delta = np.array([y[k]-x[k] for x,y in zip(a['perSeed'],b['perSeed'])])
        paired[rounds][k] = dict(envelopeMinusPruned=float(delta.mean()),
            pairedStandardError=float(delta.std(ddof=1)/np.sqrt(len(delta))),
            relativeChangePercent=100*(b['metrics'][k]['mean']/a['metrics'][k]['mean']-1))
(out/'paired.json').write_text(json.dumps(paired,indent=2))
lines = ['# PrunedRace versus Envelope: native Cornell error comparison', '',
    '1440x2560 interlaced Go, D3D12, Gaussian LF, repurposing OFF, temporal reuse OFF, '
    'Reconnection, three-bounce limits, six weighted neighbors per round, Direct scheduling. '
    'Same static camera, calibration and eight seeds as the previous SSAT comparison.', '',
    'Each metric is computed on one raw 1-fresh-spp frame against the existing 4,096-spp PT '
    'reference, then averaged across eight independent seeds. Images are not averaged before '
    'scoring. MAPE and relRMSE are ratios, not percentages. Lower is better.', '',
    '| Sampler | Rounds | MAPE | RMSE | relRMSE |', '|---|---:|---:|---:|---:|']
for row in rows:
    lines.append(f"| {row['sampler']} | {row['rounds']} | " + ' | '.join(f"{row['metrics'][k]['mean']:.6f}" for k in keys) + ' |')
lines += ['', '## Standard errors across frame scores', '',
    '| Sampler | Rounds | MAPE SE | RMSE SE | relRMSE SE |', '|---|---:|---:|---:|---:|']
for row in rows:
    lines.append(f"| {row['sampler']} | {row['rounds']} | " + ' | '.join(f"{row['metrics'][k]['standardError']:.6f}" for k in keys) + ' |')
lines += ['', '## Paired Envelope minus PrunedRace', '',
    '| Rounds | Metric | Difference | Paired SE | Relative change |', '|---:|---|---:|---:|---:|']
for rounds,data in paired.items():
    for k,v in data.items():
        lines.append(f"| {rounds} | {k} | {v['envelopeMinusPruned']:+.6f} | {v['pairedStandardError']:.6f} | {v['relativeChangePercent']:+.3f}% |")
lines += ['', '## Protocol and limits', '',
    'The original read-only Reservoir-Splatting PrimaryScorer uses interlaced-physical-subpixel-v2. '
    'All RGB components are independent physical subpixel targets. No tone mapping, '
    'luminance mixing, resizing, masking or temporal accumulation is applied.', '',
    '- epsilon = max(0.01 * mean(reference), 1e-20) = 0.008456253378533818.',
    '- MAPE = mean(abs(I-R)/(R+epsilon)).', '- RMSE = sqrt(mean((I-R)^2)).',
    '- relRMSE = sqrt(mean(((I-R)/(R+epsilon))^2)).', '',
    'The saved reference noise estimate is RMSE 0.01007046 and relRMSE 0.02147405. '
    'It is not subtracted. Frame-score and paired standard errors do not include uncertainty '
    'from the shared finite reference. This small experiment does not establish whole-renderer unbiasedness.', '',
    'All 16 PrunedRace images are bitwise identical to the earlier original Race captures. '
    'Envelope changes RNG and finite-precision sampling while targeting the same ideal '
    'weighted-without-replacement law; its images need not match seed by seed.', '',
    'All 32 fresh captures passed native shape, finite, nonnegative and nonblank checks. '
    'Camera/transport/measurement settings, calibration and scorer hashes match. '
    'Deployed sources stayed unchanged and matched the checkout throughout; only selector '
    'shaders differ from the previous SSAT run. Processes completed and were reaped. '
    'No timing campaign or reference rerender was performed.', '',
    'metrics.json retains per-seed values, image hashes and standard errors; paired.json '
    'retains paired differences; manifest.json and provenance.json identify the reference '
    'and deployed source. Each sampler directory contains eight raw EXRs and process logs.', '']
(out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
print('ERROR_BENCHMARK_COMPLETE',out,flush=True)

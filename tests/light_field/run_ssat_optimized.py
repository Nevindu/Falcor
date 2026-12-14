"""Focused native Go SSAT sampler comparison. No PT reference regeneration."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / 'build/windows-ninja-msvc/bin/Release'
base = json.loads((ROOT / 'build/lf-disk-comparison/20260928T004424Z/Weighted-1round/configuration.json').read_text())
out = ROOT / 'build/lf-ssat-optimized' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out.mkdir(parents=True)
print('OUTPUT', out, flush=True)
script = ROOT / 'tests/light_field/render_selection_quality.py'
(out / 'render.py').write_bytes(script.read_bytes())
(out / 'runner.py').write_bytes(Path(__file__).read_bytes())
hashes = {}
for source in (ROOT / 'Source/Modules/ReSTIRPathTracing').glob('*.slang'):
    deployed = DEPLOY / 'shaders/ReSTIRPathTracing' / source.name
    assert source.read_bytes() == deployed.read_bytes(), source
    hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
for path in [DEPLOY/'Mogwai.exe', DEPLOY/'plugins/PathTracer.dll']:
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
(out/'provenance.json').write_text(json.dumps(hashes, indent=2))
rows = []
reference_images = {}
samplers = os.environ.get('SSAT_BENCH_SAMPLERS', 'Race,PrunedRace,Envelope').split(',')
phases = os.environ.get('SSAT_BENCH_PHASES', 'static').split(',')
assert phases and all(phase in ('static', 'moving') for phase in phases), phases
assert len(set(phases)) == len(phases), phases
for sampler in samplers:
    for rounds in map(int, os.environ.get('SSAT_BENCH_ROUNDS', '1,3').split(',')):
        name = f'{sampler}-{rounds}round'
        directory = out / name
        directory.mkdir()
        options = copy.deepcopy(base['options'])
        options['lightFieldOptions'].update(jointPoolBuilder='SSAT', ssatSampler=sampler,
            rounds=rounds, jointNeighborSelection='Weighted', repurposing=False,
            measureReuseSuccess=sampler == 'Envelope', ssatGatherRadius=1,
            ssatSpatialSigma=3., ssatAngularSigma=.5)
        if sampler == 'Envelope':
            options['lightFieldOptions']['ssatEnvelopeFixedProposal'] = os.environ.get('SSAT_ENVELOPE_FIXED', '0') == '1'
        settings = dict(baseConfiguration=dict(options=options, dimensions=[1440,2560],
            scene='test_scenes/cornell_box.pyscene'), mode='Weighted', rounds=rounds,
            seeds=[100000], qualityProfile=True, timingPhases=phases, referenceSPP=0,
            captureTimingPhases=['moving'] if 'moving' in phases else [])
        settings['envelopePhaseProfile'] = sampler == 'Envelope' and rounds == 1 and os.environ.get('SSAT_ENVELOPE_PHASE_PROFILE', '0') == '1'
        file = directory/'settings.json'; file.write_text(json.dumps(settings, indent=2))
        env = {k:v for k,v in os.environ.items() if not k.startswith('LF_')}
        env.update(LF_QUALITY_OUTPUT=str(directory), LF_QUALITY_SETTINGS=str(file))
        print('START', name, flush=True)
        with (directory/'process.log').open('w') as log:
            p = subprocess.run([str(DEPLOY/'Mogwai.exe'), '--headless', '--device-type', 'd3d12',
                '--script', str(out/'render.py')], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        assert p.returncode == 0, directory/'process.log'
        assert json.loads((directory/'completion.json').read_text())['complete']
        image = next(directory.glob('sample-00.*.exr'))
        with OpenEXR.File(str(image)) as exr:
            rgb = next(iter(exr.channels().values())).pixels[..., :3].copy()
        assert rgb.shape == (2560,1440,3) and np.isfinite(rgb).all() and np.any(rgb>0)
        equality = None
        if sampler == 'Race': reference_images[rounds] = rgb
        elif sampler == 'PrunedRace' and rounds in reference_images:
            equality = bool(np.array_equal(rgb, reference_images[rounds]))
            assert equality, 'Pruning changed raw HDR'
        timings = json.loads((directory/'timings.json').read_text())
        stats = json.loads((directory/'samples.json').read_text())[0]['statistics']
        if sampler == 'Envelope': assert stats['ssatEnvelopeBoundViolations'] == 0, stats
        for phase in phases:
            times = timings[phase]
            if phase == 'moving':
                with OpenEXR.File(str(next(directory.glob('timing-moving.*.exr')))) as exr:
                    moving_rgb = next(iter(exr.channels().values())).pixels[..., :3]
                    assert moving_rgb.shape == (2560,1440,3) and np.isfinite(moving_rgb).all() and np.any(moving_rgb > 0)
                assert times['cameraStart'] != times['cameraEnd'], 'Camera did not move'
                assert times['statistics']['jointCacheBuildsThisFrame'] > 0, 'Motion did not refresh guidance'
            row = dict(sampler=sampler, rounds=rounds, phase=phase, wallMs=float(np.mean(times['wallSamplesMs'])),
                wallSamplesMs=times['wallSamplesMs'], bitwiseEqualToRace=equality,
                events={k:float(np.mean(v['records'])) for k,v in times['profiler']['events'].items() if k.endswith('/gpu_time')},
                statistics=stats, timingStatistics=times['statistics'], processReaped=True, finiteNonblank=True,
                cameraStep=times['cameraStep'])
            rows.append(row); (out/'report.json').write_text(json.dumps(rows,indent=2))
            print('COMPLETE', sampler, rounds, phase, row['wallMs'], flush=True)
print('DONE', out, flush=True)

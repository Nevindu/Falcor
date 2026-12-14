"""Quick native Cornell SSAT/Indexed + Weighted timings, reusing the prior protocol."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / 'build/windows-ninja-msvc/bin/Release'
BASELINE = ROOT / 'build/lf-disk-comparison/20260928T004424Z'
base = json.loads((BASELINE / 'Weighted-1round/configuration.json').read_text())
out = ROOT / 'build/lf-ssat-indexed-benchmark' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out.mkdir(parents=True, exist_ok=False)
print('BENCHMARK_DIRECTORY', out, flush=True)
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
            deployed = DEPLOY / 'shaders' / prefix / source.name
            assert source.read_bytes() == deployed.read_bytes(), source
            hashes[str(source.relative_to(ROOT))] = sha(source)
        for pattern in ('*.cpp', '*.h'):
            for source in (ROOT / folder).glob(pattern):
                hashes[str(source.relative_to(ROOT))] = sha(source)
    for name in ('Rendering/Materials/IsotropicGGX.slang', 'Rendering/Materials/BSDFs/SpecularMicrofacet.slang',
                 'Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang'):
        source, deployed = ROOT / 'Source/Falcor' / name, DEPLOY / 'shaders' / name
        assert source.read_bytes() == deployed.read_bytes(), source
        hashes[str(source.relative_to(ROOT))] = sha(source)
    for file in (DEPLOY / 'Mogwai.exe', DEPLOY / 'Falcor.dll', DEPLOY / 'plugins/PathTracer.dll'):
        hashes[str(file.relative_to(ROOT))] = sha(file)
    profile = Path(base['options']['lightFieldOptions']['calibrationProfile'])
    hashes[str(profile)] = sha(profile)
    hashes[str(script.relative_to(ROOT))] = sha(script)
    return hashes

hashes = provenance()
(out / 'provenance.json').write_text(json.dumps(hashes, indent=2))
(out / 'git-state.txt').write_text(subprocess.check_output(['git', 'status', '--short', '--untracked-files=all'], cwd=ROOT, text=True))
gpu = ['nvidia-smi', '--query-gpu=name,driver_version,temperature.gpu,clocks.current.graphics,clocks.current.memory,power.draw,utilization.gpu,memory.used', '--format=csv']
(out / 'gpu-before.csv').write_bytes(subprocess.check_output(gpu))

rows = []
for builder in ('SSAT', 'Indexed'):
    for rounds in (1, 3):
        name = f'{builder}-Weighted-{rounds}round'
        directory = out / name
        directory.mkdir()
        options = copy.deepcopy(base['options'])
        options['lightFieldOptions'].update(jointPoolBuilder=builder, rounds=rounds,
            jointNeighborSelection='Weighted', repurposing=False, measureReuseSuccess=False,
            ssatGatherRadius=1, ssatSpatialSigma=3.0, ssatAngularSigma=0.5)
        settings = dict(baseConfiguration=dict(options=options, dimensions=base['dimensions'],
            scene='test_scenes/cornell_box.pyscene'), mode='Weighted', rounds=rounds,
            seeds=[100000], qualityProfile=True, referenceSPP=0)
        settings_file = directory / 'settings.json'
        settings_file.write_text(json.dumps(settings, indent=2))
        env = {k: v for k, v in os.environ.items() if not k.startswith('LF_')}
        env.update(LF_QUALITY_OUTPUT=str(directory), LF_QUALITY_SETTINGS=str(settings_file))
        print('START', name, flush=True)
        started = time.perf_counter()
        with (directory / 'process.log').open('w') as log:
            p = subprocess.run([str(DEPLOY / 'Mogwai.exe'), '--headless', '--device-type', 'd3d12',
                                '--script', str(out / 'render.py')], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT, timeout=600)
        (directory / 'process-result.json').write_text(json.dumps(dict(exitCode=p.returncode,
            processReaped=True, totalSeconds=time.perf_counter()-started), indent=2))
        assert p.returncode == 0, directory / 'process.log'
        assert json.loads((directory / 'completion.json').read_text())['complete']
        config = json.loads((directory / 'configuration.json').read_text())
        assert config['camera'] == base['camera']
        raw_path = next(directory.glob('sample-00.*.exr'))
        with OpenEXR.File(str(raw_path)) as image:
            rgb = next(iter(image.channels().values())).pixels[..., :3]
            assert rgb.shape == (2560, 1440, 3) and np.isfinite(rgb).all() and np.any(rgb > 0) and np.all(rgb >= 0)
            hdr = dict(file=raw_path.name, sha256=sha(raw_path), finite=True, nonblank=True,
                       min=float(rgb.min()), max=float(rgb.max()))
        timings = {}
        for phase, values in json.loads((directory / 'timings.json').read_text()).items():
            samples = values['wallSamplesMs']
            assert len(samples) == values['profiler']['frame_count'] == 3
            counters = values['statistics']
            assert counters['freshPaths'] == counters['targets'] == 1440 * 2560 * 3
            assert counters['anchorShifts'] == counters['temporalDomains'] == 0
            assert counters['reuseForwardShifts'] > 0 and counters['reuseCandidateSlots'] == 6
            if builder == 'SSAT': assert counters['neighborIndexBytes'] == 0
            else: assert counters['neighborIndexBytes'] > 0
            timings[phase] = dict(wallMeanMs=float(np.mean(samples)), wallSamplesMs=samples,
                gpuEvents={k: float(np.mean(v['records'])) for k, v in values['profiler']['events'].items() if k.endswith('/gpu_time')},
                statistics=counters)
        row = dict(builder=builder, rounds=rounds, device=json.loads((directory / 'device.json').read_text()),
                   timing=timings, rawHDR=hdr, processReaped=True)
        rows.append(row)
        (out / 'report.json').write_text(json.dumps(rows, indent=2))
        print('COMPLETE', name, json.dumps({phase: v['wallMeanMs'] for phase, v in timings.items()}), flush=True)

(out / 'gpu-after.csv').write_bytes(subprocess.check_output(gpu))
assert provenance() == hashes
baseline = []
for rounds in (1, 3):
    file = BASELINE / f'Weighted-{rounds}round/timings.json'
    data = json.loads(file.read_text())
    baseline.append(dict(builder='Analytic', historical=True, rounds=rounds, file=str(file), sha256=sha(file),
        timing={phase: dict(wallMeanMs=float(np.mean(v['wallSamplesMs'])), wallSamplesMs=v['wallSamplesMs'],
            gpuEvents={k: float(np.mean(e['records'])) for k, e in v['profiler']['events'].items() if k.endswith('/gpu_time')})
            for phase, v in data.items()}))
(out / 'historical-analytic.json').write_text(json.dumps(baseline, indent=2))
print('SSAT_INDEXED_BENCHMARK_COMPLETE', out, flush=True)

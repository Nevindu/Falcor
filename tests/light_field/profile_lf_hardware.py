"""Reproduce GPU Trace captures of the accepted four-tree uniform EPI baseline.

Hardware captures diagnose bottlenecks; only the separate baseline command is
used for ordinary timings. No renderer source or algorithm settings are changed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/lf-hardware-profile/20261014'
BASE = ROOT / 'build/epi-stratified/20261014/campaign-v2'
RUNTIME = BASE / 'runtime'
NGFX = Path.home() / '.cache/ngfx261/ProgramFiles64Folder/NVIDIA Corporation/Nsight Graphics 2026.1.0/host/windows-desktop-nomad-x64/ngfx.exe'
WORKER = ROOT / 'tests/light_field/profile_lf_hardware_worker.py'


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((BASE / 'profile/uniform-r3-0/settings.json').read_text())
    cfg['validationCapture'] = True
    for mode in ('baseline', 'triage', 'shaders', 'validate-worker'):
        dst = OUT / mode
        dst.mkdir(exist_ok=True)
        case = json.loads(json.dumps(cfg))
        case['phase'] = 'profile' if mode == 'baseline' else 'hardware'
        case['hardwareLoopSeconds'] = 2 if mode == 'validate-worker' else 150
        write(dst / 'settings.json', case)
    paths = [RUNTIME / 'Mogwai.exe', WORKER, Path(__file__), BASE / 'worker.py']
    paths += sorted(RUNTIME.rglob('*.dll'))
    paths += sorted(RUNTIME.rglob('*.slang'))
    write(OUT / 'manifest.json', {
        'runtime': str(RUNTIME), 'ngfx': str(NGFX),
        'baselineWorker': str(BASE / 'worker.py'),
        'files': [{'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in paths if p.is_file()],
        'configuration': 'Native Cornell; uniform EPI; 4 trees; 3 rounds; 6 neighbours; Point; Hybrid; full LF sampling; primary emission separate; DI reused; no temporal reuse.',
        'capturePolicy': 'Falcor timestamp profiler OFF in hardware captures; stage debug markers ON. Clocks unaltered. Headless time trigger, no Present dependency. Shader sampling separate from detailed counters.',
    })


def run(mode, attempt):
    prepare()
    dst = OUT / (mode if attempt == 1 else f'{mode}-{attempt}')
    if (dst / 'launch.json').exists():
        raise RuntimeError(f'Refusing to overwrite existing run: {dst}')
    dst.mkdir(exist_ok=True)
    (dst / 'capture').mkdir(exist_ok=True)
    if attempt != 1:
        (dst / 'settings.json').write_bytes((OUT / mode / 'settings.json').read_bytes())
    env = os.environ.copy()
    env.update(LF_EQUAL_TIME_OUTPUT=str(dst), LF_EQUAL_TIME_SETTINGS=str(dst / 'settings.json'),
               FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1',
               LF_HW_BASE_WORKER=str(BASE / 'worker.py'))
    overrides = {k: env[k] for k in ('LF_EQUAL_TIME_OUTPUT', 'LF_EQUAL_TIME_SETTINGS',
                                   'FALCOR_DEVMODE', 'PYTHONDONTWRITEBYTECODE', 'LF_HW_BASE_WORKER')}
    worker = BASE / 'worker.py' if mode == 'baseline' else WORKER
    app_args = ['--headless', '--device-type', 'd3d12', '--script', str(worker)]
    if mode in ('shaders', 'validate-worker'):
        # Falcor emits standard debug information; optimization is not disabled.
        app_args.append('--debug-shaders')
    if mode in ('baseline', 'validate-worker'):
        cmd = [str(RUNTIME / 'Mogwai.exe'), *app_args]
    else:
        cmd = [str(NGFX), '--activity', 'GPU Trace Profiler', '--platform', 'Windows',
               '--exe', str(RUNTIME / 'Mogwai.exe'), '--dir', str(RUNTIME),
               '--env', ';'.join(f'{k}={v}' for k, v in overrides.items()) + ';',
               '--args', subprocess.list2cmdline(app_args), '--output-dir', str(dst / 'capture'),
               '--start-after-ms', '120000', '--max-duration-ms', '300',
               '--allocated-timestamps', '1000000',
               '--allocated-event-buffer-memory-kb', '100000',
               '--allocated-hes-buffer-memory-kb', '10000',
               '--pm-bandwidth-limit', '1000',
               '--architecture', 'Blackwell GB20x', '--metric-set-name', 'Top-Level Triage',
               '--set-gpu-clocks', 'unaltered', '--collect-screenshot', '0',
               '--auto-export', '--verbose']
        if mode == 'shaders':
            cmd.extend(['--real-time-shader-profiler', '--pc-samples-per-pm-interval-per-sm', '65536'])
    write(dst / 'launch.json', {'command': cmd, 'cwd': str(RUNTIME),
                              'environmentOverrides': overrides})
    with (dst / 'stdout.log').open('w', encoding='utf-8') as log:
        p = subprocess.Popen(cmd, cwd=RUNTIME, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(dst / 'process.json', {'pid': p.pid})
        try:
            code = p.wait(timeout=420)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait(timeout=30)
            raise
    write(dst / 'exit.json', {'code': code})
    print(json.dumps({'mode': mode, 'exitCode': code, 'output': str(dst)}), flush=True)
    return code


def analyze():
    import statistics
    import numpy as np
    import diagnose_lf_joint_gap as d
    baseline = OUT / 'baseline'
    wall = json.loads((baseline / 'wall-times.json').read_text())
    profile = json.loads((baseline / 'profile.json').read_text())
    assert profile['frame_count'] == 32
    archived = BASE / 'quality/uniform-r3-0'
    old = json.loads((archived / 'samples.json').read_text())[0]
    assert old['seed'] == 100000
    previous = d.rgb(archived / old['image'])
    parity = {}
    for folder in sorted(OUT.iterdir()):
        if not folder.is_dir() or not (folder / 'validation.json').exists():
            continue
        validation = json.loads((folder / 'validation.json').read_text())
        actual = d.rgb(folder / validation['image'])
        parity[folder.name] = bool(np.array_equal(previous.view('u1'), actual.view('u1')))
        assert parity[folder.name], f'Image changed for {folder.name}'
    result = dict(
        frameMedianMs=statistics.median(wall['beforeMs'] + wall['afterMs']),
        beforeMedianMs=statistics.median(wall['beforeMs']),
        afterMedianMs=statistics.median(wall['afterMs']),
        gpuMs={k: statistics.mean(v['records']) for k, v in profile['events'].items() if k.endswith('/gpu_time')},
        decodedImageBitwiseParity=parity, validationSeed=100000,
        note='One fresh ordinary timing process. GPU stages use separate Falcor timestamp measurements. These are not hardware stall/occupancy counters. No matched PT or new quality campaign.')
    write(OUT / 'baseline-analysis.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'baseline', 'triage', 'shaders', 'validate-worker', 'analyze'))
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'analyze':
        analyze()
    else:
        sys.exit(run(args.mode, args.attempt))

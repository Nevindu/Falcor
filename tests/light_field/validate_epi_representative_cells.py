"""Private D: build and compute-only tests for representative-cell EPIDirect. Never renders."""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'build/windows-ninja-msvc'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def build(run):
    obj = run / 'private-build'; obj.mkdir(exist_ok=True)
    scratch = run / 'scratch'; scratch.mkdir(exist_ok=True)
    runtime = run / 'runtime'
    if not runtime.exists():
        print('Copying private runtime to D:', flush=True)
        shutil.copytree(BUILD / 'bin/Release', runtime,
            ignore=shutil.ignore_patterns('*.pdb', '*.ilk', '*.log', '.shadercache', '__pycache__'))
    # All translation units whose ABI depends on Options or ReSTIRPathTracing.
    files = list((ROOT / 'Source/Modules/ReSTIRPathTracing').glob('*.cpp'))
    files += [ROOT / 'Source/RenderPasses/PathTracer/PathTracer.cpp']
    files += [p for p in (ROOT / 'Source/Tools/FalcorTest/Tests/Rendering').glob('*.cpp')
              if re.search(r'#include.*(LightField|ReSTIRPathTracing).*h', p.read_text())]
    ninja = ROOT / 'tools/.packman/ninja/ninja.exe'
    commands = subprocess.check_output([str(ninja), '-f', 'build-Release.ninja', '-t', 'commands',
        'FalcorTest', 'PathTracer'], cwd=BUILD, text=True).splitlines()
    setup = '"C:/Program Files/Microsoft Visual Studio/18/Community/Common7/Tools/VsDevCmd.bat"'
    dump = subprocess.check_output('cmd.exe /d /s /c "call ' + setup +
        ' -arch=x64 -host_arch=x86 >nul && set"', text=True)
    env = {k.upper(): v for k, v in os.environ.items()}
    for line in dump.splitlines():
        if '=' in line:
            k, v = line.split('=', 1); env[k.upper()] = v
    env.update(TEMP=str(scratch), TMP=str(scratch))
    replacements = {}; compile_commands = []
    for p in files:
        matches = [c for c in commands if ' /Fo' in c and c.endswith('"' + str(p) + '"')]
        if not matches: continue  # A source not registered in this build cannot enter the linked binary.
        assert len(matches) == 1, p
        cmd = matches[0]; old = re.search(r'/Fo(\S+)', cmd)[1]
        new = obj / (p.name + '.obj'); replacements[old] = str(new)
        cmd = re.sub(r'/Fo\S+', lambda _: '/Fo"' + str(new) + '"', cmd)
        cmd = re.sub(r'/Fd\S+', lambda _: '/Fd"' + str(new) + '.pdb"', cmd).replace('/showIncludes', '')
        compile_commands.append(dict(source=str(p), command=cmd, output=str(new)))
    assert any(Path(c['source']).name == 'LFEPINominalTests.cpp' for c in compile_commands)
    write(obj / 'compile-commands.json', compile_commands)
    def compile_one(c):
        with (obj / (Path(c['source']).name + '.log')).open('w') as log:
            result = subprocess.run(c['command'], cwd=BUILD, env=env, stdout=log,
                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        print('COMPILED', Path(c['source']).name, result.returncode, flush=True)
        if result.returncode: raise RuntimeError(str(log.name))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(compile_one, compile_commands))
    impl = (BUILD / 'CMakeFiles/impl-Release.ninja').read_text()
    def block(target):
        start = impl.index('build ' + target); return impl[start:impl.index('\n\n', start)]
    def objects(b):
        return b.splitlines()[0].split(': ', 1)[1].split(' ', 1)[1].split(' |')[0].split()
    tool = Path('C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.51.36231/bin/Hostx86/x64')
    module = 'Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib'
    library = obj / 'ReSTIRPathTracing.lib'
    archive = objects(block(module))
    inputs = {str(BUILD / p): sha(BUILD / p) for p in archive if p not in replacements}
    with (obj / 'archive.log').open('w') as log:
        subprocess.run([str(tool / 'lib.exe'), '/nologo', '/machine:x64', '/out:' + str(library),
            *[replacements.get(p, p) for p in archive]], cwd=BUILD, env=env, stdout=log,
            stderr=subprocess.STDOUT, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    for target in ('bin\\Release\\plugins\\PathTracer.dll', 'bin\\Release\\FalcorTest.exe'):
        b = block(target); names = objects(b)
        libraries = re.search(r'^  LINK_LIBRARIES = (.*)$', b, re.M)[1]
        flags = re.search(r'^  LINK_FLAGS = (.*)$', b, re.M)[1]
        tokens = re.findall(r'"[^"]*"|\S+', libraries)
        for p in names + [t.strip('"') for t in tokens]:
            if p not in replacements and p != module and (BUILD / p).is_file(): inputs[str(BUILD / p)] = sha(BUILD / p)
        tokens = ['"' + str(library) + '"' if t == module else t for t in tokens]
        out = runtime / target.removeprefix('bin\\Release\\')
        response = obj / (out.name + '.rsp')
        response.write_text('/nologo /MANIFEST:EMBED ' + flags + '\n' +
            ' '.join(['"' + replacements.get(p, p) + '"' for p in names] + tokens) +
            '\n/out:"' + str(out) + '" /pdb:"' + str(obj / (out.stem + '.pdb')) +
            '" /implib:"' + str(obj / (out.stem + '.lib')) + '"' + (' /dll' if out.suffix == '.dll' else ''), encoding='utf-8')
        with (obj / (out.name + '.link.log')).open('w') as log:
            subprocess.run([str(tool / 'link.exe'), '@' + str(response)], cwd=BUILD, env=env,
                stdout=log, stderr=subprocess.STDOUT, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        print('LINKED', out.name, flush=True)
    write(obj / 'unchanged-input-hashes.json', inputs)
    # Install current shader sources into this runtime only (devmode is disabled).
    for src, dst in [(ROOT / 'Source/Modules/ReSTIRPathTracing', runtime / 'shaders/ReSTIRPathTracing'),
                     (ROOT / 'Source/Tools/FalcorTest/Tests/Rendering', runtime / 'shaders/Tests/Rendering')]:
        for p in src.iterdir():
            if p.suffix in ('.slang', '.slangh'): shutil.copy2(p, dst / p.name)
    sources = list((ROOT / 'Source/Modules/ReSTIRPathTracing').glob('*')) + files + [Path(__file__),
        ROOT / 'docs/light_field/EPIDIRECT_REPRESENTATIVE_CELLS.md']
    hashes = {}
    for p in set(sources):
        if not p.is_file(): continue
        dest = run / 'sources-after' / p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest); hashes[str(p.relative_to(ROOT))] = sha(p)
    for p in (ROOT / 'Source/Tools/FalcorTest/Tests/Rendering').glob('LF*.slang'):
        dest = run / 'sources-after' / p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest); hashes[str(p.relative_to(ROOT))] = sha(p)
    write(run / 'manifest.json', dict(sourceHashes=hashes,
        binaries={str(p.relative_to(runtime)): sha(p) for p in
            (runtime / 'Falcor.dll', runtime / 'FalcorTest.exe', runtime / 'plugins/PathTracer.dll')}, rendering=False))


def test(run):
    cal = json.loads((ROOT / 'data/light_field/looking_glass_go.json').read_text())
    for rev in (0, 1):
        cal['optics']['reverseViews'] = bool(rev); write(run / f'calibration-{rev}.json', cal)
    # Baseline nominal-selector regression, independent of representative tests.
    rows = []
    for i in range(512):
        target = (i * 104729) % (4320 * 2560)
        rows.append(struct.pack('<4f4I4f', target % 4320, target // 4320, 0,
            (0, .25, -.25, 1, -1, 16, -16)[i % 7], target, 12345 + i, i % 3, i % 9,
            4, 1, (0, .0001, 8)[i % 3], 0))
    (run / 'cases.bin').write_bytes(struct.pack('<I', len(rows)) + b''.join(rows))
    env = dict(os.environ, FALCOR_DEVMODE='0', LF_NOMINAL_OUT=str(run), TEMP=str(run / 'scratch'), TMP=str(run / 'scratch'))
    for name in ('LF_NOMINAL_TILES', 'LF_NOMINAL_MASK_TILE', 'LF_NOMINAL_STREAMED', 'LF_NOMINAL_FAST'):
        env.pop(name, None)
    tests = ['LightFieldEPIRepresentativeOptions', 'LightFieldEPINominalOptions',
             'LightFieldEPIRepresentativeCells', 'LightFieldEPIRepresentativeProductionCompile', 'LightFieldEPINominalValidate']
    passed = []
    for name in tests:
        print('RUN', name, flush=True)
        args = [str(run / 'runtime/FalcorTest.exe'), '--test-case', name]
        if not name.endswith('Options'): args += ['--device-type', 'd3d12']
        result = subprocess.run(args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=3600, creationflags=subprocess.CREATE_NO_WINDOW)
        (run / (name + '.log')).write_text(result.stdout, encoding='utf-8')
        if result.returncode or '[  PASSED  ] 1 test.' not in result.stdout or '(Error)' in result.stdout:
            print(result.stdout[-12000:], flush=True); raise RuntimeError(name)
        passed.append(name); print('PASS', name, flush=True)
    write(run / 'completion.json', dict(passed=passed, rendering=False,
        scope='CPU options, literal cell representative/prefix oracle, GPU exhaustive physical-address eligibility, determinism, production shader compilation, baseline nominal regression',
        representativeCases=16384, frequencyDraws=8192, timingsMeasured=False, imagesCompared=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path); parser.add_argument('--test-only', action='store_true')
    args = parser.parse_args(); run = args.run.resolve()
    if run.drive.upper() != 'D:' or not run.is_dir(): raise ValueError('Use an allocated existing D: run')
    write(run / 'protocol.json', dict(mode='Representative-cell EPIDirect', rendererAuthorized=False,
        calibration='Looking Glass Go, 66 views, both view orders', cellSizes=[0, 7, 1, 32],
        support='Exact existing nominal EPI band over the coarse representative population',
        comparison='Literal physical-address gather; old nominal regression', timing=False))
    if not args.test_only: build(run)
    test(run)

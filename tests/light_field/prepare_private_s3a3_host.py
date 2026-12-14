"""Build a private PathTracer DLL on D:, enabling only nominal rank-tile S3 prefixes."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1]).resolve()
assert out.drive.lower() == 'd:' and (out / 'benchmark-registration.json').exists()
build = root / 'build/windows-ninja-msvc'
private = out / 'private-build'
private.mkdir(exist_ok=False)

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(p, obj):
    p.write_text(json.dumps(obj, indent=2), encoding='utf-8')

ninja = Path('C:/Users/nevi/WORKSP~1/LIGHTF~1/Falcor/tools/PACKMA~1/ninja/ninja.exe')
commands = subprocess.check_output([str(ninja), '-f', 'build-Release.ninja', '-t', 'commands', 'PathTracer'], cwd=build, text=True).splitlines()
paths = ['Source/Modules/ReSTIRPathTracing/' + n for n in ('LightField.cpp', 'LightFieldGrouping.cpp', 'ReSTIRPathTracing.cpp', 'ReSTIRPathTracingLF.cpp')]
paths += ['Source/RenderPasses/PathTracer/PathTracer.cpp']
compile_commands = []
objects = []
source_hashes = {}
for rel in paths:
    source = root / rel
    dest = private / 'source' / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    original = source.read_text(encoding='utf-8')
    text = original
    if source.name == 'LightField.cpp':
        old = 'options.epiDirectSpatialRounds <= options.rounds && options.epiNeighbors == 6 && options.spatialNeighbors == 6 &&'
        new = '''options.epiDirectSpatialRounds <= options.rounds &&
            ((options.epiNeighbors == 6 && options.spatialNeighbors == 6) ||
             (options.epiNeighbors == 3 && options.spatialNeighbors == 3 &&
              options.jointPoolBuilder == "EPIDirect" && options.epiDirectNominal && options.epiDirectNominalRankTiles)) &&'''
        assert text.count(old) == 1
        text = text.replace(old, new).replace('six slots and Direct reuse; prefix must fit rounds', 'six slots (or private nominal rank-tile three slots) and Direct reuse; prefix must fit rounds')
    dest.write_text(text, encoding='utf-8')
    source_hashes[rel] = dict(originalSHA256=sha(source), privateSHA256=sha(dest))
    matches = [c for c in commands if 'cl.exe ' in c and c.endswith('"' + str(source) + '"')]
    assert len(matches) == 1, (rel, len(matches))
    command = matches[0]
    obj = private / (source.stem + '.obj')
    objects.append(obj)
    command = re.sub(r'/Fo\S+', '/Fo"' + obj.as_posix() + '"', command)
    command = re.sub(r'/Fd\S+', '/Fd"' + (private / (source.stem + '.pdb')).as_posix() + '"', command)
    command = command.replace('/showIncludes ', '')
    command = command.replace(' -c "' + str(source) + '"', ' -I"' + str(source.parent) + '" -c "' + str(dest) + '"')
    compile_commands.append(command)

impl = (build / 'CMakeFiles/impl-Release.ninja').read_text()
block = impl.split('build bin\\Release\\plugins\\PathTracer.dll Source\\RenderPasses\\PathTracer\\Release\\PathTracer.lib:', 1)[1].split('\n\n', 1)[0]
libs = re.search(r'  LINK_LIBRARIES = (.*)', block).group(1)
libs = libs.replace('Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib', '')
link = 'link.exe /DLL /MACHINE:X64 /INCREMENTAL:NO /DEBUG /OUT:"' + str(private / 'PathTracer.dll') + '" /IMPLIB:"' + str(private / 'PathTracer.lib') + '" /PDB:"' + str(private / 'PathTracer-link.pdb') + '" '
link += ' '.join('"' + str(p) + '"' for p in objects) + ' ' + libs
batch = ['@echo off', 'setlocal', 'set "TEMP=' + str(out/'scratch') + '"', 'set "TMP=%TEMP%"',
    'call "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat"',
    'if errorlevel 1 exit /b %errorlevel%', 'cd /d "' + str(build) + '"']
for command in compile_commands + [link]:
    batch += [command, 'if errorlevel 1 exit /b %errorlevel%']
batch += ['exit /b 0']
(private/'build.cmd').write_text('\n'.join(batch)+'\n')
write(private/'source-hashes.json', source_hashes)
print('Compiling private S3 support; outputs on D:', flush=True)
with (private/'build.log').open('w') as log:
    result = subprocess.run(['cmd.exe','/d','/c',str(private/'build.cmd')], stdout=log,stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
write(private/'build-result.json',dict(code=result.returncode))
assert result.returncode == 0, 'See private-build/build.log'

runtime = out/'runtime'
deployed = build/'bin/Release'
assert sha(runtime/'Falcor.dll') == sha(deployed/'Falcor.dll'), 'Core ABI runtime differs'
old_manifest = json.loads((out/'manifest.json').read_text())
shutil.copy2(out/'manifest.json', out/'manifest-before-private-host.json')
shutil.copy2(runtime/'plugins/PathTracer.dll',private/'original-PathTracer.dll')
shutil.copy2(private/'PathTracer.dll',runtime/'plugins/PathTracer.dll')
overlays = {}
for p in (deployed/'shaders').rglob('*'):
    if not p.is_file(): continue
    rel = p.relative_to(deployed).as_posix()
    if rel == 'shaders/Rendering/Materials/StandardMaterialInstance.slang': continue
    target=runtime/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists() or sha(p) != sha(target):
        overlays[rel]=dict(previousSHA256=sha(target) if target.exists() else None,newSHA256=sha(p))
        shutil.copy2(p,target)
runtime_hashes={p.relative_to(runtime).as_posix():sha(p) for p in runtime.rglob('*') if p.is_file()}
old_manifest.update(runtimeHashes=runtime_hashes, preservedRuntimeHashParity=False,
    privateHostChange='Allow matching three-slot spatial/angular counts only for nominal rank-tile spatial prefixes; original six-slot behavior retained.',
    privateHostSourceHashes=source_hashes,privateHostDLLSHA256=sha(runtime/'plugins/PathTracer.dll'),
    shaderOverlays=overlays,coreRuntimeIdentical=True,emissionOnlyMaterialOverridePreserved=True,
    runtimeRevisionNote='Private host built from current workspace C++ sources, current deployed shaders, same Falcor core; not the unchanged November runtime.')
write(out/'manifest.json',old_manifest)
shutil.copy2(root/'tests/light_field/benchmark_cornell_nominal_s3a3_timing.py',out/'benchmark_cornell_nominal_s3a3_timing.py')
shutil.copy2(__file__,out/Path(__file__).name)
# Preserve the failed no-render launch before restarting timing-0.
failed=out/'timing-0'
assert failed.resolve().parent==out and not (failed/'completion.json').exists()
assert not (out/'startup-rejected-six-slot-runtime').exists()
failed.rename(out/'startup-rejected-six-slot-runtime')
print('Private S3 host ready; shaders overlaid:',len(overlays),flush=True)

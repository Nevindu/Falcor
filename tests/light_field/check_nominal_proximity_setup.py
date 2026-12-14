"""Offline test/compiler checks. Never creates a GPU device or launches Mogwai."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import hashlib

source=Path(__file__).resolve().parent
falcor=source.parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
out=args.out.resolve()
if out.drive.upper()!='D:':raise ValueError('Evidence belongs on D:')
out.mkdir(exist_ok=True,parents=True)
checks=[]

def run(name,cmd,cwd=falcor):
    result=subprocess.run([str(x) for x in cmd],cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (out/(name+'.log')).write_text(result.stdout)
    checks.append(dict(name=name,command=[str(x) for x in cmd],exitCode=result.returncode))
    if result.returncode:raise RuntimeError(name+' failed: '+result.stdout[-2000:])

run('cpu-tests',[sys.executable,'-B','-m','unittest','test_nominal_proximity_experiment','-v'],source)
base=[falcor/'external/packman/slang/bin/slangc.exe','-I',falcor/'Source/Modules/ReSTIRPathTracing',
    '-I',falcor/'Source/Falcor','-target','dxil','-profile','cs_6_5','-entry','main','-fp-mode','precise',
    '-dxc-path',falcor/'build/windows-ninja-msvc/bin/Release']
for key,value in dict(SAMPLE_GENERATOR_TYPE=0,FALCOR_D3D12=1,LF_NOMINAL_RANK_TILES=1,
    LF_NOMINAL_STREAMED=0,LF_NOMINAL_ROW_MASK_TILE=0,LF_NOMINAL_SHARED_SEARCH=0).items():
    base+=['-D',f'{key}={value}']
for oracle in (0,1):
    run(f'selector-oracle-{oracle}',base+[source/'LFProximityCompile.cs.slang','-D',f'LF_PROXIMITY_ORACLE={oracle}',
        '-o',out/f'selector-{oracle}.dxil'])
probe=base+[falcor/'Source/Modules/ReSTIRPathTracing/LFProximityProbe.cs.slang']
for key,value in dict(USE_LIGHT_FIELD=1,USE_AREA_RESERVOIRS=0,USE_RESERVOIR_COMPRESSION=0,
    SCENE_GEOMETRY_TYPES=2,HIT_INFO_USE_COMPRESSION=0,HIT_INFO_INSTANCE_ID_BITS=8,
    HIT_INFO_PRIMITIVE_INDEX_BITS=24,LF_INITIAL_RIS_CHANNEL=0).items():probe+=['-D',f'{key}={value}']
run('probe',probe+['-o',out/'probe.dxil'])
evidence=dict(passed=True,checks=checks,gpuDispatched=False,rendererLaunched=False,
    limitation='Compile-only standalone selector/probe; complete native rendering validation remains pending.',
    sourceHashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source/'LFProximityCompile.cs.slang',
        falcor/'Source/Modules/ReSTIRPathTracing/LFProximitySelect.slang',falcor/'Source/Modules/ReSTIRPathTracing/LFProximityProbe.cs.slang']})
(out/'checks.json').write_text(json.dumps(evidence,indent=2))
print('Offline CPU and DXIL checks passed; no GPU work:',out)

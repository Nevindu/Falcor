"""Build only the host eligibility change into a private frozen runtime on E:."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time
from benchmark_fast_sa_point_optimizations import read,write,sha

REPO=Path(__file__).resolve().parents[2]
BUILD=REPO/'build/windows-ninja-msvc'
SOURCE='Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'

def main(out):
    m=read(out/'manifest.json');assert not (out/'runtime-default').exists()
    assert sha(BUILD/'bin/Release/plugins/PathTracer.dll')==m['runtimeHashes']['plugins/PathTracer.dll']
    differences=[p for p,h in m['sourceHashes'].items() if sha(REPO/p)!=h]
    assert differences==[SOURCE],differences
    build=out/'scratch/build-default';build.mkdir()
    for name,h in m['runtimeHashes'].items():
        src=out/'runtime'/name;assert sha(src)==h,name
        dst=out/'runtime-default'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    commands=subprocess.check_output([str(REPO/'tools/.packman/ninja/ninja.exe'),'-C',str(BUILD),'-f','build-Release.ninja','-t','commands','bin/Release/plugins/PathTracer.dll'],text=True).splitlines()
    compile=next(c for c in commands if 'cl.exe ' in c and ' -c ' in c and 'ReSTIRPathTracingLF.cpp' in c)
    archive=next(c for c in commands if 'lib.exe ' in c and '/out:Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib' in c)
    link=next(c for c in commands if 'link.exe ' in c and '/out:bin\\Release\\plugins\\PathTracer.dll' in c)
    obj='Source\\Modules\\ReSTIRPathTracing\\CMakeFiles\\ReSTIRPathTracing.dir\\Release\\ReSTIRPathTracingLF.cpp.obj'
    library='Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib'
    compile=compile.replace('/Zi ','/Z7 ').replace('/Fo'+obj,'/Fo"'+str(build/'ReSTIRPathTracingLF.cpp.obj')+'"')
    compile=compile.replace('/FdSource\\Modules\\ReSTIRPathTracing\\CMakeFiles\\ReSTIRPathTracing.dir\\Release\\ReSTIRPathTracing.pdb','/Fd"'+str(build/'ReSTIRPathTracing.pdb')+'"')
    archive=archive.replace(library,'"'+str(build/'ReSTIRPathTracing.lib')+'"').replace(obj,'"'+str(build/'ReSTIRPathTracingLF.cpp.obj')+'"')
    link=link.replace(library,'"'+str(build/'ReSTIRPathTracing.lib')+'"').replace('/DEBUG ','/DEBUG:NONE ')
    for old,new in [('bin\\Release\\plugins\\PathTracer.dll',out/'runtime-default/plugins/PathTracer.dll'),
        ('Source\\RenderPasses\\PathTracer\\Release\\PathTracer.lib',build/'PathTracer.lib'),
        ('bin\\Release\\plugins\\PathTracer.pdb',build/'PathTracer.pdb')]:link=link.replace(old,'"'+str(new)+'"')
    intdir=build/'link';intdir.mkdir()
    link=link.replace('--intdir=Source\\RenderPasses\\PathTracer\\CMakeFiles\\PathTracer.dir\\Release','--intdir="'+str(intdir)+'"')
    inputs=[BUILD/(f'Source/Modules/ReSTIRPathTracing/CMakeFiles/ReSTIRPathTracing.dir/Release/{name}.cpp.obj') for name in ('LightField','LightFieldGrouping','ReSTIRPathTracing')]
    inputs += [BUILD/p for p in ('Source/RenderPasses/PathTracer/CMakeFiles/PathTracer.dir/Release/PathTracer.cpp.obj',
        'Source/Modules/LightTileResampling/Release/LightTileResampling.lib','Source/Falcor/Release/Falcor.lib','external/fmt/Release/fmt.lib')]
    inputHashes={str(p):sha(p) for p in inputs}
    lines=['@echo off','call "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat"',
        'if errorlevel 1 exit /b %errorlevel%',f'cd /d "{BUILD}"']
    for cmd in (compile,archive,link):lines += [cmd,'if errorlevel 1 exit /b %errorlevel%']
    script=build/'build.cmd';script.write_text('\n'.join(lines)+'\n')
    env=os.environ.copy();env.update(TEMP=str(out/'scratch'),TMP=str(out/'scratch'),_CL_='',_LINK_='')
    start=time.perf_counter()
    with (out/'build-default.log').open('w') as log:
        p=subprocess.run(['cmd','/d','/c',str(script)],cwd=BUILD,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    write(out/'build-default-result.json',dict(exitCode=p.returncode,seconds=time.perf_counter()-start,command=str(script),inputHashes=inputHashes))
    assert p.returncode==0,'Inspect build-default.log'
    for path,h in inputHashes.items():assert sha(path)==h,path
    hashes={name:sha(out/'runtime-default'/name) for name in m['runtimeHashes']}
    assert [name for name,h in hashes.items() if h!=m['runtimeHashes'][name]]==['plugins/PathTracer.dll']
    shutil.copy2(REPO/SOURCE,out/'ReSTIRPathTracingLF-after.cpp')
    write(out/'default-manifest.json',dict(runtimeHashes=hashes,sourceBeforeSHA256=m['sourceHashes'][SOURCE],sourceAfterSHA256=sha(REPO/SOURCE),
        sourceChanged=SOURCE,sourceSnapshot='ReSTIRPathTracingLF-after.cpp',buildInputs=inputHashes,
        build='Private Release /O2 compile with /Z7 and /DEBUG:NONE; reused unchanged existing object/library inputs; frozen Falcor core and shader files retained',
        eligibility='See source snapshot useLFTemporalPointFastPath; tested DiscreteNominal/OwningChannel/ReducedLattice/SpatialAngular/General/Hybrid/Direct EPIDirect Point full sampling',
        baselinePluginSHA256=m['runtimeHashes']['plugins/PathTracer.dll']))
    print('DEFAULT_BUILT',hashes['plugins/PathTracer.dll'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out.resolve())

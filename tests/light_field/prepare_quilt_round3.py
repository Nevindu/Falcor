"""Build only a private Quilt round-limit change; preserve production outputs."""
from pathlib import Path
import subprocess
import shutil
from benchmark_quilt_lambertian_support import ROOT, OUT
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import sha, write, IGNORE

DEST=OUT/'round3'
BUILD=OUT/'round3-private-build'


def main():
    BUILD.mkdir(exist_ok=True)
    # Preserve the failed configuration-only attempt before the experiment.
    old=DEST/'validation/spatial_r10'
    if old.exists() and not (old/'completion.json').exists():
        archived=BUILD/'preflight-one-round-restriction'
        assert old.resolve().is_relative_to(OUT.resolve())
        assert archived.resolve().is_relative_to(OUT.resolve()) and not archived.exists()
        old.rename(archived)
    if (DEST/'plan.json').exists() and not (BUILD/'original-plan.json').exists():
        (DEST/'plan.json').rename(BUILD/'original-plan.json')
    baseline=ROOT/'build/windows-ninja-msvc'
    assert sha(baseline/'bin/Release/plugins/PathTracer.dll')==sha(OUT/'runtime/plugins/PathTracer.dll')
    source=ROOT/'Source/Modules/ReSTIRPathTracing/LightField.cpp'
    text=source.read_text(encoding='utf-8')
    original='FALCOR_CHECK(options.rounds == 1 && options.neighbors != "JointSpatioAngular", "Quilt supports one spatial/angular union round and no joint neighborhood");'
    changed='FALCOR_CHECK(options.neighbors != "JointSpatioAngular", "Quilt does not support a joint neighborhood");'
    assert text.count(original)==1
    (BUILD/'LightField.cpp').write_text(text.replace(original,changed),encoding='utf-8')
    ninja=ROOT/'tools/.packman/ninja/ninja.exe'
    if not ninja.exists():ninja=Path('C:/Users/nevi/WORKSP~1/LIGHTF~1/Falcor/tools/PACKMA~1/ninja/ninja.exe')
    obj=r'Source\Modules\ReSTIRPathTracing\CMakeFiles\ReSTIRPathTracing.dir\Release\LightField.cpp.obj'
    lib=r'Source\Modules\ReSTIRPathTracing\Release\ReSTIRPathTracing.lib'
    dll=r'bin\Release\plugins\PathTracer.dll'
    def command(target):
        return subprocess.check_output([str(ninja),'-f','build-Release.ninja','-t','commands','-s',target],cwd=baseline,text=True).strip()
    def q(name):return '"'+str(BUILD/name)+'"'
    compile=command(obj).replace('"'+str(source)+'"',q('LightField.cpp'))
    compile=compile.replace('/Fo'+obj,'/Fo'+q('LightField.cpp.obj'))
    compile=compile.replace('/Fd'+r'Source\Modules\ReSTIRPathTracing\CMakeFiles\ReSTIRPathTracing.dir\Release\ReSTIRPathTracing.pdb','/Fd'+q('compile.pdb'))
    compile=compile.replace('/showIncludes','-I"'+str(source.parent)+'"')
    # Private object needs no debug database; avoid the host's mismatched PDB service.
    compile=compile.replace(' /Zi','').replace(' /Fd'+q('compile.pdb'),'').replace(' /FS','')
    archive=command(lib).split(' && ')[1].replace('/out:'+lib,'/out:'+q('ReSTIRPathTracing.lib')).replace(obj,q('LightField.cpp.obj'))
    link=command(dll).split(' -- ')[1].split(' && ')[0]
    link=link.replace('/out:'+dll,'/out:'+q('PathTracer.dll')).replace('/implib:'+r'Source\RenderPasses\PathTracer\Release\PathTracer.lib','/implib:'+q('PathTracer.lib'))
    link=link.replace('/pdb:'+r'bin\Release\plugins\PathTracer.pdb','/pdb:'+q('PathTracer.pdb')).replace(lib,q('ReSTIRPathTracing.lib'))
    link=link.replace(' /DEBUG','').replace(' /pdb:'+q('PathTracer.pdb'),'')
    link+=' /MANIFEST:EMBED'
    script='@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\Common7\\Tools\\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul\n'
    for c in [compile,archive,link]:script+=c+'\nif errorlevel 1 exit /b 1\n'
    (BUILD/'build.cmd').write_text(script,encoding='utf-8')
    with (BUILD/'build.log').open('w') as log:
        result=subprocess.run(['cmd','/c',str(BUILD/'build.cmd')],cwd=baseline,stdout=log,stderr=subprocess.STDOUT)
    assert result.returncode==0,(BUILD/'build.log').read_text(errors='replace')
    manifest=dict(source=str(source),sourceSHA256=sha(source),privateSourceSHA256=sha(BUILD/'LightField.cpp'),
        change=dict(before=original,after=changed),runtimeHashes={})
    for name in ['runtime','probe-runtime']:
        destination=DEST/name
        assert not destination.exists()
        shutil.copytree(OUT/name,destination,ignore=IGNORE)
        shutil.copy2(BUILD/'PathTracer.dll',destination/'plugins/PathTracer.dll')
        before=runtime_hashes(OUT/name);after=runtime_hashes(destination)
        assert [p for p in after if before.get(p)!=after[p]]==[str(Path('plugins/PathTracer.dll'))]
        manifest['runtimeHashes'][name]=after
    assert sha(baseline/'bin/Release/plugins/PathTracer.dll')==sha(OUT/'runtime/plugins/PathTracer.dll')
    write(DEST/'private-build.json',manifest)
    print('Private multi-round Quilt runtimes prepared; production and frozen runtimes unchanged.',flush=True)


if __name__=='__main__':main()

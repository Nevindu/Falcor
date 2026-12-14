"""Build a private Falcor timer implementation; all outputs stay in the campaign."""
import difflib
import argparse
import re
import shutil
import subprocess
from pathlib import Path
from benchmark_lf_baseline_ablation import ROOT, OUT, IGNORE, read, write, sha


def main():
    dst=OUT/'timer-build';dst.mkdir(exist_ok=True)
    build=ROOT/'build/windows-ninja-msvc'
    src=ROOT/'Source/Falcor/Core/API/GpuTimer.cpp'
    original=(OUT/'source/Source/Falcor/Core/API/GpuTimer.cpp').read_text()
    patched=original.replace('mStart, 2, mpResolveBuffer->getGfxBufferResource(), 0);',
        'mStart, 2, mpResolveStagingBuffer->getGfxBufferResource(), 0);')
    old='    mpDevice->getRenderContext()->copyResource(mpResolveStagingBuffer.get(), mpResolveBuffer.get());'
    assert patched.count(old)==1
    patched=patched.replace(old,'    // Private benchmark: resolve directly into readback, independently verified in LFReverseEPIProfile.')
    patched=patched.replace('        double start = (double)result[0];\n        double end = (double)result[1];\n        double range = end - start;',
        '        double range = double(result[1] - result[0]);')
    assert patched!=original
    (dst/'GpuTimer.cpp').write_text(patched)
    (dst/'timer.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),patched.splitlines(True),fromfile='original/GpuTimer.cpp',tofile='private/GpuTimer.cpp')))
    ninja=Path('C:/packman-repo/chk/ninja/1.10.2+pipeline2996563-windows-x86_64/ninja.exe')
    commands=subprocess.check_output([str(ninja),'-f','build-Release.ninja','-t','commands','bin/Release/Falcor.dll'],cwd=build,text=True).splitlines()
    compile_cmd=next(x for x in commands if ' -c ' in x and x.endswith('Core\\API\\GpuTimer.cpp"'))
    oldobj=r'Source\Falcor\CMakeFiles\Falcor.dir\Release\Core\API\GpuTimer.cpp.obj'
    compile_cmd=compile_cmd.replace(str(src),str(dst/'GpuTimer.cpp')).replace('/Fo'+oldobj,'/Fo"'+str(dst/'GpuTimer.cpp.obj')+'"')
    compile_cmd=re.sub(r'/Fd\S+','/Fd"'+(dst/'compile.pdb').as_posix()+'"',compile_cmd)
    compile_cmd=compile_cmd.replace(' /showIncludes','').replace(' /Zi',' /Z7')+' /Y- /I"'+str(src.parent)+'"'
    impl=(build/'CMakeFiles/impl-Release.ninja').read_text()
    line=next(l for l in impl.splitlines() if l.startswith('build ') and 'Falcor.dll' in l and 'CXX_SHARED_LIBRARY_LINKER' in l)
    i=impl.index(line);block=impl[i:impl.find('\n\n',i)]
    fields={l.strip().split(' = ',1)[0]:l.strip().split(' = ',1)[1] for l in block.splitlines()[1:] if ' = ' in l}
    objects=line.split('CXX_SHARED_LIBRARY_LINKER__Falcor_Release ',1)[1].split(' |',1)[0]
    objects=objects.replace(oldobj,'"'+str(dst/'GpuTimer.cpp.obj')+'"')
    rsp=objects+'\n'+fields['LINK_PATH']+' '+fields['LINK_LIBRARIES']
    (dst/'Falcor.rsp').write_text(rsp)
    link=next(x for x in commands if '/out:bin\\Release\\Falcor.dll' in x)
    link=link.split(' -- ',1)[1].rsplit('  && cd .',1)[0]
    link=link.replace('@CMakeFiles\\Falcor.Release.rsp','@"'+str(dst/'Falcor.rsp')+'"')
    link=link.replace(' /DEBUG',' /DEBUG:NONE')
    for old,name in [(r'/out:bin\Release\Falcor.dll','Falcor.dll'),
                     (r'/implib:Source\Falcor\Release\Falcor.lib','Falcor.lib'),
                     (r'/pdb:bin\Release\Falcor.pdb','Falcor.pdb')]:
        assert old in link;link=link.replace(old,old.split(':',1)[0]+':"'+str(dst/name)+'"')
    link+=' /MANIFEST:EMBED /MANIFESTINPUT:"'+str(ROOT/'Source/Falcor/Falcor.manifest')+'"'
    assert '/FoSource' not in compile_cmd and '/FdSource' not in compile_cmd
    assert '/out:bin' not in link and '--intdir' not in link
    script='@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
    for cmd in [compile_cmd,link]:script+=cmd+'\nif errorlevel 1 exit /b %errorlevel%\n'
    (dst/'build.bat').write_text(script,newline='\r\n')
    with (dst/'build.log').open('w') as log:
        p=subprocess.run(['cmd.exe','/c',str(dst/'build.bat')],cwd=build,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    assert p.returncode==0,dst/'build.log'
    runtime=OUT/'profile-runtime'
    if not runtime.exists():shutil.copytree(OUT/'runtime',runtime,ignore=IGNORE)
    shutil.copy2(dst/'Falcor.dll',runtime/'Falcor.dll')
    write(dst/'result.json',dict(success=True,productionSourceSHA256=sha(src),
        originalFrozenDLL=sha(OUT/'runtime/Falcor.dll'),privateDLL=sha(runtime/'Falcor.dll'),
        scope='Only GpuTimer object substituted. Direct readback and integer tick subtraction. Used for profiles only; headline timing and quality use untouched frozen runtime.'))
    print('PRIVATE_TIMER_READY',runtime,flush=True)


def diagnostic_plugin():
    dst=OUT/'diagnostic-build';dst.mkdir(exist_ok=True)
    build=ROOT/'build/windows-ninja-msvc';src=ROOT/'Source/Modules/ReSTIRPathTracing/LightField.cpp'
    text=(OUT/'source/Source/Modules/ReSTIRPathTracing/LightField.cpp').read_text()
    old='    if (options.randomDiskSampling == "SingleView" || options.randomDiskGeometry == "SingleView")'
    assert text.count(old)==1
    patched=text.replace(old,old.replace('if (','if (options.neighbors != "JointSpatioAngular" && (')+')')
    (dst/'LightField.cpp').write_text(patched)
    (dst/'geometry-option.patch').write_text(''.join(difflib.unified_diff(text.splitlines(True),patched.splitlines(True),fromfile='original/LightField.cpp',tofile='diagnostic/LightField.cpp')))
    ninja=Path('C:/packman-repo/chk/ninja/1.10.2+pipeline2996563-windows-x86_64/ninja.exe')
    commands=subprocess.check_output([str(ninja),'-f','build-Release.ninja','-t','commands','bin/Release/plugins/PathTracer.dll'],cwd=build,text=True).splitlines()
    compile_cmd=next(c for c in commands if ' -c ' in c and c.endswith('ReSTIRPathTracing\\LightField.cpp"'))
    lib=next(c for c in commands if 'lib.exe' in c and '/out:Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib ' in c)
    link=next(c for c in commands if '/out:bin\\Release\\plugins\\PathTracer.dll' in c)
    oldobj=r'Source\Modules\ReSTIRPathTracing\CMakeFiles\ReSTIRPathTracing.dir\Release\LightField.cpp.obj'
    oldlib=r'Source\Modules\ReSTIRPathTracing\Release\ReSTIRPathTracing.lib'
    compile_cmd=compile_cmd.replace(str(src),str(dst/'LightField.cpp')).replace('/Fo'+oldobj,'/Fo"'+str(dst/'LightField.cpp.obj')+'"')
    compile_cmd=re.sub(r'/Fd\S+','/Fd"'+(dst/'compile.pdb').as_posix()+'"',compile_cmd)
    compile_cmd=compile_cmd.replace(' /showIncludes','').replace(' /Zi',' /Z7')+' /Y- /I"'+str(src.parent)+'"'
    lib=lib.split(' && ',1)[1].rsplit('  && cd .',1)[0]
    lib=lib.replace(oldlib,'"'+str(dst/'ReSTIRPathTracing.lib')+'"').replace(oldobj,'"'+str(dst/'LightField.cpp.obj')+'"')
    link=link.split(' -- ',1)[1].rsplit('  && cd .',1)[0]
    link=link.replace(oldlib,'"'+str(dst/'ReSTIRPathTracing.lib')+'"').replace(' /DEBUG',' /DEBUG:NONE')
    for old,name in [(r'/out:bin\Release\plugins\PathTracer.dll','PathTracer.dll'),
                     (r'/implib:Source\RenderPasses\PathTracer\Release\PathTracer.lib','PathTracer.lib'),
                     (r'/pdb:bin\Release\plugins\PathTracer.pdb','PathTracer.pdb')]:
        assert old in link;link=link.replace(old,old.split(':',1)[0]+':"'+str(dst/name)+'"')
    link+=' /MANIFEST:EMBED'
    assert '/FoSource' not in compile_cmd and '/out:Source' not in lib and '/out:bin' not in link
    script='@echo off\ncall "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
    for cmd in [compile_cmd,lib,link]:script+=cmd+'\nif errorlevel 1 exit /b %errorlevel%\n'
    (dst/'build.bat').write_text(script,newline='\r\n')
    with (dst/'build.log').open('w') as log:
        p=subprocess.run(['cmd.exe','/c',str(dst/'build.bat')],cwd=build,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    assert p.returncode==0,dst/'build.log'
    shutil.copy2(dst/'PathTracer.dll',OUT/'diagnostic-runtime/plugins/PathTracer.dll')
    write(dst/'result.json',dict(success=True,scope='Only allow EPI diagnostic geometry capture option; private shader skips disk gate for EPI. Requires production image parity.',dllSHA256=sha(dst/'PathTracer.dll')))
    print('DIAGNOSTIC_PLUGIN_READY',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--diagnostic-plugin',action='store_true');args=parser.parse_args()
    diagnostic_plugin() if args.diagnostic_plugin else main()

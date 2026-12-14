"""Private four-stage history-collection diagnostic; deployed renderer untouched."""
import argparse
import copy
import difflib
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import benchmark_fast_sa_point_optimizations as common

read,write,sha=common.read,common.write,common.sha
PRIOR=Path('E:/Falcor9-Benchmarks/cornell-fast-sa-point-optimizations/20261208T205750316445Z')
REPO=Path(__file__).resolve().parents[2]
BUILD=REPO/'build/windows-ninja-msvc'
CPP='Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'
SHADER='shaders/ReSTIRPathTracing/LFTemporal.cs.slang'

def replace(text,old,new):
    assert text.count(old)==1,old[:100]
    return text.replace(old,new)

def prepare(out):
    assert (out/'benchmark-registration.json').exists() and out.drive.lower()=='e:'
    assert not (out/'manifest.json').exists() and shutil.disk_usage(out).free>10*2**30
    m=read(PRIOR/'manifest.json');d=read(PRIOR/'default-manifest.json')
    sources=dict(m['sourceHashes']);sources[CPP]=d['sourceAfterSHA256']
    for name,h in sources.items():assert sha(REPO/name)==h,name
    for name in ('runtime','runtime-split','scratch','shader-cache','numpy310','jobs','source'): (out/name).mkdir()
    for name,h in d['runtimeHashes'].items():
        src=PRIOR/'runtime-default'/name;assert sha(src)==h,name
        for runtime in ('runtime','runtime-split'):
            dst=out/runtime/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    for name,h in m['numpyHashes'].items():
        src=Path(m['numpyPath'])/name;assert sha(src)==h
        dst=out/'numpy310'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    for name in ('worker.py','cornell_box.pyscene','calibration.json'):shutil.copy2(PRIOR/name,out/name)
    c=read(PRIOR/'config.json');c['scene']=str(out/'cornell_box.pyscene')
    c['options']['lightFieldOptions']['calibrationProfile']=str(out/'calibration.json')
    write(out/'config.json',c)
    shutil.copy2(__file__,out/Path(__file__).name)
    shutil.copy2(REPO/CPP,out/'source/ReSTIRPathTracingLF-before.cpp')
    shutil.copy2(out/'runtime'/SHADER,out/'source/LFTemporal-before.cs.slang')
    write(out/'manifest.json',dict(runtimeHashes=d['runtimeHashes'],sourceHashes=sources,
        numpyPath=str(out/'numpy310'),numpyHashes=m['numpyHashes'],workerSHA256=sha(out/'worker.py'),
        sceneSHA256=sha(out/'cornell_box.pyscene'),calibrationSHA256=sha(out/'calibration.json'),configSHA256=sha(out/'config.json'),
        priorDefaultManifest=str(PRIOR/'default-manifest.json'),priorDefaultManifestSHA256=sha(PRIOR/'default-manifest.json'),
        priorReportedCollectMs=6.779750537872315,privateDiagnosticOnly=True,buildInputs=d['buildInputs'],
        storageAuthorization='Continuation of user-approved E: Cornell temporal profiling'))
    write(out/'protocol.json',dict(scene='Same diffuse Cornell, native1440x2560,66 DiscreteNominal Point views,OwningChannel,Hybrid,six bounces,TS3A3,general camera motion',
        controls='Combined production kernel versus private diagnostic that splits only collection into localization, address lookup, reservoir load/scratch setup, and queue emission. Both shift directions remain in one production-style dispatch.',
        timing='One separately warmed profiler-ON process per arm; 40 moving frames, align 44 raw GPU records using both motion boundaries. GPU stage means, not a new headline wall-time benchmark.',
        seed='27182819 + 15485863*frame modulo2^32;64 poses:16 stationary,40moving,8hold',
        parity='Five float32 RGB checkpoints24,36,48,55,63 match the previous unprofiled seed0 images exactly; verify active path/domain/reuse counts unchanged. Extra diagnostic dispatches are expected.',
        limitation='Stage splitting introduces storage, dispatch/barrier and compilation differences. Report diagnostic sum and its difference from measured combined collect; do not rescale pieces to force an additive production decomposition. Queue timing includes reading saved predicate flags and resetting diagnostic scratch.',
        references=str(common.PRIOR/'jobs/quality/spatial-angular')))
    print('PREPARED',out,flush=True)

def build(out):
    m=read(out/'manifest.json');temp=out/'scratch/build';temp.mkdir()
    for path,h in m['buildInputs'].items():assert sha(path)==h,path
    cpp=(out/'source/ReSTIRPathTracingLF-before.cpp').read_text()
    cpp=replace(cpp,'''        temporalDefines.add("LF_TEMPORAL_PROFILE_DIRECTION", "0");
        createComputePass(mpLFShiftHistory, temporal, temporalDefines, desc, "shiftHistory");
        temporalDefines.add("LF_TEMPORAL_PROFILE_DIRECTION", "1");
        createComputePass(mpLFShiftHistoryReverse, temporal, temporalDefines, desc, "shiftHistory");''',
        '''        // Private collection-only diagnostic: reuse the auxiliary pass
        // slot for queue emission; forward/reverse shifts remain combined.
        createComputePass(mpLFShiftHistoryReverse, temporal, temporalDefines, desc, "queueHistory");''')
    cpp=replace(cpp,'''        dispatch(mLFTemporalProfileSplit ? "LF temporal load and queue" : "LF temporal collect history", mpLFCollectHistory, count);
        dispatch(mLFTemporalProfileSplit ? "LF temporal forward shifts" : "LF temporal path shifts", mpLFShiftHistory, count * 2);
        if (mLFTemporalProfileSplit) dispatch("LF temporal reverse shifts", mpLFShiftHistoryReverse, count * 2);''',
        '''        dispatch(mLFTemporalProfileSplit ? "LF temporal reservoir load and scratch setup" : "LF temporal collect history", mpLFCollectHistory, count);
        if (mLFTemporalProfileSplit) dispatch("LF temporal queue emission", mpLFShiftHistoryReverse, count);
        dispatch("LF temporal path shifts", mpLFShiftHistory, count * 2);''')
    cppfile=out/'source/ReSTIRPathTracingLF.cpp';cppfile.write_text(cpp)
    original=(out/'source/LFTemporal-before.cs.slang').read_text();shader=original
    start=shader.index('    uint first = gQueue.addCounter(uint(forward) + uint(reverse));')
    end=shader.index('\n}',start)
    queue=shader[start:end]
    helper='void enqueueHistoryWork(uint id, uint local, uint domainCount, bool forward, bool reverse)\n{\n'+queue.replace('domains.count','domainCount')+'\n}\n\n'
    shader=replace(shader,'[numthreads(64, 1, 1)]\nvoid collectHistory',helper+'[numthreads(64, 1, 1)]\nvoid collectHistory')
    shader=replace(shader,'    gData[local * 2 + 1] = uint4(uint(support), 0, 0, 0);\n','')
    shader=replace(shader,queue,'''#if LF_TEMPORAL_PROFILE_SPLIT
    // Instrumentation carries two predicates across the new dispatch boundary.
    gData[local * 2 + 1] = uint4(uint(support), 0, uint(forward), uint(reverse));
#else
    gData[local * 2 + 1] = uint4(uint(support), 0, 0, 0);
    enqueueHistoryWork(id, local, domains.count, forward, reverse);
#endif''')
    extra='''#if LF_TEMPORAL_PROFILE_SPLIT
[numthreads(64, 1, 1)]
void queueHistory(uint3 tid : SV_DispatchThreadID)
{
    uint local = tid.x + 65536 * tid.y;
    if (local >= gBatchCount) return;
    uint4 state = gData[local * 2 + 1];
    bool forward = state.z != 0, reverse = state.w != 0;
    state.zw = uint2(0);
    gData[local * 2 + 1] = state; // Restore the original scratch layout.
    enqueueHistoryWork(gBatchBase + local, local, gData[local * 2].w, forward, reverse);
}
#endif

'''
    shader=replace(shader,'[numthreads(64, 1, 1)]\nvoid shiftHistory',extra+'[numthreads(64, 1, 1)]\nvoid shiftHistory')
    (out/'runtime-split'/SHADER).write_text(shader)
    for label,before,after in [('host',(out/'source/ReSTIRPathTracingLF-before.cpp').read_text(),cpp),('shader',original,shader)]:
        (out/'source'/f'{label}.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='production',tofile='diagnostic')))
    cmds=subprocess.check_output([str(REPO/'tools/.packman/ninja/ninja.exe'),'-C',str(BUILD),'-f','build-Release.ninja','-t','commands','bin/Release/plugins/PathTracer.dll'],text=True).splitlines()
    cc=next(c for c in cmds if 'cl.exe ' in c and ' -c ' in c and 'ReSTIRPathTracingLF.cpp' in c)
    ar=next(c for c in cmds if 'lib.exe ' in c and '/out:Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib' in c)
    ld=next(c for c in cmds if 'link.exe ' in c and '/out:bin\\Release\\plugins\\PathTracer.dll' in c)
    obj='Source\\Modules\\ReSTIRPathTracing\\CMakeFiles\\ReSTIRPathTracing.dir\\Release\\ReSTIRPathTracingLF.cpp.obj';lib='Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib'
    cc=cc.replace('/Zi ','/Z7 ').replace('/Fo'+obj,'/Fo"'+str(temp/'ReSTIRPathTracingLF.cpp.obj')+'"')
    cc=cc.replace('/FdSource\\Modules\\ReSTIRPathTracing\\CMakeFiles\\ReSTIRPathTracing.dir\\Release\\ReSTIRPathTracing.pdb','/Fd"'+str(temp/'ReSTIRPathTracing.pdb')+'"')
    cc=replace(cc,'-c "'+str(REPO/CPP)+'"','-I"'+str((REPO/CPP).parent)+'" -c "'+str(cppfile)+'"')
    ar=ar.replace(lib,'"'+str(temp/'ReSTIRPathTracing.lib')+'"').replace(obj,'"'+str(temp/'ReSTIRPathTracingLF.cpp.obj')+'"')
    ld=ld.replace(lib,'"'+str(temp/'ReSTIRPathTracing.lib')+'"').replace('/DEBUG ','/DEBUG:NONE ')
    for old,new in [('bin\\Release\\plugins\\PathTracer.dll',out/'runtime-split/plugins/PathTracer.dll'),('Source\\RenderPasses\\PathTracer\\Release\\PathTracer.lib',temp/'PathTracer.lib'),('bin\\Release\\plugins\\PathTracer.pdb',temp/'PathTracer.pdb')]:ld=ld.replace(old,'"'+str(new)+'"')
    (temp/'link').mkdir();ld=ld.replace('--intdir=Source\\RenderPasses\\PathTracer\\CMakeFiles\\PathTracer.dir\\Release','--intdir="'+str(temp/'link')+'"')
    lines=['@echo off','call "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat"','if errorlevel 1 exit /b %errorlevel%',f'cd /d "{BUILD}"']
    for cmd in (cc,ar,ld):lines += [cmd,'if errorlevel 1 exit /b %errorlevel%']
    script=temp/'build.cmd';script.write_text('\n'.join(lines)+'\n')
    env=os.environ.copy();env.update(TEMP=str(out/'scratch'),TMP=str(out/'scratch'),_CL_='',_LINK_='')
    with (out/'build.log').open('w') as log:
        p=subprocess.run(['cmd','/d','/c',str(script)],cwd=BUILD,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    assert p.returncode==0,'Inspect build.log'
    for path,h in m['buildInputs'].items():assert sha(path)==h,path
    hashes={name:sha(out/'runtime-split'/name) for name in m['runtimeHashes']}
    changes=[name for name,h in hashes.items() if h!=m['runtimeHashes'][name]]
    assert set(changes)=={'plugins/PathTracer.dll',SHADER},changes
    write(out/'instrumentation-manifest.json',dict(runtimeHashes=hashes,changedFiles=changes,sourceSHA256=sha(cppfile),
        buildExitCode=p.returncode,buildInputs=m['buildInputs'],deployed=False,
        scratchChange='Two queue predicates stored in gData.zw by load stage, read and reset by queue stage. Production scratch state restored before the unchanged combined path-shift pass.'))
    print('BUILT_PRIVATE_DIAGNOSTIC',flush=True)

def run(out):
    m=read(out/'manifest.json');assert sha(out/'worker.py')==m['workerSHA256']
    for arm in ('combined','split'):
        job=out/'jobs'/arm;assert not job.exists()
        before=common.b.idle();job.mkdir();(job/'gpu-before.txt').write_text(before)
        c=copy.deepcopy(read(out/'config.json'));c.update(variant='auto',phase='profile',seeds=[27182819])
        c['options']['lightFieldOptions']['profileReuseStages']=True
        assert c['options']['reSTIRPathTracingOptions']['useTemporalResampling']
        write(job/'settings.json',c)
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_','SV_'))}
        env.update(FALCOR_DEVMODE='0',LF_POINT_RUN=str(out),LF_POINT_JOB=str(job),LF_TEMPORAL_PROFILE_SPLIT='1' if arm=='split' else '0',TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
        runtime=out/('runtime-split' if arm=='split' else 'runtime')
        cmd=[str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
        write(job/'launch.json',dict(command=cmd,cwd=str(out),environmentOverrides={k:v for k,v in env.items() if k.startswith(('LF_','FALCOR_')) or k in ('TEMP','TMP','PYTHONDONTWRITEBYTECODE')}))
        write(out/'progress.json',dict(active=arm,complete=False));print('RUNNING',arm,flush=True)
        start=time.perf_counter();utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        with (job/'process.log').open('w') as log:
            p=subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200,creationflags=subprocess.CREATE_NO_WINDOW)
        write(job/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start,startedUTC=utc,finishedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        assert p.returncode==0 and read(job/'completion.json')['complete'],job
        assert '(Error)' not in (job/'process.log').read_text(errors='replace'),job
        assert common.parity(job),job
        print('FINISHED',arm,flush=True)
    write(out/'runs-complete.json',dict(complete=True,arms=['combined','split']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','build','run']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    globals()[a.action](a.out.resolve())

"""Exact Fast SpatialAngular cache A/B, private GPU oracle, and image parity."""
import argparse
import copy
import difflib
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
import numpy as np
import benchmark_fast_sa_point_optimizations as common

read, write, sha = common.read, common.write, common.sha
REPO = Path(__file__).resolve().parents[2]
BUILD = REPO/'build/windows-ninja-msvc'
PRIOR = Path('E:/Falcor9-Benchmarks/cornell-fast-sa-point-optimizations/20261208T205750316445Z')
CPP = 'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp'
LOOKUP = 'shaders/ReSTIRPathTracing/LFTemporalLookup.slang'
TEMPORAL = 'shaders/ReSTIRPathTracing/LFTemporal.cs.slang'
WORKER = Path(__file__).with_name('render_fast_sa_view_cache.py')


def replace(s, old, new):
    assert s.count(old) == 1, old[:100]
    return s.replace(old, new)


def prepare(out):
    assert (out/'benchmark-registration.json').exists() and out.drive.lower() == 'e:'
    assert not (out/'manifest.json').exists() and shutil.disk_usage(out).free > 15*2**30
    old = read(PRIOR/'manifest.json'); default = read(PRIOR/'default-manifest.json')
    sources = dict(old['sourceHashes']); sources[CPP] = default['sourceAfterSHA256']
    assert [p for p,h in sources.items() if sha(REPO/p) != h] == [CPP]
    assert sha(BUILD/'bin/Release/plugins/PathTracer.dll') == default['runtimeHashes']['plugins/PathTracer.dll']
    for name in ('runtime','runtime-verify','scratch','shader-cache','numpy310','jobs','source'):
        (out/name).mkdir()
    for name,h in default['runtimeHashes'].items():
        src = PRIOR/'runtime-default'/name
        assert sha(src) == h, name
        for runtime in ('runtime','runtime-verify'):
            dst = out/runtime/name; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
    for name,h in old['numpyHashes'].items():
        src = Path(old['numpyPath'])/name; assert sha(src) == h
        dst = out/'numpy310'/name; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
    for name in ('cornell_box.pyscene','calibration.json'): shutil.copy2(PRIOR/name,out/name)
    shutil.copy2(WORKER,out/'worker.py'); shutil.copy2(__file__,out/Path(__file__).name)
    shutil.copy2(PRIOR/'ReSTIRPathTracingLF-after.cpp',out/'source/host-before.cpp')
    shutil.copy2(REPO/CPP,out/'source/host-after.cpp')
    assert sha(out/'source/host-before.cpp') == sources[CPP]
    c = read(PRIOR/'config.json'); c['scene'] = str(out/'cornell_box.pyscene')
    c['options']['lightFieldOptions']['calibrationProfile'] = str(out/'calibration.json')
    write(out/'config.json',c)
    write(out/'manifest.json',dict(sourceHashesBefore=sources,sourceAfterSHA256=sha(REPO/CPP),
        baselineRuntimeHashes=default['runtimeHashes'],buildInputs=default['buildInputs'],
        numpyPath=str(out/'numpy310'),numpyHashes=old['numpyHashes'],workerSHA256=sha(out/'worker.py'),
        configSHA256=sha(out/'config.json'),sceneSHA256=sha(out/'cornell_box.pyscene'),calibrationSHA256=sha(out/'calibration.json'),
        priorManifest=str(PRIOR/'default-manifest.json'),priorManifestSHA256=sha(PRIOR/'default-manifest.json'),
        qualityReference=str(common.PRIOR/'jobs/quality/spatial-angular'),
        storageAuthorization='User-approved E: continuation of Cornell temporal benchmark'))
    before=(out/'source/host-before.cpp').read_text(); after=(out/'source/host-after.cpp').read_text()
    (out/'source/production.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='before',tofile='after')))
    write(out/'protocol.json',dict(scene='Same native1440x2560 diffuse Cornell,66 DiscreteNominal Point views,OwningChannel,Hybrid,six bounces,TS3A3',
        motion='64 poses:16 stationary,40 general XYZ+yaw/pitch/roll,8 held; original poses and per-frame seeds retained',
        variable='cacheTemporalViews only; both arms use the same rebuilt production plugin and frozen shaders; automatic Point optimizations enabled',
        timing='Three warmed profiler-OFF processes per arm in alternating order;40 moving frames/process;median of process medians of renderFrame+device.wait wall time;no images/statistics in timed frames',
        profiling='Separate production GPU stage profiles. Separate intrusive split diagnostic for lookup timing, not used as headline temporal or frame timing. Raw44 records align to moving indices[2:42].',
        validation='Both cache arms compare eight seeds x five float32 RGB checkpoints with canonical prior images. A private GPU oracle compares selected IDs, score bits and every cached address value on each of63 history frames for eight seeds. Oracle timings excluded.',
        cache='Existing float32 view table (4 bytes/physical subpixel), canonical center() build for ReducedLattice. Calibration/layout keyed; camera motion does not invalidate the table.',
        provenance='All source/binary/input hashes frozen; no completed campaign modified'))
    print('PREPARED',out,flush=True)


def compile_host(out, source, runtime, label):
    manifest=read(out/'manifest.json')
    for path,h in manifest['buildInputs'].items(): assert sha(path)==h,path
    temp=out/'scratch'/label
    if temp.exists(): temp=out/'scratch'/(label+'-'+str(time.time_ns()))
    temp.mkdir(); (temp/'link').mkdir()
    cmds=subprocess.check_output([str(REPO/'tools/.packman/ninja/ninja.exe'),'-C',str(BUILD),'-f','build-Release.ninja','-t','commands','bin/Release/plugins/PathTracer.dll'],text=True).splitlines()
    cc=next(c for c in cmds if 'cl.exe ' in c and ' -c ' in c and 'ReSTIRPathTracingLF.cpp' in c)
    ar=next(c for c in cmds if 'lib.exe ' in c and '/out:Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib' in c)
    ld=next(c for c in cmds if 'link.exe ' in c and '/out:bin\\Release\\plugins\\PathTracer.dll' in c)
    obj='Source\\Modules\\ReSTIRPathTracing\\CMakeFiles\\ReSTIRPathTracing.dir\\Release\\ReSTIRPathTracingLF.cpp.obj'
    lib='Source\\Modules\\ReSTIRPathTracing\\Release\\ReSTIRPathTracing.lib'
    cc=cc.replace('/Zi ','/Z7 ').replace('/Fo'+obj,'/Fo"'+str(temp/'host.obj')+'"')
    cc=cc.replace('/FdSource\\Modules\\ReSTIRPathTracing\\CMakeFiles\\ReSTIRPathTracing.dir\\Release\\ReSTIRPathTracing.pdb','/Fd"'+str(temp/'host.pdb')+'"')
    cc=replace(cc,'-c "'+str(REPO/CPP)+'"','-I"'+str((REPO/CPP).parent)+'" -c "'+str(source)+'"')
    ar=ar.replace(lib,'"'+str(temp/'module.lib')+'"').replace(obj,'"'+str(temp/'host.obj')+'"')
    ld=ld.replace(lib,'"'+str(temp/'module.lib')+'"').replace('/DEBUG ','/DEBUG:NONE ')
    for old,new in [('bin\\Release\\plugins\\PathTracer.dll',out/runtime/'plugins/PathTracer.dll'),('Source\\RenderPasses\\PathTracer\\Release\\PathTracer.lib',temp/'PathTracer.lib'),('bin\\Release\\plugins\\PathTracer.pdb',temp/'PathTracer.pdb')]:
        ld=ld.replace(old,'"'+str(new)+'"')
    ld=ld.replace('--intdir=Source\\RenderPasses\\PathTracer\\CMakeFiles\\PathTracer.dir\\Release','--intdir="'+str(temp/'link')+'"')
    lines=['@echo off','call "C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat"','if errorlevel 1 exit /b %errorlevel%',f'cd /d "{BUILD}"']
    for cmd in (cc,ar,ld): lines += [cmd,'if errorlevel 1 exit /b %errorlevel%']
    script=temp/'build.cmd'; script.write_text('\n'.join(lines)+'\n')
    env=os.environ.copy();env.update(TEMP=str(out/'scratch'),TMP=str(out/'scratch'),_CL_='',_LINK_='')
    with (out/(label+'.log')).open('w') as log:
        p=subprocess.run(['cmd','/d','/c',str(script)],cwd=BUILD,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    assert p.returncode==0,'Inspect '+label+'.log'
    for path,h in manifest['buildInputs'].items(): assert sha(path)==h,path


def build(out):
    m=read(out/'manifest.json'); assert sha(REPO/CPP)==m['sourceAfterSHA256']
    compile_host(out,out/'source/host-after.cpp','runtime','build-production')
    # Private counters extend the statistics buffer; all production fields retain their meaning.
    cpp=(out/'source/host-after.cpp').read_text()
    cpp=replace(cpp,'createOrDestroyRawBuffer(mpLFStatistics, 128, true);','createOrDestroyRawBuffer(mpLFStatistics, 160, true);')
    cpp=replace(cpp,'uint32_t counters[32] = {};','uint32_t counters[40] = {};')
    cpp=replace(cpp,'    result["targets"] = mpLightField->targetCount();','''    result["cacheOracleTargets"] = counters[32];
    result["cacheOracleIdMismatches"] = counters[33];
    result["cacheOracleScoreMismatches"] = counters[34];
    result["cacheOracleViewMismatches"] = counters[35];
    result["cacheOracleQueries"] = counters[36];
    result["targets"] = mpLightField->targetCount();''')
    private=out/'source/host-verify.cpp';private.write_text(cpp)
    compile_host(out,private,'runtime-verify','build-verify')
    original=(out/'runtime'/LOOKUP).read_text()
    # Independently compile the frozen pre-change lookup with caching disabled.
    oracle=re.sub(r'\blfTemporal\w*\b',lambda x:x[0]+'Oracle',original)
    oracle=oracle.replace('LFTemporalWindow','LFTemporalWindowOracle')
    oracle=oracle.replace('LF_TEMPORAL_VIEW_CACHE','LF_ORACLE_VIEW_CACHE').replace('LF_TEMPORAL_FAST_SCORE','LF_ORACLE_FAST_SCORE')
    oracle_path='shaders/ReSTIRPathTracing/LFTemporalLookupOracle.slang'
    (out/'runtime-verify'/oracle_path).write_text(oracle)
    shader=(out/'runtime'/TEMPORAL).read_text().replace('import LFTemporalLookup;','import LFTemporalLookup;\nimport LFTemporalLookupOracle;')
    needle='    uint id = gBatchBase + local, channel = temporalTargetChannel(id);'
    assert shader.count(needle)==2
    shader=shader.replace(needle,needle+'''
    lfCountWave(gReSTIR.lfStatistics, 128, 1);
    lfCountWave(gReSTIR.lfStatistics, 140, uint(asuint(gLFTemporalViews[id]) != asuint(gLF.center(id).z)));''',1)
    needle='        selected = lfTemporalReducedLattice(gLF, gLFTemporalLattice, gLF.channel(id), query, gTemporalSigma, score, checks);'
    # Two sites exist (split and production); oracle only runs the unsplit production collector.
    assert shader.count(needle)==2
    replacement=needle+'''
        float oracleScore; uint oracleChecks;
        uint oracleSelected = lfTemporalReducedLatticeOracle(gLF, gLFTemporalLattice, gLF.channel(id), query, gTemporalSigma, oracleScore, oracleChecks);
        lfCountWave(gReSTIR.lfStatistics, 144, 1);
        lfCountWave(gReSTIR.lfStatistics, 132, uint(selected != oracleSelected));
        lfCountWave(gReSTIR.lfStatistics, 136, uint(asuint(score) != asuint(oracleScore) || checks != oracleChecks));'''
    shader=shader.replace(needle,replacement)
    (out/'runtime-verify'/TEMPORAL).write_text(shader)
    hashes={r:{name:sha(out/r/name) for name in m['baselineRuntimeHashes']} for r in ('runtime','runtime-verify')}
    assert [n for n,h in hashes['runtime'].items() if h!=m['baselineRuntimeHashes'][n]]==['plugins/PathTracer.dll']
    write(out/'build-manifest.json',dict(runtimeHashes=hashes,oracleModule=oracle_path,oracleSHA256=sha(out/'runtime-verify'/oracle_path),
        productionSourceSHA256=sha(out/'source/host-after.cpp'),privateSourceSHA256=sha(private),
        validation='Separate private DLL and oracle shader; counters128..144 reset each frame, IDs/scores compared for every valid query, cached views checked at every target'))
    print('BUILT',flush=True)


def config(out,cache,phase,seeds=None,oracle=False):
    c=copy.deepcopy(read(out/'config.json'));c.update(variant='auto',phase=phase,seeds=seeds or [27182819],oracle=oracle)
    c['options']['lightFieldOptions'].update(cacheTemporalViews=cache,profileReuseStages=phase=='profile')
    return c


def launch(out,label,c,runtime='runtime',split=False):
    job=out/'jobs'/label
    if (job/'completion.json').exists():
        assert read(job/'settings.json')==c and read(job/'process-result.json')['code']==0
        return job
    assert not job.exists(),job
    gpu=common.b.idle();job.mkdir(parents=True);write(job/'settings.json',c);(job/'gpu-before.txt').write_text(gpu)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_','SV_'))}
    env.update(FALCOR_DEVMODE='0',LF_POINT_RUN=str(out),LF_POINT_JOB=str(job),LF_TEMPORAL_PROFILE_SPLIT='1' if split else '0',
        TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    cmd=[str(out/runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
    write(job/'launch.json',dict(command=cmd,cwd=str(out),environmentOverrides={k:v for k,v in env.items() if k.startswith(('LF_','FALCOR_')) or k in ('TEMP','TMP','PYTHONDONTWRITEBYTECODE')}))
    write(out/'progress.json',dict(active=label,complete=False));print('RUNNING',label,flush=True)
    start=time.perf_counter()
    with (job/'process.log').open('w') as log:
        p=subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1500,creationflags=subprocess.CREATE_NO_WINDOW)
    write(job/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start,finishedUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    assert p.returncode==0 and read(job/'completion.json')['complete'],job
    assert '(Error)' not in (job/'process.log').read_text(errors='replace'),job
    if c['phase']!='timing': assert common.parity(job),job
    print('FINISHED',label,round(time.perf_counter()-start,2),flush=True)
    return job


def run(out,phase):
    assert sha(out/'worker.py')==read(out/'manifest.json')['workerSHA256']
    if phase=='validation':
        seeds=[x['seed'] for x in read(common.PRIOR/'jobs/quality/spatial-angular/trajectories.json')]
        for enabled in (False,True): launch(out,'validation/'+('on' if enabled else 'off'),config(out,enabled,'validation',seeds))
        launch(out,'validation/oracle',config(out,True,'validation',seeds,True),'runtime-verify')
    elif phase=='timing':
        for ri in range(3):
            for enabled in ((False,True) if ri%2==0 else (True,False)):
                launch(out,f'timing-{ri}/'+('on' if enabled else 'off'),config(out,enabled,'timing'))
    elif phase=='profile':
        for split in (False,True):
            for enabled in (False,True):
                launch(out,('lookup-profile/' if split else 'profile/')+('on' if enabled else 'off'),config(out,enabled,'profile'),split=split)
    write(out/(phase+'-complete.json'),dict(complete=True))


def deploy(out):
    assert read(out/'completion.json')['complete']
    m=read(out/'manifest.json');b=read(out/'build-manifest.json')
    assert sha(REPO/CPP)==m['sourceAfterSHA256']
    source=out/'runtime/plugins/PathTracer.dll';destination=BUILD/'bin/Release/plugins/PathTracer.dll'
    before=sha(destination);expected=b['runtimeHashes']['runtime']['plugins/PathTracer.dll']
    assert sha(source)==expected
    assert before==m['baselineRuntimeHashes']['plugins/PathTracer.dll'],'Shared plugin changed since benchmark preparation'
    assert not (out/'deployment.json').exists()
    # Do not replace a plugin used by a running renderer.
    common.b.idle()
    shutil.copy2(destination,out/'source/deployed-before.dll');shutil.copy2(source,destination)
    assert sha(destination)==expected
    for name,h in m['sourceHashesBefore'].items():assert sha(REPO/name)==(m['sourceAfterSHA256'] if name==CPP else h),name
    shutil.copy2(__file__,out/Path(__file__).name)
    report=Path(__file__).with_name('report_fast_sa_view_cache.py');shutil.copy2(report,out/report.name)
    write(out/'deployment.json',dict(deployed=True,destination=str(destination),beforeSHA256=before,afterSHA256=expected,
        sourceSHA256=sha(REPO/CPP),productionOnly=True,privateOracleDeployed=False,
        controllerSHA256=sha(__file__),reportScriptSHA256=sha(report),
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print('DEPLOYED',expected,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','build','validation','timing','profile','deploy']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.action in ('prepare','build','deploy'): globals()[a.action](a.out.resolve())
    else:run(a.out.resolve(),a.action)

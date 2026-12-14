"""Short production timing check; reconstruct prior motion setup from its D: inputs."""
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import benchmark_temporal_profile_ts3a3 as original

out = Path(sys.argv[1])
read, write, sha = original.read, original.write, original.sha
assert (out/'benchmark-registration.json').exists()
assert not (out/'manifest.json').exists()
prior = read(original.PRIOR/'manifest.json')
runtime = out/'runtime'
runtime.mkdir()
for p in original.BUILD.iterdir():
    if p.is_file() and (p.suffix == '.dll' or p.name in ('Mogwai.exe', 'settings.json')):
        shutil.copy2(p, runtime/p.name)
for name in ('D3D12','shaders','python','pythondist','plugins','data','scripts','usd'):
    if (original.BUILD/name).exists():
        shutil.copytree(original.BUILD/name, runtime/name, ignore=original.IGNORE)
standard = Path('shaders/Rendering/Materials/StandardMaterialInstance.slang')
override = Path(prior['runtime'])/standard
assert 'PRIVATE STRICT LAMBERTIAN' in override.read_text()
shutil.copy2(override, runtime/standard)
for name in ('cornell_box.pyscene', 'calibration.json'):
    shutil.copy2(original.PRIOR/name, out/name)
for name in ('scratch','shader-cache','jobs','sources'):
    (out/name).mkdir()
c = read(original.PRIOR/'config.json')
c.update(scene=str(out/'cornell_box.pyscene'), dimensions=[1440,2560],
         poses=[original.pose(min(1.,max(0.,(f-15)/40)),prior['camera']) for f in range(64)],
         seeds=[27182819],phase='timing',variant='current-memory-optimizations')
c['options']['reSTIRPathTracingOptions'].update(useTemporalResampling=True, temporalUpdateForDynamicScene=False,useDecoupledShading=False)
c['options']['lightFieldOptions'].update(calibrationProfile=str(out/'calibration.json'),rounds=2,epiDirectSpatialRounds=1,
    epiNeighbors=3,spatialNeighbors=3,angularNeighbors=0,epiDirectViewRadius=4.,epiRowRadius=1,
    epiDirectResidualRadius=8.,epiDirectNominalRowMaskTile=0,interlacedReuseTarget='OwningChannel',
    temporalCameraMotion='General',temporalLookup='ReducedLattice',temporalLatticeMetric='SpatialAngular',
    temporalProfileRefinement=True,temporalSpatialSigma=3.,temporalAngularSigma=.5,temporalCandidates=1,
    neighborDiagnosticSamples=0,profileReuseStages=False,measureReuseSuccess=False,validateTransport=False,
    cacheTemporalViews=True,compactGeometryGate=True)
write(out/'config.json',c)
worker = Path(__file__).with_name('render_fast_sa_view_cache.py').read_text()
# Read back only after the trajectory, so an empty/broken render cannot look like a speedup.
worker = worker.replace("    save('completion.json',", "    rgb=np.ascontiguousarray(graph.get_output('PathTracer.color').to_numpy()[...,:3],dtype=np.float32)\n    assert rgb.shape==(2560,1440,3) and np.isfinite(rgb).all() and np.max(rgb)>0\n    np.save(job/'final-image.npy',rgb)\n    save('image-sanity.json',dict(finite=True,minimum=float(rgb.min()),maximum=float(rgb.max()),mean=float(rgb.mean()),nonzeroValues=int(np.count_nonzero(rgb))))\n    save('final-statistics.json',renderer.readLightFieldStatistics())\n    save('completion.json',", 1)
worker = worker.replace("save('cache-state.json',cache_state)\n    assert", "save('cache-state.json',cache_state)\n    assert cache_state['proceduralSingletonGroups']\n    assert cache_state['compactGeometryGateEnabled']\n    assert cache_state['groupStorageBytes']==11059200\n    assert cache_state['compatibilityHitBytes']==0\n    assert cache_state['geometryGateBytes']==176947200\n    assert", 1)
(out/'worker.py').write_text(worker)
shutil.copy2(__file__,out/Path(__file__).name)
shutil.copy2(original.__file__,out/'original-motion-controller.py')
sources = {}
for folder in ('Source/Modules/ReSTIRPathTracing','Source/RenderPasses/PathTracer'):
    shutil.copytree(original.REPO/folder,out/'sources'/folder,ignore=original.IGNORE)
    for p in (out/'sources'/folder).rglob('*'):
        if p.is_file(): sources[p.relative_to(out/'sources').as_posix()]=sha(p)
write(out/'manifest.json',dict(runtime=str(runtime),sourceCampaign=str(original.PRIOR),camera=prior['camera'],
    numpyPath=prior['numpyPath'],
    runtimeHashes={p.relative_to(runtime).as_posix():sha(p) for p in runtime.rglob('*') if p.is_file()},
    sourceHashes=sources,sceneSHA256=sha(out/'cornell_box.pyscene'),calibrationSHA256=sha(out/'calibration.json'),
    configSHA256=sha(out/'config.json'),workerSHA256=sha(out/'worker.py'),
    baseline=dict(medianMs=36.09315003268421,processMediansMs=[35.79134994652122,36.09315003268421,36.27724992111325],
      path='E:/Falcor9-Benchmarks/cornell-fast-sa-view-cache/20261208T234838599736Z',
      qualification='Previously recorded result; E: unavailable today. Configuration reconstructed using original controller and its original D: inputs; previous frozen runtime cannot be rechecked.'),
    timing='Two independent processes; >=2 seconds warmup, then 64-frame trajectory; median over moving frames16..55. CPU wall renderFrame+device.wait. Profiler, captures and statistics reads off during timed trajectory.',
    catalog='Allocation registered; refresh failed because E: absent, previous catalog preserved.'))
print('PREPARED',out,flush=True)
medians=[]
for repeat in range(2):
    gpu=original.idle()
    job=out/'jobs'/f'timing-{repeat+1}'
    job.mkdir();write(job/'settings.json',c)
    (job/'gpu-before.txt').write_text(gpu)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
    env.update(LF_POINT_RUN=str(out),LF_POINT_JOB=str(job),FALCOR_DEVMODE='0',
               TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1',LF_TEMPORAL_PROFILE_SPLIT='0')
    command=[str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12','--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
    write(job/'launch.json',dict(command=command,environmentOverrides={k:v for k,v in env.items() if k.startswith(('LF_','FALCOR_')) or k in ('TEMP','TMP','PYTHONDONTWRITEBYTECODE')}))
    print('RUNNING',repeat+1,flush=True);start=time.perf_counter()
    with (job/'process.log').open('w') as log:
        p=subprocess.run(command,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200,creationflags=subprocess.CREATE_NO_WINDOW)
    write(job/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
    assert p.returncode==0 and read(job/'completion.json')['complete'],job
    assert '(Error)' not in (job/'process.log').read_text(errors='replace'),job
    times=read(job/'timing.json')['samplesMs'];assert len(times)==40
    medians.append(statistics.median(times));print('MEDIAN_MS',medians[-1],flush=True)
result=dict(complete=True,processMediansMs=medians,medianMs=statistics.median(medians),previousMedianMs=36.09315003268421)
result.update(savedMs=result['previousMedianMs']-result['medianMs'],percentFaster=100*(1-result['medianMs']/result['previousMedianMs']))
write(out/'results.json',result);write(out/'completion.json',dict(complete=True,jobs=2,movingFrames=80,qualityComparison=False))
print(json.dumps(result),flush=True)

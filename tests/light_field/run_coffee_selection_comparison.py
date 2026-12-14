"""Falcor 9 CoffeeMaker: native static Hybrid, six selector cases and fresh 4096-spp PT."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import OpenEXR

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT.parent/'Reservoir-Splatting'
DEPLOY = ROOT/'build/windows-ninja-msvc/bin/Release'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path)
parser.add_argument('--resume', action='store_true')
args = parser.parse_args()
out = (args.output or ROOT/'build/lf-coffee-selection'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')).resolve()
out.mkdir(parents=True, exist_ok=args.resume)
print('OUTPUT',out,flush=True)

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def provenance():
    hashes = {}
    for folder, prefix in [('Source/Modules/ReSTIRPathTracing','ReSTIRPathTracing'),
                           ('Source/RenderPasses/PathTracer','RenderPasses/PathTracer')]:
        for source in (ROOT/folder).glob('*.slang'):
            deployed = DEPLOY/'shaders'/prefix/source.name
            assert sha(source) == sha(deployed), source
            hashes[str(source)] = sha(source)
    for name in ['Rendering/Materials/IsotropicGGX.slang','Rendering/Materials/BSDFs/SpecularMicrofacet.slang',
                 'Rendering/Materials/BSDFs/DiffuseSpecularBRDF.slang']:
        source = ROOT/'Source/Falcor'/name
        assert sha(source) == sha(DEPLOY/'shaders'/name), source
        hashes[str(source)] = sha(source)
    for file in ['Mogwai.exe','Falcor.dll','plugins/PathTracer.dll','plugins/AccumulatePass.dll']:
        hashes[str(DEPLOY/file)] = sha(DEPLOY/file)
    for source in (OLD/'data/ssat_scenes/CoffeeMaker').rglob('*'):
        if source.is_file() and '__pycache__' not in source.parts: hashes[str(source)] = sha(source)
    for rel in ['data/ssat_scenes/load_scene.py','data/ssat_scenes/presentation.py','data/ssat_scenes/lkg_go_presets.json',
                'tools/area_restir_lf/profile.py','tools/area_restir_lf/fast_primary_metrics.py','tools/area_restir_lf/interlaced_metrics.py',
                'tools/ssat/coffeemaker_hybrid_fast64.py','tools/ssat/coffeemaker_fast64_benchmark.py']:
        hashes[str(OLD/rel)] = sha(OLD/rel)
    return hashes

sys.path.insert(0,str(OLD/'tools'))
sys.path.insert(0,str(OLD/'tools/area_restir_lf'))
sys.path.insert(0,str(OLD/'data/ssat_scenes'))
from area_restir_lf.profile import derive_campaign_profile, validate_profile
from presentation import resolve_camera, camera_baseline
from fast_primary_metrics import PrimaryScorer

scene = OLD/'data/ssat_scenes/CoffeeMaker/CoffeeMaker.pyscene'
scene_data = json.loads(scene.with_name('scene.json').read_text())
camera = resolve_camera(scene_data, 'lkg_go')
convergence, spacing = camera_baseline(camera)
profile = derive_campaign_profile(json.loads((OLD/'data/area_restir_lf/looking_glass_go_18mm_reverse.json').read_text()),
    reverse_views=True, view_spacing=spacing, convergence_distance=convergence)
validate_profile(profile, verify_derived=True)
hashes = provenance()
if args.resume:
    assert hashes == json.loads((out/'provenance.json').read_text()), 'Inputs changed; use a fresh run'
    assert profile == json.loads((out/'calibration.json').read_text())
else:
    assert shutil.disk_usage(out).free > 3*1024**3
    save(out/'provenance.json', hashes)
    save(out/'calibration.json',profile)
    (out/'render.py').write_bytes((ROOT/'tests/light_field/render_selection_quality.py').read_bytes())
    (out/'runner.py').write_bytes(Path(__file__).read_bytes())
    (out/'git-state.txt').write_text(subprocess.check_output(['git','status','--short','--untracked-files=all'],cwd=ROOT,text=True))
    (out/'git-head.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True))

base = json.loads((ROOT/'build/lf-ssat-optimized/20260929T001936Z/PrunedRace-1round/configuration.json').read_text())['options']
for key in ['maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces']: base[key] = 6
base['useRussianRoulette'] = False
base['reSTIRPathTracingOptions'].update(shiftMapping='Hybrid', useTemporalResampling=False,
    shiftMappingSettings=dict(specularRoughnessThreshold=.25, nearFieldDistanceThreshold=.01))
base['lightFieldOptions'].update(calibrationProfile=str(out/'calibration.json'), convergenceDistance=convergence,
    ssatEnvelopeFixedProposal=False, validateTransport=False, angularRefill=False)
seeds = [100000+104729*i for i in range(8)]
manifest = dict(engine='Falcor 9', scene=str(scene), cameraPreset='lkg_go', expectedCamera=camera,
    convergenceDistance=convergence, viewSpacing=spacing, dimensions=[1440,2560], seeds=seeds,
    referenceSPP=4096, referenceSeed=20000000, staticCamera=True, repurposing=False, temporalReuse=False,
    sampling='Gaussian LF, six equal bounce limits, RR OFF; scene contains emissive geometry and no analytic lights',
    transport='Falcor 9 Hybrid; roughness 0.25, near-field threshold 0.01, remaining shift settings use Falcor defaults',
    timing='Six warmups, three synchronized frames, stage profiling ON, diagnostic atomics OFF',
    errorAggregation='Mean of eight independently scored raw single frames; no accumulation',
    product='full_frame_ms * (mean single-frame error)^2',
    referenceHarnesses=['tools/ssat/coffeemaker_hybrid_fast64.py','tools/ssat/coffeemaker_fast64_benchmark.py'],
    legacyCheckout='Read-only scene assets/camera/profile/scorer references. No old render executable or PT reference is reused.')
save(out/'manifest.json',manifest)
cases = [(method,rounds) for method in ['PrunedRace','Envelope','Disk16'] for rounds in [1,3]] + [('PT',1)]

def read_image(path):
    with OpenEXR.File(str(path)) as f: rgb = next(iter(f.channels().values())).pixels[...,:3].copy()
    assert rgb.shape == (2560,1440,3) and np.isfinite(rgb).all() and np.all(rgb >= 0) and np.any(rgb > 0), path
    return rgb

rows = []
for method, rounds in cases:
    name = 'PT' if method == 'PT' else f'{method}-{rounds}round'
    folder = out/name
    if not (args.resume and (folder/'completion.json').exists()):
        folder.mkdir(exist_ok=args.resume)
        options = copy.deepcopy(base)
        lf = options['lightFieldOptions']
        lf.update(rounds=rounds,measureReuseSuccess=method=='Envelope')
        if method in ['PrunedRace','Envelope']:
            lf.update(neighbors='JointSpatioAngular',jointPoolBuilder='SSAT',jointNeighborSelection='Weighted',
                ssatSampler=method,spatialNeighbors=3,angularNeighbors=3,ssatGatherRadius=1,ssatSpatialSigma=3.,ssatAngularSigma=.5)
            mode = 'Weighted'
        else:
            lf.update(neighbors='None' if method=='PT' else 'RandomScreenDisk',jointPoolBuilder='Indexed',
                jointNeighborSelection='RankedPool',ssatSampler='Race',spatialNeighbors=6,angularNeighbors=0,spatialRadius=16.)
            mode = 'PT' if method=='PT' else 'RankedPool'
        settings = dict(baseConfiguration=dict(options=options,dimensions=[1440,2560],scene=str(scene)),
            mode=mode,rounds=rounds,seeds=seeds,referenceSPP=4096,referenceSeed=20000000,
            qualityProfile=method!='PT',timingPhases=['static'])
        save(folder/'settings.json',settings)
        env = {k:v for k,v in os.environ.items() if not k.startswith('LF_')}
        env.update(LF_QUALITY_OUTPUT=str(folder),LF_QUALITY_SETTINGS=str(folder/'settings.json'),
            SSAT_SCENE_CAMERA='lkg_go',PYTHONDONTWRITEBYTECODE='1')
        print('START',name,flush=True)
        start=time.perf_counter()
        with (folder/'process.log').open('w') as log:
            result=subprocess.run([str(DEPLOY/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(out/'render.py')],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
        save(folder/'process-result.json',dict(exitCode=result.returncode,processReaped=True,seconds=time.perf_counter()-start))
        assert result.returncode == 0 and json.loads((folder/'completion.json').read_text())['complete'], folder/'process.log'
    config=json.loads((folder/'configuration.json').read_text())
    actual_camera=config['camera']
    for field in ['position','target','up']: assert np.allclose(actual_camera[field],camera[field],rtol=0,atol=1e-6)
    assert abs(math.degrees(2*math.atan(actual_camera['frameHeight']/(2*actual_camera['focalLength'])))-35) < 1e-4
    effective=json.loads((folder/'effective-properties.json').read_text())
    assert effective['reSTIRPathTracingOptions']['shiftMapping']=='Hybrid',effective['reSTIRPathTracingOptions']
    assert effective['useRussianRoulette'] is False and effective['maxSurfaceBounces']==6
    assert effective['useReSTIRPT'] == (method!='PT')
    if method=='PT':
        read_image(next(folder.glob('pt-4096spp.*.exr')))
    else:
        assert len(list(folder.glob('sample-*.exr')))==8
        samples=json.loads((folder/'samples.json').read_text())
        for item in samples:
            st=item['statistics']
            assert st['freshPaths']==st['targets']==11059200 and st['anchorShifts']==st['temporalDomains']==0
            if method=='Envelope': assert st['ssatEnvelopeBoundViolations']==0,st
        timings=json.loads((folder/'timings.json').read_text())['static']
        assert timings['cameraStart']==timings['cameraEnd']
        row=dict(method=method,rounds=rounds,fullFrameMs=float(np.mean(timings['wallSamplesMs'])),
            wallSamplesMs=timings['wallSamplesMs'],gpuEvents={k:float(np.mean(v['records'])) for k,v in timings['profiler']['events'].items() if k.endswith('/gpu_time')},
            statistics=samples[0]['statistics'])
        rows.append(row)
        save(out/'timing-summary.json',rows)
        print('TIMING',method,rounds,row['fullFrameMs'],flush=True)
    assert provenance()==hashes,'Source/deployed inputs changed during benchmark'
    print('COMPLETE',name,flush=True)

reference_path=next((out/'PT').glob('pt-4096spp.*.exr'))
ref=read_image(reference_path)
half=read_image(next((out/'PT').glob('pt-2048spp.*.exr')))
scorer=PrimaryScorer(ref)
manifest.update(reference=str(reference_path),referenceSHA256=sha(reference_path),metricProtocol=scorer.metadata,
    referenceNoiseEstimate=scorer(half),referenceNoiseNote='Difference of 2048-spp prefix and 4096-spp full mean estimates full-reference noise under independent equal-variance sampling; not subtracted.')
save(out/'manifest.json',manifest)
for row in rows:
    folder=out/f"{row['method']}-{row['rounds']}round"
    values=[]; half_values=[]
    half_scorer=PrimaryScorer(half)
    for i,seed in enumerate(seeds):
        path=next(folder.glob(f'sample-{i:02d}.*.exr'))
        rgb=read_image(path)
        values.append(dict(seed=seed,sha256=sha(path),**scorer(rgb)))
        half_values.append(half_scorer(rgb))
    keys=['mape_subpixel','rmse_subpixel','relrmse_subpixel']
    row['metrics']={k:dict(mean=float(np.mean([v[k] for v in values])),standardError=float(np.std([v[k] for v in values],ddof=1)/np.sqrt(8))) for k in keys}
    row['halfReferenceSensitivity']={k:float(np.mean([v[k] for v in half_values])) for k in keys}
    row['perSeed']=values
    row['timeErrorSquared']={k:row['fullFrameMs']*row['metrics'][k]['mean']**2 for k in keys}
    row['timeMeanSquaredError']={k:row['fullFrameMs']*float(np.mean([v[k]**2 for v in values])) for k in keys}
    save(out/'results.json',dict(manifest=manifest,rows=rows))
    print('SCORED',row['method'],row['rounds'],json.dumps(row['metrics']),flush=True)
assert provenance()==hashes
save(out/'complete.json',dict(complete=True,cases=6,referenceSPP=4096,independentSeeds=8))
print('DONE',out,flush=True)

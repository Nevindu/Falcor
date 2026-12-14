"""Reproducible Cornell Profile/SpatialAngular general-motion TS3A3 comparison."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

REPO = Path(__file__).resolve().parents[2]
BUILD = REPO / 'build/windows-ninja-msvc/bin/Release'
PRIOR = Path('D:/Falcor9-Benchmarks/cornell-nominal-band-sweep-rect/20261112T155921945476Z')
WORKER = Path(__file__).with_name('render_temporal_profile_ts3a3.py')
ARMS = ('profile-refined', 'profile-exhaustive', 'spatial-angular')
SEEDS = [27182819 + 104729*i for i in range(8)]
CHECKPOINTS = [24, 36, 48, 55, 63]
REFERENCE_FRAMES = [24, 36, 48, 55]
IGNORE = shutil.ignore_patterns('*.log', '*.pdb', '*.lib', '*.exp', '*.pyc', '__pycache__', '.shadercache', '*.obj')


def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, value): Path(p).write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def pose(t, initial):
    # Fixed-intrinsics six-degree-of-freedom motion, in world-space meters.
    y, p, r = [math.radians(v*t) for v in (1.2, -.8, 1.5)]
    def rotate(v):
        x, a, z = v
        x, a = math.cos(r)*x-math.sin(r)*a, math.sin(r)*x+math.cos(r)*a
        a, z = math.cos(p)*a-math.sin(p)*z, math.sin(p)*a+math.cos(p)*z
        return [math.cos(y)*x+math.sin(y)*z, a, -math.sin(y)*x+math.cos(y)*z]
    origin = [initial['position'][i]+t*d for i,d in enumerate((.030,.020,-.025))]
    f = rotate([initial['target'][i]-initial['position'][i] for i in range(3)])
    return dict(position=origin, target=[origin[i]+f[i] for i in range(3)], up=rotate(initial['up']),
                progress=t, translationMeters=[.030*t,.020*t,-.025*t], yawPitchRollDegrees=[1.2*t,-.8*t,1.5*t])


def prepare(out):
    assert (out/'benchmark-registration.json').exists()
    assert out.drive.lower() == 'e:', 'E: explicitly approved for this campaign only'
    assert not (out/'manifest.json').exists(), 'Already prepared; inspect before changing'
    assert shutil.disk_usage(out).free > 30*2**30
    prior = read(PRIOR/'manifest.json')
    runtime = out/'runtime'
    runtime.mkdir()
    for p in BUILD.iterdir():
        if p.is_file() and (p.suffix == '.dll' or p.name in ('Mogwai.exe','FalcorTest.exe','settings.json')):
            shutil.copy2(p, runtime/p.name)
    for name in ('D3D12','shaders','python','pythondist','plugins','data','scripts','usd'):
        if (BUILD/name).exists(): shutil.copytree(BUILD/name, runtime/name, ignore=IGNORE)
    standard = Path('shaders/Rendering/Materials/StandardMaterialInstance.slang')
    override = Path(prior['runtime'])/standard
    assert 'PRIVATE STRICT LAMBERTIAN' in override.read_text()
    shutil.copy2(override, runtime/standard)
    for name in ('cornell_box.pyscene','calibration.json'):
        shutil.copy2(PRIOR/name, out/name)
    shutil.copy2(PRIOR/'manifest.json', out/'prior-manifest.json')
    shutil.copy2(WORKER, out/'worker.py')
    shutil.copy2(__file__, out/Path(__file__).name)
    shutil.copytree(prior['numpyPath'], out/'numpy310', ignore=IGNORE)
    for name in ('scratch','shader-cache','jobs','sources'): (out/name).mkdir()
    sources = {}
    for folder in ('Source/Modules/ReSTIRPathTracing','Source/RenderPasses/PathTracer','Source/Tools/FalcorTest/Tests/Rendering'):
        dest = out/'sources'/folder
        shutil.copytree(REPO/folder, dest, ignore=IGNORE)
        for p in dest.rglob('*'):
            if p.is_file(): sources[p.relative_to(out/'sources').as_posix()] = sha(p)
    config = read(PRIOR/'config.json')
    config.update(scene=str(out/'cornell_box.pyscene'), dimensions=[1440,2560])
    o = config['options']; lf = o['lightFieldOptions']; restir = o['reSTIRPathTracingOptions']
    restir.update(useTemporalResampling=True, temporalUpdateForDynamicScene=False, useDecoupledShading=False)
    lf.update(calibrationProfile=str(out/'calibration.json'), rounds=2, epiDirectSpatialRounds=1,
        epiNeighbors=3, spatialNeighbors=3, angularNeighbors=0, epiDirectViewRadius=4., epiRowRadius=1,
        epiDirectResidualRadius=8., epiDirectNominalRowMaskTile=0, interlacedReuseTarget='OwningChannel',
        temporalCameraMotion='General', temporalLookup='ReducedLattice', temporalLatticeMetric='Profile',
        temporalProfileRefinement=True, temporalSpatialSigma=3., temporalAngularSigma=.5,
        temporalCandidates=1, neighborDiagnosticSamples=0, profileReuseStages=False,
        measureReuseSuccess=False, validateTransport=False)
    poses = [pose(min(1.,max(0.,(f-15)/40)), prior['camera']) for f in range(64)]
    config.update(poses=poses, timingFrames=list(range(16,56)), checkpoints=CHECKPOINTS, seeds=SEEDS)
    write(out/'config.json', config)
    hashes = {p.relative_to(runtime).as_posix():sha(p) for p in runtime.rglob('*') if p.is_file()}
    manifest = dict(runtime=str(runtime), runtimeHashes=hashes, sourceHashes=sources,
        sourceCampaign=str(PRIOR), camera=prior['camera'], numpyPath=str(out/'numpy310'),
        numpyHashes={p.relative_to(out/'numpy310').as_posix():sha(p) for p in (out/'numpy310').rglob('*') if p.is_file()},
        sceneSHA256=sha(out/'cornell_box.pyscene'), calibrationSHA256=sha(out/'calibration.json'),
        configSHA256=sha(out/'config.json'), workerSHA256=sha(out/'worker.py'),
        materialOverride=dict(source=str(override),sha256=sha(override),purpose='Preserve established Cornell emission-only light'),
        build='Release; _CL_=/Z7 and _LINK_=/DEBUG:NONE process-local PDB-manager workaround',
        integrationChanges=['Allow matching three-slot nominal rank-tile spatial prefix',
            'Full-sampling OwningChannel first spatial round reads temporal bank after T, as RGB already did'],
        storageAuthorization='User explicitly approved E: for this run because D: was nearly full')
    write(out/'manifest.json', manifest)
    write(out/'protocol.json', dict(arms={
        ARMS[0]:'ReducedLattice Profile with quantization-aware refinement, 96-check cap',
        ARMS[1]:'Exhaustive Profile, same finite search window and score',
        ARMS[2]:'ReducedLattice SpatialAngular, original <=12 candidates, sigma_s=3 logical pixels, sigma_v=0.5 views'},
        scene='Established fully diffuse Falcor Cornell with emission-only ceiling light',
        representation='Native 1440x2560, Point DiscreteNominal, 66 views, 18.409167 mm/view; full sampling, OwningChannel',
        schedule='T -> S3 -> A3, one initial tree per physical subpixel; Hybrid, six bounces, history cap 20',
        spatial='S3 SameViewRect +/-116 horizontal subpixel addresses, +/-37 rows; A3 nominal rank tiles +/-4 views, +/-1 row, +/-8 logical pixels',
        gating='Normal/depth gates, no refill', lighting='Separate camera-visible emission; DI reused; RTXDI off',
        motion='64 frames: 0..15 stationary warmup, 16..55 combined xyz translation + yaw/pitch/roll, 56..63 hold. Fixed intrinsics, static scene.',
        seeds=SEEDS, checkpoints=CHECKPOINTS, referenceFrames=REFERENCE_FRAMES,
        reference='Two independent 2048-SPP PT halves per distinct measured pose (4096 combined); frame 63 shares pose/reference 55. Same camera/materials/light transport, no reuse.',
        quality='Linear native interlaced RGB. RMSE, global normalized RMSE and pixelwise relative RMSE with epsilon=0.01*mean(reference). Eight paired seed trajectories; no image accumulation or denoising.',
        timing='Three independent processes/arm in rotating arm order; >=8 frames/2s preconditioning then identical 64-frame trajectory. Median of process medians over 40 moving frames. CPU wall renderFrame+device.wait, profiler/captures/statistics off. Pose/seed assignment and disk IO excluded.',
        limitations='One scene, one six-DOF trajectory, fixed intrinsics and static geometry; SpatialAngular is the current fast implementation, not its exhaustive oracle.'))
    print('PREPARED', out, flush=True)


def idle():
    processes = subprocess.check_output(['powershell','-NoProfile','-Command',
        "@(Get-Process Mogwai,FalcorTest,LightFieldStudio -ErrorAction SilentlyContinue).Id"],text=True)
    assert not processes.strip(), 'Another renderer is active; do not interrupt it'
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True)
    assert all(float(line.split(',')[-3]) <= 10 for line in raw.strip().splitlines()), raw
    return raw


def settings(out, arm, phase):
    c = copy.deepcopy(read(out/'config.json'))
    c.update(arm=arm, phase=phase)
    lf = c['options']['lightFieldOptions']
    lf.update(temporalLookup='Exhaustive' if arm == ARMS[1] else 'ReducedLattice',
        temporalLatticeMetric='SpatialAngular' if arm == ARMS[2] else 'Profile')
    if phase in ('timing','diagnostics','profile','validation'): c['seeds'] = [SEEDS[0]]
    if phase == 'timing': c['checkpoints'] = []
    if phase == 'validation':
        # Preserve native calibration: independent translations, then combined rotations.
        base = copy.deepcopy(c['poses'][0]); poses = [base, copy.deepcopy(base)]
        for axis in range(3):
            p = copy.deepcopy(base)
            for key in ('position','target'): p[key][axis] += .001
            poses.append(p)
        for progress in (.1,.2,.3): poses.append(pose(progress, read(out/'manifest.json')['camera']))
        c['poses'] = poses; c['checkpoints'] = list(range(len(poses)))
    if phase == 'diagnostics': c['checkpoints'] = [0,1,15,16,24,36,48,55,63]
    if phase == 'profile': lf['profileReuseStages'] = True
    if phase == 'reference':
        o = c['options']; o.update(useReSTIRPT=False,samplesPerPixel=64)
        o['reSTIRPathTracingOptions']['useTemporalResampling'] = False
        lf.update(neighbors='None',rounds=1,epiDirectSpatialRounds=0,epiDirectNominal=False,
            epiDirectNominalRankTiles=False,jointPoolBuilder='Analytic',jointNeighborSelection='RankedPool',
            randomDiskSampling='Distinct',randomDiskGeometry='None',epiGeometryGate=False,separatePrimaryEmission=False)
    return c


def launch(out, label, c):
    folder = out/'jobs'/label
    if (folder/'completion.json').exists():
        assert read(folder/'settings.json') == c
        assert read(folder/'process-result.json')['code'] == 0
        return folder
    assert not folder.exists(), 'Inspect incomplete job before resuming: '+str(folder)
    before = idle()
    folder.mkdir(parents=True)
    write(folder/'settings.json', c)
    (folder/'gpu-before.txt').write_text(before)
    manifest = read(out/'manifest.json')
    assert sha(out/'worker.py') == manifest['workerSHA256']
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
    env.update(LF_PROFILE_CAMPAIGN=str(out),LF_PROFILE_JOB=str(folder),FALCOR_DEVMODE='0',
        TEMP=str(out/'scratch'),TMP=str(out/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    command = [str(out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12',
        '--shadercache',str(out/'shader-cache'),'--script',str(out/'worker.py')]
    write(folder/'launch.json',dict(command=command,cwd=str(out),environmentOverrides={k:env[k] for k in ('LF_PROFILE_CAMPAIGN','LF_PROFILE_JOB','FALCOR_DEVMODE','TEMP','TMP','PYTHONDONTWRITEBYTECODE')}))
    write(out/'progress.json',dict(active=label,completed=False))
    print('RUNNING',label,flush=True)
    start = time.perf_counter()
    with (folder/'process.log').open('w') as log:
        p = subprocess.run(command,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,
            timeout=14400,creationflags=subprocess.CREATE_NO_WINDOW)
    write(folder/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
    assert p.returncode == 0 and (folder/'completion.json').exists(), folder
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace'), folder
    print('FINISHED',label,round(time.perf_counter()-start,2),'seconds',flush=True)
    return folder


def run(out, phase):
    if phase == 'timing':
        for repeat in range(3):
            for j in range(3):
                arm=ARMS[(j+repeat)%3]
                launch(out,f'timing-{repeat}/{arm}',settings(out,arm,phase))
    elif phase == 'reference':
        for frame in REFERENCE_FRAMES:
            for half in range(2):
                c = settings(out,'pt',phase); c['referenceFrame'] = frame
                c['seeds'] = [600000000 + 100000000*half + 1000000*frame + 7919*i for i in range(32)]
                launch(out,f'reference-{frame}-{half}',c)
    else:
        for arm in ARMS: launch(out,f'{phase}/{arm}',settings(out,arm,phase))
    write(out/(phase+'-complete.json'),dict(complete=True,phase=phase,arms=list(ARMS) if phase!='reference' else ['pt']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare','validation','quality','timing','diagnostics','profile','reference'])
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    if args.action == 'prepare': prepare(out)
    else: run(out,args.action)

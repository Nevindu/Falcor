"""Storage-light nominal EPI sweep. Preparing/planning never launches the renderer.

The renderer worker imports this module too (Python 3.10 compatible).
"""
from pathlib import Path
from dataclasses import dataclass, asdict
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2] if Path(__file__).parent.name == 'light_field' else None
PRIOR = Path('D:/Falcor9-Benchmarks/epi-nominal-row-culling/20261112T141416774979Z')
REFERENCE = Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-nominal-csr/20261112T014951474342Z/reference-16384.npy')
REFERENCE_SHA = '0b951f844ba2c067c933771e5b79e43aab0303a09e8caf71381ab291e4fef306'
METRICS = ('RMSE', 'relRMSE', 'MAPE')
SEEDS = [27182819 + 104729 * i for i in range(2)]
HOLDOUT = [73000001 + 15485863 * i for i in range(8)]
VIEWS = (0, 1, 2, 4, 8, 16)
ROWS = (0, 1, 2, 4, 8, 20)
RESIDUALS = (1/3, 2/3, 1, 2, 4, 8, 16)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Band:
    views: int
    rows: int
    residual: float
    mask: int = 0

    def __post_init__(self):
        if not (isinstance(self.views, int) and 0 <= self.views <= 16 and
                isinstance(self.rows, int) and 0 <= self.rows <= 20 and
                math.isfinite(self.residual) and 0 <= self.residual <= 256 and self.mask in (0, 4, 8)):
            raise ValueError('Unsupported band')

    @property
    def id(self):
        return f'v{self.views}-y{self.rows}-r{self.residual:.9g}-m{self.mask}'

    @property
    def variant(self):
        return f'm{self.mask}-' + ('stream' if self.views > 4 or self.rows > 1 or self.mask else 'small')


def grid():
    # Frozen execution policy, not a claim that this is the fastest crossover.
    # A pilot can compare both paths; do not change policy inside a resumed run.
    return [Band(v, y, r, 4 if y > 1 and r <= 2 else 0)
            for v, y, r in itertools.product(VIEWS, ROWS, RESIDUALS)]


def options_for(config, band):
    result = json.loads(json.dumps(config['options']))
    result['lightFieldOptions'].update(epiDirectViewRadius=band.views, epiRowRadius=band.rows,
        epiDirectResidualRadius=band.residual, epiDirectNominalRowMaskTile=band.mask,
        neighborDiagnosticSamples=0, measureReuseSuccess=False, profileReuseStages=False)
    return result


def population_cube(view_map, target, guide, view_radii=VIEWS, row_radii=ROWS, residuals=RESIDUALS):
    """Exact staged-FP32 residual histogram, prefix-summed over all grid bands.

    This counts the ungated eligible set. It does not predict shifted-path quality.
    Saved guides must belong to this same nominal camera/calibration/scene.
    """
    import numpy as np
    height,stride=view_map.shape; y,n=divmod(int(target),stride)
    if not (0<=y<height and 0<=n<stride):raise ValueError('Target outside panel')
    dims=(len(view_radii),len(row_radii),len(residuals)); cube=np.zeros(dims,dtype=np.int64)
    g=np.asarray(guide,dtype=np.float32)
    with np.errstate(all='ignore'):
        h=np.float32(3)*g[3]
        if not np.isfinite(g).all() or not np.isfinite(h):return cube
        ys=np.arange(max(0,y-max(row_radii)),min(height,y+max(row_radii)+1))
        delta=view_map[ys].astype(np.int32)-int(view_map[y,n])
        dx=np.float32(np.arange(stride,dtype='f4')-g[0])
        shift=np.float32(h*delta.astype('f4'))
        residual=np.float32(dx[None,:]-shift)
        vi=np.searchsorted(view_radii,abs(delta))
        ri=np.broadcast_to(np.searchsorted(row_radii,abs(ys-y))[:,None],delta.shape)
        xi=np.searchsorted(np.asarray(residuals,dtype='f4')*np.float32(3),abs(residual))
        valid=np.isfinite(shift)&np.isfinite(residual)&(vi<dims[0])&(ri<dims[1])&(xi<dims[2])
        valid[ys==y,n]=False
        bins=(vi*dims[1]+ri)*dims[2]+xi
        cube=np.bincount(bins[valid],minlength=math.prod(dims)).reshape(dims)
    return cube.cumsum(0).cumsum(1).cumsum(2)


def population_replay(out, samples_path, views_path, count=256):
    import numpy as np
    manifest=verify(out)
    # Same scene/configuration as the sweep; allow only band/mask/instrumentation differences.
    sample_config=read(Path(samples_path).parent/'settings.json'); check_config(sample_config)
    current=read(out/'config.json')
    if digest(sample_config['scene'])!=digest(current['scene']):raise ValueError('Guide scene differs')
    if digest(sample_config['options']['lightFieldOptions']['calibrationProfile'])!=digest(current['options']['lightFieldOptions']['calibrationProfile']):
        raise ValueError('Guide calibration differs')
    baseline=sample_config['options']; expected=current['options']
    ignored={'fixedSeed','epiDirectViewRadius','epiRowRadius','epiDirectResidualRadius','epiDirectNominalRowMaskTile',
        'neighborDiagnosticSamples','measureReuseSuccess','profileReuseStages','calibrationProfile'}
    def strip(x):return {k:strip(v) if isinstance(v,dict) else v for k,v in x.items() if k not in ignored}
    if strip(baseline)!=strip(expected):raise ValueError('Guide rendering settings differ')
    meta=read(samples_path)[0]['neighbors']
    guide_path=Path(meta['path']+'.epi-guide.f32')
    guides=np.fromfile(guide_path,'<f4').reshape(-1,4)
    views=np.fromfile(views_path,'u1')[:11059200].reshape(2560,4320)
    ids=np.linspace(0,len(guides)-1,min(count,len(guides)),dtype=int)
    targets=ids*meta['sampleStride']
    # Verify supplied map ownership against every valid sampled saved nominal guide.
    valid=np.isfinite(guides[ids]).all(1)
    if not np.array_equal(guides[ids[valid],2],views.ravel()[targets[valid]].astype('f4')-np.float32(32.5)):
        raise ValueError('Camera map does not agree with saved nominal guides')
    cubes=np.stack([population_cube(views,t,guides[i]) for i,t in zip(ids,targets)])
    rows=[]
    for a,v in enumerate(VIEWS):
        for b,y in enumerate(ROWS):
            for c,r in enumerate(RESIDUALS):
                values=cubes[:,a,b,c]
                rows.append(dict(views=v,rows=y,residual=r,meanPopulation=float(values.mean()),
                    percentiles=np.quantile(values,[0,.1,.5,.9,1]).tolist(),
                    fractionBelowSix=float(np.mean(values<6)),meanProposed=float(np.minimum(values,6).mean())))
    write(out/'population.json',dict(manifestID=identity(manifest),rows=rows,sampleCount=len(ids),
        sources={str(p):digest(p) for p in (Path(samples_path),guide_path,Path(views_path))},
        note='CPU saved-guide replay; no geometry gates, shifts or renders. Counts do not establish image quality.'))
    print('Population replay complete:',len(rows),'bands,',len(ids),'targets')


def check_config(config):
    o = config['options']; lf = o['lightFieldOptions']; restir = o['reSTIRPathTracingOptions']
    required = dict(representation='DirectInterlaced', interlacedViewMode='DiscreteNominal', filter='Point',
        repurposing=False, epiDirectNominal=True, epiDirectNominalRankTiles=True, rounds=3,
        epiDirectSpatialRounds=2, spatialNeighbors=6, epiNeighbors=6,
        randomDiskGeometry='SingleView', epiGeometryGate=True, epiScoreMode='Uniform',
        separatePrimaryEmission=True, interlacedReuseTarget='LuminanceRGB', reuseSchedule='Direct')
    if config['dimensions'] != [1440, 2560] or any(lf.get(k) != v for k, v in required.items()):
        raise ValueError('Configuration does not match the frozen nominal diffuse Cornell SSA control')
    if lf.get('randomDiskSampling') not in ('SameViewTableR10','SameViewRect'):
        raise ValueError('Unsupported spatial selector')
    if lf['randomDiskSampling']=='SameViewRect' and (lf.get('sameViewRectRadiusN')!=116 or lf.get('sameViewRectRadiusY')!=37):
        raise ValueError('Expected the validated rectangle: +/-116 subpixel addresses, +/-37 rows')
    if o['samplesPerPixel'] != 1 or not o['useReSTIRPT'] or o['useRTXDI'] or restir['useTemporalResampling']:
        raise ValueError('Expected one tree, no temporal reuse/RTXDI')
    if not restir['sampleDI'] or restir['shiftMapping'] != 'Hybrid':
        raise ValueError('Expected Hybrid shifts and DI reused')
    if any(o[k] != 6 for k in ('maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces')):
        raise ValueError('Expected six bounce limits')


def score(image, reference, block_rows=128):
    """Full physical RGB, float64 sums. No output conversion to luminance."""
    import numpy as np
    if image.shape[:2] != reference.shape[:2] or image.ndim != 3 or reference.shape[2] != 3 or image.shape[2] < 3:
        raise ValueError('Unexpected image/reference shape')
    epsilon = .01 * float(np.mean(reference, dtype=np.float64))
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Invalid reference mean')
    totals = np.zeros(3, dtype=np.float64)
    h = hashlib.sha256()
    for start in range(0, image.shape[0], block_rows):
        a = np.ascontiguousarray(image[start:start+block_rows, :, :3], dtype='<f4')
        b = np.asarray(reference[start:start+block_rows], dtype=np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b + epsilon <= 0):
            raise ValueError('Nonfinite output or invalid reference denominator')
        h.update(a.tobytes())
        delta = a.astype(np.float64) - b
        relative = delta / (b + epsilon)
        totals += [np.sum(delta*delta), np.sum(relative*relative), np.sum(abs(relative))]
    totals /= reference.size
    return dict(RMSE=float(np.sqrt(totals[0])), relRMSE=float(np.sqrt(totals[1])),
                MAPE=float(totals[2]), rgbSHA256=h.hexdigest(), epsilon=epsilon)


class Store:
    """One SQLite file: atomic per-measurement commits, no image/result-file explosion."""
    def __init__(self, path, manifest_id):
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS results (job TEXT PRIMARY KEY, body TEXT NOT NULL)')
        old = self.db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
        if old and old[0] != manifest_id:
            self.close()
            raise ValueError('Manifest mismatch: refusing to mix evidence')
        self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('manifest',?)", (manifest_id,))
        self.db.commit()

    def get(self, job):
        row = self.db.execute('SELECT body FROM results WHERE job=?', (job,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, job, body):
        data = json.dumps(body, sort_keys=True, allow_nan=False)
        with self.db:
            old = self.get(job)
            if old is not None and old != body:
                raise ValueError('Refusing to overwrite a completed measurement: ' + job)
            self.db.execute('INSERT OR IGNORE INTO results VALUES (?,?)', (job, data))

    def all(self):
        return [json.loads(x[0]) for x in self.db.execute('SELECT body FROM results ORDER BY job')]

    def close(self):
        self.db.close()


def inside_d(out):
    out = Path(out).resolve()
    if out.drive.upper() != 'D:':
        raise ValueError('This campaign must be allocated on D:')
    if not (out / 'benchmark.json').exists() and not (out / 'registration.json').exists():
        # Allocator versions differ; the parent/root catalog remains authoritative.
        if not out.is_dir() or out.parent.parent != Path('D:/Falcor9-Benchmarks'):
            raise ValueError('Use benchmarks/manage.py allocate first')
    return out


def allocated_bytes(root):
    # D: uses large allocation units; logical sizes badly understate tiny-file cost.
    import ctypes
    from ctypes import wintypes
    sector = wintypes.DWORD(); bps = wintypes.DWORD(); free = wintypes.DWORD(); total = wintypes.DWORD()
    ok = ctypes.windll.kernel32.GetDiskFreeSpaceW(str(Path(root).anchor), ctypes.byref(sector),
        ctypes.byref(bps), ctypes.byref(free), ctypes.byref(total))
    if not ok:
        raise OSError('Cannot determine filesystem allocation size')
    unit = sector.value * bps.value
    return sum(((p.stat().st_size + unit - 1)//unit)*unit for p in Path(root).rglob('*') if p.is_file())


def check_space(out, minimum_free=8*2**30, maximum_run=6*2**30):
    if shutil.disk_usage(out).free < minimum_free:
        raise RuntimeError('Free-space reserve reached; resumable stop')
    used = allocated_bytes(out)
    if used > maximum_run:
        raise RuntimeError('Campaign allocation budget reached; resumable stop')
    return used


def tree_hashes(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and '.shadercache' not in p.parts and p.suffix.lower() not in ('.log', '.pyc')}


def prepare(out, source_runtime, deploy, numpy_path):
    out = inside_d(out)
    if (out/'manifest.json').exists():
        verify(out); print('Already prepared:', out); return
    if (out/'runtime').exists():
        raise RuntimeError('Partial preparation exists; inspect before preparing again')
    check_space(out)
    config = read(PRIOR/'wide4/mask4/quality/settings.json')
    check_config(config)
    if digest(REFERENCE) != REFERENCE_SHA:
        raise ValueError('Reference hash differs')
    for name in ('cornell_box.pyscene', 'calibration.json'):
        shutil.copy2(PRIOR/name, out/name)
    config['scene'] = str(out/'cornell_box.pyscene')
    config['options']['lightFieldOptions']['calibrationProfile'] = str(out/'calibration.json')
    for name in ('seeds', 'phase', 'variant', 'validationCapture'):
        config.pop(name, None)
    write(out/'config.json', config)
    # One private immutable runtime for the entire campaign. Keep the verified diffuse emitter shader.
    ignore = shutil.ignore_patterns('*.log','*.pdb','*.lib','*.exp','*.ilk','*.pyc','__pycache__','.shadercache')
    shutil.copytree(source_runtime, out/'runtime', ignore=ignore)
    for rel in ('Falcor.dll', 'FalcorTest.exe', 'plugins/PathTracer.dll'):
        shutil.copy2(Path(deploy)/rel, out/'runtime'/rel)
    for name in ('nominal_band_sweep.py', 'render_nominal_band_sweep.py'):
        shutil.copy2(Path(__file__).parent/name, out/name)
    plan = dict(bands=[asdict(b) for b in grid()], screenSeeds=SEEDS, holdoutSeeds=HOLDOUT,
        maskPolicy='mask4 when row radius>1 and residual<=2px; otherwise mask0. Provisional crossover, frozen for this run.',
        screenTiming=dict(warmup=8, trials=8, repetitions=1),
        confirmTiming=dict(warmup=24, trials=16, repetitions=3),
        preconditioningSeconds=2, freeReserveBytes=8*2**30, allocationLimitBytes=6*2**30,
        retainImages=False, referenceNoise='16384-SPP nominal reference; estimated RMSE noise 0.0038263254',
        metrics='Physical RGB float64 reductions; epsilon=.01*mean(reference); no luminance conversion',
        timeError='ms*(mean per-seed error)^2; ms*mean(per-seed error^2) separately',
        pending=['GPU hot-update/fresh-pass image parity and readback validation','Pilot timing/mask crossover','Full sweep'],
        noPTRenders=True)
    write(out/'plan.json', plan)
    source_paths = [ROOT/'Source/Modules/ReSTIRPathTracing'/n for n in ('LightField.h','LightField.cpp')]
    source_paths += [ROOT/'Source/RenderPasses/PathTracer'/n for n in ('PathTracer.h','PathTracer.cpp')]
    source_paths += [ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LightFieldTests.cpp']
    source_paths += [ROOT/'Source/Modules/ReSTIRPathTracing'/n for n in ('ReSTIRPathTracing.h','ReSTIRPathTracingLF.cpp')]
    for p in source_paths:
        target = out/'source'/p.relative_to(ROOT); target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p,target)
    # Existing host-side OpenEXR dependency is used only to establish readback controls.
    sys.path.insert(0,str(ROOT.parent/'output/joint-validation-deps'))
    import OpenEXR
    import numpy as np
    reference=np.load(REFERENCE,mmap_mode='r'); controls={}
    for v in (4,16):
        samples=read(PRIOR/f'wide{v}/mask4/quality/samples.json')
        row=next(x for x in samples if x['seed']==SEEDS[0])
        image_path=PRIOR/f'wide{v}/mask4/quality'/row['image']
        with OpenEXR.File(str(image_path)) as f:
            ch=f.channels(); rgb=ch.get('RGB',ch.get('RGBA'))
            image=rgb.pixels[...,:3].copy() if rgb is not None else np.stack([ch[c].pixels for c in 'RGB'],-1)
        metrics=score(image,reference)
        controls[Band(v,20,1,4).id]=dict(path=str(image_path),fileSHA256=digest(image_path),
            rgbSHA256=metrics['rgbSHA256'],metrics=metrics,seed=SEEDS[0])
    manifest = dict(schema=1, project='Falcor9', createdUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        runtime=str(out/'runtime'), runtimeHashes=tree_hashes(out/'runtime'),
        reference=dict(path=str(REFERENCE),sha256=REFERENCE_SHA),
        numpyPath=str(Path(numpy_path).resolve()), numpyHashes=tree_hashes(Path(numpy_path)),
        camera=read(PRIOR/'manifest.json')['camera'],
        files={n:digest(out/n) for n in ('config.json','plan.json','cornell_box.pyscene','calibration.json',
            'nominal_band_sweep.py','render_nominal_band_sweep.py')},
        source={str(p):digest(p) for p in source_paths}, sourceRuntime=str(source_runtime),
        readbackControls=controls, renderingStarted=False)
    write(out/'manifest.json',manifest)
    Store(out/'results.sqlite',identity(manifest)).close()
    write(out/'setup.json',dict(prepared=True, rendererLaunched=False, validationPending=True,
        allocatedBytes=check_space(out), bands=len(plan['bands'])))
    print('Prepared without rendering:', out)


def verify(out):
    m = read(out/'manifest.json')
    for name, sha in m['files'].items():
        if digest(out/name) != sha: raise ValueError('Changed campaign input: ' + name)
    if digest(m['reference']['path']) != m['reference']['sha256']: raise ValueError('Changed reference')
    if tree_hashes(Path(m['runtime'])) != m['runtimeHashes']: raise ValueError('Changed frozen runtime')
    if tree_hashes(Path(m['numpyPath'])) != m['numpyHashes']: raise ValueError('Changed NumPy dependency')
    check_space(out, **space_args(read(out/'plan.json')))
    return m


def space_args(plan):
    return dict(minimum_free=plan['freeReserveBytes'],maximum_run=plan['allocationLimitBytes'])


def jobs_for(out, phase, finalists=None):
    plan = read(out/'plan.json'); bands = [Band(**b) for b in plan['bands']]
    if phase in ('confirm','profile','diagnostic','capture'):
        if not finalists: raise ValueError('Explicit finalist ID list required')
        missing = set(finalists) - {b.id for b in bands}
        if missing: raise ValueError('Unknown finalists: ' + str(missing))
        bands = [b for b in bands if b.id in finalists]
        if phase=='capture' and len(bands)>10: raise ValueError('Retention cap: at most ten bands, two images each')
    jobs = []
    if phase == 'validate':
        # Both directions within each kernel variant, including zero support and cone/row limits.
        bands = [Band(4,1,8), Band(0,0,0), Band(16,20,1), Band(4,4,4), Band(16,20,1,4), Band(0,0,0,4), Band(4,20,1,4)]
        for b in bands:
            jobs.append(dict(id='validate|'+b.id,phase='validate',band=asdict(b),seed=SEEDS[0],rep=0))
        return jobs
    if phase == 'pilot':
        bands = [Band(v,y,r,m) for v,y,r in [(4,1,8),(4,4,1),(4,20,1),(16,20,1),(16,20,8)] for m in (0,4)]
    seeds = plan['screenSeeds'] if phase == 'screen' else plan['holdoutSeeds']
    for b in bands:
        if phase in ('diagnostic','capture'):
            for seed in HOLDOUT[:2]:
                jobs.append(dict(id=f'{phase}|{b.id}|{seed}',phase=phase,band=asdict(b),seed=seed,rep=0))
            continue
        if phase in ('screen','confirm'):
            for seed in seeds:
                jobs.append(dict(id=f'{phase}-quality|{b.id}|{seed}',phase=phase+'-quality',band=asdict(b),seed=seed,rep=0))
        if phase == 'profile':
            jobs.append(dict(id='profile|'+b.id,phase=phase,band=asdict(b),seed=0,rep=0))
        else:
            timing = plan['confirmTiming'] if phase == 'confirm' else plan['screenTiming']
            for rep in range(timing['repetitions']):
                jobs.append(dict(id=f'{phase}-timing|{b.id}|{rep}',phase=phase+'-timing',band=asdict(b),seed=0,rep=rep,**{k:timing[k] for k in ('warmup','trials')}))
    return jobs


def launch(out, phase, finalists=None, execute=False):
    manifest = verify(out); store = Store(out/'results.sqlite',identity(manifest))
    all_jobs = jobs_for(out,phase,finalists)
    jobs = [j for j in all_jobs if store.get(j['id']) is None]
    if phase in ('capture','diagnostic'):
        if any(store.get(f"confirm-quality|{Band(**j['band']).id}|{j['seed']}") is None for j in all_jobs):
            raise ValueError('Complete matching confirmation seeds first')
        if phase=='capture':
            old={x['id'] for x in store.all() if x['phase']=='capture'}
            if len(old|{j['id'] for j in all_jobs})>20:raise ValueError('Campaign image retention limit is 20')
    if execute and phase != 'validate':
        validation = jobs_for(out,'validate')
        if not all(store.get(j['id']) and store.get(j['id']).get('passed') for j in validation):
            raise RuntimeError('GPU hot-update parity validation must pass before experiments')
    store.close()
    groups = {}
    for j in jobs:
        key = (j['rep'],Band(**j['band']).variant)
        groups.setdefault(key,[]).append(j)
    print(json.dumps(dict(phase=phase,expected=len(all_jobs),pending=len(jobs),processes=len(groups),execute=execute)))
    if not execute: return
    # This explicit CLI action requires user authorization; preparation never calls it.
    active = subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    if active.stdout.strip(): raise RuntimeError('Another renderer is active; do not stop unrelated jobs')
    utilization = subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True)
    if any(float(x)>10 for x in utilization.splitlines()): raise RuntimeError('GPU busy; timing postponed')
    scratch = out/'scratch'; scratch.mkdir(exist_ok=True)
    for (rep,variant),batch in sorted(groups.items()):
        random.Random(88031+rep).shuffle(batch)
        check_space(out,**space_args(read(out/'plan.json')))
        batch_path = out/'active-batch.json'
        write(batch_path,dict(manifestID=identity(manifest),jobs=batch,phase=phase))
        attempt = time.time_ns(); label=f'{phase}-{rep}-{variant}-{attempt}'
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
        env.update(LF_BAND_SWEEP_OUT=str(out),LF_BAND_SWEEP_BATCH=str(batch_path),FALCOR_DEVMODE='0',
            PYTHONDONTWRITEBYTECODE='1',TEMP=str(scratch),TMP=str(scratch))
        with (out/(label+'.log')).open('w') as log:
            proc=subprocess.run([str(Path(manifest['runtime'])/'Mogwai.exe'),'--headless','--device-type','d3d12',
                '--script',str(out/'render_nominal_band_sweep.py')],env=env,cwd=out,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode: raise RuntimeError(f'{label} failed; committed jobs remain resumable')
        store=Store(out/'results.sqlite',identity(manifest))
        if any(store.get(j['id']) is None for j in batch): raise RuntimeError('Worker exited without all batch results')
        store.close()
    verify(out)
    write(out/(phase+'-completion.json'),dict(complete=True,expectedJobs=len(all_jobs),manifestID=identity(manifest)))


def summarize(out):
    import numpy as np
    m=read(out/'manifest.json'); store=Store(out/'results.sqlite',identity(m)); data=store.all();store.close()
    rows=[]
    for phase,seeds in [('screen',SEEDS),('confirm',HOLDOUT)]:
        for bd in read(out/'plan.json')['bands']:
            b=Band(**bd); quality=[x for x in data if x['phase']==phase+'-quality' and x['band']==bd]
            if {x['seed'] for x in quality} != set(seeds): continue
            quality.sort(key=lambda x:x['seed'])
            timing=[x for x in data if x['phase']==phase+'-timing' and x['band']==bd]
            expected=1 if phase=='screen' else 3
            frame=float(np.median([np.median(x['samplesMs']) for x in timing])) if len(timing)==expected else None
            row=dict(phase=phase,band=b.id,**bd,seedCount=len(quality),frameMs=frame,timingComplete=len(timing)==expected)
            boot=np.random.default_rng(104729).integers(0,len(quality),(20000,len(quality))) if phase=='confirm' else None
            for k in METRICS:
                values=np.array([x['metrics'][k] for x in quality]); mean=float(values.mean()); row[k]=mean
                row[k+'Std']=float(values.std(ddof=1))
                row['tMean'+k+'Squared']=frame*mean*mean if frame is not None else None
                row['tMeanSquared'+k]=frame*float(np.mean(values*values)) if frame is not None else None
                if boot is not None: row[k+'CI95']=np.quantile(values[boot].mean(1),[.025,.975]).tolist()
            rows.append(row)
    # Keep all non-dominated speed/error tradeoffs, not only the smallest RMSE.
    frontier={}
    for phase in ('screen','confirm'):
        available=[x for x in rows if x['phase']==phase and x['frameMs'] is not None]
        dims=('frameMs',)+METRICS
        frontier[phase]=[x['band'] for x in available if not any(
            all(y[k]<=x[k] for k in dims) and any(y[k]<x[k] for k in dims) for y in available)]
    control=Band(4,1,8).id; paired=[]
    base={x['seed']:x for x in data if x['phase']=='confirm-quality' and Band(**x['band']).id==control}
    if set(base)==set(HOLDOUT):
        boot=np.random.default_rng(104729).integers(0,8,(20000,8))
        for r in rows:
            if r['phase']!='confirm':continue
            entries={x['seed']:x for x in data if x['phase']=='confirm-quality' and Band(**x['band']).id==r['band']}
            for k in METRICS:
                a=np.array([entries[t]['metrics'][k] for t in HOLDOUT]); b=np.array([base[t]['metrics'][k] for t in HOLDOUT])
                changes=100*(a[boot].mean(1)/b[boot].mean(1)-1)
                paired.append(dict(band=r['band'],control=control,metric=k,changePercent=float(100*(a.mean()/b.mean()-1)),
                    pairedCI95=np.quantile(changes,[.025,.975]).tolist()))
    write(out/'summary.json',dict(rows=rows,completeMeasurements=len(data),paretoBands=frontier,pairedHoldoutVsDefault=paired,
        note='Screening is provisional; confirmation uses independent held-out paired seeds. CIs exclude timing/reference uncertainty.'))
    if rows:
        keys=list(dict.fromkeys(k for x in rows for k in x))
        with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    print(json.dumps(dict(rows=len(rows),completedMeasurements=len(data))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','verify','population','validate','pilot','screen','confirm','profile','diagnostic','capture','summarize'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--execute',action='store_true',help='Actually launch explicitly authorized renderer jobs; otherwise only plan')
    p.add_argument('--finalists',nargs='+')
    p.add_argument('--guide-samples',type=Path)
    p.add_argument('--view-map',type=Path)
    p.add_argument('--sample-count',type=int,default=256)
    p.add_argument('--source-runtime',type=Path,default=PRIOR/'runtime')
    p.add_argument('--deploy',type=Path,default=ROOT/'build/windows-ninja-msvc/bin/Release' if ROOT else None)
    p.add_argument('--numpy-path',type=Path,default=ROOT.parent/'output/single-view-coffee-ts3/investigation/python310' if ROOT else None)
    a=p.parse_args();out=inside_d(a.out)
    if a.action=='prepare':prepare(out,a.source_runtime,a.deploy,a.numpy_path)
    elif a.action=='verify':verify(out);print('Immutable inputs verified')
    elif a.action=='population':
        if not a.guide_samples or not a.view_map or a.sample_count<=0:p.error('population requires --guide-samples, --view-map, positive --sample-count')
        population_replay(out,a.guide_samples,a.view_map,a.sample_count)
    elif a.action=='summarize':summarize(out)
    else:launch(out,a.action,a.finalists,a.execute)


if __name__=='__main__':main()

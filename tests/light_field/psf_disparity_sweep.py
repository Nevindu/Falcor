"""Prepare and run separate analytic / finite-emitter PSF disparity sweeps.

plan and prepare never render. render requires --execute; all new campaign
new artifacts and caches are confined to an explicitly allocated directory.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import psf_sweep_core as core

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
DEFAULT_CONFIG = ROOT/'data/light_field/psf_disparity_sweep/config.json'
ASSETS = ROOT/'data/light_field/psf_point_aligned'
IGNORE = shutil.ignore_patterns('*.pdb','*.lib','*.exp','*.log','*.pyc','__pycache__','.shadercache','DLL_ARCHIVE.json')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def runtime_hashes(folder, full=False):
    result = {}
    for directory, dirs, names in os.walk(folder):
        excluded = IGNORE(directory,dirs+names)
        dirs[:] = [d for d in dirs if d not in excluded]
        for name in names:
            p = Path(directory)/name
            if name not in excluded and (full or p.suffix.lower() in ('.exe','.dll','.slang','.slangh','.json')):
                result[str(p.relative_to(folder))] = sha(p)
    return result


def archived_dll_plan(source_runtime, expected, actual):
    """Resolve archived DLLs as data; never execute a historical restore command."""
    changed = [k for k in expected if k in actual and expected[k] != actual[k]]
    missing = set(expected)-set(actual)
    if changed or set(actual)-set(expected):
        raise RuntimeError('Historical runtime has changed or unrecorded binary/shader content')
    if not missing:
        return None
    if any(Path(k).suffix.lower() != '.dll' for k in missing):
        raise RuntimeError('Historical runtime is missing non-DLL content')
    marker = read(source_runtime/'DLL_ARCHIVE.json')
    archive_root = Path(marker['archive_directory'])
    integrity = read(archive_root/'integrity.json')
    manifest_hash = sha(archive_root/'manifest.json')
    if manifest_hash != marker['manifest_sha256'] or manifest_hash != integrity['manifest_sha256']:
        raise RuntimeError('DLL archive manifest integrity mismatch')
    if sha(archive_root/'unique-dlls.zip') != integrity['archive_sha256']:
        raise RuntimeError('DLL archive integrity mismatch')
    records = {}
    for rec in read(archive_root/'manifest.json')['files']:
        if rec.get('runtime') and Path(rec['runtime']).resolve() == source_runtime.resolve():
            relative = str(Path(rec['path']).resolve().relative_to(source_runtime.resolve()))
            if relative in missing:
                if rec['sha256'] != expected[relative] or rec['member'] != 'blobs/'+rec['sha256']:
                    raise RuntimeError('Archived DLL differs from the historical runtime hash')
                if relative in records:
                    raise RuntimeError('Duplicate archived DLL mapping')
                records[relative] = rec
    if set(records) != missing:
        raise RuntimeError('Archive does not cover every missing historical DLL')
    return dict(archiveDirectory=str(archive_root),manifestSHA256=manifest_hash,
                archiveSHA256=integrity['archive_sha256'],records=records)


def restore_private_dlls(target, restore_plan):
    if restore_plan is None:
        return
    target = target.resolve()
    archive = Path(restore_plan['archiveDirectory'])/'unique-dlls.zip'
    if sha(archive) != restore_plan['archiveSHA256']:
        raise RuntimeError('DLL archive changed before restoration')
    with zipfile.ZipFile(archive) as zipped:
        for relative,rec in restore_plan['records'].items():
            dest = (target/relative).resolve()
            if not dest.is_relative_to(target) or dest.exists():
                raise RuntimeError('Unsafe DLL restoration destination or attempted overwrite')
            dest.parent.mkdir(parents=True,exist_ok=True)
            with zipped.open(rec['member']) as source, dest.open('xb') as output:
                shutil.copyfileobj(source,output)
            if dest.stat().st_size != rec['size'] or sha(dest) != rec['sha256']:
                raise RuntimeError('Private restored DLL failed size/hash verification')


def validate(config, settings, profile):
    required = dict(schemaVersion=1,experiment='digital-point-response-disparity-sweep',
        interlacedViewMode='DiscreteNominal',reverseViews=True,
        filter='Point',
        positionPolicy='fixed-central-projection',analyticAssignment='nearest-per-channel')
    for key, value in required.items():
        if config.get(key) != value:
            raise ValueError(f'Unsupported experimental definition: {key} must be {value!r}')
    if config.get('sourcePolicy') not in ('fixed-world-diameter-and-radiance','fixed-quilt-pixel-diameter-and-radiance'):
        raise ValueError('Unknown source-size policy')
    if config['sourcePolicy']=='fixed-quilt-pixel-diameter-and-radiance':
        target = config.get('sourcePixelDiameter',0)
        if not math.isfinite(target) or target<=0:
            raise ValueError('Fixed pixel diameter must be finite and positive')
    if not config.get('branches') or len(set(config['branches'])) != len(config['branches']) or not set(config['branches']) <= {'analytic','rendered'}:
        raise ValueError('Invalid branch selection')
    routes = config.get('routes', ['direct']+(['quilt-nearest'] if config['includeQuiltComparison'] else []))
    if not routes or len(set(routes)) != len(routes) or not set(routes) <= {'direct','quilt-nearest'}:
        raise ValueError('Invalid route selection')
    if 'quilt-nearest' in routes and not config['includeQuiltComparison']:
        raise ValueError('Quilt route requires includeQuiltComparison')
    ds = config['disparitiesQuiltPixelsPerView']
    if not ds or len(set(ds)) != len(ds) or not all(math.isfinite(d) for d in ds):
        raise ValueError('Disparities must be finite and unique')
    if not isinstance(config['includeQuiltComparison'],bool) or not isinstance(config['includeReferenceCase'],bool):
        raise ValueError('Case and quilt switches must be boolean')
    panel, optics = profile['panel'],profile['optics']
    if panel['subpixelOrder'] != ['R','G','B'] or panel['origin'] != 'topLeft' or panel['subpixelLayout'] != 'horizontalRGB':
        raise ValueError('Only top-left horizontal RGB calibration is supported')
    if any(not isinstance(panel[k],int) or panel[k] <= 0 for k in ('width','height')):
        raise ValueError('Invalid panel dimensions')
    if optics['viewCount'] != math.prod(settings['quiltGrid']):
        raise ValueError('Quilt must contain exactly the calibrated view count')
    if any(q <= 0 or g <= 0 or q%g for q,g in zip(settings['quiltDimensions'],settings['quiltGrid'])):
        raise ValueError('Invalid quilt grid')
    if not math.isclose(profile['camera']['convergenceDistance'],settings['convergenceDistanceMeters']):
        raise ValueError('Scene and calibration convergence differ')
    for value in [settings['convergenceDistanceMeters'],settings['emitterDiameterMeters'],
                  settings['focalLengthMillimeters'],settings['frameHeightMillimeters'],
                  profile['camera']['viewSpacing'],optics['lineCount']]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Nonpositive geometry or calibration parameter')
    if settings['emissionLinearRGB'] != [1.,1.,1.]:
        raise ValueError('This protocol requires the existing unit-white source')
    r = config['render']
    if any(not isinstance(r[k],int) or r[k] <= 0 for k in ['frames','sppPerFrame','seedStride','timeoutSeconds']):
        raise ValueError('Invalid sample schedule')
    if r['sppPerFrame'] > 64 or r['firstSeed'] < 0 or r['firstSeed']+(r['frames']-1)*r['seedStride'] >= 2**32:
        raise ValueError('Unsupported spp or seed range')
    if any(not math.isfinite(config['storage'][k]) or config['storage'][k] <= 0
           for k in ['minimumFreeGiB','reserveGiB','budgetGiB']):
        raise ValueError('Invalid storage budget')
    for case in core.make_cases(settings,profile,config):
        diameter = case['settings']['emitterDiameterMeters']
        if case['depthMeters']-diameter/2 <= .01:
            raise ValueError('Emitter intersects near plane')
        for w,h in [(panel['width'],panel['height']),core.tile_dimensions(settings)]:
            radius = core.focal_pixels(settings,h)*diameter/2/(case['depthMeters']-diameter/2)
            for v in (0,optics['viewCount']-1):
                x,y = core.project(case['settings'],profile,w,h,v)
                if not (1+radius < x < w-1-radius and 1+radius < y < h-1-radius):
                    raise ValueError(f'{case["id"]}: projected source approaches image boundary')


def make_plan(config, settings, profile):
    validate(config,settings,profile)
    cases = core.make_cases(settings,profile,config)
    routes = config.get('routes', ['direct']+(['quilt-nearest'] if config['includeQuiltComparison'] else []))
    jobs = [dict(id=f'{c["id"]}/{branch}-{route}',case=c['id'],branch=branch,route=route)
            for c in cases for branch in config['branches'] for route in routes]
    return dict(schemaVersion=1,createdUTC=utc(),config=config,sourceSettings=settings,
        calibration=profile,cases=cases,jobs=jobs,catalogManager=str(WORK/'benchmarks/manage.py'),
        spp=config['render']['sppPerFrame']*config['render']['frames'],
        analyticTarget='Zero-size point with one unit nearest assignment per view/channel before interlacing.',
        renderedTarget=('Finite emissive sphere; constant nominal quilt-view pixel diameter '
                        '(f_pixels * diameter / depth), unit radiance, Point primary sampling. '
                        'Historical reference retains its original 1.5 mm diameter as a separate regression control.'
                        if config['sourcePolicy']=='fixed-quilt-pixel-diameter-and-radiance' else
                        'Finite 1.5 mm emissive sphere, constant unit radiance, Point primary sampling.'),
        qualification='Digital encoding and finite-source coverage, not measured optical angular PSF. Branches and spatial conventions are reported separately.')


def output_root(path):
    out = Path(path).resolve()
    base = Path('D:/Falcor9-Benchmarks').resolve()
    registration = read(out/'benchmark-registration.json')
    if registration['project'] != 'falcor9' or Path(registration['path']).resolve() != out:
        raise RuntimeError('Run registration does not match destination')
    if out.drive.upper() == 'D:' and out.is_relative_to(base) and out != base:
        return out
    storage = read(WORK/'benchmarks/storage.json') if (WORK/'benchmarks/storage.json').exists() else None
    if storage is None:
        plan = read(out/'plan.json')
        storage = read(Path(plan['catalogManager']).parent/'storage.json')
    roots = [Path(r['path']).resolve() for r in storage['roots'] if r['id']==registration.get('explicit_root_id') and r['project']=='falcor9']
    if not any(out.is_relative_to(root) and out != root for root in roots):
        raise RuntimeError('Use an explicitly allocated benchmark root; no fallback')
    return out


def refresh(plan):
    subprocess.run([sys.executable,'-B',plan['catalogManager'],'refresh'],check=True,
                   cwd=Path(plan['catalogManager']).parent.parent)


def storage_check(out, config, required_extra=0):
    free = shutil.disk_usage(out).free
    required = max(config['storage']['minimumFreeGiB']*2**30,
                   required_extra+config['storage']['reserveGiB']*2**30)
    if free < required:
        raise RuntimeError(f'Need {required/2**30:.2f} GiB free; {out.drive} has {free/2**30:.2f} GiB')
    return dict(freeBytes=free,requiredFreeBytes=required)


def render_options(job, settings):
    quilt = job['route'] == 'quilt-nearest'
    return dict(samplesPerPixel=job['sppPerFrame'],tracePassMode='MinimalPayload',useReSTIRPT=False,
        useRTXDI=False,useNEE=False,maxSurfaceBounces=1,maxDiffuseBounces=1,maxSpecularBounces=1,
        maxTransmissionBounces=0,colorFormat='RGBA32F',
        reSTIRPathTracingOptions=dict(useTemporalResampling=False),
        lightFieldOptions=dict(representation='Quilt' if quilt else 'DirectInterlaced',
            interlacedViewMode='Continuous' if quilt else 'DiscreteNominal',
            calibrationProfile=job['calibrationPath'],convergenceDistance=settings['convergenceDistanceMeters'],
            filter='Point',quiltGrid=settings['quiltGrid'],quiltAspectRatio=0.,quiltFilter='Pixel2D',
            primarySampling='Independent',repurposing=False,separatePrimaryEmission=False,
            neighbors='QuiltEPIDisk' if quilt else 'SpatialOnly',rounds=1))


def prepare(out, plan):
    import numpy
    from PIL import Image
    out = output_root(out)
    if (out/'plan.json').exists() or (out/'manifest.json').exists():
        raise RuntimeError('Preparation is immutable; allocate a fresh run')
    source_run = Path(plan['config']['runtimeSourceRun'])
    parent = read(source_run/'manifest.json')
    if plan['sourceSettings'] != read(source_run/'plan.json')['sourceSettings']:
        raise RuntimeError('Base scene settings differ from the historical reference; define a new protocol explicitly')
    old_profile = read(source_run/'quilt/data/light_field/psf_point/calibration.json')
    if any(plan['calibration'][key] != old_profile[key] for key in ('panel','camera','optics')):
        raise RuntimeError('Calibration differs from the historical reference')
    source_runtime = source_run/'runtime'
    expected = parent['runtimeHashes']
    if not expected:
        raise RuntimeError('Historical runtime has no recorded hashes')
    reuse = plan['config'].get('runtimeReuseRun')
    if reuse:
        source_runtime = Path(reuse)/'runtime'
        reuse_manifest = read(Path(reuse)/'manifest.json')
        if runtime_hashes(source_runtime,full=True) != reuse_manifest['runtimeFullFileHashes']:
            raise RuntimeError('Shared runtime differs from its frozen manifest')
    restore_plan = archived_dll_plan(source_runtime,expected,runtime_hashes(source_runtime))
    full_runtime = runtime_hashes(source_runtime,full=True)
    runtime_bytes = 0 if reuse else sum(p.stat().st_size for p in source_runtime.rglob('*') if p.is_file())
    if restore_plan:
        runtime_bytes += sum(r['size'] for r in restore_plan['records'].values())
    check = storage_check(out,plan['config'],runtime_bytes+plan['config']['storage']['budgetGiB']*2**30)
    refresh(plan)
    for name in ('inputs','code','references','scratch'):
        (out/name).mkdir()
    for filename in ('psf_disparity_sweep.py','psf_sweep_core.py','psf_disparity_worker.py'):
        shutil.copy2(Path(__file__).with_name(filename),out/'code'/filename)
    shutil.copy2(ROOT/'docs/light_field/PSF_DISPARITY_SWEEP.md',out/'protocol.md')
    shutil.copy2(source_run/'manifest.json',out/'inputs/runtime-parent-manifest.json')
    shutil.copy2(ASSETS/'point_source.pyscene',out/'inputs/point_source.pyscene')
    write(out/'inputs/settings.json',plan['sourceSettings'])
    write(out/'inputs/calibration.json',plan['calibration'])
    write(out/'inputs/config.json',plan['config'])
    # Reuse an explicitly pinned runtime read-only, or make one private copy.
    runtime = source_runtime.resolve() if reuse else out/'runtime'
    if not reuse:
        shutil.copytree(source_runtime,runtime,ignore=IGNORE)
        restore_private_dlls(runtime,restore_plan)
    elif restore_plan:
        raise RuntimeError('Shared runtime must already be complete')
    if runtime_hashes(runtime) != expected or runtime_hashes(source_runtime,full=True) != full_runtime:
        raise RuntimeError('Runtime copy verification failed')
    full_runtime = runtime_hashes(runtime,full=True)
    write(out/'inputs/runtime-restoration.json',dict(restored=bool(restore_plan),details=restore_plan,
        qualification='Missing historical DLLs restored only into the new private runtime; original runtime untouched.'))
    references = {}
    if plan['config']['includeReferenceCase']:
        ref_run = Path(plan['config']['analyticReferenceRun'])
        paths = {'analytic-summary.json':ref_run/'analysis/summary.json',
                 'direct-reference.png':source_run/'direct/analysis/psf-direct-interlaced.png'}
        if plan['config']['includeQuiltComparison']:
            paths['quilt-reference.png'] = source_run/'quilt/analysis/interlaced-point-reversed/psf-interlaced.png'
        for name,path in paths.items():
            shutil.copy2(path,out/'references'/name)
            references[name] = dict(source=str(path),sha256=sha(path))
    cases = {c['id']:c for c in plan['cases']}
    r = plan['config']['render']
    for item in plan['jobs']:
        job = out/'jobs'/item['id']
        job.mkdir(parents=True)
        settings = cases[item['case']]['settings']
        profile = copy.deepcopy(plan['calibration'])
        profile['optics']['reverseViews'] = item['route']=='direct'
        write(job/'settings.json',settings)
        write(job/'calibration.json',profile)
        shutil.copy2(out/'inputs/point_source.pyscene',job/'point_source.pyscene')
        cfg = dict(**item,sourceSettings=settings,
            dimensions=settings['quiltDimensions'] if item['route']=='quilt-nearest' else
                [profile['panel']['width'],profile['panel']['height']],
            scene=str(job/'point_source.pyscene'),calibrationPath=str(job/'calibration.json'),
            sppPerFrame=r['sppPerFrame'],warmupSeed=r['warmupSeed'],
            seeds=[r['firstSeed']+i*r['seedStride'] for i in range(r['frames'])])
        cfg['options'] = render_options(cfg,settings)
        write(job/'plan.json',cfg)
    # A preparation smoke test exercises report/capture generation on the
    # historical analytic control. It is not a sweep job or a renderer run.
    validation = out/'validation'
    validation.mkdir()
    shutil.copy2(Path(__file__).with_name('test_psf_disparity_sweep.py'),validation/'test-source.py')
    if plan['config']['includeReferenceCase']:
        profile = copy.deepcopy(plan['calibration'])
        profile['optics']['reverseViews'] = True
        control_dir = validation/'analytic-reference'
        control_dir.mkdir()
        route = plan['jobs'][0]['route']
        item = dict(case='reference',branch='analytic',route=route)
        rows,_ = core.analytic_samples(plan['sourceSettings'],profile,route)
        summary,image = save_analysis(control_dir,rows,plan['sourceSettings'],profile,item,plan)
        check = regression(out,item,image,rows,summary)
        write(validation/'summary.json',dict(passed=True,rendererLaunched=False,sweepRun=False,
            check=check,scope='Historical CPU reference and report generation only'))
    write(out/'plan.json',plan)
    inputs = {str(p.relative_to(out)):sha(p) for folder in ('inputs','code','references','jobs')
              for p in (out/folder).rglob('*') if p.is_file()}
    inputs.update({'plan.json':sha(out/'plan.json'),'protocol.md':sha(out/'protocol.md')})
    inputs['validation/test-source.py'] = sha(validation/'test-source.py')
    external = {}
    userbase = plan['config'].get('pythonUserbase')
    if userbase:
        external = {str(p.resolve()):sha(p) for p in Path(userbase).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
        if not external:
            raise RuntimeError('Missing embedded Python dependencies')
    write(out/'manifest.json',dict(createdUTC=utc(),rendererLaunched=False,
        runtimePath=str(runtime.resolve()),externalDependencies=external,
        controllerSHA256=sha(__file__),inputs=inputs,runtimeHashes=expected,runtimeFullFileHashes=full_runtime,
        runtimeSourceRun=str(source_run),runtimeParentManifestSHA256=sha(source_run/'manifest.json'),
        historicalSourceHashes=parent.get('parentSourceHashes',parent.get('sourceHashes',{})),
        sourceProvenance='Historical runtime and its parent manifest; current workspace shaders are not claimed to build these binaries.',
        references=references,preparationStorage=check,
        analysisEnvironment=dict(python=sys.version,numpy=numpy.__version__,pillow=Image.__version__)))
    write(out/'preparation.json',dict(prepared=True,rendererLaunched=False,analyticSweepRun=False,
        cpuReferenceValidated=plan['config']['includeReferenceCase'],expectedJobs=len(plan['jobs']),preparedUTC=utc()))
    campaign_report(out,plan)
    refresh(plan)
    return dict(prepared=str(out),jobs=len(plan['jobs']),rendererLaunched=False)


def frozen(out, verify_runtime=False):
    out = output_root(out)
    manifest = read(out/'manifest.json')
    if sha(__file__) != manifest['controllerSHA256']:
        raise RuntimeError('Use the frozen controller in this run/code directory')
    for name,digest in manifest['inputs'].items():
        if sha(out/name) != digest:
            raise RuntimeError(f'Frozen input changed: {name}')
    for name,digest in manifest.get('externalDependencies',{}).items():
        if sha(name) != digest:
            raise RuntimeError('External dependency changed: '+name)
    if verify_runtime and runtime_hashes(Path(manifest.get('runtimePath',out/'runtime')),full=True) != manifest['runtimeFullFileHashes']:
        raise RuntimeError('Private runtime changed')
    return out,read(out/'plan.json'),manifest


def successful(job):
    for attempt in sorted(job.glob('attempt-*'),reverse=True):
        marker = attempt/'completion.json'
        if marker.exists():
            data = read(marker)
            if data.get('complete') and data.get('jobPlanSHA256') == sha(job/'plan.json') and all(
                    (attempt/name).is_file() and sha(attempt/name)==digest for name,digest in data['outputs'].items()):
                return attempt
    return None


def new_attempt(job):
    numbers = [int(p.name.split('-')[-1]) for p in job.glob('attempt-*') if p.is_dir()]
    attempt = job/f'attempt-{max(numbers,default=0)+1:04d}'
    attempt.mkdir(exist_ok=False)
    return attempt


def csv_file(path, rows, fields):
    with path.open('w',newline='',encoding='utf8') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def panel_from_rows(rows, profile):
    import numpy as np
    image = np.zeros((profile['panel']['height'],profile['panel']['width'],3),dtype=np.float32)
    for row in rows:
        image[row['y'],row['x'],row['channelIndex']] = row['value']
    return image


def render_rows(image, settings, profile, route):
    import numpy as np
    pw,ph = (profile['panel'][k] for k in ('width','height'))
    rows = []
    if route == 'direct':
        if image.shape != (ph,pw,3):
            raise RuntimeError('Invalid direct image dimensions')
        for y,x,c in np.argwhere(image>0):
            x,y,c = int(x),int(y),int(c)
            v = core.selected_view(x,y,c,profile['optics'])
            rows.append(core.sample_record(x,y,c,float(image[y,x,c]),v,settings,profile,route))
    else:
        qw,qh = settings['quiltDimensions']
        if image.shape != (qh,qw,3):
            raise RuntimeError('Invalid quilt image dimensions')
        tw,th = core.tile_dimensions(settings)
        cols,grids_y = settings['quiltGrid']
        ix,iy = {},{}
        for x in range(pw):
            ix.setdefault(core.nearest_lookup(x,pw,tw),[]).append(x)
        for y in range(ph):
            iy.setdefault(core.nearest_lookup(y,ph,th),[]).append(y)
        for ay,ax,c in np.argwhere(image>0):
            ay,ax,c = int(ay),int(ax),int(c)
            v = (grids_y-1-ay//th)*cols+ax//tw
            for y in iy.get(ay%th,[]):
                for x in ix.get(ax%tw,[]):
                    if core.selected_view(x,y,c,profile['optics'])==v:
                        rows.append(core.sample_record(x,y,c,float(image[ay,ax,c]),v,settings,profile,route))
    rows.sort(key=lambda r:(r['y'],r['x'],r['channelIndex']))
    return rows


def save_analysis(attempt, rows, settings, profile, item, plan):
    import numpy as np
    from PIL import Image
    summary,per_view = core.summarize(rows,profile['optics']['viewCount'])
    summary.update(branch=item['branch'],route=item['route'],case=item['case'],
        sourceDepthMeters=settings['convergenceDistanceMeters']+settings['depthOffsetMeters'],
        sourceDiameterMeters=0 if item['branch']=='analytic' else settings['emitterDiameterMeters'])
    summary['sourceSizePolicy'] = plan['config']['sourcePolicy'] if item['case']!='reference' else 'historical-regression-control'
    summary['nominalDiameterQuiltPixels'] = (core.focal_pixels(settings,core.tile_dimensions(settings)[1])
        * summary['sourceDiameterMeters']/summary['sourceDepthMeters'])
    summary['panelExtent'] = dict(units='native panel pixels; center-to-center, includes parallax',
        horizontal=max(r['physicalSubpixelX'] for r in rows)-min(r['physicalSubpixelX'] for r in rows) if rows else None,
        vertical=max(r['y'] for r in rows)-min(r['y'] for r in rows) if rows else None)
    image = panel_from_rows(rows,profile)
    np.savez_compressed(attempt/'panel-linear.npz',rgb=image)
    Image.fromarray(np.rint(image*255).astype('uint8')).save(attempt/'panel.png')
    fields = list(rows[0]) if rows else list(core.sample_record(0,0,0,1,0,settings,profile,item['route']))
    csv_file(attempt/'samples.csv',rows,fields)
    csv_file(attempt/'per-view.csv',per_view,list(per_view[0]))
    write(attempt/'summary.json',summary)
    os.environ['MPLCONFIGDIR'] = str(attempt/'scratch/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#d83847','#18834b','#3166d0']
    fig,axes = plt.subplots(3,1,figsize=(11,9),layout='constrained')
    for label,color in zip(core.CHANNELS,colors):
        points = [r for r in rows if r['channel']==label]
        axes[0].scatter([r['physicalSubpixelX'] for r in points],[r['view'] for r in points],s=13,c=color,label=label)
        axes[1].plot([v['view'] for v in per_view],[v[label] for v in per_view],color=color,label=label)
        axes[2].scatter([r['view'] for r in points],[r['residualX'] for r in points],s=13,c=color,label=label)
    axes[0].set(xlabel='Panel x (physical RGB sample centers)',ylabel='Selected view',
                title='Sample locations in space and view')
    axes[1].set(xlabel='Selected view',ylabel='Sum of stored channel values',title='Angular coverage; not emitted power')
    units = 'native panel pixels' if item['route']=='direct' else 'quilt tile pixels'
    axes[2].set(xlabel='Selected view',ylabel=f'Horizontal residual ({units})',title='Intended disparity removed')
    axes[2].axhline(0,color='#888888',lw=.7)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(ncol=3)
    fig.suptitle(f'{item["branch"]} / {item["route"]} / {item["case"]} | Z={summary["sourceDepthMeters"]:.6f} m')
    fig.savefig(attempt/'response.png',dpi=140)
    plt.close(fig)
    return summary,image


def regression(out,item,image,rows,summary):
    if item['case'] != 'reference':
        return dict(required=False)
    import numpy as np
    if item['branch']=='analytic':
        prior = read(out/'references/analytic-summary.json')
        name = 'direct_native' if item['route']=='direct' else 'quilt_to_interlaced'
        old = prior['outputs'][name]
        if summary['litSubpixels'] != old['litSubpixels'] or summary['representedViews'] != old['distinctSelectedViews']:
            raise RuntimeError('Analytic reference coverage regression')
        digest = hashlib.sha256(np.ascontiguousarray(image>0,dtype='uint8').tobytes()).hexdigest()
        if digest != old['positiveMaskSHA256']:
            raise RuntimeError('Analytic reference full-mask regression')
    else:
        from PIL import Image
        name = 'direct-reference.png' if item['route']=='direct' else 'quilt-reference.png'
        pixels = np.asarray(Image.open(out/'references'/name).convert('RGB'))
        if not np.all((pixels==0)|(pixels==255)):
            raise RuntimeError('Historical PNG is not an exact binary reference')
        if not np.array_equal(image,pixels.astype('float32')/255):
            raise RuntimeError('Finite-emitter reference regression; inspect before continuing the sweep')
    return dict(required=True,passed=True,scope='Exact binary panel mask/value regression to the separate historical branch')


def finish_job(out,job,attempt,item,plan,rows):
    settings = read(job/'settings.json')
    profile = copy.deepcopy(plan['calibration'])
    profile['optics']['reverseViews'] = plan['config']['reverseViews']
    summary,image = save_analysis(attempt,rows,settings,profile,item,plan)
    check = regression(out,item,image,rows,summary)
    write(attempt/'validation.json',dict(passed=True,regression=check,
        finite=True,nonnegative=True,emptyResponseAllowed=True,
        qualification='This validates capture and reference reproduction, not a measured optical PSF.'))
    outputs = {p.name:sha(p) for p in attempt.iterdir() if p.is_file() and p.name != 'completion.json'}
    write(attempt/'completion.json',dict(complete=True,job=item['id'],jobPlanSHA256=sha(job/'plan.json'),
        outputs=outputs,completedUTC=utc(),branch=item['branch']))


def run_branch(out,branch,case_id=None,execute=False):
    if branch=='rendered' and not execute:
        raise RuntimeError('Renderer launch requires the explicit --execute flag and user authorization')
    out,plan,manifest = frozen(out,verify_runtime=branch=='rendered')
    jobs = [j for j in plan['jobs'] if j['branch']==branch and (case_id is None or j['case']==case_id)]
    if not jobs:
        raise ValueError('No matching jobs')
    if case_id is not None and case_id != 'reference' and plan['config']['includeReferenceCase']:
        references = [j for j in plan['jobs'] if j['branch']==branch and j['case']=='reference']
        if not all(successful(out/'jobs'/j['id']) for j in references):
            raise RuntimeError('Validate this branch with --case reference before selecting a sweep case')
    # Check the actual analysis dependencies before a costly renderer launch.
    os.environ['MPLCONFIGDIR'] = str(out/'scratch/matplotlib')
    import numpy as np
    import matplotlib
    from PIL import Image
    refresh(plan)
    try:
        for item in jobs:
            job = out/'jobs'/item['id']
            if successful(job):
                print('VERIFIED_SKIP '+item['id'],flush=True)
                continue
            storage_check(out,plan['config'])
            attempt = new_attempt(job)
            try:
                settings = read(job/'settings.json')
                profile = copy.deepcopy(plan['calibration'])
                profile['optics']['reverseViews'] = plan['config']['reverseViews']
                begin = time.perf_counter()
                if branch=='analytic':
                    rows,rejected = core.analytic_samples(settings,profile,item['route'])
                    write(attempt/'rejected-assignments.json',rejected)
                    write(attempt/'timing.json',dict(cpuConstructionSeconds=time.perf_counter()-begin,
                        seeds=None,spp=None,rendererLaunched=False))
                else:
                    for name in ('scratch','local-appdata'):
                        (attempt/name).mkdir()
                    env = {k:v for k,v in os.environ.items() if not k.startswith('LF_')}
                    env.update(LF_PSF_SWEEP_JOB=str(job),LF_PSF_SWEEP_ATTEMPT=str(attempt),LF_PSF_SWEEP_ROOT=str(out),
                        FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',TEMP=str(attempt/'scratch'),
                        TMP=str(attempt/'scratch'),LOCALAPPDATA=str(attempt/'local-appdata'),
                        MPLCONFIGDIR=str(attempt/'scratch/matplotlib'))
                    # Do not leak the host's Python paths into Falcor's bundled interpreter.
                    env.pop('PYTHONPATH',None)
                    env.pop('PYTHONHOME',None)
                    if plan['config'].get('pythonUserbase'):
                        env['PYTHONUSERBASE'] = plan['config']['pythonUserbase']
                    runtime = Path(manifest.get('runtimePath',out/'runtime'))
                    command = [str(runtime/'Mogwai.exe'),'--headless','--device-type','d3d12',
                        '--shadercache',str(out/'scratch/shadercache'),'--script',str(out/'code/psf_disparity_worker.py')]
                    print('RENDER '+item['id'],flush=True)
                    with (attempt/'process.log').open('w') as log:
                        process = subprocess.run(command,cwd=job,env=env,stdout=log,stderr=subprocess.STDOUT,
                            timeout=plan['config']['render']['timeoutSeconds'])
                    write(attempt/'process-result.json',dict(exitCode=process.returncode,command=command))
                    if process.returncode != 0:
                        raise RuntimeError(f'Falcor failed: {attempt}/process.log')
                    result = read(attempt/'worker-completion.json')
                    cfg = read(job/'plan.json')
                    if not result['complete'] or result['jobPlanSHA256'] != sha(job/'plan.json') or result['spp'] != plan['spp'] or result['seeds'] != cfg['seeds']:
                        raise RuntimeError('Incomplete or mismatched render')
                    if sha(attempt/'linear.npz') != result['imageSHA256']:
                        raise RuntimeError('Capture hash changed')
                    with np.load(attempt/'linear.npz',allow_pickle=False) as data:
                        image = data['rgb']
                    if not np.isfinite(image).all() or not np.all((image==0)|(image==1)):
                        raise RuntimeError('Unexpected source radiance')
                    rows = render_rows(image,settings,profile,item['route'])
                    if item['route']=='quilt-nearest':
                        Image.fromarray(np.rint(image*255).astype('uint8')).save(attempt/'quilt.png')
                finish_job(out,job,attempt,item,plan,rows)
                campaign_report(out,plan)
                print('VALIDATED '+item['id'],flush=True)
            except BaseException as error:
                write(attempt/'failure.json',dict(error=str(error),failedUTC=utc()))
                raise
        if branch=='rendered' and runtime_hashes(Path(manifest.get('runtimePath',out/'runtime')),full=True) != manifest['runtimeFullFileHashes']:
            raise RuntimeError('Runtime changed during campaign')
    finally:
        campaign_report(out,plan)
        refresh(plan)


def campaign_report(out,plan):
    entries = []
    for item in plan['jobs']:
        attempt = successful(out/'jobs'/item['id'])
        summary = read(attempt/'summary.json') if attempt else None
        entries.append(dict(**item,status='validated' if attempt else 'pending',
            attempt=str(attempt.relative_to(out)) if attempt else None,summary=summary))
    complete = all(j['status']=='validated' for j in entries)
    write(out/'progress.json',dict(expectedJobs=len(entries),validatedJobs=sum(j['status']=='validated' for j in entries),
        complete=complete,jobs=entries))
    rows = []
    cases = {c['id']:c for c in plan['cases']}
    for j in entries:
        response = f'<a href="{j["attempt"]}/response.png">plots</a>' if j['attempt'] else ''
        metrics = j['summary'] or {}
        extent = metrics.get('panelExtent',{})
        if j['attempt'] and j['route']=='quilt-nearest' and j['branch']=='rendered':
            response += f' · <a href="{j["attempt"]}/quilt.png">quilt</a> · <a href="{j["attempt"]}/panel.png">interlaced</a>'
        rows.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in [html.escape(j['case']),
            round(cases[j['case']]['disparityQuiltPixelsPerView'],6),j['branch'],j['route'],
            j['status'],metrics.get('litSubpixels',''),metrics.get('representedViews',''),
            extent.get('horizontal',''),extent.get('vertical',''),response])+'</tr>')
    page = '<!doctype html><meta charset="utf-8"><title>PSF disparity sweep</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#172231}table{border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #cbd3dc;text-align:left}a{color:#155aaa}</style>'
    page += '<h1>PSF disparity sweep</h1><p>'+html.escape(plan['qualification'])+'</p>'
    page += '<p>'+html.escape(plan.get('renderedTarget',''))+'</p>'
    page += '<p>Quilt output uses 372 × 682 tiles and nearest interlacing. Sample sums are not optical throughput. Disparity: quilt pixels per view. Extents: native panel pixels between outermost sample centers, including parallax.</p>'
    page += '<p>Preparation and partial job completion do not certify the whole campaign. <a href="plan.json">Frozen plan</a> · <a href="progress.json">Exact status and metrics</a> · <a href="protocol.md">Protocol</a></p>'
    page += '<table><tr><th>Case</th><th>Disparity</th><th>Branch</th><th>Route</th><th>Status</th><th>Lit subpixels</th><th>Views represented</th><th>Horizontal extent</th><th>Vertical extent</th><th>Evidence</th></tr>'+''.join(rows)+'</table>'
    (out/'report.html').write_text(page,encoding='utf8')
    if complete:
        write(out/'completion.json',dict(complete=True,expectedJobs=len(entries),validatedJobs=len(entries),
            completedUTC=utc(),manifestSHA256=sha(out/'manifest.json'),
            jobCompletions={j['id']:sha(out/j['attempt']/'completion.json') for j in entries}))
    elif (out/'completion.json').exists():
        # Preserve the prior declaration as evidence, but never leave a stale
        # successful campaign marker after any output fails verification.
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        (out/'completion.json').rename(out/f'invalidated-completion-{stamp}.json')
    return dict(complete=complete,expectedJobs=len(entries),validatedJobs=sum(j['status']=='validated' for j in entries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    for name in ('plan','prepare'):
        p = sub.add_parser(name)
        p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
        p.add_argument('--with-quilt',action='store_true')
        if name=='prepare':
            p.add_argument('--out',type=Path,required=True)
    for name in ('analytic','render','status'):
        p = sub.add_parser(name)
        p.add_argument('--out',type=Path,required=True)
        if name!='status':
            p.add_argument('--case')
        if name=='render':
            p.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    if args.command in ('plan','prepare'):
        config = read(args.config)
        if args.with_quilt:
            config['includeQuiltComparison'] = True
        plan = make_plan(config,read(ASSETS/'settings.json'),read(ASSETS/'calibration.json'))
        if args.command=='plan':
            print(json.dumps(dict(cases=[{k:v for k,v in c.items() if k!='settings'} for c in plan['cases']],
                expectedJobs=len(plan['jobs']),config=config,qualification=plan['qualification']),indent=2))
        else:
            print(json.dumps(prepare(args.out,plan),indent=2))
    elif args.command=='status':
        out,plan,_ = frozen(args.out)
        print(json.dumps(campaign_report(out,plan),indent=2))
    else:
        run_branch(args.out,'rendered' if args.command=='render' else 'analytic',args.case,getattr(args,'execute',False))


if __name__=='__main__':
    main()

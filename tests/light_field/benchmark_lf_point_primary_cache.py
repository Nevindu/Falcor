"""Image-equivalence and paired GPU timing campaign for the LF point-hit cache."""
import argparse
import copy
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import OpenEXR
from profile_lf_singleview_disk import PROTOCOL, runtime_hashes, sha

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'build/lf-point-primary-cache/20261013'
ORIGINAL = ROOT/'build/lf-singleview-disk/20261013/campaign-v2'
DEPLOY = ROOT/'build/windows-ninja-msvc/bin/Release'
IGNORE = shutil.ignore_patterns('*.pdb','*.lib','*.exp','*.log','*.pyc','__pycache__','.shadercache')


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    path.write_text(json.dumps(value,indent=2))


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=OUT/'manifest.json'
    if manifest.exists():
        return
    assert not (OUT/'runtime').exists()
    shutil.copytree(DEPLOY,OUT/'runtime',ignore=IGNORE)
    changes=[]
    for before in (OUT/'before').rglob('*'):
        if not before.is_file():
            continue
        rel=before.relative_to(OUT/'before')
        after=OUT/'after'/rel
        after.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,after)
        changes.extend(difflib.unified_diff(before.read_text().splitlines(True),after.read_text().splitlines(True),
                       fromfile='a/'+rel.as_posix(),tofile='b/'+rel.as_posix()))
    (OUT/'implementation.patch').write_text(''.join(changes))
    worker=(ORIGINAL/'render_lf_singleview_disk.py').read_text()
    worker=worker.replace("assert cfg['options']['lightFieldOptions']['filter'] == 'Point'",'')
    worker=worker.replace("if cfg['phase'] == 'timing':",PROTOCOL.replace('CAPTURE_CODE',
        "save('validation.json', dict(seed=100000, image=capture('validation')))"))
    worker=worker.replace("        elapsed = estimate(seed)\n        row =", """        if cfg.get('cameraSequence'):
            state = cfg['cameraSequence'][i]
            for key, value in state.items():
                setattr(camera, key, float3(*value) if isinstance(value, list) else value)
        elapsed = estimate(seed)
        row =""")
    (OUT/'worker.py').write_text(worker)
    write(manifest,dict(runtimeHashes=runtime_hashes(OUT/'runtime'),workerSHA256=sha(OUT/'worker.py'),
        baselineSettings=str(ORIGINAL/'quality/gated-1/settings.json'),
        originalCaptureFolder=str(ORIGINAL/'quality/gated-1'),
        timestampDefinition='Same 24 warmup + 33 capture protocol as LF/SV profiling; 32 resulting GPU records.',
        status='prepared'))


def config(enabled):
    cfg=copy.deepcopy(read(ORIGINAL/'quality/gated-1/settings.json'))
    cfg['options']['lightFieldOptions']['cachePointPrimaryHits']=enabled
    return cfg


def run(name,cfg):
    folder=OUT/name
    if (folder/'completion.json').exists():
        assert read(folder/'settings.json')==cfg
        return folder
    assert not folder.exists(),f'Inspect incomplete run: {folder}'
    busy=subprocess.run(['powershell','-NoProfile','-Command',
                         '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],
                         capture_output=True,text=True)
    assert not busy.stdout.strip(),'Another renderer is running'
    folder.mkdir(parents=True)
    write(folder/'settings.json',cfg)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0')
    write(OUT/'progress.json',dict(running=name,time=time.time()))
    print('START',name,flush=True)
    with (folder/'process.log').open('w') as log:
        completed=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12',
            '--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    assert completed.returncode==0,f'{name} failed: {completed.returncode}'
    assert read(folder/'completion.json')['complete'],folder
    assert read(folder/'effective-properties.json')['lightFieldOptions']['cachePointPrimaryHits']==cfg['options']['lightFieldOptions']['cachePointPrimaryHits']
    print('DONE',name,flush=True)
    return folder


def rgb(path):
    with OpenEXR.File(str(path)) as f:
        a=next(iter(f.channels().values())).pixels[...,:3].copy()
    assert np.isfinite(a).all()
    return a


def compare(a_folder,b_folder):
    a_rows=read(a_folder/'samples.json'); b_rows=read(b_folder/'samples.json')
    assert len(a_rows)==len(b_rows)
    rows=[]
    for a,b in zip(a_rows,b_rows):
        assert a['seed']==b['seed']
        x=rgb(a_folder/a['image']); y=rgb(b_folder/b['image'])
        assert x.shape==y.shape
        different=np.count_nonzero(x.view(np.uint32)!=y.view(np.uint32))
        row=dict(seed=a['seed'],bitwiseEqual=bool(different==0),differentComponents=int(different),
                 maxAbsDifference=float(np.max(np.abs(x-y))),shape=list(x.shape))
        rows.append(row)
    return dict(a=str(a_folder),b=str(b_folder),images=rows,allBitwiseEqual=all(r['bitwiseEqual'] for r in rows))


def validate():
    checks=[]
    # Native multi-seed comparisons use the exact earlier saved images.
    for enabled in (True,False):
        folder=run('native-'+('on' if enabled else 'off'),config(enabled))
        comparison=compare(folder,ORIGINAL/'quality/gated-1')
        checks.append(comparison)
        write(OUT/'native-validation.json',checks)
        assert comparison['allBitwiseEqual'],comparison
        for sample in read(folder/'samples.json'):
            assert sample['statistics']['pointPrimaryHitCacheEnabled']==enabled
            assert sample['statistics']['pointPrimaryHitCacheBytes']==(1440*2560*3*16 if enabled else 0)
    comparison=compare(OUT/'native-on',OUT/'native-off')
    checks.append(comparison)
    write(OUT/'native-validation.json',checks)
    assert comparison['allBitwiseEqual']


def regress():
    checks=[]
    for case in ('point-32','point-hybrid','point-quilt','camera-miss-refresh','box-fallback','gaussian-fallback','repurpose-fallback','temporal-fallback'):
        folders=[]
        for enabled in (False,True):
            cfg=config(enabled)
            cfg['dimensions']=[144,256]
            cfg['seeds']=[100000,204729]
            opts=cfg['options']; lf=opts['lightFieldOptions']
            if case=='point-32':
                opts['samplesPerPixel']=32
            elif case=='point-hybrid':
                opts['reSTIRPathTracingOptions']['shiftMapping']='Hybrid'
            elif case=='point-quilt':
                cfg['dimensions']=[88,48]
                lf.update(representation='Quilt',rounds=1,randomDiskGeometry='None',randomDiskSampling='Distinct',neighbors='SpatialOnly')
            elif case=='camera-miss-refresh':
                cfg['seeds']=[100000]*4
                # Ungated proposals also exercise destinations that miss while
                # a neighboring source still carries a nonempty reservoir.
                lf.update(randomDiskGeometry='None',randomDiskSampling='Distinct')
                original=dict(position=[0,.28,1.2],target=[0,.28,0],up=[0,1,0])
                cfg['cameraSequence']=[original,
                    dict(position=[0,.28,1.2],target=[.5,.28,0],up=[0,1,0]),
                    dict(position=[0,.28,1.2],target=[0,.28,2.4],up=[0,1,0]),original]
            elif case in ('box-fallback','gaussian-fallback','repurpose-fallback'):
                lf.update(randomDiskGeometry='None',randomDiskSampling='Distinct',neighbors='SpatialOnly')
                if case=='repurpose-fallback':
                    lf['repurposing']=True
                    # Separate DI is only implemented for singleton targets.
                    opts['reSTIRPathTracingOptions']['sampleDI']=True
                else:
                    lf['filter']='Box' if case=='box-fallback' else 'Gaussian'
            else:
                opts['reSTIRPathTracingOptions']['useTemporalResampling']=True
            folder=run('regression/'+case+('-on' if enabled else '-off'),cfg)
            expected=enabled and case in ('point-32','point-hybrid','point-quilt','camera-miss-refresh')
            targets=cfg['dimensions'][0]*cfg['dimensions'][1]*(3 if lf['representation']=='DirectInterlaced' else 1)
            for row in read(folder/'samples.json'):
                assert row['statistics']['pointPrimaryHitCacheEnabled']==expected,(case,row)
                assert row['statistics']['pointPrimaryHitCacheBytes']==(targets*16 if expected else 0)
            if case=='camera-miss-refresh':
                rows=read(folder/'samples.json')
                images=[rgb(folder/r['image']) for r in rows]
                assert not np.array_equal(images[0],images[1]),'Camera change did not affect the render'
                assert np.count_nonzero(images[2])==0,'Expected an all-miss black view'
                assert np.array_equal(images[0].view(np.uint32),images[3].view(np.uint32)), 'Returning camera changed deterministic image'
            folders.append(folder)
        comparison=compare(*folders)
        checks.append(comparison)
        write(OUT/'regression-validation.json',checks)
        assert comparison['allBitwiseEqual'],comparison


def profile():
    assert all(c['allBitwiseEqual'] for c in read(OUT/'native-validation.json'))
    # Balanced order prevents always running the optimized version later.
    orders=[('off-coarse','on-coarse','on-fine','off-fine'),
            ('on-fine','off-fine','off-coarse','on-coarse'),
            ('on-coarse','off-coarse','off-fine','on-fine')]
    for repeat,order in enumerate(orders,1):
        for name in order:
            cfg=config(name.startswith('on'))
            cfg.update(phase='profile',seeds=[],validationCapture=False)
            cfg['options']['lightFieldOptions']['profileReuseStages']=name.endswith('fine')
            folder=run(f'profile/{name}-{repeat}',cfg)
            assert read(folder/'profile.json')['frame_count']==32


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['validate','regress','profile','all'])
    args=parser.parse_args()
    freeze()
    if args.phase in ('validate','all'): validate()
    if args.phase in ('regress','all'): regress()
    if args.phase in ('profile','all'): profile()
    manifest=read(OUT/'manifest.json')
    manifest['runtimeUnchanged']=manifest['runtimeHashes']==runtime_hashes(OUT/'runtime')
    assert manifest['runtimeUnchanged']
    manifest['status']='completed-'+args.phase
    write(OUT/'manifest.json',manifest)
    write(OUT/'progress.json',dict(running=None,completedPhase=args.phase,time=time.time()))
    print('COMPLETE',args.phase,flush=True)


if __name__=='__main__': main()

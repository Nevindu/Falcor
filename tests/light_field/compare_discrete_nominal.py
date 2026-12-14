"""Native Go fixed-work comparison; freezes inputs/runtime and runs sequentially.

Requires NumPy/OpenEXR. Uses the saved Gaussian 4/4 32-tree joint EPI recipe.
Only the nominal camera mode and measurement filter vary across four EPI arms.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'build/lf-epi-gaussian-x4-y4-32tree-equal-time/20261012T183635Z'
DEPLOY = ROOT / 'build/windows-ninja-msvc/bin/Release'
WORKER = Path(__file__).with_name('render_discrete_nominal_comparison.py')
CASES = [('continuous-point', 'Continuous', 'Point'), ('discrete-point', 'DiscreteNominal', 'Point'),
         ('continuous-gaussian', 'Continuous', 'Gaussian'), ('discrete-gaussian', 'DiscreteNominal', 'Gaussian')]
SEEDS = [100000 + 104729*i for i in range(8)]
IGNORE = shutil.ignore_patterns('*.pdb', '*.lib', '*.exp', '*.log', '*.pyc', '__pycache__', '.shadercache')

def read(p): return json.loads(p.read_text())
def write(p, j): p.write_text(json.dumps(j, indent=2, allow_nan=False, default=str)+'\n')
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def rgb(p):
    with OpenEXR.File(str(p)) as f:
        channels = f.channels()
        a = channels.get('RGB', channels.get('RGBA'))
        result = a.pixels[..., :3].copy() if a is not None else np.stack([channels[c].pixels for c in 'RGB'], -1)
    assert result.shape == (2560, 1440, 3) and np.isfinite(result).all() and result.min() >= 0 and result.max() > 0, p
    return result

def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    assert shutil.disk_usage(out).free > 8 * 2**30
    shutil.copytree(DEPLOY, out/'runtime', ignore=IGNORE)
    for p in (Path(__file__), WORKER): shutil.copy2(p, out/p.name)
    for name in ('cornell_box.pyscene', 'calibration.json'): shutil.copy2(OLD/name, out/name)
    base = read(OLD/'quality/reuse/settings.json')
    base['scene'] = str(out/'cornell_box.pyscene')
    lf = base['options']['lightFieldOptions']
    lf.update(calibrationProfile=str(out/'calibration.json'), interlacedViewMode='Continuous',
              epiOccupiedPeriods=False, separatePrimaryEmission=False, primarySampling='Independent')
    write(out/'base.json', base)
    runtime = {str(p.relative_to(out/'runtime')):sha(p) for p in (out/'runtime').rglob('*') if p.is_file()}
    source = {str(p.relative_to(ROOT)):sha(p) for folder in ('Source/Modules/ReSTIRPathTracing', 'Source/RenderPasses/PathTracer')
              for p in (ROOT/folder).rglob('*') if p.is_file()}
    manifest = dict(status='prepared', createdUTC=datetime.now(timezone.utc).isoformat(),
        runtimeHashes=runtime, rendererSourceHashes=source, priorContinuous=str(OLD/'quality/reuse'),
        camera=read(OLD/'quality/reuse/configuration.json')['camera'], dimensions=[1440,2560], seeds=SEEDS,
        fixedWork='32 initial RIS trees, three rounds, six neighbors, joint EPI Gaussian score sigma 4/4; no temporal reuse or repurposing',
        reference='Each arm has two independent 8192-SPP PT halves, 16384 SPP total; independent from quality seeds',
        timing='Three rotating-order processes per arm, 24 warmup + 16 measured frames; median of process medians',
        comparison='Fixed work, not equal time. Error measured against each mode/filter matching reference.',
        inputHashes={name:sha(out/name) for name in ('cornell_box.pyscene','calibration.json',WORKER.name,Path(__file__).name)})
    write(out/'manifest.json',manifest)
    return base,manifest

def config(base, case, phase):
    label, mode, filt = case
    cfg = copy.deepcopy(base)
    cfg.update(phase=phase, seeds=SEEDS)
    cfg['options']['lightFieldOptions'].update(interlacedViewMode=mode, filter=filt)
    if phase == 'reference':
        cfg['method']='pt'
        cfg['options'].update(useReSTIRPT=False, samplesPerPixel=64)
        cfg['options']['lightFieldOptions'].update(neighbors='None', rounds=1,
                                                   jointPoolBuilder='Analytic', jointNeighborSelection='RankedPool')
        cfg['referenceSeeds']=[[start+104729*i for i in range(128)] for start in (40000000,180000000)]
    return cfg

def launch(out, label, cfg, manifest):
    folder=out/label
    if (folder/'completion.json').exists():
        assert read(folder/'completion.json')['complete'] and read(folder/'settings.json')==cfg
        assert read(folder/'process-result.json')['exitCode']==0
        print('REUSE',label,flush=True)
        return folder
    folder.mkdir(parents=True, exist_ok=False)
    write(folder/'settings.json',cfg)
    write(out/'progress.json',dict(status='running',active=label))
    print('START',label,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('LF_')}
    env.update(LF_COMPARISON_OUTPUT=str(folder),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    start=time.perf_counter()
    with (folder/'process.log').open('w') as log:
        proc=subprocess.run([str(out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(out/WORKER.name)],
                            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=2400)
    write(folder/'process-result.json',dict(exitCode=proc.returncode,seconds=time.perf_counter()-start))
    assert proc.returncode==0 and read(folder/'completion.json')['complete'],label
    observed=read(folder/'configuration.json')
    assert observed['camera']==manifest['camera'] and observed['dimensions']==[1440,2560],label
    actual=read(folder/'effective-properties.json')
    def subset(a,b,path=''):
        for k,v in b.items():
            if k=='fixedSeed': continue
            if isinstance(v,dict): subset(a[k],v,path+k+'.')
            else: assert a[k]==v,(label,path+k,a[k],v)
    subset(actual,cfg['options'])
    if cfg['phase']=='quality':
        for row in read(folder/'samples.json'):
            rgb(folder/row['image'])
            s=row['statistics']
            for k in ('identityFailures','inverseFailures','repeatedIdentityFailures','reuseInverseFailures','reuseIdentityFailures'):
                assert s[k]==0,(label,k,s[k])
    print('PASS',label,flush=True)
    return folder

def run(out, resume=False):
    if resume:
        base,manifest=read(out/'base.json'),read(out/'manifest.json')
        assert all(sha(out/'runtime'/p)==h for p,h in manifest['runtimeHashes'].items()),'Runtime changed'
        assert all(sha(ROOT/p)==h for p,h in manifest['rendererSourceHashes'].items()),'Renderer source changed'
        assert all(sha(out/p)==h for p,h in manifest['inputHashes'].items()),'Inputs changed'
    else:
        base,manifest=prepare(out)
    for case in CASES:
        launch(out,'quality/'+case[0],config(base,case,'quality'),manifest)
    # The old Continuous output is reusable only if it still matches the current renderer.
    old_files=sorted((OLD/'quality/reuse').glob('sample-*.exr'))
    new=out/'quality/continuous-gaussian'
    old_check=[]
    for old,row in zip(old_files,read(new/'samples.json')):
        a,b=rgb(old),rgb(new/row['image'])
        old_check.append(dict(seed=row['seed'],bitwiseEqual=bool(np.array_equal(a.view('u4'),b.view('u4'))),maxAbs=float(abs(a-b).max())))
    write(out/'historical-continuous-check.json',old_check)
    for case in CASES:
        launch(out,'reference/'+case[0],config(base,case,'reference'),manifest)
    for repeat in range(3):
        order=CASES[repeat:]+CASES[:repeat]
        for case in order:
            launch(out,f'timing/r{repeat}/'+case[0],config(base,case,'timing'),manifest)
    assert all(sha(out/'runtime'/p)==h for p,h in manifest['runtimeHashes'].items()),'Runtime changed'
    assert all(sha(ROOT/p)==h for p,h in manifest['rendererSourceHashes'].items()),'Renderer source changed'
    assert all(sha(out/p)==h for p,h in manifest['inputHashes'].items()),'Inputs changed'
    # Require every exposed setting other than mode/filter to be identical across EPI arms.
    effective=[]
    for case in CASES:
        e=read(out/'quality'/case[0]/'effective-properties.json')
        e.pop('fixedSeed',None)
        for k in ('interlacedViewMode','filter'): e['lightFieldOptions'].pop(k)
        effective.append(e)
    assert all(e==effective[0] for e in effective),'Unexpected setting differences'
    manifest['status']='renders-complete'
    write(out/'manifest.json',manifest)
    write(out/'progress.json',dict(status='renders-complete'))
    print('ALL_RENDERS_COMPLETE',out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true',help='Reuse only completed, settings-identical processes')
    args=parser.parse_args()
    run(args.output.resolve(),args.resume)

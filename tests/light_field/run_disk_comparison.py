"""Native RandomScreenDisk control versus joint selection; saved 4096-spp PT reference."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import OpenEXR

ROOT=Path(__file__).resolve().parents[2]
DEPLOY=ROOT/'build/windows-ninja-msvc/bin/Release'
parser=argparse.ArgumentParser()
parser.add_argument('--baseline',type=Path,required=True)
parser.add_argument('--output',type=Path)
parser.add_argument('--analyze-only',action='store_true')
args=parser.parse_args()
baseline=args.baseline.resolve()
out=args.output or ROOT/'build/lf-disk-comparison'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out=out.resolve()
out.mkdir(parents=True,exist_ok=args.analyze_only)
print('DISK_COMPARISON_DIRECTORY',out,flush=True)
settings=json.loads((baseline/'settings.json').read_text())
assert settings['referenceSPP']==4096 and len(settings['seeds'])==8
sys.dont_write_bytecode=True
scorer_dir=ROOT.parent/'Reservoir-Splatting/tools/area_restir_lf'
sys.path.insert(0,str(scorer_dir))
from fast_primary_metrics import PrimaryScorer

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with OpenEXR.File(str(path)) as f: a=next(iter(f.channels().values())).pixels[...,:3].copy()
    assert a.shape==(2560,1440,3) and np.isfinite(a).all() and np.all(a>=0) and np.any(a>0),path
    return a
def provenance():
    hashes={}
    for folder,prefix in [('Source/Modules/ReSTIRPathTracing','ReSTIRPathTracing'),('Source/RenderPasses/PathTracer','RenderPasses/PathTracer')]:
        for p in (ROOT/folder).glob('*.slang'):
            assert p.read_bytes()==(DEPLOY/'shaders'/prefix/p.name).read_bytes(),p
            hashes[str(p.relative_to(ROOT))]=sha(p)
    for name in ['Mogwai.exe','Falcor.dll','plugins/PathTracer.dll']: hashes[name]=sha(DEPLOY/name)
    return hashes
reference_path=next((baseline/'PT').glob('pt-4096spp.*.exr'))
scorer=PrimaryScorer(read(reference_path))
old_protocol=json.loads((baseline/'metrics-reservoir-splatting-v2.json').read_text())
assert scorer.metadata==old_protocol['protocol']
for name,digest in old_protocol['scorerSHA256'].items(): assert sha(scorer_dir/name)==digest
calibration=Path(settings['baseConfiguration']['options']['lightFieldOptions']['calibrationProfile'])
assert calibration.read_bytes()==(baseline/'calibration.json').read_bytes()
cases=[(f'Disk-r{radius}-{rounds}round','RandomScreenDisk','RankedPool',rounds,radius) for radius in [4,8,16] for rounds in [1,3]]
cases += [(f'{mode}-{rounds}round','JointSpatioAngular',mode,rounds,8) for mode in ['RankedPool','Weighted'] for rounds in [1,3]]
hashes=provenance()
if not args.analyze_only:
    (out/'provenance.json').write_text(json.dumps(hashes,indent=2))
    (out/'runner.py').write_bytes(Path(__file__).read_bytes())
    (out/'render_selection_quality.py').write_bytes((ROOT/'tests/light_field/render_selection_quality.py').read_bytes())
    (out/'git-state.txt').write_text(subprocess.check_output(['git','status','--short','--untracked-files=all'],cwd=ROOT,text=True))
    (out/'manifest.json').write_text(json.dumps(dict(baseline=str(baseline),reference=str(reference_path),referenceSHA256=sha(reference_path),
        referenceSPP=4096,seeds=settings['seeds'],metricProtocol=scorer.metadata,scorerSHA256=old_protocol['scorerSHA256'],
        shiftSuccess='positive shifted target and positive Jacobian / attempted shifts from positive-weight source reservoirs',
        quality='eight raw 1-spp frames; no temporal reuse; repurposing OFF; fixed camera'),indent=2))
rows=[]
for name,neighbors,mode,rounds,radius in cases:
    directory=out/name
    if not args.analyze_only:
        directory.mkdir()
        case=copy.deepcopy(settings)
        case.update(mode=mode,rounds=rounds,qualityProfile=True)
        case['baseConfiguration']['options']['lightFieldOptions'].update(neighbors=neighbors,spatialRadius=radius,
            spatialNeighbors=6 if neighbors=='RandomScreenDisk' else 3,angularNeighbors=0 if neighbors=='RandomScreenDisk' else 3,
            measureReuseSuccess=True)
        (directory/'settings.json').write_text(json.dumps(case,indent=2))
        env={k:v for k,v in os.environ.items() if not k.startswith('LF_')}
        env.update(LF_QUALITY_OUTPUT=str(directory),LF_QUALITY_SETTINGS=str(directory/'settings.json'))
        print('START',name,flush=True)
        start=time.perf_counter()
        with (directory/'process.log').open('w') as log:
            try:
                process=subprocess.run([str(DEPLOY/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(ROOT/'tests/light_field/render_selection_quality.py')],
                    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
                code=process.returncode
            except subprocess.TimeoutExpired: code=-1
        (directory/'process-result.json').write_text(json.dumps(dict(exitCode=code,processReaped=True,seconds=time.perf_counter()-start),indent=2))
        assert code==0,directory/'process.log'
    cfg=json.loads((directory/'configuration.json').read_text())
    assert cfg['camera']==json.loads((baseline/'PT/configuration.json').read_text())['camera']
    values=[]; identical=True
    for index,seed in enumerate(settings['seeds']):
        image=read(next(directory.glob(f'sample-{index:02d}.*.exr')))
        values.append(dict(seed=seed,**scorer(image)))
        if neighbors!='RandomScreenDisk':
            old=read(next((baseline/name).glob(f'sample-{index:02d}.*.exr')))
            identical &= np.array_equal(image.view(np.uint32),old.view(np.uint32))
    summary={key:dict(mean=float(np.mean([v[key] for v in values])),standardError=float(np.std([v[key] for v in values],ddof=1)/np.sqrt(len(values))))
             for key in ['mape_subpixel','rmse_subpixel','relrmse_subpixel']}
    frames=json.loads((directory/'samples.json').read_text())
    success={}
    for direction in ['Forward','Reverse']:
        attempted=sum(f['statistics'][f'reuse{direction}Shifts'] for f in frames)
        positive=sum(f['statistics'][f'reuse{direction}Positive'] for f in frames)
        assert 0 <= positive <= attempted
        success[direction]=dict(attempted=attempted,positive=positive,fraction=positive/attempted)
    timing={}
    for phase, data in json.loads((directory/'timings.json').read_text()).items():
        events={k:float(np.mean(v['records'])) for k,v in data['profiler']['events'].items() if k.endswith('/gpu_time')}
        timing[phase]=dict(wallMeanMs=float(np.mean(data['wallSamplesMs'])),wallSamplesMs=data['wallSamplesMs'],gpuEvents=events)
    rows.append(dict(case=name,neighbors=neighbors,selection=mode,rounds=rounds,radius=radius,metrics=summary,perSeed=values,
        shiftSuccess=success,timing=timing,baselineImagesIdentical=identical if neighbors!='RandomScreenDisk' else None))
    (out/'report.json').write_text(json.dumps(rows,indent=2))
    print('COMPLETE',name,json.dumps(dict(metrics=summary,staticMs=timing['static']['wallMeanMs'],movingMs=timing['moving']['wallMeanMs'],success=success)),flush=True)
assert provenance()==hashes
print('DISK_COMPARISON_COMPLETE',out,flush=True)

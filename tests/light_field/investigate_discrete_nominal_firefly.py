"""Untimed native ablations for Point seed 309458; keeps the comparison runtime immutable."""
import copy
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from compare_discrete_nominal import ROOT, read, write, rgb, sha

PARENT=ROOT/'build/lf-discrete-nominal-native/20261021T184200Z'
OUT=ROOT/'build/lf-discrete-nominal-firefly/20261021T185640Z'
PIXELS=[(526,437,0),(526,436,1),(526,437,1)]

def config(**changes):
    cfg=copy.deepcopy(read(PARENT/'quality/discrete-point/settings.json'))
    cfg['seeds']=[309458]
    cfg['options']['lightFieldOptions'].update(changes)
    return cfg

def launch(label,cfg,runtime=None,worker=None):
    folder=OUT/label
    if (folder/'completion.json').exists():
        assert read(folder/'settings.json')==cfg
        print('REUSE',label,flush=True)
        return folder
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/'settings.json',cfg)
    write(OUT/'progress.json',dict(active=label,status='running'))
    env={k:v for k,v in os.environ.items() if not k.startswith('LF_')}
    env.update(LF_COMPARISON_OUTPUT=str(folder),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    print('START',label,flush=True)
    start=time.perf_counter()
    with (folder/'process.log').open('w') as log:
        result=subprocess.run([str((runtime or PARENT/'runtime')/'Mogwai.exe'),'--headless','--device-type','d3d12',
            '--script',str(worker or PARENT/'render_discrete_nominal_comparison.py')],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
    write(folder/'process-result.json',dict(exitCode=result.returncode,seconds=time.perf_counter()-start))
    assert result.returncode==0 and read(folder/'completion.json')['complete'],label
    assert read(folder/'configuration.json')['camera']==read(PARENT/'manifest.json')['camera']
    values=[]
    for r in read(folder/'samples.json'):
        image=rgb(folder/r['image'])
        values.append(dict(seed=r['seed'],values=[float(image[y,x,c]) for x,y,c in PIXELS]))
    write(folder/'focused-values.json',values)
    print('PASS',label,values,flush=True)
    return folder

def ablations():
    baseline=config(); baseline['seeds']=[309458,309458]
    cases=[('repeat',baseline),('indexed',config(epiLookup='Indexed')),
           ('cache-off',config(cachePointPrimaryHits=False)),
           ('initial-only',config(neighbors='None',jointPoolBuilder='Analytic',jointNeighborSelection='RankedPool',rounds=1)),
           ('one-round',config(rounds=1)),('two-rounds',config(rounds=2))]
    for label,cfg in cases: launch('ablations/'+label,cfg)
    original=rgb(PARENT/'quality/discrete-point/sample-02.PathTracer.color.0.exr')
    checks={}
    for label in ('repeat','indexed','cache-off'):
        f=OUT/'ablations'/label
        checks[label]=[bool(np.array_equal(rgb(f/r['image']).view('u4'),original.view('u4'))) for r in read(f/'samples.json')]
    write(OUT/'ablation-equivalence.json',checks)
    print('EQUIVALENCE',checks,flush=True)

if __name__=='__main__': ablations()

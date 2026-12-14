"""Quality-only S/SS/SSA prefix control; identical frozen CoffeeMaker benchmark runtime."""
from pathlib import Path
import shutil
import numpy as np
import benchmark_coffee_ssa_rgb as c

b=c.b
OUT=c.ROOT.parent/'output/coffeemaker-ssa-investigation/rounds'

def main():
    b.idle();OUT.mkdir(parents=True,exist_ok=True);b.OUT=OUT
    src=b.read(c.OUT/'manifest.json')
    assert b.hashes(c.OUT/'runtime')==src['runtimeHashes']
    b.write(OUT/'manifest.json',dict(camera=src['camera'],runtime=str(c.OUT/'runtime'),runtimeHashes=src['runtimeHashes'],
        purpose='S and SS quality-only prefixes of saved SSA, final conditional physical-channel shade at each tested endpoint; no equal-time claim'))
    shutil.copy2(c.OUT/'worker.py',OUT/'worker.py')
    meta=b.read(c.OUT/'reference.json');ref=np.load(meta['path']);result={}
    for rounds in (1,2,3):
        if rounds<3:
            cfg=c.config('ssa','quality');lf=cfg['options']['lightFieldOptions'];lf.update(rounds=rounds,epiDirectSpatialRounds=rounds)
            folder=b.launch('s'*rounds+'/quality',cfg,runtime=c.OUT/'runtime')
        else:folder=c.OUT/'ssa/quality'
        rows=c.s.score(folder,ref);name='s'*rounds if rounds<3 else 'ssa'
        result[name]=dict(path=str(folder),perSeed=rows,means={k:float(np.mean([r[k] for r in rows])) for k in c.s.KEYS})
        b.write(OUT/'results.json',result);print(name,result[name]['means'],flush=True)
    assert b.hashes(c.OUT/'runtime')==src['runtimeHashes']

if __name__=='__main__':main()

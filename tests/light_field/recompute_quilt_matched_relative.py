"""Rescore retained decoupled SSA and PT27 captures; never launch a renderer."""
from pathlib import Path
import json
import numpy as np
from single_view_equal_time import read,sha,rgb

WORK=Path(__file__).resolve().parents[3]
BASE=WORK/'Falcor/build/lf-quilt-lambertian-support'
RUN=BASE/'20261029/ssa8-decoupled-matched-pt'
OUT=WORK/'output/quilt-matched-relative-rescore';OUT.mkdir(parents=True,exist_ok=True)
old=read(RUN/'analysis/scores.json');sources=read(RUN/'quality-sources.json');timing=read(RUN/'matching.json')['timing']
ref=np.zeros((4092,4092,3),'f8');total=0
for r in old['referenceInputs']:
    p=Path(r['path']);assert sha(p)==r['sha256']
    ref+=rgb(p).astype('f8')*r['spp'];total+=r['spp']
assert total==old['referenceSPP'];ref/=total
mask=np.load(BASE/'20261028/analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)
ref[mask]=0;w=np.array([.2126,.7152,.0722]);yr=ref@w
eps=.01*ref.mean();epsy=.01*yr.mean();rows=[]
for arm,key in [('decoupled','decoupled'),('pt','PT-27')]:
    measured=[]
    for r in sources[key]:
        p=Path(r['path']);assert sha(p)==r['sha256'];im=rgb(p);im[mask]=0;s=np.zeros(4)
        for start in range(0,4092,64):
            rr=ref[start:start+64];e=im[start:start+64].astype('f8')-rr;y=e@w
            s+=[np.sum(e*e),np.sum((e/(rr+eps))**2),np.sum(y*y),np.sum((y/(yr[start:start+64]+epsy))**2)]
        s/=np.array([ref.size,ref.size,yr.size,yr.size]);measured.append(dict(seed=r['seed'],values=s.tolist(),source=r))
        print(arm,len(measured),flush=True)
    avg=np.mean([r['values'] for r in measured],axis=0)
    row=dict(arm=arm,timeMs=timing[arm]['medianMs'],perSeed=measured)
    for k,vals in zip(['RGB','Rec709'],[avg[:2],avg[2:]]):
        row[k]=dict(MSE=vals[0],RMSE=np.sqrt(vals[0]),relMSE=vals[1],relRMSE=np.sqrt(vals[1]))
    rows.append(row)
result=dict(formula='sqrt(mean(((I-R)/(R+0.01*mean(R)))**2))',aggregation='sqrt(mean per-seed MSE), 16 seeds',emission='Fixed emitter mask zeroed; full quilt denominator',epsilonRGB=eps,epsilonRec709=epsy,referenceInputs=old['referenceInputs'],rows=rows)
(OUT/'results.json').write_text(json.dumps(result,indent=2))
for r in rows:print(json.dumps({k:v for k,v in r.items() if k!='perSeed'}))

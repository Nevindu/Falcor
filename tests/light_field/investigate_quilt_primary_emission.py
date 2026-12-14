"""Controlled primary-emission toggle for the completed quilt view ablation."""
from pathlib import Path
import shutil
import numpy as np
from benchmark_quilt_view_ablation import Campaign, ROOT, ARMS, score_error
from single_view_equal_time import read,write,rgb

BASE=ROOT/'build/lf-quilt-view-ablation/20261022'
OUT=ROOT/'build/lf-quilt-view-investigation/emission-separated'
OUT.mkdir(parents=True,exist_ok=True)
# Reuse the audited worker and original experiment's source/deployed hashes.
# Construct settings before redirecting output so scene/calibration stay identical.
campaign=Campaign(BASE)
configs={a:campaign.cfg(a,'quality') for a in ARMS}
for a,c in configs.items():
    original=read(BASE/'quality'/a/'settings.json')
    assert c==original
    c['options']['lightFieldOptions']['separatePrimaryEmission']=True
shutil.copy2(BASE/'worker.py',OUT/'worker.py')
shutil.copy2(BASE/'native-device-camera.json',OUT/'native-device-camera.json')
campaign.out=OUT
write(OUT/'protocol.json',dict(parent=str(BASE),change={'separatePrimaryEmission':True},
    unchanged='All other settings, eight seeds, camera, scene, calibration, renderer, reference',
    reference=str(BASE/'reference.exr'),sourceHashes=campaign.manifest['rendererHashes']))
for a in ARMS:campaign.launch('quality/'+a,configs[a])
reference=rgb(BASE/'reference.exr').astype('f8')
emitter=reference.max(axis=2)>20
regions={'all':np.ones(emitter.shape,dtype=bool),'emitter':emitter,'non_emitter':~emitter}
epsilon=read(BASE/'reference.json')['epsilon']
results={}
for a in ARMS:
    rows=[];folder=OUT/'quality'/a
    for row in read(folder/'samples.json'):
        image=rgb(folder/row['image']).astype('f8');error=image-reference
        sq=np.mean(error*error,axis=2);relsq=np.mean((error/(reference+epsilon))**2,axis=2)
        rows.append(dict(seed=row['seed'],image=str((folder/row['image']).relative_to(OUT)),
            **score_error(error,reference,epsilon),regions={k:dict(mse=float(sq[m].mean()),
                rmse=float(np.sqrt(sq[m].mean())),relmse=float(relsq[m].mean()),
                relrmse=float(np.sqrt(relsq[m].mean())),totalSSEShare=float(sq[m].sum()/sq.sum()))
                for k,m in regions.items()}))
    results[a]=dict(samples=rows,RMSE=float(np.mean([r['RMSE'] for r in rows])),
        relRMSE=float(np.mean([r['relRMSE'] for r in rows])),
        perViewRMSE=np.mean([r['perViewRMSE'] for r in rows],axis=0).tolist(),
        regions={k:{metric:float(np.mean([r['regions'][k][metric] for r in rows]))
                 for metric in ('mse','rmse','relmse','relrmse','totalSSEShare')} for k in regions})
    write(OUT/'results.json',results)
    print(a,{k:v for k,v in results[a].items() if k not in ('samples','perViewRMSE')},flush=True)
campaign.check_runtime()
write(OUT/'completion.json',dict(complete=True,rendererUnchanged=True))

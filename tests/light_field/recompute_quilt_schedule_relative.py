"""Read-only HDR rescoring; no rendering. Common retained seed across schedules."""
from pathlib import Path
import json
import sys
import numpy as np
from single_view_equal_time import read, sha, rgb

WORK = Path(__file__).resolve().parents[3]
BASE = WORK/'Falcor/build/lf-quilt-lambertian-support'
support = '--support' in sys.argv
A = BASE/('20261029/angular-support-decoupled/analysis' if support else '20261029/schedule-decoupled/analysis')
OUT = WORK/('output/quilt-support-relative-rescore' if support else 'output/quilt-schedule-relative-rescore')
OUT.mkdir(parents=True, exist_ok=True)
meta = read(A/'cache/reference.json')
ref = np.zeros((4092,4092,3), dtype='f8')
total = 0
for i, r in enumerate(meta['inputs']):
    p = Path(r['path']); assert sha(p) == r['sha256']
    ref += rgb(p).astype('f8')*r['spp']; total += r['spp']
    print(f'Reference {i+1}/{len(meta["inputs"])}', flush=True)
assert total == meta['spp']
ref /= total
mask = np.load(BASE/'20261028/analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)
ref[mask] = 0
w = np.array([.2126,.7152,.0722])
yref = ref@w
eps_rgb = .01*ref.mean(); eps_y = .01*yref.mean()
summaries=read(A/'summary.json')['rows']
times = {r['arm' if support else 'schedule']:r['timeMs'] for r in summaries}
rows=[]
for arm in times:
    r=read(A/f'captures/{arm}/27182819.json'); p=Path(r['source']['path'])
    assert sha(p)==r['source']['sha256']
    im=rgb(p); im[mask]=0
    sums=np.zeros(4)
    for start in range(0,4092,64):
        x=im[start:start+64].astype('f8'); rr=ref[start:start+64]
        d=x-rr; dy=d@w
        sums += [np.sum(d*d), np.sum((d/(rr+eps_rgb))**2),
                 np.sum(dy*dy), np.sum((dy/(yref[start:start+64]+eps_y))**2)]
    sums /= np.array([ref.size,ref.size,yref.size,yref.size])
    assert np.isclose(sums[0],r['metrics']['RGB']['mse'],rtol=1e-10)
    row=dict(schedule=arm,seed=r['seed'],timeMs=times[arm],source=r['source'])
    for k,(m,rel) in zip(['RGB','Rec709'],[sums[:2],sums[2:]]):
        row[k]=dict(MSE=m,RMSE=np.sqrt(m),relMSE=rel,relRMSE=np.sqrt(rel),timeMSE=times[arm]*m,timeRelMSE=times[arm]*rel)
    rows.append(row); print(json.dumps(row),flush=True)
result=dict(scope='One common retained full-quilt seed; not the original 16-seed aggregate',
    formula='sqrt(mean(((I-R)/(R+0.01*mean(R)))**2))',
    emission='Fixed primary-emitter mask set to zero before all metrics; full-quilt denominator retained',
    epsilonRGB=eps_rgb,epsilonRec709=eps_y,reference=meta,rows=rows)
(OUT/'results.json').write_text(json.dumps(result,indent=2))
lines=['# Decoupled quilt schedule: retained-seed relative-error rescore','',result['scope'], '',result['formula'],'']
for k in ['Rec709','RGB']:
    lines += [f'## {k}','','| Schedule | Frame ms | RMSE | relRMSE | Time × RMSE² | Time × relRMSE² |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        q=r[k];lines.append(f'| {r["schedule"]} | {r["timeMs"]:.3f} | {q["RMSE"]:.6f} | {q["relRMSE"]:.6f} | {q["timeMSE"]:.6f} | {q["timeRelMSE"]:.6f} |')
    lines.append('')
(OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')

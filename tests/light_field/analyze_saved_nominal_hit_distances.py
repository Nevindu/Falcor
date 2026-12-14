"""Offline geometry analysis of retained nominal Cornell diagnostics; no renderer."""
import json, hashlib, sqlite3, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'build/epi-analysis-deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUN=Path('D:/Falcor9-Benchmarks/cornell-nominal-band-sweep-rect/20261112T155921945476Z')
RECT=Path('D:/Falcor9-Benchmarks/cornell-ssa-sameview-rect/20261112T110746331193Z')
PRIOR=Path('D:/Falcor9-Benchmarks/cornell-ssa-nominal-residual-2-4/20261112T122508667134Z')
out=RUN/'primary-hit-analysis';out.mkdir(exist_ok=True)
sources={};hashes={}
def load(folder,seed=27182819):
    sample=next(r for r in json.loads((folder/'samples.json').read_text()) if r['seed']==seed)
    meta=sample['neighbors'];n=meta['sampleCount'];rounds=meta['rounds'];slots=meta['slots']
    p=folder/Path(meta['path']).name
    paths=[p,Path(str(p)+'.compat-target.f32'),Path(str(p)+'.compat-source.f32')]
    for f in paths:hashes[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    ids=np.fromfile(paths[0],dtype='<u4').reshape(rounds,n,slots)
    target=np.fromfile(paths[1],dtype='<f4').reshape(n,6).astype('f8')
    source=np.fromfile(paths[2],dtype='<f4').reshape(rounds,n,slots,6).astype('f8')
    assert meta['compatibilityGeometry']=='InitialPrimaryHit'
    return dict(ids=ids,target=target,source=source,seed=seed,meta=meta,path=str(folder))
sources['rect8']=load(RECT/'rectangle/diagnostic')
sources['r10_8']=load(RECT/'r10/diagnostic')
sources['r10_4']=load(PRIOR/'residual4/diagnostic')
sources['r10_2']=load(PRIOR/'residual2/diagnostic')
assert np.array_equal(sources['rect8']['ids'][2],sources['r10_8']['ids'][2])
assert np.array_equal(sources['rect8']['source'][2],sources['r10_8']['source'][2])
assert all(np.array_equal(sources['rect8']['target'],s['target']) for s in sources.values())
def measure(s,round_index):
    ids=s['ids'][round_index];tp=s['target'][:,:3,None].transpose(0,2,1)
    tn=s['target'][:,None,3:];sp=s['source'][round_index,...,:3];sn=s['source'][round_index,...,3:]
    selected=ids!=0xffffffff
    target_hit=np.sum(tn*tn,axis=-1)>.5
    source_hit=np.sum(sn*sn,axis=-1)>.5
    finite=np.all(np.isfinite(sp),axis=-1)&np.all(np.isfinite(tp),axis=-1)
    valid=selected&target_hit&source_hit&finite
    delta=sp-tp;distance=np.linalg.norm(delta,axis=-1)*1000
    plane=abs(np.sum(delta*tn,axis=-1))*1000
    dot=np.sum(tn*sn,axis=-1)
    same=valid&(dot>.999)&(plane<.01)
    d=distance[valid]
    target_counts=valid.sum(axis=-1);good=target_counts>0
    target_means=np.sum(np.where(valid,distance,0),axis=-1)[good]/target_counts[good]
    r=dict(seed=s['seed'],round=round_index+1,samples=len(ids),selected=int(selected.sum()),validHitPairs=int(valid.sum()),
        fill=float(selected.sum()/len(ids)),invalidHitSelected=int(np.sum(selected&~valid)),
        meanMm=float(d.mean()),medianMm=float(np.median(d)),p95Mm=float(np.quantile(d,.95)),p99Mm=float(np.quantile(d,.99)),maxMm=float(d.max()),
        targetBalancedMeanMm=float(target_means.mean()),under1mmPercent=float(100*np.mean(d<=1)),
        under5mmPercent=float(100*np.mean(d<=5)),under10mmPercent=float(100*np.mean(d<=10)),
        differentTangentPlanePercent=float(100*np.sum(valid&~same)/valid.sum()),normalDotMin=float(dot[valid].min()))
    return r,d
stats={};curves={}
for name,s in sources.items():
    stats[name]=[]
    for round_index in range(3):
        r,d=measure(s,round_index);stats[name].append(r)
        if round_index==2:curves[name]=d
result=dict(sourcePaths={k:v['path'] for k,v in sources.items()},sourceHashes=hashes,seed=27182819,
    units='millimetres: Euclidean world-space distance multiplied by 1000; Cornell height 0.55 m',
    rectVsR10AngularIDsAndPositionsBitwise=True,allTargetGeometryBitwise=True,stats=stats,
    limitation='Sweep retained hashes/fill, not raw IDs/positions. These are earlier diagnostic captures. Residual 2/4 used R10 S; rectangle default is exact saved rectangle S. No new renders. Geometry only, no transport Jacobians or contribution weights.')
(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# Saved nominal primary-hit distances','',
'Offline analysis only. No renderer launched. The current compact sweep retained hashes and aggregate fill, not raw IDs or world-space hit geometry. Exact per-band world-distance distributions cannot be recovered from those hashes.','',
'This analysis uses earlier retained GPU primary-hit captures at native diffuse Cornell, DiscreteNominal Point, 18.409167 mm/view, one tree, gated SSA, seed 27182819 and 4,095 sampled targets. Distance is ||P_source − P_target|| in millimetres (scene units metres). Only selected pairs with valid target and source hits enter distance statistics. Statistics weight each selected pair equally; a target-balanced mean is also saved.','',
'## Rectangle default 4/1/8','',
'| Round | Accepted /6 | Valid hit pairs | Mean mm | Median mm | P95 mm | Within 1 mm % | Within 5 mm % |','|---|---:|---:|---:|---:|---:|---:|---:|']
for label,r in zip(['S1','S2','A'],stats['rect8']):lines.append(f"| {label} | {r['fill']:.3f} | {r['validHitPairs']} | {r['meanMm']:.3f} | {r['medianMm']:.3f} | {r['p95Mm']:.3f} | {r['under1mmPercent']:.2f} | {r['under5mmPercent']:.2f} |")
lines+=['','## Angular residual comparison','',
'All use ±4 views, ±1 row and the same diagnostic seed/target grid. Residuals 2 and 4 were captured with R10 spatial rounds, not the new rectangular sweep. At residual 8 the R10 and rectangular A selected IDs **and source hit positions match bitwise**, and all four captures have bitwise-identical target geometry. This supports comparison of the saved angular geometry, but does not turn the old R10 renders into rectangular quality measurements or prove parity for uncaptured bands.','',
'| Residual ±px | Source S | Accepted /6 | Mean mm | Median mm | P95 mm | Within 1 mm % | Different tangent plane % |','|---|---|---:|---:|---:|---:|---:|---:|']
for rx,key in [(2,'r10_2'),(4,'r10_4'),(8,'rect8')]:
    r=stats[key][2];lines.append(f"| {rx} | {'Rectangle' if key=='rect8' else 'R10'} | {r['fill']:.3f} | {r['meanMm']:.3f} | {r['medianMm']:.3f} | {r['p95Mm']:.3f} | {r['under1mmPercent']:.2f} | {r['differentTangentPlanePercent']:.3f} |")
lines+=['','Same tangent plane is only a geometric proxy: normal dot >0.999 and plane separation <0.01 mm. No primitive-identity claim. Gates retain compatible surfaces, but distance alone does not establish visibility, a successful shift, Jacobian quality or independent lighting information.','',
'For a direct comparison of sweep finalists, capture only sampled target/source positions, normals and selected IDs for 4/1/8, 4/1/4, 4/2/4, 8/0/8 and 8/1/4, using identical seeds and the frozen rectangular configuration. Existing GPU caches contain the required primary-hit data; a compact readback avoids the legacy writer’s large reservoir-bank side files. This requires short diagnostic renders, not new PT references or a repeat of the full sweep.','',
'Sources:',*['- '+k+': `'+v['path']+'`' for k,v in sources.items()],'']
(out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
fig,ax=plt.subplots(figsize=(7,4.2),layout='constrained')
for key,label,color in [('r10_2','±2 px · R10','#7791a8'),('r10_4','±4 px · R10','#4779bd'),('rect8','±8 px · Rect','#008877')]:
    d=np.sort(curves[key]);ax.plot(d,100*np.arange(1,len(d)+1)/len(d),label=label,color=color,lw=2)
ax.set(xlabel='Hit distance (mm)',ylabel='Selected pairs (%)',title='Angular neighbours',xlim=(0,20),ylim=(0,100))
ax.spines[['right','top']].set_visible(False);ax.grid(alpha=.2);ax.legend(frameon=False)
for ext in ['png','svg']:fig.savefig(out/('hit-distance-cdf.'+ext),dpi=180)
plt.close(fig)
import shutil
shutil.copy2(__file__,out/Path(__file__).name)
print(json.dumps(result['stats'],indent=2))

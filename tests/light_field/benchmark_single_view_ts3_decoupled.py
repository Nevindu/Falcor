"""Decoupled T-S3 versus normal PT, preserving all preceding campaigns."""
import copy
import shutil
from pathlib import Path
import numpy as np
import benchmark_single_view_ts3_plain_pt as h
import benchmark_single_view_ts3 as old

b = h.b
BASE = h.BASE
OUT = BASE / 'decoupled'
BASE_CONFIG = h.config


def config(kind, phase, spp=1, seeds=None):
    c = BASE_CONFIG(kind, phase, spp, seeds)
    if kind == 'ts3':
        c['options']['reSTIRPathTracingOptions']['useDecoupledShading'] = True
    return c


def prepare():
    h.OUT = OUT
    h.config = config
    h.prepare()
    p = OUT / 'manifest.json'
    m = b.read(p)
    m.update(protocol='Decoupled shading ON for single-view T-S3+ReSTIR DI. One tree,T then one S pass with3 neighbors,radius20,history20,Hybrid,6 bounces,RR off. Native1440x2560 point,original CoffeeMaker materials and horizontal camera trajectory. Normal PT has RTXDI and ReSTIR PT OFF,NEE+MIS ON. No output-image accumulation.',
             storage='Keep new native quality images for reference refinement. Reuse frozen parent runtime. Copy reference sums only if refinement is necessary; never modify parent references or results.',
             timing='Three new process medians for decoupled T-S3 and adjacent normal-PT SPP bracket. Saved coupled timing is contextual only.',
             scoring='Same full linear RGB formulas;16 trajectories,frames4 and35. ms*(mean per-seed error)^2 and20k paired bootstrap. Refine references until estimated noise/error <=5%, up to131072SPP.')
    b.write(p,m)
    shutil.copy2(Path(__file__), OUT / Path(__file__).name)
    shutil.copy2(BASE/'camera.json',OUT/'camera.json')


def reference_meta(frame):
    p = OUT/f'references/frame-{frame}/reference.json'
    return b.read(p if p.exists() else BASE/f'references/frame-{frame}/reference.json')


def extend_reference(total):
    # The original reducer uses two independent float64 sums. Copy these once;
    # all further chunks and metadata belong exclusively to this experiment.
    for frame in h.FRAMES:
        src=BASE/f'references/frame-{frame}';dst=OUT/f'references/frame-{frame}'
        if not dst.exists():
            dst.mkdir(parents=True)
            for half in [0,1]:
                for suffix in ['json','npy']:
                    shutil.copy2(src/f'half-{half}.{suffix}',dst/f'half-{half}.{suffix}')
    old_out,old_launch=old.OUT,old.launch
    try:
        old.OUT=OUT
        old.launch=h.launch
        old.reference(total)
    finally:
        old.OUT,old.launch=old_out,old_launch


def score_folder(folder,frame,ref,meta,tm):
    rows=[]
    for t in b.read(folder/'trajectories.json'):
        c=next(x for x in t['frames'] if x['frame']==frame)
        rows.append(dict(seed=t['seed'],**old.metrics(b.rgb(folder/c['image'],[1440,2560]),ref)))
    assert [r['seed'] for r in rows]==h.SEEDS
    mean={k:float(np.mean([r[k] for r in rows])) for k in h.KEYS}
    return dict(mean=mean,perSeed=rows,timing=tm,timeError={k:tm['ms']*mean[k]**2 for k in h.KEYS},
                referenceNoiseFractions={k:meta['noise'][k]/min(r[k] for r in rows) for k in h.KEYS})


def compare(a,d):
    idx=np.random.default_rng(20261103).integers(0,len(h.SEEDS),(20000,len(h.SEEDS)))
    result={}
    for k in h.KEYS:
        x=np.array([r[k] for r in a['perSeed']]);y=np.array([r[k] for r in d['perSeed']])
        result[k]=dict(changePercent=100*(x.mean()/y.mean()-1),
                       ci95Percent=(100*(np.quantile(x[idx].mean(1)/y[idx].mean(1),[.025,.975])-1)).tolist(),
                       timeErrorRatio=a['timeError'][k]/d['timeError'][k])
    return result


def analyze(mt):
    result=dict(matching=mt,frames={},configuration=b.read(OUT/'manifest.json')['protocol'])
    coupled_time=b.read(BASE/'plain-pt/matching.json')['ts3']
    for frame in h.FRAMES:
        meta=reference_meta(frame);ref=np.load(meta['path']).astype('f8')
        arms=dict(ts3=score_folder(OUT/'campaign/ts31-quality',frame,ref,meta,mt['ts3']))
        arms['coupled']=score_folder(BASE/'campaign/ts31-quality',frame,ref,meta,coupled_time)
        comparisons={}
        for spp in [mt['lowerSPP'],mt['upperSPP']]:
            name=f'plainpt{spp}'
            arms[name]=score_folder(OUT/'campaign'/f'{name}-quality',frame,ref,meta,mt['ptTimings'][str(spp)])
            comparisons[name]=compare(arms['ts3'],arms[name])
        comparisons['coupled']=compare(arms['ts3'],arms['coupled'])
        result['frames'][str(frame)]=dict(arms=arms,comparisons=comparisons,reference=meta)
    result['referenceAccepted']=max(v for f in result['frames'].values() for a in f['arms'].values()
                                    for v in a['referenceNoiseFractions'].values())<=.05
    b.write(OUT/'results.json',result)
    return result


def report(r):
    mt=r['matching']
    lines=['# CoffeeMaker: decoupled T-S3 versus normal PT','',r['configuration'],'',
           'Only T-S3 final shading is changed from the preceding control. T-S3 still uses ReSTIR DI for direct lighting; normal PT uses conventional NEE/MIS and no reservoirs. Camera moves1mm/frame after four stationary frames. Geometry and lighting are static. Sixteen independent trajectories; no temporal image accumulation or denoising.','',
           f"Closest integer-SPP control: normal PT{mt['closestSPP']}. Both adjacent timing counts are scored. Coupled T-S3 images are rescored against the same reference; its timing comes from the prior control, rather than a new coupled run.",'',
           '| Frame | Method | ms | RMSE | relRMSE | MAPE | GRIS-style MAPE | t RMSE^2 | t relRMSE^2 | t MAPE^2 | t GRIS-MAPE^2 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for frame,f in r['frames'].items():
        for name,a in f['arms'].items():
            label={'ts3':'Decoupled T-S3 + ReSTIR DI','coupled':'Coupled T-S3 + ReSTIR DI (prior)'}.get(name,'Normal PT '+name.replace('plainpt','')+' SPP')
            lines.append('| '+' | '.join([frame,label,f"{a['timing']['ms']:.3f}",*[f"{a['mean'][k]:.6f}" for k in h.KEYS],*[f"{a['timeError'][k]:.6f}" for k in h.KEYS]])+' |')
    lines+=['','## Decoupled T-S3 changes','',
            '| Frame | Relative to | Metric | Error change | Paired 95% CI | Time-error change |',
            '|---|---|---|---:|---|---:|']
    for frame,f in r['frames'].items():
        for name,comp in f['comparisons'].items():
            for k,x in comp.items():
                lines.append(f"| {frame} | {name} | {k} | {x['changePercent']:+.2f}% | [{x['ci95Percent'][0]:+.2f}%, {x['ci95Percent'][1]:+.2f}%] | {100*(x['timeErrorRatio']-1):+.2f}% |")
    lines+=['','## Validation and conventions','',
            'All errors operate on linear native RGB. Regular relRMSE and MAPE use per-component reference plus0.01 times image mean. GRIS-style MAPE uses RGB absolute errors and a Rec709 grayscale-reference denominator. Time-error is milliseconds times the square of mean per-seed error, not mean squared per-seed error. Bootstrap intervals exclude timing and reference uncertainty.','',
            f"Reference passes the5% noise/error gate: {r['referenceAccepted']}.",'']
    for frame,f in r['frames'].items():
        frac=max(v for a in f['arms'].values() for v in a['referenceNoiseFractions'].values())
        lines.append(f"- Frame{frame}: {f['reference']['spp']} referenceSPP; largest noise/error fraction {frac:.2%}.")
    lines+=['',f"Decoupled process medians: {mt['ts3']['processMedians']}."]
    for n,t in sorted(mt['ptTimings'].items(),key=lambda x:int(x[0])):
        lines.append(f"- Normal PT{n}: {t['ms']:.3f}ms; process medians {t['processMedians']}.")
    lines+=['','Native replay checks: native-parity.json. Exact results: results.json. Reference changes, if needed, are isolated under this experiment; earlier references and results are preserved.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')


def run():
    prepare();mt=h.match();checks=[]
    for kind,spp in [('ts3',1),('plainpt',mt['lowerSPP']),('plainpt',mt['upperSPP'])]:
        folder=h.launch(f'{kind}{spp}-quality',config(kind,'quality',spp))
        replay=h.launch(f'{kind}{spp}-native-replay',config(kind,'quality',spp,[h.SEEDS[0]]))
        for a,d in zip(b.read(folder/'trajectories.json')[0]['frames'],b.read(replay/'trajectories.json')[0]['frames']):
            n=int(np.count_nonzero(b.rgb(folder/a['image']).view('u4')!=b.rgb(replay/d['image']).view('u4')))
            assert n==0,(kind,a['frame'],n)
            checks.append(dict(method=kind,spp=spp,frame=a['frame'],differentComponents=n))
    b.write(OUT/'native-parity.json',checks)
    while True:
        r=analyze(mt)
        total=max(f['reference']['spp'] for f in r['frames'].values())
        if r['referenceAccepted'] or total>=131072:break
        extend_reference(total*2)
    report(r)
    b.write(OUT/'progress.json',dict(complete=True,referenceAccepted=r['referenceAccepted'],referenceSPP=total,
                                   remainingFreeBytes=shutil.disk_usage(OUT).free))
    print('DECOUPLED_COMPLETE',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);a=p.parse_args()
    prepare() if a.action=='prepare' else run()

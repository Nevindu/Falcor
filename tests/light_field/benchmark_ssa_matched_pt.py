"""Explicit matched-frame PT bracket for the validated native SSA campaign."""
import argparse
import copy
from pathlib import Path
import shutil
import numpy as np
import benchmark_lf_baseline_ablation as b

ROOT=Path(__file__).resolve().parents[2]
SSA=ROOT.parent/'output/sameview-table-r10/benchmark-t1-ssa'
OUT=SSA/'matched-pt'
SEEDS=[27182819+104729*i for i in range(8)]
KEYS=('RMSE','relRMSE','MAPE')


def config(spp,phase):
    c=b.read(SSA/('quality/settings.json' if spp is None else 'reference/half-0-extra/settings.json'))
    c.update(phase=phase,seeds=SEEDS+[SEEDS[0]] if phase=='quality' else [])
    c['options']['lightFieldOptions'].update(profileReuseStages=False,measureReuseSuccess=False,neighborDiagnosticSamples=0)
    if spp is not None:c['options']['samplesPerPixel']=spp
    return c


def run(spp,phase,i=None):
    name='ssa' if spp is None else f'pt{spp}'
    return b.launch(f'{name}/{phase}'+('' if i is None else f'-{i}'),config(spp,phase),runtime=SSA/'runtime')


def timing(spp):
    med=[float(np.median(b.read(run(spp,'timing',i)/'timing.json')['samplesMs'])) for i in range(3)]
    return dict(ms=float(np.median(med)),processMedians=med)


def analyze():
    match=b.read(OUT/'matching.json'); prior=b.read(SSA/'results.json');meta=prior['reference']
    assert b.sha(meta['path'])==meta['sha256']
    assert b.hashes(SSA/'runtime')==b.read(SSA/'manifest.json')['runtimeHashes']
    ref=np.load(meta['path']);arms={};idx=np.random.default_rng(20261031).integers(0,8,(20000,8))
    for spp in (None,match['matchedSPP'],match['matchedSPP']+1):
        name='SSA' if spp is None else f'PT {spp}'
        folder=SSA/'quality' if spp is None else OUT/f'pt{spp}/quality'
        rows=b.score_folder(folder,ref)
        tm=match['ssa'] if spp is None else match['pt'][str(spp)]
        stats={}
        for k in KEYS:
            v=np.array([r[k] for r in rows]);mean=float(v.mean())
            stats[k]=dict(mean=mean,sampleStdDev=float(v.std(ddof=1)),meanBootstrap95=np.quantile(v[idx].mean(1),[.025,.975]).tolist(),
                timeError=tm['ms']/1000*mean**2,timeMeanSquaredError=tm['ms']/1000*float(np.mean(v*v)))
        ratios={k:meta['noise'][k]/min(r[k] for r in rows) for k in KEYS}
        arms[name]=dict(frameMs=tm['ms'],processMedians=tm['processMedians'],perSeed=rows,errors=stats,
            referenceNoiseFractions=ratios,referencePasses5Percent=max(ratios.values())<=.05)
    comparisons={}
    for n in (match['matchedSPP'],match['matchedSPP']+1):
        pt=arms[f'PT {n}']; comparisons[str(n)]={}
        for k in KEYS:
            a=np.array([r[k] for r in arms['SSA']['perSeed']]);z=np.array([r[k] for r in pt['perSeed']])
            comparisons[str(n)][k]=dict(ssaErrorChangePercent=100*(float(a.mean()/z.mean())-1),
                bootstrap95=np.quantile(100*(a[idx].mean(1)/z[idx].mean(1)-1),[.025,.975]).tolist(),
                ssaTimeErrorChangePercent=100*(arms['SSA']['errors'][k]['timeError']/pt['errors'][k]['timeError']-1))
    result=dict(matching=match,arms=arms,comparisons=comparisons,reference=meta,
        metrics=prior['metrics'],timeConvention=prior['timeConvention'],uncertainty=prior['uncertainty'],
        note='SSA quality images reused after validation; SSA timing freshly remeasured interleaved with PT. No new reference rendering.')
    b.write(OUT/'results.json',result)
    lines=['# SSA versus matched-frame PT','',prior['settings'],'',result['note'],'',
        f"Match: PT {match['matchedSPP']} SPP, largest integer SPP with measured median frame time no greater than SSA. Adjacent SPP included for boundary sensitivity. Three independent timing processes per configuration, 16 synchronized profiler-off frames each. Eight quality seeds plus bitwise replay.",'',
        '| Method | Frame ms | Process median range ms | RMSE | relRMSE | MAPE | t x RMSE² | t x relRMSE² | t x MAPE² |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,a in arms.items():
        e=a['errors'];p=a['processMedians']
        lines.append(f"| {name} | {a['frameMs']:.3f} | {min(p):.3f}–{max(p):.3f} | {e['RMSE']['mean']:.9f} | {e['relRMSE']['mean']:.9f} | {e['MAPE']['mean']:.9f} | {e['RMSE']['timeError']:.9g} | {e['relRMSE']['timeError']:.9g} | {e['MAPE']['timeError']:.9g} |")
    lines+=['','| PT comparator | Metric | SSA error change | Bootstrap 95% | SSA time-error change |','|---|---|---:|---|---:|']
    for n,c in comparisons.items():
        for k,r in c.items():
            lo,hi=r['bootstrap95'];lines.append(f"| PT {n} | {k} | {r['ssaErrorChangePercent']:+.3f}% | [{lo:+.3f}%, {hi:+.3f}%] | {r['ssaTimeErrorChangePercent']:+.3f}% |")
    lines+=['','Negative changes favour SSA. Timing uncertainty is shown as the range of process medians; bootstrap intervals include seed variation only.','',
        result['metrics'],'',result['timeConvention'],'',f"Reference: {meta['spp']:,} SPP. `{meta['path']}`. SHA256 `{meta['sha256']}`.",'']
    for name,a in arms.items():lines.append(f"- {name}: reference noise/error fractions {a['referenceNoiseFractions']}; passes 5% check: {a['referencePasses5Percent']}.")
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    b.status('Completed matched-frame PT comparison',matchedSPP=match['matchedSPP'])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');a=ap.parse_args();b.OUT=OUT
    if a.analyze:analyze();return
    if not a.run:ap.error('Explicit --run required')
    b.idle();OUT.mkdir(parents=True,exist_ok=True)
    m=b.read(SSA/'manifest.json');assert b.hashes(SSA/'runtime')==m['runtimeHashes']
    shutil.copy2(SSA/'worker.py',OUT/'worker.py');b.write(OUT/'manifest.json',m)
    # Interleave baseline timing with both initially suggested PT counts.
    for i in range(3):
        for spp in ((None,32,33) if i%2==0 else (33,32,None)):run(spp,'timing',i)
    st=timing(None);pt={32:timing(32),33:timing(33)};n=32
    for _ in range(64):
        for k in (n,n+1):
            if k not in pt:pt[k]=timing(k)
        if pt[n]['ms']<=st['ms']<pt[n+1]['ms']:break
        n+=1 if pt[n+1]['ms']<=st['ms'] else -1
        assert 1<=n<128
    else:raise RuntimeError('Could not bracket PT')
    b.write(OUT/'matching.json',dict(matchedSPP=n,ssa=st,pt=pt,
        rule='Largest integer SPP fitting median fresh SSA frame time; adjacent SPP also scored',
        previousSSAFrameMs=b.read(SSA/'results.json')['frameMs']))
    for k in (n,n+1):run(k,'quality')
    analyze();shutil.copy2(__file__,OUT/'benchmark.py')


if __name__=='__main__':main()

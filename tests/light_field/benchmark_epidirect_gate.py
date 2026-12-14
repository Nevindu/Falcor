"""Native optimized EPIDirect (AAA), optional selected-neighbour geometry gate."""
import argparse
from pathlib import Path
import shutil
import numpy as np
import benchmark_lf_baseline_ablation as b

ROOT=Path(__file__).resolve().parents[2]
SSA=ROOT.parent/'output/sameview-table-r10/benchmark-t1-ssa'
OLD=ROOT.parent/'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing'
OUT=ROOT.parent/'output/epidirect-gated-control'
SEEDS=[27182819+104729*i for i in range(8)]
KEYS=('RMSE','relRMSE','MAPE')


def config(gate,phase,diagnostic=False):
    c=b.read(SSA/'endpoint-aaa/settings.json')
    c.update(phase=phase,seeds=[SEEDS[0]] if diagnostic else SEEDS+[SEEDS[0]] if phase=='quality' else [])
    c['options']['lightFieldOptions'].update(epiGeometryGate=gate,neighborDiagnosticSamples=1024 if diagnostic else 0,
        profileReuseStages=phase=='profile',measureReuseSuccess=False)
    return c


def run(gate,phase,i=None,diagnostic=False):
    name='gated' if gate else 'ungated'
    return b.launch(f'{name}/'+('diagnostic' if diagnostic else phase)+('' if i is None else f'-{i}'),config(gate,phase,diagnostic),runtime=OUT/'runtime')


def validate():
    if (OUT/'validation.json').exists():assert b.read(OUT/'validation.json')['passed'];return
    data={};rows={}
    for gate in (False,True):
        f=run(gate,'quality',diagnostic=True);r=b.read(f/'samples.json')[0];m=r['neighbors']
        data[gate]=np.fromfile(m['path'],dtype='<u4').reshape(3,m['sampleCount'],6);rows[gate]=r
    off,on=data[False],data[True];valid=on!=0xffffffff
    assert off.shape==on.shape and np.array_equal(on[valid],off[valid]),'Gate changed a retained slot or refilled'
    assert np.any((off!=0xffffffff)&~valid),'Gate rejected nothing'
    r=rows[True];count=r['neighbors']['sampleCount'];path=r['neighbors']['path']
    targets=np.fromfile(path+'.compat-target.f32',dtype='<f4').reshape(count,6)
    sources=np.fromfile(path+'.compat-source.f32',dtype='<f4').reshape(3,count,6,6)
    cam=np.array(b.read(OUT/'manifest.json')['camera']['position'],dtype='f4')
    nt=targets[:,3:];ns=sources[...,3:];dot=np.sum(ns*nt[None,:,None,:],axis=-1)
    td=np.linalg.norm(targets[:,:3]-cam,axis=-1)[None,:,None];sd=np.linalg.norm(sources[...,:3]-cam,axis=-1)
    assert np.all(dot[valid]>=.5-1e-6)
    assert np.all((abs(td-sd)-.1*td)[valid]<1e-6)
    assert np.all(np.sum(ns*ns,axis=-1)[valid]>0)
    saved=b.read(OLD/'id-control/samples.json')[0]
    assert np.array_equal(b.rgb(OLD/'id-control'/saved['image']).view('u4'),b.rgb(OUT/'ungated/diagnostic'/rows[False]['image']).view('u4'))
    b.write(OUT/'validation.json',dict(passed=True,slotPreservingSubset=True,allSurvivorsPassNormalDepth=True,
        ungatedFirstSeedBitwise=True,sampledTargets=count,
        ungatedSelectedPerRound=np.mean(np.sum(off!=0xffffffff,axis=2),axis=1).tolist(),
        gatedSelectedPerRound=np.mean(np.sum(valid,axis=2),axis=1).tolist(),
        gate='Both normals nonzero; dot>=0.5; abs(radialDepthDifference)<0.1*targetDepth; common camera centre; no refill.'))


def analyze():
    assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
    meta=b.read(SSA/'reference.json');assert b.sha(meta['path'])==meta['sha256']
    ref=np.load(meta['path']);idx=np.random.default_rng(20261031).integers(0,8,(20000,8));arms={}
    saved=b.read(OLD/'id-control/samples.json')
    for gate in (False,True):
        name='gated' if gate else 'ungated';f=OUT/name/'quality';rows=b.score_folder(f,ref)
        captured=b.read(f/'samples.json');assert [r['seed'] for r in rows]==SEEDS
        d=b.read(OUT/name/'diagnostic/samples.json')[0]
        assert np.array_equal(b.rgb(f/captured[0]['image']).view('u4'),b.rgb(OUT/name/'diagnostic'/d['image']).view('u4'))
        if not gate:
            for now,old in zip(captured,saved):
                assert now['seed']==old['seed']
                assert np.array_equal(b.rgb(f/now['image']).view('u4'),b.rgb(OLD/'id-control'/old['image']).view('u4'))
        med=[float(np.median(b.read(OUT/name/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)]
        ms=float(np.median(med));e={}
        for k in KEYS:
            v=np.array([r[k] for r in rows]);mean=float(v.mean())
            e[k]=dict(mean=mean,sampleStdDev=float(v.std(ddof=1)),meanBootstrap95=np.quantile(v[idx].mean(1),[.025,.975]).tolist(),
                timeError=ms/1000*mean**2,timeMeanSquaredError=ms/1000*float(np.mean(v*v)))
        p=b.read(OUT/name/'profile/profile.json');st={}
        for k in ('LF neighbor selection','LF path shifts','LF reservoir gather'):
            x=np.array([a['records'] for n,a in p['events'].items() if n.endswith('/'+k+'/gpu_time')]);assert x.size
            st[k]=float(np.median(x.sum(0)))
        ratios={k:meta['noise'][k]/min(r[k] for r in rows) for k in KEYS}
        arms[name]=dict(frameMs=ms,processMedianMs=med,errors=e,perSeed=rows,gpuStageMedianMs=st,
            referenceNoiseFractions=ratios,referencePasses5Percent=max(ratios.values())<=.05)
    change={}
    for k in KEYS:
        a=np.array([r[k] for r in arms['ungated']['perSeed']]);z=np.array([r[k] for r in arms['gated']['perSeed']])
        change[k]=dict(errorChangePercent=100*(float(z.mean()/a.mean())-1),
            bootstrap95=np.quantile(100*(z[idx].mean(1)/a[idx].mean(1)-1),[.025,.975]).tolist(),
            timeErrorChangePercent=100*(arms['gated']['errors'][k]['timeError']/arms['ungated']['errors'][k]['timeError']-1))
    result=dict(settings=b.read(OUT/'manifest.json')['settings'],arms=arms,gatedVsUngated=change,
        frameTimeChangePercent=100*(arms['gated']['frameMs']/arms['ungated']['frameMs']-1),
        validation=b.read(OUT/'validation.json'),ungatedAllEightImagesBitwise=True,reference=meta,matchedPT=False,
        metrics=b.read(SSA/'results.json')['metrics'],timeConvention=b.read(SSA/'results.json')['timeConvention'])
    b.write(OUT/'results.json',result)
    lines=['# Optimized EPIDirect: gated versus ungated','',result['settings'],'',
        'All three rounds use EPIDirect (AAA). Candidate band and uniform selection are unchanged. The gate is applied after selection without refill: primary shading-normal dot >= 0.5, radial-depth difference < 10% of target depth, both primary hits valid.','',
        '| Control | Frame ms | RMSE | relRMSE | MAPE | t x RMSE² | t x relRMSE² | t x MAPE² |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,a in arms.items():
        e=a['errors'];lines.append(f"| {n} | {a['frameMs']:.3f} | {e['RMSE']['mean']:.9f} | {e['relRMSE']['mean']:.9f} | {e['MAPE']['mean']:.9f} | {e['RMSE']['timeError']:.9g} | {e['relRMSE']['timeError']:.9g} | {e['MAPE']['timeError']:.9g} |")
    lines+=['','| Control | Selection GPU ms | Shifts GPU ms | Merge GPU ms |','|---|---:|---:|---:|']
    for n,a in arms.items():
        st=a['gpuStageMedianMs'];lines.append(f"| {n} | {st['LF neighbor selection']:.3f} | {st['LF path shifts']:.3f} | {st['LF reservoir gather']:.3f} |")
    lines+=['','| Metric | Gated error change | Paired bootstrap 95% | Time-error change |','|---|---:|---|---:|']
    for k,c in change.items():
        lo,hi=c['bootstrap95'];lines.append(f"| {k} | {c['errorChangePercent']:+.3f}% | [{lo:+.3f}%, {hi:+.3f}%] | {c['timeErrorChangePercent']:+.3f}% |")
    v=result['validation'];lines+=['',f"Mean selected neighbours per round over {v['sampledTargets']} diagnostic targets: ungated {v['ungatedSelectedPerRound']}; gated {v['gatedSelectedPerRound']}.",'',
        'Validation passed: retained IDs preserve their ungated slots; all captured survivors satisfy the gate; ungated images reproduce the previous eight-seed EPIDirect run bitwise; repeated-seed and diagnostic/plain images match bitwise.','',
        'Timing: three independent processes, 16 synchronized profiler-off frames each. Stage profiles are separate. Errors: eight paired seeds; bootstrap excludes timing/reference uncertainty. Negative changes favour gating.','',result['metrics'],'',result['timeConvention'],'',
        f"Matching reference: {meta['spp']:,} SPP, {meta['path']}. SHA256 {meta['sha256']}.",'']
    for n,a in arms.items():lines.append(f"- {n}: process medians {a['processMedianMs']} ms; reference noise fractions {a['referenceNoiseFractions']}; passes 5% check: {a['referencePasses5Percent']}.")
    lines+=['','No new matched-time PT comparison was run. SSA/PT results at other frame budgets should not be treated as a time match for these controls.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    b.status('Completed EPIDirect gate comparison',summary={n:dict(frameMs=a['frameMs'],errors={k:a['errors'][k]['mean'] for k in KEYS}) for n,a in arms.items()})


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');args=ap.parse_args();b.OUT=OUT
    if args.analyze:analyze();return
    if not args.run:ap.error('Explicit --run required')
    b.idle();OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'runtime').exists():
        shutil.copytree(b.DEPLOY,OUT/'runtime',ignore=b.IGNORE)
        rel='shaders/Rendering/Materials/StandardMaterialInstance.slang';shutil.copy2(SSA/'runtime'/rel,OUT/'runtime'/rel)
    worker=(SSA/'worker.py').read_text().replace("'.compat-target.f32','.compat-source.f32',",'')
    (OUT/'worker.py').write_text(worker)
    m=b.read(SSA/'manifest.json');hashes=b.hashes(OUT/'runtime')
    if (OUT/'manifest.json').exists():assert b.read(OUT/'manifest.json')['runtimeHashes']==hashes
    else:b.write(OUT/'manifest.json',dict(camera=m['camera'],runtimeHashes=hashes,
        settings='Falcor 9; fully diffuse Cornell; native 1440x2560; Continuous Point; 18.409167 mm/view; one tree, three optimized EPIDirect rounds, six slots per round; uniform band V=4 views, Rx=8 pixels, Ry=1 row; Hybrid; primary emission separated, DI reused; repurposing, temporal and decoupled shading OFF.',seeds=SEEDS))
    validate()
    for i in range(2):
        for gate in ((False,True) if i==0 else (True,False)):run(gate,'timing',i)
    for gate in (False,True):run(gate,'quality')
    for gate in (False,True):run(gate,'timing',2)
    for gate in (False,True):run(gate,'profile')
    analyze();shutil.copy2(__file__,OUT/'benchmark.py')


if __name__=='__main__':main()

"""Native diffuse Cornell SSA: two R10 spatial rounds, then optimized EPIDirect.
Explicit validation and benchmark; no matched-time PT renders.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import numpy as np
import benchmark_lf_baseline_ablation as b

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT.parent/'output/sameview-table-r10'
REF=ROOT.parent/'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing'
OUT=OLD/'benchmark-t1-ssa'
SEEDS=[27182819+104729*i for i in range(8)]
METRICS=('RMSE','relRMSE','MAPE')


def config(phase, prefix=2, diagnostic=False):
    c=b.read(OLD/'smoke-Continuous-SingleView/settings.json')
    c.update(phase=phase, seeds=[SEEDS[0]] if diagnostic else SEEDS+[SEEDS[0]] if phase=='quality' else [])
    lf=c['options']['lightFieldOptions']
    lf.update(neighbors='JointSpatioAngular', jointPoolBuilder='EPIDirect', jointNeighborSelection='Weighted',
        epiDirectCellEnumeration=True, epiDirectSpatialRounds=prefix, epiDirectEnumeration=False, epiDirectIntervalRanks=False,
        epiNeighbors=6, spatialNeighbors=6, angularNeighbors=0, rounds=3, profileReuseStages=phase=='profile',
        randomDiskSampling='SameViewTableR10' if prefix else 'Distinct',
        randomDiskGeometry='SingleView' if prefix else 'None', neighborDiagnosticSamples=1024 if diagnostic else 0)
    return c


def launch(label, phase, prefix=2, diagnostic=False):
    return b.launch(label, config(phase,prefix,diagnostic), runtime=OUT/'runtime')


def diagnostics(label):
    f=OUT/label; row=b.read(f/'samples.json')[0]; meta=row['neighbors']
    assert meta['rounds']==3 and meta['slots']==6
    return np.fromfile(meta['path'],dtype='<u4').reshape(3,meta['sampleCount'],6),row,meta


def validate():
    if (OUT/'validation.json').exists():
        assert b.read(OUT/'validation.json')['passed']; return
    for name,prefix in [('endpoint-sss',3),('endpoint-aaa',0),('ssa-diagnostic',2)]:
        launch(name,'quality',prefix,True)
    s,srow,sm=diagnostics('endpoint-sss'); a,arow,am=diagnostics('endpoint-aaa'); mix,mrow,mm=diagnostics('ssa-diagnostic')
    assert sm['sampleCount']==am['sampleCount']==mm['sampleCount']
    assert sm['sampleStride']==am['sampleStride']==mm['sampleStride']
    assert np.array_equal(mix[:2],s[:2]), 'Spatial prefix differs'
    assert np.array_equal(mix[2],a[2]), 'Angular round differs or has an unwanted gate'
    old=OLD/'benchmark-t1-s1-s3/s3/quality'; saved=b.read(old/'samples.json')[0]
    assert saved['seed']==srow['seed']
    assert np.array_equal(b.rgb(old/saved['image']).view('u4'),b.rgb(OUT/'endpoint-sss'/srow['image']).view('u4')), 'SSS endpoint image differs'
    b.write(OUT/'validation.json',dict(passed=True, spatialRoundIDsBitwise=True, angularRoundIDsBitwise=True,
        allSpatialEndpointImageBitwise=True, sampleCount=mm['sampleCount'],sampleStride=mm['sampleStride'],
        meanAcceptedPerRound=np.mean(np.sum(mix!=0xffffffff,axis=2),axis=1).tolist(),
        note='Spatial gate retained only in first two rounds; final IDs equal ungated optimized EPIDirect round 3.'))


def analyze():
    assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
    refmeta=b.read(OUT/'reference.json' if (OUT/'reference.json').exists() else REF/'reference/metadata.json'); assert b.sha(refmeta['path'])==refmeta['sha256']
    ref=np.load(refmeta['path']).astype('f8');den=ref+.01*ref.mean()
    f=OUT/'quality'; rows=b.read(f/'samples.json');assert [r['seed'] for r in rows]==SEEDS+[SEEDS[0]]
    assert np.array_equal(b.rgb(f/rows[0]['image']).view('u4'),b.rgb(f/rows[-1]['image']).view('u4'))
    diag=b.read(OUT/'ssa-diagnostic/samples.json')[0]
    assert np.array_equal(b.rgb(f/rows[0]['image']).view('u4'),b.rgb(OUT/'ssa-diagnostic'/diag['image']).view('u4'))
    scores=[]
    for r in rows[:-1]:
        path=f/r['image'];im=b.rgb(path).astype('f8');assert im.shape==ref.shape;e=im-ref
        scores.append(dict(seed=r['seed'],image=str(path),sha256=b.sha(path),RMSE=float(np.sqrt(np.mean(e**2))),
            relRMSE=float(np.sqrt(np.mean((e/den)**2))),MAPE=float(np.mean(abs(e)/den))))
    med=[float(np.median(b.read(OUT/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)]
    ms=float(np.median(med));ind=np.random.default_rng(20261031).integers(0,8,(20000,8));errors={}
    old=b.read(OLD/'benchmark-t1-s1-s3/results.json');comparison={}
    # Always compare all arms against the same reference, including after extension.
    for rounds in (1,3):
        arm=old['arms'][str(rounds)]
        arm['perSeed']=b.score_folder(OLD/f'benchmark-t1-s1-s3/s{rounds}/quality',ref)
        for k in METRICS:
            v=np.array([r[k] for r in arm['perSeed']]);mean=float(v.mean())
            arm['errors'][k]=dict(mean=mean,sampleStdDev=float(v.std(ddof=1)),
                meanBootstrap95=np.quantile(v[ind].mean(1),[.025,.975]).tolist(),
                timeError=arm['frameMs']/1000*mean**2,timeMeanSquaredError=arm['frameMs']/1000*float(np.mean(v**2)))
    for k in METRICS:
        v=np.array([r[k] for r in scores]);prev=np.array([r[k] for r in old['arms']['3']['perSeed']])
        errors[k]=dict(mean=float(v.mean()),sampleStdDev=float(v.std(ddof=1)),meanBootstrap95=np.quantile(v[ind].mean(1),[.025,.975]).tolist(),
            timeError=ms/1000*float(v.mean())**2,timeMeanSquaredError=ms/1000*float(np.mean(v**2)))
        comparison[k]=dict(changePercent=100*(float(v.mean()/prev.mean())-1),
            pairedChangePercentBootstrap95=np.quantile(100*(v[ind].mean(1)/prev[ind].mean(1)-1),[.025,.975]).tolist(),
            timeErrorChangePercent=100*(errors[k]['timeError']/old['arms']['3']['errors'][k]['timeError']-1))
    p=b.read(OUT/'profile/profile.json');stages={}
    for n in ('LF neighbor selection','LF path shifts','LF reservoir gather'):
        v=np.array([e['records'] for k,e in p['events'].items() if k.endswith('/'+n+'/gpu_time')]);assert v.size
        stages[n]=float(np.median(v.sum(0)))
    ratios={k:refmeta['noise'][k]/min(r[k] for r in scores) for k in METRICS}
    result=dict(settings=b.read(OUT/'manifest.json')['settings'],frameMs=ms,processMedianMs=med,perSeed=scores,
        errors=errors,gpuStageMedianMs=stages,reference=refmeta,referenceNoiseFractions=ratios,
        referencePasses5Percent=max(ratios.values())<=.05,validation=b.read(OUT/'validation.json'),
        comparisonToSavedSSS=comparison,savedSpatialRescored=old['arms'],frameRatioToSavedSSS=ms/old['arms']['3']['frameMs'],matchedPT=False,
        metrics=old['metricDefinitions'],timeConvention=old['timeConvention'],uncertainty=old['uncertainty'])
    b.write(OUT/'results.json',result)
    lines=['# SSA same-view / optimized EPIDirect benchmark','',result['settings'],'',
        'S = R10 same-nominal-view spatial proposals with normal/depth gate. A = existing optimized EPIDirect joint band, no gate: ±4 views, ±1 row, ±8 panel-pixel EPI residual. A does not require a different nominal view bin. Six slots per round; rejected slots are not refilled.','',
        '| Schedule | Frame ms | RMSE | relRMSE | MAPE | t x RMSE² | t x relRMSE² | t x MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,tm,er in [('S',old['arms']['1']['frameMs'],old['arms']['1']['errors']),('SSS',old['arms']['3']['frameMs'],old['arms']['3']['errors']),('SSA',ms,errors)]:
        lines.append(f"| {name} | {tm:.3f} | {er['RMSE']['mean']:.9f} | {er['relRMSE']['mean']:.9f} | {er['MAPE']['mean']:.9f} | {er['RMSE']['timeError']:.9g} | {er['relRMSE']['timeError']:.9g} | {er['MAPE']['timeError']:.9g} |")
    lines+=['', 'S and SSS reuse the saved images and timings; all three schedules are scored against the same reference. SSA has three new independent timing processes. Their medians (ms): '+str(med)+'. Eight matched quality seeds, plus repeated-seed bitwise replay.','',
        '| Stage | SSA GPU ms, all three rounds |','|---|---:|']
    for n,v in stages.items():lines.append(f'| {n} | {v:.3f} |')
    lines+=['','| Metric | SSA error change vs SSS | Paired bootstrap 95% | Time-error change |','|---|---:|---|---:|']
    for k,c in comparison.items():
        lo,hi=c['pairedChangePercentBootstrap95'];lines.append(f"| {k} | {c['changePercent']:+.3f}% | [{lo:+.3f}%, {hi:+.3f}%] | {c['timeErrorChangePercent']:+.3f}% |")
    lines+=['',result['metrics'],'',result['timeConvention'],'',result['uncertainty'],'',
        f"Reference: {refmeta['spp']:,} SPP, {refmeta['path']}; SHA256 {refmeta['sha256']}. Noise fractions: {ratios}; passes 5% check: {result['referencePasses5Percent']}.",'',
        'Validation: first two rounds selected IDs bitwise match SSS; final-round IDs bitwise match ungated EPIDirect; all-spatial endpoint reproduces the previous SSS image bitwise; instrumented and plain SSA images match bitwise.','',
        'No matched-time PT comparison was run. See results.json for full-precision values, uncertainty and source provenance.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    b.status('Completed SSA benchmark',frameMs=ms,errors={k:errors[k]['mean'] for k in METRICS})


def extend_reference():
    if (OUT/'reference.json').exists(): return
    original=b.read(REF/'reference/metadata.json'); halves=[];inputs=copy.deepcopy(original['inputs'])
    assert original['spp']==16384 and len(inputs)==2
    for half in (0,1):
        c=b.read(REF/f'reference/half-{half}-chunk-0/settings.json')
        c['seeds']=[50000000+half*100000000+1000003*i for i in range(128,256)]
        f=b.launch(f'reference/half-{half}-extra',c,runtime=OUT/'runtime')
        path=f/b.read(f/'reference.json')['image']
        oldpath=Path(original['inputs'][half]['path'])
        assert b.sha(oldpath)==original['inputs'][half]['sha256']
        halves.append((b.rgb(oldpath).astype('f8')+b.rgb(path).astype('f8'))/2)
        inputs.append(dict(path=str(path),sha256=b.sha(path),spp=8192,half=half,chunk=1))
    ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2;epsilon=float(.01*ref.mean());den=ref+epsilon
    path=OUT/'reference/reference-32768.npy';np.save(path,ref)
    meta=copy.deepcopy(original);meta.update(spp=32768,path=str(path),sha256=b.sha(path),epsilon=epsilon,inputs=inputs,
        noise=dict(RMSE=float(np.sqrt(np.mean(noise**2))),relRMSE=float(np.sqrt(np.mean((noise/den)**2))),MAPE=float(np.mean(abs(noise)/den))),
        estimation='Average two independent 16384-SPP halves, each made from two independent 8192-SPP chunks; noise=(A-B)/2.')
    b.write(OUT/'reference.json',meta)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');ap.add_argument('--extend-reference',action='store_true');args=ap.parse_args();b.OUT=OUT
    if args.extend_reference:
        b.idle();extend_reference();analyze();shutil.copy2(__file__,OUT/'benchmark.py');return
    if args.analyze:analyze();return
    if not args.run:ap.error('Explicit --run required')
    b.idle();OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'runtime').exists():
        shutil.copytree(b.DEPLOY,OUT/'runtime',ignore=b.IGNORE)
        rel='shaders/Rendering/Materials/StandardMaterialInstance.slang';shutil.copy2(OLD/'runtime'/rel,OUT/'runtime'/rel)
    shutil.copy2(OLD/'worker.py',OUT/'worker.py')
    m=b.read(OLD/'manifest.json');rh=b.hashes(OUT/'runtime')
    if (OUT/'manifest.json').exists():assert b.read(OUT/'manifest.json')['runtimeHashes']==rh
    else:b.write(OUT/'manifest.json',dict(camera=m['camera'],runtimeHashes=rh,createdUTC=datetime.now(timezone.utc).isoformat(),
        settings='Falcor 9; native 1440x2560 diffuse Cornell; Continuous Point; 18.409167 mm/view; one tree; SSA (six slots in each round); Hybrid; repurposing/temporal OFF; primary emission separated, DI reused; decoupled shading OFF.',
        seeds=SEEDS,reference=str(REF/'reference/metadata.json'),savedSSS=str(OLD/'benchmark-t1-s1-s3/results.json')))
    validate()
    launch('timing-0','timing');launch('timing-1','timing');launch('quality','quality');launch('timing-2','timing');launch('profile','profile')
    analyze();shutil.copy2(__file__,OUT/'benchmark.py')


if __name__=='__main__':main()

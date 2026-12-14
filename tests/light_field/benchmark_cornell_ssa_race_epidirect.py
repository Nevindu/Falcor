"""Authorized two-arm SSA benchmark. No PrunedRace or new matched-PT arm."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, shutil, sys, traceback, subprocess, time
from pathlib import Path
from datetime import datetime, timezone
import benchmark_cornell_ssa_band as band
import numpy as np
b=band.b
OUT=None
ARMS=('epidirect','race')
SEEDS=[27182819+104729*i for i in range(8)]
KEYS=band.KEYS

def config(arm,phase,diagnostic=False):
    c=b.read(band.PRIOR/'b6/rgb/quality/settings.json')
    c.update(scene=str(OUT/'cornell_box.pyscene'),phase=phase,
        seeds=[SEEDS[0]] if diagnostic else SEEDS+[SEEDS[0]] if phase=='quality' else [],
        varianceCapture=diagnostic)
    lf=c['options']['lightFieldOptions']
    lf.update(calibrationProfile=str(OUT/'calibration.json'),jointPoolBuilder='SSAT' if arm=='race' else 'EPIDirect',
        epiDirectSpatialRounds=2,ssatSampler='Race',ssatScoreMode='Gaussian',ssatSpatialSigma=3.,ssatAngularSigma=.5,
        ssatGatherRadius=1,ssatCompatibility='None',spatialNeighbors=6,angularNeighbors=0,
        epiNeighbors=6,epiDirectViewRadius=4.,epiDirectResidualRadius=8.,epiRowRadius=1,
        epiDirectCellEnumeration=arm=='epidirect',epiDirectEnumeration=False,epiDirectIntervalRanks=False,
        epiDirectRandomOrder=False,epiDirectFinalNeighbors=0,epiDirectFinalSeedRound=-1,
        epiGeometryGate=False,epiCompatibilityAlpha=0.,neighborDiagnosticSamples=4096 if diagnostic else 0,
        measureReuseSuccess=diagnostic,profileReuseStages=phase=='profile')
    return c

def prepare():
    if (OUT/'prepared.json').exists():return
    band.OUT=OUT;band.ARMS={a:(4.,8.,1) for a in ARMS};band.config=config
    band.prepare()
    p=b.read(OUT/'protocol.json')
    p.pop('bands');p.update(arms={
        'race':'SSAT Race Gaussian sigma spatial=3 pixels/angular=.5 views; X/Y offsets -1,0,1; seven angular offsets -3..3; gather radius1; no analytic pruning or hard angular cutoff.',
        'epidirect':'EPIDirect VerifiedCellEnumeration; uniform; view radius4, residual8 logical pixels, row radius1.'},
        quality='Eight paired independent seeds, deterministic repeat in both arms; no accumulation.',seeds=SEEDS,
        parity='Identical S prefix IDs and all-pixel fresh/S1/S2 probe values; native replay of existing EPIDirect; Race final IDs match round3 of full Race traversal.',
        uncertainty='Eight paired seeds; bootstrap 20000 draws; excludes timing/reference uncertainty.',
        diagnostics='Separate one-seed capture, 4095 sampled targets, exact GPU Race visit/positive counts, CPU EPIDirect exhaustive support, whole-image read-only prefix probes.',
        angular='Only the final A changes; both ungated. Different support/weighting: end-to-end method comparison, not an identical-output optimization.',
        scheduling='Race preselects only final A, with logical RNG round2; compact one-round list. EPI selects inline. All guide construction, preselection and list loading included in total time.',
        exclusions='No PrunedRace control; no fresh matched-SPP PT campaign. One PT28 replay verifies reuse of existing matching reference.')
    b.write(OUT/'protocol.json',p)
    worker=(OUT/'worker.py').read_text()
    worker=worker.replace('import ctypes','import ctypes\nimport hashlib')
    worker=worker.replace("reference = cfg['phase'] == 'reference'", "reference = cfg['phase'] == 'reference'\nif cfg.get('varianceCapture'): os.environ['LF_TEMPORAL_VARIANCE_DIAGNOSTICS']='1'")
    worker=worker.replace("device = graph.get_output(output).device", "if cfg.get('varianceCapture'): renderer.captureLightFieldVariance(True)\ndevice = graph.get_output(output).device")
    worker=worker.replace("row['statistics'] = renderer.readLightFieldStatistics()", "row['statistics'] = renderer.readLightFieldStatistics()\n            if cfg.get('varianceCapture'):\n                row['variance'] = renderer.writeLightFieldVariance(str(out/f'prefix-{i:02d}.f32'))")
    worker=worker.replace("import hashlib", "import hashlib\ndef file_sha(path):\n    h=hashlib.sha256()\n    with path.open('rb') as f:\n        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)\n    return h.hexdigest()")
    worker=worker.replace("removed.append(dict(path=str(scratch),bytes=scratch.stat().st_size))", "removed.append(dict(path=str(scratch),bytes=scratch.stat().st_size,sha256=file_sha(scratch)))")
    (OUT/'worker.py').write_text(worker)
    for src in (Path(__file__),Path(band.__file__)):
        shutil.copy2(src,OUT/src.name)
    m=b.read(OUT/'manifest.json');m.update(workerSHA256=b.sha(OUT/'worker.py'),controllerSHA256=b.sha(__file__))
    b.write(OUT/'manifest.json',m);b.write(OUT/'prepared.json',dict(complete=True))

def ids(folder):
    row=b.read(folder/'samples.json')[0];m=row['neighbors']
    a=np.fromfile(m['path'],'<u4').reshape(m['rounds'],m['sampleCount'],m['slots'])
    return row,m,a

def validate():
    if (OUT/'validation.json').exists():assert b.read(OUT/'validation.json')['passed'];return
    band.validate_reference()
    for a in ARMS:
        b.launch(a+'/quality',config(a,'quality'))
        b.launch(a+'/diagnostic',config(a,'quality',True))
    c=config('race','quality',True);c['varianceCapture']=False;c['options']['lightFieldOptions'].update(
        epiDirectSpatialRounds=0,randomDiskSampling='Distinct',randomDiskGeometry='None')
    b.launch('validation/race-full-round-stream',c)
    e,em,ei=ids(OUT/'epidirect/diagnostic');r,rm,ri=ids(OUT/'race/diagnostic')
    _,_,full=ids(OUT/'validation/race-full-round-stream')
    assert np.array_equal(ri[2],full[2]),'Race logical final-round stream differs from original full traversal'
    assert np.array_equal(ei[:2],ri[:2]),'S-prefix IDs differ'
    ep=np.memmap(e['variance']['path'],mode='r',dtype='<f4',shape=(5,em['targetCount'],2))
    rp=np.memmap(r['variance']['path'],mode='r',dtype='<f4',shape=(5,rm['targetCount'],2))
    prefix=[]
    for k in range(4):
        equal=np.array_equal(ep[k].view('u4'),rp[k].view('u4'))
        prefix.append(dict(stage=k,bitwise=equal,differentValues=int(np.count_nonzero(ep[k].view('u4')!=rp[k].view('u4')))))
    assert all(z['bitwise'] for z in prefix),prefix
    for a in ARMS:
        q=b.read(OUT/a/'quality/samples.json');d=b.read(OUT/a/'diagnostic/samples.json')[0]
        assert np.array_equal(b.rgb(OUT/a/'quality'/q[0]['image']).view('u4'),b.rgb(OUT/a/'quality'/q[-1]['image']).view('u4'))
        assert np.array_equal(b.rgb(OUT/a/'quality'/q[0]['image']).view('u4'),b.rgb(OUT/a/'diagnostic'/d['image']).view('u4'))
    prior=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-band-ablation/20261105T084412167239Z/baseline/quality')
    old=b.read(prior/'samples.json')[0];new=b.read(OUT/'epidirect/quality/samples.json')[0]
    assert np.array_equal(b.rgb(prior/old['image']).view('u4'),b.rgb(OUT/'epidirect/quality'/new['image']).view('u4'))
    b.write(OUT/'validation.json',dict(passed=True,spatialPrefixIDsBitwise=True,prefixProbeParity=prefix,
        raceFinalIDsMatchOriginalLogicalRound=True,epidirectMatchesPreviousNativeImage=True,
        bothArmsDeterministicRepeatAndDiagnosticImageBitwise=True))

def diagnostics(a):
    folder=OUT/a/'diagnostic';row,m,selected=ids(folder)
    targets=np.arange(m['sampleCount'],dtype='u4')*m['sampleStride']
    display=band.oracle.Display(b.read(OUT/'calibration.json')['optics'])
    tx,ty,tv,_,_=display.coordinates(targets)
    if a=='epidirect':
        guide=np.fromfile(m['path']+'.epi-guide.f32','<f4').reshape(-1,4);shear=guide[:,3];tv=guide[:,2]
        eligible=[];visits=[]
        for t,g in zip(targets,guide):
            pool=display.pool(int(t),g,8.,4.,1) if np.isfinite(g).all() else np.empty(0,'u4')
            eligible.append(len(pool));visits.append(band.period_count(g,4.,8.,1,b.read(OUT/'calibration.json')['optics']))
            found=selected[2,len(eligible)-1];found=found[found!=0xffffffff]
            assert np.isin(found,pool).all() and len(found)==min(6,len(pool))
        visit_kind='CPU modeled period visits; different operation from Race address visits'
    else:
        guide=np.fromfile(m['guidancePath'],'<f4').reshape(-1,3);shear=guide[:,0];tv=guide[:,2]
        counts=np.fromfile(m['poolPath'],'<u4').reshape(-1,m['poolStride'])
        visits=counts[:,0];eligible=counts[:,1];visit_kind='Exact GPU nonself address visits before Gaussian weighting'
        assert np.all(np.sum(selected[2]!=0xffffffff,axis=1)==np.minimum(6,eligible))
    dv=[];res=[];dy=[]
    for i,t in enumerate(targets):
        q=selected[2,i];q=q[q!=0xffffffff]
        assert t not in q and len(q)==len(np.unique(q))
        if len(q):
            x,y,u,_,_=display.coordinates(q);d=u.astype('f8')-float(tv[i])
            dv.extend(d);dy.extend(y-ty[i]);res.extend((x.astype('f8')-float(tx[i]))/3-float(shear[i])*d)
    return dict(sampledTargets=len(targets),eligible=band.summary(eligible),visits=band.summary(visits),visitDefinition=visit_kind,
        filledByRound=np.sum(selected!=0xffffffff,axis=2).mean(1).tolist(),absoluteViewOffset=band.summary(np.abs(dv)),
        absoluteResidualPixels=band.summary(np.abs(res)),absoluteRowOffset=band.summary(np.abs(dy)),statistics=row['statistics'])

def profile(a):
    p=b.read(OUT/a/'profile/profile.json');events={}
    for label in ('LF joint guidance','LF weighted neighbor preselection','LF initial candidates','LF initial resampling'):
        rows=[np.asarray(v['records']) for k,v in p['events'].items() if k.endswith('/'+label+'/gpu_time')]
        if rows:events[label]=float(np.median(np.sum(rows,axis=0)))
    return dict(rounds=band.stages(a),otherEvents=events)

def require_idle_gpu(label):
    # b.idle() catches Falcor processes, but not CUDA workloads inside WSL.
    b.idle();observations=[]
    for i in range(3):
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu',
            '--format=csv,noheader,nounits'],text=True).strip()
        values=[float(x.strip()) for x in raw.split(',')]
        observations.append(dict(utilizationPercent=values[0],memoryUsedMiB=values[1],temperatureC=values[2]))
        if i<2:time.sleep(2)
    b.write(OUT/(label+'-gpu-before.json'),observations)
    assert max(x['utilizationPercent'] for x in observations)<10, 'Other GPU workload active; do not collect contaminated timing'

def analyze():
    meta=b.read(OUT/'reference.json');assert b.sha(meta['path'])==meta['sha256'];ref=np.load(meta['path']);den=ref+.01*ref.mean()
    boot=np.random.default_rng(20261105).integers(0,8,(20000,8));results={}
    for a in ARMS:
        for phase in ('quality','diagnostic','profile','timing-0','timing-1','timing-2'):
            f=OUT/a/phase;assert b.read(f/'completion.json')['complete'] and b.read(f/'process-result.json')['code']==0
            band.effective_subset(b.read(f/'effective-properties.json'),b.read(f/'settings.json')['options'])
        rows=b.read(OUT/a/'quality/samples.json');assert [r['seed'] for r in rows[:8]]==SEEDS
        scores=[]
        for row in rows[:8]:
            f=OUT/a/'quality'/row['image'];im=b.rgb(f).astype('f8');e=im-ref
            scores.append(dict(seed=row['seed'],RMSE=float(np.sqrt(np.mean(e*e))),relRMSE=float(np.sqrt(np.mean((e/den)**2))),
                MAPE=float(np.mean(abs(e)/den)),channelMSE=np.mean(e*e,axis=(0,1)).tolist(),image=str(f),sha256=b.sha(f)))
        times=[float(np.median(b.read(OUT/a/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)];ms=float(np.median(times));errors={}
        for k in KEYS:
            vals=np.array([r[k] for r in scores]);mean=float(vals.mean())
            errors[k]=dict(mean=mean,std=float(vals.std(ddof=1)),bootstrap95=np.quantile(vals[boot].mean(1),[.025,.975]).tolist(),
                timeErrorMs=ms*mean**2,timeMeanSquaredErrorMs=ms*float(np.mean(vals**2)))
        results[a]=dict(frameMs=ms,processMedianMs=times,errors=errors,perSeed=scores,diagnostics=diagnostics(a),gpu=profile(a))
    compare={}
    for k in KEYS:
        e=np.array([x[k] for x in results['epidirect']['perSeed']]);r=np.array([x[k] for x in results['race']['perSeed']])
        compare[k]=dict(epidirectChangePercent=100*(e.mean()/r.mean()-1),pairedBootstrap95=np.quantile(100*(e[boot].mean(1)/r[boot].mean(1)-1),[.025,.975]).tolist(),
            timeErrorChangePercent=100*(results['epidirect']['errors'][k]['timeErrorMs']/results['race']['errors'][k]['timeErrorMs']-1))
    result=dict(protocol=b.read(OUT/'protocol.json'),arms=results,epidirectVsRace=compare,reference=meta,validation=b.read(OUT/'validation.json'),
        referenceNoiseFractions={k:meta['noise'][k]/min(x[k] for a in results.values() for x in a['perSeed']) for k in KEYS})
    b.write(OUT/'results.json',result)
    lines=['# Diffuse Cornell SSA: Race versus EPIDirectOptimized','',
        'Native 1440×2560, Continuous Point, 18.409167 mm/view, one tree, six bounces, Hybrid, S6–S6–A6. Temporal and repurposing off. Primary emission separate, reflected DI reused. Common LuminanceRGB target and conditional physical-channel shading.','',
        'Both S passes use gated SameViewTableR10. Only final A differs: SSAT Race Gaussian (spatial sigma3 px, angular sigma0.5 views, XY offsets -1/0/+1, seven angular offsets -3..3, gather radius1, no analytic pruning/cutoff) versus uniform EPIDirectOptimized (±4 views, ±8 px residual, ±1 row). Different support and weighting: a method-efficiency comparison, not same-output optimization. No PrunedRace or new matched-PT arm.','',
        '| Method | Frame ms | RMSE | relRMSE | MAPE | ms × RMSE² | ms × relRMSE² | ms × MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in ('race','epidirect'):
        r=results[a];e=r['errors'];lines.append(f'| {a} | {r["frameMs"]:.3f} | '+' | '.join(f'{e[k]["mean"]:.8f}' for k in KEYS)+' | '+' | '.join(f'{e[k]["timeErrorMs"]:.8f}' for k in KEYS)+' |')
    lines+=['','Eight paired seeds. Frame time is median of three process medians, each with 24 warmup and 16 fenced frames, profiler off. Time-error uses milliseconds × (mean per-seed error)², not milliseconds × mean(per-seed error²); both saved separately. Linear full-illumination physical channels; no luminance conversion. epsilon=0.01×mean(reference).','',
        '| Metric | EPI error change vs Race | Paired 95% interval | EPI time-error change |','|---|---:|---|---:|']
    for k,c in compare.items():lines.append(f'| {k} | {c["epidirectChangePercent"]:+.2f}% | {c["pairedBootstrap95"]} | {c["timeErrorChangePercent"]:+.2f}% |')
    lines+=['','Intervals reflect eight-seed variation only, not timing or reference uncertainty.','',
        '| Method | Guide build ms | A preselection ms | A list/select ms | A shift ms | A merge ms | A fill | Eligible mean |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,r in results.items():
        p=r['gpu'];s=p['rounds']['3'];d=r['diagnostics'];o=p['otherEvents']
        lines.append(f'| {a} | {o.get("LF joint guidance",0):.3f} | {o.get("LF weighted neighbor preselection",0):.3f} | {s["LF neighbor selection"]:.3f} | {s["LF path shifts"]:.3f} | {s["LF reservoir gather"]:.3f} | {d["filledByRound"][2]:.4f} | {d["eligible"]["mean"]:.3f} |')
    lines+=['','GPU events are separately profiled and should not be subtracted directly from profiler-off wall times. EPIDirect guides are written during primary initialization; zero separate guide event does not mean no guide work. Race preselection creates only the final logical-round list. Full per-round profiles, visit definitions, distributions and shift counters are in results.json.','',
        f'Reference: {meta["spp"]} SPP, `{meta["path"]}`, SHA256 `{meta["sha256"]}`. Native PT28 replay matches bitwise. Reference-noise fractions: `{result["referenceNoiseFractions"]}`.',
        '', 'Validation passed: identical sampled S-prefix IDs; bitwise whole-image fresh/T-off/S1/S2 probes; Race final IDs equal original three-round Race logical-round-2 selection; EPIDirect native image equals prior baseline; both arms deterministic and diagnostic images bitwise match ordinary captures.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    with (OUT/'table.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','frameMs',*KEYS,*['msTimesMean'+k+'Squared' for k in KEYS]])
        for a,r in results.items():w.writerow([a,r['frameMs'],*[r['errors'][k]['mean'] for k in KEYS],*[r['errors'][k]['timeErrorMs'] for k in KEYS]])
    return result

def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');args=ap.parse_args()
    OUT=args.out.resolve();assert OUT.drive.upper()=='D:' and OUT.exists();b.OUT=OUT;band.OUT=OUT;b.subset=band.effective_subset
    scratch=OUT/'scratch';scratch.mkdir(exist_ok=True);os.environ.update(TEMP=str(scratch),TMP=str(scratch),PYTHONDONTWRITEBYTECODE='1')
    try:
        if args.run:
            prepare();validate()
            for i in range(3):
                for a in ARMS if i%2==0 else tuple(reversed(ARMS)):
                    if not (OUT/a/f'timing-{i}/completion.json').exists():require_idle_gpu(f'{a}/timing-{i}')
                    b.launch(f'{a}/timing-{i}',config(a,'timing'))
            for a in ARMS:
                if not (OUT/a/'profile/completion.json').exists():require_idle_gpu(a+'/profile')
                b.launch(a+'/profile',config(a,'profile'))
        elif not args.analyze:ap.error('--run or --analyze required')
        analyze();assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
        b.write(OUT/'completion.json',dict(complete=True,arms=ARMS,qualitySeedsPerArm=8,completedUTC=datetime.now(timezone.utc).isoformat(),
            reportSHA256=b.sha(OUT/'REPORT.md'),resultsSHA256=b.sha(OUT/'results.json')))
        b.status('Completed SSA Race vs EPIDirect benchmark')
    except Exception:
        b.write(OUT/'failure.json',dict(traceback=traceback.format_exc(),utc=datetime.now(timezone.utc).isoformat()));raise
if __name__=='__main__':main()

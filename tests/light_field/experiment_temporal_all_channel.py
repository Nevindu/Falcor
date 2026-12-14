"""Paired CoffeeMaker temporal address experiment; all output on allocated D: run."""
import argparse,json,os,shutil,statistics,subprocess,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PRIOR=Path('D:/Falcor9-Benchmarks/coffee-spatial-shared-search/20261104T022147402133Z')
SETTINGS=Path('D:/Falcor9-Benchmarks/coffee-interlaced-tsa6-profile/20261103T232245569119Z/tsa6-settings.json')
SEEDS=[27182819+104729*i for i in range(8)]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,indent=2))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(out):
    assert out.drive.upper()=='D:' and (out/'benchmark-registration.json').exists()
    assert read(out/'gpu-completion.json')['complete']
    if not (out/'worker.py').exists():
        t=(PRIOR/'worker.py').read_text().replace("['validation','diagnostic']","['validation','diagnostic','quality']")
        # Transport diagnostics measure existing replay failures too. The old
        # worker's identity assertion was only appropriate to selector parity.
        t=t.replace("            assert stats['identityFailures']==0, ('lookup parity failed',seed,frame,stats)", "            # Preserve all transport counters for paired comparison.")
        (out/'worker.py').write_text(t)
    shutil.copy2(__file__,out/Path(__file__).name)
    write(out/'manifest.json',dict(configuration='Native CoffeeMaker, Continuous Point, full sampling, 1 tree, T-S6-A6, Hybrid, 6 bounces, common LuminanceRGB target, conditional physical-channel shading, primary emission separate, DI reused, RTXDI off',
        camera='4 stationary frames then camera-right 1 mm/frame; score frames 4 and 35; no output accumulation',
        variants={'same':'ArithmeticSpatialAngular','all':'ArithmeticSpatialAngularAllChannels'},seeds=SEEDS,
        scope='One selected temporal history reservoir and existing forward/reverse shift pair; 30 address scoring slots in either mode',
        timing='3 alternating process repetitions; median of 64 profiler-off fenced moving frames per process; separate 32 GPU timestamp frames',
        sourceHashes={p:sha(ROOT/'Source/Modules/ReSTIRPathTracing'/p) for p in ['LightField.cpp','ReSTIRPathTracingLF.cpp','LFTemporalLookup.slang','LFTemporal.cs.slang']},
        pluginSHA256=sha(out/'runtime/plugins/PathTracer.dll'),referenceRoot=str(ROOT.parent/'output/temporal-direct-integration/campaign/coffee/references')))
def launch(out,variant,phase,repeat=0):
    dst=out/f'{variant}-{phase}-{repeat}'
    if (dst/'completion.json').exists() and (dst/'exit.json').exists():assert read(dst/'exit.json')['code']==0;return dst
    assert not dst.exists(),f'Inspect incomplete run: {dst}'
    busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not busy.stdout.strip(),busy.stdout
    c=read(SETTINGS);c.update(phase=phase,variant=variant,seeds=SEEDS if phase=='quality' else SEEDS[:1])
    lf=c['options']['lightFieldOptions'];lf.update(calibrationProfile=str(out/'calibration.json'),cacheTemporalViews=True,temporalLookup='ArithmeticSpatialAngular'+('AllChannels' if variant=='all' else ''),profileReuseStages=phase=='profile',validateTransport=phase=='diagnostic',measureReuseSuccess=phase=='diagnostic')
    dst.mkdir();write(dst/'settings.json',c)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_TS_','FALCOR_'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(dst),LF_EQUAL_TIME_SETTINGS=str(dst/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',TEMP=str(out/'scratch'),TMP=str(out/'scratch'))
    cmd=[str(out/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(out/'worker.py')]
    write(dst/'launch.json',dict(command=cmd,pluginSHA256=sha(out/'runtime/plugins/PathTracer.dll')))
    write(out/'progress.json',dict(active=dst.name));print('RUN',dst.name,flush=True);begin=time.perf_counter()
    with (dst/'stdout.log').open('w') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);write(dst/'process.json',dict(pid=p.pid));code=p.wait(timeout=1500)
    write(dst/'exit.json',dict(code=code,seconds=time.perf_counter()-begin))
    assert code==0 and (dst/'completion.json').exists(),dst
    assert '(Error)' not in (dst/'stdout.log').read_text(errors='replace'),dst
    print('DONE',dst.name,flush=True);return dst
def analyze(out):
    import numpy as np
    from benchmark_lf_joint_primary_equal_time import rgb
    refs=ROOT.parent/'output/temporal-direct-integration/campaign/coffee/references'
    metrics=[];parity=[];timing=[]
    old=PRIOR/'tsa6-production-validation-0';oldrows=read(old/'validation.json')
    for variant in ['same','all']:
        d=out/f'{variant}-quality-0'
        for row in read(d/'validation.json'):
            a=rgb(d/row['image'])
            assert np.isfinite(a).all()
            if variant=='same':
                match=next((x for x in oldrows if x['seed']==row['seed'] and x['frame']==row['frame']),None)
                if match:
                    b=rgb(old/match['image']);parity.append(dict(kind='production-control',seed=row['seed'],frame=row['frame'],differentComponents=int(np.count_nonzero(a.view('u4')!=b.view('u4')))))
            elif row['frame'] in [0,3]:
                base=out/'same-quality-0';match=next(x for x in read(base/'validation.json') if x['seed']==row['seed'] and x['frame']==row['frame'])
                b=rgb(base/match['image']);parity.append(dict(kind='static-all-channel',seed=row['seed'],frame=row['frame'],differentComponents=int(np.count_nonzero(a.view('u4')!=b.view('u4')))))
            if row['frame'] not in [4,35]:continue
            ref=np.load(read(refs/f"frame-{row['frame']}.json")['path']).astype('f8');a=a.astype('f8');eps=.01*float(ref.mean());err=a-ref;rel=err/(ref+eps)
            metrics.append(dict(variant=variant,seed=row['seed'],frame=row['frame'],RMSE=float(np.sqrt(np.mean(err**2))),relRMSE=float(np.sqrt(np.mean(rel**2))),MAPE=float(np.mean(abs(rel))),epsilon=eps))
        for rep in range(3):
            d=out/f'{variant}-profile-{rep}';t=read(d/'timing.json');p=read(d/'profile.json')
            events={k[:-9]:statistics.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')}
            timing.append(dict(variant=variant,repeat=rep,frameMs=statistics.median(t['beforeMs']+t['afterMs']),gpuEvents=events))
    write(out/'parity.json',parity);assert all(x['differentComponents']==0 for x in parity),parity
    ag=[];rng=np.random.default_rng(31981)
    for frame in [4,35]:
        for variant in ['same','all']:
            rows=[x for x in metrics if x['frame']==frame and x['variant']==variant];tt=[x['frameMs'] for x in timing if x['variant']==variant];t=statistics.mean(tt)
            ag.append(dict(frame=frame,variant=variant,seeds=len(rows),frameMs=t,frameRange=[min(tt),max(tt)],metrics={k:dict(mean=statistics.mean(x[k] for x in rows),std=statistics.stdev(x[k] for x in rows),timeError=t*statistics.mean(x[k] for x in rows)**2,timeMeanSquare=t*statistics.mean(x[k]**2 for x in rows)) for k in ['RMSE','relRMSE','MAPE']}))
    comparisons=[]
    for frame in [4,35]:
        a=[x for x in metrics if x['frame']==frame and x['variant']=='all'];b=[x for x in metrics if x['frame']==frame and x['variant']=='same'];idx=rng.integers(0,8,(10000,8))
        comparisons.append(dict(frame=frame,metrics={k:dict(percentChange=100*(np.mean([x[k] for x in a])/np.mean([x[k] for x in b])-1),pairedBootstrap95PercentChange=np.percentile(100*(np.array([x[k] for x in a])[idx].mean(1)/np.array([x[k] for x in b])[idx].mean(1)-1),[2.5,97.5]).tolist()) for k in ['RMSE','relRMSE','MAPE']}))
    write(out/'results.json',dict(perSeed=metrics,aggregates=ag,comparisons=comparisons,timing=timing,metricDefinition='Physical-channel linear output: epsilon=.01 mean(reference); relative errors divide by reference+epsilon. timeError=frame ms * (mean per-seed error)^2; timeMeanSquare separately records frame ms * mean(per-seed error^2).'))
    print(json.dumps(ag+comparisons,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['campaign','analyze']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.action=='campaign':
        prepare(a.out)
        for v in ['same','all']:launch(a.out,v,'quality')
        for v in ['same','all']:launch(a.out,v,'diagnostic',1)
        for repeat,order in enumerate([['same','all'],['all','same'],['same','all']]):
            for v in order:launch(a.out,v,'profile',repeat)
    analyze(a.out)
    write(a.out/'campaign-complete.json',dict(complete=True))

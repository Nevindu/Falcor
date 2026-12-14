"""Native single-view CoffeeMaker TS3 versus PT+RTXDI. Explicit run only.

No renderer edits. Bounded captures/reference reduction, original material runtime.
"""
import argparse, copy, json, os, shutil, subprocess, time
from pathlib import Path
import numpy as np
import single_view_equal_time as b
import benchmark_lf_baseline_ablation as common

ROOT=b.ROOT;OUT=ROOT.parent/'output/single-view-coffee-ts3'
SOURCE=ROOT.parent/'output/temporal-final-pool-tsa/runtime-split-coffee'
WORKER=ROOT/'tests/light_field/render_single_view_ts3.py'
SEEDS=[27182819+104729*i for i in range(16)]
FRAMES=[4,35];KEYS=['RMSE','relRMSE','MAPE','paperMAPE']

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():
        assert common.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
        return
    free=shutil.disk_usage(OUT).free
    assert free>6*2**30,'Need 6 GiB for bounded native campaign'
    shutil.copytree(SOURCE,OUT/'runtime',ignore=b.IGNORE)
    for p in [Path(__file__),WORKER]:shutil.copy2(p,OUT/p.name)
    src=b.read(ROOT.parent/'output/temporal-final-pool-tsa/campaign/coffee/tsa6-quality/configuration.json')
    b.write(OUT/'camera.json',src['camera'])
    b.write(OUT/'manifest.json',dict(runtimeSource=str(SOURCE),runtimeHashes=common.hashes(OUT/'runtime'),
        scene=src['scene'],sceneSHA256=b.sha(Path(src['scene'])),initialFreeBytes=free,seeds=SEEDS,checkpoints=FRAMES,
        protocol='Falcor9 single view 1440x2560 point; 1 tree; temporal then 1 spatial pass,3 neighbors,radius20,history20; Hybrid(.2,.01),6 bounces,RR off,original Coffee materials. RTXDI RayTraced correction on both methods; DI excluded from ReSTIR PT, full image retained. Coupled winner shading, no image accumulation or denoising. Camera-right 1mm/frame after frames0-3.',
        limitations='Paper-style configuration on a different scene/resolution/GPU and Falcor9 RTXDI implementation; not a reproduction of a published scene. PT uses one RTXDI estimate per pixel shared over its SPP, as Falcor documents.',
        storage='Peak budget 4GiB; reduce reference chunks immediately, stop new workers if C free <3GiB; preserve preexisting results.',
        references='Fresh same-ray conventional PT per checkpoint,independent halves; start8192SPP,double up to131072 if needed to meet5% reference-noise/error gate.',
        timing='3 independent process medians,profiler off,fenced moving frames4-35; largest integer PT SPP within TS3 budget; also measure adjacent higher SPP.',
        metrics='Full linear RGB; RMSE=sqrt(mean(e^2)),relRMSE=sqrt(mean((e/(ref+.01mean(ref)))^2)),MAPE=mean(abs(e)/(ref+.01mean(ref))). paperMAPE uses per-pixel Rec709 reference luminance in the denominator. t*(mean per-seed metric)^2 in ms.',
        trajectoryReset='ReSTIRPT module recreated; RTXDI mode toggled to clear reservoirs while its frame-index RNG advances between trajectories. Fixed eight warmup frames, then independent path seeds per trajectory.'))

def config(method='ts3',phase='quality',spp=1,small=False):
    c=b.read(ROOT.parent/'output/coffeemaker-ssa-rgb-target/ssa/diagnostic/settings.json')
    o=c['options'];o['lightFieldOptions']=dict(representation='Disabled')
    o.update(samplesPerPixel=spp,useReSTIRPT=method=='ts3',useRTXDI=phase!='reference',sampleGenerator=0,
        useNEE=True,useMIS=True,misHeuristic='Balance',useBSDFSampling=True,primaryLodMode='Mip0',
        colorFormat='RGBA32F',useAlphaTest=True,adjustShadingNormals=False)
    o['reSTIRPathTracingOptions']=dict(sampleDI=False,useTemporalResampling=method=='ts3',maxHistoryLength=20,
        useSpatialResampling=True,spatialIterations=1,spatialNeighborCount=3,spatialGatherRadius=20,
        usePairedNeighbors=False,useAreaReservoirs=False,useDecoupledShading=False,shiftMapping='Hybrid',
        shiftMappingSettings=dict(specularRoughnessThreshold=.2,nearFieldDistanceThreshold=.01),
        useDoFReconnectionShift=False,useDoFReconnectionForTemporalReuse=False,deriveDoFReconnectionShiftProbabilityFromCoC=False)
    o['RTXDIOptions']=dict(mode='SpatiotemporalResampling',biasCorrection='RayTraced',
        localLightCandidateCount=24,infiniteLightCandidateCount=8,envLightCandidateCount=8,brdfCandidateCount=1,
        testCandidateVisibility=True,samplingRadius=30.,spatialSampleCount=1,maxHistoryLength=20,
        enableVisibilityShortcut=False,boilingFilterStrength=0.,useEmissiveTextures=True)
    return dict(method=method,phase=phase,options=o,scene=c['scene'],camera=b.read(OUT/'camera.json'),
        dimensions=[180,320] if small else [1440,2560],seeds=SEEDS if phase=='quality' else [SEEDS[0]],
        frames=8 if small else 37 if phase=='profile' else 36,checkpoints=[0,4,7] if small else FRAMES)

def launch(label,cfg):
    folder=OUT/'campaign'/label
    if (folder/'completion.json').exists():
        assert b.read(folder/'settings.json')==cfg;return folder
    assert not folder.exists(),'Incomplete worker retained: '+str(folder)
    assert shutil.disk_usage(OUT).free>3*2**30,'C space guard reached'
    common.idle();folder.mkdir(parents=True);b.write(folder/'settings.json',cfg)
    shutil.copy2(WORKER,folder/WORKER.name)
    b.write(folder/'worker-provenance.json',dict(path=str(WORKER),sha256=b.sha(WORKER)))
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
    env.update(SV_TS_OUTPUT=str(folder),SV_TS_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    b.write(OUT/'progress.json',dict(active=label));print('RUN',label,flush=True)
    start=time.monotonic()
    with (folder/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(folder/WORKER.name)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
    b.write(folder/'process-result.json',dict(code=p.returncode,seconds=time.monotonic()-start))
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    log=(folder/'process.log').read_text(errors='replace')
    assert '(Error)' not in log and 'RTXDI SDK is not installed' not in log,folder
    b.subset(b.read(folder/'effective-properties.json'),{k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
    b.subset(b.read(folder/'configuration.json')['camera'],cfg['camera'])
    print('DONE',label,flush=True);return folder

def timing(method,spp):
    values=[]
    for repeat in range(3):
        cfg=config(method,'timing',spp);cfg['seeds']=[SEEDS[repeat]]
        folder=launch(f'{method}{spp}-timing-{repeat}',cfg)
        values.append(float(np.median(b.read(folder/'timing.json')['samplesMs'])))
    return dict(ms=float(np.median(values)),processMedians=values)

def validate():
    checks=[]
    for method,spp in [('ts3',1),('pt',8)]:
        cfg=config(method,'validation',spp,True)
        a=launch(f'validation/{method}',cfg);d=launch(f'validation/{method}-replay',cfg)
        x=b.read(a/'trajectories.json')[0]['frames'];y=b.read(d/'trajectories.json')[0]['frames']
        for u,v in zip(x,y):
            im=b.rgb(a/u['image']);ref=b.rgb(d/v['image']);n=int(np.count_nonzero(im.view('u4')!=ref.view('u4')))
            assert n==0,(method,u['frame'],n)
            checks.append(dict(method=method,frame=u['frame'],differentComponents=n))
    b.write(OUT/'validation.json',dict(passed=True,replays=checks))

def match():
    if (OUT/'matching.json').exists():return b.read(OUT/'matching.json')
    ts=timing('ts3',1);pts={}
    def get(n):
        if str(n) not in pts:pts[str(n)]=timing('pt',n)
        return pts[str(n)]['ms']
    lo=1;hi=8
    assert get(lo)<=ts['ms'],'PT1 already exceeds budget'
    while get(hi)<=ts['ms']:lo=hi;hi*=2;assert hi<=256
    while hi-lo>1:
        mid=(lo+hi)//2
        if get(mid)<=ts['ms']:lo=mid
        else:hi=mid
    result=dict(ts3=ts,ptTimings=pts,matchedSPP=lo,upperSPP=hi)
    b.write(OUT/'matching.json',result);return result

def reference(total):
    for frame in FRAMES:
        folder=OUT/'references'/f'frame-{frame}';folder.mkdir(parents=True,exist_ok=True)
        halves=[];records=[]
        for half in [0,1]:
            statepath=folder/f'half-{half}.json';state=b.read(statepath) if statepath.exists() else dict(spp=0,inputs=[])
            sumpath=folder/f'half-{half}.npy'
            summed=np.load(sumpath) if sumpath.exists() else None
            while state['spp']<total//2:
                n=min(4096,total//2-state['spp']);assert n%64==0
                cfg=config('pt','reference',64);cfg.update(poseMM=max(0,frame-3),seeds=[800000000+half*300000000+frame*1000000+state['spp']//64+i for i in range(n//64)])
                job=launch(f'reference/frame-{frame}-half-{half}-start-{state["spp"]}',cfg)
                meta=b.read(job/'reference.json');path=job/meta['image'];im=b.rgb(path).astype('f8')
                summed=im*n if summed is None else summed+im*n
                state['inputs'].append(dict(path=str(path),sha256=b.sha(path),spp=n))
                state['spp']+=n;np.save(sumpath,summed);b.write(statepath,state)
                assert path.resolve().parent==job.resolve();path.unlink()
            halves.append(summed/state['spp']);records.append(state)
        ref=(halves[0]+halves[1])*.5;path=folder/'reference.npy';np.save(path,ref.astype('f4'))
        noise=metrics((halves[0]-halves[1])*.5,ref,error=True)
        b.write(folder/'reference.json',dict(spp=total,path=str(path),sha256=b.sha(path),noise=noise,halves=records))

def metrics(image,ref,error=False):
    e=image.astype('f8') if error else image.astype('f8')-ref
    den=ref+.01*float(ref.mean());lum=ref@np.array([.2126,.7152,.0722]);ld=lum+.01*float(lum.mean())
    return dict(RMSE=float(np.sqrt(np.mean(e*e))),relRMSE=float(np.sqrt(np.mean((e/den)**2))),
        MAPE=float(np.mean(abs(e)/den)),paperMAPE=float(np.mean(abs(e)/ld[...,None])))

def score(matching,result_name='results.json'):
    result=dict(configuration=b.read(OUT/'manifest.json')['protocol'],matching=matching,frames={})
    for frame in FRAMES:
        meta=b.read(OUT/'references'/f'frame-{frame}'/'reference.json');ref=np.load(meta['path']).astype('f8');arms={}
        for kind,spp,tm in [('ts3',1,matching['ts3']),('pt',matching['matchedSPP'],matching['ptTimings'][str(matching['matchedSPP'])])]:
            folder=OUT/'campaign'/f'{kind}{spp}-quality';rows=[]
            for run in b.read(folder/'trajectories.json'):
                capture=next(x for x in run['frames'] if x['frame']==frame)
                rows.append(dict(seed=run['seed'],**metrics(b.rgb(folder/capture['image']),ref)))
            mean={k:float(np.mean([x[k] for x in rows])) for k in KEYS}
            arms[kind]=dict(mean=mean,perSeed=rows,timing=tm,timeError={k:tm['ms']*mean[k]**2 for k in KEYS},
                referenceNoiseFractions={k:meta['noise'][k]/min(x[k] for x in rows) for k in KEYS})
        rng=np.random.default_rng(20261103);idx=rng.integers(0,len(SEEDS),(20000,len(SEEDS)));comp={}
        for k in KEYS:
            a=np.array([x[k] for x in arms['ts3']['perSeed']]);d=np.array([x[k] for x in arms['pt']['perSeed']])
            comp[k]=dict(changePercent=100*(a.mean()/d.mean()-1),ci95Percent=(100*(np.quantile(a[idx].mean(1)/d[idx].mean(1),[.025,.975])-1)).tolist(),
                timeErrorRatio=arms['ts3']['timeError'][k]/arms['pt']['timeError'][k])
        result['frames'][str(frame)]=dict(arms=arms,comparison=comp,reference=meta)
    result['referenceAccepted']=max(v for f in result['frames'].values() for arm in f['arms'].values() for v in arm['referenceNoiseFractions'].values())<=.05
    b.write(OUT/result_name,result);return result

def upper_check():
    """Score the adjacent slower PT count; keep the budget-floor result intact."""
    matching=b.read(OUT/'matching.json');spp=matching['upperSPP']
    launch(f'pt{spp}-quality',config('pt','quality',spp))
    cfg=config('pt','quality',spp);cfg['seeds']=[SEEDS[0]]
    replay=launch(f'pt{spp}-native-replay',cfg)
    original=OUT/'campaign'/f'pt{spp}-quality';checks=[]
    a=b.read(original/'trajectories.json')[0]['frames'];d=b.read(replay/'trajectories.json')[0]['frames']
    for x,y in zip(a,d):
        n=int(np.count_nonzero(b.rgb(original/x['image']).view('u4')!=b.rgb(replay/y['image']).view('u4')))
        assert n==0,(x['frame'],n);checks.append(dict(frame=x['frame'],differentComponents=n))
    b.write(OUT/'upper-native-parity.json',checks)
    upper=copy.deepcopy(matching);upper['matchedSPP']=spp
    r=score(upper,'upper-results.json')
    lines=['','## Adjacent higher-SPP PT control','',
        'This additional control brackets the integer-SPP timing boundary. It gives PT a slightly larger frame budget and does not replace the original budget-floor comparison. Sixteen independent trajectories and native replay checks use the same protocol.','',
        '| Frame | Method | ms | RMSE | relRMSE | MAPE | paperMAPE | t RMSE^2 | t relRMSE^2 | t MAPE^2 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for frame,f in r['frames'].items():
        a=f['arms']['pt']
        lines.append('| '+' | '.join([frame,f'PT{spp} + RTXDI',f"{a['timing']['ms']:.3f}",*[f"{a['mean'][k]:.6f}" for k in KEYS],*[f"{a['timeError'][k]:.6f}" for k in KEYS[:3]]])+' |')
    lines+=['','| Frame | Metric | T-S3 error change | Paired 95% CI | Time-error change |','|---|---|---:|---|---:|']
    for frame,f in r['frames'].items():
        for k,x in f['comparison'].items():lines.append(f"| {frame} | {k} | {x['changePercent']:+.2f}% | [{x['ci95Percent'][0]:+.2f}%, {x['ci95Percent'][1]:+.2f}%] | {100*(x['timeErrorRatio']-1):+.2f}% |")
    lines+=['',f"Reference passes the planned 5% gate for this control: {r['referenceAccepted']}.",'','Exact values: upper-results.json.']
    with (OUT/'REPORT.md').open('a',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    print('UPPER_PT_CONTROL_COMPLETE',flush=True)

def run():
    prepare();validate();matching=match()
    launch('ts3-profile',config('ts3','profile'))
    for kind,spp in [('ts3',1),('pt',matching['matchedSPP'])]:launch(f'{kind}{spp}-quality',config(kind,'quality',spp))
    parity=[]
    for kind,spp in [('ts3',1),('pt',matching['matchedSPP'])]:
        cfg=config(kind,'quality',spp);cfg['seeds']=[SEEDS[0]]
        replay=launch(f'{kind}{spp}-native-replay',cfg)
        original=OUT/'campaign'/f'{kind}{spp}-quality'
        a=b.read(original/'trajectories.json')[0]['frames'];d=b.read(replay/'trajectories.json')[0]['frames']
        for x,y in zip(a,d):
            n=int(np.count_nonzero(b.rgb(original/x['image']).view('u4')!=b.rgb(replay/y['image']).view('u4')))
            assert n==0,(kind,x['frame'],n);parity.append(dict(method=kind,frame=x['frame'],differentComponents=n))
    b.write(OUT/'native-parity.json',parity)
    total=max([8192]+[b.read(p)['spp'] for p in (OUT/'references').glob('*/reference.json')])
    while True:
        reference(total);r=score(matching)
        if r['referenceAccepted'] or total>=131072:break
        total*=2
    b.write(OUT/'progress.json',dict(complete=True,referenceSPP=total,referenceAccepted=r['referenceAccepted']))
    report(r)
    print('SINGLE_VIEW_TS3_COMPLETE',flush=True)

def report(r):
    mt=r['matching'];spp=mt['matchedSPP'];lines=['# Single-view CoffeeMaker: paper-style T-S3 versus matched PT','',
        b.read(OUT/'manifest.json')['protocol'],'',
        'This is a single-view RGB measurement at the native Go image dimensions, with no interlacing or angular reuse. Original camera/materials are retained. The comparison uses Falcor9 RTXDI on both sides, with visibility-aware RayTraced correction and actual emissive textures. The plain high-SPP reference uses conventional path tracing and the same point rays. This is a paper-style control, not an exact reproduction of the GRIS scenes or hardware.','',
        'Temporal and DI histories reset between the sixteen independent trajectories. RTXDI frame indices advance so DI does not reuse the same random stream across trajectories. Camera-right motion starts after four stationary frames at 1mm/frame; the scored poses are 1mm and 32mm. No denoising or output-image accumulation is used.','',
        'The main RMSE, relRMSE and MAPE use per-pixel RGB component errors. paperMAPE retains RGB absolute errors but divides by per-pixel reference luminance (Rec709) plus 0.01 times its image mean. Time-error is milliseconds times the square of the mean per-seed error. Paired 95% bootstrap intervals exclude timing and reference uncertainty.','',
        '| Frame | Method | ms | RMSE | relRMSE | MAPE | paperMAPE | t RMSE^2 | t relRMSE^2 | t MAPE^2 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for frame,f in r['frames'].items():
        for name,a in f['arms'].items():
            lines.append('| '+' | '.join([frame,'T-S3' if name=='ts3' else f'PT{spp} + RTXDI',f"{a['timing']['ms']:.3f}",*[f"{a['mean'][k]:.6f}" for k in KEYS],*[f"{a['timeError'][k]:.6f}" for k in KEYS[:3]]])+' |')
    lines+=['','## Changes relative to matched PT','', '| Frame | Metric | Error change | Paired 95% CI | Time-error change |','|---|---|---:|---|---:|']
    for frame,f in r['frames'].items():
        for k,x in f['comparison'].items():lines.append(f"| {frame} | {k} | {x['changePercent']:+.2f}% | [{x['ci95Percent'][0]:+.2f}%, {x['ci95Percent'][1]:+.2f}%] | {100*(x['timeErrorRatio']-1):+.2f}% |")
    lines+=['','## Timing and reference checks','',f"T-S3 process medians: {mt['ts3']['processMedians']}",'']
    for n,t in sorted(mt['ptTimings'].items(),key=lambda x:int(x[0])):lines.append(f"- PT{n}: {t['ms']:.3f} ms, process medians {t['processMedians']}.")
    for frame,f in r['frames'].items():
        fraction=max(v for a in f['arms'].values() for v in a['referenceNoiseFractions'].values())
        lines+=['',f"Frame {frame}: {f['reference']['spp']} reference SPP; largest estimated reference-noise/error fraction {fraction:.2%}."]
    lines+=['',f"Reference passes the planned 5% gate: {r['referenceAccepted']}.",'',
        'The source code and frozen runtime did not change during the comparison. Native deterministic replay checks and small-resolution checks are recorded separately. RTXDI shares one selected DI estimate across a pixel\'s PT samples; increasing PT SPP improves its indirect estimate without multiplying the DI reuse budget. This matches the comparison intent, but differs from plain PT.','',
        'Files: manifest.json, matching.json, validation.json, native-parity.json, results.json; per-worker settings, effective properties, logs and source snapshots under campaign/. Reference chunks are reduced before deleting only those temporary campaign-owned captures.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','validate','run','score','upper']);args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='validate':prepare();validate()
    elif args.action=='run':run()
    elif args.action=='upper':upper_check()
    else:score(b.read(OUT/'matching.json'))

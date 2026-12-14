"""Native CoffeeMaker point SSA6/common RGB target versus matched PT. Explicit --run."""
import argparse
import copy
from pathlib import Path
import shutil
import numpy as np
import benchmark_ssa_rgb_target as s

b = s.b
ROOT = s.ROOT
OUT = ROOT.parent/'output/coffeemaker-ssa-rgb-target'
SCENE = ROOT.parent/'Reservoir-Splatting/data/ssat_scenes/CoffeeMaker/CoffeeMaker.pyscene'
OLD = ROOT/'build/lf-coffee-selection/20260929T011239Z'
SEEDS = s.SEEDS


def subset_f32(actual, expected, path=''):
    """Options stored as C++ floats must match their uploaded FP32 value exactly."""
    for k,v in expected.items():
        if k=='fixedSeed':continue
        if isinstance(v,dict):subset_f32(actual[k],v,path+k+'.')
        elif isinstance(v,float):assert actual[k] in (v,float(np.float32(v))),(path+k,actual[k],v)
        else:assert actual[k]==v,(path+k,actual[k],v)


b.subset = subset_f32


def config(arm, phase, diagnostic=False):
    c = s.config(6, arm if isinstance(arm, int) else 'rgb', phase, diagnostic)
    c.update(scene=str(SCENE), validationCapture=False)
    c['options']['useRussianRoulette'] = False
    c['options']['reSTIRPathTracingOptions']['shiftMappingSettings'] = dict(specularRoughnessThreshold=.25, nearFieldDistanceThreshold=.01)
    lf = c['options']['lightFieldOptions']
    lf.update(calibrationProfile=str(OUT/'calibration.json'))
    return c


def prepare():
    if (OUT/'manifest.json').exists():
        m=b.read(OUT/'manifest.json')
        assert b.hashes(OUT/'runtime') == m['runtimeHashes']
        assert all(b.sha(p)==h for p,h in m['sceneInputs'].items())
        assert b.sha(OUT/'worker.py')==m['workerSHA256']
        return
    b.idle(); OUT.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(OUT).free > 20*2**30
    b.status('Freezing CoffeeMaker runtime with normal StandardMaterial transport')
    for folder,prefix in [('Source/Modules/ReSTIRPathTracing','ReSTIRPathTracing'),('Source/RenderPasses/PathTracer','RenderPasses/PathTracer')]:
        for source in (ROOT/folder).glob('*.slang'):
            assert b.sha(source)==b.sha(b.DEPLOY/'shaders'/prefix/source.name),source
    standard='shaders/Rendering/Materials/StandardMaterialInstance.slang'
    assert b.sha(ROOT/'Source/Falcor/Rendering/Materials/StandardMaterialInstance.slang')==b.sha(b.DEPLOY/standard)
    shutil.copytree(b.DEPLOY,OUT/'runtime',ignore=b.IGNORE)
    assert 'PRIVATE STRICT LAMBERTIAN' not in (OUT/'runtime'/standard).read_text()
    old=b.read(OLD/'manifest.json');profile=b.read(OLD/'calibration.json')
    b.write(OUT/'calibration.json',profile)
    src=s.OUT/'worker.py';worker=src.read_text()
    start=worker.index("os.environ['LF_VERIFIED_EMISSION_ONLY']")
    end=worker.index("m.resizeFrameBuffer",start)
    worker=worker[:start]+'''os.environ['SSAT_SCENE_CAMERA'] = 'lkg_go'
m.loadScene(cfg['scene'])
audit=[]
for index in range(m.scene.stats['materialCount']):
    mat=m.scene.get_material(index)
    assert 'Standard' in str(mat.type)
    audit.append(dict(name=mat.name,type=str(mat.type),emissive=mat.emissive,
        specularTransmission=mat.specularTransmission,indexOfRefraction=mat.indexOfRefraction,
        baseColor=str(mat.baseColor),specularParams=str(mat.specularParams)))
assert any(x['name']=='Glass' and x['specularTransmission']==1. for x in audit)
assert any(x['name']=='Metal' for x in audit)
save('material-audit.json',audit)
# Falcor deduplicates the three identical emitter materials into one;
# their three separate mesh instances remain in the scene.
assert sum(x['emissive'] for x in audit)==1
'''+worker[end:]
    (OUT/'worker.py').write_text(worker)
    inputs={str(p):b.sha(p) for p in SCENE.parent.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    for name in ('load_scene.py','presentation.py','lkg_go_presets.json'):
        p=SCENE.parent.parent/name;inputs[str(p)]=b.sha(p)
    cam=b.read(OLD/'PrunedRace-3round/configuration.json')['camera']
    b.write(OUT/'manifest.json',dict(scene=str(SCENE),camera=cam,cameraPreset='lkg_go',
        convergenceDistance=old['convergenceDistance'],viewSpacing=old['viewSpacing'],
        continuousBaseline=profile['camera']['totalBaseline'],runtimeHashes=b.hashes(OUT/'runtime'),
        sceneInputs=inputs,workerSHA256=b.sha(OUT/'worker.py'),controllerSHA256=b.sha(__file__),
        seeds=SEEDS,initialFreeBytes=shutil.disk_usage(OUT).free,
        settings='Falcor9 native CoffeeMaker; Continuous Point; 1 tree; S6 S6 A6; 6 bounces all types; RR OFF; Hybrid(.25,.01); temporal/repurposing OFF; primary emission separate, DI reused; common LuminanceRGB reuse with conditional physical-channel final shading',
        reference='Fresh matching PT, independent halves; start 16384SPP, double until estimated reference-noise metrics <=5% of the smallest per-seed method error; max131072SPP then report limitation',
        sourceReferenceNotReused='Saved CoffeeMaker PT reference has Gaussian LF primary filtering',
        timing='3 independent processes per count; 2s preconditioning;24 warmup;16 device-fenced profiler-off frames;median of process medians;largest integerPT fitting budget,upper count also scored'))
    shutil.copy2(__file__,OUT/'benchmark.py')


def run(arm,phase,i=None,diagnostic=False):
    label=f'pt{arm}' if isinstance(arm,int) else 'ssa'
    f=b.launch(label+'/'+('diagnostic' if diagnostic else phase)+('' if i is None else f'-{i}'),
        config(arm,phase,diagnostic),runtime=OUT/'runtime')
    subset_f32(b.read(f/'effective-properties.json'),config(arm,phase,diagnostic)['options'])
    return f


def validate():
    dest=OUT/'validation.json'
    if dest.exists():assert b.read(dest)['passed'];return
    f=run('ssa','quality',diagnostic=True);r=b.read(f/'samples.json')[0];m=r['neighbors'];path=m['path']
    ids=np.fromfile(path,dtype='<u4').reshape(3,m['sampleCount'],6)
    conditional=np.fromfile(path+'.conditional-channel.f32',dtype='<f4').reshape(2560,1440,3)
    emission=np.fromfile(path+'.primary-emission.f32',dtype='<f4').reshape(2560,1440,3,4)
    retained=np.stack([emission[...,c,c] for c in range(3)],-1)
    assert np.array_equal((conditional+retained).view('u4'),b.rgb(f/r['image']).view('u4'))
    assert np.isfinite(conditional).all() and (conditional>=0).all()
    assert r['statistics']['reuseTargetFunction']=='LuminanceRGB' and r['statistics']['conditionalPhysicalChannelShading']
    b.write(dest,dict(passed=True,sampledTargets=m['sampleCount'],meanAcceptedSlots=np.sum(ids!=0xffffffff,2).mean(1).tolist(),
        conditionalPhysicalChannelResolveBitwise=True,normalStandardMaterialRuntime=True))


def timing(arm):
    med=[float(np.median(b.read(run(arm,'timing',i)/'timing.json')['samplesMs'])) for i in range(3)]
    return dict(ms=float(np.median(med)),processMedians=med)


def match():
    dest=OUT/'matching.json'
    if dest.exists():return b.read(dest)
    reuse=timing('ssa');pt={16:timing(16)}
    n=max(1,min(128,round(16*reuse['ms']/pt[16]['ms'])))
    for _ in range(128):
        for k in (n,n+1):
            if k not in pt:pt[k]=timing(k)
        if pt[n]['ms']<=reuse['ms']<pt[n+1]['ms']:break
        n+=1 if pt[n+1]['ms']<=reuse['ms'] else -1
        assert 1<=n<=128
    else:raise RuntimeError('Unstable PT timing bracket')
    m=dict(reuse=reuse,pt=pt,matched=n)
    b.write(dest,m);return m


def reference(total):
    dest=OUT/'reference.json'
    if dest.exists() and b.read(dest)['spp']>=total:return b.read(dest)
    halves=[];inputs=[]
    for half in (0,1):
        acc=None
        for chunk in range(total//(2*8192)):
            c=config(64,'reference')
            c['seeds']=[900000000+half*200000000+chunk*2000000+i*10007 for i in range(128)]
            f=b.launch(f'reference/half-{half}-chunk-{chunk}',c,runtime=OUT/'runtime')
            path=f/b.read(f/'reference.json')['image'];im=b.rgb(path).astype('f8')
            acc=im if acc is None else acc+im
            inputs.append(dict(path=str(path),sha256=b.sha(path),half=half,chunk=chunk,spp=8192))
        halves.append(acc/(total//(2*8192)))
    ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2;den=ref+.01*ref.mean()
    path=OUT/f'reference-{total}.npy';np.save(path,ref)
    meta=dict(path=str(path),sha256=b.sha(path),spp=total,inputs=inputs,epsilon=float(.01*ref.mean()),
        noise=dict(RMSE=float(np.sqrt(np.mean(noise**2))),relRMSE=float(np.sqrt(np.mean((noise/den)**2))),MAPE=float(np.mean(abs(noise)/den))),
        estimation='Independent equally sized halves; R=(A+B)/2, noise estimate=(A-B)/2')
    b.write(dest,meta);return meta


def analyze():
    m=b.read(OUT/'matching.json');meta=b.read(OUT/'reference.json');assert b.sha(meta['path'])==meta['sha256']
    ref=np.load(meta['path']);idx=np.random.default_rng(20261101).integers(0,8,(20000,8));arms={}
    for arm in ('ssa',m['matched'],m['matched']+1):
        name=f'pt{arm}' if isinstance(arm,int) else arm;f=run(arm,'quality');rows=s.score(f,ref)
        assert [r['seed'] for r in rows]==SEEDS
        tm=m['pt'][str(arm)] if isinstance(arm,int) else m['reuse'];errors={}
        for key in s.KEYS:
            v=np.array([r[key] for r in rows]);mean=float(v.mean())
            errors[key]=dict(mean=mean,bootstrap95=np.quantile(v[idx].mean(1),[.025,.975]).tolist(),
                timeError=tm['ms']/1000*mean**2,timeMeanSquaredError=tm['ms']/1000*float(np.mean(v*v)))
        arms[name]=dict(frameMs=tm['ms'],processMedians=tm['processMedians'],perSeed=rows,errors=errors,
            referenceNoiseFractions={k:meta['noise'][k]/min(r[k] for r in rows) for k in s.KEYS})
    q=b.read(OUT/'ssa/quality/samples.json')[0];d=b.read(OUT/'ssa/diagnostic/samples.json')[0]
    assert np.array_equal(b.rgb(OUT/'ssa/quality'/q['image']).view('u4'),b.rgb(OUT/'ssa/diagnostic'/d['image']).view('u4'))
    comps={}
    for n in (m['matched'],m['matched']+1):
        name='pt'+str(n);entry={}
        for key in s.KEYS:
            x=np.array([r[key] for r in arms['ssa']['perSeed']]);y=np.array([r[key] for r in arms[name]['perSeed']])
            entry[key]=dict(errorChangePercent=100*(float(x.mean()/y.mean())-1),
                pairedBootstrap95=np.quantile(100*(x[idx].mean(1)/y[idx].mean(1)-1),[.025,.975]).tolist(),
                timeErrorChangePercent=100*(arms['ssa']['errors'][key]['timeError']/arms[name]['errors'][key]['timeError']-1))
        comps['ssa vs '+name]=entry
    events=b.read(OUT/'ssa/profile/profile.json')['events'];st={}
    for key in ('LF neighbor selection','LF path shifts','LF reservoir gather'):
        v=np.array([x['records'] for n,x in events.items() if n.endswith('/'+key+'/gpu_time')]);assert v.size
        st[key]=float(np.median(v.sum(0)))
    result=dict(arms=arms,matching=m,comparisons=comps,reference=meta,stageGPUms=st,
        referencePasses5Percent=max(v for a in arms.values() for v in a['referenceNoiseFractions'].values())<=.05,
        validation=b.read(OUT/'validation.json'),
        metrics='Linear full-illumination physical R/G/B subpixels; epsilon=.01*mean(reference); eight independent seeds plus deterministic replay',
        timeConvention='seconds * (mean per-seed error)^2; timeMeanSquaredError separately stores seconds * mean(per-seed error^2)',
        uncertainty='20000 paired-seed bootstrap resamples; excludes timing/reference uncertainty')
    b.write(OUT/'results.json',result);report(result)
    print({n:dict(ms=a['frameMs'],errors={k:a['errors'][k]['mean'] for k in s.KEYS}) for n,a in arms.items()},flush=True)
    return result


def report(r):
    c=r['comparisons']['ssa vs pt'+str(r['matching']['matched'])]
    lines=['# CoffeeMaker SSA common-target matched-frame benchmark','',
        '## Outcome','',
        f"SSA loses to matched PT on RMSE ({c['RMSE']['errorChangePercent']:+.2f}%) and relRMSE ({c['relRMSE']['errorChangePercent']:+.2f}%), while improving MAPE ({c['MAPE']['errorChangePercent']:+.2f}%). The adjacent upper PT count preserves this conclusion. RMSE/relRMSE time-error also regress. This preset does not win across all three metrics.",'',
        'Both methods use the original CoffeeMaker materials; source geometry is unchanged. The normal/depth-gated spatial rounds accept fewer than six neighbours on average, while the ungated joint angular round fills nearly all six. This benchmark establishes the measured tradeoff; it does not isolate why it differs from diffuse Cornell.','',
        '## Configuration and results','',
        'Falcor9 native 1440x2560; lkg_go camera,35 degree verticalFOV; Continuous Point; convergence0.806078027657189; spacing0.012366020899872604; 1 tree; S6 S6 A6; six bounce limits; RR OFF; Hybrid(.25,.01); full sampling; temporal OFF; primary emission separated, reflected DI reused. LuminanceRGB targets throughout reuse with conditional physical-channel final shading. Normal StandardMaterial transport preserves original glass/metal/plastic.','',
        'S: SameViewTableR10 with normal/depth gate and no refill. A: optimized EPIDirect uniform band +/-4continuous views,+/-1row,+/-8panel-pixel residual, gate OFF. A can include same nominal view bins. Six requested slots in each of three rounds.','',
        f"Matched PT: {r['matching']['matched']}SPP; next count is an upper-budget sensitivity control. Reference: {r['reference']['spp']}SPP;5% noise gate passed={r['referencePasses5Percent']}.",'',
        '| Method | Frame ms | RMSE | relRMSE | MAPE | t x RMSE² | t x relRMSE² | t x MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,a in r['arms'].items():
        e=a['errors'];lines.append(f"| {name.upper()} | {a['frameMs']:.3f} | {e['RMSE']['mean']:.9f} | {e['relRMSE']['mean']:.9f} | {e['MAPE']['mean']:.9f} | {e['RMSE']['timeError']:.9g} | {e['relRMSE']['timeError']:.9g} | {e['MAPE']['timeError']:.9g} |")
    lines+=['','Time-error uses seconds times square of mean per-seed error; JSON also stores the distinct time times mean squared per-seed error. Bootstrap confidence intervals exclude reference and timing uncertainty. Timing uses three process medians from profiler-OFF device-fenced frames; stage profile is separate.','']
    for name,c in r['comparisons'].items():
        lines.append('- '+name+': '+'; '.join(f"{k} {v['errorChangePercent']:+.3f}% (95% {v['pairedBootstrap95']}), time-error {v['timeErrorChangePercent']:+.3f}%" for k,v in c.items()))
    lines+=['',f"Separate GPU stage medians (ms): {r['stageGPUms']}",'',f"Validation: {r['validation']}",'',
        'This is a matched-frame test, not five-second accumulation. The previous Gaussian CoffeeMaker reference was not reused. The Cornell emission-only material override is absent from this runtime. Scene assets and render inputs are hashed in manifest.json.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');args=ap.parse_args();b.OUT=OUT
    if args.analyze:analyze();return
    if not args.run:ap.error('Explicit --run required')
    prepare();validate();run('ssa','quality');m=match()
    for n in (m['matched'],m['matched']+1):run(n,'quality')
    run('ssa','profile');total=16384
    while True:
        reference(total);r=analyze()
        if r['referencePasses5Percent'] or total>=131072:break
        total*=2
    assert all(b.sha(p)==h for p,h in b.read(OUT/'manifest.json')['sceneInputs'].items())
    assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
    manifest=b.read(OUT/'manifest.json');manifest['completedControllerSHA256']=b.sha(__file__)
    manifest['optionValidation']='C++ float options match either exact requested value or its exact FP32 representation; no loose tolerance'
    b.write(OUT/'manifest.json',manifest);shutil.copy2(__file__,OUT/'benchmark.py')
    b.status('Completed CoffeeMaker SSA matched-PT benchmark',referenceSPP=total,referencePasses5Percent=r['referencePasses5Percent'])


if __name__=='__main__':main()

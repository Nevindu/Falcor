"""Authorized native diffuse Cornell nominal CSR SSA + matching PT renders."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, copy, csv, json, os, shutil, subprocess, time, traceback
import benchmark_cornell_ssa_band as band
import validate_epi_nominal_csr as oracle
import numpy as np
b=band.b
ROOT=band.ROOT
PRIOR=band.PRIOR
SELECTOR_RUN=Path('D:/Falcor9-Benchmarks/epi-direct-nominal-csr/20261112T011747991924Z')
CONTINUOUS=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-race-vs-epidirect/20261105T142220934310Z')
OUT=None
SEEDS=[27182819+104729*i for i in range(8)]
METRICS=('RMSE','relRMSE','MAPE')

def config(method='ssa',phase='quality',spp=None,seeds=None,diagnostic=False):
    c=b.read(PRIOR/('b6/rgb/quality/settings.json' if method=='ssa' else 'b6/pt28/quality/settings.json'))
    c.update(scene=str(OUT/'cornell_box.pyscene'),phase=phase,seeds=SEEDS+[SEEDS[0]] if seeds is None else seeds)
    o=c['options'];o['useRTXDI']=False
    o['samplesPerPixel']=1 if method=='ssa' else (28 if spp is None else spp)
    lf=o['lightFieldOptions'];lf.update(calibrationProfile=str(OUT/'calibration.json'),interlacedViewMode='DiscreteNominal',
        epiDirectNominal=method=='ssa',epiDirectCellEnumeration=False,epiDirectEnumeration=False,epiDirectIntervalRanks=False,
        epiDirectRandomOrder=False,epiDirectSpatialRounds=2 if method=='ssa' else 0,
        epiDirectFinalNeighbors=0,epiDirectFinalSeedRound=-1,epiDirectViewRadius=4.,epiRowRadius=1,epiDirectResidualRadius=8.,
        epiGeometryGate=False,epiCompatibilityAlpha=0.,neighborDiagnosticSamples=4096 if diagnostic else 0,
        measureReuseSuccess=diagnostic,profileReuseStages=phase=='profile')
    return c

def idle(label):
    b.idle();rows=[]
    for i in range(3):
        x=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip()
        rows.append([float(v.strip()) for v in x.split(',')])
        if i<2:time.sleep(1)
    b.write(OUT/(label+'-gpu-before.json'),rows)
    assert max(r[0] for r in rows)<=10,'Other GPU workload active; do not stop unrelated work'

def prepare():
    if (OUT/'prepared.json').exists():return
    b.idle();assert shutil.disk_usage(OUT).free>12*2**30
    b.status('Preparing native nominal SSA render and matching reference')
    shutil.copytree(SELECTOR_RUN/'runtime',OUT/'runtime',ignore=b.IGNORE)
    # Same verified Lambertian emitter policy as all diffuse Cornell comparisons.
    rel='shaders/Rendering/Materials/StandardMaterialInstance.slang'
    shutil.copy2(PRIOR/'runtime'/rel,OUT/'runtime'/rel)
    base=b.read(PRIOR/'b6/rgb/quality/settings.json')
    shutil.copy2(base['scene'],OUT/'cornell_box.pyscene')
    shutil.copy2(base['options']['lightFieldOptions']['calibrationProfile'],OUT/'calibration.json')
    worker=(PRIOR/'worker.py').read_text()
    # Keep the sampled actual nominal guides for support/RNG validation. Remove
    # only this worker's unnecessary large reservoir scratch as in prior runs.
    worker=worker.replace("['.reservoirs.bin','.compat-target.f32','.compat-source.f32','.epi-guide.f32']","['.reservoirs.bin','.compat-target.f32','.compat-source.f32']")
    assert "['.reservoirs.bin','.compat-target.f32','.compat-source.f32']" in worker
    (OUT/'worker.py').write_text(worker)
    for p in (Path(__file__),Path(band.__file__),Path(b.__file__),Path(oracle.__file__)):
        shutil.copy2(p,OUT/p.name)
    b.write(OUT/'protocol.json',dict(scene='Fully diffuse Cornell: PBRTDiffuse surfaces, emission-only StandardMaterial light',
        dimensions=[1440,2560],viewMode='DiscreteNominal',filter='Point',viewSpacingMeters=.018409167,
        nominalCameraCenterBaselineMeters=65*.018409167,trees=1,rounds='S6 S6 A6',bounces=6,shift='Hybrid',
        lighting='Primary emission separate, reflected DI inside ReSTIR PT; RTXDI off; full illumination scored',
        target='Common LuminanceRGB reuse, conditional final physical-channel shading',temporal=False,repurposing=False,
        spatial='SameViewTableR10, normal/depth gate, no refill',angular='Nominal CSR, uniform, V=4 Ry=1 Rx=8 pixels, no gate',
        seeds=SEEDS,reference='New matching nominal PT, two independent halves; 16384 total SPP initially, extend to32768 if reference noise exceeds10% of either tested RMSE/relRMSE',
        metrics='Physical RGB channels. e=I-reference; epsilon=.01*mean(reference); RMSE=sqrt(mean(e^2)); relRMSE=sqrt(mean((e/(reference+epsilon))^2)); MAPE=mean(abs(e)/(reference+epsilon)).',
        timeError='ms*(mean per-seed error)^2; ms*mean(per-seed error^2) stored separately',
        timing='Profiler off; 2s preconditioning,24warmup,16fenced frames; three independent process medians. Adjacent PT SPP bracket.',
        uncertainty='Eight paired independent seeds,20000 bootstrap draws; excludes timing/reference uncertainty',
        comparison='Fresh matched nominal PT. Previous Continuous SSA retained separately with its own reference; not an isolated selector-quality comparison.'))
    b.write(OUT/'manifest.json',dict(camera=b.read(PRIOR/'manifest.json')['camera'],runtimeHashes=b.hashes(OUT/'runtime'),
        selectorSourceManifest=b.read(SELECTOR_RUN/'manifest.json'),sourceRuntime=str(SELECTOR_RUN/'runtime'),
        materialOverrideSource=str(PRIOR/'runtime'/rel),sceneSHA256=b.sha(OUT/'cornell_box.pyscene'),
        calibrationSHA256=b.sha(OUT/'calibration.json'),workerSHA256=b.sha(OUT/'worker.py'),controllerSHA256=b.sha(__file__),
        createdUTC=datetime.now(timezone.utc).isoformat(),initialFreeBytes=shutil.disk_usage(OUT).free))
    b.write(OUT/'prepared.json',dict(complete=True))

def launch(label,c):
    if c['phase'] in ('timing','profile') and not (OUT/label/'completion.json').exists():idle(label)
    return b.launch(label,c)

def score(im,ref):
    e=im-ref;den=ref+.01*ref.mean()
    return dict(RMSE=float(np.sqrt(np.mean(e*e))),relRMSE=float(np.sqrt(np.mean((e/den)**2))),MAPE=float(np.mean(abs(e)/den)))

def reference(chunks=1):
    images=[[],[]];inputs=[]
    for chunk in range(chunks):
        for half in range(2):
            seeds=[50000000+100000000*half+500000000*chunk+1000003*i for i in range(128)]
            f=launch(f'reference/half-{half}-chunk-{chunk}',config('pt','reference',64,seeds))
            m=b.read(f/'reference.json');p=f/m['image'];images[half].append(b.rgb(p).astype('f8'))
            inputs.append(dict(path=str(p),sha256=b.sha(p),spp=m['spp'],half=half,chunk=chunk))
    a=np.mean(images[0],axis=0);bb=np.mean(images[1],axis=0);ref=(a+bb)/2;noise=(a-bb)/2
    p=OUT/f'reference-{chunks*16384}.npy';np.save(p,ref)
    meta=dict(path=str(p),sha256=b.sha(p),spp=chunks*16384,inputs=inputs,noise=score(ref+noise,ref),
        estimator='Two equal independent halves: reference=(A+B)/2; noise=(A-B)/2',epsilon=float(.01*ref.mean()),viewMode='DiscreteNominal')
    b.write(OUT/'reference.json',meta);return ref

def diagnostics():
    f=OUT/'ssa/diagnostic';c=config(diagnostic=True,seeds=[SEEDS[0]])
    launch('ssa/diagnostic',c);r=b.read(f/'samples.json')[0];m=r['neighbors']
    selected=np.fromfile(m['path'],'<u4').reshape(m['rounds'],m['sampleCount'],m['slots'])
    guides=np.fromfile(m['path']+'.epi-guide.f32','<f4').reshape(-1,4)
    targets=np.arange(m['sampleCount'],dtype='u4')*m['sampleStride']
    cal=b.read(OUT/'calibration.json')['optics'];mapcal=b.read(SELECTOR_RUN/'calibration-1.json')['optics']
    assert all(cal[k]==mapcal[k] for k in ('lineCount','tanTilt','offset','reverseViews','viewCount'))
    views=np.fromfile(SELECTOR_RUN/'order1.views.u32','<u4').view('u1')[:11059200]
    counts=[]
    for target,g,ids in zip(targets,guides,selected[2]):
        # Renderer salts the frame seed by the physical reuse round before the
        # selector's own local target/round domain separation.
        selection_seed=(SEEDS[0]+2*0x9e3779b9)&0xffffffff
        case=np.zeros((),oracle.DT);case['guide']=g;case['key']=(target,selection_seed,2,6);case['band']=(4,1,8,0)
        assert g[2]==np.float32(int(views[target])-32.5)
        pool=oracle.pool_for(case,views);counts.append(len(pool))
        actual=ids[ids!=0xffffffff].tolist()
        assert actual==oracle.select(pool,case['key']),(int(target),actual,oracle.select(pool,case['key']))
    q=b.read(OUT/'ssa/quality/samples.json')[0]
    assert np.array_equal(b.rgb(f/r['image']).view('u4'),b.rgb(OUT/'ssa/quality'/q['image']).view('u4'))
    stats=r['statistics'];assert stats['epiDirectNominal'] and stats['epiLookup']=='NominalCSR'
    assert stats['conditionalPhysicalChannelShading'] and stats['reuseTargetFunction']=='LuminanceRGB'
    result=dict(sampleCount=len(targets),actualNominalGuides=True,exactCPUSupportAndRNGPassed=True,
        eligible=band.summary(counts),fillByRound=np.mean(selected!=0xffffffff,axis=(1,2)).tolist(),
        meanAcceptedByRound=np.sum(selected!=0xffffffff,axis=2).mean(1).tolist(),diagnosticImageBitwise=True,statistics=stats)
    b.write(OUT/'diagnostics.json',result)

def timing(method,spp=None):
    arm='ssa' if method=='ssa' else f'pt{spp}';times=[]
    for i in range(3):
        f=launch(f'{arm}/timing-{i}',config(method,'timing',spp,[]))
        times.append(float(np.median(b.read(f/'timing.json')['samplesMs'])))
    return dict(ms=float(np.median(times)),processMedians=times)

def match():
    if (OUT/'matching.json').exists():return b.read(OUT/'matching.json')
    reuse=timing('ssa');pt={28:timing('pt',28)}
    n=max(1,int(28*reuse['ms']/pt[28]['ms']))
    for _ in range(12):
        for z in (n,n+1):
            if z not in pt:pt[z]=timing('pt',z)
        if pt[n]['ms']<=reuse['ms']<pt[n+1]['ms']:break
        n+=1 if pt[n+1]['ms']<=reuse['ms'] else -1
        assert 1<=n<128
    else:raise RuntimeError('Unstable PT bracket')
    result=dict(ssa=reuse,pt=pt,matchedSPP=n,upperSPP=n+1)
    b.write(OUT/'matching.json',result);return result

def analyze():
    matching=b.read(OUT/'matching.json');meta=b.read(OUT/'reference.json');assert b.sha(meta['path'])==meta['sha256'];ref=np.load(meta['path'])
    boot=np.random.default_rng(20261112).integers(0,8,(20000,8));arms={}
    for arm in ('ssa',f'pt{matching["matchedSPP"]}',f'pt{matching["upperSPP"]}'):
        rows=b.read(OUT/arm/'quality/samples.json');assert [r['seed'] for r in rows[:8]]==SEEDS
        ims=[b.rgb(OUT/arm/'quality'/r['image']) for r in rows]
        assert np.array_equal(ims[0].view('u4'),ims[-1].view('u4')),'Repeat differs'
        times=matching['ssa'] if arm=='ssa' else matching['pt'][arm[2:]]
        per=[dict(seed=seed,**score(im.astype('f8'),ref)) for seed,im in zip(SEEDS,ims[:8])];errs={}
        for k in METRICS:
            v=np.array([r[k] for r in per]);mean=float(v.mean())
            errs[k]=dict(mean=mean,std=float(v.std(ddof=1)),bootstrap95=np.quantile(v[boot].mean(1),[.025,.975]).tolist(),
                timeErrorMs=times['ms']*mean**2,timeMeanSquaredErrorMs=times['ms']*float(np.mean(v*v)))
        arms[arm]=dict(frameMs=times['ms'],processMedianMs=times['processMedians'],errors=errs,perSeed=per,repeatBitwise=True)
    ptarm=f'pt{matching["matchedSPP"]}';compare={}
    for k in METRICS:
        a=np.array([x[k] for x in arms['ssa']['perSeed']]);p=np.array([x[k] for x in arms[ptarm]['perSeed']])
        compare[k]=dict(changePercent=100*(a.mean()/p.mean()-1),pairedBootstrap95=np.quantile(100*(a[boot].mean(1)/p[boot].mean(1)-1),[.025,.975]).tolist(),
            timeErrorChangePercent=100*(arms['ssa']['errors'][k]['timeErrorMs']/arms[ptarm]['errors'][k]['timeErrorMs']-1))
    old=b.read(CONTINUOUS/'results.json');band.OUT=OUT
    noise={k:meta['noise'][k]/min(x['errors'][k]['mean'] for x in arms.values()) for k in METRICS}
    result=dict(arms=arms,nominalSSAVsMatchedPT=compare,reference=meta,referenceNoiseFractions=noise,
        diagnostics=b.read(OUT/'diagnostics.json'),roundProfile=band.stages('ssa'),protocol=b.read(OUT/'protocol.json'),
        previousContinuous=dict(source=str(CONTINUOUS/'results.json'),sha256=b.sha(CONTINUOUS/'results.json'),
            arm=old['arms']['epidirect'],reference=old['reference'],warning='Different rays and reference; contextual comparison, not isolated selector effect'))
    b.write(OUT/'results.json',result)
    lines=['# Diffuse Cornell: one-tree nominal CSR SSA versus matched PT','',
        'Native Go 1440×2560. DiscreteNominal Point, 18.409167 mm/view, six bounces. S6→S6→A6, gated SameViewTableR10 spatial prefix, ungated uniform nominal EPIDirect A (±4 views, ±1 row, ±8 logical-pixel residual). One initial tree, common LuminanceRGB reuse target and conditional physical-channel final shading. Primary emission separate, reflected DI reused; RTXDI, temporal reuse and repurposing off.','',
        '| Method | Frame ms | RMSE | relRMSE | MAPE | ms×RMSE² | ms×relRMSE² | ms×MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,r in arms.items():
        e=r['errors'];lines.append(f'| {a} | {r["frameMs"]:.3f} | '+' | '.join(f'{e[k]["mean"]:.8f}' for k in METRICS)+' | '+' | '.join(f'{e[k]["timeErrorMs"]:.8f}' for k in METRICS)+' |')
    lines+=['','Matched PT is the highest measured adjacent integer SPP within the SSA time budget; the upper SPP arm is shown too. Eight independent paired seeds, with deterministic repeats. No frame accumulation except reference creation. Frame time: median of three profiler-off process medians. Time-error uses ms×(mean per-seed error)²; the alternative is saved separately.','',
        'Physical R/G/B errors, not luminance. epsilon=0.01×mean(reference); RMSE=sqrt(mean(e²)); relRMSE=sqrt(mean((e/(reference+epsilon))²)); MAPE=mean(abs(e)/(reference+epsilon)).','',
        '| Metric | SSA change vs matched PT | Paired bootstrap 95% interval | Time-error change |','|---|---:|---|---:|']
    for k,c in compare.items():lines.append(f'| {k} | {c["changePercent"]:+.2f}% | {c["pairedBootstrap95"]} | {c["timeErrorChangePercent"]:+.2f}% |')
    lines+=['','Intervals describe seed variation only; timing and reference uncertainty excluded.',
        '',f'Reference: {meta["spp"]} SPP, independently accumulated nominal halves. Estimated reference-noise fractions: {noise}.',
        '', '## Per-round GPU profile','', '| Round | Selection ms | Shift ms | Merge ms |','|---|---:|---:|---:|']
    for r,s in result['roundProfile'].items():lines.append(f'| {r} | {s["LF neighbor selection"]:.3f} | {s["LF path shifts"]:.3f} | {s["LF reservoir gather"]:.3f} |')
    lines+=['','Separate profiler-enabled run; these GPU values are not directly additive to profiler-off wall time. Static CSR build excluded from steady-state frame time but included in process startup.',
        '', '## Previous Continuous SSA: separate camera model','',
        '| Mode | Frame ms | RMSE | relRMSE | MAPE |','|---|---:|---:|---:|---:|']
    o=old['arms']['epidirect'];lines.append(f'| Continuous optimized EPIDirect SSA | {o["frameMs"]:.3f} | '+' | '.join(f'{o["errors"][k]["mean"]:.8f}' for k in METRICS)+' |')
    lines += ['', 'That saved arm uses its own 32768-SPP Continuous reference. The scene, spacing, bounce/lighting/target policy, counts and nominal band radii agree, but nominal ray generation changes every stage and the angular population. This comparison cannot attribute an error change to lookup arithmetic alone.',
        '',f'Saved comparison source: `{CONTINUOUS / "results.json"}`.',
        '',f'Validation: {result["diagnostics"]["sampleCount"]} sampled targets, actual nominal guide coordinates and exact selected-ID/RNG parity with exhaustive CPU selection; diagnostic image matches ordinary render. Mean accepted neighbours: {result["diagnostics"]["meanAcceptedByRound"]}.',
        '', 'All captures, effective settings, material audits, seeds, source/binary hashes, per-seed metrics and process logs are retained in this run.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (OUT/'table.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','frameMs',*METRICS,*['msTimesMean'+k+'Squared' for k in METRICS]])
        for arm,r in arms.items():w.writerow([arm,r['frameMs'],*[r['errors'][k]['mean'] for k in METRICS],*[r['errors'][k]['timeErrorMs'] for k in METRICS]])
    return result

def run():
    prepare()
    launch('ssa/quality',config())
    diagnostics()
    matching=match()
    for n in (matching['matchedSPP'],matching['upperSPP']):launch(f'pt{n}/quality',config('pt',spp=n))
    launch('ssa/profile',config(phase='profile',seeds=[]))
    ref=reference(1)
    minimum={k:float('inf') for k in METRICS}
    for arm in ('ssa',f'pt{matching["matchedSPP"]}',f'pt{matching["upperSPP"]}'):
        scores=[score(b.rgb(OUT/arm/'quality'/row['image']).astype('f8'),ref) for row in b.read(OUT/arm/'quality/samples.json')[:8]]
        for k in METRICS:minimum[k]=min(minimum[k],float(np.mean([s[k] for s in scores])))
    noise=b.read(OUT/'reference.json')['noise']
    if any(noise[k]/minimum[k]>.10 for k in ('RMSE','relRMSE')):reference(2)
    analyze()
    assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
    b.write(OUT/'completion.json',dict(complete=True,completedUTC=datetime.now(timezone.utc).isoformat(),
        reportSHA256=b.sha(OUT/'REPORT.md'),resultsSHA256=b.sha(OUT/'results.json')))
    b.status('Completed nominal SSA and matched PT render benchmark')

def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--phase',choices=['run','analyze'],default='run');a=ap.parse_args()
    OUT=a.out.resolve();assert OUT.drive.upper()=='D:' and OUT.exists();b.OUT=OUT;band.OUT=OUT;b.subset=band.effective_subset
    scratch=OUT/'scratch';scratch.mkdir(exist_ok=True);os.environ.update(TEMP=str(scratch),TMP=str(scratch),PYTHONDONTWRITEBYTECODE='1')
    try:run() if a.phase=='run' else analyze()
    except Exception:
        b.write(OUT/'failure.json',dict(traceback=traceback.format_exc(),utc=datetime.now(timezone.utc).isoformat()));raise
if __name__=='__main__':main()

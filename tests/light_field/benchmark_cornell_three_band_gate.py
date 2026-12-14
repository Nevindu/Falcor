"""Authorized six-arm SSA normal/depth gate comparison; no new PT renders."""
from pathlib import Path
import argparse, copy, json, os, shutil, traceback
import numpy as np
import benchmark_cornell_ssa_view4_modes as base
b=base.b; band=base.band
PREV=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-view4-continuous-vs-rank-tiles/20261112T044131783952Z')
BANDS={'original':(4,1,8),'wide16':(16,20,1),'wide4':(4,20,1)}
ARMS=[f'{name}/{mode}' for name in BANDS for mode in base.ARMS]
OUT=None

def config(arm,phase,diagnostic=False):
    name,mode=arm.split('/');c=b.read(PREV/mode/'quality/settings.json')
    c.update(scene=str(OUT/'cornell_box.pyscene'),phase=phase,seeds=base.SEEDS if diagnostic else base.SEEDS+[base.SEEDS[0]] if phase=='quality' else [])
    V,Ry,R=BANDS[name]
    c['options']['lightFieldOptions'].update(calibrationProfile=str(OUT/'calibration.json'),epiDirectViewRadius=float(V),epiRowRadius=Ry,epiDirectResidualRadius=float(R),
        epiGeometryGate=True,neighborDiagnosticSamples=4096 if diagnostic else 0,measureReuseSuccess=diagnostic,profileReuseStages=phase=='profile')
    return c

def oldfolder(arm):
    name,mode=arm.split('/')
    if name=='original':return (base.CONT/'epidirect') if mode=='continuous' else (base.NOM/'ssa')
    return (base.VIEW16 if name=='wide16' else PREV)/mode

def prepare():
    if (OUT/'prepared.json').exists():return
    b.idle();assert shutil.disk_usage(OUT).free>18*2**30
    if not (OUT/'runtime').exists():shutil.copytree(PREV/'runtime',OUT/'runtime',ignore=b.IGNORE)
    for name in ('cornell_box.pyscene','calibration.json','references.json'):shutil.copy2(PREV/name,OUT/name)
    worker=(PREV/'worker.py').read_text().replace("['.reservoirs.bin','.compat-target.f32','.compat-source.f32']","['.reservoirs.bin']")
    assert worker!=(PREV/'worker.py').read_text()
    (OUT/'worker.py').write_text(worker)
    for p in (Path(__file__),Path(base.__file__),Path(base.prior.__file__),Path(band.__file__),Path(b.__file__)):
        shutil.copy2(p,OUT/p.name)
    assert b.hashes(OUT/'runtime')==b.read(PREV/'manifest.json')['runtimeHashes']
    for arm in ARMS:
        c=config(arm,'quality');old=b.read(oldfolder(arm)/'quality/settings.json')
        for d in (c,old):
            d['scene']='same';d['options']['lightFieldOptions']['calibrationProfile']='same'
            d['options'].setdefault('useRTXDI',False)
            d['options']['lightFieldOptions'].setdefault('epiDirectNominal',False)
        # Original nominal quality used CSR; rank tiles already validated bitwise.
        for k in ('epiDirectNominalRankTiles','epiDirectViewRadius','epiRowRadius','epiDirectResidualRadius','epiGeometryGate'):
            old['options']['lightFieldOptions'][k]=c['options']['lightFieldOptions'][k]
        # Older campaigns differ in capture bookkeeping, never transport settings.
        assert c['options']==old['options'],(arm,'Unexpected renderer option change')
    refs=b.read(OUT/'references.json')
    for r in refs.values():assert b.sha(r['path'])==r['sha256']
    b.write(OUT/'manifest.json',dict(runtimeHashes=b.hashes(OUT/'runtime'),workerSHA256=b.sha(OUT/'worker.py'),controllerSHA256=b.sha(__file__),
        camera=b.read(PREV/'manifest.json')['camera'],source=str(PREV),references=refs))
    b.write(OUT/'protocol.json',dict(scope=__doc__,bands=BANDS,arms=ARMS,seeds=base.SEEDS,
        settings='Diffuse Cornell native 1440x2560; Point; 18.409167 mm/view; 1 tree; S6 S6 A6; Hybrid; six bounces; common luminance RGB target; conditional physical-channel shading; primary emission separate, DI reused; temporal/repurposing/RTXDI off.',
        gate='Both primary normals valid; dot>=0.5; abs(radialDepthDifference)<0.1*targetDepth from central camera. Selected-slot rejection, no refill; S unchanged.',
        timing='Three alternating process medians per arm; profiler OFF; 2s precondition,24warmup,16 fenced frames. Separate profiler-ON stage captures.',
        metrics=b.read(PREV/'protocol.json')['metrics'],timeError='ms*(mean per-seed error)^2, separately ms*mean(error^2)',
        uncertainty='20000 paired-seed bootstrap; excludes reference and timing uncertainty',
        comparison='Saved ungated images and timing; same references. Different camera modes remain distinct ray models.',newPTRenders=False))
    b.write(OUT/'configs.json',{a:config(a,'quality') for a in ARMS});b.write(OUT/'prepared.json',dict(complete=True))

def launch(label,c):
    return base.launch(label,c)

def analyze():
    rng=np.random.default_rng(20261112);boot=rng.integers(0,8,(20000,8));results={};refs=b.read(OUT/'references.json')
    for mode in base.ARMS:
        ref=np.load(refs[mode]['path']).astype('f8')
        for name in BANDS:
            arm=f'{name}/{mode}';folder=OUT/arm;old=oldfolder(arm)
            for phase in ('quality','diagnostic','profile','timing-0','timing-1','timing-2'):
                assert b.read(folder/phase/'completion.json')['complete'] and b.read(folder/phase/'process-result.json')['code']==0
            samples=b.read(folder/'quality/samples.json');previous=b.read(old/'quality/samples.json')
            assert [s['seed'] for s in samples[:8]]==base.SEEDS==[s['seed'] for s in previous[:8]]
            assert np.array_equal(b.rgb(folder/'quality'/samples[0]['image']).view('u4'),b.rgb(folder/'quality'/samples[-1]['image']).view('u4'))
            per=[];off=[]
            for s,p in zip(samples[:8],previous[:8]):
                per.append(dict(seed=s['seed'],**base.prior.score(b.rgb(folder/'quality'/s['image']).astype('f8'),ref)))
                off.append(dict(seed=p['seed'],**base.prior.score(b.rgb(old/'quality'/p['image']).astype('f8'),ref)))
            times=[float(np.median(b.read(folder/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)];ms=float(np.median(times))
            if name=='original':
                tr=b.read(base.TILES/'results.json');offms=tr['continuous' if mode=='continuous' else 'tiles']['frameMs']
            else:offms=b.read((base.VIEW16 if name=='wide16' else PREV)/'results.json')['arms'][mode]['frameMs']
            errors={}
            for k in base.METRICS:
                x=np.array([r[k] for r in per]);z=np.array([r[k] for r in off])
                errors[k]=dict(mean=float(x.mean()),std=float(x.std(ddof=1)),bootstrap95=np.quantile(x[boot].mean(1),[.025,.975]).tolist(),
                    timeErrorMs=ms*float(x.mean()**2),timeMeanSquaredErrorMs=ms*float(np.mean(x*x)),ungatedMean=float(z.mean()),
                    changePercent=100*float(x.mean()/z.mean()-1),pairedChange95=np.quantile(100*(x[boot].mean(1)/z[boot].mean(1)-1),[.025,.975]).tolist(),
                    timeErrorChangePercent=100*float(ms*x.mean()**2/(offms*z.mean()**2)-1))
            rows=b.read(folder/'diagnostic/samples.json');oldrows=b.read(old/'diagnostic/samples.json');accepted=[];oldfills=[];rejected=0
            # Reconstruct the unchanged ungated proposals with the existing exact RNG,
            # allowing all eight gated seeds even where the old diagnostic has one.
            display=base.oracle.Display(b.read(OUT/'calibration.json')['optics'])
            views=np.fromfile(base.VALID/'order1.views.u32','<u4').view('u1')[:11059200];cache={}
            cam=np.array(b.read(OUT/'manifest.json')['camera']['position'],dtype='f4')
            for sr,qr in zip(rows,samples):
                assert sr['seed']==qr['seed'] and sr['statistics']['epiGeometryGate'] and sr['statistics']['epiGateGeometry']=='InitialPrimaryHit'
                assert np.array_equal(b.rgb(folder/'diagnostic'/sr['image']).view('u4'),b.rgb(folder/'quality'/qr['image']).view('u4'))
                meta=sr['neighbors'];p=meta['path'];ids=np.fromfile(p,'<u4').reshape(3,meta['sampleCount'],6)
                guide=np.fromfile(p+'.epi-guide.f32','<f4').reshape(-1,4);targets=np.arange(len(guide))*meta['sampleStride']
                V,Ry,R=BANDS[name];epoch=(int(sr['seed'])+2*0x9e3779b9)&0xffffffff
                raw=[]
                for t,g in zip(targets,guide):
                    key=(int(t),g.tobytes())
                    case=np.zeros((),base.validation.base.DT);case['guide']=g;case['key']=(t,epoch,2,6);case['band']=(V,Ry,R,0)
                    if key not in cache:cache[key]=base.validation.gpu_pool(case,views) if mode=='nominal-tiles' else display.pool(int(t),g,R,V,Ry)
                    pool=cache[key]
                    selected=base.validation.base.select(pool,case['key']) if mode=='nominal-tiles' else base.oracle.select_oracle(pool,int(t),epoch,2)
                    raw.append(list(selected)+[0xffffffff]*(6-len(selected)))
                raw=np.array(raw,'u4');valid=ids[2]!=0xffffffff
                assert np.array_equal(ids[2][valid],raw[valid]),'Gate refilled/reordered proposals'
                rejected+=int(np.sum((raw!=0xffffffff)&~valid));oldfills.append(float(np.mean(np.sum(raw!=0xffffffff,axis=1))))
                # The first two rounds are unaffected by the angular-only gate.
                match=next((s for s in oldrows if s['seed']==sr['seed']),None)
                if match:
                    oi=np.fromfile(match['neighbors']['path'],'<u4').reshape(ids.shape)
                    assert np.array_equal(ids[:2],oi[:2]),'Spatial prefix changed'
                th=np.fromfile(p+'.compat-target.f32','<f4').reshape(-1,6)
                sh=np.fromfile(p+'.compat-source.f32','<f4').reshape(3,len(th),6,6)[2]
                dot=np.sum(sh[...,3:]*th[:,None,3:],axis=-1)
                td=np.linalg.norm(th[:,:3]-cam,axis=-1)[:,None];sd=np.linalg.norm(sh[...,:3]-cam,axis=-1)
                assert np.all(dot[valid]>=.5-1e-6) and np.all((abs(td-sd)-.1*td)[valid]<1e-6)
                accepted.append(np.sum(ids!=0xffffffff,axis=2).mean(1).tolist())
            results[arm]=dict(frameMs=ms,processMedians=times,ungatedFrameMs=offms,frameChangePercent=100*(ms/offms-1),errors=errors,
                perSeed=per,ungatedPerSeed=off,roundProfile=band.stages(arm),meanAcceptedByRound=np.mean(accepted,axis=0).tolist(),
                ungatedAngularFill=float(np.mean(oldfills)),rejectedAngularSlots=rejected,reference=refs[mode],
                validation='All surviving slots preserve exact ungated proposal IDs; survivors pass normal/depth; S prefix preserved; diagnostic/quality/repeat images bitwise.')
            b.write(OUT/'partial-results.json',results);b.status('Analyzed gated arm',arm=arm)
    b.write(OUT/'results.json',dict(protocol=b.read(OUT/'protocol.json'),arms=results))
    lines=['# Three-band SSA normal/depth gate comparison','',b.read(OUT/'protocol.json')['settings'],'',b.read(OUT/'protocol.json')['gate'],'',
        '| Band / mode | Frame ms | A selection ms | A shift ms | Accepted A / 6 | RMSE | relRMSE | MAPE |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in results.items():
        lines.append(f'| {arm} | {r["frameMs"]:.3f} | {r["roundProfile"]["3"]["LF neighbor selection"]:.3f} | {r["roundProfile"]["3"]["LF path shifts"]:.3f} | {r["meanAcceptedByRound"][2]:.4f} | '+' | '.join(f'{r["errors"][k]["mean"]:.6f}' for k in base.METRICS)+' |')
    lines+=['','Original: ±4 views, ±1 row, ±8 px residual. wide16: ±16 views, ±20 rows, ±1 px. wide4: ±4 views, ±20 rows, ±1 px. One pixel equals three physical subpixels.','',
        '| Band / mode | Frame change | RMSE change | relRMSE change | MAPE change |','|---|---:|---:|---:|---:|']
    for arm,r in results.items():lines.append(f'| {arm} | {r["frameChangePercent"]:+.2f}% | '+' | '.join(f'{r["errors"][k]["changePercent"]:+.2f}%' for k in base.METRICS)+' |')
    lines+=['','| Band / mode / metric | Seed mean | 95% mean interval | Gate change 95% | ms × (mean error)² | ms × mean(error²) |','|---|---:|---|---|---:|---:|']
    for arm,r in results.items():
        for k,e in r['errors'].items():lines.append(f'| {arm} / {k} | {e["mean"]:.9f} | {e["bootstrap95"]} | {e["pairedChange95"]} | {e["timeErrorMs"]:.9f} | {e["timeMeanSquaredErrorMs"]:.9f} |')
    lines+=['','All six arms completed eight quality and diagnostic seeds, first-seed repeat, three independent timing processes and a separate profile. Validation passed. Frame timing profiler OFF; stages profiler ON, measured separately. Saved ungated timing comes from earlier campaigns; reference/timing uncertainty is excluded from seed bootstrap. No equal-time PT comparison.','',b.read(OUT/'protocol.json')['metrics'],'','Exact references, raw timings, gate checks, source/runtime hashes and individual seed errors are saved in JSON and each worker folder.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
    b.write(OUT/'completion.json',dict(complete=True,resultsSHA256=b.sha(OUT/'results.json'),reportSHA256=b.sha(OUT/'REPORT.md')))

def run():
    prepare()
    for arm in ARMS:
        launch(arm+'/quality',config(arm,'quality'))
        launch(arm+'/diagnostic',config(arm,'quality',True))
    for i in range(3):
        for arm in (ARMS if i%2==0 else ARMS[::-1]):launch(arm+f'/timing-{i}',config(arm,'timing'))
    for arm in ARMS:launch(arm+'/profile',config(arm,'profile'))
    analyze()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--analyze',action='store_true');args=ap.parse_args()
    OUT=args.out;assert OUT.drive.upper()=='D:' and OUT.exists()
    base.OUT=OUT;b.OUT=OUT;band.OUT=OUT;b.subset=band.effective_subset
    (OUT/'scratch').mkdir(exist_ok=True);os.environ.update(TEMP=str(OUT/'scratch'),TMP=str(OUT/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    try:analyze() if args.analyze else run()
    except Exception:
        b.write(OUT/'failure.json',dict(traceback=traceback.format_exc()));raise

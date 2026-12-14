"""Optional nominal row-mask culling: exact support/ID/image parity and timing."""
from pathlib import Path
import argparse, json, os, shutil, subprocess, traceback, time
import numpy as np
import validate_epi_nominal_csr as v
import validate_epi_wide_band as wide
import benchmark_cornell_ssa_nominal_csr as old

b=old.b; band=old.band; ROOT=v.ROOT; OUT=None
GATED=Path('D:/Falcor9-Benchmarks/cornell-ssa-three-bands-normal-depth-gate/20261112T084549774848Z')
VALID=wide.OLD.parent.parent/'epi-direct-wide-band-validation/20261112T040041617731Z'
RECENT=Path('D:/Falcor9-Benchmarks/cornell-ssa-nominal-residual-2-4/20261112T122508667134Z')
SEEDS=old.SEEDS
ARMS=[f'{name}/mask{t}' for name in ('wide4','wide16') for t in (0,4,8)]

def prepare():
    if (OUT/'prepared.json').exists():return
    assert shutil.disk_usage(OUT).free>12*2**30
    v.freeze(OUT)
    # Preserve the verified emission-only Cornell light used by the control.
    runtime=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-view4-continuous-vs-rank-tiles/20261112T044131783952Z/runtime')
    material='shaders/Rendering/Materials/StandardMaterialInstance.slang'
    shutil.copy2(runtime/material,OUT/'runtime'/material)
    for name in ('cornell_box.pyscene','calibration.json'):shutil.copy2(GATED/name,OUT/name)
    shutil.copy2(RECENT/'worker.py',OUT/'worker.py')
    for rev in (0,1):shutil.copy2(VALID/f'calibration-{rev}.json',OUT)
    original=v.readcases(VALID/'cases.bin')
    cases=[original]
    for V in (4,16):
        a=original[:4095].copy();a['band'][:]=(V,20,1,0);cases.append(a)
    # Explicit 32-row block transitions and tiny/wide/empty residual spans.
    rows=[]
    for y in (0,1,19,20,31,32,33,63,64,2539,2540,2558,2559):
        for n in (0,1,3,4,7,8,127,128,4318,4319):
            for V,Ry,R in ((0,0,0),(4,1,8),(4,4,1),(16,20,1),(16,20,8),(16,20,0)):
                h=(-128,-8,0,.1,8,128)[len(rows)%6]
                rows.append(((n,y,0,h/3),(y*4320+n,100000,len(rows)%3,(0,1,3,6,8)[len(rows)%5]),(V,Ry,R,0)))
    cases.append(np.array(rows,dtype=v.DT));cases=np.concatenate(cases)
    v.savecases(OUT/'cases.bin',cases)
    shutil.copy2(VALID/'frequency.bin',OUT/'frequency.bin')
    for tile in (0,4,8):
        folder=OUT/f'validate{tile}';folder.mkdir(exist_ok=True)
        for name in ('cases.bin','frequency.bin','calibration-0.json','calibration-1.json'):shutil.copy2(OUT/name,folder/name)
    src=b.read(OUT/'manifest.json')
    src.update(camera=b.read(RECENT/'manifest.json')['camera'],runtimeHashes=b.hashes(OUT/'runtime'),
        sceneSHA256=b.sha(OUT/'cornell_box.pyscene'),calibrationSHA256=b.sha(OUT/'calibration.json'),
        controllerSHA256=b.sha(__file__),workerSHA256=b.sha(OUT/'worker.py'),
        materialOverrideSource=str(runtime/material),control=str(GATED))
    b.write(OUT/'manifest.json',src)
    b.write(OUT/'protocol.json',dict(scope=__doc__,bands={'wide4':[4,20,1],'wide16':[16,20,1]},
        maskTiles=[0,4,8],seeds=SEEDS,casesPerOrder=len(cases),frequencyCasesPerOrder=len(v.readcases(OUT/'frequency.bin')),
        settings=b.read(GATED/'protocol.json'),
        timing='Three alternating independent process medians; profiler OFF;2s precondition,24warmup,16 fenced frames. Separate complete-selector/shift/merge profiler-ON timings.',
        validation='Full native GPU map/mask coverage both view orders; literal GPU full-row oracle; counts and exact selected IDs vs unculled stream; saved CPU-validated fixture; eight native image seeds vs saved control.',
        pointOnly=True,newPTRenders=False,defaultEnabled=False))
    shutil.copy2(__file__,OUT/'controller.py')
    b.write(OUT/'prepared.json',dict(complete=True))

def tests():
    if (OUT/'validation.json').exists():return
    v.run(OUT,'LightFieldEPINominalOptions')
    for tile in (0,4,8):
        folder=OUT/f'validate{tile}'
        env=dict(LF_NOMINAL_TILES='1',LF_NOMINAL_STREAMED='1',LF_NOMINAL_MASK_TILE=str(tile))
        v.run(folder,'LightFieldEPINominalValidate',env)
        v.run(folder,'LightFieldEPINominalValidate',dict(env,LF_NOMINAL_FAST='1'),log='frequency.log')
    summarize_validation()

def summarize_validation():
    summary={}
    cases=v.readcases(OUT/'cases.bin')
    recordedStart=len(v.readcases(VALID/'cases.bin'))
    recorded=np.zeros(len(cases),dtype=bool);recorded[recordedStart:recordedStart+8190]=True
    for tile in (4,8):
        orders=[]
        for rev in (0,1):
            for prefix in ('order','fast-order'):
                for suffix in ('results.u32','ids.u32'):
                    a=OUT/'validate0'/f'{prefix}{rev}.{suffix}';z=OUT/f'validate{tile}'/f'{prefix}{rev}.{suffix}'
                    assert b.sha(a)==b.sha(z),(tile,rev,prefix,suffix)
            stats=np.fromfile(OUT/f'validate{tile}'/f'order{rev}.row-culling.u32','<u4').reshape(-1,4)
            assert not stats[:,0].any()
            groups={}
            for name,V in (('wide4',4),('wide16',16)):
                mask=recorded&(cases['band'][:,0]==V)&(cases['band'][:,1]==20)&(cases['band'][:,2]==1)
                z=stats[mask];groups[name]=dict(cases=len(z),meanGroups=float(z[:,1].mean()),
                    meanSurviving=float(z[:,2].mean()),meanNonempty=float(z[:,3].mean()))
            orders.append(dict(order=rev,selectedIDsBitwise=True,groups=groups))
        summary[str(tile)]=orders
    # Compare unchanged original numerical cases to their previous CPU/GPU validation.
    n=len(v.readcases(VALID/'cases.bin'))
    for rev in (0,1):
        a=np.fromfile(OUT/f'validate0/order{rev}.ids.u32','<u4').reshape(-1,8)[:n]
        z=np.fromfile(VALID/f'order{rev}.ids.u32','<u4').reshape(-1,8)
        assert np.array_equal(a,z)
    b.write(OUT/'validation.json',dict(complete=True,masks=summary,priorCPUValidatedIDsMatch=True))

def config(arm,phase,diagnostic=False):
    name,mask=arm.split('/');tile=int(mask[4:])
    c=b.read(GATED/name/'nominal-tiles/quality/settings.json')
    c.update(scene=str(OUT/'cornell_box.pyscene'),phase=phase,
             seeds=[SEEDS[0]] if diagnostic or tile==0 else SEEDS)
    if phase!='quality':c['seeds']=[]
    c['validationCapture']=False
    lf=c['options']['lightFieldOptions']
    lf.update(calibrationProfile=str(OUT/'calibration.json'),epiDirectNominalRowMaskTile=tile,
        profileReuseStages=phase=='profile',neighborDiagnosticSamples=4096 if diagnostic else 0,measureReuseSuccess=diagnostic)
    assert lf['epiGeometryGate'] and lf['epiDirectNominalRankTiles'] and lf['randomDiskSampling']=='SameViewTableR10'
    return c

def compute_profile():
    """Saved-guide compute dispatches only; no Mogwai or scene-render launch."""
    assert b.read(OUT/'validation.json')['complete']
    shutil.copy2(ROOT/'build/windows-ninja-msvc/bin/Release/FalcorTest.exe',OUT/'runtime/FalcorTest.exe')
    p=ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPINominalTests.cpp'
    shutil.copy2(p,OUT/'sources-after'/p.relative_to(ROOT))
    guidesPath=OUT/'profile-guides.f32'
    if not guidesPath.exists():
        saved=v.readcases(OUT/'cases.bin')[:4095]['guide']
        guides=np.memmap(guidesPath,mode='w+',dtype='<f4',shape=(11059200,4))
        for first in range(0,len(guides),262144):
            ids=np.arange(first,min(first+262144,len(guides)),dtype='u4');n=(ids%4320).astype('f4')
            guides[first:first+len(ids),0]=np.float32(np.float32(np.float32(n+.5)/np.float32(3))*np.float32(3))-.5
            guides[first:first+len(ids),1]=(ids//4320).astype('f4')
            guides[first:first+len(ids),2]=0
            guides[first:first+len(ids),3]=saved[ids%len(saved),3]
        guides.flush();del guides
    results={}
    import csv
    for repeat in range(3):
        for V in ((4,16) if repeat%2==0 else (16,4)):
            folder=OUT/f'compute-v{V}-{repeat}';folder.mkdir(exist_ok=True)
            for rev in (0,1):shutil.copy2(OUT/f'calibration-{rev}.json',folder)
            if not (folder/'profile.csv').exists():
                # The utilization meter can still contain the preceding test's
                # final dispatch. Wait for a settled reading before attributing it.
                for attempt in range(15):
                    util=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True)
                    if float(util)<=10:break
                    time.sleep(1)
                else:raise RuntimeError('GPU remains busy; defer without stopping unrelated work')
                v.run(folder,'LightFieldEPINominalRowMaskProfile',dict(LF_NOMINAL_TILES='1',LF_NOMINAL_STREAMED='1',
                    LF_NOMINAL_GUIDES=str(guidesPath),LF_NOMINAL_PROFILE_V=str(V)))
            rows=list(csv.DictReader((folder/'profile.csv').open()))
            for t in (0,4,8):
                values=[float(x['ms']) for x in rows if int(x['tile'])==t]
                assert len(values)==24
                results.setdefault(f'wide{V}/mask{t}',[]).append(float(np.median(values)))
            for line in (folder/'native-id-parity.txt').read_text().splitlines():
                tile,differences,count=map(int,line.split());assert differences==0 and count==8*11059200
            print('COMPUTE',V,repeat,{t:results[f'wide{V}/mask{t}'][-1] for t in (0,4,8)},flush=True)
    b.write(OUT/'compute-profile.json',dict(complete=True,processMedians=results,
        protocol='11,059,200 unique targets; saved Cornell nominal shears tiled over panel; no scene rendering; native outputs checked bitwise;3 processes/band;2s warmup;12 rotated forward/reverse blocks,2 dispatches/interval;median of24 intervals/process.',
        guideSHA256=b.sha(guidesPath),testBinarySHA256=b.sha(OUT/'runtime/FalcorTest.exe')))

def launch(label,c):
    if not (OUT/label/'completion.json').exists():
        for attempt in range(15):
            util=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True)
            if float(util)<=10:break
            time.sleep(1)
        else:raise RuntimeError('GPU remains busy; defer without stopping unrelated work')
    print('RENDER',label,flush=True)
    return b.launch(label,c)

def compute_report():
    validation=b.read(OUT/'validation.json');profile=b.read(OUT/'compute-profile.json')
    assert validation['complete'] and profile['complete']
    proc=profile['processMedians'];rows=[]
    for V in (4,16):
        baseline=float(np.median(proc[f'wide{V}/mask0']))
        for tile in (0,4,8):
            x=proc[f'wide{V}/mask{tile}'];mean=float(np.median(x))
            rows.append(dict(viewRadius=V,tile=tile,selectorMs=mean,processMedians=x,
                reductionPercent=100*(1-mean/baseline)))
    p=b.read(OUT/'protocol.json');cases=p['casesPerOrder'];freq=p['frequencyCasesPerOrder']
    result=dict(status='implementation-compute-validation-and-profile-complete',rendererRunsPerformed=False,
        nativeFrameTiming='Pending explicit renderer authorization after automatic approval rejection',
        validation=validation,computeProfile=profile,timings=rows,
        gpuSupportCasesPerVariant=2*cases,gpuFrequencyCasesPerVariant=2*freq,
        defaultEnabled=False,option='epiDirectNominalRowMaskTile: 0 (off), 4, 8')
    b.write(OUT/'compute-results.json',result)
    lines=['# EPIDirect nominal row-mask culling: implementation and compute validation','',
        '**Implemented and validated. Native rendering and frame timing have not run.** Automatic approval review rejected the prepared render launch as outside the latest implementation-only authorization; explicit approval is pending.','',
        '`epiDirectNominalRowMaskTile=4` or `8` enables the optional culler. Default `0` retains the existing path. Requires Point DiscreteNominal rank tiles and the existing full-sampling contract.','',
        '## Complete selector GPU timing','',
        'Saved Cornell nominal disparities replayed over 11,059,200 unique native targets. Both bands use row radius 20 (41 rows), residual radius 1 logical pixel (3 subpixels), six requested neighbours. This is compute-only selection: no scene/path tracing, shifts, merges or frame timing. Guide disparities are tiled from 4,095 saved samples, not a new full-scene guide capture.','',
        '| View radius | Mask tile (subpixels) | Selector ms | Process range ms | Reduction |',
        '|---:|---:|---:|---:|---:|']
    for x in rows:lines.append(f'| +/-{x["viewRadius"]} | {x["tile"]} | {x["selectorMs"]:.6f} | {min(x["processMedians"]):.6f}..{max(x["processMedians"]):.6f} | {x["reductionPercent"]:.2f}% |')
    lines+=['','Median of three independent process medians. Each process warms all variants for two seconds and collects 12 rotated forward/reverse blocks, two dispatches per timestamp interval, 24 intervals per variant. Includes exact cut construction, mask reads/transposition, rank counts, Floyd sampling, decoding, final sorting and output writes; excludes one-time map/table construction. All native output IDs agree bitwise in every process.','',
        '## Correctness','',
        f'- {2*cases:,} literal full-row GPU support cases per variant; all three variants pass counts, membership, fill, self-exclusion and uniqueness. Both view orders are tested.',
        f'- {2*freq:,} frequency fixture selections per variant; masked IDs match unculled IDs exactly. Existing independent-CPU-validated numerical fixture IDs also remain identical.',
        '- Every one of 11,059,200 native targets checked against the map and actual nominal ray in both orders; both mask tables cover every authoritative address (44,236,800 map/mask checks).',
        '- Exact selected-ID and population parity against the unculled stream; zero lost nonempty row/view groups.',
        '- Boundaries include first/last panel rows/columns, 32-row block transitions, 33-view bands, reversed cameras, zero/narrow/wide residuals, noninteger guide coordinates, positive/negative/zero/extreme/nonfinite disparities and requested capacities 0/1/3/6/8.',
        '- Release build and option guards pass. Default remains off. No transport shader was edited.',
        '', '## Group culling on actual saved Cornell guides','',
        'Production reverse-view order, 4,095 guides per band. Counts below are one count traversal, before self-exclusion and the downstream geometry gate.',
        '', '| View radius | Tile | Groups before culling | Surviving groups | Nonempty groups |',
        '|---:|---:|---:|---:|---:|']
    for V in (4,16):
        for tile in (4,8):
            z=validation['masks'][str(tile)][1]['groups'][f'wide{V}']
            lines.append(f'| +/-{V} | {tile} | {z["meanGroups"]:.6f} | {z["meanSurviving"]:.6f} | {z["meanNonempty"]:.6f} |')
    lines+=['','## Implementation','',
        'Masks come from the same GPU-authoritative map as the rank tables; 32 rows per word and 4 or 8 horizontal subpixel addresses per tile. Table sizes: 22,809,600 bytes / 11,404,800 bytes. They are built once with the nominal tables, not per frame or target.',
        'Each block is transposed into 32 row-major view bitsets plus a word for the possible 33rd view. This preserves the original rank/address bijection and RNG stream. Only one block is retained, with no survivor-span capacity or truncation. Count and decode walks retain the existing exact cuts and normal/depth gating remains downstream.',
        'Broad column intervals and short row blocks bypass mask reads when tile count is at least allowed-row count. This does not guarantee a speedup for every configuration; short/broad bands were correctness-tested but not performance-tested.',
        '', '## Limits and pending work','',
        '- These are selector compute timings, not full-frame gains. Native image bitwise parity and the prepared frame/stage timings remain pending renderer approval.',
        '- No new image error measurements, PT reference renders or matched-SPP PT runs were performed. The population/distribution is unchanged; a quality improvement is not expected.',
        '- No register/spill or cache-traffic hardware counters were collected. Source array sizes are not compiler register measurements.',
        '- A transient utilization reading after a completed test paused the controller; no unrelated process was stopped. Waiting for the meter to settle allowed remaining repetitions to complete. Original failure log retained.',
        '', '## Evidence','',f'- Run: `{OUT}`',f'- Prior image/control source (not rendered in this stage): `{GATED}`',
        '- `validation.json`, `validate*/` GPU fixtures/outputs/logs, `compute-profile.json`, `compute-v*/profile.csv` and native-ID parity checks.',
        '- `compute-results.json`, final source/runtime manifests, frozen runtime, controller and implementation document.',
        '- Prepared native render stage: same diffuse Cornell SSA 1-tree six-neighbour controls, masks 0/4/8, both 41-row bands, eight image seeds for optimized variants and three profiler-OFF timing processes per arm.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copy2(OUT/'REPORT.md',OUT/'COMPUTE_REPORT.md')
    original=b.read(OUT/'manifest.json')
    for x in original['source']:
        if Path(x['path']).name!='LFEPINominalTests.cpp':assert b.sha(x['path'])==x['sha256'],x['path']
    finalPaths=[Path(x['path']) for x in original['source']]+[Path(__file__),ROOT/'docs/light_field/EPIDIRECT_NOMINAL_ROW_CULLING.md']
    for path in finalPaths:
        dest=OUT/'sources-after'/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    b.write(OUT/'final-manifest.json',dict(source=[dict(path=str(x),sha256=b.sha(x)) for x in finalPaths],
        runtimeHashes=b.hashes(OUT/'runtime'),controllerSHA256=b.sha(__file__),reportSHA256=b.sha(OUT/'REPORT.md')))
    b.write(OUT/'compute-completion.json',dict(complete=True,scope='Compute validation/profiling only',rendererRunsPerformed=False))
    b.write(OUT/'status.json',dict(status='Compute complete; native image/frame comparison awaiting explicit approval'))

def parity(arm,phase='quality'):
    name,_=arm.split('/');rows=b.read(OUT/arm/phase/'samples.json')
    originals=b.read(GATED/name/'nominal-tiles/quality/samples.json')
    result=[]
    for row in rows:
        saved=next(x for x in originals if x['seed']==row['seed'])
        a=b.rgb(OUT/arm/phase/row['image']);z=b.rgb(GATED/name/'nominal-tiles/quality'/saved['image'])
        assert np.array_equal(a.view('u4'),z.view('u4')),(arm,phase,row['seed'],'Image changed')
        if phase=='diagnostic':
            orig=b.read(GATED/name/'nominal-tiles/diagnostic/samples.json')[0]
            assert b.sha(row['neighbors']['path'])==b.sha(orig['neighbors']['path']),(arm,'IDs changed')
        result.append(dict(seed=row['seed'],imageBitwise=True))
    return result

def render():
    assert b.read(OUT/'validation.json')['complete']
    assert b.hashes(OUT/'runtime')==b.read(OUT/'final-manifest.json')['runtimeHashes'], 'Frozen runtime changed'
    manifest=b.read(OUT/'manifest.json')
    for name,key in (('cornell_box.pyscene','sceneSHA256'),('calibration.json','calibrationSHA256'),('worker.py','workerSHA256')):
        assert b.sha(OUT/name)==manifest[key],name
    from datetime import datetime, timezone
    b.write(OUT/'render-authorization.json',dict(authorized=True,userInstruction='Do it',
        scope='Prepared native image-parity and frame-timing comparison: masks 0/4/8, both 41-row bands; no PT renders',
        resumedUTC=datetime.now(timezone.utc).isoformat(),controllerSHA256=b.sha(__file__)))
    b.write(OUT/'status.json',dict(status='Authorized native parity and timing comparison running'))
    b.write(OUT/'render-configs.json',{arm:config(arm,'quality') for arm in ARMS})
    shutil.copy2(__file__,OUT/'render-controller.py')
    for arm in ARMS:
        launch(arm+'/quality',config(arm,'quality'));parity(arm)
        if not arm.endswith('mask0'):
            launch(arm+'/diagnostic',config(arm,'quality',True));parity(arm,'diagnostic')
    for repeat in range(3):
        for arm in (ARMS if repeat%2==0 else ARMS[::-1]):launch(arm+f'/timing-{repeat}',config(arm,'timing'))
    for arm in ARMS:launch(arm+'/profile',config(arm,'profile'))
    analyze()

def analyze():
    results={};saved=b.read(GATED/'results.json')['arms']
    for arm in ARMS:
        name,_=arm.split('/');medians=[float(np.median(b.read(OUT/arm/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)]
        frame=float(np.median(medians));original=saved[name+'/nominal-tiles'];errors={}
        for metric,x in original['errors'].items():
            errors[metric]={k:x[k] for k in ('mean','std','bootstrap95')}
            errors[metric].update(timeErrorMs=frame*x['mean']**2,
                timeMeanSquaredErrorMs=frame*float(np.mean([p[metric]**2 for p in original['perSeed']])))
        results[arm]=dict(frameMs=frame,processMedians=medians,roundProfile=band.stages(arm),
            imageParity=parity(arm),diagnosticParity=parity(arm,'diagnostic') if not arm.endswith('mask0') else [],
            errorProvenance=str(GATED/'results.json'),errors=errors,reference=original['reference'])
    for arm,x in results.items():
        base=results[arm.split('/')[0]+'/mask0']
        x['frameReductionPercent']=100*(1-x['frameMs']/base['frameMs'])
        x['selectionReductionPercent']=100*(1-x['roundProfile']['3']['LF neighbor selection']/base['roundProfile']['3']['LF neighbor selection'])
    b.write(OUT/'results.json',dict(complete=True,arms=results,validation=b.read(OUT/'validation.json'),
        computeProfile=b.read(OUT/'compute-profile.json'),newPTRenders=False))
    lines=['# Nominal EPIDirect row-mask culling','',
        'Optional `epiDirectNominalRowMaskTile=4/8` implemented; zero remains the default. Exact cuts, populations, rank order, RNG, gates and transport unchanged.','',
        f'Four-address masks perform best in both tested bands: frame time falls by {results["wide4/mask4"]["frameReductionPercent"]:.2f}% at +/-4 views and {results["wide16/mask4"]["frameReductionPercent"]:.2f}% at +/-16 views. Angular selection falls by {results["wide4/mask4"]["selectionReductionPercent"]:.2f}% and {results["wide16/mask4"]["selectionReductionPercent"]:.2f}%, respectively. All eight optimized image seeds per arm match the controls bitwise; there is no image-error change.', '',
        'Diffuse Cornell native 1440x2560; DiscreteNominal Point; 18.409167 mm/view; one tree; S6 S6 A6; R10 spatial; both normal/depth gates; Hybrid six bounces; primary emission separate, DI reused; LuminanceRGB with conditional physical-channel shading; temporal/repurposing/RTXDI off.','',
        '| Band | Mask tile | Frame ms | Process range ms | Final A selection ms | Final A shifts ms |',
        '|---|---:|---:|---:|---:|---:|']
    for arm,x in results.items():
        name,t=arm.split('/');p=x['roundProfile']['3']
        lines.append(f'| +/-{name[4:]} views, 41 rows, +/-1 pixel | {t[4:]} | {x["frameMs"]:.6f} | {min(x["processMedians"]):.6f}..{max(x["processMedians"]):.6f} | {p["LF neighbor selection"]:.6f} | {p["LF path shifts"]:.6f} |')
    lines+=['','Frames: three independently warmed processes, profiler OFF, 2-second precondition, 24 warmup and 16 fenced frames. Stage timings: separate profiler-ON captures; not additive to OFF frame times. Full selector includes cut construction, mask reads/transposition, exact rank counts, Floyd selection, decoding, sorting and writes. The earlier standalone saved-guide microbenchmark is retained in COMPUTE_REPORT.md and compute-profile.json.','',
        'GPU full-row support and exact selected-ID comparisons passed for both view orders. Every native map address was checked against its mask and nominal ray. Frequency fixtures match the unculled exact RNG IDs. All eight image seeds for each culling arm match the saved control bitwise; first-seed fresh unculled controls and sampled three-round neighbour IDs also match. Error metrics therefore remain exactly those of the existing matching nominal PT reference. No PT renders.','',
        'Table sizes: T4 22,809,600 bytes; T8 11,404,800 bytes. Built once with nominal tables from the GPU-authoritative map. One 32-row block is transposed at a time into 32 low-view words plus the 33rd-view row mask, retaining row-major rank order; no survivor-span cap. Broad horizontal intervals and short row blocks bypass mask reads when covered tile count >= permitted rows.','',
        'Register/spill and cache hardware counters were not collected; source arrays are not measurements of register allocation.','',
        f'Control: `{GATED}`',f'Run: `{OUT}`','Protocol, settings, source/binary hashes, raw timing samples, GPU fixtures, IDs and parity images are retained in this run.','',
        '## Errors and time-error','',
        'Errors are unchanged because the eight images for each optimized arm match the saved control bitwise. Means, seed standard deviations and bootstrap intervals are retained from that matching-reference control; timing products below use the new frame measurements. These compare the same nominal camera model, band, gate and lighting policy. No matched PT run.','',
        '| Band / mask | RMSE | relRMSE | MAPE | t x RMSE^2 | t x relRMSE^2 | t x MAPE^2 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,x in results.items():
        e=x['errors'];lines.append('| '+arm+' | '+' | '.join(f'{e[k]["mean"]:.9f}' for k in ('RMSE','relRMSE','MAPE'))+' | '+
            ' | '.join(f'{e[k]["timeErrorMs"]:.9f}' for k in ('RMSE','relRMSE','MAPE'))+' |')
    lines+=['','Physical-subpixel RGB metrics, no luminance conversion. epsilon=.01*mean(reference); RMSE=sqrt(mean(e^2)); relRMSE=sqrt(mean((e/(reference+epsilon))^2)); MAPE=mean(abs(e)/(reference+epsilon)). Time-error: milliseconds x (mean per-seed error)^2. The distinct milliseconds x mean(per-seed error^2) is also saved in results.json.','',
        'Earlier native render launch was blocked by automatic approval review; the user subsequently explicitly authorized this comparison. The earlier compute-only report records that stage, not the final campaign status.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    b.write(OUT/'completion.json',dict(complete=True,reportSHA256=b.sha(OUT/'REPORT.md')))
    b.write(OUT/'status.json',dict(status='Complete: native image/ID parity and frame/stage timing passed'))
    b.write(OUT/'render-manifest.json',dict(runtimeHashes=b.hashes(OUT/'runtime'),controllerSHA256=b.sha(__file__),
        workerSHA256=b.sha(OUT/'worker.py'),resultsSHA256=b.sha(OUT/'results.json'),reportSHA256=b.sha(OUT/'REPORT.md')))
    shutil.copy2(__file__,OUT/'render-controller.py')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','tests','summarize_validation','compute_profile','compute_report','render','analyze']);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();OUT=args.out;assert OUT.drive.upper()=='D:' and OUT.exists()
    b.OUT=OUT;band.OUT=OUT;b.subset=band.effective_subset;(OUT/'scratch').mkdir(exist_ok=True)
    os.environ.update(TEMP=str(OUT/'scratch'),TMP=str(OUT/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    try:globals()[args.stage]()
    except Exception:b.write(OUT/'failure.json',dict(stage=args.stage,traceback=traceback.format_exc()));raise

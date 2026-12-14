"""Authorized +/-4-view Continuous/DiscreteNominal SSA comparison. No PT renders."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, csv, json, os, shutil, subprocess, traceback
import numpy as np
import benchmark_cornell_ssa_nominal_csr as prior
import validate_epi_wide_band as validation

b=prior.b; band=prior.band; oracle=band.oracle; ROOT=prior.ROOT
NOM=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-nominal-csr/20261112T014951474342Z')
CONT=prior.CONTINUOUS
TILES=Path('D:/Falcor9-Benchmarks/epi-direct-nominal-rank-tiles/20261112T032014229687Z')
VALID=Path('D:/Falcor9-Benchmarks/epi-direct-wide-band-validation/20261112T040041617731Z')
AUDIT=Path('D:/Falcor9-Benchmarks/cornell-nominal-ssa-slowdown-audit/20261112T021031991239Z')
VIEW16=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-wide-continuous-vs-rank-tiles/20261112T041633680019Z')
ARMS=('continuous','nominal-tiles');METRICS=prior.METRICS;SEEDS=prior.SEEDS;OUT=None

def config(arm,phase,diagnostic=False):
    c=b.read(NOM/'ssa/quality/settings.json')
    c.update(scene=str(OUT/'cornell_box.pyscene'),phase=phase,
        seeds=SEEDS if diagnostic else SEEDS+[SEEDS[0]] if phase=='quality' else [])
    lf=c['options']['lightFieldOptions'];nominal=arm=='nominal-tiles'
    lf.update(calibrationProfile=str(OUT/'calibration.json'),interlacedViewMode='DiscreteNominal' if nominal else 'Continuous',
        epiDirectNominal=nominal,epiDirectNominalRankTiles=nominal,epiDirectCellEnumeration=not nominal,
        epiDirectViewRadius=4.,epiRowRadius=20,epiDirectResidualRadius=1.,
        neighborDiagnosticSamples=4096 if diagnostic else 0,measureReuseSuccess=diagnostic,
        profileReuseStages=phase=='profile')
    assert c['options']['samplesPerPixel']==1 and lf['rounds']==3 and lf['epiDirectSpatialRounds']==2
    assert lf['spatialNeighbors']==lf['epiNeighbors']==6 and not lf['epiGeometryGate']
    return c

def prepare():
    if (OUT/'prepared.json').exists():return
    b.idle();assert shutil.disk_usage(OUT).free>12*2**30
    assert b.read(VALID/'completion.json')['status']=='complete-compute-validation'
    b.status('Freezing validated runtime and checking matching references')
    shutil.copytree(VALID/'runtime',OUT/'runtime',ignore=b.IGNORE)
    material='shaders/Rendering/Materials/StandardMaterialInstance.slang'
    shutil.copy2(NOM/'runtime'/material,OUT/'runtime'/material)
    for name in ('cornell_box.pyscene','calibration.json'):shutil.copy2(NOM/name,OUT/name)
    # The worker captures actual primary guides and removes only its own unused
    # reservoir/geometry scratch immediately after exporting each sample.
    shutil.copy2(AUDIT/'worker.py',OUT/'worker.py')
    shutil.copytree(VALID/'sources-after',OUT/'validated-sources',ignore=b.IGNORE)
    for p in (Path(__file__),Path(prior.__file__),Path(band.__file__),Path(b.__file__),Path(oracle.__file__),Path(validation.__file__)):
        shutil.copy2(p,OUT/p.name)
    oldhash=b.hashes(TILES/'runtime');newhash=b.hashes(OUT/'runtime')
    assert newhash==b.read(VIEW16/'manifest.json')['runtimeHashes'],'Runtime differs from +/-16 experiment'
    for arm in ARMS:
        new=config(arm,'quality');old=b.read(VIEW16/arm/'quality/settings.json')
        for c in (new,old):
            c['scene']='<same scene>';c['options']['lightFieldOptions']['calibrationProfile']='<same calibration>'
        old['options']['lightFieldOptions']['epiDirectViewRadius']=4.
        assert new==old,(arm,'Unexpected setting change beyond view radius')
    changed=[p for p,h in newhash.items() if p.endswith(('.slang','.slangh')) and h!=oldhash.get(p)]
    allowed=('LFEPINominal.slang','LFEPINominalTests.cs.slang','LFEPIDirectTests.cs.slang')
    assert all(Path(p).name in allowed for p in changed),changed
    assert b.sha(OUT/'cornell_box.pyscene')==b.sha(CONT/'cornell_box.pyscene')
    assert b.sha(OUT/'calibration.json')==b.sha(CONT/'calibration.json')
    refs={}
    for arm,src in (('continuous',CONT),('nominal-tiles',NOM)):
        meta=b.read(src/'reference.json');assert b.sha(meta['path'])==meta['sha256']
        refs[arm]=dict(meta,provenance=str(src/'reference.json'))
    b.write(OUT/'references.json',refs)
    b.write(OUT/'reference-validation.json',dict(passed=True,newPTRenders=False,
        sceneAndCalibrationMatchBothPriorCampaigns=True,changedShaderFiles=changed,
        unchangedTransportShadersAgainst=str(TILES/'runtime'),
        priorBitwiseReplayEvidence=[str(TILES/'results.json'),str(NOM/'results.json')],
        note='Shader changes are confined to nominal selector/compute tests. Host changes extend selector limits. Existing per-mode references retained and hash-verified.'))
    b.write(OUT/'protocol.json',dict(scope=__doc__,scene='Fully diffuse Cornell; PBRTDiffuse surfaces, emission-only Standard light',
        dimensions=[1440,2560],viewSpacingMeters=.018409167,filter='Point',trees=1,schedule='S6 S6 A6',bounces=6,
        shift='Hybrid',temporal=False,repurposing=False,lighting='Primary emission separate, reflected DI reused, RTXDI off',
        target='Common LuminanceRGB reuse with conditional final physical-channel shading',
        spatial='SameViewTableR10, existing normal/depth gate, no refill',angular='Uniform, ungated',
        band=dict(viewRadius=4,rowRadius=20,rowsIncludingTarget=41,residualPixels=1,residualSubpixels=3),
        userCorrection='Only angular radius changed from +/-16 to +/-4 views; residual remains +/-3 subpixels',seeds=SEEDS,
        precedingComparison=str(VIEW16),sameRuntimeAndAllOtherSettingsVerified=True,
        timing='Three alternating independent processes/mode; profiler OFF; 2s precondition,24warmup,16 fenced frames. Median of process medians. Separate profiler-ON round captures.',
        quality='Eight independent matching seed numbers/mode, plus deterministic first-seed repeat. No accumulation. Each mode has its own PT reference.',
        diagnostics='Eight separately instrumented seeds/mode; 4095 sampled targets each. Image instrumentation parity, fill, uniqueness, self exclusion, full-row support and RNG replay; selected distributions.',
        uncertainty='20000 paired-seed bootstrap resamples; intervals exclude reference and timing uncertainty',
        metrics='Physical subpixel R/G/B directly: epsilon=.01*mean(reference); RMSE=sqrt(mean(e^2)), relRMSE=sqrt(mean((e/(reference+epsilon))^2)), MAPE=mean(abs(e)/(reference+epsilon)).',
        timeError='ms*(mean per-seed error)^2; ms*mean(per-seed error^2) stored separately',
        limitation='Camera model and angular selector both change; not an isolated same-ray selector comparison or an equal-time PT benchmark.'))
    b.write(OUT/'manifest.json',dict(camera=b.read(NOM/'manifest.json')['camera'],runtimeHashes=newhash,
        validatedSource=str(VALID),sourceHashes=b.hashes(OUT/'validated-sources'),
        materialOverrideSource=str(NOM/'runtime'/material),workerSHA256=b.sha(OUT/'worker.py'),
        sceneSHA256=b.sha(OUT/'cornell_box.pyscene'),calibrationSHA256=b.sha(OUT/'calibration.json'),
        controllerSHA256=b.sha(__file__),initialFreeBytes=shutil.disk_usage(OUT).free,createdUTC=datetime.now(timezone.utc).isoformat()))
    b.write(OUT/'configs.json',{a:config(a,'quality') for a in ARMS})
    b.write(OUT/'prepared.json',dict(complete=True))

def launch(label,c):
    if not (OUT/label/'completion.json').exists():
        b.idle();util=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip()
        b.write(OUT/(label+'-gpu-before.json'),dict(raw=util))
        assert float(util.split(',')[0])<=10,'Unrelated GPU work active; defer without stopping it'
    return b.launch(label,c)

def diagnostics(arm):
    folder=OUT/arm/'diagnostic';samples=b.read(folder/'samples.json');quality=b.read(OUT/arm/'quality/samples.json')
    assert [r['seed'] for r in samples]==SEEDS
    display=oracle.Display(b.read(OUT/'calibration.json')['optics'])
    views=np.fromfile(VALID/'order1.views.u32','<u4').view('u1')[:11059200]
    populations={};ids_all=[];counts_all=[];dv_all=[];res_all=[];dy_all=[];dx_all=[];sameview=[];samechannel=[]
    distinct_rows=[];distinct_views=[];perSeed=[]
    for row,q in zip(samples,quality):
        b.status('Auditing selected neighbours',arm=arm,seed=row['seed'])
        m=row['neighbors'];assert m['rounds']==3 and m['slots']==6 and m['sampleCount']==4095
        ids=np.fromfile(m['path'],'<u4').reshape(3,m['sampleCount'],6)
        guide=np.fromfile(m['path']+'.epi-guide.f32','<f4').reshape(-1,4)
        targets=np.arange(len(guide),dtype='u4')*m['sampleStride'];counts=[]
        assert np.array_equal(b.rgb(folder/row['image']).view('u4'),b.rgb(OUT/arm/'quality'/q['image']).view('u4')),'Diagnostics altered image'
        seed=(int(row['seed'])+2*0x9e3779b9)&0xffffffff
        for target,g,selected in zip(targets,guide,ids[2]):
            valid=selected[selected!=0xffffffff];key=(int(target),g.tobytes())
            case=np.zeros((),validation.base.DT);case['guide']=g;case['key']=(target,seed,2,6);case['band']=(4,20,1,0)
            if key not in populations:
                populations[key]=validation.gpu_pool(case,views) if arm=='nominal-tiles' else display.pool(int(target),g,1.,4,20)
            pool=populations[key];counts.append(len(pool))
            expected=validation.base.select(pool,case['key']) if arm=='nominal-tiles' else [int(x) for x in oracle.select_oracle(pool,int(target),seed,2) if x!=0xffffffff]
            assert valid.tolist()==expected,(arm,int(target),row['seed'],'support/RNG mismatch')
            assert len(valid)==min(6,len(pool)) and len(set(map(int,valid)))==len(valid) and target not in valid
        valid=ids[2]!=0xffffffff;s=np.where(valid,ids[2],0);ns,ys,continuous,_,_=display.coordinates(s)
        camera=views[s].astype('i4');targetcamera=views[targets].astype('i4')
        v=(camera.astype('f4')-np.float32(32.5)) if arm=='nominal-tiles' else continuous
        dv=np.float32(v-guide[:,2,None]);dy=np.float32(ys-guide[:,1,None]);dx=np.float32(ns.astype('f4')-guide[:,0,None])
        residual=np.float32(dx-np.float32(np.float32(3)*guide[:,3,None]*dv))
        assert np.all(np.abs(dv[valid])<=4) and np.all(np.abs(dy[valid])<=20) and np.all(np.abs(residual[valid])<=3)
        dv_all.extend(dv[valid]);res_all.extend(residual[valid]);dy_all.extend(dy[valid]);dx_all.extend(dx[valid]/3)
        sameview.extend((camera==targetcamera[:,None])[valid]);samechannel.extend((s%3==targets[:,None]%3)[valid])
        for j,mask in enumerate(valid):
            distinct_rows.append(len(np.unique(ys[j,mask])));distinct_views.append(len(np.unique(camera[j,mask])))
        counts_all.append(counts);ids_all.append(ids)
        perSeed.append(dict(seed=row['seed'],meanFilledByRound=np.sum(ids!=0xffffffff,axis=2).mean(1).tolist(),
            meanPopulation=float(np.mean(counts)),underfilledAngularFraction=float(np.mean(np.asarray(counts)<6))))
        stats=row['statistics'];assert stats['conditionalPhysicalChannelShading'] and stats['reuseTargetFunction']=='LuminanceRGB'
        assert bool(stats['epiDirectNominal'])==(arm=='nominal-tiles') and not stats['epiGeometryGate']
        if arm=='nominal-tiles':assert stats['epiNominalStreamed']
    allids=np.stack(ids_all);counts=np.asarray(counts_all);dv=np.asarray(dv_all);res=np.asarray(res_all);dy=np.asarray(dy_all)
    oldids=np.load(VIEW16/arm/'diagnostic/distributions.npz')['selectedIDs']
    assert np.array_equal(allids[:,:2],oldids[:,:2]),'Spatial-prefix IDs changed from +/-16 control'
    overlaps={}
    for r,z in ((0,1),(0,2),(1,2)):
        common=[len((set(a)&set(c))-{0xffffffff}) for a,c in zip(allids[:,r].reshape(-1,6),allids[:,z].reshape(-1,6))]
        overlaps[f'{r+1}-{z+1}']=band.summary(common)
    result=dict(sampledTargetSeedPairs=int(counts.size),uniqueGuidePopulations=len(populations),
        meanFilledByRound=np.sum(allids!=0xffffffff,axis=3).mean((0,2)).tolist(),
        eligiblePopulation=band.summary(counts.ravel()),underfilledAngularFraction=float(np.mean(counts<6)),
        absViewOffset=band.summary(abs(dv)),absResidualSubpixels=band.summary(abs(res)),
        absRowOffset=band.summary(abs(dy)),absHorizontalOffsetPixels=band.summary(abs(np.asarray(dx_all))),
        distinctRows=band.summary(distinct_rows),distinctNominalViews=band.summary(distinct_views),
        sameNominalViewFraction=float(np.mean(sameview)),samePhysicalChannelFraction=float(np.mean(samechannel)),
        rowOffsetHistogram={str(y):int(np.count_nonzero(dy==y)) for y in range(-20,21)},
        absViewOffsetHistogram=np.histogram(abs(dv),bins=np.arange(6))[0].tolist(),
        absResidualSubpixelsHistogram=np.histogram(abs(res),bins=np.linspace(0,3,13))[0].tolist(),
        overlapBetweenRounds=overlaps,perSeed=perSeed,supportFillUniquenessAndExactRNGPassed=True,diagnosticImagesBitwise=True,
        spatialPrefixIDsBitwiseVsView16=True)
    np.savez_compressed(folder/'distributions.npz',selectedIDs=allids,counts=counts,deltaView=dv,residualSubpixels=res,deltaRow=dy,
        deltaHorizontalPixels=np.asarray(dx_all))
    b.write(folder/'analysis.json',result);return result

def analyze():
    refs=b.read(OUT/'references.json');boot=np.random.default_rng(20261112).integers(0,8,(20000,8));arms={}
    for arm in ARMS:
        for phase in ('quality','diagnostic','profile','timing-0','timing-1','timing-2'):
            f=OUT/arm/phase;assert b.read(f/'completion.json')['complete'] and b.read(f/'process-result.json')['code']==0
        refmeta=refs[arm];assert b.sha(refmeta['path'])==refmeta['sha256'];ref=np.load(refmeta['path'])
        samples=b.read(OUT/arm/'quality/samples.json');assert [x['seed'] for x in samples[:8]]==SEEDS and len(samples)==9
        assert np.array_equal(b.rgb(OUT/arm/'quality'/samples[0]['image']).view('u4'),b.rgb(OUT/arm/'quality'/samples[-1]['image']).view('u4'))
        per=[]
        for row in samples[:8]:
            p=OUT/arm/'quality'/row['image'];im=b.rgb(p).astype('f8')
            per.append(dict(seed=row['seed'],**prior.score(im,ref),image=str(p),sha256=b.sha(p),channelMSE=np.mean((im-ref)**2,axis=(0,1)).tolist()))
        times=[float(np.median(b.read(OUT/arm/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)];ms=float(np.median(times));err={}
        for k in METRICS:
            x=np.array([r[k] for r in per]);mean=float(x.mean())
            err[k]=dict(mean=mean,std=float(x.std(ddof=1)),bootstrap95=np.quantile(x[boot].mean(1),[.025,.975]).tolist(),
                timeErrorMs=ms*mean**2,timeMeanSquaredErrorMs=ms*float(np.mean(x*x)))
        diag=diagnostics(arm)
        arms[arm]=dict(frameMs=ms,processMedians=times,errors=err,perSeed=per,diagnostics=diag,roundProfile=band.stages(arm),
            reference=refmeta,referenceNoiseFractions={k:refmeta['noise'][k]/err[k]['mean'] for k in METRICS},repeatBitwise=True)
        b.write(OUT/'partial-results.json',arms)
    compare={}
    for k in METRICS:
        a=np.array([s[k] for s in arms['nominal-tiles']['perSeed']]);z=np.array([s[k] for s in arms['continuous']['perSeed']])
        compare[k]=dict(nominalChangePercent=100*(a.mean()/z.mean()-1),pairedBootstrap95=np.quantile(100*(a[boot].mean(1)/z[boot].mean(1)-1),[.025,.975]).tolist())
    result=dict(protocol=b.read(OUT/'protocol.json'),arms=arms,nominalVsContinuous=compare,
        cameraModelCaveat='Different rays/references. Change cannot be assigned solely to selector lookup.',newPTRenders=False)
    previous=b.read(VIEW16/'results.json');delta={}
    for arm,r in arms.items():
        old=previous['arms'][arm]
        assert r['reference']['sha256']==old['reference']['sha256']
        changes={}
        for k in METRICS:
            a=np.array([x[k] for x in r['perSeed']]);z=np.array([x[k] for x in old['perSeed']])
            changes[k]=dict(changePercent=100*(a.mean()/z.mean()-1),
                pairedBootstrap95=np.quantile(100*(a[boot].mean(1)/z[boot].mean(1)-1),[.025,.975]).tolist(),
                timeErrorChangePercent=100*(r['errors'][k]['timeErrorMs']/old['errors'][k]['timeErrorMs']-1))
        delta[arm]=dict(frameChangePercent=100*(r['frameMs']/old['frameMs']-1),
            angularSelectionChangePercent=100*(r['roundProfile']['3']['LF neighbor selection']/old['roundProfile']['3']['LF neighbor selection']-1),
            errors=changes,priorFrameMs=old['frameMs'],priorAngularFill=old['diagnostics']['meanFilledByRound'][2])
    result['versusView16']=dict(source=str(VIEW16/'results.json'),sha256=b.sha(VIEW16/'results.json'),arms=delta)
    b.write(OUT/'results.json',result)
    with (OUT/'table.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','frameMs',*METRICS,'AselectionMs','Afill','msTimesMeanRMSESquared','msTimesMeanRelRMSESquared'])
        for arm,r in arms.items():w.writerow([arm,r['frameMs'],*[r['errors'][k]['mean'] for k in METRICS],r['roundProfile']['3']['LF neighbor selection'],r['diagnostics']['meanFilledByRound'][2],r['errors']['RMSE']['timeErrorMs'],r['errors']['relRMSE']['timeErrorMs']])
    report(result)
    assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes'],'Frozen runtime changed'
    shutil.copy2(__file__,OUT/'controller-final.py')
    b.write(OUT/'completion.json',dict(complete=True,completedUTC=datetime.now(timezone.utc).isoformat(),resultsSHA256=b.sha(OUT/'results.json'),reportSHA256=b.sha(OUT/'REPORT.md'),newPTRenders=False))
    b.status('Completed eight-seed +/-4-view SSA comparison')

def report(result):
    a=result['arms'];lines=['# Diffuse Cornell: +/-4-view Continuous EPIDirect versus nominal rank tiles','',
        'Native 1440 x 2560; Point; 18.409167 mm per view; one initial tree; S6 -> S6 -> A6; six bounces; Hybrid shifts. Common luminance/RGB target and conditional physical-channel shading. Primary emission separated, reflected DI reused. RTXDI, temporal reuse and repurposing off.','',
        '**A band: +/-4 views, +/-20 rows (41 rows including target), +/-3 physical subpixels horizontal EPI residual (= +/-1 logical pixel).** S remains gated SameViewTableR10; A is uniform and ungated.','',
        'Eight independent matching seed numbers, each scored against its own camera-mode reference. Fixed sample counts; no matched-SPP PT or new reference render. Camera rays change between arms, so this does not isolate lookup arithmetic alone.','',
        '| Method | Frame ms | RMSE | relRMSE | MAPE | A selection ms | A fill / 6 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,r in a.items():lines.append(f'| {name} | {r["frameMs"]:.6f} | '+' | '.join(f'{r["errors"][k]["mean"]:.9f}' for k in METRICS)+f' | {r["roundProfile"]["3"]["LF neighbor selection"]:.6f} | {r["diagnostics"]["meanFilledByRound"][2]:.6f} |')
    lines+=['','Frame time is the median of three independent process medians, each with two-second preconditioning, 24 warmup frames and 16 fenced frames, profiler OFF. Processes alternate between arms. A selection and per-round times come from separate profiler-ON captures; do not add them to or subtract them from profiler-OFF frame time.','',
        '| Mode / metric | Seed mean | Seed SD | Bootstrap 95% interval | ms x (mean error)^2 | ms x mean(error^2) |','|---|---:|---:|---|---:|---:|']
    for name,r in a.items():
        for k,e in r['errors'].items():lines.append(f'| {name} / {k} | {e["mean"]:.9f} | {e["std"]:.9f} | {e["bootstrap95"]} | {e["timeErrorMs"]:.9f} | {e["timeMeanSquaredErrorMs"]:.9f} |')
    lines+=['','Physical R/G/B values are scored directly, not luminance. e=I-reference; epsilon=.01*mean(reference); RMSE=sqrt(mean(e^2)); relRMSE=sqrt(mean((e/(reference+epsilon))^2)); MAPE=mean(abs(e)/(reference+epsilon)). Bootstrap: 20,000 paired-seed resamples, excluding timing/reference uncertainty. No covariance correction is applied to errors.','',
        '| Metric | Nominal change relative to Continuous | Paired bootstrap 95% |','|---|---:|---|']
    for k,r in result['nominalVsContinuous'].items():lines.append(f'| {k} | {r["nominalChangePercent"]:+.3f}% | {r["pairedBootstrap95"]} |')
    lines+=['','## Neighbour distributions','',
        '| Mode | Eligible population mean | S1 fill | S2 fill | A fill | Mean abs view delta | Mean abs residual (subpixels) | Mean abs row delta | Same nominal view |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in a.items():
        d=r['diagnostics'];lines.append(f'| {name} | {d["eligiblePopulation"]["mean"]:.4f} | '+' | '.join(f'{v:.4f}' for v in d['meanFilledByRound'])+f' | {d["absViewOffset"]["mean"]:.4f} | {d["absResidualSubpixels"]["mean"]:.4f} | {d["absRowOffset"]["mean"]:.4f} | {100*d["sameNominalViewFraction"]:.3f}% |')
    lines+=['','Each arm: 4,095 sampled physical targets x eight seeds. Complete full-row support, selected-ID RNG replay, fill/uniqueness/self-exclusion checks pass. Instrumented images match ordinary quality captures bitwise, and the repeated first quality seed matches bitwise. JSON/NPZ retain signed distributions, row/view/residual histograms, same-channel fraction, distinct rows/views and cross-round ID overlap.','',
        '| Mode | Round | Selection ms | Shift ms | Merge ms |','|---|---:|---:|---:|---:|']
    for name,r in a.items():
        for rnd,d in r['roundProfile'].items():lines.append(f'| {name} | {rnd} | {d["LF neighbor selection"]:.6f} | {d["LF path shifts"]:.6f} | {d["LF reservoir gather"]:.6f} |')
    lines+=['','## Change from the preceding +/-16-view experiment','',
        'Same runtime, scene, references, seeds, +/-20 rows and +/-3-subpixel residual; only view radius changed. The first two spatial rounds\' selected IDs match the +/-16 experiment bitwise for every sampled target and seed.','',
        '| Mode | Frame time change | A selection change | RMSE change | relRMSE change | MAPE change |','|---|---:|---:|---:|---:|---:|']
    for name,c in result['versusView16']['arms'].items():
        lines.append(f'| {name} | {c["frameChangePercent"]:+.3f}% | {c["angularSelectionChangePercent"]:+.3f}% | '+' | '.join(f'{c["errors"][k]["changePercent"]:+.3f}%' for k in METRICS)+' |')
    lines+=['','Per-metric paired bootstrap intervals and time-error changes against +/-16 are retained in results.json. Timing was measured in separate campaigns, so its process variation is not included in the error bootstrap.','']
    lines+=['','## References and limitations','']
    for name,r in a.items():lines.append(f'- {name}: {r["reference"]["spp"]} SPP, `{r["reference"]["path"]}`; estimated reference-noise / measured-error ratios: {r["referenceNoiseFractions"]}.')
    lines+=['','References remain at their recorded paths on C: and D:, hash-verified. Scene/calibration and transport shader identity were audited against prior matched-mode evidence. StandardMaterial retains the verified emission-only override. Persistent table construction is part of startup and excluded from steady-state frame time.','',
        'These results compare two camera/selector combinations at fixed one-tree SSA settings. They do not establish a win against equal-time PT. Narrow-band saved results are not substituted for either new arm.','',
        '## Evidence','',f'Run: `{OUT}`. See protocol.json, configs.json, references.json, reference-validation.json, manifest.json, results.json and table.csv. All worker completions, effective properties, camera/material audits, raw timing samples, images, selected IDs and guides are retained. New output is on D:.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

def run():
    prepare()
    for arm in ARMS:launch(arm+'/quality',config(arm,'quality'))
    for i in range(3):
        for arm in ARMS[i%2:]+ARMS[:i%2]:launch(f'{arm}/timing-{i}',config(arm,'timing'))
    for arm in ARMS:
        launch(arm+'/profile',config(arm,'profile'))
        launch(arm+'/diagnostic',config(arm,'quality',True))
    analyze()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--phase',choices=['run','prepare','analyze'],default='run');args=p.parse_args()
    OUT=args.out.resolve();assert OUT.drive.upper()=='D:' and OUT.exists();b.OUT=OUT;band.OUT=OUT;b.subset=band.effective_subset
    (OUT/'scratch').mkdir(exist_ok=True);os.environ.update(TEMP=str(OUT/'scratch'),TMP=str(OUT/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    try:globals()[args.phase]()
    except Exception:
        b.write(OUT/'failure.json',dict(traceback=traceback.format_exc(),utc=datetime.now(timezone.utc).isoformat()));raise

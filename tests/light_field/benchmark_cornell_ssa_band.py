"""Authorized nine-band SSA screen. New artifacts must use an allocated D: run."""
from __future__ import annotations
import argparse, copy, csv, json, math, os, shutil, sys, traceback
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'build/lf-baseline-python-deps'))
import numpy as np
import benchmark_lf_baseline_ablation as b
import analyze_ea_angular_sampler as oracle

PRIOR = ROOT.parent/'output/ssa-rgb-target-control'
SEEDS = [27182819 + 104729*i for i in range(4)]
ARMS = {
    'baseline': (4., 8., 1),
    'narrow-view': (2., 16., 1),
    'broad-view': (8., 4., 1),
    'same-row': (4., 24., 0),
    'more-rows': (4., 4.8, 2),
    'tight-residual': (4., 4., 1),
    'wide-residual': (4., 16., 1),
    'broad-view-more-rows': (8., 8., 2),
    'broad-view-more-rows-fixed-volume': (8., 2.4, 2),
}
KEYS = ('RMSE', 'relRMSE', 'MAPE')
OUT = None

def effective_subset(actual, expected, path=''):
    # Slang/C++ options are binary32; JSON requests such as 4.8 must be
    # checked after the same conversion, not by binary64 decimal equality.
    for k,v in expected.items():
        if k=='fixedSeed':continue
        if isinstance(v,dict):effective_subset(actual[k],v,path+k+'.')
        elif isinstance(v,float):assert np.float32(actual[k])==np.float32(v),(path+k,actual[k],v)
        else:assert actual[k]==v,(path+k,actual.get(k),v)

def config(arm, phase, diagnostic=False):
    c = b.read(PRIOR/'b6/rgb/quality/settings.json')
    c.update(scene=str(OUT/'cornell_box.pyscene'), phase=phase,
             seeds=[SEEDS[0]] if diagnostic else SEEDS+([SEEDS[0]] if arm=='baseline' else []) if phase=='quality' else [])
    lf = c['options']['lightFieldOptions']
    v, rx, ry = ARMS[arm]
    lf.update(calibrationProfile=str(OUT/'calibration.json'),
        epiDirectViewRadius=v, epiDirectResidualRadius=rx, epiRowRadius=ry,
        epiDirectRandomOrder=False, epiDirectCellEnumeration=True,
        epiDirectEnumeration=False, epiDirectIntervalRanks=False, epiDirectFinalNeighbors=0,
        epiDirectFinalSeedRound=-1, epiDirectSpatialRounds=2, epiNeighbors=6,
        epiGeometryGate=False, epiCompatibilityAlpha=0.,
        neighborDiagnosticSamples=4096 if diagnostic else 0,
        measureReuseSuccess=diagnostic, profileReuseStages=phase=='profile')
    return c

def prepare():
    if (OUT/'manifest.json').exists(): return
    b.idle()
    assert shutil.disk_usage(OUT).free > 15*2**30
    b.status('Freezing runtime and benchmark protocol')
    shutil.copytree(b.DEPLOY, OUT/'runtime', ignore=b.IGNORE)
    rel='shaders/Rendering/Materials/StandardMaterialInstance.slang'
    shutil.copy2(PRIOR/'runtime'/rel, OUT/'runtime'/rel)
    base = b.read(PRIOR/'b6/rgb/quality/settings.json')
    shutil.copy2(base['scene'], OUT/'cornell_box.pyscene')
    shutil.copy2(base['options']['lightFieldOptions']['calibrationProfile'], OUT/'calibration.json')
    worker=(PRIOR/'worker.py').read_text()
    worker=worker.replace("['.reservoirs.bin','.compat-target.f32','.compat-source.f32','.epi-guide.f32']", "['.reservoirs.bin']")
    assert "['.reservoirs.bin']" in worker
    (OUT/'worker.py').write_text(worker)
    for rel in ('Source/Modules/ReSTIRPathTracing','Source/RenderPasses/PathTracer'):
        shutil.copytree(ROOT/rel, OUT/'source'/rel, ignore=b.IGNORE)
    shutil.copy2(__file__, OUT/'controller.py')
    for name in ('benchmark_lf_baseline_ablation.py','analyze_ea_angular_sampler.py'):
        shutil.copy2(Path(__file__).parent/name, OUT/name)
    ref = b.read(PRIOR/'b6/reference.json')
    assert b.sha(ref['path']) == ref['sha256']
    ref['provenance'] = str(PRIOR/'b6/reference.json')
    b.write(OUT/'reference.json', ref)
    protocol = dict(scene='Fully diffuse Cornell, PBRTDiffuse surfaces and emission-only light',
        dimensions=[1440,2560], viewSpacing=0.018409167, viewMode='Continuous', filter='Point',
        trees=1, rounds='S6 S6 A6', bounces=6, shift='Hybrid', temporal=False, repurposing=False,
        target='LuminanceRGB throughout reuse, conditional physical-channel final shading',
        lighting='Primary emission separated, reflected DI reused; RTXDI off',
        spatial='SameViewTableR10 unchanged, normal/depth gate, no refill',
        angular='VerifiedCellEnumeration, uniform subset, no normal/depth gate',
        bands={k:dict(viewRadius=v,residualRadiusPixels=x,rowRadius=y,rows=2*y+1) for k,(v,x,y) in ARMS.items()},
        seeds=SEEDS, quality='Four independent paired seeds, no accumulation; extra baseline repeat',
        timing='Three rotated independent processes per band; 2s preconditioning, 24 warmup, 16 device-fenced frames, profiler OFF. Median of process medians.',
        profiles='Separate opt-in per-round selection/shift/merge GPU events; not headline frame timing.',
        diagnostics='Separate first-seed capture; 4096 requested sampled targets; sampled IDs, guides, geometry, full-frame shift success counters. CPU exhaustive physical-row support audit and modeled period counts.',
        errors='Full illumination physical R/G/B; epsilon=0.01*mean(reference); RMSE=sqrt(mean(error^2)), relRMSE=sqrt(mean((error/(reference+epsilon))^2)), MAPE=mean(abs(error)/(reference+epsilon)).',
        timeError='Milliseconds * (mean per-seed error)^2; also save milliseconds * mean(per-seed error^2) separately.',
        parity='No selected-ID parity with old A required. Same S-prefix across bands, support/uniqueness/fill, instrumentation parity and deterministic replay required.',
        uncertainty='Four-seed exploratory paired bootstrap; excludes timing/reference uncertainty. No fresh matched-PT campaign in this screen.')
    b.write(OUT/'protocol.json',protocol)
    b.write(OUT/'manifest.json',dict(camera=b.read(PRIOR/'manifest.json')['camera'],
        runtimeHashes=b.hashes(OUT/'runtime'), sourceHashes=b.hashes(OUT/'source'),
        workerSHA256=b.sha(OUT/'worker.py'), controllerSHA256=b.sha(__file__),
        sceneSHA256=b.sha(OUT/'cornell_box.pyscene'), calibrationSHA256=b.sha(OUT/'calibration.json'),
        sourceRuntime=str(b.DEPLOY), materialOverrideSource=str(PRIOR/'runtime/shaders/Rendering/Materials/StandardMaterialInstance.slang'),
        createdUTC=datetime.now(timezone.utc).isoformat(), initialFreeBytes=shutil.disk_usage(OUT).free))
    b.write(OUT/'configs.json',{a:config(a,'quality') for a in ARMS})

def validate_reference():
    if (OUT/'reference-validation.json').exists():
        assert b.read(OUT/'reference-validation.json')['passed']; return
    old=PRIOR/'b6/pt28/quality'
    c=b.read(old/'settings.json'); c.update(phase='quality',seeds=[SEEDS[0]],scene=str(OUT/'cornell_box.pyscene'))
    c['options']['lightFieldOptions']['calibrationProfile']=str(OUT/'calibration.json')
    f=b.launch('validation/pt28-replay',c)
    row=b.read(f/'samples.json')[0]; previous=b.read(old/'samples.json')[0]
    assert row['seed']==previous['seed']
    same=np.array_equal(b.rgb(f/row['image']).view('u4'),b.rgb(old/previous['image']).view('u4'))
    b.write(OUT/'reference-validation.json',dict(passed=same,pt28NativeReplayBitwise=same,
        reference=str(PRIOR/'b6/reference.json'), replaySource=str(old),
        sceneHashMatches=b.sha(OUT/'cornell_box.pyscene')==b.sha(b.read(old/'settings.json')['scene']),
        note='Same scene/calibration/camera/transport and bitwise native PT replay support reference reuse.'))
    assert same, 'Current PT differs from saved reference transport replay; stop before screen.'

def summary(values):
    v=np.asarray(values,dtype='f8')
    if not v.size:return dict(count=0)
    return dict(count=int(v.size),mean=float(v.mean()),min=float(v.min()),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(v.max()))

def period_count(guide, v, rx, ry, optics):
    # Float32 reconstruction of prepareTarget/Row/Band/periodBoundsPrepared.
    # Diagnostic model only, not a hardware instruction/visit counter.
    F=np.float32; g=F(guide)
    if not np.isfinite(g).all():return 0
    pitch=F(optics['lineCount']); sign=F(-1 if optics['reverseViews'] else 1); n=F(66)
    h=F(F(3)*g[3]); radius=F(F(3)*F(rx)); rp=F(radius/pitch)
    tt=F(F(h/pitch)-F(sign/n)); hv=F(h*g[2]); sg=F(.03125); eps=F(.000001907348633)
    views=F([max(-33.,float(F(g[2]-F(v)))),min(33.,float(F(g[2]+F(v))))])
    tv=F(tt*views); lo=tv.min(); hi=tv.max(); ma=np.abs(tv).max(); count=0
    for y in range(max(0,math.floor(float(F(g[1]+F(.5))))-ry),min(2559,math.floor(float(F(g[1]+F(.5))))+ry)+1):
        tilted=F(3*y*float(F(optics['tanTilt']))); rb=F(tilted-F(optics['offset']))
        rc=F(F(F(F(g[0]+rb)-hv)/pitch)-F(.5))
        first=np.floor(F(F(rb-sg)/pitch)); last=np.floor(F(F(F(F(4319)+rb)+sg)/pitch))
        low=F(F(rc-rp)+lo); high=F(F(rc+rp)+hi)
        guard=F(F(sg/pitch)+F(eps*F(F(F(abs(rc)+rp)+ma)+F(1))))
        low=max(F(low-guard),first); high=min(F(high+guard),last)
        if low<=high:count+=max(0,math.floor(float(high))-math.ceil(float(low))+1)
    return count

def diagnostics(arm, baseline_ids=None):
    f=OUT/arm/'diagnostic'; row=b.read(f/'samples.json')[0]; m=row['neighbors']
    assert m['rounds']==3 and m['slots']==6
    ids=np.fromfile(m['path'],'<u4').reshape(3,m['sampleCount'],6)
    targets=np.arange(m['sampleCount'],dtype='u4')*m['sampleStride']
    guides=np.fromfile(m['path']+'.epi-guide.f32','<f4').reshape(-1,4)
    optics=b.read(OUT/'calibration.json')['optics']; display=oracle.Display(optics)
    v,rx,ry=ARMS[arm]; counts=[]; visits=[]; deltas=[]; residuals=[]; rows=[]; samebins=[]
    for i,(target,g) in enumerate(zip(targets,guides)):
        pool=display.pool(int(target),g,float(np.float32(rx)),v,ry) if np.isfinite(g).all() else np.empty(0,'u4')
        selected=ids[2,i]; selected=selected[selected!=0xffffffff]
        assert len(selected)==len(np.unique(selected)) and target not in selected
        assert np.isin(selected,pool).all(), (arm,int(target),'out of band')
        assert len(selected)==min(6,len(pool)),(arm,int(target),'fill')
        counts.append(len(pool)); visits.append(period_count(g,v,rx,ry,optics))
        if selected.size:
            sx,sy,sv,sbin,_=display.coordinates(selected)
            dv=sv.astype('f8')-float(g[2]); res=(sx.astype('f8')-float(g[0]))/3-float(g[3])*dv
            deltas.extend(dv); residuals.extend(res); rows.extend(sy-float(g[1]))
            tb=display.coordinates(np.array([target]))[3][0]; samebins.extend((sbin==tb).tolist())
    quality=b.read(OUT/arm/'quality/samples.json')[0]
    assert np.array_equal(b.rgb(f/row['image']).view('u4'),b.rgb(OUT/arm/'quality'/quality['image']).view('u4')), 'Instrumentation changed image'
    if baseline_ids is not None:assert np.array_equal(ids[:2],baseline_ids[:2]),'S-prefix changed'
    overlaps={}
    for a,z in ((0,1),(1,2),(0,2)):
        common=[len(set(ids[a,i])&set(ids[z,i])-{0xffffffff}) for i in range(ids.shape[1])]
        overlaps[f'{a+1}-{z+1}']=summary(common)
    out=dict(sampledTargets=len(targets),eligible=summary(counts),modeledPeriodVisits=summary(visits),
        periodCountQualification='CPU float32 reconstruction, not measured GPU counters',
        meanFilledByRound=np.mean(np.sum(ids!=0xffffffff,axis=2),axis=1).tolist(),
        underfilledFinalFraction=float(np.mean(np.array(counts)<6)),
        absoluteViewOffset=summary(np.abs(deltas)),absoluteResidualPixels=summary(np.abs(residuals)),
        rowOffsetHistogram={str(y):int(np.sum(np.asarray(rows)==y)) for y in range(-ry,ry+1)},
        sameNominalBinFraction=float(np.mean(samebins)) if samebins else 0.,
        repeatedIDsBetweenRounds=overlaps,fullFrameStatistics=row['statistics'],
        supportUniquenessFillPassed=True,diagnosticImageBitwise=True,spatialPrefixBitwise=True)
    np.savez_compressed(f/'sampled-support.npz',targets=targets,guides=guides,selected=ids,
        eligible=np.asarray(counts),modeledPeriodVisits=np.asarray(visits),
        selectedDeltaView=np.asarray(deltas),selectedResidualPixels=np.asarray(residuals),selectedDeltaRow=np.asarray(rows))
    b.write(f/'analysis.json',out)
    return ids,out

def stages(arm):
    p=b.read(OUT/arm/'profile/profile.json'); result={}
    for r in range(1,4):
        d={}
        for label in ('LF neighbor selection','LF path shifts','LF reservoir gather'):
            hits=[np.array(v['records']) for k,v in p['events'].items() if f'/LF reuse round {r}/' in k and k.endswith('/'+label+'/gpu_time')]
            assert hits,(arm,r,label)
            d[label]=float(np.median(np.sum(hits,axis=0)))
        result[str(r)]=d
    return result

def analyze():
    meta=b.read(OUT/'reference.json'); assert b.sha(meta['path'])==meta['sha256']
    ref=np.load(meta['path']); den=ref+.01*ref.mean()
    idx=np.random.default_rng(20261105).integers(0,4,(20000,4)); results={}; baseids=None
    for arm in ARMS:
        f=OUT/arm/'quality'; captures=b.read(f/'samples.json'); assert [x['seed'] for x in captures[:4]]==SEEDS
        for phase in ('quality','diagnostic','profile','timing-0','timing-1','timing-2'):
            run=OUT/arm/phase
            assert b.read(run/'completion.json')['complete']
            assert b.read(run/'process-result.json')['code']==0
            effective_subset(b.read(run/'effective-properties.json'),b.read(run/'settings.json')['options'])
        if arm=='baseline':assert np.array_equal(b.rgb(f/captures[0]['image']).view('u4'),b.rgb(f/captures[4]['image']).view('u4'))
        scores=[]
        for row in captures[:4]:
            im=b.rgb(f/row['image']).astype('f8'); assert im.shape==ref.shape
            err=im-ref
            scores.append(dict(seed=row['seed'],RMSE=float(np.sqrt(np.mean(err**2))),
                relRMSE=float(np.sqrt(np.mean((err/den)**2))),MAPE=float(np.mean(abs(err)/den)),
                channelMSE=np.mean(err**2,axis=(0,1)).tolist(),image=str(f/row['image']),sha256=b.sha(f/row['image'])))
        med=[float(np.median(b.read(OUT/arm/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)]
        ms=float(np.median(med)); errors={}
        for k in KEYS:
            vals=np.array([x[k] for x in scores]); mean=float(vals.mean())
            errors[k]=dict(mean=mean,sampleStdDev=float(vals.std(ddof=1)),bootstrap95=np.quantile(vals[idx].mean(1),[.025,.975]).tolist(),
                timeErrorMs=ms*mean**2,timeMeanSquaredErrorMs=ms*float(np.mean(vals**2)))
        ids,diag=diagnostics(arm,baseids)
        if baseids is None:baseids=ids
        stats=diag['fullFrameStatistics']; assert stats['conditionalPhysicalChannelShading'] and stats['reuseTargetFunction']=='LuminanceRGB'
        assert stats['epiLookup']=='VerifiedCellEnumeration' and stats['epiDirectSpatialRounds']==2 and not stats['epiGeometryGate']
        results[arm]=dict(band=b.read(OUT/'protocol.json')['bands'][arm],frameMs=ms,processMedianMs=med,
            errors=errors,perSeed=scores,gpuRounds=stages(arm),diagnostics=diag,
            referenceNoiseFractions={k:meta['noise'][k]/min(x[k] for x in scores) for k in KEYS})
        b.write(OUT/'partial-results.json',results)
    for arm,r in results.items():
        compare={}
        for k in KEYS:
            x=np.array([z[k] for z in r['perSeed']]); y=np.array([z[k] for z in results['baseline']['perSeed']])
            compare[k]=dict(errorChangePercent=100*(x.mean()/y.mean()-1),
                pairedBootstrap95=np.quantile(100*(x[idx].mean(1)/y[idx].mean(1)-1),[.025,.975]).tolist(),
                timeErrorChangePercent=100*(r['errors'][k]['timeErrorMs']/results['baseline']['errors'][k]['timeErrorMs']-1))
        r['vsBaseline']=compare
    out=dict(protocol=b.read(OUT/'protocol.json'),arms=results,reference=meta,
        referenceValidation=b.read(OUT/'reference-validation.json'),
        referencePasses5Percent=max(v for r in results.values() for v in r['referenceNoiseFractions'].values())<=.05,
        bestRMSETimeError=min(results,key=lambda k:results[k]['errors']['RMSE']['timeErrorMs']))
    b.write(OUT/'results.json',out)
    lines=['# Diffuse Cornell SSA EPIDirect band ablation','',
        'Native 1440 x 2560; Continuous Point; 18.409167 mm/view; one tree; six bounces; S6-S6-A6; temporal and repurposing OFF. Primary emission separated, DI reused, common luminance reuse target with conditional physical-channel shading. S is the unchanged gated SameViewTableR10; A is uniform optimized EPIDirect, ungated.','',
        'Four paired seeds per band; baseline includes a deterministic repeat. Three profiler-off timing processes. All new results below use the same frozen runtime. No fresh matched-PT screen was run.','',
        '| Band | V | Rx px | Rows | Frame ms | RMSE | relRMSE | MAPE | ms x RMSE² | ms x relRMSE² | ms x MAPE² |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in results.items():
        v,x,y=ARMS[arm];e=r['errors'];lines.append(f'| {arm} | {v:g} | {x:g} | {2*y+1} | {r["frameMs"]:.3f} | '+ ' | '.join(f'{e[k]["mean"]:.8f}' for k in KEYS)+' | '+' | '.join(f'{e[k]["timeErrorMs"]:.8f}' for k in KEYS)+' |')
    lines+=['','Time-error is milliseconds times square of mean per-seed error. JSON separately records milliseconds times mean squared per-seed error. Physical R/G/B values are scored directly, without luminance conversion.','',
        '| Band | A selection ms | A shifts ms | A merge ms | Eligible mean | A fill | Mean abs view offset | Mean abs residual px | Modeled period visits |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in results.items():
        d=r['diagnostics'];s=r['gpuRounds']['3']; lines.append(f'| {arm} | {s["LF neighbor selection"]:.3f} | {s["LF path shifts"]:.3f} | {s["LF reservoir gather"]:.3f} | {d["eligible"]["mean"]:.3f} | {d["meanFilledByRound"][2]:.4f} | {d["absoluteViewOffset"]["mean"]:.3f} | {d["absoluteResidualPixels"]["mean"]:.3f} | {d["modeledPeriodVisits"]["mean"]:.2f} |')
    lines+=['','Stage times are separately instrumented; they should not be added to headline frame times. Period visits are a float32 CPU model of the shader bounds, not GPU counters. Full per-round times, shift-success counters, support distributions and overlap are in results.json.','',
        '| Band | RMSE change | Paired 95% interval | RMSE time-error change |', '|---|---:|---|---:|']
    for arm,r in results.items():
        c=r['vsBaseline']['RMSE'];lo,hi=c['pairedBootstrap95'];lines.append(f'| {arm} | {c["errorChangePercent"]:+.2f}% | [{lo:+.2f}%, {hi:+.2f}%] | {c["timeErrorChangePercent"]:+.2f}% |')
    lines+=['',f'Lowest observed RMSE time-error: **{out["bestRMSETimeError"]}**. This is a four-seed screen, not independent confirmation of the selected winner. Bootstrap intervals cover paired seed variation only, not reference or timing uncertainty.',
        '',f'Reference: {meta["spp"]:,} SPP, `{meta["path"]}`, SHA256 `{meta["sha256"]}`. Reference noise below 5% of all scored per-seed error metrics: {out["referencePasses5Percent"]}.',
        '', 'Validation: native PT replay bitwise matches the saved transport control; diagnostic/ordinary images match bitwise; first two selected-neighbour rounds match across all bands; final A passes exhaustive-support, uniqueness and fill checks. Old angular IDs were not a parity requirement.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    with (OUT/'table.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['band','viewRadius','residualRadiusPixels','rowRadius','frameMs',*KEYS,*['msTimesMean'+k+'Squared' for k in KEYS]])
        for arm,r in results.items():w.writerow([arm,*ARMS[arm],r['frameMs'],*[r['errors'][k]['mean'] for k in KEYS],*[r['errors'][k]['timeErrorMs'] for k in KEYS]])
    return out

def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');args=ap.parse_args()
    OUT=args.out.resolve();assert OUT.drive.upper()=='D:' and OUT.exists();b.OUT=OUT;b.subset=effective_subset
    scratch=OUT/'scratch';scratch.mkdir(exist_ok=True);os.environ.update(TEMP=str(scratch),TMP=str(scratch),PYTHONDONTWRITEBYTECODE='1')
    try:
        if args.run:
            prepare();validate_reference()
            for arm in ARMS:
                b.launch(f'{arm}/quality',config(arm,'quality'))
                b.launch(f'{arm}/diagnostic',config(arm,'quality',True))
            names=list(ARMS)
            for i in range(3):
                order=names if i==0 else list(reversed(names)) if i==1 else names[4:]+names[:4]
                for arm in order:b.launch(f'{arm}/timing-{i}',config(arm,'timing'))
            for arm in ARMS:b.launch(f'{arm}/profile',config(arm,'profile'))
        elif not args.analyze:ap.error('--run or --analyze required')
        b.status('Analyzing all bands and exhaustive sampled support')
        result=analyze()
        assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
        b.write(OUT/'completion.json',dict(complete=True,arms=list(ARMS),qualitySeedsPerArm=4,
            completedUTC=datetime.now(timezone.utc).isoformat(),bestRMSETimeError=result['bestRMSETimeError'],
            reportSHA256=b.sha(OUT/'REPORT.md'),resultsSHA256=b.sha(OUT/'results.json')))
        b.status('Completed nine-band SSA screen',bestRMSETimeError=result['bestRMSETimeError'])
    except Exception:
        b.write(OUT/'failure.json',dict(traceback=traceback.format_exc(),utc=datetime.now(timezone.utc).isoformat()));raise

if __name__=='__main__': main()

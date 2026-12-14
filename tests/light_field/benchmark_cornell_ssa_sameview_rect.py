"""Authorized SSA SameViewRect vs fresh R10 control; original nominal A band.
No new reference or matched-SPP PT renders. All new artifacts use allocated D:.
"""
from pathlib import Path
import argparse, ast, json, os, shutil, subprocess, time, traceback
import numpy as np
import benchmark_cornell_ssa_nominal_csr as prior

b=prior.b; band=prior.band; ROOT=prior.ROOT; OUT=None
PREV=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-view4-continuous-vs-rank-tiles/20261112T044131783952Z')
GATED=Path('D:/Falcor9-Benchmarks/cornell-ssa-three-bands-normal-depth-gate/20261112T084549774848Z')
VALID=Path('D:/Falcor9-Benchmarks/epi-direct-wide-band-validation/20261112T040041617731Z')
ARMS=('r10','rectangle'); SEEDS=prior.SEEDS; METRICS=prior.METRICS

def config(arm,phase,diagnostic=False):
    c=b.read(GATED/'original/nominal-tiles/quality/settings.json')
    c.update(scene=str(OUT/'cornell_box.pyscene'),phase=phase,
             seeds=[SEEDS[0]] if diagnostic else SEEDS+[SEEDS[0]] if phase=='quality' else [])
    lf=c['options']['lightFieldOptions']
    lf.update(calibrationProfile=str(OUT/'calibration.json'),
        randomDiskSampling='SameViewRect' if arm=='rectangle' else 'SameViewTableR10',
        sameViewRectRadiusN=116,sameViewRectRadiusY=37,
        epiDirectViewRadius=4.,epiRowRadius=1,epiDirectResidualRadius=8.,epiGeometryGate=True,
        neighborDiagnosticSamples=4096 if diagnostic else 0,measureReuseSuccess=diagnostic,
        profileReuseStages=phase=='profile')
    assert lf['interlacedViewMode']=='DiscreteNominal' and lf['epiDirectNominalRankTiles']
    assert lf['rounds']==3 and lf['epiDirectSpatialRounds']==2 and lf['spatialNeighbors']==lf['epiNeighbors']==6
    return c

def prepare():
    if (OUT/'prepared.json').exists():return
    b.idle();assert shutil.disk_usage(OUT).free>4.5*2**30
    shutil.copytree(PREV/'runtime',OUT/'runtime',ignore=b.IGNORE)
    deployed=ROOT/'build/windows-ninja-msvc/bin/Release'
    # Verified prior transport and fully-diffuse emitter override stay frozen.
    changed=[];old=b.read(PREV/'manifest.json')['runtimeHashes']
    for rel,h in old.items():
        p=deployed/rel
        if p.is_file() and p.suffix in ('.dll','.exe','.slang','.slangh') and b.sha(p)!=h:changed.append(rel.replace('\\','/'))
    assert set(changed)=={'FalcorTest.exe','plugins/PathTracer.dll','shaders/ReSTIRPathTracing/LFReuse.cs.slang',
                         'shaders/Rendering/Materials/StandardMaterialInstance.slang'},changed
    for rel in ('plugins/PathTracer.dll','shaders/ReSTIRPathTracing/LFReuse.cs.slang','shaders/ReSTIRPathTracing/LFSameViewRect.slang'):
        shutil.copy2(deployed/rel,OUT/'runtime'/rel)
    for name in ('cornell_box.pyscene','calibration.json'):shutil.copy2(PREV/name,OUT/name)
    worker=(PREV/'worker.py').read_text().replace("['.reservoirs.bin','.compat-target.f32','.compat-source.f32']",
        "['.reservoirs.bin','.primary-emission.f32','.conditional-channel.f32']")
    worker=worker.replace('for i in range(3):\n    renderer.fixedSeed', 'startup_start=time.perf_counter()\nfor i in range(3):\n    renderer.fixedSeed')
    worker=worker.replace('device.wait()\nsave(\'device.json\'', "device.wait()\nsave('startup.json',dict(firstThreeFramesSeconds=time.perf_counter()-startup_start))\nsave('device.json'")
    worker=worker.replace('                        scratch.unlink()', '                        assert scratch.resolve().is_relative_to(out.resolve())\n                        scratch.unlink()')
    assert "startup.json" in worker and "'.primary-emission.f32'" in worker
    ast.parse(worker)
    (OUT/'worker.py').write_text(worker)
    for folder in ('Source/Modules/ReSTIRPathTracing','Source/RenderPasses/PathTracer'):
        shutil.copytree(ROOT/folder,OUT/'sources'/folder,ignore=b.IGNORE)
    for p in (Path(__file__),Path(prior.__file__),Path(band.__file__),Path(b.__file__)):
        shutil.copy2(p,OUT/p.name)
    ref=b.read(PREV/'references.json')['nominal-tiles'];assert b.sha(ref['path'])==ref['sha256']
    b.write(OUT/'reference.json',ref)
    b.write(OUT/'protocol.json',dict(scope=__doc__,dimensions=[1440,2560],scene='Fully diffuse Cornell',
        viewMode='DiscreteNominal',filter='Point',viewSpacingMeters=.018409167,trees=1,schedule='S6 S6 A6',
        maxBounces=6,shiftMapping='Hybrid',lighting='Primary emission separated; reflected DI reused; RTXDI off',
        target='LuminanceRGB with conditional physical-channel final shading',temporal=False,repurposing=False,
        spatial=dict(rectangle='SameViewRect, +/-116 stripes +/-37 rows; uniform distinct subset',control='SameViewTableR10, six-sector ellipse'),
        angular=dict(selector='Nominal EPIDirect rank tiles',viewRadius=4,rowRadius=1,residualPixels=8,uniform=True),
        gates='S and A: valid normals, normal dot >=0.5; radial depth difference <10% of target depth; no refill',
        seeds=SEEDS,quality='8 independent seeds and first-seed deterministic repeat; no accumulation',
        diagnostic='One instrumented seed per arm, 4095 sampled targets; image parity and surviving neighbour membership/gates',
        timing='3 alternating processes/arm; profiler OFF,2s precondition,24warmup,16 fenced frames; median of process medians; startup excluded',
        profile='Separate profiler-enabled per-round GPU selection/shift/merge timings; not additive to profiler-off wall time',
        metrics='Physical RGB entries: e=I-reference, epsilon=.01*mean(reference), RMSE=sqrt(mean(e^2)), relRMSE=sqrt(mean((e/(reference+epsilon))^2)), MAPE=mean(abs(e)/(reference+epsilon)).',
        timeError='ms*(mean per-seed error)^2; ms*mean(per-seed error^2) also saved',
        uncertainty='20000 paired-seed bootstrap resamples; excludes timing/reference uncertainty',newPTRenders=False))
    b.write(OUT/'manifest.json',dict(runtimeHashes=b.hashes(OUT/'runtime'),
        sourceHashes={str(p.relative_to(OUT/'sources')):b.sha(p) for p in (OUT/'sources').rglob('*') if p.is_file()},
        sourceRuntime=str(PREV/'runtime'),overrides=changed,camera=b.read(PREV/'manifest.json')['camera'],
        workerSHA256=b.sha(OUT/'worker.py'),controllerSHA256=b.sha(__file__),reference=ref,
        sceneSHA256=b.sha(OUT/'cornell_box.pyscene'),calibrationSHA256=b.sha(OUT/'calibration.json')))
    b.write(OUT/'prepared.json',dict(complete=True))

def launch(label,c):
    f=OUT/label
    if (f/'completion.json').exists():assert b.read(f/'settings.json')==c;return f
    assert not f.exists(),f'Inspect incomplete worker: {f}'
    b.idle();util=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    assert float(util)<=10,'Other GPU work is active'
    reserve=(1.6 if c['options']['lightFieldOptions']['neighborDiagnosticSamples'] else .65)*2**30
    assert shutil.disk_usage(OUT).free>reserve,'Insufficient phase-specific space reserve on D:'
    f.mkdir(parents=True);b.write(f/'settings.json',c);b.status('Running '+label,active=label)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME','FALCOR_'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(f),LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),FALCOR_DEVMODE='0',
               TEMP=str(OUT/'scratch'),TMP=str(OUT/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    start=time.perf_counter()
    with (f/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],
                         cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
    b.write(f/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
    assert p.returncode==0 and (f/'completion.json').exists(),f
    obs=b.read(f/'configuration.json');assert obs['camera']==b.read(OUT/'manifest.json')['camera'] and obs['dimensions']==[1440,2560]
    band.effective_subset(b.read(f/'effective-properties.json'),c['options'])
    assert '(Error)' not in (f/'process.log').read_text(errors='replace'),f
    return f

def diagnostics(arm):
    f=OUT/arm/'diagnostic';s=b.read(f/'samples.json')[0];q=b.read(OUT/arm/'quality/samples.json')[0]
    assert np.array_equal(b.rgb(f/s['image']).view('u4'),b.rgb(OUT/arm/'quality'/q['image']).view('u4'))
    meta=s['neighbors'];p=meta['path'];ids=np.fromfile(p,'<u4').reshape(3,meta['sampleCount'],6)
    targets=np.arange(meta['sampleCount'],dtype='u4')*meta['sampleStride'];valid=ids!=0xffffffff;safe=np.where(valid,ids,0)
    views=np.fromfile(VALID/'order1.views.u32','<u4').view('u1')[:11059200]
    # Signed offsets avoid unsigned subtraction wrap.
    dx=safe.astype('i8')%4320-(targets.astype('i8')%4320)[None,:,None]
    dy=safe.astype('i8')//4320-(targets.astype('i8')//4320)[None,:,None]
    assert np.all(views[safe[:2]][valid[:2]]==np.broadcast_to(views[targets][None,:,None],ids[:2].shape)[valid[:2]])
    assert not np.any((ids==targets[None,:,None])&valid)
    for row in ids.reshape(-1,6):assert len(set(row[row!=0xffffffff]))==np.sum(row!=0xffffffff)
    if arm=='rectangle':assert np.all(abs(dx[:2][valid[:2]])<=116) and np.all(abs(dy[:2][valid[:2]])<=37)
    th=np.fromfile(p+'.compat-target.f32','<f4').reshape(-1,6)
    sh=np.fromfile(p+'.compat-source.f32','<f4').reshape(3,len(th),6,6)
    cam=np.array(b.read(OUT/'manifest.json')['camera']['position'],dtype='f4')
    dot=np.sum(sh[...,3:]*th[None,:,None,3:],axis=-1)
    td=np.linalg.norm(th[:,:3]-cam,axis=-1)[None,:,None];sd=np.linalg.norm(sh[...,:3]-cam,axis=-1)
    assert np.all(dot[valid]>=.5-1e-6) and np.all((abs(td-sd)-.1*td)[valid]<1e-6)
    stats=s['statistics'];assert stats['epiGeometryGate'] and stats['conditionalPhysicalChannelShading']
    if arm=='rectangle':
        assert stats['sameViewRectBuilds']==1 and stats['sameViewRectPatterns']==111251
        # Exact static-pool + Floyd replay on 64 sampled targets, before rejection.
        mask32=0xffffffff
        def h(x):
            x^=x>>16;x=x*0x7feb352d&mask32;x^=x>>15;x=x*0x846ca68b&mask32;return x^(x>>16)
        checked=0
        for i in np.linspace(0,len(targets)-1,64,dtype=int):
            t=int(targets[i]);y,n=divmod(t,4320);pool=[]
            for yy in range(max(0,y-37),min(2560,y+38)):
                ns=np.arange(max(0,n-116),min(4320,n+117));qs=yy*4320+ns
                pool.extend(map(int,qs[(views[qs]==views[t])&(qs!=t)]))
            for rnd in (0,1):
                state=h(int(s['seed'])^h(t^0x53565243)^h(rnd^0x524f554e));take=min(6,len(pool));ranks=[]
                for end in range(len(pool)-take,len(pool)):
                    bound=end+1;threshold=((1<<32)-bound)%bound
                    while True:
                        state=(state+0x9e3779b9)&mask32;product=h(state)*bound
                        if (product&mask32)>=threshold:break
                    draw=product>>32;ranks.append(end if draw in ranks else draw)
                expected=np.array(sorted(pool[r] for r in ranks)+[mask32]*(6-take),'u4')
                keep=valid[rnd,i];assert np.array_equal(ids[rnd,i][keep],expected[keep]),(rnd,t,'rect RNG/order')
                checked+=int(keep.sum())
    else:checked=0
    return dict(meanAcceptedByRound=valid.sum(2).mean(1).tolist(),sampledTargets=len(targets),
        sameViewSpatial=True,normalDepthGateSurvivorsPassed=True,diagnosticImageBitwise=True,
        exactSpatialRNGSurvivingIDsChecked=checked,statistics=stats)

def analyze():
    refmeta=b.read(OUT/'reference.json');assert b.sha(refmeta['path'])==refmeta['sha256']
    ref=np.load(refmeta['path']).astype('f8');boot=np.random.default_rng(20261112).integers(0,8,(20000,8));arms={}
    for arm in ARMS:
        f=OUT/arm
        for phase in ('quality','diagnostic','profile','timing-0','timing-1','timing-2'):
            assert b.read(f/phase/'completion.json')['complete'] and b.read(f/phase/'process-result.json')['code']==0
        s=b.read(f/'quality/samples.json');assert [x['seed'] for x in s]==SEEDS+[SEEDS[0]]
        assert np.array_equal(b.rgb(f/'quality'/s[0]['image']).view('u4'),b.rgb(f/'quality'/s[-1]['image']).view('u4'))
        per=[dict(seed=x['seed'],**prior.score(b.rgb(f/'quality'/x['image']).astype('f8'),ref)) for x in s[:8]]
        times=[float(np.median(b.read(f/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)];ms=float(np.median(times));errors={}
        for k in METRICS:
            x=np.array([p[k] for p in per]);errors[k]=dict(mean=float(x.mean()),std=float(x.std(ddof=1)),
                bootstrap95=np.quantile(x[boot].mean(1),[.025,.975]).tolist(),timeErrorMs=ms*float(x.mean()**2),timeMeanSquaredErrorMs=ms*float(np.mean(x*x)))
        if arm=='rectangle':assert all(x['statistics']['sameViewRectBuilds']==1 for x in s)
        arms[arm]=dict(frameMs=ms,processMedians=times,errors=errors,perSeed=per,roundProfile=band.stages(arm),
            diagnostics=diagnostics(arm),repeatBitwise=True,qualityCacheBuildMs=s[0]['statistics']['sameViewRectBuildMs'])
        b.write(OUT/'partial-results.json',arms)
    comparison={}
    for k in METRICS:
        a=np.array([p[k] for p in arms['rectangle']['perSeed']]);z=np.array([p[k] for p in arms['r10']['perSeed']])
        comparison[k]=dict(changePercent=100*(a.mean()/z.mean()-1),pairedBootstrap95=np.quantile(100*(a[boot].mean(1)/z[boot].mean(1)-1),[.025,.975]).tolist(),
            timeErrorChangePercent=100*(arms['rectangle']['errors'][k]['timeErrorMs']/arms['r10']['errors'][k]['timeErrorMs']-1))
    old=b.read(GATED/'original/nominal-tiles/quality/samples.json');now=b.read(OUT/'r10/quality/samples.json')
    oldparity=[bool(np.array_equal(b.rgb(GATED/'original/nominal-tiles/quality'/a['image']).view('u4'),b.rgb(OUT/'r10/quality'/z['image']).view('u4'))) for a,z in zip(old[:8],now[:8])]
    finalIDs=[]
    for arm in ARMS:
        m=b.read(OUT/arm/'diagnostic/samples.json')[0]['neighbors']
        finalIDs.append(np.fromfile(m['path'],'<u4').reshape(3,m['sampleCount'],6)[2])
    angularSame=bool(np.array_equal(*finalIDs))
    b.write(OUT/'results.json',dict(protocol=b.read(OUT/'protocol.json'),arms=arms,rectangleVsR10=comparison,
        frameChangePercent=100*(arms['rectangle']['frameMs']/arms['r10']['frameMs']-1),reference=refmeta,
        priorR10BitwiseBySeed=oldparity,angularSelectedIDsBitwiseEqual=angularSame))
    lines=['# Diffuse Cornell SSA: precomputed same-view rectangle','',
        'Native Go 1440x2560, DiscreteNominal Point, 18.409167 mm/view; one initial tree; S6 -> S6 -> A6; six-bounce Hybrid. A uses uniform nominal rank tiles with the original +/-4-view, +/-1-row, +/-8-panel-pixel residual band. Both S and A retain normal/depth gating. Primary emission separated, reflected DI reused, common LuminanceRGB target and conditional physical-channel shading. Temporal, repurposing and RTXDI off.','',
        '| Spatial sampler | Frame ms | RMSE | relRMSE | MAPE | ms x RMSE² | ms x relRMSE² |','|---|---:|---:|---:|---:|---:|---:|']
    for a,r in arms.items():lines.append(f'| {a} | {r["frameMs"]:.3f} | '+' | '.join(f'{r["errors"][k]["mean"]:.8f}' for k in METRICS)+' | '+' | '.join(f'{r["errors"][k]["timeErrorMs"]:.8f}' for k in METRICS[:2])+' |')
    lines+=['','Eight paired seeds, first-seed repeat and diagnostic image parity. Time-error is ms*(mean per-seed error)^2; the alternative is saved separately. Three profiler-off timing processes/arm, 24 warmup and 16 fenced measurements after 2s preconditioning. Startup excluded. No new matched-SPP PT test.','',
        '| Metric | Rectangle change | Paired seed bootstrap95% | Time-error change |','|---|---:|---|---:|']
    for k,c in comparison.items():lines.append(f'| {k} | {c["changePercent"]:+.2f}% | {c["pairedBootstrap95"]} | {c["timeErrorChangePercent"]:+.2f}% |')
    lines+=['','## Separately profiled GPU stages','', '| Spatial sampler / round | Selection ms | Shift ms | Merge ms | Mean accepted /6 |','|---|---:|---:|---:|---:|']
    for a,r in arms.items():
        for rnd,p in r['roundProfile'].items():lines.append(f'| {a} / {rnd} | {p["LF neighbor selection"]:.3f} | {p["LF path shifts"]:.3f} | {p["LF reservoir gather"]:.3f} | {r["diagnostics"]["meanAcceptedByRound"][int(rnd)-1]:.4f} |')
    lines+=['','Profile stages use profiler ON and must not be summed/subtracted from profiler-OFF frame time. Accepted counts use 4095 sampled targets from one separate diagnostic seed.', '',
        '## Precomputation and limitations','',
        f'Rectangle cache: {arms["rectangle"]["diagnostics"]["statistics"].get("sameViewRectBytes")} bytes; complete startup build {arms["rectangle"]["qualityCacheBuildMs"]:.3f} ms in the quality process and {arms["rectangle"]["diagnostics"]["statistics"].get("sameViewRectBuildMs"):.3f} ms in the diagnostic process. Build count remained 1 throughout quality/repeat frames.',
        f'Final A selected IDs are bitwise identical between the two diagnostic arms: {angularSame}. Its settings and sampled coverage were unchanged.',
        f'R10 images versus saved same-settings run, bitwise by seed: {oldparity}.',
        'The rectangle changes support and sampling distribution (global uniform subsets versus ellipse sectors); this is a comparison of the complete methods, not solely a cache optimization. Seed intervals exclude timing/reference uncertainty.',
        f'Reference: {refmeta["spp"]} SPP, {refmeta["path"]}; estimated reference noise {refmeta["noise"]}.', '',b.read(OUT/'protocol.json')['metrics']]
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
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--analyze',action='store_true');args=ap.parse_args()
    OUT=args.out;assert OUT.drive.upper()=='D:' and OUT.is_dir();b.OUT=OUT;band.OUT=OUT
    (OUT/'scratch').mkdir(exist_ok=True);os.environ.update(TEMP=str(OUT/'scratch'),TMP=str(OUT/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    try: analyze() if args.analyze else run()
    except Exception:b.write(OUT/'failure.json',dict(traceback=traceback.format_exc()));raise

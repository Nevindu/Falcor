"""Paired native stratified EPI screen. Full illumination; no PT unless separately launched."""
import argparse, copy, os, shutil, statistics as st, subprocess
from pathlib import Path
import numpy as np
import diagnose_lf_joint_gap as d

ROOT=d.ROOT; OUT=ROOT/'build/epi-stratified/20261014/campaign-v2'
SOURCE=ROOT/'build/lf-prepared-shading/20261014/shared'
DEPLOY=ROOT/'build/windows-ninja-msvc/bin/Release'
ARMS=['uniform','stratified']

def prepare():
    if (OUT/'manifest.json').exists(): return
    assert shutil.disk_usage(ROOT).free>12*(1<<30)
    OUT.mkdir(parents=True,exist_ok=True)
    shutil.copytree(DEPLOY,OUT/'runtime',ignore=d.j.b.IGNORE)
    shutil.copy2(SOURCE/'worker.py',OUT/'worker.py')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    for name in ['epi-stratified-build-retry.log','epi-stratified-tests.log']:
        shutil.copy2(ROOT/'build'/name,OUT/name)
    ref=d.read(SOURCE/'results.json')['reference']
    d.write(OUT/'manifest.json',dict(status='prepared',seeds=d.SEEDS,screenSeeds=d.SEEDS[:4],heldOutSeeds=d.SEEDS[4:],
        reference=ref,referenceSHA256=d.sha(Path(ref)),matchedPTRun=False,
        protocol='Native Cornell 1440x2560, four trees, Point, Hybrid, full sampling, 3 rounds, 6 neighbors, 8 bins/3 rows, uniform. Primary emission separate; DI reused; temporal off. Latest prepared shading. First four seeds screen; last four held out. Two timing processes per arm in reversed order. R1/R2 are untimed quality diagnostics.',
        runtimeHashes={str(p.relative_to(OUT/'runtime')):d.sha(p) for p in d.j.b.files(OUT/'runtime')}))

def config(arm,phase,rounds=3,small=False):
    c=copy.deepcopy(d.read(SOURCE/'native/quality/prepared-0/settings.json'))
    c.update(phase=phase,seeds=(d.SEEDS[:2] if small else d.SEEDS if rounds==3 else d.SEEDS[:4])+[d.SEEDS[0]])
    if small:c['dimensions']=[144,256]
    lf=c['options']['lightFieldOptions']
    lf.update(epiStratified=arm=='stratified',rounds=rounds,neighborDiagnosticSamples=8192 if phase=='quality' else 0,
        measureReuseSuccess=phase=='quality',profileReuseStages=phase=='profile')
    if phase=='profile':c['seeds']=[]
    return c

def launch(arm,phase,rounds=3,rep=0,small=False):
    label=f'{"small" if small else phase}/{arm}-r{rounds}-{rep}';f=OUT/label;c=config(arm,phase,rounds,small)
    if (f/'completion.json').exists():assert d.read(f/'settings.json')==c;return
    assert not f.exists(),f
    assert shutil.disk_usage(OUT).free>6*(1<<30)
    p=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
    assert not p.stdout.strip(),'another GPU process running'
    f.mkdir(parents=True);d.write(f/'settings.json',c);d.write(OUT/'progress.json',dict(active=label));print('START',label,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
    env.update(LF_EQUAL_TIME_OUTPUT=str(f),LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    with (f/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/'worker.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    assert p.returncode==0 and (f/'completion.json').exists(),f
    assert '(Error)' not in (f/'process.log').read_text(errors='replace')
    d.j.b.subset(d.read(f/'effective-properties.json'),{k:v for k,v in c['options'].items() if k!='fixedSeed'})
    print('DONE',label,flush=True)

def views(ids,w):
    row=ids//(3*w);stripe=ids%(3*w)
    tilted=(row.astype('f8')*3*float(np.float32(.150359))).astype('f4')
    summed=(stripe.astype('f8')+tilted).astype('f4')
    raw=((summed.astype('f8')-float(np.float32(5.4876))).astype('f4').astype('f8')/float(np.float32(18.449))).astype('f4')
    phase=raw-np.floor(raw)
    return 65-np.minimum((phase*66).astype('i4'),65)

def selections(folder,row,w):
    meta=row['neighbors'];p=folder/Path(meta['path']).name
    ids=np.fromfile(p,'<u4').reshape(meta['rounds'],meta['sampleCount'],6)
    target=np.arange(meta['sampleCount'],dtype='u4')*meta['sampleStride']
    valid=ids!=0xffffffff
    if w==1440: assert np.all(valid), 'Native Cornell must retain six selected sources'
    assert np.all((np.diff(ids.astype('i8'),axis=2)>0) | ~valid[:,:,1:]) and np.all(ids!=target[None,:,None])
    safe=np.where(valid,ids,0)
    own=views(target,w);v=views(safe,w);y=safe//(3*w);ty=target//(3*w)
    low=np.zeros(len(target),'i4');high=low.copy()
    for i,o in enumerate(own):
        queried=[o]
        for dist in range(1,5):
            queried.extend(x for x in [o-dist,o+dist] if 0<=x<66)
        queried=queried[:8];low[i]=min(queried);high[i]=max(queried)
    assert np.all(~valid | ((v>=low[None,:,None]) & (v<=high[None,:,None])))
    dy=y.astype('i4')-ty[None,:,None].astype('i4');assert np.all(~valid | (abs(dy)<=1))
    strata=3*(v>=((low+high+1)//2)[None,:,None])+dy+1
    regions=np.sum(np.stack([np.any((strata==s)&valid,axis=2) for s in range(6)]),axis=0)
    span=np.where(valid.any(axis=2),np.where(valid,v,-100).max(axis=2)-np.where(valid,v,100).min(axis=2),0)
    return ids,dict(meanRegionsPerRound=regions.mean(axis=1).tolist(),meanViewSpanPerRound=span.mean(axis=1).tolist(),meanValidPerRound=valid.sum(axis=2).mean(axis=1).tolist(),
        fullSixRegionsFraction=(regions==6).mean(axis=1).tolist(),sameSelectionsRound01=float(np.mean(np.all(ids[0]==ids[min(1,len(ids)-1)],axis=1))))

def report():
    m=d.read(OUT/'manifest.json');ref=np.load(m['reference']).astype('f8');eps=.01*ref.mean();results=[]
    for arm in ARMS:
        med=[];stages=[]
        for rep in [0,1]:
            f=OUT/f'profile/{arm}-r3-{rep}';w=d.read(f/'wall-times.json');p=d.read(f/'profile.json')
            assert p['frame_count']==32
            med.append(st.median(w['beforeMs']+w['afterMs']))
            stages.append({k:st.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')})
        time=st.mean(med);g={k:st.mean(s[k] for s in stages) for k in stages[0]}
        byround=[]
        for r in [1,2,3]:
            f=OUT/f'quality/{arm}-r{r}-0';samples=d.read(f/'samples.json');errors=[];spread=[]
            assert np.array_equal(d.rgb(f/samples[0]['image']).view('u1'),d.rgb(f/samples[-1]['image']).view('u1'))
            assert samples[0]['sidecarHashes']==samples[-1]['sidecarHashes']
            for i,row in enumerate(samples[:-1]):
                img=d.rgb(f/row['image']);assert np.isfinite(img).all() and np.any(img>0)
                e=img.astype('f8')-ref
                errors.append(dict(seed=row['seed'],RMSE=float(np.sqrt(np.mean(e*e))),relRMSE=float(np.sqrt(np.mean((e/(ref+eps))**2))),MAPE=float(np.mean(abs(e)/(ref+eps)))))
                ids,sp=selections(f,row,1440);spread.append(sp)
                if r<3:
                    full=OUT/f'quality/{arm}-r3-0';fr=d.read(full/'samples.json')[i]
                    fid,_=selections(full,fr,1440);assert np.array_equal(ids,fid[:r])
                if arm=='uniform' and r==3:
                    old=SOURCE/'native/quality/prepared-0';x=d.read(old/'samples.json')[i]
                    assert x['seed']==row['seed'] and np.array_equal(img.view('u1'),d.rgb(old/x['image']).view('u1'))
                assert row['statistics']['freshPaths']==4*11059200
            byround.append(dict(rounds=r,errors=errors,spread=spread,statistics=[x['statistics'] for x in samples[:-1]],
                errorMean={k:st.mean(e[k] for e in errors) for k in ['RMSE','relRMSE','MAPE']}))
        errors=byround[-1]['errors'];keys=['RMSE','relRMSE','MAPE']
        results.append(dict(arm=arm,frameMs=time,processMedians=med,gpuMs=g,byRound=byround,errorMean=byround[-1]['errorMean'],
            timeError={k:time*st.mean(e[k]**2 for e in errors) for k in keys},
            screenTimeError={k:time*st.mean(e[k]**2 for e in errors[:4]) for k in keys},
            heldOutTimeError={k:time*st.mean(e[k]**2 for e in errors[4:]) for k in keys}))
    d.write(OUT/'results.json',dict(results=results,epsilon=float(eps),matchedPTRun=False))
    lines=['# Stratified EPI screening','',m['protocol'],'',
        '| Selector | Frame ms | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        e=r['errorMean'];t=r['timeError'];lines.append(f"| {r['arm']} | {r['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
    lines+=['','| Selector | Initial trace ms | Preselection ms | Shifts ms | Gather ms |','|---|---:|---:|---:|---:|']
    for r in results:
        g=r['gpuMs'];values=[next(v for k,v in g.items() if k.endswith('/'+n+'/gpu_time')) for n in ['tracePass','LF weighted neighbor preselection','LF path shifts','LF reservoir gather']]
        lines.append('| '+r['arm']+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines+=['','| Selector | Rounds | RMSE (first four seeds) | relRMSE | MAPE % |','|---|---:|---:|---:|---:|']
    for r in results:
        for rr in r['byRound']:
            es=rr['errors'][:4];values=[st.mean(e[k] for e in es) for k in ['RMSE','relRMSE','MAPE']]
            lines.append(f"| {r['arm']} | {rr['rounds']} | {values[0]:.6f} | {values[1]:.6f} | {100*values[2]:.3f} |")
    for subset in ['screenTimeError','heldOutTimeError','timeError']:
        lines+=['',subset+': stratified / uniform = '+str({k:results[1][subset][k]/results[0][subset][k] for k in keys})]
    lines+=['','| Selector | Round | Mean covered regions | Mean angular span | Selected / target | Active forward / target | Positive forward % |','|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        prev={k:0. for k in ['neighborAcceptedSlots','reuseForwardShifts','reuseForwardPositive']}
        for rr in r['byRound']:
            depth=rr['rounds'];stats=rr['statistics'][:4]
            totals={k:st.mean(s[k] for s in stats) for k in prev};inc={k:totals[k]-prev[k] for k in prev};prev=totals
            spread=rr['spread'][:4]
            covered=st.mean(s['meanRegionsPerRound'][depth-1] for s in spread);span=st.mean(s['meanViewSpanPerRound'][depth-1] for s in spread)
            lines.append(f"| {r['arm']} | {depth} | {covered:.3f} | {span:.3f} | {inc['neighborAcceptedSlots']/11059200:.3f} | {inc['reuseForwardShifts']/11059200:.3f} | {100*inc['reuseForwardPositive']/inc['reuseForwardShifts']:.3f} |")
    rng=np.random.default_rng(913721);idx=rng.integers(0,8,(10000,8))
    mse=[np.array([x['RMSE']**2 for x in r['byRound'][-1]['errors']]) for r in results]
    ratio=mse[1][idx].mean(axis=1)/mse[0][idx].mean(axis=1)
    lines+=['',f'Paired-seed bootstrap 95% interval for stratified/uniform MSE ratio: {np.quantile(ratio,[.025,.975]).tolist()}. This covers seed variation only, not timing or reference uncertainty.']
    lines+=['', '## Decision', '',
        'Keep ordinary uniform EPI as the default. Stratification increases region coverage but shows no measurable RMSE benefit in this screen; all three time-error products worsen on both screening and held-out seeds. It does not qualify for the conditional matched-PT/gated-disk follow-up. The experimental mode remains available as lightFieldOptions.epiStratified=true (default false), requiring uniform singleton EPI, six neighbors, eight bins, three rows and shared fast selection. No new persistent buffers or geometry queries are added.',
        '', 'The parent-directory trial was invalidated after an imported-macro integration error caused empty selections. Its measurements are excluded. This corrected campaign passed count-preservation and render checks before native measurements.']
    lines+=['','Full-illumination physical-subpixel errors against existing 16,384-SPP reference. RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)), epsilon=.01*mean(R). Time-error=frame milliseconds times mean squared per-seed metric; MAPE as a fraction. No luminance conversion.',
        '', 'Uniform images match the previous prepared-shading baseline bitwise. Both arms pass deterministic replay (image and full reservoir/emission hashes), no duplicate/self/invalid source checks, and R1/R2 neighbor-prefix checks against R3. GPU oracles test empty/unequal strata and count preservation; distribution checks test per-stratum uniformity and independent-round overlap. These checks do not constitute a general unbiasedness proof.',
        '', 'The six strata split the actual queried angular interval in two and use three EPI-relative rows. Each nonempty stratum contributes its minimum random-priority candidate; vacant slots receive lowest remaining priorities. The entire original candidate support is retained. Uniformity is within strata, not global when sizes differ. Seeds/target/source/round set priorities; no sampled-radiance weighting. Existing conditional pairwise MIS is unchanged.',
        '', 'Timing is the mean of two fresh-process medians, reversed order, 32 profiler-off wall frames per process. Separate GPU scopes use 32 records and do not sum exactly to wall time. Captures, hashes and counters are untimed. R1/R2 are actual shorter reuse runs with the same selection prefixes, not estimates of their frame costs. No fresh PT or gated-disk run in this screen.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for rel,h in m['runtimeHashes'].items():assert d.sha(OUT/'runtime'/rel)==h,rel
    assert d.sha(Path(m['reference']))==m['referenceSHA256']
    m['status']='complete';d.write(OUT/'manifest.json',m);d.write(OUT/'progress.json',dict(status='complete',active=None))
    print('\n'.join(lines),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['small','run','report']);a=p.parse_args();prepare()
    if a.phase=='small':
        for arm in ARMS:launch(arm,'quality',small=True)
        checks=[]
        for arm in ARMS:
            f=OUT/f'small/{arm}-r3-0';samples=d.read(f/'samples.json')
            first=d.rgb(f/samples[0]['image']);last=d.rgb(f/samples[-1]['image'])
            assert np.array_equal(first.view('u1'),last.view('u1'))
            assert samples[0]['sidecarHashes']==samples[-1]['sidecarHashes']
            for row in samples:
                img=d.rgb(f/row['image']);assert np.isfinite(img).all() and np.any(img>0)
                ids,spread=selections(f,row,144)
                checks.append(dict(arm=arm,seed=row['seed'],spread=spread))
        d.write(OUT/'small/checks.json',checks)
        for i in range(3):
            assert checks[i]['spread']['meanValidPerRound']==checks[i+3]['spread']['meanValidPerRound']
            assert min(checks[i+3]['spread']['meanRegionsPerRound'])>5.8
        print('SMALL CHECKS PASS',flush=True)
    elif a.phase=='run':
        for arm in ARMS:launch(arm,'profile',rep=0)
        for r in [3,1,2]:
            for arm in ARMS:launch(arm,'quality',rounds=r)
        for arm in reversed(ARMS):launch(arm,'profile',rep=1)
        report()
    else:report()

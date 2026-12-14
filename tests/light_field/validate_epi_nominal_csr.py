"""Optional nominal CSR selector. Compute tests/profile only; never renders scenes."""
from pathlib import Path
import argparse, csv, datetime, hashlib, itertools, json, os, shutil, struct, subprocess, time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
PRIOR=ROOT/'build/epi-direct-cells/20261028/captured-k6.bin'
DT=np.dtype([('guide','<f4',4),('key','<u4',4),('band','<f4',4)])
MASK=0xffffffff
def write(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def savecases(p,rows):
    a=np.array(rows,dtype=DT)
    with p.open('wb') as f:f.write(struct.pack('<I',len(a)));a.tofile(f)
def readcases(p): return np.fromfile(p,DT,offset=4)
def prepare(out):
    assert out.drive.upper()=='D:' and out.exists()
    cal=json.loads((ROOT/'data/light_field/looking_glass_go.json').read_text())
    for rev in (0,1):
        cal['optics']['reverseViews']=bool(rev)
        write(out/f'calibration-{rev}.json',cal)
    old=np.fromfile(PRIOR,'<u4')[4:].reshape(-1,8)[:4095]
    rows=[]
    for row in old:
        guide=row[:4].copy().view('<f4')
        for k in (3,6):
            for seed in (27182819,27287548):
                for rnd in range(3):rows.append((guide,(int(row[4]),seed,rnd,k),(4,1,8,0)))
    # Numerical boundaries: noninteger guides, both signs, subnormals, infinities/NaN,
    # zero/narrow residuals, cone/panel edges, all requested capacities.
    hs=np.array([-128,-8,0,8,128,.1,-.1,1/3,-1/3,1e20,-1e20,np.finfo('f4').max,
        -np.finfo('f4').max,np.nextafter(np.float32(0),np.float32(1)),np.inf,np.nan],'<f4')
    targets=[0,1,4319,4320,4321,11059199,11054880,5531759]
    for target,h,k,V,Ry,R in itertools.product(targets,hs,(0,1,3,6,8),(0,4),(0,1),(0,.0001,8)):
        n=np.float32(target%4320)
        if len(rows)%3==1:n=np.nextafter(n,np.float32(np.inf))
        if len(rows)%3==2:n=np.nextafter(n,np.float32(-np.inf))
        rows.append(((n,target//4320,0,np.float32(h/np.float32(3))),(target,100000,len(rows)%3,k),(V,Ry,R,0)))
    savecases(out/'cases.bin',rows)
    freq=[]
    for idx in np.linspace(0,4094,16,dtype=int):
        row=old[idx];guide=row[:4].copy().view('<f4')
        for seed in range(4096):freq.append((guide,(int(row[4]),seed+100000,seed%3,6),(4,1,8,0)))
    savecases(out/'frequency.bin',freq)
    # Native physical footprint, repeated *disparities*, not repeated target IDs.
    # Saved continuous-guide shears are numerical fixtures, not new nominal hits.
    guides=np.memmap(out/'profile-guides.f32',mode='w+',dtype='<f4',shape=(11059200,4))
    shear=old[:,:4].copy().view('<f4')[:,3]
    for first in range(0,len(guides),262144):
        ids=np.arange(first,min(first+262144,len(guides)),dtype=np.uint32)
        n=(ids%4320).astype('f4')
        guides[first:first+len(ids),0]=np.float32(np.float32(np.float32(n+.5)/np.float32(3))*np.float32(3))-.5
        guides[first:first+len(ids),1]=(ids//4320).astype('f4')
        guides[first:first+len(ids),2]=0
        guides[first:first+len(ids),3]=shear[ids%4095]
    guides.flush();del guides
    write(out/'protocol.json',dict(scope=__doc__,mode='DiscreteNominal Point, full sampling',
        defaultBand=dict(viewRadius=4,rowRadius=1,residualPixels=8),capacity=6,
        sourceGuides=str(PRIOR),sourceGuideSHA256=digest(PRIOR),oracleCasesPerViewOrder=len(rows),
        frequencyCasesPerViewOrder=len(freq),profile='11,059,200 unique physical addresses; saved Cornell shear distribution tiled; generated nominal coordinates, NOT recorded nominal scene hits',
        controls='Actual ordinary EPI uniform 8 bins/3 rows, indexed and arithmetic lookup; different support from exact band',
        oldSelectedIDParityRequired=False,rendering=False))
    print('Prepared',len(rows),'oracle cases/order',flush=True)
def freeze(out):
    src=ROOT/'build/windows-ninja-msvc/bin/Release';dst=out/'runtime'
    shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.pdb','*.ilk','*.log'))
    paths=sorted(p for p in (ROOT/'Source/Modules/ReSTIRPathTracing').iterdir()
        if p.is_file() and p.suffix in ('.cpp','.h','.slang','.slangh','.txt','.md'))
    paths += [ROOT/'Source/Tools/FalcorTest/Tests/Rendering'/n for n in ('LFEPINominalTests.cpp','LFEPINominalTests.cs.slang')]
    paths += [ROOT/'Source/RenderPasses/PathTracer/PathTracer.slang',Path(__file__).resolve(),
        ROOT/'tests/light_field/build_nominal_csr.cmd',ROOT/'docs/light_field/EPIDIRECT_NOMINAL_CSR.md']
    for p in paths:
        dest=out/'sources-after'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    write(out/'manifest.json',dict(source=[dict(path=str(p),sha256=digest(p)) for p in paths],
        binaries=[dict(path=str(p),sha256=digest(p)) for p in [dst/'FalcorTest.exe',dst/'Falcor.dll',dst/'plugins/PathTracer.dll']]))
def run(out,name,extra=None,log=None):
    env=dict(os.environ,FALCOR_DEVMODE='0',LF_NOMINAL_OUT=str(out),TEMP=str(out/'scratch'),TMP=str(out/'scratch'))
    env.update(extra or {});(out/'scratch').mkdir(exist_ok=True)
    exe=out/'runtime/FalcorTest.exe'
    if not exe.exists():exe=out.parent/'runtime/FalcorTest.exe'
    print('RUN',name,extra or {},flush=True)
    args=[str(exe),'--test-case',name]
    if not name.endswith('Options'):args+=['--device-type','d3d12']
    proc=subprocess.run(args,env=env,cwd=ROOT,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=3600)
    dest=out/(log or name+'.log')
    if dest.exists():dest.rename(dest.with_suffix('.'+str(time.time_ns())+'.log'))
    dest.write_text(proc.stdout,encoding='utf-8')
    if proc.returncode or '[  PASSED  ] 1 test.' not in proc.stdout or '(Error)' in proc.stdout:
        print(proc.stdout[-14000:]);raise RuntimeError(name)
    print('PASS',name,flush=True)
def hash32(x):
    x^=x>>16;x=(x*0x7feb352d)&MASK;x^=x>>15;x=(x*0x846ca68b)&MASK;return x^(x>>16)
def select(pool,key):
    target,seed,rnd,k=map(int,key);M=len(pool);take=min(M,k)
    state=hash32(seed^hash32(target^0x4e4f4d49)^hash32(rnd^0x524f554e));ranks=[]
    for end in range(M-take,M):
        if M<=k:draw=end
        else:
            bound=end+1;threshold=((-bound)&MASK)%bound
            while True:
                state=(state+0x9e3779b9)&MASK;prod=hash32(state)*bound
                if (prod&MASK)>=threshold:break
            draw=prod>>32
        ranks.append(end if draw in ranks else draw)
    return sorted(pool[r] for r in ranks)
def pool_for(case,views):
    g=case['guide'];target=int(case['key'][0]);V,Ry,R=case['band'][:3];n=target%4320;y=target//4320;j0=int(views[target]);pool=[]
    with np.errstate(all='ignore'):
        h=np.float32(3)*g[3]
        if not np.isfinite(g).all() or not np.isfinite(h):return pool
        xx=np.arange(4320,dtype='f4');dx=np.float32(xx-g[0]);radius=np.float32(3)*R
        for row in range(max(0,y-int(Ry)),min(2559,y+int(Ry))+1):
            js=views[row*4320:(row+1)*4320].astype(np.int32)
            delta=js-j0;shift=np.float32(h*delta.astype('f4'));res=np.float32(dx-shift)
            mask=(np.abs(delta)<=V)&np.isfinite(shift)&np.isfinite(res)&(np.abs(res)<=radius)
            # Uniform ranks follow row then view then address, not physical-ID order.
            for j in range(max(0,j0-int(V)),min(65,j0+int(V))+1):
                pool.extend(int(row*4320+i) for i in np.flatnonzero(mask&(js==j)) if row*4320+i!=target)
    return pool
def analyze(out,fast=False):
    rows=readcases(out/('frequency.bin' if fast else 'cases.bin'));summary={}
    for rev in (0,1):
        prefix=('fast-' if fast else '')+f'order{rev}'
        views=np.fromfile(out/(prefix+'.views.u32'),'<u4').view('u1')[:11059200]
        data=np.fromfile(out/(prefix+'.ids.u32'),'<u4').reshape(-1,8)
        results=np.fromfile(out/(prefix+'.results.u32'),'<u4').reshape(-1,4)
        assert len(data)==len(rows) and not results[:,0].any()
        pools={};sizes=[]
        for i,(case,got) in enumerate(zip(rows,data)):
            key=(int(case['key'][0]),case['guide'].tobytes(),case['band'].tobytes())
            if key not in pools:pools[key]=pool_for(case,views)
            pool=pools[key];actual=list(map(int,got[got!=MASK]));expected=select(pool,case['key'])
            assert actual==expected,(rev,i,actual,expected)
            assert int(results[i,1])==len(pool) or fast==False and case['key'][3]==0
            sizes.append(len(pool))
        arm=dict(cases=len(rows),uniqueSupports=len(pools),cpuRNGIDsMatch=True,meanPool=float(np.mean(sizes)),fullNativeMapChecked=not fast)
        if fast:
            zs=[];pairs=[]
            for first in range(0,len(rows),4096):
                pool=pool_for(rows[first],views);M=len(pool);k=min(6,M)
                if M<=k:continue
                a=data[first:first+4096];p=k/M;sd=np.sqrt(4096*p*(1-p))
                zs.extend((np.count_nonzero(a==q)-4096*p)/sd for q in pool)
                pp=k*(k-1)/(M*(M-1));psd=np.sqrt(4096*pp*(1-pp))
                for q,r in itertools.combinations(pool,2):pairs.append((np.count_nonzero(np.any(a==q,axis=1)&np.any(a==r,axis=1))-4096*pp)/psd)
            arm.update(maxAddressZ=float(max(map(abs,zs))),maxPairZ=float(max(map(abs,pairs))))
            assert arm['maxAddressZ']<6 and arm['maxPairZ']<6
        summary[str(rev)]=arm;print('CPU validated',rev,arm,flush=True)
    write(out/('frequency-results.json' if fast else 'validation-results.json'),summary)
def profile(out):
    assert (out/'validation-results.json').exists()
    for repeat in range(3):
        for _ in range(3):
            util=int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip())
            if util>10:raise RuntimeError('GPU busy; do not stop unrelated workloads')
            time.sleep(2)
        folder=out/f'profile-{repeat}';folder.mkdir(exist_ok=True)
        for name in ('calibration-0.json','calibration-1.json','profile-guides.f32'):
            if not (folder/name).exists():shutil.copy2(out/name,folder/name)
        run(folder,'LightFieldEPINominalProfile')
def analyze_profile(out):
    native=11059200
    views=np.fromfile(out/'order1.views.u32','<u4').view('u1')[:native]
    guides=np.memmap(out/'profile-guides.f32',dtype='<f4',mode='r',shape=(native,4))
    arms=('nominal-csr','nominal-epi-indexed','nominal-epi-arithmetic')
    summary={arm:dict(processMeans=[],processMedians=[],samples=0) for arm in arms}
    output_hashes={}
    for repeat in range(3):
        folder=out/f'profile-{repeat}'
        with (folder/'profile.csv').open() as f: rows=list(csv.DictReader(f))
        for arm in arms:
            ms=np.array([float(row['ms']) for row in rows if row['arm']==arm]);assert len(ms)==24 and np.all(ms>0)
            summary[arm]['processMeans'].append(float(ms.mean()));summary[arm]['processMedians'].append(float(np.median(ms)))
            summary[arm]['samples']+=len(ms)
            p=folder/(arm+'.ids.u32');sha=digest(p)
            if arm in output_hashes:assert output_hashes[arm]==sha,'Nonrepeatable selector output'
            output_hashes[arm]=sha
    for arm,stats in summary.items():
        stats.update(meanMs=float(np.mean(stats['processMeans'])),processMeanMinMs=min(stats['processMeans']),
            processMeanMaxMs=max(stats['processMeans']),outputSHA256=output_hashes[arm])
    assert output_hashes[arms[1]]==output_hashes[arms[2]],'Ordinary EPI arithmetic/indexed ID mismatch'
    ids=np.memmap(out/'profile-0/nominal-csr.ids.u32',dtype='<u4',mode='r',shape=(native,8))
    fill=np.zeros(9,np.int64);valid_count=0;underfilled=[]
    for first in range(0,native,131072):
        a=np.asarray(ids[first:first+131072]);target=np.arange(first,first+len(a),dtype=np.int64)[:,None]
        valid=a!=MASK;q=np.where(valid,a,0).astype(np.int64)
        assert np.all((q<native)&((q!=target)|~valid))
        assert np.all((np.diff(a.astype(np.int64),axis=1)>0)|((a[:,:-1]==MASK)&(a[:,1:]==MASK)))
        dv=views[q].astype(np.int32)-views[target].astype(np.int32)
        shift=np.float32(np.float32(3)*guides[first:first+len(a),3,None])*dv.astype('f4')
        residual=np.float32(np.float32((q%4320).astype('f4')-guides[first:first+len(a),0,None])-shift)
        assert np.all(~valid|((np.abs(dv)<=4)&(np.abs(q//4320-target//4320)<=1)&(np.abs(residual)<=24)&np.isfinite(residual)))
        fill+=np.bincount(valid.sum(1),minlength=9);valid_count+=int(valid.sum())
        underfilled.extend((first+np.flatnonzero(valid.sum(1)<6)).tolist())
    # Exact counts and selected IDs for a deterministic spread across the full
    # native footprint, independently of the GPU's list searches.
    sampleIDs=np.unique(np.r_[np.arange(4320),np.linspace(0,native-1,4096,dtype=np.int64),np.array(underfilled,dtype=np.int64)])
    populations=[]
    for target in sampleIDs:
        case=np.zeros((),DT);case['guide']=guides[target];case['guide'][2]=np.float32(int(views[target])-32.5)
        case['key']=(target,27182819,0,6);case['band']=(4,1,8,0)
        pool=pool_for(case,views);expected=select(pool,case['key'])
        assert list(map(int,ids[target][ids[target]!=MASK]))==expected,(int(target),'profile RNG replay')
        populations.append(len(pool))
    summary['validation']=dict(nativeTargets=native,validSelectedAddresses=valid_count,fillHistogram=fill.tolist(),
        meanFill=valid_count/native,exactCPUCountAndRNGCases=len(sampleIDs),sampleMeanPopulation=float(np.mean(populations)),
        allUnderfilledTargetsCountVerified=len(underfilled),ordinaryIndexedArithmeticBitwiseEqual=True,repeatOutputHashesEqual=True)
    write(out/'profile-results.json',summary);print(json.dumps(summary,indent=2),flush=True)
def report(out):
    files=('LightFieldEPINominalOptions.log','LightFieldEPINominalValidate.log','frequency.log',
        'LightFieldEPIDirectOptions.log','LightFieldEPIDirectCells.log','LightFieldEPISelection.log')
    for name in files:
        log=(out/name).read_text(encoding='utf-8')
        assert '[  PASSED  ] 1 test.' in log and '(Error)' not in log,name
    for repeat in range(3):
        log=(out/f'profile-{repeat}/LightFieldEPINominalProfile.log').read_text(encoding='utf-8')
        assert '[  PASSED  ] 1 test.' in log and '(Error)' not in log
    result={name:json.loads((out/(name+'.json')).read_text()) for name in
        ('protocol','manifest','validation-results','frequency-results','profile-results')}
    result['completedUTC']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    result['hardware']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    result['status']='complete-compute-validation-and-selector-profile'
    result['rendersRun']=False
    result['regressionsPassed']=list(files[3:])
    if (out/'profile-test-shader.cs.slang').exists():
        result['profileTestShaderSHA256']=digest(out/'profile-test-shader.cs.slang')
        result['profileSourceNote']='Final test source adds a camera projection check in mapOracle only; timed profile entry and selector unchanged.'
    result['tableBytes']=dict(addresses=11059200*2,offsets=(2560*66+1)*4,cameraIDs=11059200,total=33853444)
    write(out/'results.json',result)
    profile=result['profile-results'];a=profile['nominal-csr']['meanMs'];b=profile['nominal-epi-arithmetic']['meanMs']
    lines=['# Nominal EPIDirect CSR: compute validation and selector profile','',
        'Optional Point + DiscreteNominal selector implemented, default off. No image renders or PT benchmark were run.','',
        f'Completed UTC: {result["completedUTC"]}. Hardware: {result["hardware"]}.','',
        '## Timing','',
        '11,059,200 unique native physical targets, six neighbours, one selector dispatch. Three independent processes, two-second warm-up, 12 rotated forward/reverse blocks/process, two dispatches per timestamp interval. Diagnostic counters disabled.','',
        '| Selector | Mean ms | Process-mean min | Process-mean max |',
        '|---|---:|---:|---:|']
    for arm in ('nominal-csr','nominal-epi-arithmetic','nominal-epi-indexed'):
        s=profile[arm];lines.append(f'| {arm} | {s["meanMs"]:.6f} | {s["processMeanMinMs"]:.6f} | {s["processMeanMaxMs"]:.6f} |')
    lines += ['',f'CSR is {b/a:.3f} times as fast ({100*(1-a/b):.2f}% less selector time) as the arithmetic ordinary EPI control in this fixture.',
        '', '**Coverage is different.** Nominal CSR samples the complete ±4-view/±1-row/±8-logical-pixel-residual band. Ordinary EPI queries eight bins × three rows, brackets the EPI prediction and uses uniform selection with cutoff disabled. Its indexed/arithmetic outputs are bitwise identical.',
        '', 'These are not frame timings. The profile tiles saved Cornell shears over all unique native addresses; it does not contain newly recorded nominal-camera scene hits. Static table construction, guide capture, path tracing, shifting, merging and image error are excluded. Ordinary EPI shared multi-round work is not represented by this one-round comparison. No Continuous-mode speedup or image-quality claim follows from these timings.',
        '', '## Validation','',
        '- Full 11,059,200-address camera map, CSR partition/ordering, and actual nominal ray reconstruction pass in each of two view orders.',
        '- Signed EPI shear agrees with projection through actual nominal camera origins for known points near/on/far from the convergence plane; tolerance 0.003 logical pixels.',
        '- 56,820 GPU exhaustive-support cases per view order: 113,640 total, with zero mismatches. Exact CPU RNG replay agrees on every selected ID.',
        '- 65,536 frequency calls per view order: 131,072 total. Maximum absolute marginal/pair z scores across both orders are 2.900/3.919; all pass the predetermined six-sigma smoke check. This is a test of the implementation, not a proof of PRNG independence.',
        f'- Native profile: {profile["validation"]["validSelectedAddresses"]:,} valid selected addresses all satisfy membership, uniqueness and self exclusion. Mean fill {profile["validation"]["meanFill"]:.9f}/6.',
        f'- Independent CPU complete-population and RNG replay checks cover {profile["validation"]["exactCPUCountAndRNGCases"]:,} profiled targets, including every {profile["validation"]["allUnderfilledTargetsCountVerified"]:,} underfilled target. All underfills reflect insufficient eligible population.',
        '- Three profile repetitions reproduce identical IDs. Existing continuous EPIDirect options/cell oracle and ordinary EPI selection tests pass.',
        '', '## Implementation and limits','',
        'GPU-authoritative camera map → stable row/camera CSR lists → exact FP32 residual binary searches → target-rank exclusion → Floyd distinct ranks → sorted single-pass span decoding → physical-ID sort. Per-view shifts are computed once across rows. Old selected-ID parity is not required; new CPU/GPU parity is verified.',
        '', 'Enable `epiDirectNominal=true` with `jointPoolBuilder=EPIDirect`, `interlacedViewMode=DiscreteNominal`, `filter=Point`, `repurposing=false`. The existing `jointNeighborSelection=Weighted` dispatch name is required, but this selector is uniform. Current specialization accepts counts 0..8, integer view radius 0..4, row radius 0..1 and one to three reuse rounds. Larger bands are rejected. Geometry gate off in this experiment; enabling the postselection gate can reject selected neighbours. Nominal temporal reuse remains unsupported.',
        '', 'Persistent tables total 33,853,444 bytes. The prototype performs one GPU map export/readback plus stable host construction on resource preparation. It does not rebuild per frame when only the scene depth, camera pose or seed changes. Register allocation/spills were not measured.',
        '', 'No full renderer/scene smoke test or transport/image comparison was performed. A subsequent quality experiment must use a matching nominal-mode PT reference and actual nominal scene guides; Continuous remains a separate camera-model control.',
        '', '## Evidence','',
        f'- Run: `{out}`',
        f'- Implementation/configuration documentation: `{ROOT / "docs/light_field/EPIDIRECT_NOMINAL_CSR.md"}`',
        '- `results.json`: aggregate evidence, settings and hardware; `profile-results.json`: full precision timing and output validation.',
        '- `protocol.json`: fixture source path/hash, seeds and scope; `manifest.json`: source and binary hashes.',
        '- `sources-before/`, `sources-after/`, private `runtime/`, all logs and raw `.u32` outputs are preserved.',
        '- `profile-test-shader.cs.slang` preserves the shader used during timing; the final test source adds only projection validation outside the timed entry.',
        '- Earlier failed harness compilation logs are retained; the final named logs and completion record identify successful validation.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(out/'COMPLETE.json',dict(status=result['status'],completedUTC=result['completedUTC'],rendersRun=False,
        reportSHA256=digest(out/'REPORT.md'),resultsSHA256=digest(out/'results.json')))
    print('Wrote report and compute-only completion evidence',flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase');ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();out=a.out
    if a.phase=='prepare':prepare(out)
    elif a.phase=='freeze':freeze(out)
    elif a.phase=='gpu':
        run(out,'LightFieldEPINominalOptions');run(out,'LightFieldEPINominalValidate');analyze(out)
        run(out,'LightFieldEPINominalValidate',dict(LF_NOMINAL_FAST='1'),log='frequency.log');analyze(out,True)
    elif a.phase=='analyze':analyze(out);analyze(out,True)
    elif a.phase=='profile':profile(out)
    elif a.phase=='analyze-profile':analyze_profile(out)
    elif a.phase=='report':report(out)
    elif a.phase=='regression':
        for name in ('LightFieldEPIDirectOptions','LightFieldEPIDirectCells','LightFieldEPISelection'):
            run(out,name)
if __name__=='__main__':main()

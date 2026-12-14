"""Wide EPIDirect validation only. Never launches Mogwai or renders a scene."""
from pathlib import Path
import argparse, datetime, json, shutil, struct, subprocess, os
import numpy as np
import validate_epi_nominal_csr as base

ROOT=base.ROOT
OLD=Path('D:/Falcor9-Benchmarks/epi-direct-nominal-rank-tiles/20261112T032014229687Z')
NOM=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-nominal-csr/20261112T014951474342Z/ssa/diagnostic/samples.json')
CONT=Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-race-vs-epidirect/20261105T142220934310Z/epidirect/diagnostic/samples.json')

def recorded(path):
    meta=json.loads(path.read_text())[0]['neighbors']
    source=Path(meta['path']+'.epi-guide.f32')
    guides=np.fromfile(source,'<f4').reshape(-1,4)
    assert len(guides)==meta['sampleCount']
    ids=np.arange(len(guides),dtype=np.uint32)*meta['sampleStride']
    return guides,ids,dict(path=str(source),sha256=base.digest(source),samples=len(guides))

def prepare(out):
    assert out.drive.upper()=='D:' and out.exists()
    for rev in (0,1):shutil.copy2(OLD/f'calibration-{rev}.json',out)
    guides,ids,nominalSource=recorded(NOM)
    rows=[(g,(int(i),27182819,2,6),(16,20,1/3,0)) for g,i in zip(guides,ids)]
    # Repeated actual guides test seed/round keys without changing the geometry.
    for index in np.linspace(0,len(guides)-1,32,dtype=int):
        for seed,rnd in ((100000,0),(100000,1),(100000,2),(27182819,0),(27182819,1)):
            rows.append((guides[index],(int(ids[index]),seed,rnd,6),(16,20,1/3,0)))
    hs=np.array([-128,-8,0,8,128,.1,-.1,1/3,1e20,-1e20,np.finfo('f4').max,
                 -np.finfo('f4').max,np.nextafter(np.float32(0),np.float32(1)),np.inf,np.nan],'<f4')
    targets=[0,1,4319,4320,4321,11059199,11054880,5531759]
    for target in targets:
        for ix,h in enumerate(hs):
            for cap in (0,1,3,6,8):
                n=np.float32(target%4320)
                if ix%3==1:n=np.nextafter(n,np.float32(np.inf))
                if ix%3==2:n=np.nextafter(n,np.float32(-np.inf))
                V=(0,4,5,16)[ix%4];Ry=(0,1,2,20)[(ix+cap)%4];R=(0,1/3,8)[(ix+cap)%3]
                rows.append(((n,target//4320,0,np.float32(h/np.float32(3))),
                             (target,100000,cap%3,cap),(V,Ry,R,0)))
    base.savecases(out/'cases.bin',rows)
    freq=[]
    for index in np.linspace(0,len(guides)-1,8,dtype=int):
        for seed in range(4096):freq.append((guides[index],(int(ids[index]),seed+100000,seed%3,6),(16,20,1/3,0)))
    base.savecases(out/'frequency.bin',freq)
    old=base.readcases(OLD/'cases.bin');indices=np.unique(np.linspace(0,len(old)-1,4096,dtype=int))
    for name in ('narrow','streamed-narrow'):
        folder=out/name;folder.mkdir(exist_ok=True)
        for rev in (0,1):shutil.copy2(out/f'calibration-{rev}.json',folder)
        base.savecases(folder/'frequency.bin',old[indices])
    np.save(out/'narrow-indices.npy',indices)
    cg,ci,continuousSource=recorded(CONT)
    valid=np.isfinite(cg).all(1)
    continuous=[(g,(int(i),27182819,2,1)) for g,i in zip(cg[valid],ci[valid])]
    for target in targets:
        for h in (-128,-8,0,.1,8,128):
            continuous.append(((target%4320,target//4320,0,h/3),(target,100000,1,1)))
    with (out/'continuous.bin').open('wb') as f:
        f.write(struct.pack('<4I',1440,2560,len(continuous),6))
        for g,key in continuous:f.write(struct.pack('<4f4I',*g,*key))
    base.write(out/'protocol.json',dict(scope=__doc__,rendering=False,timingBenchmark=False,
        intendedBand=dict(viewRadius=16,rowRadius=20,rowsIncludingCenter=41,residualPixels=1/3,residualSubpixels=1),
        requestedNeighbors=6,nominalCasesPerOrder=len(rows),continuousCasesPerOrder=len(continuous),
        nominalGuideSource=nominalSource,continuousGuideSource=continuousSource,narrowParitySource=str(OLD),
        note='Saved original-order scene guides are also replayed under reversed mapping as numerical fixtures; no new reverse-order scene hits.',
        frequencyCasesPerOrder=len(freq),nominalOracle='GPU literal full rows plus independent CPU support and exact RNG',
        continuousOracle='GPU literal full rows plus selected IDs vs original forward enumeration',
        hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip()))
    print('Prepared',len(rows),'nominal and',len(continuous),'continuous cases/order',flush=True)

def freeze(out):
    base.freeze(out)
    paths=[Path(__file__),ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cpp',
           ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cs.slang',
           ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LightFieldTests.cpp']
    manifest=json.loads((out/'manifest.json').read_text())
    for p in paths:
        dest=out/'sources-after'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
        manifest['source'].append(dict(path=str(p),sha256=base.digest(p)))
    base.write(out/'manifest.json',manifest)

def tests(out):
    for name in ('LightFieldEPIDirectOptions','LightFieldEPINominalOptions'):base.run(out,name)
    base.run(out,'LightFieldEPINominalValidate',dict(LF_NOMINAL_TILES='1',LF_NOMINAL_STREAMED='1'))
    base.run(out,'LightFieldEPIDirectWide')
    for name in ('narrow','streamed-narrow'):
        env=dict(LF_NOMINAL_TILES='1',LF_NOMINAL_FAST='1')
        if name=='streamed-narrow':env['LF_NOMINAL_STREAMED']='1'
        base.run(out/name,'LightFieldEPINominalValidate',env)
    base.run(out,'LightFieldEPINominalValidate',dict(LF_NOMINAL_TILES='1',LF_NOMINAL_STREAMED='1',LF_NOMINAL_FAST='1'),log='frequency.log')

def gpu_pool(case,views):
    """Independent literal full-row CPU oracle for the compiled D3D12 FP32 model.

    D3D12 arithmetic flushes denormal operands/results to zero. NumPy normally
    preserves them: explicitly model that at each staged arithmetic operation,
    including the nextafter(0,-inf) guide fixture at a zero-width band.
    """
    def ftz(x):
        a=np.asarray(x,dtype='f4')
        return np.where(np.abs(a)<np.finfo('f4').tiny,np.copysign(np.float32(0),a),a).astype('f4')
    g=case['guide'];target=int(case['key'][0]);V,Ry,R=case['band'][:3]
    y=target//4320;j0=int(views[target]);pool=[]
    with np.errstate(all='ignore'):
        h=ftz(np.float32(3)*ftz(g[3]))
        if not np.isfinite(g).all() or not np.isfinite(h):return pool
        dx=ftz(np.arange(4320,dtype='f4')-ftz(g[0]));radius=ftz(np.float32(3)*ftz(R))
        for row in range(max(0,y-int(Ry)),min(2559,y+int(Ry))+1):
            js=views[row*4320:(row+1)*4320].astype(np.int32);delta=js-j0
            shift=ftz(h*delta.astype('f4'));res=ftz(dx-shift)
            mask=(np.abs(delta)<=V)&np.isfinite(shift)&np.isfinite(res)&(np.abs(res)<=radius)
            ns=np.flatnonzero(mask);ns=ns[np.argsort(js[ns],kind='stable')]
            pool.extend(int(row*4320+n) for n in ns if row*4320+n!=target)
    return pool

def analyze(out):
    base.pool_for=gpu_pool
    base.analyze(out);base.analyze(out,True)
    indices=np.load(out/'narrow-indices.npy');summary={}
    for rev in (0,1):
        expected=np.fromfile(OLD/f'validation-tiles/order{rev}.ids.u32','<u4').reshape(-1,8)[indices]
        for name in ('narrow','streamed-narrow'):
            got=np.fromfile(out/name/f'fast-order{rev}.ids.u32','<u4').reshape(-1,8)
            assert np.array_equal(got,expected),(name,rev,'narrow selected-ID regression')
        enum=np.fromfile(out/f'continuous-order{rev}.enum.u32','<u4').reshape(-1,16)
        cells=np.fromfile(out/f'continuous-order{rev}.cells.u32','<u4').reshape(-1,16)
        support=np.fromfile(out/f'continuous-order{rev}.support.u32','<u4').reshape(-1,4)
        assert np.array_equal(enum[:,:8],cells[:,:8]),'Continuous IDs changed'
        assert np.array_equal(enum[:,13:],cells[:,13:]),'Continuous counts/hash changed'
        assert not support[:,[0,3]].any() and np.array_equal(support[:,1],support[:,2])
        assert np.array_equal(support[:,1],cells[:,13])
        assert np.array_equal(np.minimum(6,support[:,1]),cells[:,14])
        summary[str(rev)]=dict(cases=len(cells),supportMismatches=0,selectedIDsBitwiseEqual=True,
            meanPopulation=float(support[:,1].mean()),meanFill=float(cells[:,14].mean()),
            narrowSelectedIDComparisonsPerPath=len(expected))
    base.write(out/'continuous-and-parity-results.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

def report(out):
    logs=[out/(name+'.log') for name in ('LightFieldEPIDirectOptions','LightFieldEPINominalOptions',
        'LightFieldEPINominalValidate','LightFieldEPIDirectWide','frequency')]
    logs += [out/n/'LightFieldEPINominalValidate.log' for n in ('narrow','streamed-narrow')]
    for path in logs:
        text=path.read_text();assert '[  PASSED  ] 1 test.' in text and '(Error)' not in text,path
    data={name:json.loads((out/(name+'.json')).read_text()) for name in
        ('protocol','validation-results','frequency-results','continuous-and-parity-results')}
    actual={}
    for rev in (0,1):
        r=np.fromfile(out/f'order{rev}.results.u32','<u4').reshape(-1,4)[:4095]
        c=np.fromfile(out/f'continuous-order{rev}.support.u32','<u4').reshape(-1,4)[:4095]
        actual[str(rev)]=dict(nominal=dict(meanPopulation=float(r[:,1].mean()),meanFill=float(r[:,2].mean()),
            minimumPopulation=int(r[:,1].min()),underfilled=int(np.count_nonzero(r[:,2]<6))),
            continuous=dict(meanPopulation=float(c[:,1].mean()),meanFill=float(np.minimum(6,c[:,1]).mean()),
            minimumPopulation=int(c[:,1].min()),underfilled=int(np.count_nonzero(c[:,1]<6))))
    data['recordedGuideStats']=actual
    case=base.readcases(out/'cases.bin')[4266]
    views=np.fromfile(out/'order0.views.u32','<u4').view('u1')[:11059200]
    data['denormalBoundaryCase']=dict(caseIndex=4266,guideBits=case['guide'].view('<u4').tolist(),
        key=case['key'].tolist(),band=case['band'].tolist(),gpuModelPopulation=len(gpu_pool(case,views)),
        explanation='NumPy gradual underflow rejected a zero-residual boundary accepted by compiled GPU flush-to-zero arithmetic. CPU oracle now explicitly models operand/result flushing. No shader change was needed.')
    finalPaths=[Path(__file__),ROOT/'docs/light_field/EPIDIRECT_NOMINAL_RANK_TILES.md']
    manifest=json.loads((out/'manifest.json').read_text())
    # Verify the executed code did not change after freezing the runtime.
    for entry in manifest['source']:
        if Path(entry['path']) not in finalPaths:assert base.digest(Path(entry['path']))==entry['sha256'],entry['path']
    for p in finalPaths:
        dst=out/'sources-after'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    manifest['finalDocumentationAndController']=[dict(path=str(p),sha256=base.digest(p)) for p in finalPaths]
    manifest['source']=[entry for entry in manifest['source'] if Path(entry['path']) not in finalPaths]
    manifest['source']+=manifest['finalDocumentationAndController']
    base.write(out/'final-manifest.json',manifest)
    data.update(status='complete-compute-validation',rendersRun=False,timingBenchmarkRun=False,
        completedUTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
    base.write(out/'results.json',data)
    lines=['# Wide-band EPIDirect implementation and validation','',
        'Completed implementation and compute-only validation. **No scene renders, frame timing, image-error scoring or matched-PT benchmark were run.**','',
        '## Supported request','',
        'Native Go 1440 x 2560; point sampling; +/-16 view units; +/-20 rows (41 rows including the target); horizontal EPI residual <= one physical subpixel (1/3 logical pixel). SSA remains S6 -> S6 -> A6, one initial tree. No transport or shading policy changed.','',
        '- Continuous optimized EPIDirect: row-radius limit extended from 8 to 20; existing certified enumeration is unchanged.',
        '- DiscreteNominal rank tiles: integer view radius up to 16, row radius up to 20. Wider settings automatically compile the streamed path.',
        '- Original small rank-tile specialization remains active for V<=4 and Ry<=1. CSR without rank tiles retains those old limits.',
        '- No changes to persistent rank-tile tables or their memory size. Other Continuous selectors retain row radius <=8.','',
        '## Streamed algorithm','',
        'Compute exact column cuts once per view; count row/view slices using rank tiles; remember and omit the target rank; draw distinct uniform Floyd ranks; sort and decode them together during a second group traversal; sort the physical output addresses. Individual members are not enumerated.','',
        'At most 33 packed cut words are stored instead of 1,353 span words. This is 132 versus 5,412 source-level bytes for that array alone, excluding metadata/ranks/outputs. It is not a measurement of shader registers or occupancy. Up to 1,353 row/view groups are visited in the count pass and revisited until decoding completes. Performance at the wider band remains unmeasured.','',
        '## Validation','',
        '| Check | Scope | Result |','|---|---:|---|',
        '| Release build and host option guards | FalcorTest + PathTracer | Passed |',
        '| Authoritative nominal map/ray and CSR coverage/order | 22,118,400 targets, both view orders | Zero failures |',
        '| Wide nominal full-row GPU oracle + independent CPU support/RNG | 9,710 cases | Exact membership, count, fill, uniqueness and selected-ID agreement |',
        '| Wide Continuous literal full-row GPU support oracle | 8,286 cases | Zero missing/extra memberships or duplicate period ownership |',
        '| Wide Continuous optimized vs original forward enumeration | 8,286 cases | Selected IDs bitwise identical; population/hash/fill identical |',
        '| Old narrow-band IDs vs saved pre-change outputs | 8,192 cases per path | Bitwise identical for both small and streamed paths |',
        '| Uniform frequency and independent CPU RNG replay | 65,536 selection trials, both view orders | Passed address/pair checks; exact CPU/GPU IDs |','',
        'Nominal fixtures include all 4,095 saved Cornell guides, varied seed/round keys, capacities 0/1/3/6/8, zero-width and narrow bands, panel edges, both signs of disparity, near-integer guides, nonfinite values and subnormals. Continuous fixtures use all 4,095 saved Cornell guides plus 48 finite synthetic boundary cases per view order. These finite tests do not prove every possible floating-point input.','',
        'Worst absolute standardized frequency deviation: address 3.026, pair 3.923 (acceptance threshold 6). Tests use 4,096 seeds for each of eight populations in each view order.','',
        'The first independent CPU comparison exposed a numerical-model difference in an artificial nextafter(0,-infinity) guide at zero residual width. The compiled GPU accepts after denormal flushing; NumPy gradual underflow did not. Explicit operand/result flushing in the CPU oracle resolves this, with no production shader changes. Both GPU support oracles already agreed. The initial build also caught and resolved a test-only shadowed local-variable warning.','',
        '## Evidence and reproducibility','',
        'Run: `'+str(out)+'`. `protocol.json` records guide paths/hashes, calibration and finite test scope; `manifest.json` and `final-manifest.json` record frozen source/binary hashes. Saved sources, fixtures, GPU outputs, test logs and CPU result JSON are retained.','',
        'Nominal source: `'+str(NOM)+'`.','Continuous source: `'+str(CONT)+'`.','',
        'Original-order saved guides are also replayed under the opposite view mapping as numerical fixtures. Those are not new scene hits for the reversed camera. Counts from the two camera models are not image-quality comparisons. No PT reference is required for address validation; later image scoring requires each model\'s matching reference.','',
        'Controller: `'+str(Path(__file__).resolve())+'`; stages: prepare, freeze, tests, analyze, report. All new large output belongs on D:.','',
        '## Configuration changes for the later render','',
        'Common selector fields:','```python',
        'epiDirectViewRadius = 16.0','epiRowRadius = 20','epiDirectResidualRadius = 1.0 / 3.0','epiNeighbors = 6',
        'rounds = 3','epiDirectSpatialRounds = 2','spatialNeighbors = 6','randomDiskSampling = "SameViewTableR10"','```','',
        'Continuous: `interlacedViewMode="Continuous"`, `epiDirectCellEnumeration=true`, `epiDirectNominal=false`, `epiDirectNominalRankTiles=false`.','',
        'Discrete: `interlacedViewMode="DiscreteNominal"`, `epiDirectCellEnumeration=false`, `epiDirectNominal=true`, `epiDirectNominalRankTiles=true`.','',
        'Both retain `jointPoolBuilder="EPIDirect"`, Point filtering, `epiDirectRandomOrder=false`, `epiDirectEnumeration=false`, `epiDirectIntervalRanks=false`; S retains its existing gate and A is ungated. Existing lighting, target-function, bounce and baseline policies remain unchanged.','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    base.write(out/'completion.json',dict(status=data['status'],completedUTC=data['completedUTC'],rendersRun=False,
        report=str(out/'REPORT.md'),resultsSHA256=base.digest(out/'results.json')))
    print('Completed report:',out/'REPORT.md',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','freeze','tests','analyze','report'])
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();globals()[args.stage](args.out)

"""Exact nominal rank-tile validation and SSA performance/parity campaign."""
from pathlib import Path
import argparse, json, os, shutil, subprocess, time
import numpy as np
import validate_epi_nominal_csr as v
import investigate_nominal_ssa_slowdown as old
b=old.b
ROOT=v.ROOT
CSR=Path('D:/Falcor9-Benchmarks/epi-direct-nominal-csr/20261112T011747991924Z')
AUDIT=Path('D:/Falcor9-Benchmarks/cornell-nominal-ssa-slowdown-audit/20261112T021031991239Z')
NEW=old.NEW
ARMS=('csr','shared','tiles','continuous')
OUT=None

def prepare():
    if (OUT/'prepared.json').exists():return
    b.idle();assert shutil.disk_usage(OUT).free>12*2**30
    v.freeze(OUT)
    shutil.copy2(OUT/'manifest.json',OUT/'source-manifest.json')
    for name in ('cornell_box.pyscene','calibration.json'):
        shutil.copy2(NEW/name,OUT/name)
    shutil.copy2(AUDIT/'worker.py',OUT/'worker.py')
    material='shaders/Rendering/Materials/StandardMaterialInstance.slang'
    shutil.copy2(NEW/'runtime'/material,OUT/'runtime'/material)
    shutil.copytree(OUT/'runtime',OUT/'runtime-shared',ignore=b.IGNORE)
    p=OUT/'runtime-shared/shaders/ReSTIRPathTracing/LFEPINominal.slang'
    p.write_text('#define LF_NOMINAL_SHARED_SEARCH 1\n'+p.read_text())
    for name in ('calibration-0.json','calibration-1.json','cases.bin','frequency.bin','profile-guides.f32'):
        shutil.copy2(CSR/name,OUT/name)
    metadata=b.read(NEW/'ssa/diagnostic/samples.json')[0]['neighbors']
    guides=np.fromfile(metadata['path']+'.epi-guide.f32','<f4').reshape(-1,4)
    cases=list(v.readcases(OUT/'cases.bin'))
    saved=len(cases)
    rows=[]
    for i,g in enumerate(guides):
        for rnd in range(3):
            for seed in (27182819,27287548):
                rows.append((g,(i*metadata['sampleStride'],seed,rnd,6),(4,1,8,0)))
    extra=np.array(rows,dtype=v.DT)
    cases=np.concatenate((np.array(cases,dtype=v.DT),extra))
    with (OUT/'cases.bin').open('wb') as f:
        f.write(len(cases).to_bytes(4,'little'));cases.tofile(f)
    profile=np.memmap(OUT/'profile-guides.f32',dtype='<f4',mode='r+',shape=(11059200,4))
    for start in range(0,len(profile),262144):
        ids=np.arange(start,min(len(profile),start+262144))
        profile[start:start+len(ids),3]=guides[ids%len(guides),3]
    profile.flush();del profile
    b.write(OUT/'protocol.json',dict(scope=__doc__,fixed=b.read(NEW/'protocol.json'),
        reference='Existing matching nominal reference; no new PT/reference render',arms=ARMS,
        oracleCasesPerViewOrder=len(cases),originalCasesPerOrder=saved,actualNominalGuideCasesPerOrder=len(extra),
        timing='Three rotated independent processes; profiler OFF, 2s precondition,24warmup,16 fenced frames. Separate matched-seed profiles.',
        selectorProfile='11,059,200 unique targets with actual saved nominal Cornell shears tiled across panel; no full-scene guide capture. Three processes,12 rotated blocks,2 dispatches/interval.',
        parity='Eight saved quality seeds against original nominal images; sampled selected IDs all three rounds; GPU support/fill/uniqueness and original CSR selected-ID parity.',
        tableBytes=22978560,totalTableBytes=56832004,defaultEnabled=False))
    b.write(OUT/'manifest.json',dict(camera=b.read(NEW/'manifest.json')['camera'],source=b.read(OUT/'source-manifest.json'),
        runtimeHashes=b.hashes(OUT/'runtime'),sharedRuntimeHashes=b.hashes(OUT/'runtime-shared'),
        fixtureSource=str(CSR),nominalGuides=metadata['path']+'.epi-guide.f32',guideSHA256=b.sha(metadata['path']+'.epi-guide.f32'),
        workerSHA256=b.sha(OUT/'worker.py'),controllerSHA256=b.sha(__file__)))
    shutil.copy2(__file__,OUT/'controller.py')
    b.write(OUT/'prepared.json',dict(complete=True))

def validate():
    v.run(OUT,'LightFieldEPINominalOptions')
    v.run(OUT,'LightFieldEPINominalRankTiles',dict(LF_NOMINAL_TILES='1'))
    for arm in ('csr','tiles'):
        extra=dict(LF_NOMINAL_TILES='1') if arm=='tiles' else {}
        v.run(OUT,'LightFieldEPINominalValidate',extra,log=arm+'-validation.log')
        dest=OUT/('validation-'+arm);dest.mkdir(exist_ok=True)
        for rev in (0,1):
            for suffix in ('results.u32','ids.u32'):
                shutil.copy2(OUT/f'order{rev}.{suffix}',dest/f'order{rev}.{suffix}')
    rows=[]
    for rev in (0,1):
        for suffix in ('results.u32','ids.u32'):
            a=OUT/'validation-csr'/f'order{rev}.{suffix}';z=OUT/'validation-tiles'/f'order{rev}.{suffix}'
            assert b.sha(a)==b.sha(z),(rev,suffix)
        r=np.fromfile(OUT/f'order{rev}.results.u32','<u4').reshape(-1,4)
        rows.append(dict(order=rev,cases=len(r),failures=int(r[:,0].sum()),selectedIDsBitwise=True))
    # Existing validated CPU RNG fixture prefix remains identical, including pathological cases.
    original=b.read(OUT/'protocol.json')['originalCasesPerOrder']
    for rev in (0,1):
        a=np.fromfile(OUT/f'order{rev}.ids.u32','<u4').reshape(-1,8)[:original]
        z=np.fromfile(CSR/f'order{rev}.ids.u32','<u4').reshape(-1,8)
        assert np.array_equal(a,z)
    for name in ('LightFieldEPIDirectOptions','LightFieldEPIDirectCells','LightFieldEPISelection'):
        v.run(OUT,name)
    b.write(OUT/'validation.json',dict(complete=True,cases=rows,rankQueries=2*2560*66*4321,
        randomCutInputs=1048576,originalCPUValidatedIDsMatch=True,tableBytes=22978560))

def profile():
    assert b.read(OUT/'validation.json')['complete']
    results=[]
    for repeat in range(3):
        folder=OUT/f'selector-{repeat}';folder.mkdir(exist_ok=True)
        for name in ('calibration-0.json','calibration-1.json','profile-guides.f32'):
            if not (folder/name).exists():shutil.copy2(OUT/name,folder/name)
        v.run(folder,'LightFieldEPINominalProfile',dict(LF_NOMINAL_TILES='1',LF_NOMINAL_COMPARE='1'))
        a=np.memmap(folder/'nominal-csr.ids.u32',dtype='<u4',mode='r')
        for name in ('nominal-shared','nominal-tiles'):
            z=np.memmap(folder/(name+'.ids.u32'),dtype='<u4',mode='r')
            for start in range(0,len(a),1048576):assert np.array_equal(a[start:start+1048576],z[start:start+1048576])
            del z
        del a
        import csv
        data=list(csv.DictReader((folder/'profile.csv').open()))
        results.append({arm:float(np.mean([float(r['ms']) for r in data if r['arm']==arm])) for arm in ('nominal-csr','nominal-shared','nominal-tiles')})
        print('SELECTOR',repeat,results[-1],flush=True)
    b.write(OUT/'selector-results.json',dict(complete=True,processMeans=results,selectedIDsBitwise=True))

def config(arm,phase):
    old.OUT=OUT;c=old.config('current-continuous' if arm=='continuous' else 'current-nominal',phase)
    c['options']['lightFieldOptions']['epiDirectNominalRankTiles']=arm=='tiles'
    if phase=='quality':c['seeds']=old.prior.SEEDS if arm=='tiles' else [old.prior.SEEDS[0]]
    return c

def render():
    assert b.read(OUT/'validation.json')['complete']
    for i in range(3):
        for arm in ARMS[i:]+ARMS[:i]:
            dest=f'{arm}/timing-{i}'
            if not (OUT/dest/'completion.json').exists():
                b.idle();util=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True)
                assert float(util)<=10,'External GPU workload; leave it running and defer timing'
            print('RENDER',dest,flush=True)
            b.launch(dest,config(arm,'timing'),OUT/('runtime-shared' if arm=='shared' else 'runtime'))
    for arm in ARMS:
        for phase in ('profile','quality'):
            print('RENDER',arm,phase,flush=True)
            b.launch(f'{arm}/{phase}',config(arm,phase),OUT/('runtime-shared' if arm=='shared' else 'runtime'))
    c=config('tiles','quality');c['seeds']=[old.prior.SEEDS[0]]
    c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=4096,measureReuseSuccess=True)
    b.launch('tiles/diagnostic',c,OUT/'runtime')
    analyze()

def analyze():
    old.prior.band.OUT=OUT
    result={}
    for arm in ARMS:
        values=[float(np.median(b.read(OUT/arm/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)]
        wall=b.read(OUT/arm/'profile/wall-times.json');samples=b.read(OUT/arm/'quality/samples.json')
        folder=old.OLD/'epidirect/quality' if arm=='continuous' else NEW/'ssa/quality'
        original=b.read(folder/'samples.json');parity=[]
        for row,z in zip(samples,original):
            assert row['seed']==z['seed']
            a=b.rgb(OUT/arm/'quality'/row['image']);ref=b.rgb(folder/z['image'])
            parity.append(dict(seed=row['seed'],bitwise=bool(np.array_equal(a.view('u4'),ref.view('u4'))),maxAbsDifference=float(np.max(abs(a-ref)))))
        assert all(x['bitwise'] for x in parity),(arm,parity)
        result[arm]=dict(frameMs=float(np.median(values)),processMedians=values,roundProfile=old.prior.band.stages(arm),imageParity=parity,
            profilerWall=dict(beforeMs=float(np.median(wall['beforeMs'])),duringMs=float(np.median(wall['profiledMs'][1:])),afterMs=float(np.median(wall['afterMs']))))
    new=b.read(OUT/'tiles/diagnostic/samples.json')[0]['neighbors'];prior=b.read(NEW/'ssa/diagnostic/samples.json')[0]['neighbors']
    assert b.sha(new['path'])==b.sha(prior['path'])
    result['neighborParity']=dict(bitwise=True,new=new['path'],prior=prior['path'])
    b.write(OUT/'results.json',result)
    b.write(OUT/'render-completion.json',dict(complete=True,allImagesBitwise=True,neighborIDsBitwise=True))
    print(json.dumps(result,indent=2),flush=True)

def report():
    assert b.read(OUT/'render-completion.json')['complete']
    assert b.read(OUT/'guard-tests/completion.json')['complete']
    r=b.read(OUT/'results.json');sel=b.read(OUT/'selector-results.json');valid=b.read(OUT/'validation.json')
    source=b.read(NEW/'results.json')['arms']['ssa']
    reference=b.read(NEW/'reference.json');assert b.sha(reference['path'])==reference['sha256']
    ref=np.load(reference['path']);perSeed=[]
    for sample in b.read(OUT/'tiles/quality/samples.json'):
        im=b.rgb(OUT/'tiles/quality'/sample['image']).astype('f8')
        score=old.prior.score(im,ref);score['seed']=sample['seed'];perSeed.append(score)
    assert len(perSeed)==8
    for a,z in zip(perSeed,source['perSeed']):
        assert a['seed']==z['seed']
        for k in ('RMSE','relRMSE','MAPE'):assert a[k]==z[k],(k,a[k],z[k])
    errors={}
    for k in ('RMSE','relRMSE','MAPE'):
        x=np.array([s[k] for s in perSeed]);errors[k]=dict(mean=float(x.mean()),std=float(x.std(ddof=1)),bootstrap95=source['errors'][k]['bootstrap95'])
    costs={}
    for arm in ('csr','shared','tiles'):
        costs[arm]={k:dict(timeErrorMs=r[arm]['frameMs']*e['mean']**2,
            timeMeanSquaredErrorMs=r[arm]['frameMs']*float(np.mean([s[k]**2 for s in perSeed]))) for k,e in errors.items()}
    isolated={arm:dict(meanMs=float(np.mean([x['nominal-'+tag] for x in sel['processMeans']])),
        minMs=min(x['nominal-'+tag] for x in sel['processMeans']),maxMs=max(x['nominal-'+tag] for x in sel['processMeans']))
        for arm,tag in (('csr','csr'),('shared','shared'),('tiles','tiles'))}
    score=dict(errors=errors,perSeed=perSeed,timeErrors=costs,reference=reference,selector=isolated,
        frameReductionVsCSR=1-r['tiles']['frameMs']/r['csr']['frameMs'],frameReductionVsShared=1-r['tiles']['frameMs']/r['shared']['frameMs'])
    b.write(OUT/'metrics.json',score)
    lines=['# EPIDirect DiscreteNominal rank tiles: validation and SSA performance','',
        'Optional `epiDirectNominalRankTiles=true` implemented; default remains OFF. Candidate support, RNG and transport are unchanged.','',
        '## Fixed configuration','',
        'Fully diffuse Cornell; 1440 x 2560 native Go; Point; DiscreteNominal; 18.409167 mm/view; one initial RIS tree; S6 → S6 → A6; six bounces; Hybrid shifts; common luminance/RGB reuse and conditional physical-channel final shading. Primary emission separate, reflected DI reused, RTXDI off. Temporal and repurposing off. Spatial same-view R10 with normal/depth gate; angular uniform V=4, row radius=1, EPI residual radius=8 logical pixels, no gate.','',
        '## Timing','',
        'Frame: median of three independent process medians, each 16 fenced profiler-OFF frames after two-second preconditioning and 24 warmup frames. GPU stage timings are separate profiler-ON captures using the same timed seeds. They cannot be subtracted from profiler-OFF frame timing.','',
        '| Nominal selector | Frame ms | Process range ms | Isolated selector ms | Final A selection ms |',
        '|---|---:|---:|---:|---:|']
    for arm in ('csr','shared','tiles'):
        a=r[arm];lines.append(f'| {arm} | {a["frameMs"]:.6f} | {min(a["processMedians"]):.6f}–{max(a["processMedians"]):.6f} | {isolated[arm]["meanMs"]:.6f} | {a["roundProfile"]["3"]["LF neighbor selection"]:.6f} |')
    lines += ['',f'Rank tiles reduce frame time by {100*score["frameReductionVsCSR"]:.2f}% versus original CSR and {100*score["frameReductionVsShared"]:.2f}% versus shared-prefix CSR.',
        '', 'Isolated timings cover 11,059,200 unique targets with saved nominal Cornell shears tiled over the native footprint. Three processes, twelve rotated forward/reverse blocks, two dispatches per timestamp interval; includes cuts, rank lookups, selection, decode, sort and output writes. Excludes one-time table build, transport, and scene-wide actual guide capture. All three isolated outputs are bitwise identical.',
        '', '## Per-round profile (ms)','', '| Selector | Round | Selection | Shifts | Merge |','|---|---|---:|---:|---:|']
    for arm in ARMS:
        for rnd in ('1','2','3'):
            d=r[arm]['roundProfile'][rnd]
            lines.append(f'| {arm} | {rnd} | {d["LF neighbor selection"]:.6f} | {d["LF path shifts"]:.6f} | {d["LF reservoir gather"]:.6f} |')
    lines += ['', '## Image errors and time-error','',
        'Eight independent rank-tile images are bitwise identical to the original nominal CSR captures. All three rounds of sampled neighbour IDs also match. Fresh CSR/shared controls reproduce the first saved seed. Errors below were recomputed from the eight rank-tile images against the existing matching 16,384-SPP nominal reference, and equal the saved nominal errors exactly.','',
        '| Metric | Mean | Seed standard deviation | Bootstrap 95% interval |','|---|---:|---:|---|']
    for k,e in errors.items():lines.append(f'| {k} | {e["mean"]:.9f} | {e["std"]:.9f} | {e["bootstrap95"][0]:.9f}–{e["bootstrap95"][1]:.9f} |')
    lines += ['', '| Nominal selector | t × RMSE² | t × relRMSE² | t × MAPE² |','|---|---:|---:|---:|']
    for arm in ('csr','shared','tiles'):
        lines.append('| '+arm+' | '+' | '.join(f'{costs[arm][k]["timeErrorMs"]:.9f}' for k in ('RMSE','relRMSE','MAPE'))+' |')
    lines += ['', 'Time-error uses milliseconds × (mean per-seed error)². The distinct milliseconds × mean(per-seed error²) quantities are saved in metrics.json. Physical subpixel RGB errors; no conversion of interlaced output to luminance. epsilon=0.01×mean(reference); RMSE=sqrt(mean(e²)); relRMSE=sqrt(mean((e/(reference+epsilon))²)); MAPE=mean(abs(e)/(reference+epsilon)). Bootstrap intervals reuse the identical eight-seed errors and exclude reference/timing uncertainty.',
        '', '## Continuous control','',f'Continuous optimized enumeration: {r["continuous"]["frameMs"]:.6f} ms, process range {min(r["continuous"]["processMedians"]):.6f}–{max(r["continuous"]["processMedians"]):.6f} ms. Its first-seed capture matches the saved Continuous image bitwise. This changes the camera model; it is not a same-image selector comparison. No new matched PT run or reference was rendered.',
        '', '## Correctness and limits','',
        f'- {valid["rankQueries"]:,} rank queries: every integer cutoff in every native row/view list, both view orders; zero mismatches.',
        '- 1,048,576 cut input cases, including random finite bit patterns, subnormal/extreme values and guide boundary perturbations; compiled GPU cuts agree with exact monotone predicate searches.',
        '- 162,780 exhaustive full-row support cases (81,390/order), including actual saved nominal Cornell guides; zero missing/extra membership, fill or uniqueness errors. All selected IDs match original CSR bitwise. Original fixture prefix also matches the previously CPU-validated RNG outputs.',
        '- Continuous EPIDirect options/cell oracle and ordinary EPI selection regressions pass.',
        '- Additional packing tests reject lists exceeding 255 entries and tiles exceeding three entries in both view orders; the rank-tile option requires the nominal selector. These post-profile tests changed only the test executable; see guard-tests/completion.json.',
        '- Rank-tile table adds 22,978,560 bytes; persistent nominal tables total 56,832,004 bytes. Host checks max255 entries/list and max3 entries/tile. Wider bands remain outside this specialization.',
        '- A scalar-column binary-search fallback remains for pathological floating-point cuts. There are no per-row/view CSR list searches in the rank-tile path.',
        '- No register/spill counter measurement was made. Differences between isolated/shared-kernel/full-frame results do not establish a particular hardware bottleneck.',
        '', '## Evidence','',f'- Run: `{OUT}`',f'- Matching reference: `{reference["path"]}`',
        f'- Prior nominal run: `{NEW}`',f'- Prior shared-prefix investigation: `{AUDIT}`',
        '- results.json: fresh frames, profiles and image/ID parity; metrics.json: recomputed errors and both time-error conventions.',
        '- validation.json and test logs: complete validation; selector-results.json and selector-*/profile.csv: isolated timings and raw IDs.',
        '- source-manifest.json, manifest.json, sources-after/, frozen runtime/ and runtime-shared/: source/binary hashes and exact runtime evidence.',
        '- Original failed hard-link preparation log is preserved; D: uses ordinary fixture copies. No shader/test failures were suppressed.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copy2(__file__,OUT/'controller-final.py')
    b.write(OUT/'COMPLETE.json',dict(complete=True,status='validated-profiled-and-render-parity-complete',
        reportSHA256=b.sha(OUT/'REPORT.md'),metricsSHA256=b.sha(OUT/'metrics.json'),newPTRenders=False))

def guards():
    dest=OUT/'guard-tests';dest.mkdir(exist_ok=True)
    exe=OUT/'runtime/FalcorTestGuard.exe'
    shutil.copy2(ROOT/'build/windows-ninja-msvc/bin/Release/FalcorTest.exe',exe)
    for name in ('calibration-0.json','calibration-1.json','frequency.bin'):
        shutil.copy2(OUT/name,dest/name)
    source=ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPINominalTests.cpp'
    shutil.copy2(source,dest/source.name)
    (dest/'scratch').mkdir(exist_ok=True)
    env=dict(os.environ,FALCOR_DEVMODE='0',LF_NOMINAL_OUT=str(dest),LF_NOMINAL_TILES='1',LF_NOMINAL_FAST='1',
        TEMP=str(dest/'scratch'),TMP=str(dest/'scratch'))
    for name in ('LightFieldEPINominalOptions','LightFieldEPINominalValidate'):
        args=[str(exe),'--test-case',name]
        if not name.endswith('Options'):args+=['--device-type','d3d12']
        p=subprocess.run(args,env=env,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=600)
        (dest/(name+'.log')).write_text(p.stdout,encoding='utf-8')
        assert p.returncode==0 and '[  PASSED  ] 1 test.' in p.stdout and '(Error)' not in p.stdout,p.stdout[-4000:]
    b.write(dest/'completion.json',dict(complete=True,exeSHA256=b.sha(exe),sourceSHA256=b.sha(source),
        note='Only test source changed after timed runtime freeze: require nominal flag; reject >255 list entries and >3 per tile. Timed shader and renderer binaries unchanged.'))

def main():
    global OUT
    p=argparse.ArgumentParser();p.add_argument('phase');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    OUT=a.out.resolve();assert OUT.drive.upper()=='D:' and OUT.exists()
    b.OUT=OUT;b.subset=old.prior.band.effective_subset
    (OUT/'scratch').mkdir(exist_ok=True);os.environ['TEMP']=os.environ['TMP']=str(OUT/'scratch')
    globals()[a.phase]()
if __name__=='__main__':main()

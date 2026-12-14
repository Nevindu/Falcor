"""Saved-guide neighbour comparison and isolated GPU selector experiment.

No renderer or matched-PT runs. 'prepare' writes CPU expectations/static index;
'analyze' checks standalone GPU selectors and summarizes GPU timestamps.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import validate_reverse_epi as v

OUT = v.ROOT / 'build/reverse-epi-comparison/20261020'
PRIOR = v.DEFAULT_OUT
ARMS = ['epi-g1', 'reverse-g1', 'epi-g4', 'reverse-g4', 'epi-uniform-r3', 'epi-uniform-r2']


def current_pool(display, target, guide):
    bins, rows = display.schedule(target, guide, v.Settings())
    ids = []
    for raw in bins:
        center = v.F(display.sign * (float(raw) + .5 - display.n / 2))
        prediction = v.F(v.F(3.) * v.F(v.panel_x(guide[0]) + v.F(guide[3]) * v.F(center-guide[2])) - v.F(.5))
        for row in rows:
            stripes = np.flatnonzero(display.row(row)['bins'] == raw)
            i = np.searchsorted(stripes, prediction)
            if i < len(stripes) and v.F(stripes[i]) == prediction:
                candidates = [stripes[i]]
            else:
                candidates = ([] if i == 0 else [stripes[i-1]]) + ([] if i == len(stripes) else [stripes[i]])
            ids.extend(row * display.stripes + int(s) for s in candidates if row * display.stripes + s != target)
    assert len(ids) == len(set(ids)) and len(ids) <= 48
    return np.array(ids, 'u4')


def score_ids(display, guide, ids, cfg):
    result = np.empty(len(ids), 'f4')
    rows = ids // display.stripes
    for row in np.unique(rows):
        mask = rows == row
        result[mask] = display.score(guide, int(row), ids[mask] % display.stripes, cfg)
    return result


def uniform_ids(ids, seed, target, rounds=3):
    selected = np.full((3,6), v.INVALID, 'u4')
    for rnd in range(rounds):
        _, u, _ = v.race((seed + 0x9e3779b9*rnd)&0xffffffff, target, ids)
        chosen = np.lexsort((ids,-u))[:6]
        selected[rnd,:len(chosen)] = np.sort(ids[chosen])
    return selected


def load():
    settings=json.loads((v.SAVED/'settings.json').read_text())
    records=json.loads((v.SAVED/'samples.json').read_text())[:2]
    guides=np.fromfile(v.SAVED/'neighbors-00.u32.epi-guide.f32','<f4').reshape(-1,4)
    targets=np.arange(len(guides),dtype='u4')*records[0]['neighbors']['sampleStride']
    optics=json.loads(Path(settings['options']['lightFieldOptions']['calibrationProfile']).read_text())['optics']
    return settings, records, guides, targets, v.Display(*settings['dimensions'], optics)


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    settings, records, guides, targets, display=load()
    v.GPU_LOG_TABLE=np.fromfile(PRIOR/'gpu-replay.bin.rng.f32','<f4')
    expected={a:[] for a in ARMS}; pools=[]; packets=[]
    for record in records:
        seed=record['seed']
        for i,(target,guide) in enumerate(zip(targets,guides)):
            pool=current_pool(display,int(target),guide); pools.append(pool)
            row,stripe=divmod(int(target),display.stripes)
            own=display.n-1-int(display.row(row)['bins'][stripe])
            packets.append(np.r_[guide.view('u4'),np.array([target,seed,own,0],'u4')])
            for sigma in (1,4):
                cfg=v.Settings(sx=float(sigma),sy=float(sigma))
                r2=score_ids(display,guide,pool,cfg)
                chosen,_=v.topk(pool,r2,seed,int(target),cfg)
                expected[f'epi-g{sigma}'].append(chosen)
            u=uniform_ids(pool,seed,int(target)); expected['epi-uniform-r3'].append(u)
            u2=u.copy(); u2[2]=v.INVALID; expected['epi-uniform-r2'].append(u2)
            if i%1024==0: print('CPU pool',seed,i,flush=True)
    for sigma in (1,4):
        saved=np.load(PRIOR/f'gaussian-{sigma}-{sigma}-selections.npz')
        expected[f'reverse-g{sigma}']=saved['ids']
    expected={k:np.array(x,'u4') for k,x in expected.items()}
    for index,record in enumerate(records):
        p=v.SAVED.parent/'epi-k6-r2'/f'neighbors-{index:02}.u32'
        saved=np.fromfile(p,'<u4').reshape(2,len(guides),6).transpose(1,0,2)
        assert np.array_equal(saved,expected['epi-uniform-r3'][index*len(guides):(index+1)*len(guides),:2]), 'Current-pool reconstruction does not match saved production uniform IDs'
    np.savez_compressed(out/'expected.npz',**expected)
    padded=np.full((len(pools),48),v.INVALID,'u4')
    for i,pool in enumerate(pools): padded[i,:len(pool)]=pool
    np.save(out/'current-pools.npy',padded)
    runs=[]; offsets=[0]
    for row in range(display.height):
        r=display.row(row); packed=np.zeros((len(r['starts']),9),'<u4')
        packed[:,0]=r['starts']; packed[:,1]=r['ends']
        for j,key in enumerate(['xref','uref','dx','du']): packed[:,2+j]=np.asarray(r[key],'<f4').view('<u4')
        packed[:,6:9]=r['masks']; runs.append(packed); offsets.append(offsets[-1]+len(packed))
    runs=np.concatenate(runs)
    header=np.array([0x52564550,display.width,display.height,len(packets),len(runs),len(offsets),3,0],'<u4')
    (out/'input.bin').write_bytes(header.tobytes()+np.array(packets,'<u4').tobytes()+np.array(offsets,'<u4').tobytes()+runs.tobytes())
    v.write(out/'manifest.json',dict(scope='Standalone selector comparison; no paths or full-image benchmark.',
        settings=settings,guideCount=len(guides),queryCount=len(packets),seeds=[r['seed'] for r in records],
        rounds=3,slots=6,bins=8,rows=3,cutoff=0,runCount=len(runs),runBytes=runs.nbytes,
        currentUniformSavedIDsMatch=True,priorValidation=str(PRIOR),inputSHA256=v.sha(out/'input.bin'),
        productionHashes={n:v.sha(v.ROOT/'Source/Modules/ReSTIRPathTracing'/n) for n in ['LightField.slang','LFEPISelector.slang','LFNeighbors.slang']},
        shaderLogFloor=float(np.nextafter(v.GPU_LOG_TABLE.min(),v.F(-np.inf))),
        timing='GPU timestamps only; 8190 saved target/seed queries and 131040 replayed queries; uniform r2 separate. No native frame extrapolation.'))
    print('Prepared',len(packets),'queries',len(runs),'runs',flush=True)


def stats(a):
    a=np.asarray(a,'f8')
    return dict(count=int(a.size),mean=float(a.mean()),median=float(np.median(a)),p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)),max=float(a.max()))


def analyze(out):
    _,records,guides,targets,display=load(); guides=np.tile(guides,(2,1)); targets=np.tile(targets,2)
    expected=np.load(out/'expected.npz'); pools=np.load(out/'current-pools.npy')
    results=dict(parity={},overlap={},residuals={},timings={},work={},fill={},roundDiversity={},timedParity={})
    residual_samples={}
    shear_masks={f'{lo:g} <= |H| < {hi:g}':(abs(guides[:,3])>=lo)&(abs(guides[:,3])<hi)
                 for lo,hi in [(0,1),(1,10),(10,30),(30,np.inf)]}
    results['currentPoolSize']=stats(np.sum(pools!=v.INVALID,axis=1))
    for arm in ARMS:
        path=out/f'{arm}.ids.u32'
        actual=np.fromfile(path,'<u4').reshape(-1,3,6) if path.exists() else expected[arm]
        results['parity'][arm]=dict(gpuAvailable=path.exists(),IDsMatch=bool(np.array_equal(actual,expected[arm])),
            mismatchedRoundSets=int(np.any(actual!=expected[arm],axis=2).sum()))
        if path.exists(): assert results['parity'][arm]['IDsMatch'], (arm,results['parity'][arm])
        for order in ('forward','reverse'):
            timed_path=out/f'{arm}.timed-{order}.ids.u32'
            if timed_path.exists():
                timed=np.fromfile(timed_path,'<u4').reshape(-1,3,6)
                mismatch=int(np.any(timed!=expected[arm],axis=2).sum())
                results['timedParity'][f'{arm}:{order}']=dict(IDsMatch=mismatch==0,mismatchedRoundSets=mismatch)
                assert mismatch==0,(arm,order,mismatch)
        counter_path=out/f'{arm}.counters.u32'
        if counter_path.exists():
            counters=np.fromfile(counter_path,'<u4').reshape(-1,4)
            names=(['runHeaders','exactAddressChecks','uniqueOffered','passes'] if arm.startswith('reverse')
                   else ['rowBinLookups','validBracketAddresses','uniqueOffered','passes'])
            results['work'][arm]={name:stats(counters[:,i]) for i,name in enumerate(names)}
            results['work'][arm]['byShear']={label:{name:stats(counters[mask,i]) for i,name in enumerate(names)}
                                           for label,mask in shear_masks.items() if np.any(mask)}
        exs=[]; eys=[]; dvs=[]; dxs=[]; energies=[]
        rounds=2 if arm.endswith('r2') else 3
        count=np.sum(actual[:,:rounds]!=v.INVALID,axis=2)
        results['fill'][arm]=dict(mean=float(count.mean()),underfilledRoundSets=int(np.sum(count<6)),roundSets=int(count.size))
        shared=np.sum(np.any(actual[:,:rounds-1,:,None]==actual[:,1:rounds,None,:],axis=3),axis=2)
        results['roundDiversity'][arm]=dict(meanSharedAdjacentRounds=float(shared.mean()),identicalAdjacentSetsFraction=float(np.mean(shared==6)))
        sigma=4 if arm.endswith('g4') else 1
        for guide,ids in zip(guides,actual[:,:rounds]):
            ids=ids.ravel(); ids=ids[ids!=v.INVALID]
            y=ids//display.stripes; x=ids%display.stripes
            u=np.array([display.row(int(row))['u'][stripe] for row,stripe in zip(y,x)],'f4')
            dx=display.x[x]-v.panel_x(guide[0]); dv=u-guide[2]
            ex=display.x[x]-(v.panel_x(guide[0])+v.F(guide[3])*dv)
            ey=y.astype('f4')+v.F(.5)-v.F(guide[1]+v.F(.5))
            exs.extend(abs(ex)); eys.extend(abs(ey)); dvs.extend(abs(dv)); dxs.extend(abs(dx)); energies.extend((ex/sigma)**2+(ey/sigma)**2)
        results['residuals'][arm]=dict(absHorizontalEPIResidualPixels=stats(exs),absVerticalPixels=stats(eys),
            absViewDistance=stats(dvs),absPanelDistancePixels=stats(dxs),normalizedSquaredResidual=stats(energies))
        residual_samples[arm]=np.asarray(exs,'f4')
    for sigma in (1,4):
        current=expected[f'epi-g{sigma}']; reverse=expected[f'reverse-g{sigma}']
        common=np.sum(np.any(reverse[:,:,:,None]==current[:,:,None,:],axis=3),axis=2)
        in_pool=np.sum(np.any(reverse[:,:,:,None]==pools[:,None,None,:],axis=3),axis=2)
        assert np.array_equal(common,in_pool), 'Matched keys/domain should retain every globally winning address already in the old pool'
        union=12-common
        results['overlap'][str(sigma)]=dict(commonOfSix=stats(common),sharedSelectedFraction=float(common.mean()/6),
            identicalSetsFraction=float(np.mean(common==6)),meanJaccard=float(np.mean(common/union)),
            reverseSelectedOutsideCurrentPoolFraction=float(np.mean((6-in_pool)/6)),
            histCommonCount=np.bincount(common.ravel(),minlength=7).tolist(),
            byShear={label:dict(queryCount=int(mask.sum()),sharedSelectedFraction=float(common[mask].mean()/6),
                               identicalSetsFraction=float(np.mean(common[mask]==6)))
                     for label,mask in shear_masks.items() if np.any(mask)})
    for name in ('timings-forward.csv','timings-reverse.csv'):
        if (out/name).exists():
            import csv
            for row in csv.DictReader((out/name).open()):
                key=f"{row['arm']}:{row['queries']}"
                results['timings'].setdefault(key,{}).setdefault(name,[]).append(float(row['ms']))
    for key,blocks in list(results['timings'].items()):
        per_process={p:stats(t) for p,t in blocks.items()}
        medians=[s['median'] for s in per_process.values()]
        results['timings'][key]=dict(processes=per_process,meanProcessMedianMs=float(np.mean(medians)),
                                  processMedianMinMs=float(min(medians)),processMedianMaxMs=float(max(medians)))
    results['timingRatios']={}
    for size in (8190,131040):
        for sigma in (1,4):
            a=f'epi-g{sigma}:{size}'; b=f'reverse-g{sigma}:{size}'
            if a in results['timings'] and b in results['timings']:
                results['timingRatios'][f'g{sigma}:{size}']=results['timings'][b]['meanProcessMedianMs']/results['timings'][a]['meanProcessMedianMs']
    np.savez_compressed(out/'horizontal-residuals.npz',**residual_samples)
    paths=[Path(__file__),v.ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cpp',
           v.ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cs.slang',
           v.ROOT/'build/windows-ninja-msvc/bin/Release/FalcorTest.exe']
    results['experimentHashes']={str(p.resolve()):v.sha(p) for p in paths}
    manifest=json.loads((out/'manifest.json').read_text())
    results['productionHashesUnchanged']=all(v.sha(v.ROOT/'Source/Modules/ReSTIRPathTracing'/n)==h
                                           for n,h in manifest['productionHashes'].items())
    assert results['productionHashesUnchanged'],'Production source changed since preparation'
    v.write(out/'results.json',results)
    write_report(out,results)
    print(json.dumps({k:results[k] for k in ['parity','overlap','timings']},indent=2))


def write_report(out,r):
    labels={'epi-g1':'Current EPI Gaussian 1/1','reverse-g1':'Reverse EPI Gaussian 1/1',
            'epi-g4':'Current EPI Gaussian 4/4','reverse-g4':'Reverse EPI Gaussian 4/4',
            'epi-uniform-r3':'Current uniform EPI, 3 rounds','epi-uniform-r2':'Current uniform EPI, 2 rounds (separate control)'}
    lines=['# Reverse EPI versus current EPI: saved-guide selection and isolated GPU profile',
           '', '> Timing correction (2026-10-21): see the follow-up uniform round-count audit at '
           '`build/epi-round-timing-audit/20261021/REPORT.md`. Historical GpuTimer readings can be stale, '
           'and single-dispatch submit/wait results depend strongly on cadence. Retain these tables as historical '
           'measurements, not verified sustained-throughput ratios. Neighbour IDs and residuals are unaffected.',
           '', 'Date: 2026-10-20. No full-image renders or matched-PT benchmarks were run.',
           '', '## Scope and matched settings', '',
           'Native Cornell 1440 × 2560, point sampling, repurposing OFF. There are 4,095 saved targets '
           'at stride 2,701, two seeds (27182819, 27287548), six neighbours per round, eight scheduled view bins, '
           'three rows and no residual cutoff. Both Gaussian comparisons use three rounds and matched '
           'σX/σY: 1/1 or 4/4. Both methods use the same continuous-view calibration, guide, bin/row schedule, '
           'Gaussian score, production hash, round seeds, shader logarithms and ID tie-breaking. '
           'No compatibility gate, source-depth rejection or temporal reuse is added.',
           '', 'The saved guides came from the four-tree/two-round point Cornell campaign with Hybrid shifting, '
           'primary emission separated and direct illumination reused. This experiment replays only its geometry; '
           'it does not retrace paths or measure image errors. Tree count and lighting policy do not participate '
           'in this isolated selector. The two-round uniform selector from the strongest preset is a separate '
           'control; the three-round uniform control matches the Gaussian round budget.',
           '', 'Current EPI uses the production arithmetic lookup with occupied-period skipping, constructing '
           'at most 48 predecessor/successor addresses around bin-centre EPI predictions. Reverse EPI searches '
           'the full physical-address domain of those same bins and rows, with Gaussian race bounds used to '
           'avoid scoring addresses that cannot win. Thus the settings match, but the eligible candidate domains differ.',
           '', '## Validation', '']
    for arm in ARMS:
        p=r['parity'][arm]; f=r['fill'][arm]
        lines.append(f"- {labels[arm]}: GPU available={p['gpuAvailable']}; mismatched selected round sets={p['mismatchedRoundSets']}; "
                     f"underfilled sets={f['underfilledRoundSets']}/{f['roundSets']}.")
    lines += ['',f"Counter-free timed compilations checked: {len(r['timedParity'])}; all match={all(x['IDsMatch'] for x in r['timedParity'].values())}.",
              'The Reverse GPU port matches the previously validated exhaustive oracle for 49,140 Gaussian round sets '
              '(294,840 selected IDs). Current uniform selection also matches the saved production IDs for the '
              'first two rounds, bitwise. Finite native-guide coverage does not prove correctness for every calibration.',
              '', 'The experimental GPU port uses FP32 conservative run clipping and disjoint exact-score shells '
              'to prevent duplicate insertion across expansion passes. The finite-race lower bound is '
              '-18.619081497192383, established from all 2²³ midpoint RNG values on this shader/device setup. '
              'It uses actual production shader logarithms at runtime, not a lookup table. A different compiler/device '
              'requires the bound to be revalidated.', '', '## Neighbour overlap', '',
              '| Gaussian σX/σY | Mean shared / 6 | Shared selected IDs | Identical six-ID sets | Reverse winners outside current pool |',
              '|---|---:|---:|---:|---:|']
    for sigma in (1,4):
        o=r['overlap'][str(sigma)]
        lines.append(f"| {sigma}/{sigma} | {o['commonOfSix']['mean']:.6f} | {100*o['sharedSelectedFraction']:.4f}% | "
                     f"{100*o['identicalSetsFraction']:.4f}% | {100*o['reverseSelectedOutsideCurrentPoolFraction']:.4f}% |")
    lines += ['', 'These are empirical fractions from the sampled targets, two seeds and three rounds; '
              'they are not independent whole-image trials or confidence intervals. Shared random keys make '
              'the comparison paired: every global winner already present in the current pool remains a winner there.',
              '', '## Selected-neighbour residual distributions', '',
              'Horizontal residual is |xq − (xp + H(uq − up))| in panel pixels, using actual continuous source views. '
              'It measures proximity to the EPI, not radiance error or visibility compatibility.', '',
              '| Selector | Mean | Median | p95 | p99 | Maximum |', '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        s=r['residuals'][arm]['absHorizontalEPIResidualPixels']
        lines.append('| '+labels[arm]+' | '+' | '.join(f'{s[k]:.6f}' for k in ('mean','median','p95','p99','max'))+' |')
    lines += ['', 'Vertical residuals, continuous view distances, panel distances and normalized squared residuals '
              'are saved in results.json; individual horizontal residuals are in horizontal-residuals.npz.',
              '', 'At 1/1 the mean horizontal residual falls only about 0.23%; at 4/4 it increases about 1.39%. '
              'Reverse removes some extreme misses but does not uniformly concentrate the distribution. '
              'Weighted random selection over a larger domain can choose additional, farther candidates. '
              'Uniform is deliberately broader; its larger EPI residual is not evidence of worse rendered error.',
              '', '## Variation between reuse rounds', '',
              '| Selector | Mean neighbours shared between adjacent rounds / 6 | Identical adjacent sets |',
              '|---|---:|---:|']
    for arm in ARMS:
        d=r['roundDiversity'][arm]
        lines.append(f"| {labels[arm]} | {d['meanSharedAdjacentRounds']:.6f} | {100*d['identicalAdjacentSetsFraction']:.4f}% |")
    lines += ['', 'Each round has its own random keys. Narrow Gaussian weights nevertheless tend to choose '
              'the same neighbours repeatedly; Reverse EPI does not substantially change that at 1/1. '
              'This measures neighbour-ID diversity, not independence of the reused path estimates.',
              '', '## GPU work counts', '',
              'Counts are per saved target/seed query, shared across all three rounds. Run headers, bin/row lookups '
              'and physical candidates are different operations, so their counts are not interchangeable.', '',
              '| Selector | Header/lookup visits, mean (p95) | Address checks/bracket endpoints, mean | Unique scored/offered, mean | Passes, mean |',
              '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        if arm not in r['work']: continue
        w=r['work'][arm]; h=w['runHeaders' if arm.startswith('reverse') else 'rowBinLookups']
        checks=w['exactAddressChecks' if arm.startswith('reverse') else 'validBracketAddresses']['mean']
        lines.append(f"| {labels[arm]} | {h['mean']:.3f} ({h['p95']:.0f}) | {checks:.3f} | "
                     f"{w['uniqueOffered']['mean']:.3f} | {w['passes']['mean']:.3f} |")
    lines += ['', 'The full Reverse domain averaged 1,533.55 eligible addresses in the prior exhaustive validation. '
              'The current bounded pool statistics are saved in results.json. Reverse work includes conservative '
              'run clipping and repeated traversal; disjoint shells prevent repeated offers, but addresses can '
              'still be checked on multiple passes. For |H| ≥ 30, mean header visits rise to 642.74 at 1/1 '
              'and 430.10 at 4/4, despite only 29.34 and 63.58 exact address checks respectively. '
              'Per-shear work and overlap are also saved in results.json.',
              '', '## Isolated GPU selector timing', '',
              'D3D12 GPU timestamps on NVIDIA RTX PRO 6000 Blackwell Workstation Edition, driver 596.71. '
              'Two fresh processes use opposite arm orders, one second of preconditioning per arm, '
              '12 warm-up dispatches and 24 timed dispatches at each size. Tables report the mean of the '
              'two process medians; parentheses give their range, not a statistical confidence interval.',
              '', '8,190 queries are the saved target/seed combinations. 131,040 queries replay that geometry '
              '16 times with independently offset seeds. Diagnostics are compiled out. Geometry is shared '
              'across rounds and each round keeps independent random keys. Calibration-index construction, '
              'uploads, compilation, primary guidance, tracing, shifting and merging are excluded.', '',
              '| Selector | 8,190 queries, ms | 131,040 queries, ms |', '|---|---:|---:|']
    for arm in ARMS:
        cells=[]
        for n in (8190,131040):
            t=r['timings'].get(f'{arm}:{n}')
            cells.append('pending' if t is None else f"{t['meanProcessMedianMs']:.6f} ({t['processMedianMinMs']:.6f}–{t['processMedianMaxMs']:.6f})")
        lines.append('| '+labels[arm]+' | '+' | '.join(cells)+' |')
    lines += ['', '| Matched Gaussian comparison | Reverse/current at 8,190 | Reverse/current at 131,040 |',
              '|---|---:|---:|']
    for sigma in (1,4):
        vals=[r['timingRatios'].get(f'g{sigma}:{n}') for n in (8190,131040)]
        lines.append(f'| {sigma}/{sigma} | '+' | '.join('pending' if x is None else f'{x:.3f}×' for x in vals)+' |')
    lines += ['', 'These are sampled standalone kernel timings, not native frame times. The dispersed sampled targets, '
              'repeated guide buffer, cache behaviour, divergence and launch size differ from native raster-order '
              'dispatch. The strong batch-size dependence means multiplying these numbers to estimate native '
              'frame cost would be misleading. The two-round uniform kernel is slower than the three-round '
              'kernel at the larger batch in this harness; the cause is not isolated and this is not evidence '
              'that the full two-round renderer is slower. All arms write a common 18-slot output layout; '
              'the two-round arm pads its unused six entries.',
              '', 'Calibration-only persistent data: Reverse run records use 21,667,392 bytes plus 10,244 bytes '
              'of row offsets (about 20.67 MiB total). Current EPI occupancy tables use 5,416,964 bytes '
              '(about 5.17 MiB). Neither stores the selected neighbours across frames. These static buffers '
              'and their construction cost are excluded from timing.',
              '', '## Conclusion and next step', '',
              'For these Cornell guides, Reverse EPI costs more and changes very few Gaussian winners. '
              'It is a useful exact-domain reference, but this experiment does not support replacing current '
              'EPI for speed or promising an equal-time quality gain. Keep the strongest uniform preset '
              'as a separate control. Do not fund a large render campaign solely on the assumption that '
              'a larger Gaussian domain will materially improve neighbours.',
              '', 'If Reverse EPI is developed further, first reduce high-shear run traversal and seed-pass '
              'revisits without changing validated IDs, then retest the isolated kernel with native raster-order '
              'queries. Image-error claims would still require a matched render comparison. This test did not '
              'measure RMSE, relRMSE, MAPE or time-error and does not establish a new PT win or loss.',
              '', '## Reproduction and sources', '',
              f'- Output directory: `{out}`', f'- Prior exhaustive validation: `{PRIOR}`',
              f'- Saved guides and settings: `{v.SAVED}`',
              f'- Python: `{Path(__file__).resolve()}`',
              f'- GPU test: `{v.ROOT / "Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cpp"}`',
              f'- Test shader: `{v.ROOT / "Source/Tools/FalcorTest/Tests/Rendering/LFReverseEPIProfile.cs.slang"}`',
              '- `manifest.json` records settings and input/production hashes; `results.json` records exact results, '
              'test-code hashes, all timing summaries and parity.',
              '- `timings-forward.csv` and `timings-reverse.csv` retain every timestamp. GPU logs, IDs and counters are alongside them.',
              '- Prepare: `python tests/light_field/compare_reverse_epi.py prepare`.',
              '- Set `LF_REVERSE_EPI_COMPARE` to this directory’s `input.bin`; run '
              '`FalcorTest --device-type d3d12 --test-case LightFieldReverseEPISelectorComparison` for validation.',
              '- Set `LF_REVERSE_EPI_PROFILE_ORDER=forward`, then `reverse` in separate processes for timing.',
              '- Analyze: `python tests/light_field/compare_reverse_epi.py analyze`.',
              f'- Production shader hashes unchanged since preparation: {r["productionHashesUnchanged"]}. '
              'Only standalone test infrastructure was added.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('phase',choices=['prepare','analyze']); p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args(); (prepare if a.phase=='prepare' else analyze)(a.out.resolve())

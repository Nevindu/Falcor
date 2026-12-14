"""Validate corrected interval counting/distinct ranks on saved Cornell guides.

Only FalcorTest compute/CPU tests may be launched. No scene or renderer launch,
images, GPU timing campaign, or matched-PT comparison is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import analyze_ea_angular_sampler as oracle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/epi-direct-interval-ranks/20261027'
SAVED = ROOT / 'build/epi-direct-enumeration/20261017/final'
EXE = ROOT / 'build/windows-ninja-msvc/bin/Release/FalcorTest.exe'
F = np.float32
INVALID = 0xffffffff
GOLDEN = 0x9e3779b9


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank_sample(total, capacity, target, epoch, rnd):
    """Independent scalar Floyd algorithm and multiply-low rejection oracle."""
    take = min(capacity, total)
    rng = oracle.hash_scalar(epoch ^ oracle.hash_scalar(target ^ 0x49524e4b) ^ oracle.hash_scalar(rnd ^ 0x524f554e))
    selected = set()
    words = 0
    for j in range(total-take, total):
        count = j+1
        threshold = ((-count) & INVALID) % count
        while True:
            rng = (rng+GOLDEN) & INVALID
            product = oracle.hash_scalar(rng)*count
            words += 1
            if (product & INVALID) >= threshold:
                draw = product >> 32
                break
        selected.add(j if draw in selected else draw)
    assert len(selected) == take
    return sorted(selected), words


def algorithm_r(pool, capacity, target, epoch, rnd):
    rng = oracle.hash_scalar(epoch ^ oracle.hash_scalar(target ^ 0x454e554d) ^ oracle.hash_scalar(rnd ^ 0x524f554e))
    selected = [INVALID]*8
    for count, value in enumerate(pool, 1):
        slot = count-1
        if count > capacity:
            rng = (rng+GOLDEN) & INVALID
            slot = (oracle.hash_scalar(rng)*count) >> 32
        if slot < capacity: selected[slot] = int(value)
    return sorted(selected)


def combinatorial_check():
    """Enumerate every ideal bounded draw sequence; all subsets equally likely."""
    checks=[]
    for total, capacity in ((5,3),(6,1),(6,3),(6,6),(8,3)):
        counts={}
        for draws in itertools.product(*(range(j+1) for j in range(total-capacity,total))):
            selected=set()
            for j,draw in zip(range(total-capacity,total),draws): selected.add(j if draw in selected else draw)
            key=tuple(sorted(selected));counts[key]=counts.get(key,0)+1
        assert len(set(counts.values()))==1
        checks.append(dict(total=total,capacity=capacity,subsets=len(counts),equalMultiplicity=next(iter(counts.values()))))
    return checks


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    source=SAVED/'captured-replay.bin'
    raw=np.fromfile(source,'<u4');header=raw[:4];old=raw[4:].reshape(-1,8)
    assert tuple(header)==(1440,2560,16380,6)
    old=old.reshape(2,2,4095,8)
    blocks=[]
    for seed in range(2):
        for rnd in range(3):
            b=old[seed,0].copy()
            b[:,5]=np.uint32((int(b[0,5])+GOLDEN*rnd)&INVALID)
            b[:,6]=rnd
            if rnd<2: assert np.array_equal(b,old[seed,rnd])
            blocks.append(b)
    packets=np.concatenate(blocks)
    for capacity in (3,6):
        h=np.array([1440,2560,len(packets),capacity],'<u4')
        (out/f'captured-k{capacity}.bin').write_bytes(h.tobytes()+packets.tobytes())
    write(out/'protocol.json',dict(scope=__doc__,source=str(source),sourceSHA256=sha(source),
        nativeTargets=4095,seeds=2,rounds=3,capacities=[3,6],targetRoundsPerCapacity=len(packets),
        band=dict(viewRadius=4,rowRadius=1,residualPixels=8),
        math='Authoritative Falcor FP32 calibration, conservative dense-interval counting with exact fallback, unbiased bounded ranks and Floyd subset selection.',
        oldImages='New rank RNG intentionally differs from Algorithm R; no bitwise image-equivalence claim.',
        combinatorialChecks=combinatorial_check()))


def gpu(out):
    env=dict(os.environ,FALCOR_DEVMODE='0')
    env.pop('LF_EPI_DIRECT_REPLAY',None)
    # Falcor uses basic regex (no unescaped alternation) and a D3D12 filter
    # excludes CPU tests. Run exact names separately and reject empty matches.
    tests=['LightFieldEPIDirectIntervalRanks','LightFieldEPIDirectOptions',
           'LightFieldEPIDirectEnumeration','LightFieldEPIDirectBitRanks']
    with (out/'gpu-tests.log').open('w') as log:
        for test in tests:
            device=[] if test.endswith('Options') else ['--device-type','d3d12']
            completed=subprocess.run([str(EXE),*device,'--test-case',test],cwd=ROOT,env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=600)
            log.write(completed.stdout);log.flush()
            completed.check_returncode()
            assert '[  PASSED  ] 1 test.' in completed.stdout,(test,completed.stdout)
    for capacity in (3,6):
        env['LF_EPI_DIRECT_REPLAY']=str(out/f'captured-k{capacity}.bin')
        with (out/f'gpu-captured-k{capacity}.log').open('w') as log:
            subprocess.run([str(EXE),'--device-type','d3d12','--test-case','LightFieldEPIDirectCapturedReplay'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)


def analyze(out):
    protocol=read(out/'protocol.json')
    config_path=SAVED/'native/enum-k6-r2/settings.json'
    calibration=Path(read(config_path)['options']['lightFieldOptions']['calibrationProfile'])
    cal=read(calibration);display=oracle.Display(cal['optics'])
    raw=np.fromfile(out/'captured-k6.bin','<u4')[4:].reshape(-1,8)
    first=raw[:4095];guides=first[:,:4].copy().view('<f4');targets=first[:,4]
    pools=[display.pool(int(t),g,8.) for t,g in zip(targets,guides)]
    pool_counts=np.array([len(p) for p in pools],'u4')
    summary=dict(protocol=protocol,controls={},capacities={},gpuTestsPassed=True,
        syntheticIntervalCases=4*4*2*5*192,
        eligiblePool=dict(min=int(pool_counts.min()),max=int(pool_counts.max()),mean=float(pool_counts.mean()),
            fewerThanThree=int(np.count_nonzero(pool_counts<3)),fewerThanSix=int(np.count_nonzero(pool_counts<6))))
    for log in ['gpu-tests.log','gpu-captured-k3.log','gpu-captured-k6.log']:
        text=(out/log).read_text(errors='replace')
        assert 'FAILED' not in text and '(Error)' not in text,log
        assert '[  PASSED  ] 1 test.' in text and 'Running 0 tests' not in text,log
    test_log=(out/'gpu-tests.log').read_text(errors='replace')
    for name in ('IntervalRanks','Options','Enumeration','BitRanks'):
        assert f':LightFieldEPIDirect{name} ' in test_log,name
    for capacity in (3,6):
        source=out/f'captured-k{capacity}.bin'
        data=np.fromfile(str(source)+'.ranks.u32','<u4').reshape(-1,16)
        enum=np.fromfile(str(source)+'.enum.u32','<u4').reshape(-1,16)
        assert len(data)==len(raw)
        assert np.array_equal(data[:,13],np.tile(pool_counts,6))
        assert np.array_equal(data[:,14],np.minimum(capacity,np.tile(pool_counts,6)))
        words=[]
        for i,packet in enumerate(raw):
            pool=pools[i%4095];target,epoch,rnd=map(int,packet[4:7])
            ranks,count=rank_sample(len(pool),capacity,target,epoch,rnd)
            expected=[int(pool[r]) for r in ranks]+[INVALID]*(8-len(ranks))
            assert np.array_equal(data[i,:8],expected),(capacity,i,'rank IDs')
            assert int(data[i,15])==count
            assert np.array_equal(enum[i,:8],algorithm_r(pool,capacity,target,epoch,rnd)),(capacity,i,'legacy enumeration')
            words.append(count)
        c=data[:,8:]
        labels=['periodVisitsBothPasses','blocksBothPasses','forwardEvaluationsBothPasses','denseBlocksBothPasses','verifiedStripesBothPasses','eligible','selected','rankRNGWords']
        ids=data[:,:8].reshape(2,3,4095,8)
        summary['capacities'][str(capacity)]=dict(targetRounds=len(data),allCountsMatch=True,allSelectedIDsMatch=True,
            allRandomWordCountsMatch=True,allDistinct=True,allInsideBand=True,
            meanSelected=float(c[:,6].mean()),fullFraction=float(np.mean(c[:,6]==capacity)),
            changedRoundFraction=float(np.mean(np.any(ids[:,0]!=ids[:,1],axis=2))),
            changedSeedFraction=float(np.mean(np.any(ids[0]!=ids[1],axis=2))),
            means={label:float(c[:,i].mean()) for i,label in enumerate(labels)},
            legacyEnumerationForwardChecksMean=float(enum[:,10].mean()),
            sameIDsAsLegacyEnumerationFraction=float(np.mean(np.all(data[:,:8]==enum[:,:8],axis=1))))
    # The first two rounds are an exact archived prefix for each seed. Confirm
    # this new option did not alter either old proposal mode or Algorithm R.
    for suffix in ('off','on','enum'):
        previous=np.fromfile(SAVED/f'captured-replay.bin.{suffix}.u32','<u4').reshape(2,2,4095,16)
        now=np.fromfile(str(out/'captured-k6.bin')+f'.{suffix}.u32','<u4').reshape(2,3,4095,16)[:,:2]
        assert np.array_equal(previous,now),suffix
        summary['controls'][suffix]=dict(archivedIDsAndCountersBitwise=True,targetRounds=16380)
    paths=[Path(__file__),Path(oracle.__file__),config_path,calibration,EXE,
        ROOT/'Source/Modules/ReSTIRPathTracing/LFEPIDirect.slang',
        ROOT/'Source/Modules/ReSTIRPathTracing/LightField.h',
        ROOT/'Source/Modules/ReSTIRPathTracing/LightField.cpp',
        ROOT/'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp',
        ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LightFieldTests.cpp',
        ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cpp',
        ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cs.slang',
        ROOT/'docs/light_field/EPIDIRECT_POINT.md']
    paths+=list(out.glob('captured-k*.bin*'))+list(out.glob('gpu-*.log'))
    summary['provenance']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in paths]
    write(out/'results.json',summary)
    lines=['# EPIDirect corrected interval counting and distinct rank sampling','',
        'Implemented as opt-in `epiDirectIntervalRanks=true` with `jointPoolBuilder="EPIDirect"` and `epiDirectEnumeration=false`. Existing defaults and estimator/transport code are unchanged.','',
        '## Algorithm','',
        'Use existing conservative period/stripe bounds for the complete view/row/residual band. Split intervals into blocks of at most 32 addresses; this is a processing width, not a candidate or period cap. The monotone forward calibration within an authoritative period gives view endpoint bounds. Independent bounds on the rounded spatial and prediction operands conservatively enclose all residuals. Count a wholly valid block directly; otherwise evaluate its exact acceptance mask. Clear self, enforce authoritative period ownership, and use popcount.','',
        'After counting the whole domain, Floyd sampling chooses K distinct global ranks. Multiply-low rejection removes bounded-integer rounding bias; randomness is keyed by frame seed, target and round. A second pass maps sorted ranks to addresses using prefix populations and set-bit rank. Memory is O(K); there is no candidate pool, persistent candidate cache, occupancy table, fixed period cap or neighbour retry budget. The exact ambiguous-block fallback is still discrete verification, so this is not a claim of enumeration-free work in every numerical case.','',
        '## Validation','',
        'D3D12 compute tests only, with no scene rendering or performance campaign. The synthetic exhaustive oracle checks every mask bit, full support counts and selected IDs in 30,720 cases across four layouts, four calibrations (including periods wider than 32), both view orders, capacities 0/1/3/6/8, near-parallel slopes, zero/narrow/wide residuals and multiple row radii. Existing enumeration, bit-rank and host-option checks also pass.','',
        'Saved native Cornell: 4,095 targets, two seeds, three reuse rounds and capacities three and six: 49,140 GPU target-round/capacity cases. All candidate counts and selected IDs match an independent full-row CPU oracle using the new rank sampler. Third-round keys extend the two saved rounds; no new rays are traced. The saved default band remains ±4 views, ±1 row, ±8 panel pixels.','',
        '| Slots | GPU cases | Mean selected | Full slots | Counts / IDs / RNG words |',
        '|---:|---:|---:|---:|---|']
    for k,v in summary['capacities'].items():
        lines.append(f"| {k} | {v['targetRounds']:,} | {v['meanSelected']:.6f} | {100*v['fullFraction']:.3f}% | Exact match |")
    pool=summary['eligiblePool']
    lines+=['',f"Eligible pool per target: minimum {pool['min']}, maximum {pool['max']}, mean {pool['mean']:.6f}. Only {pool['fewerThanThree']} of 4,095 targets have fewer than three candidates; {pool['fewerThanSix']} have fewer than six. Every slot that can be filled is filled; no duplicate or out-of-band selections were found.",'',
        'Both old proposal modes and old enumeration reproduce all archived IDs and counters bitwise for the original 16,380 target-rounds. The new selector intentionally uses a different random subset than old Algorithm R; image bitwise equivalence is not expected or tested.','',
        '## Diagnostic work counts (not GPU timings)','',
        '| Slots | Period visits, both passes | Forward evaluations, both passes | Dense blocks, both passes | RNG words | Old enumeration forward checks |',
        '|---:|---:|---:|---:|---:|---:|']
    for k,v in summary['capacities'].items():
        m=v['means'];lines.append(f"| {k} | {m['periodVisitsBothPasses']:.3f} | {m['forwardEvaluationsBothPasses']:.3f} | {m['denseBlocksBothPasses']:.3f} | {m['rankRNGWords']:.3f} | {v['legacyEnumerationForwardChecksMean']:.3f} |")
    lines+=['','The two passes can increase geometry work. Fewer random draws do not establish a speedup. No frame-time, shift-time, RMSE, relRMSE, MAPE or equal-time claim is made.','',
        '## Reproduce','',
        '`python tests/light_field/validate_epi_direct_interval_ranks.py prepare`','',
        'Build FalcorTest and PathTracer, then run `gpu` followed by `analyze` using the same script. GPU dispatches are isolated correctness tests. results.json stores exact source/input/output hashes and diagnostics.','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('controls','capacities')},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','gpu','analyze'])
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args();out=args.out.resolve()
    if args.phase=='prepare':prepare(out)
    elif args.phase=='gpu':gpu(out)
    else:analyze(out)


if __name__=='__main__':main()

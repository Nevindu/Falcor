"""Exact cell selector validation and isolated GPU selector profiling.

Replays saved Cornell guides; never launches Mogwai, traces paths, renders images
or performs a matched-PT benchmark. Profile timing is selector dispatch only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import analyze_ea_angular_sampler as oracle
import validate_epi_direct_interval_ranks as ranks

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/epi-direct-cells/20261028'
SAVED = ROOT / 'build/epi-direct-enumeration/20261017/final'
EXE = ROOT / 'build/windows-ninja-msvc/bin/Release/FalcorTest.exe'
INVALID = 0xffffffff
TESTS = ['LightFieldEPIDirectCells', 'LightFieldEPIDirectOptions',
         'LightFieldEPIDirectEnumeration', 'LightFieldEPIDirectIntervalRanks']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(out):
    ranks.prepare(out)
    protocol = read(out/'protocol.json')
    protocol.update(scope=__doc__, math='One-pass certified cell traversal; exact ambiguous-candidate checks; original ENUM-domain Algorithm R.',
        oldImages='Exact enumeration selected-ID parity is required. No rendered-image claim is inferred from selector replay.')
    protocol.pop('combinatorialChecks', None)
    write(out/'protocol.json', protocol)


def checked_run(test, env, log_path, timeout=900):
    device=[] if test.endswith('Options') else ['--device-type', 'd3d12']
    completed = subprocess.run([str(EXE), *device, '--test-case', test], cwd=ROOT, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    Path(log_path).write_text(completed.stdout, encoding='utf-8')
    completed.check_returncode()
    assert '[  PASSED  ] 1 test.' in completed.stdout and 'Running 0 tests' not in completed.stdout, (test, completed.stdout)
    assert '(Error)' not in completed.stdout and 'FAILED' not in completed.stdout, (test, completed.stdout)
    print(f'{test}: passed', flush=True)


def gpu(out):
    env = dict(os.environ, FALCOR_DEVMODE='0')
    for key in ('LF_EPI_DIRECT_REPLAY', 'LF_EPI_DIRECT_PROFILE'):
        env.pop(key, None)
    for test in TESTS:
        checked_run(test, env, out/f'{test}.log')
    for k in (3, 6):
        env['LF_EPI_DIRECT_REPLAY'] = str(out/f'captured-k{k}.bin')
        checked_run('LightFieldEPIDirectCapturedReplay', env, out/f'gpu-captured-k{k}.log')


def analyze(out):
    for log in [out/f'{name}.log' for name in TESTS] + [out/f'gpu-captured-k{k}.log' for k in (3,6)]:
        content=log.read_text(errors='replace')
        assert '[  PASSED  ] 1 test.' in content and 'Running 0 tests' not in content and 'FAILED' not in content, str(log)
    config = SAVED/'native/enum-k6-r2/settings.json'
    cal = Path(read(config)['options']['lightFieldOptions']['calibrationProfile'])
    display = oracle.Display(read(cal)['optics'])
    raw=np.fromfile(out/'captured-k6.bin','<u4')[4:].reshape(-1,8)
    guides=raw[:4095,:4].copy().view('<f4');targets=raw[:4095,4]
    pools=[display.pool(int(target), guide, 8.) for target,guide in zip(targets,guides)]
    counts=np.array([len(pool) for pool in pools],'u4')
    hashes=np.array([sum(oracle.hash_scalar(int(v)) for v in pool)&INVALID for pool in pools],'u4')
    result=dict(protocol=read(out/'protocol.json'), gpuTestsPassed=True,
        syntheticCases=4*4*2*5*192, capacities={}, controls={},
        eligiblePool=dict(mean=float(counts.mean()),min=int(counts.min()),max=int(counts.max()),
                         fewerThanThree=int(np.count_nonzero(counts<3)),fewerThanSix=int(np.count_nonzero(counts<6))))
    for k in (3,6):
        path=out/f'captured-k{k}.bin'
        cells=np.fromfile(str(path)+'.cells.u32','<u4').reshape(-1,16)
        enum=np.fromfile(str(path)+'.enum.u32','<u4').reshape(-1,16)
        ranked=np.fromfile(str(path)+'.ranks.u32','<u4').reshape(-1,16)
        assert len(cells)==len(raw)
        assert np.array_equal(cells[:,13],np.tile(counts,6)), (k,'candidate counts')
        assert np.array_equal(cells[:,15],np.tile(hashes,6)), (k,'candidate hash sums')
        assert np.array_equal(cells[:,14],np.minimum(k,np.tile(counts,6)))
        assert np.array_equal(cells[:,:8],enum[:,:8]), (k,'GPU selected IDs')
        support=np.fromfile(str(path)+'.support.u32','<u4').reshape(-1,4)
        assert len(support)==4095
        assert np.all(support[:,0]==0) and np.all(support[:,3]==0), (k,'literal membership/ownership')
        assert np.array_equal(support[:,1],counts) and np.array_equal(support[:,2],counts)
        for i,packet in enumerate(raw):
            target,epoch,rnd=map(int,packet[4:7])
            expected=ranks.algorithm_r(pools[i%4095],k,target,epoch,rnd)
            assert np.array_equal(cells[i,:8],expected),(k,i,'exhaustive CPU selected IDs')
        c=cells[:,8:];ids=cells[:,:8].reshape(2,3,4095,8)
        names=['periodVisits','nonemptyCells','forwardEvaluations','testedRejects','certifiedAccepted','eligible','selected','eligibleHashSum']
        result['capacities'][str(k)]=dict(targetRounds=len(raw),countsMatch=True,eligibleHashSumsMatch=True,
            literalCandidateSetParity=True,exhaustiveSupportTargets=len(support),
            allSelectedIDsMatchCPUAndEnumeration=True,allDistinct=True,allInsideBand=True,
            meanSelected=float(c[:,6].mean()),fullFraction=float(np.mean(c[:,6]==k)),
            changedRoundFraction=float(np.mean(np.any(ids[:,0]!=ids[:,1],axis=2))),
            changedSeedFraction=float(np.mean(np.any(ids[0]!=ids[1],axis=2))),
            means={name:float(c[:,j].mean()) for j,name in enumerate(names) if name!='eligibleHashSum'},
            enumerationForwardEvaluations=float(enum[:,10].mean()),
            intervalRanksForwardEvaluations=float(ranked[:,10].mean()))
    for suffix in ('off','on','enum'):
        previous=np.fromfile(SAVED/f'captured-replay.bin.{suffix}.u32','<u4').reshape(2,2,4095,16)
        now=np.fromfile(str(out/'captured-k6.bin')+f'.{suffix}.u32','<u4').reshape(2,3,4095,16)[:,:2]
        assert np.array_equal(previous,now),suffix
        result['controls'][suffix]=dict(archivedIDsAndCountersBitwise=True,targetRounds=16380)
    paths=[Path(__file__),Path(ranks.__file__),Path(oracle.__file__),cal,config,EXE,
        ROOT/'Source/Modules/ReSTIRPathTracing/LFEPIDirect.slang',
        ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cpp',
        ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cs.slang']
    paths += list(out.glob('captured-k*.bin*')) + list(out.glob('*.log'))
    result['provenance']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in paths]
    write(out/'results.json',result)
    print(json.dumps({k:result[k] for k in ('eligiblePool','capacities','controls')},indent=2))


def profile(out):
    validation=read(out/'results.json')
    assert validation['gpuTestsPassed'] and all(v['allSelectedIDsMatchCPUAndEnumeration'] for v in validation['capacities'].values())
    env=dict(os.environ,FALCOR_DEVMODE='0')
    env.pop('LF_EPI_DIRECT_REPLAY',None)
    for k in (3,6):
        env['LF_EPI_DIRECT_PROFILE']=str(out/f'captured-k{k}.bin')
        checked_run('LightFieldEPIDirectSelectorProfile',env,out/f'gpu-profile-k{k}.log',timeout=1200)
    analyze_profile(out)


def analyze_profile(out):
    summary=dict(scope='Isolated counter-free GPU selector microbenchmark, one target-round per work item. Saved 4095 guides repeated with fresh seeds; no transport, guide generation, full-frame timing or rendering.',capacities={})
    summary['hardware']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total',
        '--format=csv,noheader'],text=True).strip()
    summary['protocol']=dict(workItemsPerDispatch=11059200,slots=[3,6],blocks=12,
        dispatchesPerTimestampInterval=2,measurementsPerArm=24,
        order='Rotating ABC/CBA paired blocks; all three kernels resident before one-second warmup.',
        output='Eight uint IDs per target-round, same output format for every arm.',
        timing='Raw D3D12 timestamp queries resolved directly to readback; uploads, compilation and readback excluded.',
        limitation='Repeats the saved 4095-guide distribution; does not measure full-frame locality, path shifting, gathering or repeated-tree guide behavior.',
        excludedAttempt='failed-profile-unbound-output contains an invalid initial attempt. None of its timings are included.')
    for k in (3,6):
        rows=list(csv.DictReader((out/f'selector-profile-k{k}.csv').open()))
        assert len(rows)==72 and all(float(r['msPerDispatch'])>0 for r in rows)
        result={}
        for arm,suffix in (('enumeration','enum'),('interval-ranks','ranks'),('cells','cells')):
            timed=np.fromfile(out/f'{arm}-k{k}.timed.u32','<u4').reshape(-1,8)
            diagnostic=np.fromfile(str(out/f'captured-k{k}.bin')+f'.{suffix}.u32','<u4').reshape(-1,16)[:,:8]
            assert np.array_equal(timed,diagnostic),(k,arm,'timed compiled IDs')
            samples=np.array([float(r['msPerDispatch']) for r in rows if r['arm']==arm])
            block=np.array([np.mean([float(r['msPerDispatch']) for r in rows if r['arm']==arm and int(r['block'])==b]) for b in range(12)])
            result[arm]=dict(targetRounds=int(rows[0]['targetRounds']),meanMs=float(samples.mean()),medianMs=float(np.median(samples)),
                minMs=float(samples.min()),maxMs=float(samples.max()),sampleCount=len(samples),
                blockMeansMs=block.tolist(),timedCompiledIDsMatch=True)
        rng=np.random.default_rng(20261028)
        bootstrap=rng.integers(0,12,size=(10000,12))
        a=np.array(result['cells']['blockMeansMs']); b=np.array(result['enumeration']['blockMeansMs'])
        ratios=a[bootstrap].mean(axis=1)/b[bootstrap].mean(axis=1)
        result['cellsVsEnumeration']=dict(meanTimeRatio=float(a.mean()/b.mean()),
            pairedBlockBootstrap95CI=list(map(float,np.quantile(ratios,[.025,.975]))),
            interpretation='Paired repeated measurements from one process/GPU session; not independent experimental campaigns.')
        summary['capacities'][str(k)]=result
    paths=[Path(__file__),EXE,ROOT/'Source/Modules/ReSTIRPathTracing/LFEPIDirect.slang',
        ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cpp',
        ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cs.slang',out/'results.json']
    paths += list(out.glob('selector-profile-k*.csv'))+list(out.glob('*.timed.u32'))+list(out.glob('gpu-profile-k*.log'))
    summary['provenance']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in paths]
    write(out/'profile-results.json',summary)
    print(json.dumps(summary,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','gpu','analyze','profile','analyze-profile'])
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    {'prepare':prepare,'gpu':gpu,'analyze':analyze,'profile':profile,'analyze-profile':analyze_profile}[args.phase](args.out.resolve())


if __name__=='__main__':main()

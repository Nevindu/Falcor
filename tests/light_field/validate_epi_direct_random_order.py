"""Experimental random-order EPIDirect: saved-guide validation and selector-only timing.

All output is explicitly routed to an allocated D: benchmark run. No Mogwai,
scene rendering or matched PT launch. Old selector IDs remain a control only.
"""
from __future__ import annotations
import argparse, bisect, csv, hashlib, itertools, json, math, os, shutil, subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np
import analyze_ea_angular_sampler as oracle

ROOT=Path(__file__).resolve().parents[2]
EXE=ROOT/'build/windows-ninja-msvc/bin/Release/FalcorTest.exe'
SAVED=ROOT/'build/epi-direct-cells/20261028'
MASK=0xffffffff
ARMS=('random-order','interval-fallback','draw0','draw2')

def write(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def fixture(p): return np.fromfile(p,'<u4')[4:].reshape(-1,8)

class RNG:
    def __init__(self,target,seed,round):
        self.state=oracle.hash_scalar(seed ^ oracle.hash_scalar(target ^ 0x52414e44) ^ oracle.hash_scalar(round ^ 0x524f554e))
    def randrange(self,n):
        threshold=((-n)&MASK)%n
        while True:
            self.state=(self.state+0x9e3779b9)&MASK
            product=oracle.hash_scalar(self.state)*n
            if product&MASK>=threshold: return product>>32

def sample(tickets,k,rng,limit):
    """Independent explicit remaining-list reference (GPU uses sorted exclusions)."""
    remaining=list(range(len(tickets))); selected=[]; draws=0
    while remaining and len(selected)<k and draws<limit:
        idx=rng.randrange(len(remaining)); ticket=remaining.pop(idx); draws+=1
        address,valid=tickets[ticket]
        if valid:selected.append(address)
    if remaining and len(selected)<k:
        take=k-len(selected); tail=[]; count=0
        for ticket in remaining:
            address,valid=tickets[ticket]
            if not valid:continue
            count+=1
            slot=count-1 if count<=take else rng.randrange(count)
            if slot<take:
                if slot==len(tail):tail.append(address)
                else:tail[slot]=address
        selected.extend(tail)
    return sorted(selected)

def exact_toys():
    class NeedDraw(Exception):pass
    class Replay:
        def __init__(self,choices):self.choices=iter(choices)
        def randrange(self,n):
            try:return next(self.choices)
            except StopIteration:raise NeedDraw(n)
    tests=[]
    # Duplicate physical address ticket is invalid in one claimed period.
    tickets=[(10,True),(11,False),(12,True),(12,False),(14,True),(15,False),(16,True)]
    for limit in (0,1,2,24):
        pending=[((),Fraction(1))]; histogram=Counter()
        while pending:
            choices,prob=pending.pop()
            try: chosen=sample(tickets,2,Replay(choices),limit)
            except NeedDraw as e:
                n=e.args[0];pending.extend((choices+(i,),prob/n) for i in range(n))
            else:histogram[tuple(chosen)]+=prob
        assert len(histogram)==6 and set(histogram.values())=={Fraction(1,6)}
        tests.append(dict(drawLimit=limit,subsets=6,probabilityEach='1/6 exactly'))
    return tests

def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    for k in (3,6):shutil.copy2(SAVED/f'captured-k{k}.bin',out/f'captured-k{k}.bin')
    rows=fixture(out/'captured-k6.bin')[:4095]
    indices=np.linspace(0,4094,16,dtype=int)
    frequency=[]
    for index in indices:
        for s in range(4096):
            row=rows[index].copy();row[5]=oracle.hash_scalar(100000+s);row[6]=s%3
            frequency.append(row)
    with (out/'frequency-k6.bin').open('wb') as f:
        np.array([1440,2560,len(frequency),6],'<u4').tofile(f);np.array(frequency,'<u4').tofile(f)
    write(out/'protocol.json',dict(scope=__doc__,band=dict(views=4,rows=1,residualPanelPixels=8),
        capacities=[3,6],sourceFixture=str(SAVED),sourceFixtureSHA256=sha(SAVED/'captured-k6.bin'),
        scratch=dict(intervals=64,intervalWords=3,visitedTickets=24,selectedCapacity=8),
        sampling='Uniform unused conservative ticket; certify membership; exact ambiguous fallback; unvisited-only Algorithm R continuation',
        frequencyTargets=indices.tolist(),seedsPerFrequencyTarget=4096,
        exactToyTests=exact_toys(),oldSelectedIDParityRequired=False))

def run_test(out,test,env=None,timeout=1800):
    e=dict(os.environ,FALCOR_DEVMODE='0',PYTHONIOENCODING='utf-8',TEMP=str(out/'scratch'),TMP=str(out/'scratch'))
    (out/'scratch').mkdir(exist_ok=True)
    for k in ('LF_EPI_RANDOM_REPLAY','LF_EPI_RANDOM_EXPORT','LF_EPI_RANDOM_PROFILE','LF_EPI_DIRECT_PROFILE','LF_EPI_DIRECT_REPLAY'):e.pop(k,None)
    e.update(env or {})
    name=test+('-'+Path(e.get('LF_EPI_RANDOM_REPLAY',e.get('LF_EPI_DIRECT_PROFILE',''))).stem if env else '')
    cmd=[str(EXE),'--test-case',test]
    if test!='LightFieldEPIDirectOptions':cmd+=['--device-type','d3d12']
    print('RUN',name,flush=True)
    proc=subprocess.run(cmd,cwd=ROOT,env=e,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
    log=out/(name+'.log')
    if log.exists():
        attempt=1
        while log.with_suffix(f'.attempt{attempt}.log').exists():attempt+=1
        log.rename(log.with_suffix(f'.attempt{attempt}.log'))
    log.write_text(proc.stdout,encoding='utf-8')
    if proc.returncode or '[  PASSED  ] 1 test.' not in proc.stdout or '(Error)' in proc.stdout:
        print(proc.stdout[-16000:]);raise RuntimeError(name)
    print('PASS',name,flush=True)

def gpu(out):
    for test in ('LightFieldEPIDirectOptions','LightFieldEPIDirectRandomOrder'):
        run_test(out,test)
    for k in (3,6):
        run_test(out,'LightFieldEPIDirectRandomReplay',dict(LF_EPI_RANDOM_REPLAY=str(out/f'captured-k{k}.bin'),LF_EPI_RANDOM_EXPORT='1'))
    run_test(out,'LightFieldEPIDirectRandomReplay',dict(LF_EPI_RANDOM_REPLAY=str(out/'frequency-k6.bin')))

def analyze(out):
    config=ROOT/'build/epi-direct-enumeration/20261017/final/native/enum-k6-r2/settings.json'
    cal=Path(json.loads(config.read_text())['options']['lightFieldOptions']['calibrationProfile'])
    display=oracle.Display(json.loads(cal.read_text())['optics'])
    base=fixture(out/'captured-k6.bin')[:4095]
    exported=np.fromfile(out/'captured-k6.bin.tickets.u32','<u4').reshape(-1,256,4)
    tickets={}; pools={};intervals={}
    for i,row in enumerate(base):
        guide=row[:4].copy().view('<f4');key=tuple(map(int,row[:5]));n,cells=map(int,exported[i,0,:2])
        assert n<=255
        ts=[(int(t[0]),bool(t[2])) for t in exported[i,1:1+n]]
        pool=list(map(int,display.pool(int(row[4]),guide,8)))
        assert sorted(id for id,valid in ts if valid)==sorted(pool),('support',i)
        tickets[key]=ts;pools[key]=pool;intervals[key]=cells
    summary=dict(supportTargets=len(tickets),exactSupport=True,capacities={},frequency={})
    for name in ('captured-k3','captured-k6','frequency-k6'):
        rows=fixture(out/(name+'.bin'));k=3 if name.endswith('k3') else 6;arms={}
        for arm in ARMS:
            a=np.fromfile(out/(name+'.bin.'+arm+'.u32'),'<u4').reshape(-1,16)
            assert len(a)==len(rows)
            for i,(row,v) in enumerate(zip(rows,a)):
                key=tuple(map(int,row[:5]));ts=tickets[key];pool=pools[key]
                ids=list(map(int,v[:8][v[:8]!=MASK])); assert len(ids)==len(set(ids))==min(k,len(pool)) and set(ids)<=set(pool)
                limit=0 if arm=='draw0' or arm=='interval-fallback' and intervals[key]>1 else 2 if arm=='draw2' else 24
                expected=sample(ts,k,RNG(*map(int,row[4:7])),limit)
                assert ids==expected,(name,arm,i,ids,expected)
                assert int(v[15])==len(ids)
            arms[arm]=dict(cases=len(a),newCPUSelectedIDsMatch=True,distinct=True,correctFill=True,
                meanSelected=float(a[:,15].mean()),meanMembershipTests=float(a[:,10].mean()),
                meanExactForwards=float(a[:,11].mean()),meanRandomDraws=float(a[:,12].mean()),
                intervalFallbackFraction=float(a[:,13].mean()),drawFallbackFraction=float(a[:,14].mean()),
                meanPeriodVisits=float(a[:,8].mean()))
            if name=='frequency-k6':
                z=[];pairz=[]
                for first in range(0,len(rows),4096):
                    key=tuple(map(int,rows[first,:5]));pool=pools[key];n=len(pool);take=min(k,n)
                    if n<=take:continue
                    data=a[first:first+4096,:8];p=take/n;sd=math.sqrt(4096*p*(1-p))
                    z.extend((int(np.count_nonzero(data==id))-4096*p)/sd for id in pool)
                    if take>1:
                        pp=take*(take-1)/(n*(n-1));ss=math.sqrt(4096*pp*(1-pp))
                        for x,y in itertools.combinations(pool,2):
                            pairz.append((np.count_nonzero(np.any(data==x,axis=1)&np.any(data==y,axis=1))-4096*pp)/ss)
                maxz=max(map(abs,z));maxpair=max(map(abs,pairz));assert maxz<6 and maxpair<6,(arm,maxz,maxpair)
                arms[arm]['frequency']=dict(addressTests=len(z),pairTests=len(pairz),maxAbsAddressZ=maxz,
                    maxAbsPairZ=maxpair,threshold=6,interpretation='PRNG smoke test, not a proof of IID randomness')
        if name.startswith('captured'):
            old=np.fromfile(SAVED/(name+'.bin.cells.u32'),'<u4').reshape(-1,16)
            current=np.fromfile(out/(name+'.bin.cells.u32'),'<u4').reshape(-1,16)
            assert np.array_equal(old,current),'default selector regression'
            arms['defaultControlBitwiseUnchanged']=True
            summary['capacities'][str(k)]=arms
        else:summary['frequency']=arms
        print('VALIDATED',name,flush=True)
    paths=[Path(__file__),EXE,ROOT/'Source/Modules/ReSTIRPathTracing/LFEPIDirect.slang',
        ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cpp',ROOT/'Source/Tools/FalcorTest/Tests/Rendering/LFEPIDirectTests.cs.slang',cal]
    summary['provenance']=[dict(path=str(p),sha256=sha(p)) for p in paths]
    write(out/'results.json',summary)

def profile(out):
    assert json.loads((out/'results.json').read_text())['exactSupport']
    for k in (3,6):
        for repeat in range(3):
            folder=out/f'profile-k{k}-{repeat}';folder.mkdir(exist_ok=True)
            shutil.copy2(out/f'captured-k{k}.bin',folder/f'captured-k{k}.bin')
            run_test(folder,'LightFieldEPIDirectSelectorProfile',dict(LF_EPI_DIRECT_PROFILE=str(folder/f'captured-k{k}.bin'),LF_EPI_RANDOM_PROFILE='1'))
    profile_analysis(out)

def profile_analysis(out):
    summary={'scope':'Complete counter-free selector including interval construction, metadata, draws and fallbacks. Saved guides tiled to 11,059,200 targets; no path rendering.', 'capacities':{}}
    for k in (3,6):
        arms={}
        for arm in ('cells','random-order'):
            means=[];blocks=[]
            for repeat in range(3):
                folder=out/f'profile-k{k}-{repeat}';rows=list(csv.DictReader((folder/f'selector-profile-k{k}.csv').open()))
                values=[float(r['msPerDispatch']) for r in rows if r['arm']==arm];assert len(values)==24
                means.append(float(np.mean(values)))
                blocks.extend(np.mean([float(r['msPerDispatch']) for r in rows if r['arm']==arm and int(r['block'])==b]) for b in range(12))
                actual=np.fromfile(folder/f'{arm}-k{k}.timed.u32','<u4').reshape(-1,8)
                diag=np.fromfile(out/f'captured-k{k}.bin.{arm}.u32','<u4').reshape(-1,16)[:,:8]
                assert np.array_equal(actual,diag),(k,repeat,arm,'timed IDs')
            arms[arm]=dict(meanMs=float(np.mean(means)),processMeansMs=means,blockMeansMs=list(map(float,blocks)),timedIDsMatch=True)
        a=np.array(arms['random-order']['blockMeansMs']);b=np.array(arms['cells']['blockMeansMs'])
        ix=np.random.default_rng(20261105).integers(0,len(a),(10000,len(a)))
        arms['ratio']=float(a.mean()/b.mean());arms['pairedBlockBootstrap95CI']=list(map(float,np.quantile(a[ix].mean(1)/b[ix].mean(1),[.025,.975])))
        summary['capacities'][str(k)]=arms
    summary['hardware']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    write(out/'profile-results.json',summary);print(json.dumps(summary,indent=2))

def report(out):
    validation=json.loads((out/'results.json').read_text());timing=json.loads((out/'profile-results.json').read_text())
    tables=[]
    for k in ('3','6'):
        a=timing['capacities'][k]
        tables.append(f"| {k} | {a['cells']['meanMs']:.6f} | {a['random-order']['meanMs']:.6f} | {a['ratio']:.3f}x |")
    v=validation['capacities']['6']['random-order'];frequency=validation['frequency']['random-order']['frequency']
    text=f'''# Random-order EPIDirect: validated, slower than optimized enumeration

Implemented the optional `epiDirectRandomOrder` sampler. It remains **off by
default**. The saved-guide test shows no selection-time advantage, so no scene
renders, image-error measurements or matched-PT comparisons were launched.
This result applies to the implemented counted-interval/sorted-exclusion sampler;
it does not prove that every possible direct-proposal implementation is slower.

## Complete selector timing

| Requested neighbours | Existing optimized cells, ms | Random order, ms | New / existing |
|---:|---:|---:|---:|
{chr(10).join(tables)}

Hardware: {timing['hardware']}.

Native-size dispatch: 11,059,200 target-rounds, with the saved 4,095 Cornell
guide distribution repeated and seeds varied. Each arm includes interval
construction, selection, metadata access, fallback, sorting and the same
eight-ID output. Counter-free compiled kernels are timed; diagnostic counters
are exported separately. Three independent processes per capacity, twelve
paired ABBA/BAAB blocks per process, two dispatches per timestamp interval,
24 measurements per arm per process. Upload, shader compilation and readback
are outside timestamps. Timed-kernel IDs match diagnostic-kernel IDs.

The JSON contains process means, block timings and paired-block bootstrap
intervals. These intervals describe this replay/session variation, not
cross-scene uncertainty. This is **not full-frame rendering**, not a new
CoffeeMaker profile, and not a prediction of full-render time.

## Sampling and correctness

- 122,880 synthetic GPU cases: four dimensions, four calibrations, both view
  orders, capacities 0/1/3/6/8, four normal/forced-fallback modes. Include edge
  rows, zero/narrow/wide residuals and near-parallel/positive/negative disparity.
- 4,095 saved Cornell targets: literal full-row support matches the production
  calibration; each physical eligible address has one accepting ticket.
- Capacities three and six, two seeds, three rounds: 49,140 target-round cases
  per variant. Every selected subset matches an independent CPU implementation
  of the **new** RNG/sampler; uniqueness, membership and correct fill pass.
- Interval overflow, zero-draw fallback and two-draw continuation are explicitly
  forced. These do not truncate support or introduce extra underfill.
- Exact small-population enumeration gives each of six possible eligible
  two-element subsets probability 1/6 for draw limits 0,1,2,24.
- Sixteen saved targets, 4,096 seeds each: address and pair inclusion frequencies
  pass the predeclared six-standard-deviation smoke check for every variant.
  Normal mode max |z|: {frequency['maxAbsAddressZ']:.3f} (addresses),
  {frequency['maxAbsPairZ']:.3f} (pairs). This checks the PRNG empirically, not IID
  randomness as a mathematical property of a finite seed.
- The disabled-option control's old selected IDs and counters remain bitwise
  identical to the saved optimized enumeration control.

The new sampler preserves the band and distributional intent, **not** the old
selected IDs or rendered pixels. No new image parity claim is made.

## Six-neighbour work and storage

Normal random-order mode averages {v['meanMembershipTests']:.6f} membership tests
versus 25.977045 for the complete optimized scan (self excluded). It averages
{v['meanExactForwards']:.6f} authoritative forward checks versus 0.233211,
{v['meanRandomDraws']:.6f} random ticket draws and {v['meanPeriodVisits']:.6f}
period visits, including fallback, versus 59.369719 without early stopping.

Mean fill remains {v['meanSelected']:.9f}/6; six of 4,095 targets intrinsically
have fewer than six eligible neighbours. Interval overflow occurs in
{100*v['intervalFallbackFraction']:.4f}% of normal saved-guide calls. Draw-budget
continuation occurs in {100*v['drawFallbackFraction']:.4f}%.

There are 64 local interval descriptors of three uints and 24 visited ticket
ranks: 864 bytes of declared per-invocation scratch payload, plus selected IDs
and live geometry. Existing streaming enumeration needs no interval list or
visited array. This is a source-level storage count, **not** native register
allocation, measured local-memory traffic or an explicit spill count.

The profile includes that storage's execution cost. The slower result despite
fewer membership tests establishes that this implementation's added work
outweighs the saved checks. It does not isolate a precise millisecond cost for
register pressure, binary rank search, exclusion-list insertion or divergence.
About 59 geometric period visits are still needed before sampling; most saved
intervals contain only one candidate ticket.

## Implementation and fallback policy

Enable `jointPoolBuilder="EPIDirect"`, `epiDirectCellEnumeration=true`, and
`epiDirectRandomOrder=true` under the existing Point/Continuous constraints.
Leave it false for the production optimized enumerator. The same six-neighbour
band stays at +/-4 continuous views, +/-1 row, +/-8 panel-pixel EPI residual.
No gating, weighting, transport or merge policy was changed.

The new RNG is local to selection and keyed by target/frame seed/round. Uniform
unused ranks use multiply-low rejection. A sorted exclusion list maps the rank
to an unvisited ticket; prefix search decodes its interval. Authoritative
period ownership rejects padded duplicate tickets. FP32 certification and exact
uncertain checks are reused.

If interval storage overflows, perform a full streaming selection before
accepting any prefix. If the draw budget is exhausted, keep accepted neighbours
and run Algorithm R over only unvisited eligible tickets. Previously rejected
tickets are excluded too. The total eligible count is unknown after early
stopping and is not an estimator input.

## Evidence and reproducibility

- `protocol.json`: settings, fixture hash, exact combinatorial checks.
- `results.json`: GPU/CPU parity, fill, sampling frequencies and validation hashes.
- `profile-results.json`, `profile-k*/selector-profile-k*.csv`: final timings.
- `*.tickets.u32`, `*.support.u32`, selected-ID files and GPU test logs.
- `sources-before/`, `sources-after/`, `final-manifest.json`: source/binary provenance.
- `initial-profile/` retains the first timing attempt; final timing resolves only
  the eight queries written by the two-arm profile. The correction does not
  change either selector and the slower result persists.
- `*.attempt*.log` retain earlier test attempts; an initial shader-module
  constant-visibility compile error was repaired before validation/profiling.

No references were rendered or reused for image scoring in this campaign.
Keep the existing optimized selector. A subsequent redesign would need to
reduce both interval/state-management work and candidate checks; changing the
random sampling order alone has not delivered a speedup here.
'''
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    sources=['Source/Modules/ReSTIRPathTracing/'+x for x in ('LFEPIDirect.slang','LightField.h','LightField.cpp','ReSTIRPathTracingLF.cpp')]
    sources += ['Source/Tools/FalcorTest/Tests/Rendering/'+x for x in ('LFEPIDirectTests.cpp','LFEPIDirectTests.cs.slang','LightFieldTests.cpp')]
    sources += ['tests/light_field/validate_epi_direct_random_order.py','docs/light_field/EPIDIRECT_RANDOM_ORDER.md']
    manifest=[]
    for rel in sources:
        p=ROOT/rel;dst=out/'sources-after'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
        manifest.append(dict(path=str(p),snapshot=str(dst),sha256=sha(p)))
    for p in (EXE,EXE.parent/'Falcor.dll',EXE.parent/'plugins/PathTracer.dll'):
        dst=out/'binaries'/p.name;dst.parent.mkdir(exist_ok=True);shutil.copy2(p,dst)
        manifest.append(dict(path=str(p),snapshot=str(dst),sha256=sha(p)))
    write(out/'final-manifest.json',dict(files=manifest,validationBinaryHashRecordedIn='results.json',
        note='Final binary differs from validation only in profile timestamp query-count handling; shader and sampler validation source is unchanged.'))
    write(out/'completion.json',dict(complete=True,validationPassed=True,profileComplete=True,
        faster=False,renderComparisonsRun=False,reason='Complete selector is slower; retain existing default.'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['prepare','gpu','analyze','profile','profile-analysis','report']);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    assert args.out.resolve().drive.lower()=='d:','New evidence must be on D:'
    {'prepare':prepare,'gpu':gpu,'analyze':analyze,'profile':profile,'profile-analysis':profile_analysis,'report':report}[args.phase](args.out.resolve())

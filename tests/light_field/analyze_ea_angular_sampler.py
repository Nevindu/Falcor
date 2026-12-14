"""CPU-only audit of the attached EA sampler against saved native Cornell data.

Never imports renderer controllers, launches executables, or changes a shader.
The attachment is emulated with explicit binary32 operations without FMA.
Its CPU output is NOT claimed to be compiled-HLSL bitwise output.
The full-row Falcor oracle is separately verified against saved GPU enumeration
counts, checksums and selected IDs with the production integer RNG.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAVED = ROOT / 'build/epi-direct-enumeration/20261017/final'
ATTACHMENT = Path(r'C:\Users\nevi\.codex\codex-remote-attachments\01a1291b-1723-7de3-a444-0e4a01af5fec\5BD44A48-B2A7-45BD-B492-64D74193B2CD\1-epi_angular_sampler.hlsl')
OUT = ROOT / 'build/ea-angular-validation/20261027'
F = np.float32
L, B, K, NV = map(F, (18.449, .451077, 5.4876, 66))
S = F(NV / L)
PAR = F(1e-6)
WIDTH, HEIGHT, CAPACITY = 4320, 2560, 6
INVALID = 0xffffffff
MASK = 0xffffffff
GOLDEN = 0x9e3779b9


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, obj):
    def convert(x):
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False,
        default=convert) + '\n', encoding='utf-8')


def hash_scalar(x):
    x &= MASK
    x = ((x ^ (x >> 16)) * 0x7feb352d) & MASK
    x = ((x ^ (x >> 15)) * 0x846ca68b) & MASK
    return (x ^ (x >> 16)) & MASK


def hash32(x):
    x = np.asarray(x, 'u4')
    with np.errstate(over='ignore'):
        x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
        x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
    return x ^ (x >> 16)


def variates(targets, epoch, rnd, draws=24):
    # Production Direct hash/domain and EPI midpoint float conversion. EA takes
    # xi inputs, so this is a specified harness policy, not an RNG from the file.
    base = hash32(np.uint32(epoch) ^ hash32(targets ^ np.uint32(0x45504449)) ^
                  hash32(np.uint32(rnd ^ 0x524f554e)))
    draw = np.arange(draws, dtype='u4')[None, :]
    state = hash32(base[:, None] ^ hash32(draw + np.uint32(0x534c4f54)))
    values = []
    for dim in range(3):
        with np.errstate(over='ignore'):
            h = hash32(state + np.uint32(((dim + 1) * GOLDEN) & MASK))
        values.append((F(h >> 9) + F(.5)) * F(1 / 8388608))
    return values


def phase_micro(n, y):
    n, y = np.asarray(n, 'i8'), np.asarray(y, 'i8')
    return (1000 * ((n * 1000) % 18449) + (451077 * y - 5487600) % 18449000) % 18449000


def ea_u(n, y):
    return F(phase_micro(n, y)) * F(F(1e-6) * S)


def setup(n, y, d):
    n, y, d = np.asarray(n, 'i8'), np.asarray(y, 'i8'), F(d)
    u = ea_u(n, y)
    ds = F(d * S)
    g = F(F(1) - ds)
    par = np.abs(g) < PAR
    k0 = np.floor(F(F(F(n) + F(B * F(y))) - K) / L).astype('i8')
    c = F(F(F(F(n) - F(d * u)) - K) + F(B * F(y)))
    cl = F(c / L)
    lo = np.where(par, k0, np.where(ds < 1, np.floor(F(cl - g)) + 1, np.ceil(cl))).astype('i8')
    hi = np.where(par, k0, np.where(ds < 1, np.floor(cl), np.ceil(F(F(cl + ds) - F(1))) - 1)).astype('i8')
    return dict(n=n, y=y, d=d, u=u, ds=ds, g=g, par=par, k0=k0, lo=lo, hi=hi)


def expand(s):
    return {k: v[..., None] for k, v in s.items()}


def tooth(k, y):
    b = F(F(F(k) * L) + K) - F(B * F(y))
    return b, np.ceil(b).astype('i8'), (np.ceil(F(b + L)) - 1).astype('i8')


def crossing(s, k, y):
    b, _, _ = tooth(k, y)
    den = np.where(s['par'], PAR, s['g'])
    value = F(F(F(s['n']) - F(s['d'] * s['u'])) - F(F(s['d'] * S) * b)) / den
    return np.where(s['par'] & (k == s['k0']), F(s['n']), value).astype('f4')


def intervals(s, k, y, eps):
    _, c0, c1 = tooth(k, y)
    x = crossing(s, k, y)
    e = F(F(eps) / np.maximum(np.abs(s['g']), PAR))
    return np.maximum(np.ceil(F(x - e)).astype('i8'), c0), np.minimum(np.floor(F(x + e)).astype('i8'), c1)


def nearest(s, k, y):
    _, lo, hi = tooth(k, y)
    return np.clip(np.floor(F(crossing(s, k, y) + F(.5))).astype('i8'), lo, hi)


def row_range(s, u_limit, radius):
    gr = F(S * B) / np.where(s['par'], PAR, s['g'])
    agr = np.abs(gr)
    b1 = F(-s['u'] / gr)
    b2 = F(F(F(NV - s['u']) - F(1e-6)) / gr)
    lo = np.maximum(-radius, np.ceil(np.maximum(F(-F(u_limit) / agr), np.minimum(b1, b2)))).astype('i8')
    hi = np.minimum(radius, np.floor(np.minimum(F(F(u_limit) / agr), np.maximum(b1, b2)))).astype('i8')
    lo = np.where(s['par'], 0, lo)
    hi = np.where(s['par'], 0, hi)
    has0 = (lo <= 0) & (hi >= 0)
    count = np.maximum(hi - lo + 1 - has0, 0)
    return lo, hi, has0, count


def two_stage(s, eps, xi1, xi2):
    count = s['hi'] - s['lo'] + 1
    skip = (count > 1) & (eps < np.abs(s['g'])) & ~s['par']
    k = s['lo'] + F(xi1 * F(count - skip)).astype('i8')
    k += skip & (k >= s['k0'])
    _, c0, c1 = tooth(k, s['y'])
    lo, hi = intervals(s, k, s['y'], eps)
    nn = nearest(s, k, s['y'])
    empty = lo > hi
    lo, hi = np.where(empty, nn, lo), np.where(empty, nn, hi)
    has_target = (k == s['k0']) & (lo <= s['n']) & (s['n'] <= hi)
    count = hi - lo + 1 - has_target
    n = lo + F(xi2 * F(np.maximum(count, 1))).astype('i8')
    n += has_target & (n >= s['n'])
    side = np.where(xi2 < .5, -1, 1)
    alt = s['n'] + side
    alt = np.where((alt < c0) | (alt > c1), s['n'] - side, alt)
    n = np.where(count == 0, alt, n)
    return n, np.broadcast_to(s['y'], n.shape), empty | (count == 0)


def combined(s, eps, u_limit, radius, xis):
    lo, hi, has0, count = row_range(s, u_limit, radius)
    j = np.minimum(F(xis[0] * F(count + 1)).astype('i8'), count)
    in_row = j == count
    ni, yi, fallback = two_stage(s, eps, xis[1], xis[2])
    r = lo + j
    r += has0 & (r >= 0)
    yo = s['y'] + r
    no = nearest(s, s['k0'], yo)
    n, y = np.where(in_row, ni, no), np.where(in_row, yi, yo)
    ok = (n >= 0) & (n < WIDTH) & (y >= 0) & (y < HEIGHT)
    return n, y, ok, in_row & fallback, in_row


class Display:
    def __init__(self, optics):
        self.optics, self.cache = optics, {}
        self.x = np.arange(WIDTH, dtype='f4')

    def row(self, y):
        if y not in self.cache:
            t = F(3 * y * float(F(self.optics['tanTilt'])))
            v = F(self.x.astype('f8') + float(t))
            v = F(v.astype('f8') - float(F(self.optics['offset'])))
            raw = F(v.astype('f8') / float(F(self.optics['lineCount'])))
            phase = F(raw - np.floor(raw))
            scaled = F(phase.astype('f8') * 66)
            self.cache[y] = -F(scaled.astype('f8') - 33), np.floor(scaled).astype('i4')
        return self.cache[y]

    def pool(self, target, guide, radius_px, u_limit=4, row_radius=1):
        # Independent full physical-row scan, no analytic inverse or intervals.
        row0 = math.floor(float(F(guide[1] + F(.5))))
        all_ids = []
        for y in range(max(0, row0-row_radius), min(HEIGHT-1, row0+row_radius)+1):
            v = self.row(y)[0]
            dv = F(v - guide[2])
            residual = F(F(self.x - guide[0]) - F(F(3 * guide[3]) * dv))
            ok = (np.abs(residual) <= F(3 * radius_px)) & (np.abs(dv) <= F(u_limit))
            ids = np.flatnonzero(ok) + WIDTH*y
            all_ids.append(ids[ids != target])
        return np.concatenate(all_ids).astype('u4')

    def coordinates(self, ids):
        ids = np.asarray(ids, 'i8')
        valid = (ids >= 0) & (ids < WIDTH * HEIGHT)
        safe = np.clip(ids, 0, WIDTH*HEIGHT-1)
        y, n = np.divmod(safe, WIDTH)
        v = np.empty(ids.shape, 'f4')
        bins = np.empty(ids.shape, 'i4')
        for row in np.unique(y):
            mask = y == row
            vr, br = self.row(int(row))
            v[mask], bins[mask] = vr[n[mask]], 65-br[n[mask]]
        return n, y, v, bins, valid


def select_oracle(pool, target, epoch, rnd):
    rng = hash_scalar(epoch ^ hash_scalar(target ^ 0x454e554d) ^ hash_scalar(rnd ^ 0x524f554e))
    selected = [INVALID]*CAPACITY
    for eligible, candidate in enumerate(pool, 1):
        if eligible <= CAPACITY:
            slot = eligible-1
        else:
            rng = (rng+GOLDEN) & MASK
            slot = (hash_scalar(rng)*eligible) >> 32
        if slot < CAPACITY:
            selected[slot] = int(candidate)
    return sorted(selected)


def unique_rows(ids):
    clean = np.full(ids.shape, INVALID, 'u4')
    for i, row in enumerate(ids):
        u = np.unique(row[row != INVALID])
        clean[i, :len(u)] = u
    return clean


def valid_mask(display, ids, targets, guides, rpx, ulimit=4):
    n, y, view, bins, panel = display.coordinates(ids)
    dv = F(view - guides[:, 2, None])
    residual = F(F(F(n) - guides[:, 0, None]) - F(F(3*guides[:, 3, None])*dv))
    ok = panel & (ids != targets[:, None]) & (np.abs(y-guides[:, 1, None]) <= 1) & (np.abs(dv) <= ulimit) & (np.abs(residual) <= 3*rpx)
    return ok, panel, dv, residual, y, bins


def statistics(display, ids, targets, guides, rpx, reference=None):
    nonself = (ids != INVALID) & (ids != targets[:, None])
    clean = unique_rows(np.where(nonself, ids, INVALID).astype('u4'))
    strict, panel, dv, residual, rows, bins = valid_mask(display, clean, targets, guides, rpx)
    mask = (clean != INVALID) & panel
    counts = mask.sum(1)
    sf = strict.sum(1)
    returned = nonself.sum(1)
    def uniq_per_row(a):
        return np.array([len(np.unique(x[m])) for x,m in zip(a,mask)])
    summary = dict(meanReturnedSlots=float(returned.mean()), meanDistinct=float(counts.mean()),
        duplicateFraction=float((returned-counts).sum()/max(1,returned.sum())),
        meanDistinctInsideBand=float(sf.mean()), fullDistinctFraction=float(np.mean(counts==6)),
        fullDistinctInsideBandFraction=float(np.mean(sf==6)),
        outsideBandFraction=float((mask & ~strict).sum()/max(1,mask.sum())),
        angularOutsideFraction=float((mask & (np.abs(dv)>4)).sum()/max(1,mask.sum())),
        residualOutsideFraction=float((mask & (np.abs(residual)>3*rpx)).sum()/max(1,mask.sum())),
        meanDistinctRows=float(uniq_per_row(rows).mean()), meanDistinctViewBins=float(uniq_per_row(bins).mean()),
        meanAbsViewDelta=float(np.abs(dv[mask]).mean()) if mask.any() else 0.,
        meanAbsResidualPixels=float(np.abs(residual[mask]).mean()/3) if mask.any() else 0.,
        p95AbsResidualPixels=float(np.percentile(np.abs(residual[mask])/3,95)) if mask.any() else 0.)
    if reference is not None:
        overlaps = np.array([len(np.intersect1d(a[a!=INVALID],b[b!=INVALID])) for a,b in zip(clean,reference)])
        summary['meanSelectedIDOverlapWithEnumeration'] = float(overlaps.mean())
    return summary, clean, sf


def possible_support(s, eps, ulimit=4, radius=1):
    # All outcomes of the ideal-continuous-xi combined sampler. Includes invalid
    # panel outcomes to distinguish proposal probability from accepted support.
    lo, hi, has0, count = row_range(s, ulimit, radius)
    probs = {}
    branch_mass = 1/(int(count)+1)
    for r in range(int(lo),int(hi)+1):
        if r == 0: continue
        y = int(s['y'])+r
        n = int(nearest(s,s['k0'],y))
        probs[(n,y)] = probs.get((n,y),0)+branch_mass
    kc = int(s['hi']-s['lo']+1)
    skip = kc>1 and eps<abs(float(s['g'])) and not bool(s['par'])
    ks = np.arange(int(s['lo']),int(s['hi'])+1,dtype='i8')
    if skip: ks=ks[ks!=s['k0']]
    if not len(ks): return probs, True
    lo, hi = intervals(s,ks,s['y'],eps)
    ns = nearest(s,ks,s['y'])
    _,c0,c1=tooth(ks,s['y'])
    for k,l,h,nn,cl,ch in zip(ks,lo,hi,ns,c0,c1):
        vals=list(range(int(l),int(h)+1)) if l<=h else [int(nn)]
        if k==s['k0']: vals=[v for v in vals if v!=s['n']]
        if not vals:
            vals=[]
            for side in (-1,1):
                n=int(s['n'])+side
                vals.append(int(s['n'])-side if n<cl or n>ch else n)
        mass=branch_mass/len(ks)/len(vals)
        for n in vals: probs[(n,int(s['y']))]=probs.get((n,int(s['y'])),0)+mass
    assert abs(sum(probs.values())-1)<1e-8
    return probs, False


def tube_multiset(s, eps):
    ks=np.arange(int(s['lo'])-1,min(int(s['hi'])+1,int(s['lo'])-1+12)+1,dtype='i8')
    lo,hi=intervals(s,ks,s['y'],eps)
    values=[]
    for l,h in zip(lo,hi):
        values.extend(n for n in range(int(l),int(h)+1) if n!=s['n'])
    return np.array(values,'i8'), len(ks)


def edge_checks():
    checks={}
    s=setup(1000,100,F(0))
    n,y,ok,fb,_=combined(s,F(.1),F(.5),1,[F(.5),F(.5),F(.75)])
    residual=float(F(F(n-s['n'])-F(s['d']*F(ea_u(n,y)-s['u']))))
    assert bool(ok) and abs(residual)>.1 and bool(fb)
    checks['forcedFallback']=dict(n=int(n),y=int(y),residualSubpixels=residual,toleranceSubpixels=.1)
    s=setup(1000,100,F(-1))
    lo,hi,_,_=row_range(s,F(.5),1)
    n=int(nearest(s,s['k0'],101)); du=float(F(ea_u(n,101)-s['u']))
    assert (int(lo),int(hi))==(-1,1) and abs(du)>.5
    checks['rowRounding']=dict(n=n,y=101,actualViewDifference=du,viewLimit=.5)
    s=setup(1000,100,F(0)); values,_=tube_multiset(s,50)
    assert 950 not in values
    checks['epsilonPaddingMiss']=dict(validMissedStripe=950,toleranceSubpixels=50)
    s=setup(0,1000,F(0));values,_=tube_multiset(s,1)
    assert -1 in values
    checks['unclippedTube']=dict(invalidStripe=-1)
    s=setup(1000,100,F(L/NV));lo,hi=intervals(s,s['k0'],s['y'],0)
    assert bool(s['par']) and int(lo)==int(hi)==1000
    checks['parallelZeroTolerance']=dict(returnedInterval=[int(lo),int(hi)],note='Exact parallel equation admits entire target tooth; interval collapses to self.')
    return checks


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    started=time.time()
    paths=[Path(__file__),ATTACHMENT,SAVED/'captured-replay.bin.enum.u32',SAVED/'configs.json']
    loaded={};meta=None
    for name in ('enum-k6-r2','direct-on-k6-r2','epi-k6-r2'):
        folder=SAVED/'native'/name
        sample_path=folder/'samples.json';paths.append(sample_path)
        records=read(sample_path);blocks=[];guide_blocks=[]
        for i,record in enumerate(records):
            m=record['neighbors'];meta=m
            p=folder/Path(m['path']).name;gp=Path(str(p)+'.epi-guide.f32')
            paths.extend([p,gp]);g=np.fromfile(gp,'<f4').reshape(-1,4)
            ids=np.fromfile(p,'<u4').reshape(m['rounds'],m['sampleCount'],m['slots'])
            if i==2:
                assert record['seed']==records[0]['seed'] and np.array_equal(ids,blocks[0]) and np.array_equal(g,guide_blocks[0])
            else:
                blocks.append(ids);guide_blocks.append(g)
        loaded[name]=(records[:2],blocks,guide_blocks)
    records,blocks,guide_blocks=loaded['enum-k6-r2']
    n=meta['sampleCount'];assert n==4095 and meta['slots']==6 and meta['rounds']==2
    targets=np.arange(n,dtype='u4')*meta['sampleStride']
    for _,_,gs in loaded.values():
        for g in gs: assert np.array_equal(g,guide_blocks[0])
    guides=guide_blocks[0]
    settings_path=SAVED/'native/enum-k6-r2/settings.json';settings=read(settings_path);paths.append(settings_path)
    calibration=Path(settings['options']['lightFieldOptions']['calibrationProfile']);paths.append(calibration)
    cal=read(calibration);optics=cal['optics'];assert optics['reverseViews']
    display=Display(optics)
    rows,stripes=np.divmod(targets.astype('i8'),WIDTH)
    for i in range(n): assert guides[i,2]==display.row(int(rows[i]))[0][stripes[i]]
    s=setup(stripes,rows,F(-F(3)*guides[:,3]))
    assert np.all(s['lo']<=s['hi'])
    saved_gpu=np.fromfile(SAVED/'captured-replay.bin.enum.u32','<u4').reshape(4,n,16)
    oracle_pools={}
    for rpx in (8.,1.):
        pools=[]
        for i in range(n): pools.append(display.pool(int(targets[i]),guides[i],rpx))
        oracle_pools[rpx]=pools
        if rpx==8:
            counts=np.array([len(p) for p in pools],'u4')
            sums=np.array([int(hash32(p).astype('u8').sum()) & MASK for p in pools],'u4')
            assert np.all(saved_gpu[:,:,13]==counts) and np.all(saved_gpu[:,:,15]==sums)
            for bi,(record,rnd) in enumerate((rec,r) for rec in records for r in range(2)):
                epoch=(record['seed']+GOLDEN*rnd)&MASK
                reconstructed=np.array([select_oracle(p,int(t),epoch,rnd) for p,t in zip(pools,targets)],'u4')
                assert np.array_equal(reconstructed,saved_gpu[bi,:,:6])
                assert np.array_equal(reconstructed,blocks[bi//2][rnd])
            print('ORACLE: all 16,380 saved GPU counts, support checksums and six selected IDs match.',flush=True)
    results=dict(scope='CPU validation only; saved native Cornell, full sampling, Point/Continuous, 4 trees, 2 rounds, 6 slots. No shader compile or render/timing run.',
        uniqueTargets=n,uniqueSeeds=[r['seed'] for r in records],targetRounds=4*n,
        savedBaselineCamera=cal['camera'],band=dict(viewRadius=4,rowRadius=1,residualPixels=[8,1]),
        arithmetic='EA explicit float32 without FMA; compiler contraction and division lowering not validated. Falcor full-row oracle exactly matches archived GPU enumeration.',
        rng='Production hash constants and midpoint [0,1) conversion; target/frame/round/draw/dimension keyed. EA defines no RNG. Exact Algorithm R replay for the saved enumeration control.',
        oracleValidation=dict(allCountsMatch=True,allEligibleHashSumsMatch=True,allSelectedIDsMatch=True,targetRounds=4*n,deterministicRepeatMatches=True,allControlGuidesIdentical=True),
        disparityPixelsPerView=dict(zip(['min','p01','p25','median','p75','p99','max'],map(float,np.percentile(guides[:,3],[0,1,25,50,75,99,100])))),
        fractionOutsideDeclaredTubeDisparityDomain=float(np.mean(np.abs(s['d'])>2.5)),
        edgeChecks=edge_checks(),experiments={})
    saved={name:np.concatenate(blocks).reshape(-1,6) for name,(_,blocks,_) in loaded.items()}
    tiled_targets=np.tile(targets,4);tiled_guides=np.tile(guides,(4,1))
    all_outputs={}
    for rpx in (8.,1.):
        eps=F(3*rpx);pools=oracle_pools[rpx]
        support=[];tube=[];possible_sets=[]
        for i in range(n):
            si={k:v[i] for k,v in s.items()}
            probs,bad=possible_support(si,eps)
            valid={y*WIDTH+x:pr for (x,y),pr in probs.items() if 0<=x<WIDTH and 0<=y<HEIGHT and y*WIDTH+x!=int(targets[i])}
            possible_sets.append(set(valid))
            pool=set(map(int,pools[i]));found=pool.intersection(valid)
            vals=np.array(list(valid),'i8')
            rawu=ea_u(vals%WIDTH,vals//WIDTH) if len(vals) else np.array([])
            own_res=np.abs(F(F(vals%WIDTH-int(stripes[i]))-F(si['d']*F(rawu-si['u']))))
            own_du=np.abs(F(rawu-si['u']))
            own_bad_prob=sum(pr for pr,bad in zip(valid.values(),(own_res>eps)|(own_du>4)) if bad)
            support.append(dict(target=int(targets[i]),poolCount=len(pool),reachable=len(found),
                reachableFraction=len(found)/len(pool) if pool else 1.,proposalSupport=len(valid),
                strictProposalMass=sum(valid[x] for x in found),ownModelOutsideMass=own_bad_prob,
                canFillSix=len(found)>=6, invalidSetup=bad))
            tv,visits=tube_multiset(si,eps)
            axis=np.arange(WIDTH,dtype='i8');ru=ea_u(axis,si['y'])
            res=np.abs(F(F(axis-si['n'])-F(si['d']*F(ru-si['u']))))
            expected=set(map(int,axis[(res<=eps)&(axis!=si['n'])]))
            actual=set(map(int,tv[(tv>=0)&(tv<WIDTH)]));good=actual.intersection(expected)
            tube.append(dict(expected=len(expected),returned=len(tv),unique=len(actual),missed=len(expected-good),
                falsePositive=len(actual-expected),duplicates=len(tv)-len(set(map(int,tv))),outOfPanel=int(np.sum((tv<0)|(tv>=WIDTH))),
                visits=visits,truncated=si['hi']-si['lo']+3>13))
            if (i+1)%1000==0: print(f'SUPPORT r={rpx:g}: {i+1}/{n}',flush=True)
        experiment=dict(poolMean=float(np.mean([len(p) for p in pools])),poolAtLeastSixFraction=float(np.mean([len(p)>=6 for p in pools])),
            support=dict(meanReachableFraction=float(np.mean([p['reachableFraction'] for p in support])),
                meanReachableCount=float(np.mean([p['reachable'] for p in support])),
                reachableAtLeastSixFraction=float(np.mean([p['canFillSix'] for p in support])),
                meanProbabilityInsideFalcorBand=float(np.mean([p['strictProposalMass'] for p in support])),
                meanProbabilityOutsideOwnModelBand=float(np.mean([p['ownModelOutsideMass'] for p in support]))),
            tube=dict(meanOracleEligible=float(np.mean([p['expected'] for p in tube])),
                completeSupportFraction=float(np.mean([p['missed']==0 and p['falsePositive']==0 for p in tube])),
                meanCoverageFraction=float(np.mean([1-p['missed']/p['expected'] if p['expected'] else 1 for p in tube])),
                truncatedPeriodRangeFraction=float(np.mean([p['truncated'] for p in tube])),
                targetsWithDuplicates=int(sum(p['duplicates']>0 for p in tube)),
                targetsWithOutOfPanel=int(sum(p['outOfPanel']>0 for p in tube)),
                targetsWithFalsePositives=int(sum(p['falsePositive']>0 for p in tube)),
                meanPeriodVisitsFirstPass=float(np.mean([p['visits'] for p in tube]))),methods={})
        raw_blocks=[];strict_blocks=[];attempt_blocks=[];fallback=[];inrow=[]
        for record in records:
            for rnd in range(2):
                epoch=(record['seed']+GOLDEN*rnd)&MASK
                xis=variates(targets,epoch,rnd)
                x,y,ok,fb,ir=combined(expand(s),eps,4,1,xis)
                ids=np.where(ok,y*WIDTH+x,INVALID).astype('u4')
                assert np.all(ids[ok]!=np.broadcast_to(targets[:,None],ids.shape)[ok])
                for i in range(n):
                    assert set(map(int,ids[i,ids[i]!=INVALID])).issubset(possible_sets[i]), 'Sampled ID not in independently enumerated proposal outcomes'
                raw_blocks.append(ids[:,:6]);fallback.append(fb[:,:6]);inrow.append(ir[:,:6])
                good=valid_mask(display,ids,targets,guides,rpx)[0]
                selected=np.full((n,6),INVALID,'u4');attempts=np.zeros(n,'i4')
                for i in range(n):
                    accepted=[]
                    for d in range(24):
                        if good[i,d] and int(ids[i,d]) not in accepted: accepted.append(int(ids[i,d]))
                        attempts[i]=d+1
                        if len(accepted)==6: break
                    selected[i,:len(accepted)]=accepted
                strict_blocks.append(selected);attempt_blocks.append(attempts)
        newraw=np.concatenate(raw_blocks);strict=np.concatenate(strict_blocks)
        method_ids={'EA_combined_six_draws':newraw,'EA_combined_strict_24_draw_cap':strict}
        if rpx==8: method_ids.update(saved)
        else:
            method_ids['uniform_exhaustive_1px']=np.concatenate([
                np.array([select_oracle(p,int(t),(rec['seed']+GOLDEN*rnd)&MASK,rnd) for p,t in zip(pools,targets)],'u4')
                for rec in records for rnd in range(2)])
        for name,ids in method_ids.items():
            st,clean,sf=statistics(display,ids,tiled_targets,tiled_guides,rpx,saved['enum-k6-r2'] if rpx==8 else None)
            pairs=clean.reshape(2,2,n,6)
            shared=[];den=0
            for pair in pairs:
                for a,b in zip(pair[0],pair[1]):
                    shared.append(len(np.intersect1d(a[a!=INVALID],b[b!=INVALID])));den+=int(np.sum(b!=INVALID))
            st['roundTwoRepeatedNeighborFraction']=sum(shared)/max(1,den)
            st['meanCommonIDsAcrossRounds']=float(np.mean(shared))
            per_target=sf.reshape(4,n).mean(0)
            st['meanInsideBandApprox95CI']=list(map(float,[per_target.mean()-1.96*per_target.std(ddof=1)/math.sqrt(n),per_target.mean()+1.96*per_target.std(ddof=1)/math.sqrt(n)]))
            experiment['methods'][name]=st;all_outputs[f'r{rpx:g}_{name}']=ids
        domain=np.abs(s['d'])<=2.5
        domain_tile=np.tile(domain,4)
        assert domain.any()
        ds=[p for p,m in zip(support,domain) if m]
        dt=[p for p,m in zip(tube,domain) if m]
        experiment['withinDeclaredTubeDisparityDomain']=dict(targets=int(domain.sum()),targetRounds=int(domain_tile.sum()),
            meanReachableFraction=float(np.mean([p['reachableFraction'] for p in ds])),
            meanEligibleCount=float(np.mean([p['poolCount'] for p in ds])),
            tubeCompleteSupportFraction=float(np.mean([p['missed']==0 and p['falsePositive']==0 for p in dt])),
            tubeMeanCoverageFraction=float(np.mean([1-p['missed']/p['expected'] if p['expected'] else 1 for p in dt])),
            tubeTruncatedRangeFraction=float(np.mean([p['truncated'] for p in dt])),
            methods={name:statistics(display,ids[domain_tile],tiled_targets[domain_tile],tiled_guides[domain_tile],rpx)[0]
                     for name,ids in method_ids.items()})
        experiment['sampledSupportCheck']=dict(allGeneratedIDsReachable=True,drawsChecked=4*n*24)
        experiment['methods']['EA_combined_six_draws']['fallbackDrawFraction']=float(np.concatenate(fallback).mean())
        experiment['methods']['EA_combined_six_draws']['targetRowDrawFraction']=float(np.concatenate(inrow).mean())
        experiment['methods']['EA_combined_strict_24_draw_cap']['meanDrawAttempts']=float(np.concatenate(attempt_blocks).mean())
        experiment['methods']['EA_combined_strict_24_draw_cap']['note']='Diagnostic wrapper only: reject outside Falcor band/self/duplicates, first six accepted, at most 24 total draws. Not an implemented renderer selector.'
        results['experiments'][f'residual_{rpx:g}px']=experiment
        write(out/f'support_{rpx:g}px.json',dict(combined=support,tube=tube))
        print(f'COMPLETE r={rpx:g}: '+json.dumps(experiment['methods']['EA_combined_six_draws']),flush=True)
    np.savez_compressed(out/'selected_ids.npz',targets=targets,guides=guides,**all_outputs)
    paths=list(dict.fromkeys(paths))
    results['provenance']=[dict(path=str(p.resolve()),sha256=sha(p)) for p in paths]
    results['analysisWallSeconds']=time.time()-started
    write(out/'results.json',results)
    lines=['# Attached EA angular sampler: saved Cornell CPU validation','',
      '**No rendering, GPU timing, or renderer modification was performed.**','',
      'The attached HLSL is emulated using explicit binary32 operations without FMA. Its new IDs are CPU results, not GPU-compiled HLSL validation. The exhaustive Falcor oracle independently scans complete panel rows and reproduces all saved GPU enumeration counts, eligible-address hash sums, and selected IDs.','',
      f"Data: {n:,} physical targets × two unique seeds × two rounds = {4*n:,} target-rounds. Seeds: {results['uniqueSeeds']}. Native 1440×2560 Cornell, full sampling, point rays with Continuous view coordinates, four initial trees, six requested neighbours. The historical control's per-view spacing is {cal['camera']['viewSpacing']*1000:.6f} mm; the stored baseline convention gives {cal['camera']['totalBaseline']*1000:.6f} mm. These are not the later 69.7 mm results.",'',
      'All controls have bitwise-identical primary guides. The saved deterministic repeat matches. Main band: ±4 continuous views, target row ±1, ±8 logical-pixel horizontal residual. Attachment arguments: U=4, R=1, eps=24 subpixels, D=-3*savedShear for reversed views. A separate eps=3 (one-pixel) sensitivity arm is included. No world-space normal/depth gate is applied.','',
      'Raw EA means six independent combined calls. Strict EA is a CPU diagnostic wrapper that rejects outside-band/self/duplicate addresses and permits at most 24 total draws for six distinct neighbours. It changes acceptance, not the underlying proposal support. Uniform EPI has different support: its outside-band percentage is a cross-domain diagnostic, not an EPI correctness failure.','',
      '## Eight-pixel band','',
      '| Method | Returned / 6 | Distinct / 6 | Distinct inside band / 6 | Full valid six | Duplicate draws | Outside band, distinct | Mean distinct rows | Mean distinct view bins |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    main=results['experiments']['residual_8px']
    for name,st in main['methods'].items():
        lines.append(f"| {name} | {st['meanReturnedSlots']:.4f} | {st['meanDistinct']:.4f} | {st['meanDistinctInsideBand']:.4f} | {100*st['fullDistinctInsideBandFraction']:.2f}% | {100*st['duplicateFraction']:.2f}% | {100*st['outsideBandFraction']:.2f}% | {st['meanDistinctRows']:.3f} | {st['meanDistinctViewBins']:.3f} |")
    lines+=['','## Neighbour geometry and round diversity','',
      '| Method | Mean absolute view delta | Mean absolute horizontal residual (px) | p95 residual (px) | Round-two repeated IDs | Mean IDs shared with enumeration |',
      '|---|---:|---:|---:|---:|---:|']
    for name,st in main['methods'].items():
        lines.append(f"| {name} | {st['meanAbsViewDelta']:.3f} | {st['meanAbsResidualPixels']:.3f} | {st['p95AbsResidualPixels']:.3f} | {100*st['roundTwoRepeatedNeighborFraction']:.2f}% | {st['meanSelectedIDOverlapWithEnumeration']:.3f} |")
    for key,e in results['experiments'].items():
        su=e['support'];tu=e['tube']
        lines+=['',f'## {key}: exhaustive support and tube API','',
          f"The Falcor band has {e['poolMean']:.3f} eligible addresses on average; {100*e['poolAtLeastSixFraction']:.2f}% of targets have at least six.",
          f"The combined sampler can reach {100*su['meanReachableFraction']:.2f}% of each target's eligible set on average ({su['meanReachableCount']:.3f} addresses). Only {100*su['reachableAtLeastSixFraction']:.2f}% of targets have six reachable eligible addresses. Its mean probability mass inside the Falcor band is {100*su['meanProbabilityInsideFalcorBand']:.2f}%; probability outside its own decimal-model angular/residual bounds is {100*su['meanProbabilityOutsideOwnModelBand']:.2f}%.",'',
          f"The separate row-only EA_SampleTubeUniform API is not called by the combined sampler. Compared with exhaustive enumeration of its OWN float32 decimal-phase row tube, mean coverage is {100*tu['meanCoverageFraction']:.2f}%; complete/correct support occurs at {100*tu['completeSupportFraction']:.2f}% of targets. The 13-period loop truncates the planned period range at {100*tu['truncatedPeriodRangeFraction']:.2f}% of targets. {tu['targetsWithOutOfPanel']} targets count off-panel addresses, {tu['targetsWithDuplicates']} double-count at least one address, and {tu['targetsWithFalsePositives']} include an address outside their own tube."]
    lines+=['','## Low-disparity subset: |D| ≤ 2.5 subpixels/view','',
      'This separates the standalone tube function\'s declared disparity domain from the wider historical scene. The combined sampler has no 13-period cap. Counts and support use the same real saved guides, with no disparity rescaling.','',
      '| Residual radius | Targets | Method | Distinct / 6 | Distinct inside band / 6 | Full valid six |',
      '|---|---:|---|---:|---:|---:|']
    for key,e in results['experiments'].items():
        subset=e['withinDeclaredTubeDisparityDomain']
        for name,st in subset['methods'].items():
            lines.append(f"| {key} | {subset['targets']} | {name} | {st['meanDistinct']:.4f} | {st['meanDistinctInsideBand']:.4f} | {100*st['fullDistinctInsideBandFraction']:.2f}% |")
    for key,e in results['experiments'].items():
        subset=e['withinDeclaredTubeDisparityDomain']
        lines+=['',f"Within-domain tube coverage for {key}: {100*subset['tubeMeanCoverageFraction']:.2f}%; complete/correct support at {100*subset['tubeCompleteSupportFraction']:.2f}% of targets; range truncation {100*subset['tubeTruncatedRangeFraction']:.2f}%.",'']
    lines+=['','## One-pixel sensitivity','',
      '| Method | Distinct inside band / 6 | Full valid six | Outside band, distinct |',
      '|---|---:|---:|---:|']
    for name,st in results['experiments']['residual_1px']['methods'].items():
        lines.append(f"| {name} | {st['meanDistinctInsideBand']:.4f} | {100*st['fullDistinctInsideBandFraction']:.2f}% | {100*st['outsideBandFraction']:.2f}% |")
    lines+=['','## Interpretation and limits','',
      '- Rejection alone cannot recover eligible addresses that the proposal never reaches. The support audit is deterministic over the stated float32 emulation; coverage does not depend on the chosen random seeds.',
      '- Repeated raw calls are with replacement. A nonempty returned slot is not a distinct admissible neighbour. Period/row probability weighting and forced fallbacks change the distribution.',
      '- A small residual is a geometric diagnostic, not evidence of lower rendering error or successful transport. No new RMSE, relRMSE, MAPE or frame times are claimed.',
      '- The 13-period cap affects only the standalone uniform tube API, not the combined sampler. This saved scene exceeds its declared disparity envelope; fraction outside |D|≤2.5: '+f"{100*results['fractionOutsideDeclaredTubeDisparityDomain']:.2f}%.",
      '- Approximate fill intervals in results.json average the four seed/round observations per target before using a target-level normal interval. These are descriptive uncertainty summaries for the sampled panel, not independent render-error confidence intervals.',
      '- Independently enumerated possible outcomes contain every sampled combined ID: 393,120 draws checked per residual radius. There is no new GPU selected-ID parity claim for the attached shader.',
      '- The uniform EPI and occupied EPIDirect control IDs are archived GPU outputs for the exact same guides. Renderer implementation has evolved since capture; no new performance or image parity claim is made about the current executable.',
      '- Preserve the current forward calibration, derive intervals from the full requested band, enforce unique period ownership, and sample distinct global address ranks before considering GPU integration. Do not silently change the renderer calibration to the decimal integer oracle.','',
      '## Reproduction','',
      'Run tests/light_field/analyze_ea_angular_sampler.py using Python with NumPy. results.json records the full paths and SHA-256 hashes of the attachment, harness, guides, saved IDs, configurations and GPU enumeration replay. selected_ids.npz stores all tested IDs; support_8px.json and support_1px.json store per-target support audits.','',
      '### CPU edge-case checks','', '```json',json.dumps(results['edgeChecks'],indent=2),'```','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(report=str(out/'REPORT.md'),seconds=results['analysisWallSeconds'],oracle=results['oracleValidation']),indent=2),flush=True)


if __name__=='__main__':
    main()

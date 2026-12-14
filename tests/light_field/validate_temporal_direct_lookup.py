"""Offline point-history address validation. Does not load or launch a renderer.

Compares arithmetic shortlists to a literal CPU port of LFTemporalDomains' bounded
exhaustive search. Geometry rejection is a diagnostic proxy, using an analytical
Cornell model checked against saved GPU hits; it is not a temporal transport test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SAVED = ROOT / 'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing'
OUT = ROOT / 'output/temporal-direct-lookup-validation'
F = np.float32
INVALID = np.int64(0xffffffff)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, value):
    Path(p).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stats(a):
    a = np.asarray(a, dtype='f8').ravel()
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(count=0)
    return dict(count=len(a), mean=float(a.mean()), **dict(zip(
        ['min', 'median', 'p95', 'p99', 'max'], map(float, np.percentile(a, [0, 50, 95, 99, 100])))))


class Display:
    def __init__(self, profile):
        self.profile = profile
        self.width = profile['panel']['width']
        self.height = profile['panel']['height']
        self.stripes = self.width * 3
        opt = profile['optics']
        self.P, self.tilt, self.O = map(F, [opt['lineCount'], opt['tanTilt'], opt['offset']])
        self.N = opt['viewCount']
        self.sign = -1 if opt['reverseViews'] else 1
        self.L = np.array(profile['filter']['variants']['truncatedAnisotropicGaussian']['choleskyL'], 'f4')
        self.inv = np.linalg.inv(self.L.astype('f8'))
        self.slope = self.sign * self.N / float(self.P)
        self.extent = float(F(F(2) * self.P / F(3)))

    def view(self, k, y):
        """Rounded calibration sequence from LightField.slang, Continuous mode."""
        ty = (3 * np.asarray(y, 'f8') * float(self.tilt)).astype('f4')
        total = (np.asarray(k, 'f8') + ty.astype('f8')).astype('f4')
        numerator = (total.astype('f8') - float(self.O)).astype('f4')
        raw = (numerator.astype('f8') / float(self.P)).astype('f4')
        phase = (raw - np.floor(raw)).astype('f4')
        scaled = (phase.astype('f8') * self.N).astype('f4')
        return self.sign * (scaled.astype('f8') - self.N / 2).astype('f4')

    def centers(self, ids):
        ids = np.asarray(ids, 'i8')
        k, y = ids % self.stripes, ids // self.stripes
        return np.stack([k, y, self.view(k, y)], -1).astype('f4')

    def metric(self, d, fused=False):
        """Explicit FP32 standardOffset/dot; optional fused sum sensitivity arm."""
        d = np.asarray(d, 'f4')
        z0 = (d[..., 0] / self.L[0, 0]).astype('f4')
        z1 = ((d[..., 1] - F(self.L[1, 0] * z0)) / self.L[1, 1]).astype('f4')
        if fused:
            dot = (self.L[2, 0].astype('f8') * z0.astype('f8') +
                   self.L[2, 1].astype('f8') * z1.astype('f8')).astype('f4')
        else:
            dot = F(F(self.L[2, 0] * z0) + F(self.L[2, 1] * z1))
        z2 = F(F(d[..., 2] - dot) / self.L[2, 2])
        if fused:
            return (z0.astype('f8')**2 + z1.astype('f8')**2 + z2.astype('f8')**2).astype('f4')
        return F(F(F(z0*z0) + F(z1*z1)) + F(z2*z2))

    def bounds(self, q, channel):
        px = F(F(q[:, 0] - channel.astype('f4')) / F(3))
        lo = np.stack([np.ceil(F(px-F(self.extent))), np.ceil(F(q[:, 1]-F(8)))], -1).astype('i8')
        hi = np.stack([np.floor(F(px+F(self.extent))), np.floor(F(q[:, 1]+F(8)))], -1).astype('i8')
        lo = np.maximum(lo, [0, 0]); hi = np.minimum(hi, [self.width-1, self.height-1])
        return lo, hi

    def choose(self, q, c, x, y, valid=None, fused=False):
        x, y = np.broadcast_arrays(x, y)
        lo, hi = self.bounds(q, c)
        good = ((x >= lo[:, None, 0]) & (x <= hi[:, None, 0]) &
                (y >= lo[:, None, 1]) & (y <= hi[:, None, 1]))
        if valid is not None:
            good &= valid
        k = 3*x+c[:, None]
        ids = y*self.stripes+k
        centers = np.stack([k, y, self.view(k, y)], -1).astype('f4')
        distance = self.metric(F(centers-q[:, None]), fused=fused)
        distance = np.where(good, distance, np.inf)
        # Tie rule matches insert(): smaller distance, then smaller address.
        best = np.min(distance, axis=1)
        chosen = np.min(np.where(good & (distance == best[:, None]), ids, INVALID), axis=1)
        # Cardinal shortcut of production point lookup, before enumeration.
        px = np.rint(F(F(q[:, 0]-c.astype('f4'))/F(3))).astype('i8')
        py = np.rint(q[:, 1]).astype('i8')
        cardinal_id = py*self.stripes+3*px+c
        cardinal = ((px >= 0) & (px < self.width) & (py >= 0) & (py < self.height) &
                    np.all(q == self.centers(cardinal_id), axis=1))
        chosen = np.where(cardinal, cardinal_id, chosen)
        best = np.where(cardinal, F(0), best)
        return dict(ids=chosen, distance=best,
                    checks=np.where(cardinal, 1, good.sum(axis=1)),
                    cardinal=cardinal, theoreticalMax=x.shape[1])

    def exhaustive(self, q, c, fused=False):
        lo, hi = self.bounds(q, c)
        # 26 x 17 covers the complete source window, independently of periods.
        xx, yy = np.meshgrid(np.arange(26), np.arange(17))
        return self.choose(q, c, lo[:, None, 0]+xx.ravel(), lo[:, None, 1]+yy.ravel(), fused=fused)

    def arithmetic(self, q, c, rows=1, kind='metric', periods=1):
        """Two lattice points per affine cell, or a simple inverse-view control.

        Each cell's unrounded view is affine in k. Minimize the same quadratic
        metric over that cell, round to adjacent same-channel lattice addresses,
        and score with the exact rounded calibration. No history data is read.
        """
        q64 = q.astype('f8')
        phi = self.sign*q64[:, 2]/self.N+.5
        m0 = np.rint((q64[:, 0]+3*float(self.tilt)*q64[:, 1]-float(self.O))/float(self.P)-phi).astype('i8')
        rr, mm = np.meshgrid(np.arange(-rows, rows+1), np.arange(-periods, periods+1), indexing='ij')
        y = np.rint(q[:, 1]).astype('i8')[:, None]+rr.ravel()
        m = m0[:, None]+mm.ravel()
        ty = (3*y.astype('f8')*float(self.tilt)).astype('f4').astype('f8')
        left = float(self.P)*m-ty+float(self.O)
        right = left+float(self.P)
        if kind == 'inverse':
            k = left+float(self.P)*np.clip(phi[:, None], 0, np.nextafter(1., 0.))
            x = np.rint((k-c[:, None])/3).astype('i8')
            return self.choose(q, c, x, y)
        # z(k) = A*(k-qk)+B. Minimum is qk-dot(A,B)/dot(A,A).
        at_query = self.sign*self.N*((q64[:, None, 0]-left)/float(self.P)-.5)
        a = self.inv @ np.array([1., 0., self.slope])
        b = np.stack([np.zeros_like(left), y-q64[:, None, 1], at_query-q64[:, None, 2]], -1) @ self.inv.T
        optimum = q64[:, None, 0]-np.sum(b*a, -1)/np.dot(a, a)
        lo, hi = self.bounds(q, c)
        # Conservative outward guard for rounded calibration at period boundaries.
        guard = .003
        first = np.maximum(np.ceil((left-guard-c[:, None])/3), lo[:, None, 0]).astype('i8')
        last = np.minimum(np.floor((right+guard-c[:, None])/3), hi[:, None, 0]).astype('i8')
        xf = (optimum-c[:, None])/3
        x = np.stack([np.floor(xf), np.ceil(xf)], -1).astype('i8')
        x = np.minimum(np.maximum(x, first[..., None]), last[..., None])
        yy = np.repeat(y, 2, axis=1)
        good = np.repeat(first <= last, 2, axis=1)
        return self.choose(q, c, x.reshape(len(q), -1), yy, good)

    def projected(self, q, c, extra_x=0, extra_y=0):
        """Project onto a calibrated period strip, then round a fixed shortlist.

        Go's profile whitening cancels the affine phase slope almost exactly.
        Thus within a period the ideal metric is Euclidean in (stripe,row) plus
        a period-constant penalty. Project onto the strip clipped to the source
        window; only round columns near that projected optimum. This is a
        calibration-space projection, with no depth or EPI disparity involved.
        """
        qq=q.astype('f8');b=3*float(self.tilt);p=float(self.P)
        lo,hi=self.bounds(q,c)
        kl=3*lo[:,0]+c;kh=3*hi[:,0]+c;yl=lo[:,1];yh=hi[:,1]
        phi=self.sign*qq[:,2]/self.N+.5
        m0=np.rint((qq[:,0]+b*qq[:,1]-float(self.O))/p-phi).astype('i8')
        first=np.floor((kl+b*yl-float(self.O))/p).astype('i8')
        last=np.floor((kh+b*yh-float(self.O))/p).astype('i8')
        m0=np.minimum(np.maximum(m0,first),last)
        m=m0[:,None]+np.arange(-1,2)
        low=m*p+float(self.O);high=low+p
        k0=np.minimum(np.maximum(qq[:,0],kl),kh)[:,None]
        y0=np.minimum(np.maximum(qq[:,1],yl),yh)[:,None]
        phase=k0+b*y0
        edge=np.minimum(np.maximum(phase,low),high)
        inside=(phase>=low)&(phase<high)
        yl2=np.maximum(yl[:,None],(edge-kh[:,None])/b)
        yh2=np.minimum(yh[:,None],(edge-kl[:,None])/b)
        yp=(qq[:,None,1]+b*(edge-qq[:,None,0]))/(1+b*b)
        yp=np.minimum(np.maximum(yp,yl2),yh2)
        kp=np.where(inside,k0,edge-b*yp)
        xf=(kp-c[:,None])/3
        offsets=np.arange(-extra_x,2+extra_x)
        x=np.floor(xf).astype('i8')[...,None]+offsets
        x=np.minimum(np.maximum(x,lo[:,None,None,0]),hi[:,None,None,0])
        k=3*x+c[:,None,None]
        # Do not use guards to silently redefine membership: score the resulting
        # actual address with the rounded forward calibration, even at a wrap.
        ymin=np.maximum(np.ceil((low[...,None]-k)/b),yl[:,None,None]).astype('i8')
        ymax=np.minimum(np.ceil((high[...,None]-k)/b)-1,yh[:,None,None]).astype('i8')
        yc=np.minimum(np.maximum(np.rint(qq[:,None,None,1]).astype('i8'),ymin),ymax)
        y=yc[...,None]+np.arange(-extra_y,extra_y+1)
        x=np.broadcast_to(x[...,None],y.shape)
        good=np.broadcast_to(((yl2<=yh2)|inside)[...,None,None],y.shape)
        return self.choose(q,c,x.reshape(len(q),-1),y.reshape(len(q),-1),good.reshape(len(q),-1))


def cornell_hit(origins, directions):
    """Analytical planes/OBBs of the saved diffuse Cornell scene, no shading."""
    o, d = np.asarray(origins, 'f8'), np.asarray(directions, 'f8')
    ts = np.full(len(o), np.inf); obj = np.zeros(len(o), 'i4'); normal = np.zeros_like(o)
    def commit(t, accept, label, n):
        take = accept & (t > 0) & (t < ts)
        ts[take] = t[take]; obj[take] = label
        normal[take] = n if np.asarray(n).ndim == 1 else n[take]
    planes = [(1,0.,[-.275,-.28],[.275,.28],1,[0,1,0]),
              (1,.55,[-.275,-.28],[.275,.28],2,[0,-1,0]),
              (2,-.275,[-.275,-.005],[.275,.555],3,[0,0,1]),
              (0,-.275,[0,-.28],[.55,.28],4,[1,0,0]),
              (0,.275,[0,-.28],[.55,.28],5,[-1,0,0]),
              (1,.549,[-.065,-.065],[.065,.065],8,[0,-1,0])]
    with np.errstate(divide='ignore', invalid='ignore'):
        for axis, p, lo, hi, label, n in planes:
            t = (p-o[:, axis])/d[:, axis]
            axes = [a for a in range(3) if a != axis]
            point = o[:, axes]+t[:, None]*d[:, axes]
            commit(t, np.all((point >= lo) & (point <= hi), 1), label, n)
        for center, size, angle, label in [([-.093,.165,-.071],[.165,.33,.165],-1.27,6),
                                           ([.09,.0825,.111],[.165,.165,.165],-.29,7)]:
            co, si = np.cos(angle), np.sin(angle)
            rot = np.array([[co,0,si],[0,1,0],[-si,0,co]])
            local_o = (o-center)@rot; local_d = d@rot
            lower = (-np.array(size)/2-local_o)/local_d
            upper = (np.array(size)/2-local_o)/local_d
            near, far = np.minimum(lower, upper), np.maximum(lower, upper)
            tn, tf = near.max(1), far.min(1)
            outside = tn > 0; t = np.where(outside, tn, tf)
            axis = np.where(outside, near.argmax(1), far.argmin(1))
            n = np.zeros_like(o)
            n[np.arange(len(o)), axis] = np.where(outside, -1, 1)*np.sign(local_d[np.arange(len(o)), axis])
            commit(t, (tf >= tn) & (tf > 0), label, n@rot.T)
        position = np.where((obj != 0)[:, None], o+ts[:, None]*d, 0)
    return position, normal, obj


def rays(display, ids, camera, previous_shift=0.):
    q = display.centers(ids).astype('f8')
    spacing = display.profile['camera']['viewSpacing']
    convergence = display.profile['camera']['convergenceDistance']
    focal = display.height*camera['focalLength']/camera['frameHeight']
    eye = q[:, 2]*spacing
    origin = np.broadcast_to(camera['position'], (len(q), 3)).copy()
    origin[:, 0] += eye+previous_shift
    direction = np.stack([((q[:, 0]+.5)/3-display.width/2)/focal-eye/convergence,
                          -(q[:, 1]+.5-display.height/2)/focal, -np.ones(len(q))], -1)
    return origin, direction


def validate_saved(display, camera, raw):
    ids = raw['target_targetID'][0,0].astype('i8')
    tp = np.stack([raw['target_'+k][0,0] for k in ['px','py','pz']], -1)
    tn = np.stack([raw['target_'+k][0,0] for k in ['nx','ny','nz']], -1)
    assert np.array_equal(display.centers(ids)[:,2].view('u4'), raw['target_view'][0,0].view('u4'))
    # Eight seeds/three rounds repeat the same target geometry, not 24 independent samples.
    for key in ['targetID','px','py','pz','nx','ny','nz','view']:
        assert np.all(raw['target_'+key] == raw['target_'+key][0,0])
    donor = raw['donor_sourceID'].reshape(-1).astype('i8')
    valid = donor != INVALID
    donor = donor[valid]
    unique, idx = np.unique(donor, return_index=True)
    dv = raw['donor_view'].reshape(-1)[valid][idx]
    assert np.array_equal(display.centers(unique)[:,2].view('u4'), dv.view('u4'))
    dp = np.stack([raw['donor_'+k].reshape(-1)[valid][idx] for k in ['px','py','pz']], -1)
    dn = np.stack([raw['donor_'+k].reshape(-1)[valid][idx] for k in ['nx','ny','nz']], -1)
    allids = np.r_[ids,unique]; allp = np.concatenate([tp,dp]); alln = np.concatenate([tn,dn])
    p,n,obj = cornell_hit(*rays(display, allids, camera))
    hit = np.sum(alln*alln, -1) > .5
    err = np.linalg.norm(p[hit]-allp[hit], axis=1)
    ndot = np.sum(n[hit]*alln[hit], axis=1)
    result = dict(savedTargets=len(ids), uniqueSavedDonors=len(unique),
                  hitMissDisagreements=int(np.count_nonzero((obj != 0) != hit)),
                  hitPositionErrorMeters=stats(err), normalDot=stats(ndot),
                  calibratedTargetViewsBitwise=True, calibratedDonorViewsBitwise=True,
                  savedTargetGeometryIdenticalAcrossSeeds=True)
    assert result['hitMissDisagreements'] == 0, result
    assert err.max() < 1e-4 and ndot.min() > .999, result
    return ids,tp,tn,result


def proxy_geometry(display, camera, ids, shifts, target_pos, target_normal):
    valid = ids != INVALID
    safe = np.where(valid, ids, 0)
    o,d = rays(display, safe, camera)
    o[:,0] -= shifts
    p,n,obj = cornell_hit(o,d)
    target_hit = np.sum(target_normal*target_normal, -1) > .5
    both = valid & target_hit & (obj != 0)
    delta = p-target_pos
    # Declared diagnostic only: current disk normal/depth-like geometry test.
    td = np.linalg.norm(target_pos-np.array(camera['position']), axis=1)
    old_origin = np.broadcast_to(camera['position'], p.shape).copy(); old_origin[:,0] -= shifts
    sd = np.linalg.norm(p-old_origin, axis=1)
    dot = np.sum(n*target_normal, -1)
    gate = both & (dot >= .5) & (abs(sd-td) < .1*td)
    same_plane = both & (dot > .999) & (abs(np.sum(delta*target_normal, -1)) < 1e-5)
    return dict(gate=gate, samePlane=same_plane, both=both,
                distance=np.where(both,np.linalg.norm(delta,axis=1),np.nan),
                targetHit=target_hit)


def summarize(display, q, out, oracle):
    good = out['ids'] != INVALID
    reference_good = oracle['ids'] != INVALID
    both = good & reference_good
    coord = display.centers(np.where(good, out['ids'], 0)).astype('f8')
    delta = coord-q.astype('f8')
    match = out['ids'] == oracle['ids']
    return dict(queries=len(q), idAgreement=float(match.mean()),
                mismatchedIDs=int(np.count_nonzero(~match)),
                noAddressFraction=float((~good).mean()),
                lostAddressCount=int(np.count_nonzero(~good & reference_good)),
                coordinateChecks=stats(out['checks']), theoreticalMaxChecks=out['theoreticalMax'],
                absoluteDxPixels=stats(abs(delta[good,0])/3), absoluteDyRows=stats(abs(delta[good,1])),
                absoluteViewMismatch=stats(abs(delta[good,2])),
                objectiveExcess=stats(out['distance'][both].astype('f8')-oracle['distance'][both].astype('f8')))


def scalar_oracle_checks(display, query, channels, reference):
    """Literal nested loops independently check vectorized window/index/tie logic."""
    indices=np.unique(np.r_[np.linspace(0,len(query)-1,64).astype('i8'),
                            np.flatnonzero(reference['ids']==INVALID)[:8]])
    for i in indices:
        q=query[i];c=int(channels[i]);px=F(F(q[0]-F(c))/F(3))
        xl=max(0,math.ceil(float(F(px-F(display.extent)))))
        xh=min(display.width-1,math.floor(float(F(px+F(display.extent)))))
        yl=max(0,math.ceil(float(F(q[1]-F(8)))))
        yh=min(display.height-1,math.floor(float(F(q[1]+F(8)))))
        best=(float('inf'),int(INVALID))
        for y in range(yl,yh+1):
            for x in range(xl,xh+1):
                k=3*x+c
                tilted=F(float(3*y)*float(display.tilt))
                numerator=F(float(F(float(k)+float(tilted)))-float(display.O))
                raw=F(float(numerator)/float(display.P));phase=F(raw-F(math.floor(raw)))
                v=F(display.sign*F(float(F(float(phase)*display.N))-display.N/2))
                d=F(np.array([k,y,v],'f4')-q);L=display.L
                z0=F(d[0]/L[0,0]);z1=F(F(d[1]-F(L[1,0]*z0))/L[1,1])
                z2=F(F(d[2]-F(F(L[2,0]*z0)+F(L[2,1]*z1)))/L[2,2])
                score=F(F(F(z0*z0)+F(z1*z1))+F(z2*z2))
                best=min(best,(float(score),y*display.stripes+k))
        assert best[1]==reference['ids'][i],(int(i),best,int(reference['ids'][i]))
    return dict(queries=int(len(indices)),allIDsMatch=True)


def make_report(out, result):
    arms=result['arms']; names=['exhaustive','inverse-r1','project-x2-y1','project-x2-y3']
    lines=['# Direct temporal-history address lookup: offline validation', '',
           'No renderer or GPU benchmark was launched. Production shaders and options are unchanged.', '',
           '## Outcome', '',
           f"The 18-address arithmetic prototype matched the bounded exhaustive CPU oracle on all **{result['counts']['totalQueries']:,} queries**, including no-address outcomes. It reads calibration only while choosing an address; integration would fetch one historical reservoir afterward. This is empirical CPU validation, not a general proof or compiled shader equivalence.", '',
           '| Lookup | Maximum generated addresses | Mean eligible address checks | ID agreement | Extra no-address failures |',
           '|---|---:|---:|---:|---:|']
    for name in names:
        v=arms[name]
        maximum=int(v['coordinateChecks']['max']) if name=='exhaustive' else v['theoreticalMaxChecks']
        lines.append(f"| {name} | {maximum} | {v['coordinateChecks']['mean']:.3f} | {100*v['idAgreement']:.6f}% | {v['lostAddressCount']} |")
    ratio=arms['exhaustive']['coordinateChecks']['mean']/arms['project-x2-y3']['coordinateChecks']['mean']
    lines += ['',f'The candidate-check ratio is {ratio:.2f}x. This is **not a GPU speedup measurement**: inverse arithmetic, register pressure and compiler behavior remain unmeasured. Counts include repeated generated addresses and exclude candidates outside the old search window; the actual Python vectorized implementation evaluates padded arrays.', '',
              'The six-address version disagreed on a few boundary cases. Including the two adjacent rows around each arithmetic solution removes those disagreements in this corpus. The 18-address method does not traverse all rows: it computes one row directly for each column and checks that row plus/minus one.', '',
              '## Fixed protocol and provenance', '',
              '- Native Go 1440 x 2560, Continuous views, Point sampling; same physical channel as the target, matching the existing temporal selector.',
              '- Calibration: 18.409167 mm/view; total baseline 1.215005022 m under the N-times-spacing convention. Saved Cornell camera: focal length 35 mm, film height 24 mm, convergence distance 1.2 m.',
              '- 2,265 distinct saved GPU target guides x 15 horizontal camera offsets = 33,975 guide queries. The eight captured seeds and three rounds have identical target geometry and are not counted as independent geometry observations.',
              '- Camera offsets in view spacings: 0, +/-0.0625, +/-0.125, +/-0.25, +/-0.5, +/-1, +/-2, +/-4. This spans +/-1.151 to +/-73.637 mm. The current camera stays at the saved pose; previous camera = current camera minus the offset.',
              f"- {result['counts']['stressQueries']:,} additional random/panel-edge queries, including one-ULP perturbations of the vertical coordinate. RNG seed 20261101 controls only validation-case generation; the selector itself is deterministic.",
              '- Surface queries preserve the world ray. Saved sky targets follow the existing sky branch, retaining cardinal position/view under pure translation.',
              '- Reference window: +/-2 lens periods horizontally (in physical stripe units), +/-8 rows, clipped to the panel, and same-channel addresses. No view-index wrapping. Coordinates outside the previous view cone are retained for parity with the existing lookup; no new out-of-cone rejection policy was introduced.',
              '- Reference objective: squared profile-whitened distance from standardOffset(), with the saved Gaussian Cholesky matrix even though primary sampling is Point. FP32 calibration rounding follows LightField.slang.',
              f"- Independent scalar nested-loop oracle: {result['validation']['scalarOracle']['queries']} cases passed. Fused-reduction sensitivity control selected the same IDs in {100*arms['exhaustive-fused']['idAgreement']:.6f}% of all cases. This does not establish compiled GPU bitwise parity.", '',
              '## Arithmetic generator', '',
              'Let k be horizontal stripe address, y row, u centered continuous view, P pitch, B = 3*tanTilt, O offset and e the reverse-view sign. In lens period m:', '',
              '```text',
              'u(k,y,m) = e*N*((k + B*y - O)/P - m - 1/2)',
              'D(k,y,m) = || inverse(L) * ([k,y,u(k,y,m)] - query) ||^2',
              '```', '',
              "For this Go profile, the phase slopes cancel almost exactly in the third whitened coordinate. Within a period, the ideal objective is proportional to squared stripe/row distance plus a period-dependent constant. Project the query onto the period strip intersected with the existing search rectangle, then round locally. Actual scoring always uses the rounded forward calibration.", '',
              '```text',
              'if query exactly equals a valid same-channel center: return that address',
              'window = old bounded, panel-clipped search rectangle',
              'm0 = nearest calibrated period consistent with query position/view',
              'm0 = clamp m0 to the periods intersecting window',
              'best = INVALID',
              'for m in {m0-1, m0, m0+1}:',
              '    project query position onto (period strip m intersect window)',
              '    generate the two adjacent same-channel columns at that projection',
              '    for each generated column:',
              '        solve its admissible row interval analytically',
              '        y0 = nearest row to query.y in that interval',
              '        for y in {y0-1, y0, y0+1}:',
              '            if address is inside old window:',
              '                score actual calibrated address with old metric',
              '                keep smaller score; tie-break by smaller address',
              'return best                         # at most 18 candidates',
              '```', '',
              'The extra rows cover discrete interval-boundary and rounding cases. Candidates are checked against the old window, not forced to keep the predicted period; actual forward calibration determines their score. No depth, disparity, EPI line, historical hit data or reservoir contents are used in address generation. This prototype is specialized to this calibration/metric; arbitrary transforms require re-derivation and validation.', '',
              '## Position/view mismatch', '',
              'All queries with an address, including stress queries; errors are relative to the continuous historical query. These are correspondence errors, not image errors.', '',
              '| Lookup | Mean absolute dx (panel pixels) | Mean absolute dy (rows) | Mean absolute du (views) |',
              '|---|---:|---:|---:|']
    for name in ['exhaustive','project-x2-y3','inverse-r1']:
        v=arms[name]
        lines.append(f"| {name} | {v['absoluteDxPixels']['mean']:.6f} | {v['absoluteDyRows']['mean']:.6f} | {v['absoluteViewMismatch']['mean']:.6f} |")
    lines += ['', '## Geometry rejection diagnostic', '',
              'The saved files do not contain moved-camera histories. We reconstructed the static Cornell planes and two oriented boxes analytically, checked that reconstruction against saved GPU target and donor hits, and intersected only primary rays for the proposed historical addresses. No lighting, path sampling, image rendering or temporal reservoir shifting was performed.', '',
              f"Validation used {result['validation']['savedTargets']:,} targets and {result['validation']['uniqueSavedDonors']:,} distinct saved donors, with zero hit/miss disagreements and maximum hit-position difference {result['validation']['hitPositionErrorMeters']['max']*1e6:.3f} micrometers. Target and donor calibrated views matched saved GPU values bitwise.", '',
              'The following is a **would-reject proxy**, not an active temporal shader gate: both rays must hit, normal dot >= 0.5, and camera-center distance mismatch < 10% of target distance (each hit measured from its own frame camera center). The 29,625 surface-target/pose pairs include zero motion, panel exits and view-cone exits. Same-plane comparison additionally requires normal dot > 0.999 and tangent-plane distance < 10 micrometers. This is not a measurement of shift Jacobians, reservoir availability, temporal convergence or actual shift rejection.', '',
              '| Lookup | Would reject | Same tangent plane | Median hit distance (mm) | Mean hit distance (mm) |',
              '|---|---:|---:|---:|---:|']
    for name in ['exhaustive','project-x2-y3','inverse-r1']:
        v=arms[name]['savedGeometry'];d=v['hitDistanceMM']
        lines.append(f"| {name} | {100*v['diagnosticGateRejection']:.4f}% | {100*v['samePlaneFraction']:.4f}% | {d['median']:.4f} | {d['mean']:.4f} |")
    lines += ['', '### Motion dependence (positive camera offsets)', '',
              '| Motion (view spacings) | Motion (mm) | Old metric rejection | Inverse-view rejection |',
              '|---|---:|---:|---:|']
    for step in [0.,.0625,.125,.25,.5,1.,2.,4.]:
        old=result['perMotion']['exhaustive'][str(step)]['diagnosticGateRejection']
        inv=result['perMotion']['inverse-r1'][str(step)]['diagnosticGateRejection']
        lines.append(f"| {step:g} | {step*result['configuration']['viewSpacingMeters']*1000:.4f} | {100*old:.4f}% | {100*inv:.4f}% |")
    lines += ['', '## Interpretation and next integration boundary', '',
              'The 18-address prototype removes the rectangular address scan while preserving all observed old choices, position/view errors and proxy rejection outcomes. The same ID necessarily gives the same recorded-independent geometry result.', '',
              'A separate nine-address inverse-view control has better geometric correspondence in this replay but is not a drop-in equivalent: it misses some addresses at the old window edges and deliberately generates a different shortlist. Its spatial/angular metric is still the old metric when choosing among that shortlist. Thus this is evidence to audit temporal localization quality, not proof of better image quality or an endorsed replacement policy.', '',
              'The large view errors of the old oracle follow from its inherited calibration-sheared metric. The phase variation within a period largely cancels against stripe/row displacement; a physically close stripe can therefore win despite a different viewing direction. SSAT instead describes separate spatial/angular closeness for history gathering. Matching the current implementation and selecting the most useful temporal history sample are distinct objectives.', '',
              'Recommended next implementation: port the 18-address arithmetic prototype to an isolated shader validation test, preserving the existing metric and tie rule. Require compiled selected-ID parity before wiring it into temporal reuse. A separate quality control can compare an explicitly chosen spatial/angular history metric. Neither the common RGB temporal target integration nor the temporal transport restrictions were changed here.', '',
              '## Files', '',
              f'- Validator: `{Path(__file__).resolve()}`',
              f'- Exact statistics/provenance hashes: `{out / "results.json"}`',
              f'- Queries and per-arm selected IDs: `{out / "lookup-records.npz"}`',
              f'- Console log: `{out / "run.log"}`', '',
              'Every source path and SHA-256 is recorded in results.json. Saved captures and production sources were read only.', '']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--random-targets', type=int, default=8192)
    args = ap.parse_args(); out = args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    profile = read(SAVED/'calibration.json'); camera = read(SAVED/'manifest.json')['camera']
    display = Display(profile)
    raw = dict(np.load(SAVED/'records.npz'))
    ids,tp,tn,validation = validate_saved(display,camera,raw)
    print('Saved GPU geometry validated: '+json.dumps(validation),flush=True)
    spacing = profile['camera']['viewSpacing']; focal = display.height*camera['focalLength']/camera['frameHeight']
    steps = np.array([-4,-2,-1,-.5,-.25,-.125,-.0625,0,.0625,.125,.25,.5,1,2,4])
    current = display.centers(ids)
    query = np.tile(current, (len(steps),1))
    shift = np.repeat(steps*spacing,len(ids))
    # Current camera is saved camera; previous camera is translated by -shift.
    # Preserve the world ray: old lens-origin view and convergence-plane x both shift.
    query[:,0] = F(query[:,0].astype('f8')+3*focal*shift/profile['camera']['convergenceDistance'])
    query[:,2] = F(query[:,2].astype('f8')+shift/spacing)
    # Production sky branch preserves the nominal view/direction, so under this
    # pure translation its sample coordinates remain cardinal. Do not count a
    # hypothetical ray-preserving sky mapping as current-localizer parity.
    saved_hit=np.sum(tn*tn,-1)>.5
    tiled_hit=np.tile(saved_hit,len(steps))
    query[~tiled_hit]=np.tile(current,(len(steps),1))[~tiled_hit]
    channels = np.tile(ids%3,len(steps))
    target_pos = np.tile(tp,(len(steps),1));target_normal=np.tile(tn,(len(steps),1))
    n_saved = len(query)
    rng = np.random.default_rng(20261101)
    random_ids = rng.integers(0,display.stripes*display.height,args.random_targets,dtype='i8')
    # Explicit panel-edge/phase-wrap addresses supplement random addresses.
    yy,xx,cc=np.meshgrid([0,1,2,1279,1280,2557,2558,2559],[0,1,2,719,720,1437,1438,1439],[0,1,2])
    edge_ids=((yy*display.width+xx)*3+cc).ravel()
    edge_ids=np.tile(edge_ids,4)
    extra_ids=np.r_[random_ids,edge_ids]
    extra_shift=np.r_[rng.uniform(-4,4,len(random_ids)),np.repeat([-4,-.5,.5,4],len(edge_ids)//4)]*spacing
    extra_q=display.centers(extra_ids)
    extra_q[:,0]=F(extra_q[:,0].astype('f8')+3*focal*extra_shift/profile['camera']['convergenceDistance'])
    extra_q[:,2]=F(extra_q[:,2].astype('f8')+extra_shift/spacing)
    # Stress one-ULP round trips in the nominally unchanged vertical coordinate.
    extra_q[::3,1]=np.nextafter(extra_q[::3,1],F(np.inf))
    extra_q[1::3,1]=np.nextafter(extra_q[1::3,1],F(-np.inf))
    query=np.concatenate([query,extra_q]);channels=np.r_[channels,extra_ids%3]
    arms={'inverse-r1':dict(rows=1,kind='inverse'),
          'metric-r0':dict(rows=0), 'metric-r1':dict(rows=1),
          'metric-r2':dict(rows=2), 'metric-r4':dict(rows=4),
          'metric-r8':dict(rows=8), 'metric-r8-p2':dict(rows=8,periods=2)}
    projected={'project-x2-y1':dict(extra_x=0,extra_y=0),
               'project-x4-y1':dict(extra_x=1,extra_y=0),
               'project-x2-y3':dict(extra_x=0,extra_y=1),
               'project-x4-y3':dict(extra_x=1,extra_y=1)}
    outputs={name:[] for name in ['exhaustive','exhaustive-fused',*arms,*projected]}
    for begin in range(0,len(query),512):
        q=query[begin:begin+512];c=channels[begin:begin+512]
        outputs['exhaustive'].append(display.exhaustive(q,c))
        outputs['exhaustive-fused'].append(display.exhaustive(q,c,fused=True))
        for name,opts in arms.items(): outputs[name].append(display.arithmetic(q,c,**opts))
        for name,opts in projected.items(): outputs[name].append(display.projected(q,c,**opts))
        if begin%8192==0: print(f'Lookups {begin}/{len(query)}',flush=True)
    for name, chunks in outputs.items():
        outputs[name]={key:np.concatenate([v[key] for v in chunks]) if key!='theoreticalMax' else chunks[0][key] for key in chunks[0]}
    oracle=outputs['exhaustive']
    validation['scalarOracle']=scalar_oracle_checks(display,query,channels,oracle)
    assert np.array_equal(outputs['project-x2-y3']['ids'],oracle['ids']), '18-address prototype differs from oracle'
    results=dict(scope=__doc__, validation=validation, configuration=dict(
        representation='native interlaced Continuous Point',sameChannel=True,
        viewSpacingMeters=spacing,totalBaselineMeters=profile['camera']['totalBaseline'],camera=camera,
        horizontalMotionViewSteps=steps.tolist(),horizontalMotionMillimeters=(steps*spacing*1000).tolist(),
        queryConvention='current saved camera; previous camera origin = current origin - motion along right',
        exactMetric='squared standardOffset using profile Gaussian Cholesky, even though rendering is Point',
        samples='2265 unique saved GPU targets x 15 deterministic poses; plus random and panel-edge stress queries with vertical one-ULP perturbations',
        rounding='CPU explicit FP32 non-FMA oracle, with fused-reduction sensitivity control; not a compiled GPU parity claim',
        geometry='CPU analytic Cornell first hits validated against saved GPU targets/donors; no shading or render'),
        arms={},perMotion={},stress={},sourceHashes={})
    save=dict(query=query,channel=channels,saved_target_ids=ids,motion_meters=shift)
    for name,value in outputs.items():
        results['arms'][name]=summarize(display,query,value,oracle)
        save[name+'_ids']=value['ids'];save[name+'_distance']=value['distance']
        if name!='exhaustive-fused':
            geo=proxy_geometry(display,camera,value['ids'][:n_saved],shift,target_pos,target_normal)
            save[name+'_geometry_gate']=geo['gate']; save[name+'_same_plane']=geo['samePlane']
            hit=geo['targetHit']
            results['arms'][name]['savedGeometry']=dict(
                targetSurfaceQueries=int(hit.sum()),
                diagnosticGateRejection=float((~geo['gate'][hit]).mean()),
                samePlaneFraction=float(geo['samePlane'][hit].mean()),
                hitDistanceMM=stats(geo['distance'][hit]*1000))
        results['perMotion'][name]={}
        for j,step in enumerate(steps):
            sl=slice(j*len(ids),(j+1)*len(ids))
            v={k:a[sl] if k!='theoreticalMax' else a for k,a in value.items()}
            o={k:a[sl] if k!='theoreticalMax' else a for k,a in oracle.items()}
            summary=summarize(display,query[sl],v,o)
            if name!='exhaustive-fused':
                surface=geo['targetHit'][sl]
                summary['diagnosticGateRejection']=float((~geo['gate'][sl][surface]).mean())
                summary['samePlaneFraction']=float(geo['samePlane'][sl][surface].mean())
            results['perMotion'][name][str(step)]=summary
        value_stress={k:a[n_saved:] if k!='theoreticalMax' else a for k,a in value.items()}
        oracle_stress={k:a[n_saved:] if k!='theoreticalMax' else a for k,a in oracle.items()}
        results['stress'][name]=summarize(display,query[n_saved:],value_stress,oracle_stress)
    results['counts']=dict(totalQueries=len(query),savedGuideQueries=n_saved,stressQueries=len(query)-n_saved,
                           outsideViewCone=int(np.count_nonzero(abs(query[:,2])>display.N/2)))
    sources=[Path(__file__),SAVED/'calibration.json',SAVED/'manifest.json',SAVED/'records.npz',SAVED/'cornell_box.pyscene',
             ROOT/'Falcor/Source/Modules/ReSTIRPathTracing/LFTemporalDomains.slang',
             ROOT/'Falcor/Source/Modules/ReSTIRPathTracing/LFTemporal.slang',
             ROOT/'Falcor/Source/Modules/ReSTIRPathTracing/LightField.slang',
             ROOT/'Falcor/Source/Modules/ReSTIRPathTracing/LightField.cpp']
    results['sourceHashes']={str(p.resolve()):sha(p) for p in sources}
    np.savez_compressed(out/'lookup-records.npz',**save)
    write(out/'results.json',results)
    make_report(out,results)
    print(json.dumps({k:dict(mismatches=v['mismatchedIDs'],meanChecks=v['coordinateChecks']['mean'],
                            maxChecks=v['coordinateChecks']['max'],lost=v['lostAddressCount'])
                      for k,v in results['arms'].items()},indent=2),flush=True)


if __name__=='__main__':
    main()

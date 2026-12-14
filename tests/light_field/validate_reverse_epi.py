"""Offline Reverse EPI validation; reads saved guides, never launches a renderer.

The exhaustive oracle scans every stripe in the scheduled rows, independently
of run bounds. The prototype uses static FP32 calibration runs and conservative
FP64 interval calculations. This is not a production GPU Reverse EPI port.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAVED = ROOT / 'build/epi-direct-enumeration/20261017/final/native/enum-k6-r2'
DEFAULT_OUT = ROOT / 'build/reverse-epi-validation/20261020'
F = np.float32
INVALID = np.uint32(0xffffffff)
EPS = float(np.finfo('f4').eps)
GAMMA = 32 * EPS / (1 - 32 * EPS)
GPU_LOG_TABLE = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def hash32(x):
    x = np.asarray(x, dtype='u4')
    x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
    x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
    return x ^ (x >> 16)


def race(epoch, target, groups):
    """Exact production hash and midpoint bits; CPU libm is NOT GPU log."""
    with np.errstate(over='ignore'):
        h = hash32(hash32(np.uint32(epoch) ^ np.uint32(0x4550494e)) ^
                   hash32(np.uint32(target)) ^ hash32(np.asarray(groups, 'u4') ^ np.uint32(0x9e3779b9)))
    u = (np.asarray(h >> 9, 'f4') + F(.5)) * F(1 / 8388608)
    # Explicit binary32 result after each log, as in the scalar shader expression.
    g = (GPU_LOG_TABLE[h >> 9] if GPU_LOG_TABLE is not None else
         np.log(-np.log(u.astype('f8')).astype('f4').astype('f8')).astype('f4'))
    return h, u, g


def panel_x(stripes):
    # Native shader constant division by three lowers to reciprocal multiply.
    return (np.asarray(stripes, 'f4') + F(.5)) * F(1 / 3)


@dataclass(frozen=True)
class Settings:
    sx: float = 1.
    sy: float = 1.
    cutoff: float = 0.
    slots: int = 6
    rounds: int = 3
    bins: int = 8
    angular_radius: int = 4
    row_radius: int = 1
    uniform: bool = False


class Display:
    def __init__(self, width, height, optics):
        self.width, self.height, self.stripes = width, height, 3 * width
        self.optics = optics
        self.n = int(optics['viewCount'])
        self.sign = -1 if optics['reverseViews'] else 1
        self.slope = F(self.sign * self.n / float(F(optics['lineCount'])))
        self.x = panel_x(np.arange(self.stripes))
        self.rows = {}

    def row(self, y):
        if y in self.rows:
            return self.rows[y]
        k = np.arange(self.stripes)
        tilt = F(3 * y * float(F(self.optics['tanTilt'])))
        total = (k.astype('f8') + float(tilt)).astype('f4')
        numerator = (total.astype('f8') - float(F(self.optics['offset']))).astype('f4')
        raw = (numerator.astype('f8') / float(F(self.optics['lineCount']))).astype('f4')
        periods = np.floor(raw).astype('i4')
        phase = (raw - periods.astype('f4')).astype('f4')
        scaled = (phase.astype('f8') * self.n).astype('f4')
        u = self.sign * (scaled.astype('f8') - self.n / 2).astype('f4')
        bins = np.minimum(np.floor(scaled).astype('i4'), self.n - 1)
        starts = np.r_[0, np.flatnonzero(np.diff(periods)) + 1]
        # Actual Go runs are <32, but keep the documented cap general.
        starts = np.concatenate([np.arange(a, b, 32) for a, b in
                                 zip(starts, np.r_[starts[1:], self.stripes])])
        ends = np.r_[starts[1:] - 1, self.stripes - 1]
        run = np.repeat(np.arange(len(starts)), ends - starts + 1)
        local = k - starts[run]
        # Stored coefficients are FP32; error certification evaluates their
        # real affine expression in FP64 over EVERY discrete point in a run.
        xref, uref = self.x[starts], u[starts]
        dx = np.maximum.reduceat(np.abs(self.x.astype('f8') -
                                      (xref[run].astype('f8') + local / 3)), starts)
        du = np.maximum.reduceat(np.abs(u.astype('f8') -
                                      (uref[run].astype('f8') + float(self.slope) * local)), starts)
        dx = np.nextafter(dx.astype('f4'), F(np.inf)).astype('f8')
        du = np.nextafter(du.astype('f4'), F(np.inf)).astype('f8')
        masks = np.zeros((len(starts), 3), 'u4')
        for word in range(3):
            values = np.where(bins // 32 == word,
                              np.left_shift(np.uint32(1), (bins % 32).astype('u4')), 0)
            masks[:, word] = np.bitwise_or.reduceat(values, starts)
        r = dict(u=u, bins=bins, periods=periods, starts=starts, ends=ends,
                 xref=xref.astype('f8'), uref=uref.astype('f8'), dx=dx, du=du, masks=masks)
        self.rows[y] = r
        return r

    def schedule(self, target, guide, cfg):
        y, stripe = divmod(int(target), self.stripes)
        raw = int(self.row(y)['bins'][stripe])
        own = raw if self.sign == 1 else self.n - 1 - raw
        views = []
        for d in range(cfg.angular_radius + 1):
            for v in ([own] if d == 0 else [own - d, own + d]):
                if 0 <= v < self.n and len(views) < cfg.bins:
                    views.append(v if self.sign == 1 else self.n - 1 - v)
        center = math.floor(float(F(guide[1] + F(.5))))
        rows = range(max(0, center - cfg.row_radius), min(self.height - 1, center + cfg.row_radius) + 1)
        return np.array(views, 'i4'), list(rows)

    def score(self, guide, y, stripes, cfg):
        u = self.row(y)['u'][stripes]
        tx = panel_x(guide[0])
        prediction = tx + F(guide[3]) * (u - F(guide[2]))
        ex = (self.x[stripes] - prediction) / F(cfg.sx)
        ey = F((F(y + .5) - F(guide[1] + F(.5))) / F(cfg.sy))
        return (ex * ex + ey * ey).astype('f4')

    def exhaustive(self, target, guide, cfg):
        bins, rows = self.schedule(target, guide, cfg)
        addresses, errors = [], []
        scanned = domain = 0
        for y in rows:
            row = self.row(y)
            # Full-row forward scan: deliberately independent of run clipping.
            scanned += self.stripes
            stripes = np.flatnonzero(np.isin(row['bins'], bins))
            ids = y * self.stripes + stripes
            stripes = stripes[ids != target]
            domain += len(stripes)
            r2 = self.score(guide, y, stripes, cfg)
            keep = np.isfinite(r2)
            if cfg.cutoff:
                keep &= np.sqrt(r2) <= F(cfg.cutoff)
            addresses.append((y * self.stripes + stripes[keep]).astype('u4'))
            errors.append(r2[keep])
        return np.concatenate(addresses), np.concatenate(errors), scanned, domain

    def clipped(self, target, guide, cfg, radius):
        bins, rows = self.schedule(target, guide, cfg)
        mask = np.zeros(3, 'u4')
        for b in bins:
            mask[b // 32] |= np.uint32(1) << np.uint32(b % 32)
        endpoints = self.sign * (np.array([min(bins), max(bins) + 1], 'f8') - self.n / 2)
        ulo, uhi = min(endpoints), max(endpoints)
        x0, y0, u0, h = float(panel_x(guide[0])), float(F(guide[1] + F(.5))), float(guide[2]), float(guide[3])
        slope = float(self.slope)
        coefficient = 1 / 3 - h * slope
        # Standard gamma_n bound, generously covering the staged FP32 score
        # arithmetic (including cancellation and sigma division), not an ad hoc
        # fixed epsilon. FP64 clipping gets outward nextafter at each root.
        score_margin = GAMMA * (2 * self.width + abs(h) * (self.n + abs(u0)) + 1)
        addresses, errors = [], []
        counters = dict(runVisits=0, nonemptyRuns=0, candidateChecks=0,
                        forwardRejected=0, selfRejected=0, acceptedVisits=0)
        for y in rows:
            ey = float(F((F(y + .5) - F(y0)) / F(cfg.sy)))
            limit2 = math.inf if math.isinf(radius) else np.nextafter(radius * radius * (1 + GAMMA), math.inf)
            if ey * ey > limit2:
                continue
            rx = float(cfg.sx) * math.sqrt(max(0, limit2 - ey * ey))
            row = self.row(y)
            xlo = min(x0 + h * (ulo - u0), x0 + h * (uhi - u0)) - rx - score_margin
            xhi = max(x0 + h * (ulo - u0), x0 + h * (uhi - u0)) + rx + score_margin
            # Integer-location inversion is expanded for panel_x's FP32 roundoff.
            xguard = GAMMA * (self.width + 1)
            klo = max(0, math.ceil(np.nextafter(3 * (xlo - xguard) - .5, -math.inf))) if math.isfinite(xlo) else 0
            khi = min(self.stripes - 1, math.floor(np.nextafter(3 * (xhi + xguard) - .5, math.inf))) if math.isfinite(xhi) else self.stripes - 1
            if klo > khi:
                continue
            first = np.searchsorted(row['ends'], klo, side='left')
            last = np.searchsorted(row['starts'], khi, side='right')
            counters['runVisits'] += int(last - first)
            runs = np.arange(first, last)
            runs = runs[np.any((row['masks'][runs] & mask) != 0, axis=1)]
            if not len(runs):
                continue
            start, end = row['starts'][runs], row['ends'][runs]
            lo = np.maximum(0, klo - start).astype('f8')
            hi = np.minimum(end - start, khi - start).astype('f8')
            # Angular hull, with certified local fit error.
            q0 = (ulo - row['du'][runs] - row['uref'][runs]) / slope
            q1 = (uhi + row['du'][runs] - row['uref'][runs]) / slope
            lo = np.maximum(lo, np.nextafter(np.minimum(q0, q1), -math.inf))
            hi = np.minimum(hi, np.nextafter(np.maximum(q0, q1), math.inf))
            er = row['xref'][runs] - x0 - h * (row['uref'][runs] - u0)
            expanded = rx + row['dx'][runs] + abs(h) * row['du'][runs] + score_margin
            if coefficient == 0:
                hi = np.where(np.abs(er) <= expanded, hi, -1.)
            else:
                q0, q1 = (-expanded - er) / coefficient, (expanded - er) / coefficient
                lo = np.maximum(lo, np.nextafter(np.minimum(q0, q1), -math.inf))
                hi = np.minimum(hi, np.nextafter(np.maximum(q0, q1), math.inf))
            lower, upper = np.ceil(lo).astype('i8') + start, np.floor(hi).astype('i8') + start
            keep = upper >= lower
            lower, upper = lower[keep], upper[keep]
            counters['nonemptyRuns'] += len(lower)
            lengths = upper - lower + 1
            if not len(lengths):
                continue
            stripes = np.repeat(lower, lengths) + np.arange(sum(lengths)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
            counters['candidateChecks'] += len(stripes)
            ids = (y * self.stripes + stripes).astype('u4')
            r2 = self.score(guide, y, stripes, cfg)
            keep = np.isin(row['bins'][stripes], bins) & np.isfinite(r2)
            if math.isfinite(radius):
                keep &= r2.astype('f8') <= np.nextafter(radius * radius, math.inf)
            if cfg.cutoff:
                keep &= np.sqrt(r2) <= F(cfg.cutoff)
            counters['forwardRejected'] += int(np.sum(~keep))
            counters['selfRejected'] += int(np.sum(keep & (ids == target)))
            keep &= ids != target
            counters['acceptedVisits'] += int(sum(keep))
            addresses.append(ids[keep]); errors.append(r2[keep])
        return (np.concatenate(addresses) if addresses else np.empty(0, 'u4'),
                np.concatenate(errors) if errors else np.empty(0, 'f4'), counters)


def topk(ids, r2, seed, target, cfg):
    selected = np.full((cfg.rounds, cfg.slots), INVALID, 'u4')
    keys = np.full((cfg.rounds, cfg.slots), np.inf, 'f4')
    for rnd in range(cfg.rounds):
        epoch = (seed + 0x9e3779b9 * rnd) & 0xffffffff
        _, _, g = race(epoch, target, ids)
        values = g if cfg.uniform else g - (-F(.5) * r2)
        order = np.lexsort((ids, values))[:cfg.slots]
        order = order[np.argsort(ids[order])]
        selected[rnd, :len(order)] = ids[order]
        keys[rnd, :len(order)] = values[order]
    return selected, keys


def reverse(display, target, guide, seed, cfg):
    totals = dict(runVisits=0, nonemptyRuns=0, candidateChecks=0,
                  forwardRejected=0, selfRejected=0, acceptedVisits=0, passes=0)
    offered = {}  # Reference-only dedup. A shader should use O(K) duplicate-safe pools.
    # Conservative bound covering the FINITE entire scheduled domain.
    _, rows = display.schedule(target, guide, cfg)
    x0 = float(panel_x(guide[0])); y0 = float(F(guide[1] + F(.5)))
    boundx = (display.width + abs(x0) + abs(float(guide[3])) * (display.n + abs(float(guide[2])))) / cfg.sx
    boundy = max(abs(y + .5 - y0) for y in rows) / cfg.sy
    full_radius = math.hypot(boundx, boundy) * (1 + GAMMA) + 1
    full_radius = min(full_radius, cfg.cutoff * (1 + GAMMA)) if cfg.cutoff else full_radius
    radius = min(2., full_radius)
    if cfg.uniform:
        radius = full_radius if cfg.cutoff else math.inf
    selected = keys = None
    searched = 0.

    def visit(r):
        nonlocal selected, keys, searched
        ids, r2, stats = display.clipped(target, guide, cfg, r)
        for k, value in stats.items():
            totals[k] += value
        totals['passes'] += 1
        for address, error in zip(ids.tolist(), r2.tolist()):
            offered[address] = error
        unique = np.fromiter(offered, 'u4')
        scores = np.fromiter(offered.values(), 'f4')
        selected, keys = topk(unique, scores, seed, target, cfg)
        searched = r

    while True:
        visit(radius)
        if len(offered) >= cfg.slots or radius >= full_radius:
            break
        radius = min(radius * 2, full_radius)
        assert totals['passes'] < 64, 'Finite-domain exhaustion failed'
    if not cfg.uniform and len(offered) >= cfg.slots:
        # Actual midpoint RNG permits a finite floor. Downward rounding plus
        # gamma guard covers reference log/key roundoff. GPU parity is separate.
        umax = F(1 - 2**-24)
        minimum = GPU_LOG_TABLE.min() if GPU_LOG_TABLE is not None else F(math.log(-math.log(float(umax))))
        floor_g = float(np.nextafter(F(minimum), F(-np.inf)))
        theta = float(np.max(keys))
        safe2 = 2 * (theta - floor_g + GAMMA * (abs(theta) + abs(floor_g) + 1))
        safe = math.sqrt(max(0., safe2)) * (1 + GAMMA)
        safe = min(safe, full_radius)
        if safe > searched:
            visit(safe)
    totals.update(uniqueCandidates=len(offered), duplicateVisitsAvoided=totals['acceptedVisits'] - len(offered),
                  finalRadius=searched if math.isfinite(searched) else -1,
                  selected=int(np.sum(selected[0] != INVALID)))
    return selected, keys, totals, offered


def summary(values):
    a = np.asarray(values, 'f8')
    return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()))


def validate_case(display, target, guide, seed, cfg, complete_support=False):
    ids, errors, scanned, domain = display.exhaustive(target, guide, cfg)
    expected, expected_keys = topk(ids, errors, seed, target, cfg)
    selected, keys, counts, offered = reverse(display, target, guide, seed, cfg)
    id_match = np.array_equal(selected, expected)
    key_match = np.array_equal(keys.view('u4'), expected_keys.view('u4'))
    assert id_match and key_match, dict(target=target, seed=seed, settings=cfg.__dict__,
                                     selected=selected.tolist(), expected=expected.tolist(), counts=counts)
    support = True
    if complete_support:
        radius = cfg.cutoff * (1 + GAMMA) if cfg.cutoff else 4.
        clipped, _, _ = display.clipped(target, guide, cfg, radius)
        truth = ids if cfg.cutoff else ids[errors.astype('f8') <= radius * radius]
        support = np.array_equal(np.sort(clipped), np.sort(truth))
        assert support, ('support mismatch', target, cfg)
    assert len(offered) == len(set(offered))
    counts.update(exhaustiveStripeTests=scanned, exhaustiveDomainCandidates=domain,
                  exhaustiveEligibleCandidates=len(ids), selectedIDsMatch=id_match,
                  selectedKeyBitsMatch=key_match, completeSupportChecked=complete_support,
                  completeSupportMatch=support, target=int(target), seed=int(seed), shear=float(guide[3]),
                  changedRoundSets=int(np.sum(np.any(selected[1:] != selected[:-1], axis=1))))
    return counts, selected, keys


def main():
    global GPU_LOG_TABLE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--stress-only', action='store_true')
    p.add_argument('--gpu-log-table', type=Path,
                   help='Exhaustively measured 2^23-entry log(-log(u)) table from the actual GPU oracle')
    args = p.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    if args.gpu_log_table:
        GPU_LOG_TABLE = np.fromfile(args.gpu_log_table, '<f4')
        assert GPU_LOG_TABLE.shape == (8388608,) and np.isfinite(GPU_LOG_TABLE).all()
    settings = json.loads((SAVED / 'settings.json').read_text())
    records = json.loads((SAVED / 'samples.json').read_text())[:2]
    calibration = Path(settings['options']['lightFieldOptions']['calibrationProfile'])
    optics = json.loads(calibration.read_text())['optics']
    guides = np.fromfile(SAVED / 'neighbors-00.u32.epi-guide.f32', '<f4').reshape(-1, 4)
    meta = records[0]['neighbors']
    targets = np.arange(len(guides), dtype='u4') * meta['sampleStride']
    assert all(np.array_equal(guides.view('u4'), np.fromfile(SAVED / f'neighbors-{i:02}.u32.epi-guide.f32', '<f4').reshape(-1, 4).view('u4')) for i in range(2))
    if args.limit:
        indices = np.unique(np.linspace(0, len(guides) - 1, args.limit).astype(int))
        guides, targets = guides[indices], targets[indices]
    display = Display(*settings['dimensions'], optics)
    manifest = dict(scope='Offline CPU Reverse EPI prototype vs exhaustive full-row forward scan; no renders or timing benchmark.',
                    settings=settings, calibration=str(calibration), calibrationSHA256=sha(calibration),
                    scriptSHA256=sha(__file__), sourceGuideCount=len(guides),
                    sources={str(SAVED / f'neighbors-{i:02}.u32.epi-guide.f32'):sha(SAVED / f'neighbors-{i:02}.u32.epi-guide.f32') for i in range(2)},
                    rendererSources={str(ROOT / 'Source/Modules/ReSTIRPathTracing' / name):sha(ROOT / 'Source/Modules/ReSTIRPathTracing' / name)
                                     for name in ('LFEPISelector.slang', 'LFNeighbors.slang', 'LightField.slang')},
                    arithmetic='Production uint32 hash and 23-bit midpoint RNG exactly; explicit CPU FP32 scores/log stages; FP64 conservative clipping. GPU log parity checked separately.',
                    support='Singleton/full sampling, point saved guides; owning-bin-first 8 bins, 3 rows, no wrap; Gaussian weights, 6 slots, 3 rounds.',
                    limitations='No source-depth gating or real repurposing groups; no shader implementation of run clipping; CPU wall time is not GPU performance.')
    write(out / 'manifest.json', manifest)
    if args.gpu_log_table:
        manifest['gpuLogGrid'] = dict(path=str(args.gpu_log_table.resolve()), sha256=sha(args.gpu_log_table),
                                     entries=len(GPU_LOG_TABLE), minimum=float(GPU_LOG_TABLE.min()),
                                     conservativeFloor=float(np.nextafter(GPU_LOG_TABLE.min(), F(-np.inf))),
                                     scope='Device/compiler-specific exhaustive table; no ideal-log floor assumed.')
        manifest['arithmetic'] = 'Exact production uint32 hash and midpoint bits; measured GPU log results for every midpoint; CPU FP32 score; FP64 conservative clipping. GPU scoring parity checked separately.'
        write(out / 'manifest.json', manifest)
    results = {}; packets = []; saved_ids = []; saved_keys = []
    if not args.stress_only:
        for label, cfg in [('gaussian-1-1', Settings()), ('gaussian-4-4', Settings(sx=4., sy=4.))]:
            counts = []; ids_output = []; keys_output = []
            for record in records:
                seed = record['seed']
                for index, (target, guide) in enumerate(zip(targets, guides)):
                    c, ids, keys = validate_case(display, int(target), guide, seed, cfg, index % 32 == 0)
                    counts.append(c); ids_output.append(ids); keys_output.append(keys)
                    # Replay packet: float4 guide, uint4 target/seed/reverse/slots,
                    # float4 sx/sy/cutoff/reserved. Each packet checks all 3 rounds.
                    packets.append(np.r_[guide.view('u4'), np.array([target, seed, optics['reverseViews'], cfg.slots], 'u4'),
                                         np.array([cfg.sx, cfg.sy, cfg.cutoff, 0], 'f4').view('u4')].astype('u4'))
                    saved_ids.append(ids); saved_keys.append(keys)
                    if index % 512 == 0:
                        print(label, seed, index, '/', len(guides), flush=True)
            np.savez_compressed(out / f'{label}-selections.npz', ids=np.array(ids_output), keys=np.array(keys_output), targets=targets)
            write(out / f'{label}-queries.json', counts)
            metrics = ['runVisits','nonemptyRuns','candidateChecks','uniqueCandidates','duplicateVisitsAvoided','passes','finalRadius',
                       'exhaustiveStripeTests','exhaustiveDomainCandidates','exhaustiveEligibleCandidates','selected']
            results[label] = dict(settings=cfg.__dict__, queries=len(counts), roundSelections=len(counts)*cfg.rounds,
                                  selectedIDsMatch=all(c['selectedIDsMatch'] for c in counts),
                                  selectedKeyBitsMatch=all(c['selectedKeyBitsMatch'] for c in counts),
                                  completeSupportChecks=sum(c['completeSupportChecked'] for c in counts),
                                  changedRoundFraction=sum(c['changedRoundSets'] for c in counts)/(len(counts)*(cfg.rounds-1)),
                                  metrics={m:summary([c[m] for c in counts]) for m in metrics})
            write(out / 'results.json', results)
    # Distinct from native measurements: deterministic stress fixtures derived
    # from real target positions, with modified shear/view order/settings.
    stress = []
    for reverse_views in (False, True):
        stress_display = display if reverse_views == optics['reverseViews'] else Display(*settings['dimensions'], dict(optics, reverseViews=reverse_views))
        parallel = 1 / (3 * float(stress_display.slope))
        shears = [0., parallel, float(np.nextafter(F(parallel), F(-np.inf))), float(np.nextafter(F(parallel), F(np.inf))), -100., 100.]
        for index in np.unique(np.linspace(0, len(guides)-1, 8).astype(int)):
            target = int(targets[index]); original = guides[index]
            for shear_index, h in enumerate(shears):
                guide = original.copy(); guide[3] = h
                if reverse_views != optics['reverseViews']:
                    guide[2] *= -1
                for cutoff in (0., 1., 4.):
                    cfg = Settings(sx=.25 if shear_index % 2 else 4., sy=1., cutoff=cutoff,
                                   slots=3 if shear_index % 2 else 6,
                                   bins=1 if shear_index == 0 else 8, row_radius=0 if shear_index == 0 else 1)
                    counts, _, _ = validate_case(stress_display, target, guide, 0xffffffff, cfg, True)
                    stress.append(dict(reverseViews=reverse_views, settings=cfg.__dict__, **counts))
    # Uniform mode must traverse its entire declared domain, not Gaussian-prune.
    for target, guide in zip(targets[:8], guides[:8]):
        counts, _, _ = validate_case(display, int(target), guide, 27182819, Settings(uniform=True), True)
        stress.append(dict(mode='uniform-no-cutoff', **counts))
        assert counts['uniqueCandidates'] == counts['exhaustiveEligibleCandidates']
    write(out / 'stress-queries.json', stress)
    results['stress'] = dict(queries=len(stress), roundSelections=3*len(stress), selectedIDsMatch=True, selectedKeyBitsMatch=True,
                             completeSupportChecks=len(stress), underfilledQueries=sum(c['selected'] < c.get('settings',{}).get('slots',6) for c in stress))
    results['staticIndex'] = dict(cachedRows=len(display.rows), runs=sum(len(r['starts']) for r in display.rows.values()),
                                  proposedPackedBytesPerRun=36, coefficientSlope=float(display.slope),
                                  maxUFitError=max(float(r['du'].max()) for r in display.rows.values()))
    write(out / 'results.json', results)
    if packets:
        (out / 'gpu-replay.bin').write_bytes(np.array([*settings['dimensions'], len(packets), 3], '<u4').tobytes() + np.array(packets, '<u4').tobytes())
        np.savez_compressed(out / 'gpu-expected.npz', ids=np.array(saved_ids), keys=np.array(saved_keys))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()

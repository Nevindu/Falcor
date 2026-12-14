"""Read saved Continuous/nominal SSA neighbors; never launch a renderer.

Recomputes support from full physical rows and preserves each camera model's
saved-guide/FP32 residual convention. Only the explicitly supplied JSON output
is written. Cross-model physical-ID overlap is descriptive, not ray parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

F = np.float32
STRIDE, HEIGHT, NV, INVALID = 4320, 2560, 66, 0xffffffff
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OLD = Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-race-vs-epidirect/20261105T142220934310Z')
DEFAULT_NEW = Path('D:/Falcor9-Benchmarks/cornell-diffuse-ssa-nominal-csr/20261112T014951474342Z')
DEFAULT_MAP = Path('D:/Falcor9-Benchmarks/epi-direct-nominal-csr/20261112T011747991924Z/order1.views.u32')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=h.hexdigest())


def summary(values):
    a = np.asarray(values, dtype='f8')
    if not a.size:
        return dict(count=0)
    return dict(count=int(a.size), mean=float(a.mean()), min=float(a.min()),
                p50=float(np.median(a)), p95=float(np.quantile(a, .95)), max=float(a.max()))


def load(run, arm):
    meta_path = run / arm / 'diagnostic/samples.json'
    record = read(meta_path)[0]
    meta = record['neighbors']
    path = Path(meta['path'])
    if not path.is_absolute():
        path = meta_path.parent / path
    guides_path = Path(str(path) + '.epi-guide.f32')
    ids = np.fromfile(path, '<u4').reshape(meta['rounds'], meta['sampleCount'], meta['slots'])
    guides = np.fromfile(guides_path, '<f4').reshape(-1, 4)
    targets = np.arange(meta['sampleCount'], dtype='i8') * meta['sampleStride']
    assert ids.shape == (3, len(targets), 6) and guides.shape == (len(targets), 4)
    assert np.all(targets < STRIDE * HEIGHT)
    return dict(run=run, record=record, meta=meta, ids=ids, guides=guides, targets=targets,
                optics=read(run / 'calibration.json')['optics'],
                sources=[source(p) for p in (meta_path, path, guides_path, run / 'calibration.json')])


class ContinuousMap:
    """Rounded FORWARD used by the saved continuous full-row oracle."""
    def __init__(self, optics):
        self.optics, self.cache = optics, {}

    def row(self, y):
        if y not in self.cache:
            x = np.arange(STRIDE, dtype='f4')
            tilt = F(3 * y * float(F(self.optics['tanTilt'])))
            raw = F(x.astype('f8') + float(tilt))
            raw = F(raw.astype('f8') - float(F(self.optics['offset'])))
            raw = F(raw.astype('f8') / float(F(self.optics['lineCount'])))
            phase = F(raw - np.floor(raw))
            scaled = F(phase.astype('f8') * NV)
            centered = F(scaled.astype('f8') - NV / 2)
            self.cache[y] = -centered if self.optics['reverseViews'] else centered
        return self.cache[y]

    def at(self, ids):
        ids = np.asarray(ids, dtype='i8')
        y, n = np.divmod(ids, STRIDE)
        views = np.empty(ids.shape, dtype='f4')
        for row in np.unique(y):
            take = y == row
            views[take] = self.row(int(row))[n[take]]
        return views


def analyze(data, nominal_views=None):
    nominal = nominal_views is not None
    ids, guides, targets = (data[k] for k in ('ids', 'guides', 'targets'))
    mapping = ContinuousMap(data['optics']) if not nominal else None
    if nominal:
        assert np.array_equal(guides[:, 2], F(nominal_views[targets].astype('i4') - 32.5))
    counts = []
    per_round = []
    for rnd in range(3):
        rows, views, residuals = [], [], []
        accepted = np.sum(ids[rnd] != INVALID, axis=1)
        for i, target in enumerate(targets):
            selected = ids[rnd, i]
            selected = selected[selected != INVALID].astype('i8')
            assert np.all(selected < STRIDE * HEIGHT)
            assert target not in selected and len(selected) == len(np.unique(selected))
            if not len(selected):
                continue
            g = guides[i]
            dv = (nominal_views[selected].astype('i4') - int(nominal_views[target])).astype('f4') if nominal else F(mapping.at(selected) - g[2])
            # Actual shader predicate: n-guideN, then subtract 3*shear*deltaView.
            rho = F(F((selected % STRIDE).astype('f4') - g[0]) - F(F(F(3) * g[3]) * dv))
            dy = selected // STRIDE - target // STRIDE
            rows.extend(abs(dy)); views.extend(abs(dv)); residuals.extend(abs(rho) / F(3))
            if rnd == 2:
                assert np.all(np.isfinite(rho) & (abs(rho) <= F(24)) & (abs(dv) <= F(4)) & (abs(dy) <= 1))
        per_round.append(dict(round=rnd + 1, role='S' if rnd < 2 else 'A',
                              meanAccepted=float(accepted.mean()), fillFraction=float(accepted.mean() / 6),
                              fullSixFraction=float(np.mean(accepted == 6)), accepted=summary(accepted),
                              absoluteRowOffset=summary(rows), absoluteViewOffset=summary(views),
                              absoluteResidualPixels=summary(residuals)))

    xx = np.arange(STRIDE, dtype='f4')
    for i, (target, g) in enumerate(zip(targets, guides)):
        if not np.isfinite(g).all():
            counts.append(0)
            assert np.all(ids[2, i] == INVALID)
            continue
        y0 = int(target // STRIDE) if nominal else int(np.floor(F(g[1] + F(.5))))
        pool = []
        for y in range(max(0, y0 - 1), min(HEIGHT - 1, y0 + 1) + 1):
            dv = (nominal_views[y * STRIDE:(y + 1) * STRIDE].astype('i4') - int(nominal_views[target])).astype('f4') if nominal else F(mapping.row(y) - g[2])
            rho = F(F(xx - g[0]) - F(F(F(3) * g[3]) * dv))
            keep = np.isfinite(rho) & (abs(dv) <= F(4)) & (abs(rho) <= F(24))
            q = np.flatnonzero(keep) + y * STRIDE
            pool.extend(q[q != target])
        counts.append(len(pool))
        chosen = ids[2, i][ids[2, i] != INVALID]
        assert len(chosen) == min(6, len(pool)) and np.isin(chosen, pool).all()
    return dict(cameraModel='DiscreteNominal' if nominal else 'Continuous',
                sampledTargets=len(targets), seed=data['record']['seed'],
                selector=data['record']['statistics']['epiLookup'], sources=data['sources'],
                band=dict(viewRadius=4, residualPixels=8, rowRadius=1),
                eligible=summary(counts), eligibleCounts=counts, rounds=per_round,
                validation=dict(fullRowSupportAndFill=True, uniqueNonselfIDs=True, angularMembership=True))


def overlap(old, new):
    assert np.array_equal(old['targets'], new['targets'])
    assert old['record']['seed'] == new['record']['seed']
    rows = []
    for rnd in range(3):
        intersection, jaccard, exact = [], [], []
        for a, b in zip(old['ids'][rnd], new['ids'][rnd]):
            aa, bb = set(map(int, a[a != INVALID])), set(map(int, b[b != INVALID]))
            n, u = len(aa & bb), len(aa | bb)
            intersection.append(n); jaccard.append(n / u if u else 1.0); exact.append(aa == bb)
        rows.append(dict(round=rnd + 1, sharedAddresses=summary(intersection),
                         jaccard=summary(jaccard), identicalSetFraction=float(np.mean(exact))))
    return dict(caution='Physical address overlap only. Camera rays, guides and RNG algorithms differ; this is not a parity or quality test.', rounds=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--old', type=Path, default=DEFAULT_OLD)
    ap.add_argument('--new', type=Path, default=DEFAULT_NEW)
    ap.add_argument('--nominal-map', type=Path, default=DEFAULT_MAP)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    old, new = load(args.old, 'epidirect'), load(args.new, 'ssa')
    views = np.fromfile(args.nominal_map, '<u4').view('u1')[:STRIDE * HEIGHT]
    assert len(views) == STRIDE * HEIGHT and np.all(views < NV)
    assert all(old['optics'][k] == new['optics'][k] for k in ('lineCount', 'tanTilt', 'offset', 'reverseViews', 'viewCount'))
    result = dict(createdUTC=datetime.now(timezone.utc).isoformat(), rendererLaunched=False,
                  residualDefinition='FP32(FP32(n-guideN)-FP32(FP32(3*guideShear)*deltaView))/3, in panel pixels. Continuous deltaView uses saved centered guide view; nominal deltaView uses authoritative integer camera IDs. Same residual is descriptive only for S rounds.',
                  note='New continuous residual summaries use the exact saved-guide FP32 predicate; previous report used a float64 physical-target-center descriptive residual, so tiny last-digit differences are expected.',
                  nominalMap=source(args.nominal_map), helper=source(__file__),
                  continuous=analyze(old), nominal=analyze(new, views), addressOverlap=overlap(old, new),
                  provenance={
                      'emptyAttempt54Percent': dict(path=str(ROOT / 'Falcor/docs/light_field/EPIDIRECT_ALGORITHM_AND_RESULTS.md'),
                          lines='372-395, 416-421, 755-784', percent=54.43,
                          meaning='Original bounded-retry attempts with empty integer stripe intervals; NOT missing slots in current optimized enumeration.',
                          originalMeanFill=3.9345, occupiedProposalMeanFill=4.2575,
                          verifiedEnumerationMeanFill=5.9951),
                      'screenshot': dict(path=str(ROOT / 'output/sss-aaa-rgb-target/REPORT.md'), lines='21-25, 37-38',
                          SSSFrameMs=61.89110002014786, SSAFrameMs=60.5461000232026,
                          meaning='Continuous optimized enumeration; reused validated SSA quality captures with fresh timing.'),
                      'oldReport': str(args.old / 'REPORT.md'), 'newReport': str(args.new / 'REPORT.md')})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(output=str(args.out.resolve()),
                          oldPool=result['continuous']['eligible']['mean'], newPool=result['nominal']['eligible']['mean'],
                          oldAFill=result['continuous']['rounds'][2]['meanAccepted'], newAFill=result['nominal']['rounds'][2]['meanAccepted'])))


if __name__ == '__main__':
    main()

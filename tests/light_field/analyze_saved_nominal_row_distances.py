"""Analyze retained primary-hit pairs by row offset; never launches a renderer."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main(out):
    base = Path('D:/Falcor9-Benchmarks/cornell-ssa-three-bands-normal-depth-gate/20261112T084549774848Z')
    nine = Path('D:/Falcor9-Benchmarks/cornell-ssa-nine-row-gated/20261112T095359700005Z')
    arms = [('v4-y1-r8', base/'original/nominal-tiles/diagnostic', 4, 1, 8),
            ('v4-y4-r1', nine/'wide4/nominal-tiles/diagnostic', 4, 4, 1),
            ('v4-y20-r1', base/'wide4/nominal-tiles/diagnostic', 4, 20, 1),
            ('v16-y20-r1', base/'wide16/nominal-tiles/diagnostic', 16, 20, 1)]
    hashes, results = {}, {}
    reference_targets, reference_seeds = None, None

    def read(path):
        raw = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw

    def stats(d, row, same):
        if not len(d):
            return {'pairs': 0}
        return dict(pairs=len(d), meanMm=float(d.mean()), medianMm=float(np.median(d)),
                    p95Mm=float(np.quantile(d, .95)), p99Mm=float(np.quantile(d, .99)),
                    maxMm=float(d.max()), within1mmPct=float(100*np.mean(d <= 1)),
                    within5mmPct=float(100*np.mean(d <= 5)), within10mmPct=float(100*np.mean(d <= 10)),
                    meanAbsRows=float(row.mean()), sameTangentPlanePct=float(100*same.mean()))

    for name, folder, views, ry, rx in arms:
        samples = json.loads(read(folder/'samples.json'))
        seeds = [s['seed'] for s in samples]
        assert len(seeds) == len(set(seeds)) == 8
        if reference_seeds is None: reference_seeds = seeds
        assert seeds == reference_seeds
        distances, rows, planes, per_seed = [], [], [], []
        selected_total, invalid_hits = 0, 0
        for sample in samples:
            meta, settings = sample['neighbors'], sample['statistics']
            assert settings['epiDirectNominalRankTiles'] and settings['epiGeometryGate']
            assert settings['randomDiskSampling'] == 'SameViewTableR10'
            assert settings['epiDirectViewRadius'] == views and settings['epiDirectResidualRadius'] == rx
            assert meta['compatibilityGeometry'] == 'InitialPrimaryHit'
            assert meta['rounds'] == 3 and meta['slots'] == 6 and meta['sampleCount'] == 4095
            n = meta['sampleCount']
            path = folder/Path(meta['path']).name
            ids = np.frombuffer(read(path), dtype='<u4').reshape(3, n, 6)[2]
            target = np.frombuffer(read(Path(str(path)+'.compat-target.f32')), dtype='<f4').reshape(n, 6).astype('f8')
            source = np.frombuffer(read(Path(str(path)+'.compat-source.f32')), dtype='<f4').reshape(3, n, 6, 6)[2].astype('f8')
            if reference_targets is None: reference_targets = target.copy()
            assert np.array_equal(target, reference_targets)
            target_ids = np.arange(n, dtype=np.int64)*meta['sampleStride']
            selected = ids != meta['invalidId']
            dy = np.abs(ids.astype(np.int64)//4320 - (target_ids//4320)[:, None])
            assert np.all(dy[selected] <= ry)
            assert np.all(ids[selected] < meta['targetCount'])
            assert not np.any(selected & (ids == target_ids[:, None]))
            tp, tn = target[:, None, :3], target[:, None, 3:]
            sp, sn = source[..., :3], source[..., 3:]
            valid = selected & (np.sum(tn*tn, axis=-1) > .5) & (np.sum(sn*sn, axis=-1) > .5)
            valid &= np.all(np.isfinite(tp), axis=-1) & np.all(np.isfinite(sp), axis=-1)
            delta = sp-tp
            d = np.linalg.norm(delta, axis=-1)*1000
            same = (np.sum(tn*sn, axis=-1) > .999) & (np.abs(np.sum(delta*tn, axis=-1))*1000 < .01)
            selected_total += int(selected.sum())
            invalid_hits += int((selected & ~valid).sum())
            distances.append(d[valid]); rows.append(dy[valid]); planes.append(same[valid])
            per_seed.append(dict(seed=sample['seed'], **stats(d[valid], dy[valid], same[valid])))
        d, row, same = map(np.concatenate, (distances, rows, planes))
        bins = []
        for lo, hi in [(0,0),(1,1),(2,4),(5,10),(11,20)]:
            mask = (row >= lo) & (row <= hi)
            if np.any(mask):
                bins.append(dict(minAbsRow=lo, maxAbsRow=hi, fractionPct=float(100*mask.mean()),
                                 **stats(d[mask], row[mask], same[mask])))
        assert sum(b['pairs'] for b in bins) == len(d)
        exact_rows = [dict(absRow=int(y), **stats(d[row == y], row[row == y], same[row == y])) for y in np.unique(row)]
        results[name] = dict(source=str(folder), band=dict(views=views,rowRadius=ry,residualPixels=rx),
                             selectedPairs=selected_total, invalidHitSelected=invalid_hits,
                             acceptedPerTarget=selected_total/(8*4095), overall=stats(d,row,same),
                             rowBins=bins, exactRows=exact_rows, perSeed=per_seed)
    evidence = dict(rendererLaunched=False, seeds=reference_seeds, sampledTargets=4095,
                    distanceDefinition='Euclidean distance between captured primary hits in millimetres; scene units metres',
                    population='Final A selected pairs after normal/depth gate; pair-weighted over eight seeds; not all eligible candidates',
                    fixed='Diffuse Cornell 1440x2560; DiscreteNominal Point; 18.409167 mm/view; one tree; gated R10 S6 S6 then A6',
                    caveats=['Not the rectangular-spatial compact sweep; its per-band geometry was not retained.',
                             'Same tangent plane is a proxy: normal dot >0.999 and plane separation <0.01 mm.',
                             'Different bands may accept different target/source pairs; geometry is not a causal error decomposition.',
                             'Eight seeds reuse the same 4095 target positions; pairs are not independent observations.'],
                    targetGeometryBitwiseAcrossSeedsAndArms=True, sourceHashes=hashes, arms=results)
    out.mkdir(parents=True, exist_ok=True)
    (out/'results.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    for name, arm in results.items():
        print(json.dumps(dict(arm=name,acceptedPerTarget=arm['acceptedPerTarget'],invalid=arm['invalidHitSelected'],
                              overall=arm['overall'],rowBins=arm['rowBins'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)

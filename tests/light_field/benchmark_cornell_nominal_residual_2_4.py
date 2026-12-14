"""Authorized nominal SSA residual ablation: new +/-2 and +/-4 panel pixels.

Reuse saved +/-1 and +/-8 quality seeds; refresh all four frame timings.
No renderer edits, new PT references, or matched-SPP PT benchmarks.
"""
from pathlib import Path
import argparse
import ast
import json
import os
import shutil
import traceback
import numpy as np
import benchmark_cornell_nine_row_gate as driver

base = driver.base
b = base.b
band = base.band
OUT = None
RUNTIME = driver.RUNTIME
SEEDS = base.SEEDS
METRICS = base.METRICS
NEW = ('residual2', 'residual4')
ARMS = ('residual1', 'residual2', 'residual4', 'residual8')
RADII = {arm: float(arm.removeprefix('residual')) for arm in ARMS}
GATED = driver.GATED
THIN = Path('D:/Falcor9-Benchmarks/cornell-ssa-thin-three-row-gated/20261112T092621240015Z')
EXISTING = {'residual1': THIN/'wide4/nominal-tiles',
            'residual8': GATED/'original/nominal-tiles'}


def config(arm, phase, diagnostic=False):
    c = b.read(EXISTING['residual8']/'quality/settings.json')
    c.update(scene=str(OUT/'cornell_box.pyscene'), phase=phase,
             seeds=SEEDS if diagnostic else SEEDS+[SEEDS[0]] if phase == 'quality' else [])
    lf = c['options']['lightFieldOptions']
    lf.update(calibrationProfile=str(OUT/'calibration.json'),
              epiDirectResidualRadius=RADII[arm], neighborDiagnosticSamples=4096 if diagnostic else 0,
              measureReuseSuccess=diagnostic, profileReuseStages=phase == 'profile')
    assert lf['interlacedViewMode'] == 'DiscreteNominal' and lf['filter'] == 'Point'
    assert lf['epiDirectNominalRankTiles'] and lf['epiGeometryGate']
    assert lf['randomDiskSampling'] == 'SameViewTableR10'
    assert lf['epiDirectViewRadius'] == 4 and lf['epiRowRadius'] == 1
    assert lf['rounds'] == 3 and lf['epiDirectSpatialRounds'] == 2
    assert lf['spatialNeighbors'] == lf['epiNeighbors'] == 6
    return c


def prepare():
    if (OUT/'prepared.json').exists():
        return
    b.idle()
    assert shutil.disk_usage(OUT).free > 8*2**30
    assert b.hashes(RUNTIME) == b.read(driver.PREV/'manifest.json')['runtimeHashes']
    for name in ('cornell_box.pyscene', 'calibration.json'):
        shutil.copy2(GATED/name, OUT/name)
        assert b.sha(OUT/name) == b.sha(driver.PREV/name)
    worker = (driver.PREV/'worker.py').read_text()
    original = "['.reservoirs.bin','.compat-target.f32','.compat-source.f32']"
    replacement = "['.reservoirs.bin','.primary-emission.f32','.conditional-channel.f32']"
    assert original in worker
    worker = worker.replace(original, replacement)
    worker = worker.replace('                        scratch.unlink()',
                            '                        assert scratch.resolve().is_relative_to(out.resolve())\n                        scratch.unlink()')
    ast.parse(worker)
    (OUT/'worker.py').write_text(worker)
    for p in (Path(__file__), Path(driver.__file__), Path(base.__file__), Path(base.prior.__file__),
              Path(band.__file__), Path(b.__file__), Path(base.validation.__file__), Path(base.validation.base.__file__)):
        shutil.copy2(p, OUT/p.name)
    # Prove all renderer options other than residual width are held fixed.
    template = config('residual8', 'quality')
    for arm in ARMS:
        c = config(arm, 'quality')
        c['options']['lightFieldOptions']['epiDirectResidualRadius'] = 8.
        assert c == template
    for arm, folder in EXISTING.items():
        c = config(arm, 'quality')
        old = b.read(folder/'quality/settings.json')
        c['options']['lightFieldOptions']['calibrationProfile'] = old['options']['lightFieldOptions']['calibrationProfile']
        assert c['options'] == old['options'], (arm, 'Old quality settings differ')
        assert b.read(folder.parent.parent/'completion.json')['complete']
    ref = b.read(GATED/'references.json')['nominal-tiles']
    assert b.sha(ref['path']) == ref['sha256']
    b.write(OUT/'reference.json', ref)
    b.write(OUT/'protocol.json', dict(scope=__doc__, residualPixels=RADII,
        viewRadius=4, rowRadius=1, rowsIncludingTarget=3, newQualityArms=NEW,
        savedQualityControls={a: str(p) for a,p in EXISTING.items()},
        settings='Fully diffuse Cornell, 1440x2560 native Go; DiscreteNominal Point; 18.409167 mm/view; one initial tree; S6 S6 A6; SameViewTableR10; Hybrid; six bounces; primary emission separate, reflected DI reused; common LuminanceRGB target and conditional physical-channel shading; temporal/repurposing/RTXDI off.',
        gate='S and A retain valid-normal, dot>=0.5 and radial-depth difference <10% of target-depth tests; selected-slot rejection without refill.',
        seeds=SEEDS, quality='Eight independent seeds plus deterministic first-seed repeat for each new width. Existing eight-seed +/-1 and +/-8 quality reused, with fresh first-seed image parity checks.',
        timing='All four widths freshly timed; three alternating process medians each; profiler OFF; 2s precondition,24 warmup,16 fenced measurements; startup excluded.',
        profile='Fresh separately instrumented selection/shift/merge stage timings for all four widths; profiler ON; not additive to profiler-OFF wall times.',
        diagnostics='Eight instrumented seeds/new width; 4095 sampled targets/seed; independent full-row support, exact RNG replay, gate checks, S-prefix ID parity and image parity.',
        metrics=b.read(GATED/'protocol.json')['metrics'],
        timeError='milliseconds*(mean per-seed error)^2; milliseconds*mean(per-seed error^2) saved separately.',
        uncertainty='20000 paired-seed bootstrap resamples, excluding reference and timing uncertainty.',
        newPTRenders=False, storage='Reuses immutable hash-verified frozen runtime; all new captures and scratch on allocated D:; unused full-bank and component scratch removed after each diagnostic export.'))
    b.write(OUT/'manifest.json', dict(runtimePath=str(RUNTIME), runtimeHashes=b.hashes(RUNTIME),
        camera=b.read(driver.PREV/'manifest.json')['camera'], runtimeSource=str(driver.PREV/'manifest.json'),
        sourceProvenance=b.read(driver.PREV/'manifest.json').get('validatedSource'),
        reference=ref, workerSHA256=b.sha(OUT/'worker.py'), controllerSHA256=b.sha(__file__),
        sceneSHA256=b.sha(OUT/'cornell_box.pyscene'), calibrationSHA256=b.sha(OUT/'calibration.json')))
    b.write(OUT/'configs.json', {a: config(a, 'quality') for a in ARMS})
    b.write(OUT/'prepared.json', dict(complete=True))


def diagnostic(arm):
    folder = OUT/arm/'diagnostic'
    rows = b.read(folder/'samples.json')
    quality = b.read(OUT/arm/'quality/samples.json')
    oldrows = b.read(EXISTING['residual8']/'diagnostic/samples.json')
    views = np.fromfile(base.VALID/'order1.views.u32', '<u4').view('u1')[:11059200]
    camera = np.array(b.read(OUT/'manifest.json')['camera']['position'], dtype='f4')
    pools = {}
    counts_all, accepted_all, rawfill_all, residuals, distances, viewoffsets, rowoffsets = [], [], [], [], [], [], []
    ids_all = []
    for row, q in zip(rows, quality):
        b.status('Auditing selected neighbours', arm=arm, seed=row['seed'])
        assert row['seed'] == q['seed']
        assert np.array_equal(b.rgb(folder/row['image']).view('u4'), b.rgb(OUT/arm/'quality'/q['image']).view('u4'))
        stats = row['statistics']
        assert stats['conditionalPhysicalChannelShading'] and stats['epiGeometryGate']
        assert stats['reuseTargetFunction'] == 'LuminanceRGB'
        meta = row['neighbors']; p = meta['path']
        assert meta['sampleCount'] == 4095 and meta['rounds'] == 3 and meta['slots'] == 6
        ids = np.fromfile(p, '<u4').reshape(3, meta['sampleCount'], 6)
        guides = np.fromfile(p+'.epi-guide.f32', '<f4').reshape(-1,4)
        targets = np.arange(len(guides), dtype='u4')*meta['sampleStride']
        epoch = (int(row['seed'])+2*0x9e3779b9)&0xffffffff
        raw = []; counts = []
        for target, guide in zip(targets, guides):
            key = (int(target), guide.tobytes())
            case = np.zeros((), base.validation.base.DT)
            case['guide'] = guide; case['key'] = (target, epoch, 2, 6); case['band'] = (4,1,RADII[arm],0)
            if key not in pools:
                pools[key] = base.validation.gpu_pool(case, views)
            pool = pools[key]; counts.append(len(pool))
            selected = base.validation.base.select(pool, case['key'])
            raw.append(list(selected)+[0xffffffff]*(6-len(selected)))
        raw = np.asarray(raw, dtype='u4'); valid = ids != 0xffffffff
        assert np.array_equal(ids[2][valid[2]], raw[valid[2]])
        assert not np.any((ids == targets[None,:,None]) & valid)
        for selected in ids[2]:
            vals = selected[selected != 0xffffffff]
            assert len(vals) == len(set(map(int, vals)))
        old = next(x for x in oldrows if x['seed'] == row['seed'])
        oldids = np.fromfile(old['neighbors']['path'], '<u4').reshape(ids.shape)
        assert np.array_equal(ids[:2], oldids[:2]), 'Spatial prefix changed'
        targethit = np.fromfile(p+'.compat-target.f32', '<f4').reshape(-1,6)
        sourcehit = np.fromfile(p+'.compat-source.f32', '<f4').reshape(3,len(guides),6,6)
        dot = np.sum(sourcehit[...,3:]*targethit[None,:,None,3:], axis=-1)
        td = np.linalg.norm(targethit[:,:3]-camera, axis=-1)[None,:,None]
        sd = np.linalg.norm(sourcehit[...,:3]-camera, axis=-1)
        assert np.all(dot[valid] >= .5-1e-6) and np.all((abs(td-sd)-.1*td)[valid] < 1e-6)
        safe = np.where(valid[2], ids[2], 0)
        dv = views[safe].astype('i4')-views[targets,None].astype('i4')
        dy = safe.astype('i8')//4320-(targets.astype('i8')//4320)[:,None]
        dx = np.float32(safe%4320)-guides[:,0,None]
        rho = np.float32(dx-np.float32(np.float32(3)*guides[:,3,None]*dv.astype('f4')))/np.float32(3)
        assert np.all(abs(dv[valid[2]]) <= 4) and np.all(abs(dy[valid[2]]) <= 1)
        assert np.all(abs(rho[valid[2]]) <= RADII[arm]+1e-6)
        counts_all.append(counts); rawfill_all.append((raw != 0xffffffff).sum(1))
        accepted_all.append(valid.sum(2).mean(1))
        residuals.extend(abs(rho[valid[2]])); viewoffsets.extend(abs(dv[valid[2]])); rowoffsets.extend(abs(dy[valid[2]]))
        distances.extend(np.linalg.norm(sourcehit[2,...,:3]-targethit[:,None,:3],axis=-1)[valid[2]])
        ids_all.append(ids)
    assert [x['seed'] for x in rows] == SEEDS
    counts = np.asarray(counts_all)
    np.savez_compressed(folder/'selected-distributions.npz', selectedIDs=np.asarray(ids_all), eligibleCounts=counts,
        absResidualPixels=np.asarray(residuals), absViewOffset=np.asarray(viewoffsets),
        absRowOffset=np.asarray(rowoffsets), primaryHitDistance=np.asarray(distances))
    return dict(eligiblePopulation=band.summary(counts.ravel()),
        underfilledPopulationFraction=float(np.mean(counts<6)), meanProposed=float(np.mean(rawfill_all)),
        meanAcceptedByRound=np.mean(accepted_all, axis=0).tolist(),
        residualPixels=band.summary(residuals), absViewOffset=band.summary(viewoffsets),
        absRowOffset=band.summary(rowoffsets), primaryHitDistance=band.summary(distances),
        sampledTargetSeedPairs=int(counts.size), exactRNGSurvivorParity=True,
        geometryGatesPassed=True, spatialPrefixIDsBitwise=True, diagnosticImagesBitwise=True)


def analyze():
    refmeta = b.read(OUT/'reference.json')
    assert b.sha(refmeta['path']) == refmeta['sha256']
    reference = np.load(refmeta['path']).astype('f8')
    boot = np.random.default_rng(20261112).integers(0,8,(20000,8))
    results = {}
    for arm in ARMS:
        source = OUT/arm if arm in NEW else EXISTING[arm]
        samples = b.read(source/'quality/samples.json')
        assert [r['seed'] for r in samples] == SEEDS+[SEEDS[0]]
        assert np.array_equal(b.rgb(source/'quality'/samples[0]['image']).view('u4'), b.rgb(source/'quality'/samples[-1]['image']).view('u4'))
        phases = ['profile']+[f'timing-{i}' for i in range(3)]
        phases += ['quality','diagnostic'] if arm in NEW else ['validation']
        for phase in phases:
            p = OUT/arm/phase
            assert b.read(p/'completion.json')['complete'] and b.read(p/'process-result.json')['code'] == 0
        if arm not in NEW:
            fresh = b.read(OUT/arm/'validation/samples.json')[0]
            assert fresh['seed'] == samples[0]['seed']
            assert np.array_equal(b.rgb(OUT/arm/'validation'/fresh['image']).view('u4'), b.rgb(source/'quality'/samples[0]['image']).view('u4'))
        per = [dict(seed=r['seed'], **base.prior.score(b.rgb(source/'quality'/r['image']).astype('f8'), reference)) for r in samples[:8]]
        times = [float(np.median(b.read(OUT/arm/f'timing-{i}/timing.json')['samplesMs'])) for i in range(3)]
        ms = float(np.median(times)); errors = {}
        for metric in METRICS:
            x = np.array([p[metric] for p in per])
            errors[metric] = dict(mean=float(x.mean()), std=float(x.std(ddof=1)),
                bootstrap95=np.quantile(x[boot].mean(1),[.025,.975]).tolist(),
                timeErrorMs=ms*float(x.mean()**2), timeMeanSquaredErrorMs=ms*float(np.mean(x*x)))
        if arm in NEW:
            diag = diagnostic(arm)
        else:
            previous = b.read((THIN if arm == 'residual1' else GATED)/'results.json')['arms'][
                'wide4/nominal-tiles' if arm == 'residual1' else 'original/nominal-tiles']
            diag = dict(meanAcceptedByRound=previous['meanAcceptedByRound'], meanProposed=previous['ungatedAngularFill'],
                source=str(source), note='Existing eight-seed diagnostics reused; fresh first-seed image verified bitwise.')
        results[arm] = dict(residualPixels=RADII[arm], frameMs=ms, processMedians=times,
            errors=errors, perSeed=per, qualitySource=str(source/'quality'),
            roundProfile=band.stages(arm), diagnostics=diag, deterministicRepeat=True,
            savedControlReplayBitwise=True if arm not in NEW else None)
        b.write(OUT/'partial-results.json', results)
    for arm, r in results.items():
        r['versusResidual8'] = {}
        for metric in METRICS:
            x=np.array([p[metric] for p in r['perSeed']]); z=np.array([p[metric] for p in results['residual8']['perSeed']])
            r['versusResidual8'][metric]=dict(changePercent=100*float(x.mean()/z.mean()-1),
                pairedChange95=np.quantile(100*(x[boot].mean(1)/z[boot].mean(1)-1),[.025,.975]).tolist(),
                timeErrorChangePercent=100*(r['errors'][metric]['timeErrorMs']/results['residual8']['errors'][metric]['timeErrorMs']-1))
    b.write(OUT/'results.json', dict(protocol=b.read(OUT/'protocol.json'), reference=refmeta, arms=results))
    lines=['# Nominal SSA: horizontal EPI residual ablation', '', b.read(OUT/'protocol.json')['settings'], '',
        'Only the final angular horizontal residual radius changes. All bands use +/-4 views, +/-1 row (3 total rows), uniform rank tiles and normal/depth gating without refill. Existing +/-1 and +/-8 eight-seed quality captures are reused and freshly verified; all timings and per-round profiles are new. No matched-SPP PT render.', '',
        '| Residual +/-px | Proposed A /6 | Accepted A /6 | Frame ms | RMSE | relRMSE | MAPE | ms x RMSE^2 | ms x relRMSE^2 | ms x MAPE^2 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in results.values():
        d=r['diagnostics']
        lines.append(f"| {r['residualPixels']:g} | {d['meanProposed']:.4f} | {d['meanAcceptedByRound'][2]:.4f} | {r['frameMs']:.3f} | "+
                     ' | '.join(f"{r['errors'][k]['mean']:.9f}" for k in METRICS)+' | '+
                     ' | '.join(f"{r['errors'][k]['timeErrorMs']:.9f}" for k in METRICS)+' |')
    lines+=['','## Uncertainty against +/-8 pixels','','| Residual | Metric | Change % | Paired seed 95% interval | Time-error change % |','|---:|---|---:|---|---:|']
    for r in results.values():
        for k,v in r['versusResidual8'].items():
            lines.append(f"| {r['residualPixels']:g} | {k} | {v['changePercent']:+.3f} | {v['pairedChange95']} | {v['timeErrorChangePercent']:+.3f} |")
    lines+=['','## Separate GPU profiles','','| Residual | Round | Selection ms | Shift ms | Merge ms |','|---:|---:|---:|---:|---:|']
    for r in results.values():
        for rnd,p in r['roundProfile'].items():
            lines.append(f"| {r['residualPixels']:g} | {rnd} | {p['LF neighbor selection']:.3f} | {p['LF path shifts']:.3f} | {p['LF reservoir gather']:.3f} |")
    lines+=['','Eight paired seeds; bootstrap intervals exclude timing/reference uncertainty. Timings are medians of three alternating process medians, profiler OFF. GPU stage profiles use profiler ON and cannot be added to or subtracted from those frame timings.',
        '',b.read(OUT/'protocol.json')['metrics'],'',b.read(OUT/'protocol.json')['timeError'],
        '',f"Reference: {refmeta['spp']} SPP; {refmeta['path']}; estimated reference noise: {refmeta['noise']}.",
        '', 'Validation: all new instrumented images match quality images bitwise; sampled S-prefix IDs match the original control; independent full-row population and exact RNG replay match all surviving A slots; geometry gates, distinctness and self exclusion pass. Runtime hashes unchanged. Changes in residual width also change eligible population and accepted neighbour count; this does not isolate proximity at fixed fill.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    assert b.hashes(RUNTIME) == b.read(OUT/'manifest.json')['runtimeHashes']
    b.write(OUT/'completion.json', dict(complete=True, arms=list(results), newQualityArms=NEW,
        resultsSHA256=b.sha(OUT/'results.json'), reportSHA256=b.sha(OUT/'REPORT.md')))


def run():
    prepare()
    for arm in EXISTING:
        c=config(arm,'quality'); c['seeds']=[SEEDS[0]]
        driver.launch(arm+'/validation',c)
    for arm in NEW:
        driver.launch(arm+'/quality',config(arm,'quality'))
        driver.launch(arm+'/diagnostic',config(arm,'quality',True))
    for repeat in range(3):
        for arm in (ARMS if repeat%2 == 0 else ARMS[::-1]):
            driver.launch(arm+f'/timing-{repeat}',config(arm,'timing'))
    for arm in ARMS:
        driver.launch(arm+'/profile',config(arm,'profile'))
    analyze()


if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--out', required=True, type=Path); ap.add_argument('--analyze', action='store_true')
    args=ap.parse_args(); OUT=args.out
    assert OUT.drive.upper() == 'D:' and OUT.is_dir()
    driver.OUT=OUT; base.OUT=OUT; b.OUT=OUT; band.OUT=OUT
    (OUT/'scratch').mkdir(exist_ok=True)
    os.environ.update(TEMP=str(OUT/'scratch'),TMP=str(OUT/'scratch'),PYTHONDONTWRITEBYTECODE='1')
    try:
        analyze() if args.analyze else run()
    except Exception:
        b.write(OUT/'failure.json',dict(traceback=traceback.format_exc()))
        raise

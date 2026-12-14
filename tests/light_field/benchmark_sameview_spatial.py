"""Explicit 1-tree, 1/3-round SameViewTableR10 timing and error benchmark.

Frozen validated runtime; existing matching diffuse-Cornell PT reference.
No renderer code edits and no equal-time PT campaign.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import numpy as np
import benchmark_lf_baseline_ablation as b

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent/'output/sameview-table-r10'
REFRUN = ROOT.parent/'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing'
OUT = SOURCE/'benchmark-t1-s1-s3'
METRICS = ('RMSE', 'relRMSE', 'MAPE')
SEEDS = [27182819+104729*i for i in range(8)]


def config(rounds, phase):
    c = b.read(SOURCE/'smoke-Continuous-SingleView/settings.json')
    c.update(phase=phase, seeds=SEEDS+[SEEDS[0]] if phase == 'quality' else [])
    c['options']['lightFieldOptions'].update(rounds=rounds, profileReuseStages=phase == 'profile')
    return c


def launch(rounds, phase, suffix=''):
    return b.launch(f's{rounds}/{phase}{suffix}', config(rounds, phase), runtime=SOURCE/'runtime')


def analyze():
    assert b.hashes(SOURCE/'runtime') == b.read(OUT/'manifest.json')['runtimeHashes'], 'Frozen runtime changed during campaign'
    refmeta = b.read(REFRUN/'reference/metadata.json')
    assert b.sha(refmeta['path']) == refmeta['sha256']
    ref = np.load(refmeta['path']).astype('f8')
    den = ref + .01*ref.mean()
    rng = np.random.default_rng(20261031)
    indices = rng.integers(0, 8, (20000, 8))
    arms = {}
    for rounds in (1, 3):
        f = OUT/f's{rounds}/quality'
        samples = b.read(f/'samples.json')
        assert len(samples) == 9 and [s['seed'] for s in samples] == SEEDS+[SEEDS[0]]
        assert np.array_equal(b.rgb(f/samples[0]['image']).view('u4'), b.rgb(f/samples[-1]['image']).view('u4'))
        rows = []
        for s in samples[:-1]:
            path = f/s['image']
            im = b.rgb(path).astype('f8')
            assert im.shape == ref.shape
            e = im-ref
            rows.append(dict(seed=s['seed'], image=str(path), sha256=b.sha(path),
                RMSE=float(np.sqrt(np.mean(e*e))), relRMSE=float(np.sqrt(np.mean((e/den)**2))),
                MAPE=float(np.mean(abs(e)/den))))
        medians = [float(np.median(b.read(OUT/f's{rounds}/timing-{i}/timing.json')['samplesMs'])) for i in range(3)]
        ms = float(np.median(medians))
        summary = {}
        for k in METRICS:
            values = np.array([r[k] for r in rows])
            summary[k] = dict(mean=float(values.mean()), sampleStdDev=float(values.std(ddof=1)),
                meanBootstrap95=np.quantile(values[indices].mean(1), [.025,.975]).tolist(),
                timeError=ms/1000*float(values.mean())**2,
                timeMeanSquaredError=ms/1000*float(np.mean(values**2)))
        p = b.read(OUT/f's{rounds}/profile/profile.json')
        stages = {}
        for name in ('LF neighbor selection', 'LF path shifts', 'LF reservoir gather'):
            events = [e for k,e in p['events'].items() if k.endswith('/'+name+'/gpu_time')]
            assert events, (name, list(p['events']))
            records = np.array([e['records'] for e in events]).sum(0)
            stages[name] = dict(medianMs=float(np.median(records)), meanMs=float(records.mean()))
        fractions = {k:refmeta['noise'][k]/min(r[k] for r in rows) for k in METRICS}
        arms[str(rounds)] = dict(frameMs=ms, processMedianMs=medians, perSeed=rows,
            errors=summary, gpuStages=stages, profileFrameCount=p['frame_count'],
            referenceNoiseFractionOfSmallestSeedError=fractions, referencePasses5Percent=max(fractions.values())<=.05,
            deterministicReplayBitwise=True)
    comparison = dict(frameRatio3over1=arms['3']['frameMs']/arms['1']['frameMs'], errors={})
    for k in METRICS:
        a = np.array([r[k] for r in arms['1']['perSeed']]); z = np.array([r[k] for r in arms['3']['perSeed']])
        comparison['errors'][k] = dict(changePercent=100*(float(z.mean()/a.mean())-1),
            pairedChangePercentBootstrap95=np.quantile(100*(z[indices].mean(1)/a[indices].mean(1)-1), [.025,.975]).tolist(),
            timeErrorChangePercent=100*(arms['3']['errors'][k]['timeError']/arms['1']['errors'][k]['timeError']-1))
    result = dict(settings=b.read(OUT/'manifest.json')['settings'], arms=arms, comparison=comparison,
        reference=refmeta, metricDefinitions='Full-image linear physical R/G/B subpixels, not luminance. RMSE=sqrt(mean(e^2)); relRMSE=sqrt(mean((e/(R+epsilon))^2)); MAPE=mean(abs(e)/(R+epsilon)); epsilon=.01*mean(R).',
        timeConvention='t in seconds: t*(mean per-seed metric)^2. timeMeanSquaredError stores the distinct t*mean(per-seed metric^2).',
        uncertainty='Bootstrap resamples the eight paired seeds; excludes reference and timing uncertainty. Timing reports three independent process medians.',
        matchedPT=False)
    b.write(OUT/'results.json', result)
    lines = ['# Same-view spatial reuse: one versus three rounds', '', result['settings'], '',
        'Eight independent quality seeds plus a repeated-seed bitwise check per arm. Frame time is the median of three independent process medians (16 synchronized frames each, profiler/capture/statistics readback off). GPU stage timings come from separate instrumented runs.', '',
        '| Rounds | Frame ms | Process median range ms | RMSE | relRMSE | MAPE | t x RMSE² | t x relRMSE² | t x MAPE² |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r,a in arms.items():
        e=a['errors']; low=min(a['processMedianMs']); high=max(a['processMedianMs'])
        lines.append(f"| {r} | {a['frameMs']:.3f} | {low:.3f}–{high:.3f} | {e['RMSE']['mean']:.9f} | {e['relRMSE']['mean']:.9f} | {e['MAPE']['mean']:.9f} | {e['RMSE']['timeError']:.9g} | {e['relRMSE']['timeError']:.9g} | {e['MAPE']['timeError']:.9g} |")
    lines += ['', result['metricDefinitions'], '', result['timeConvention'], '',
        '| Rounds | Selection GPU ms | Shifts GPU ms | Merge GPU ms |','|---|---:|---:|---:|']
    for r,a in arms.items():
        st=a['gpuStages']; lines.append(f"| {r} | {st['LF neighbor selection']['medianMs']:.3f} | {st['LF path shifts']['medianMs']:.3f} | {st['LF reservoir gather']['medianMs']:.3f} |")
    lines += ['', 'Stage times are totals across all rounds in one frame, and do not include all other frame work.', '',
        '| Metric | 3-round error change | Paired bootstrap 95% interval | Time-error change |', '|---|---:|---|---:|']
    for k,c in comparison['errors'].items():
        lo,hi=c['pairedChangePercentBootstrap95']; lines.append(f"| {k} | {c['changePercent']:+.3f}% | [{lo:+.3f}%, {hi:+.3f}%] | {c['timeErrorChangePercent']:+.3f}% |")
    lines += ['', f"Three rounds cost {comparison['frameRatio3over1']:.3f}x the one-round frame time. Negative changes mean improvement.", '',
        f"Reference: {refmeta['spp']:,} SPP, `{refmeta['path']}`. SHA256 `{refmeta['sha256']}`.", '',
        'Reference noise fractions (relative to the smallest per-seed error):']
    for r,a in arms.items(): lines.append(f"- {r} round(s): {a['referenceNoiseFractionOfSmallestSeedError']}; passes 5% check: {a['referencePasses5Percent']}.")
    lines += ['', result['uncertainty'], '', 'This compares spatial-reuse settings. No equal-time PT render was run, so no PT win/loss is inferred.', '',
        'The nominal-same-view table remains R10 (38.71 x 37.54 native pixels), with one proposal per sector. Boundary, calibration-bin and geometry rejection may leave fewer than six neighbours. Continuous mode is the same nominal bin, not an identical camera direction.', '',
        'Exact settings, runtime hashes, reference audit, all timings and per-seed values are retained in manifest.json, settings.json sidecars and results.json.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    b.status('Complete: same-view spatial benchmark', summary={r:dict(frameMs=a['frameMs'], errors={k:a['errors'][k]['mean'] for k in METRICS}) for r,a in arms.items()})


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--run', action='store_true'); ap.add_argument('--analyze', action='store_true')
    args=ap.parse_args(); b.OUT=OUT
    if args.analyze: analyze(); return
    if not args.run: ap.error('Use --run explicitly')
    b.idle(); OUT.mkdir(parents=True, exist_ok=True)
    assert b.read(SOURCE/'validation-render.json')['passed']
    ref=b.read(REFRUN/'reference/metadata.json')
    for name,key in [('cornell_box.pyscene','sceneSHA256'),('calibration.json','calibrationSHA256')]:
        assert b.sha(SOURCE/name)==ref[key]
    assert b.sha(SOURCE/'runtime/shaders/Rendering/Materials/StandardMaterialInstance.slang')==ref['materialShaderSHA256']
    referenceSettings=b.read(REFRUN/'reference/half-0-chunk-0/settings.json')
    c=config(1,'quality')
    for k in ('maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces','useRussianRoulette','emissiveSampler'):
        assert c['options'][k]==referenceSettings['options'][k]
    for k in ('representation','filter','interlacedViewMode','boundary','repurposing','primarySampling'):
        assert c['options']['lightFieldOptions'][k]==referenceSettings['options']['lightFieldOptions'][k]
    shutil.copy2(SOURCE/'worker.py',OUT/'worker.py')
    m=b.read(SOURCE/'manifest.json')
    settings='Falcor 9; fully diffuse Cornell; native 1440x2560; Continuous Point; 18.409167 mm/view; 1 tree; 1 or 3 spatial rounds; six SameViewTableR10 slots; normal/depth gate ON; Hybrid; repurposing and temporal OFF; primary emission separated, DI reused; decoupled shading OFF.'
    manifest=dict(camera=m['camera'], settings=settings, createdUTC=datetime.now(timezone.utc).isoformat(),
        runtime=str(SOURCE/'runtime'),runtimeHashes=b.hashes(SOURCE/'runtime'), seeds=SEEDS,
        reference=ref,referenceSettingsVerified=True, matchedPT=False)
    if (OUT/'manifest.json').exists():
        assert b.read(OUT/'manifest.json')['runtimeHashes']==manifest['runtimeHashes']
    else: b.write(OUT/'manifest.json',manifest)
    for i in range(2):
        for r in ([1,3] if i==0 else [3,1]): launch(r,'timing',f'-{i}')
    for r in (1,3): launch(r,'quality')
    for r in (1,3): launch(r,'timing','-2')
    for r in (1,3): launch(r,'profile')
    analyze()


if __name__=='__main__': main()

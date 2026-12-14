"""Combine existing LF error/timing results. Does not render or rescore images."""
from pathlib import Path
import hashlib
import json
import statistics

root = Path(__file__).resolve().parents[1]
quality_dir = root/'build/lf-ssat-optimized-quality/20260928T213415Z'
timing_dir = root/'build/lf-ssat-optimized/20260929T001936Z'
disk_dir = root/'build/lf-disk-comparison/20260928T004424Z'
out = root/'build/lf-error-time-comparison/20260929T001936Z'
out.mkdir(parents=True, exist_ok=True)
quality = json.loads((quality_dir/'metrics.json').read_text())
timing = json.loads((timing_dir/'report.json').read_text())
disk = json.loads((disk_dir/'report.json').read_text())
disk_manifest = json.loads((disk_dir/'manifest.json').read_text())
manifest = quality['manifest']
assert manifest['referenceSHA256'] == disk_manifest['referenceSHA256']
assert manifest['seeds'] == disk_manifest['seeds']
assert manifest['protocol'] == disk_manifest['metricProtocol']
assert manifest['scorerSHA256'] == disk_manifest['scorerSHA256']

rows = []
for rounds in [1,3]:
    disk_row = next(r for r in disk if r['case'] == f'Disk-r16-{rounds}round')
    for method in ['Random disk 16 px', 'PrunedRace', 'Envelope']:
        if method == 'Random disk 16 px':
            errors = disk_row
            times = {phase: disk_row['timing'][phase]['wallMeanMs'] for phase in ['static','moving']}
            error_source = disk_dir/'report.json'
            time_source = error_source
            config_paths = [disk_dir/f'Disk-r16-{rounds}round/configuration.json']
        else:
            errors = next(r for r in quality['results'] if r['sampler'] == method and r['rounds'] == rounds)
            times = {phase: next(r['wallMs'] for r in timing if r['sampler'] == method and r['rounds'] == rounds and r['phase'] == phase)
                     for phase in ['static','moving']}
            error_source = quality_dir/'metrics.json'
            time_source = timing_dir/'report.json'
            config_paths = [quality_dir/f'{method}-{rounds}round/configuration.json', timing_dir/f'{method}-{rounds}round/configuration.json']
        baseline_config = json.loads((disk_dir/f'Disk-r16-{rounds}round/configuration.json').read_text())
        for path in config_paths:
            config = json.loads(path.read_text())
            assert config['camera'] == baseline_config['camera']
            assert config['dimensions'] == baseline_config['dimensions']
            opt, base = config['options'], baseline_config['options']
            for key in ['samplesPerPixel','maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces',
                        'tracePassMode','useRussianRoulette','emissiveSampler','useReSTIRPT','useSER','reSTIRPathTracingOptions']:
                assert opt[key] == base[key], (method, key)
            for key in ['representation','filter','calibrationProfile','boundary','repurposing','reuseSchedule','rounds']:
                assert opt['lightFieldOptions'][key] == base['lightFieldOptions'][key], (method,key)
        means = {key: errors['metrics'][key+'_subpixel']['mean'] for key in ['mape','rmse','relrmse']}
        row = dict(method=method, rounds=rounds, meanErrors=means, staticMs=times['static'], movingMs=times['moving'],
            standardErrors={key: errors['metrics'][key+'_subpixel']['standardError'] for key in ['mape','rmse','relrmse']},
            errorSource=str(error_source), timingSource=str(time_source))
        for phase in ['static','moving']:
            row[phase] = {key: times[phase]*means[key]**2 for key in ['mape','rmse','relrmse']}
            # Keep this alternative explicit; the requested/prior table uses square of mean error.
            row[phase+'TimeMeanSquaredError'] = {key: times[phase]*statistics.mean(s[key+'_subpixel']**2 for s in errors['perSeed'])
                                               for key in ['mape','rmse','relrmse']}
        rows.append(row)

for row in rows:
    baseline = next(r for r in rows if r['rounds'] == row['rounds'] and r['method'] == 'Random disk 16 px')
    row['percentChangeVsDisk'] = {phase: {key: 100*(row[phase][key]/baseline[phase][key]-1)
                                             for key in ['mape','rmse','relrmse']} for phase in ['static','moving']}

sources = [quality_dir/'metrics.json', timing_dir/'report.json', disk_dir/'report.json', disk_dir/'manifest.json']
result = dict(formula='time_ms * (mean of eight individual single-frame errors)^2',
    timeUnit='ms', relRMSEUnit='ratio, not percent', diskRadiusPixels=16,
    referenceSHA256=manifest['referenceSHA256'], referenceSPP=4096, seeds=manifest['seeds'],
    movingProducts='Proxy using saved STATIC-camera errors with moving-camera time; moving-camera error was not measured.',
    qualityVersion='Saved quality campaign predates latest optimizations; no new image-quality run. Same target sampling policy.',
    rows=rows, sourceHashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
text='''# Current PrunedRace / Envelope versus random disk: time-error products

Native 1440x2560 interlaced Cornell, D3D12 RTX PRO 6000 Blackwell, Gaussian LF,
repurposing OFF, temporal OFF, six neighbors per round, Reconnection and Direct
scheduling, equal three-bounce limits, one fresh path per physical subpixel.
Random-disk radius is 16 physical panel pixels, matching the previous comparison.

Products use unrounded saved mean errors: `time_ms * (mean error)^2`.
Errors are the means of eight independently scored single frames against the
same 4,096-spp PT reference, not an averaged image. relRMSE is a ratio. Lower is
better. Time is full-frame renderFrame + device.wait, not selection-only time.
The squared mean matches the previous table convention; results.json also
includes `time * mean(error^2)` separately. Finite-reference noise is retained.

The newest matched static/moving timing run supplies PrunedRace and Envelope
times. Random-disk times/errors and all eight-seed errors are reused from earlier
campaigns. The quality campaign predates the latest optimizations; these are
updated time-error summaries, not newly measured error for every optimized build.
No image was rerendered/rescored and no benchmark was run for this calculation.
Reference/scorer hashes, seeds, metric protocol, camera and common transport/
measurement options were checked for agreement.

## Static-camera products

| Method | Rounds | RMSE | relRMSE | Full frame ms | t RMSE^2 | t relRMSE^2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
'''
for r in rows:
    text+=f"| {r['method']} | {r['rounds']} | {r['meanErrors']['rmse']:.6f} | {r['meanErrors']['relrmse']:.6f} | {r['staticMs']:.3f} | {r['static']['rmse']:.3f} | {r['static']['relrmse']:.3f} |\n"
text+='''
## Moving-time proxies (static error reused)

These products combine measured moving time with saved static-camera error.
They are not measurements of moving-camera reconstruction error or equal-time
accumulated quality. The timing motion is the same +0.00025 world-X translation
per frame of both camera and target. All times are three-frame means after six
warmups; small product differences should be read with that short-run variation
and the eight-seed error uncertainty in mind.

| Method | Rounds | Moving frame ms | t RMSE^2 proxy | t relRMSE^2 proxy |
| --- | ---: | ---: | ---: | ---: |
'''
for r in rows:
    text+=f"| {r['method']} | {r['rounds']} | {r['movingMs']:.3f} | {r['moving']['rmse']:.3f} | {r['moving']['relrmse']:.3f} |\n"
text+='\n## Change from disk at the same round count\n\nNegative values improve the product.\n\n| Method | Rounds | Static t RMSE^2 | Static t relRMSE^2 | Moving t RMSE^2 proxy | Moving t relRMSE^2 proxy |\n| --- | ---: | ---: | ---: | ---: | ---: |\n'
for r in rows:
    if r['method']=='Random disk 16 px': continue
    d=r['percentChangeVsDisk']
    text+=f"| {r['method']} | {r['rounds']} | {d['static']['rmse']:+.1f}% | {d['static']['relrmse']:+.1f}% | {d['moving']['rmse']:+.1f}% | {d['moving']['relrmse']:+.1f}% |\n"
text+='''
Disk has the lowest absolute-RMSE time product at both round counts. For the
relative-RMSE time product, PrunedRace has a small one-round advantage; Envelope
has the lowest three-round value. This is a time-error summary, not a measured
equal-time accumulation comparison. MAPE, uncertainties, alternate mean-square
products, exact inputs and source hashes are retained in results.json.

## Inputs

'''
for p in sources: text+=f'- [{p.name}](<{p.as_posix()}>)\n'
(out/'README.md').write_text(text)
(out/'calculate.py').write_bytes(Path(__file__).read_bytes())
print(text)
print('OUTPUT',out)

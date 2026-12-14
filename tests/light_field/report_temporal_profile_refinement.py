"""Summarize an allocated lookup-only trial; never launches a renderer."""
import argparse
import array
import csv
import hashlib
import json
import statistics
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('trial', type=Path)
args = parser.parse_args()
trial = args.trial.resolve()
if not (trial / 'completion.json').is_file():
    raise SystemExit('The trial has no completion marker.')
settings = json.loads((trial / 'settings.json').read_text(encoding='utf-8-sig'))
rows = list(csv.DictReader((trial / 'timing.csv').open(newline='')))
summary = {'scope': settings['purpose'], 'settings': settings, 'workloads': {}}
table = []
for workload in settings['workloads']:
    metrics = {}
    reference = array.array('I')
    reference.frombytes((trial / f'{workload}-exhaustive.ids.u32').read_bytes())
    assert len(reference) == settings['uniqueQueriesPerWorkload']
    assert all(i != 0xffffffff for i in reference)
    for arm in settings['arms']:
        values = [float(r['ms']) for r in rows if r['workload'] == workload and r['arm'] == arm]
        assert len(values) == settings['samplesPerArm'] and all(v > 0 for v in values)
        ids = array.array('I')
        ids.frombytes((trial / f'{workload}-{arm}.ids.u32').read_bytes())
        assert len(ids) == len(reference)
        same = sum(a == b for a, b in zip(ids, reference))
        metrics[arm] = dict(median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values),
                            samples=len(values), agreement_count=same, unique_queries=len(ids), agreement_fraction=same/len(ids))
        if arm == 'refined':
            assert ids == reference, 'The timed refinement differs from exhaustive Profile.'
    summary['workloads'][workload] = metrics
    for arm in settings['arms']:
        m = metrics[arm]
        table.append(f"| {workload} | {arm} | {m['median_ms']:.4f} | {m['agreement_count']:,}/{m['unique_queries']:,} |")

hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in trial.iterdir()
          if p.suffix in ('.u32', '.f32', '.csv') or p.name in ('settings.json','binary-hashes.json','source-hashes.json','validation.xml','profile.log')}
summary['evidence_sha256'] = hashes
(trial / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
report = '\n'.join([
    '# Discrete Profile refinement: isolated GPU lookup', '',
    'This trial measures address selection only. No scene rendering, primary localization, reservoir loads, path shifts, or image-quality evaluation is included.', '',
    'All arms use the same discrete Go cameras, Profile metric, same-channel window, and lower-ID tie break. The refined arm starts with the original 12-candidate seed and adds candidates admitted by conservative quantization bounds. It is capped at 96 scoring calls.', '',
    'Device inventory:', '', '```', (trial/'device.txt').read_text(encoding='utf-8-sig').strip(), '```', '',
    'Default D3D12 device selection was used (GPU 0). Each dispatch executes 1,048,576 lookups by repeating a deterministic 65,536-query fixture. Seed 6449 is shared across arms. Independent queries vary position and view independently; near-center queries perturb real target centers by up to 1.5 horizontal subpixels, 0.5 rows and 2 views.', '',
    'After at least one second of workload warmup, 12 blocks rotate forward/reverse arm order. Each timestamp interval contains two dispatches; 24 measurements per arm exclude compilation, uploads and readback. Reported medians are per dispatch, not per batch. Raw samples remain in timing.csv.', '',
    '| Workload | Arm | Median GPU ms / 1,048,576 queries | Unique donor agreement |',
    '| --- | --- | ---: | ---: |', *table, '',
    'The timed kernels verified refined/exhaustive ID equality over every output, including all repetitions. The saved ID arrays contain one unique fixture block per arm. Source snapshots, source/binary hashes, settings, raw timings, input fixtures, validation XML and a trial-specific completion marker are retained here.', '',
    'This is empirical agreement on the tested fixtures, not an exhaustive proof over all floating-point inputs. Finite-image and phase arithmetic include conservative slack. A 96-score cap and guards on unusually large windows/period ranges retain bounded behavior, potentially returning an approximate result. The SpatialAngular mode is unchanged. These timings do not establish a full-frame speedup or rendering-quality improvement.', ''
])
if (trial / 'runtime-shaders-archive.json').is_file():
    report += ('\nThe frozen runtime shaders are stored in runtime-shaders.zip to reduce exFAT allocation overhead. '
               'The archive was verified against every original shader before removing the duplicate expanded copy. '
               'runtime-shaders-archive.json records original/archive locations, per-file hashes and restoration instructions. '
               'Restore the shader directory before invoking the frozen executable.\n')
(trial / 'REPORT.md').write_text(report, encoding='utf-8')
print(json.dumps(summary['workloads'], indent=2))

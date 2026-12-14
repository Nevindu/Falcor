from pathlib import Path
import json, hashlib, difflib, shutil

root = Path(__file__).resolve().parents[1]
bench = root / 'build/lf-ssat-optimized'
out = root / 'build/lf-ssat-race-bounds/20260928-summary'
out.mkdir(parents=True, exist_ok=True)
variants = [
    ('Previous PrunedRace', '20260928T211402Z'),
    ('Row reuse + rolled bound', '20260928T221826Z'),
    ('Row reuse only', '20260928T222105Z'),
    ('Row reuse + nearest-angular bound', '20260928T222320Z'),
    ('Row reuse + unrolled bound (retained)', '20260928T222552Z'),
]
rows = []
for name, run in variants:
    row = next(r for r in json.loads((bench / run / 'report.json').read_text())
               if r['sampler'] == 'PrunedRace' and r['rounds'] == 1)
    rows.append(dict(name=name, run=str(bench / run), frameMs=row['wallMs'],
        frameSamplesMs=row['wallSamplesMs'],
        selectionMs=next(v for k, v in row['events'].items() if k.endswith('/LF weighted neighbor preselection/gpu_time')),
        finiteNonblank=row['finiteNonblank'], processReaped=row['processReaped']))
final = bench / variants[-1][1]
provenance = json.loads((final / 'provenance.json').read_text())
sources = root / 'Source/Modules/ReSTIRPathTracing'
deployment = root / 'build/windows-ninja-msvc/bin/Release/shaders/ReSTIRPathTracing'
for name in ['LFSSAT.slang', 'LFNeighbors.slang']:
    data = (sources / name).read_bytes()
    assert data == (deployment / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == provenance[name]
    original = (root / 'build/lf-ssat-race-bounds/before' / name).read_text()
    (out / (name + '.patch')).write_text(''.join(difflib.unified_diff(
        original.splitlines(keepends=True), data.decode().splitlines(keepends=True),
        fromfile='before/' + name, tofile='after/' + name)))
shutil.copy2(final / 'provenance.json', out / 'provenance.json')
agreement = json.loads((final / 'baseline-image-agreement.json').read_text())
assert all(r['bitwiseEqual'] and r['settingsMatchBaseline'] for r in agreement)
shutil.copy2(final / 'baseline-image-agreement.json', out / 'baseline-image-agreement.json')
for source, name in [('ssat_bound_unroll_test.log', 'pruned-test.log'),
                     ('ssat_bound_weighted_test.log', 'weighted-sampler-test.log')]:
    log = root / 'tmp' / source
    assert '[  PASSED  ] 1 test.' in log.read_text()
    shutil.copy2(log, out / name)
shutil.copy2(root / 'tmp/build_ssat_bound_unroll.log', out / 'build.log')
result = dict(variants=rows, nativeImageAgreement=agreement, deployedSourceVerified=True,
    frameTimeReductionPercent=100 * (1-rows[-1]['frameMs']/rows[0]['frameMs']),
    selectionTimeReductionPercent=100 * (1-rows[-1]['selectionMs']/rows[0]['selectionMs']),
    limitations=['three timed static frames per variant', 'no separate internal stage timings',
                 'no demonstrated extra speedup from bounds beyond row reuse',
                 'only one native reuse round timed; multiple rounds covered by GPU tests',
                 'no dense-reference regeneration or broad transport/quilt suite'])
(out / 'results.json').write_text(json.dumps(result, indent=2))
lines = ['# PrunedRace: row weights and conservative race rejection', '',
    'Implemented both optimizations. The retained implementation preserves original weighted keys '
    'and selections, but delivers only a small improvement; it does not reach 26 ms.', '',
    'Native 1440x2560 Cornell, D3D12, static camera, one reuse round, six neighbors, repurposing OFF, '
    'temporal OFF, Gaussian LF, Reconnection, Direct schedule, three equal bounce limits, '
    'one fresh path sample per physical subpixel. Three timed frames after six warmups.', '',
    '| Variant | Frame ms | Selection ms |', '| --- | ---: | ---: |']
for r in rows:
    lines.append(f"| {r['name']} | {r['frameMs']:.3f} | {r['selectionMs']:.3f} |")
lines += ['',
    f"Frame time decreases {result['frameTimeReductionPercent']:.1f}%; preselection decreases "
    f"{result['selectionTimeReductionPercent']:.1f}%. Row reuse alone and the retained combination have "
    'essentially equal selection timings. These runs do not establish a separate benefit from early '
    'rejection. Internal enumeration, scoring, and heap costs have not been independently measured.', '',
    '## Implementation', '',
    '- Compute the shared vertical Gaussian sum once for each of the five visited rows.',
    '- Bound each horizontal sum by its contributing term count, retaining the actual angular factors '
    'and the reference multiplication/family-sum order. Thus H >= W.',
    '- Compute the same exponential-race numerator E. When a heap is full, reject only if E/H > K, '
    'where K is its worst retained key. Ties fail open. For multiple rounds, evaluate the full '
    'weight if any round remains eligible. Reuse the angular factors and E for surviving candidates.',
    '- Unroll the seven-family bound and scoring loops. No neighbor distribution, path transport, '
    'or reservoir-estimator change. No new persistent buffers or user options.', '',
    '## Focused checks', '',
    '- LightFieldSSATPruned passes: 8,192 destination/configuration pairs, original ordered neighbor '
    'agreement, exact reused weights, upper-bound checks, ties/zero keys/partially filled heaps, '
    'one/three/eight rounds, one/six/sixteen neighbors, both view directions, native/panel-edge/tiny '
    'layouts, spatial sigmas 0.01/0.25/1/3/32, and positive/negative/zero/miss shear.',
    '- LightFieldWeightedNeighborSampling passes (the shared heap insertion was factored to reuse '
    'precomputed keys): duplicates, empty support, zero/invalid weights, order independence and '
    'weighted sampling probabilities.',
    '- The native HDR capture is bitwise identical to the saved original Race capture: zero changed '
    'RGB components, maximum absolute difference zero. Settings match the baseline exactly.',
    '- Final source/deployment/provenance hashes match. Renderer/test child processes completed. '
    'No new 4,096-spp reference, eight-seed error campaign, quilt tests or broad transport suite.', '',
    'The rejected versions remain as source snapshots under ../angular-array, ../row-only, '
    'and ../nearest-bound. Final shader diffs, test/build logs, image agreement and provenance '
    'are saved beside this report.', '', f'Final raw benchmark: `{final}`', '',
]
(out / 'README.md').write_text('\n'.join(lines))
print(out)
print(json.dumps(rows, indent=2))

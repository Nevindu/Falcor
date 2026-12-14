"""Archive the focused Envelope optimization measurements, including rejected variants."""
from pathlib import Path
import difflib
import hashlib
import json
import shutil

root = Path(__file__).resolve().parents[1]
bench = root / 'build/lf-ssat-optimized'
out = root / 'build/lf-envelope-hierarchy/20260928-summary'
out.mkdir(parents=True, exist_ok=True)
baseline_dir = bench / '20260928T212246Z'
final_dir = bench / '20260928T220422Z'
before = json.loads((baseline_dir / 'report.json').read_text())
after = json.loads((final_dir / 'report.json').read_text())
assert len(after) == 2
names = {
    'selectionMs': 'LF weighted neighbor preselection/gpu_time',
    'shiftsMs': 'LF path shifts/gpu_time',
    'gatherMs': 'LF reservoir gather/gpu_time',
    'freshTraceMs': 'tracePass/gpu_time',
}
def compact(row):
    result = {k: row[k] for k in ['sampler', 'rounds', 'wallMs', 'wallSamplesMs']}
    for key, suffix in names.items():
        result[key] = next(v for k, v in row['events'].items() if k.endswith('/' + suffix))
    result['envelopeCounters'] = {k: v for k, v in row['statistics'].items() if k.startswith('ssatEnvelope')}
    return result

comparisons = []
for row in after:
    n = row['rounds']
    old = next(r for r in before if r['rounds'] == n)
    original_settings = json.loads((baseline_dir / f'Envelope-{n}round/settings.json').read_text())
    final_settings = json.loads((final_dir / f'Envelope-{n}round/settings.json').read_text())
    assert original_settings == final_settings, 'Benchmark settings changed'
    assert row['finiteNonblank'] and row['processReaped']
    assert row['statistics']['ssatEnvelopeBoundViolations'] == 0
    comparisons.append(dict(rounds=n, before=compact(old), after=compact(row),
        frameTimeReductionPercent=100*(1-row['wallMs']/old['wallMs']),
        settingsIdentical=True))

variant_specs = [
    ('three-level hierarchy, cached W/H', '20260928T215007Z', 'rejected'),
    ('family/component hierarchy, cached W/H', '20260928T215408Z', 'rejected'),
    ('family/component hierarchy, separate full W/H', '20260928T215601Z', 'retained architecture'),
    ('cached W/H, family loop unrolled', '20260928T215948Z', 'rejected'),
    ('cached W/H, staged lookup and kernel evaluation', '20260928T220117Z', 'rejected'),
]
variants = []
for label, run, decision in variant_specs:
    rows = json.loads((bench / run / 'report.json').read_text())
    variants.append(dict(label=label, run=str(bench / run), decision=decision, results=[compact(r) for r in rows]))

provenance = json.loads((final_dir / 'provenance.json').read_text())
sources = root / 'Source/Modules/ReSTIRPathTracing'
deploy = root / 'build/windows-ninja-msvc/bin/Release/shaders/ReSTIRPathTracing'
for name in ['LFSSAT.slang', 'LFSSATEnvelope.slang', 'LFNeighbors.slang']:
    data = (sources / name).read_bytes()
    assert data == (deploy / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == provenance[name]
    original = (root / 'build/lf-envelope-hierarchy/before' / name).read_text()
    (out / (name + '.patch')).write_text(''.join(difflib.unified_diff(
        original.splitlines(keepends=True), data.decode().splitlines(keepends=True),
        fromfile='before/' + name, tofile='after/' + name)))

test_log = root / 'tmp/ssat_envelope_hierarchy_final_test.log'
assert '[  PASSED  ] 1 test.' in test_log.read_text()
shutil.copy2(test_log, out / 'focused-test.log')
shutil.copy2(root / 'tmp/build_ssat_envelope_hierarchy_final.log', out / 'build.log')
shutil.copy2(final_dir / 'provenance.json', out / 'provenance.json')
summary = dict(beforeRun=str(baseline_dir), finalRun=str(final_dir), comparisons=comparisons,
    experiments=variants, declaredStateBytes=dict(before=2524, after=1716),
    measuredRegisterSpills=None,
    test='LightFieldSSATEnvelope (D3D12), passed',
    sourceMatchesDeployment=True, settingsIdentical=True,
    retained=['family/component mass hierarchy', 'packed interval and live/initial masks',
              'reuse setup angular values', 'avoid redundant first reset',
              'constant-size live-mask tail sampling', 'rebuild affected mass sums without subtraction'],
    rejected=['combined cached-main-weight W/H acceptance (all tested variants slower)'],
    limits=['three timed static frames per configuration', 'one native diagnostic capture per round count',
            'no new dense PT reference or eight-seed error campaign', 'hardware register/spill counters unavailable'])
(out / 'results.json').write_text(json.dumps(summary, indent=2))
lines = [
    '# Envelope hierarchy and storage optimization', '',
    'Native 1440x2560 Looking Glass Go interlaced Cornell box, D3D12, static camera, '
    'repurposing OFF, temporal OFF, Gaussian LF filter, Reconnection, Direct scheduling, '
    'three equal bounce limits, six selected neighbors per reuse round, one fresh sample per subpixel. '
    'The stored before/after benchmark settings match exactly. Timings are means of three frames '
    'after six warmups; diagnostic counters are disabled during timing.', '',
    '| Rounds | Frame before (ms) | Frame after (ms) | Reduction | Selection before (ms) | Selection after (ms) |',
    '| --- | ---: | ---: | ---: | ---: | ---: |',
]
for c in comparisons:
    b, a = c['before'], c['after']
    lines.append(f"| {c['rounds']} | {b['wallMs']:.3f} | {a['wallMs']:.3f} | {c['frameTimeReductionPercent']:.1f}% | {b['selectionMs']:.3f} | {a['selectionMs']:.3f} |")
lines += ['', 'Implemented:', '',
    '- Sample a family (seven masses), then a component (ten masses); the original code reduced '
    '70 masses and then searched up to 70 again for each proposal.',
    '- Pack each component into 20 bytes with interval length, atom offsets, and initial/live masks. '
    'Including mass caches and metadata, declared sampler state falls from 2,524 to 1,716 bytes (32.0%). '
    'This is source-level state size, not a hardware register or spill measurement.',
    '- Reuse angular weights during main-atom initialization; skip the redundant initial reset. '
    'Tail selection uses a four-bit availability mask without searching the selected-ID array.',
    '- Rebuild only affected component/family totals from surviving masses; do not subtract dominant '
    'weights from small residual totals. Keep complete W/H acceptance and the independent residual-race fallback.',
    '', 'Combined cached-main-weight W/H acceptance was implemented and passed bitwise weight checks, '
    'but regressed frame time. Unrolling and separating lookup/kernel loops did not help. '
    'That path was removed; setup angular-weight reuse remains. Its low-level compiler/hardware cause '
    'has not been measured.', '',
    '| Internal experiment | Rounds | Frame (ms) | Decision |',
    '| --- | ---: | ---: | --- |',
]
for v in variants:
    for r in v['results']:
        lines.append(f"| {v['label']} | {r['rounds']} | {r['wallMs']:.3f} | {v['decision']} |")
lines += ['', 'Focused validation:', '',
    '- Release PathTracer/FalcorTest build succeeded. `LightFieldSSATEnvelope` passes on D3D12: '
    'full-neighborhood support bounds, bitwise stored main weights, explicit mass sums after overlapping '
    'deletions, packed reset restoration, three-round versus fresh-initialization draws, distinct positive '
    'choices, undersubscribed support, and first/ordered-pair probabilities from 16,384 trials each with '
    'normal and forced fallback.',
    '- Both native runs have finite, nonblank raw HDR; zero measured bound violations; matching '
    'source/deployed shader hashes; and reaped child processes. Native counters are recorded in results.json.',
    '- The intended ideal conditional weighted-without-replacement law is preserved. Hierarchical '
    'FP32 mass summation can change seeded choices. The renderer/transport estimator was not changed. '
    'These sampling gates are not a new full image-quality or transport proof.',
    '- No quilt suite, dense PT regeneration, or eight-seed error campaign was run.', '',
    f'Before measurements: `{baseline_dir}`', '', f'Final measurements and captures: `{final_dir}`', '',
    'Source diffs, final provenance, build output, and the focused test log are included beside this report.', '',
]
(out / 'README.md').write_text('\n'.join(lines))
print(out)
print(json.dumps(comparisons, indent=2))

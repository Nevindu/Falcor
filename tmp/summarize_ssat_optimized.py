from pathlib import Path
import hashlib
import json
import shutil

root = Path(__file__).resolve().parents[1]
base = root / 'build/lf-ssat-optimized'
out = base / '20260928-summary'
out.mkdir(exist_ok=True)
race = json.loads((base/'20260928T211402Z/report.json').read_text())
envelope = json.loads((base/'20260928T212246Z/report.json').read_text())
old = json.loads((base/'20260928T211758Z/report.json').read_text())
rows = race + envelope
def selection(row):
    return next(v for k,v in row['events'].items() if 'weighted neighbor preselection/gpu_time' in k)
for row in rows:
    row['selectionMs'] = selection(row)
    if row['sampler'] == 'Envelope':
        s = row['statistics']; n = s['targets'] * row['rounds']
        row['attemptsPerTargetRound'] = s['ssatEnvelopeAttempts'] / n
        row['fallbackPercent'] = 100 * s['ssatEnvelopeFallbacks'] / n
summary = dict(protocol='D3D12, RTX PRO 6000 Blackwell, Cornell, 1440x2560, 1 fresh spp per subpixel, repurposing OFF, temporal OFF, Gaussian LF, 6 neighbors, Direct, Reconnection, 3 bounces; 6 warmups/3 static timed frames; counters off for timing.',
    rows=rows, priorUnrolledEnvelope=old,
    referenceRun=str(base/'20260928T211402Z'), envelopeRun=str(base/'20260928T212246Z'),
    hardwareRegisterSpillCounters='Unavailable; no Nsight Graphics installation. No spill count inferred from runtime.',
    declaredEnvelopeStateBytesPerInvocation=70*36,
    validation=['LightFieldSSATPruned (D3D12)', 'LightFieldSSATEnvelope (D3D12)',
        'LightFieldSSATQueries (D3D12)', 'LightFieldReuseEstimator (D3D12)', 'LightFieldOptions (CPU)'],
    unchangedPrunedHDRRounds=[r['rounds'] for r in race if r['bitwiseEqualToRace']],
    precision='FP32 selection and transport; existing interlaced calibration precision unchanged.',
    defaults='ssatSampler=Race remains the general default. PrunedRace is recommended for supported Go settings. Envelope is experimental; family-balanced policy deferred.')
(out/'results.json').write_text(json.dumps(summary, indent=2))
logs = ['ssat_pruned_final_test.log', 'ssat_optimized_tests.log', 'ssat_options_test.log', 'build_ssat_optimized.log']
for name in logs:
    shutil.copyfile(root/'tmp'/name, out/name)
hashes = {}
for folder in ['Source/Modules/ReSTIRPathTracing', 'Source/Tools/FalcorTest/Tests/Rendering']:
    for path in (root/folder).glob('*'):
        if path.is_file() and path.suffix in ('.slang', '.cpp', '.h'):
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
for source in (root/'Source/Modules/ReSTIRPathTracing').glob('*.slang'):
    deployed = root/'build/windows-ninja-msvc/bin/Release/shaders/ReSTIRPathTracing'/source.name
    assert source.read_bytes() == deployed.read_bytes(), source
for name in ['Mogwai.exe', 'FalcorTest.exe', 'plugins/PathTracer.dll']:
    path = root/'build/windows-ninja-msvc/bin/Release'/name
    hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
(out/'final-source-hashes.json').write_text(json.dumps(hashes, indent=2))
table = '\n'.join(f"| {r['sampler']} | {r['rounds']} | {r['wallMs']:.2f} | {r['selectionMs']:.2f} |" for r in rows)
text = f'''# Go EPI stencil sampler implementation and focused results

PrunedRace preserves the original weighted race and makes native Cornell faster.
Envelope is implemented and passes the focused sampler gates, but is slower and
remains experimental. The family-balanced policy is deferred.

Use `lightFieldOptions.jointPoolBuilder="SSAT"`,
`jointNeighborSelection="Weighted"`, `repurposing=False`, and
`ssatSampler="PrunedRace"` (or experimental `"Envelope"`). The default `"Race"`
retains support for arbitrary existing SSAT settings. Optimized modes require
the Go calibration, dimensions up to 1440x2560, gather radius 1, sigmaU 0.5;
both view orders and configurable spatial sigma are supported.

{summary['protocol']}

| Sampler | Rounds | Frame wall ms | Preselection GPU ms |
|---|---:|---:|---:|
{table}

The native pruned raw HDR is bitwise equal to Race for seed 100000 in both
one- and three-round renders. No new dense PT reference or quality campaign was
needed for that equivalence check. Whole-frame improvements are 31.85% and 36.39%.
These are short matched static timing probes, not long-run performance guarantees.

Envelope selection averages {envelope[0]['attemptsPerTargetRound']:.6f} attempts per target-round.
Fallbacks: 102/11,059,200 (one round), 306/33,177,600 (three), approximately
{envelope[0]['fallbackPercent']:.6f}%. Zero observed bound violations in both native captures.
The very few incomplete supports keep their available labels and invalid slots;
selection never inspects source reservoir contents or retries failed path shifts.
Fallbacks are far too rare to explain this prototype's overhead. Setup, mixture
CDF scans, and the 2,520-byte declared per-invocation component state remain costs.
Actual hardware register/spill counts are unavailable, so spills are a hypothesis,
not a measured attribution. Keeping the round loop rolled reduced three-round
wall time from 384.68 to 291.90 ms. This does not establish a spill mechanism.

The envelope uses actual angular values at every retained integer, exact family
weights for its two main atoms and `9*max(wa)` for the other discrete sites.
This avoids the response's unproven exp-error multiplier. All positive tails
in the supported FP32 kernel remain represented. Samples use complete W/marginal
H rejection, removal from every overlapping component, and independent conditional
race completion. Finite RNG/CDF arithmetic differs from the original finite-key
race; seeded identity is claimed only for PrunedRace.

Passed focused tests:

- D3D12 Pruned: 4,096 destinations, exact ordered IDs, positive support;
  native inverse and exp-zero oracle over all 11,059,200 addresses, both reversals.
  Maximum measured inverse error 0.0009765625 subpixels versus 0.03125 outward pad.
- D3D12 Envelope: complete-neighborhood majorants, discrete masses after overlapping
  deletions, distinct valid labels, undersubscribed support, and first/ordered-pair
  distribution checks (16,384 independent trials each for cap 64 and forced cap 2).
- Existing D3D12 SSAT query and reuse-estimator tests; CPU option validation.
- Native raw HDR finite/nonblank; deployment/source hashes checked; processes reaped.

Transport, estimator merge weights, and calibration precision are unchanged.
The existing FP32 recursive-glass limitation is not addressed by this selector work.
Optimized numerical behavior was checked on D3D12; other backends remain unvalidated.

Machine-readable results, source hashes, and test logs are alongside this file.
Per-run inputs, raw captures, timing events and original manifests remain in
`../20260928T211402Z/`, `../20260928T211758Z/`, and `../20260928T212246Z/`.
'''
(out/'README.md').write_text(text, encoding='utf-8')
print(out)

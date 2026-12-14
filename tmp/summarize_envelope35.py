"""Package the focused 35-slot Envelope experiment; no rendering or benchmarks."""
from pathlib import Path
import difflib
import hashlib
import json
import shutil
import statistics

root = Path(__file__).resolve().parents[1]
out = root / 'build/lf-envelope-35/20260928-summary'
out.mkdir(parents=True, exist_ok=True)
runs = {
    '70-slot deletion': '20260928T220422Z',
    '35-slot deletion': '20260928T224430Z',
    '35-slot fixed': '20260928T224539Z',
}
selection = '/onFrameRender/RenderGraphExe::execute()/PathTracer/LF reservoir pipeline/LF spatial angular reuse/LF weighted neighbor preselection/gpu_time'
rows = []
for name, stamp in runs.items():
    directory = root / 'build/lf-ssat-optimized' / stamp
    report = next(r for r in json.loads((directory/'report.json').read_text()) if r['sampler'] == 'Envelope' and r['rounds'] == 1)
    stats = report['statistics']
    row = dict(variant=name, source=str(directory), frameMs=report['wallMs'],
        frameSamplesMs=report['wallSamplesMs'], selectionMs=report['events'][selection],
        attempts=stats['ssatEnvelopeAttempts'], attemptsPerTarget=stats['ssatEnvelopeAttempts']/stats['targets'],
        fallbackTargets=stats['ssatEnvelopeFallbacks'], fallbackTargetPercent=100*stats['ssatEnvelopeFallbacks']/stats['targets'],
        boundViolations=stats['ssatEnvelopeBoundViolations'], selected=stats['ssatEnvelopeSelected'],
        finiteNonblank=report['finiteNonblank'], processReaped=report['processReaped'])
    phase = directory / 'Envelope-1round/envelope-phases.json'
    if phase.exists():
        raw = json.loads(phase.read_text())
        row['phaseDiagnostic'] = dict(raw=raw, setupWithStoreMs=statistics.mean(raw[f'setupMs{i}'] for i in range(3)),
            samplingWithLoadMs=statistics.mean(raw[f'sampleMs{i}'] for i in range(3)),
            combinedMs=statistics.mean(raw[f'combinedMs{i}'] for i in range(3)),
            additiveProductionBreakdown=False)
    assert row['boundViolations'] == 0 and row['finiteNonblank'] and row['processReaped']
    rows.append(row)
agreement = json.loads((root / 'build/lf-ssat-optimized/20260928T224430Z/Envelope-1round/70-slot-image-agreement.json').read_text())
assert agreement['bitwiseEqual']
results = dict(workload='1440x2560 native Go interlaced Cornell, static, D3D12, one round, six neighbors, repurposing and temporal OFF',
    gpu='NVIDIA RTX PRO 6000 Blackwell Workstation Edition', rows=rows,
    imageAgreement=agreement,
    frameReductionPercent=100*(1-rows[1]['frameMs']/rows[0]['frameMs']),
    selectionReductionPercent=100*(1-rows[1]['selectionMs']/rows[0]['selectionMs']),
    fixedFrameIncreasePercent=100*(rows[2]['frameMs']/rows[1]['frameMs']-1))
(out/'results.json').write_text(json.dumps(results, indent=2)+'\n')
shutil.copy2(root/'tmp/envelope35_tests.log', out/'gpu-tests.log')
sources = [
    'Source/Modules/ReSTIRPathTracing/LFSSATEnvelope.slang',
    'Source/Modules/ReSTIRPathTracing/LFNeighbors.slang',
    'Source/Modules/ReSTIRPathTracing/LFEnvelopeProfile.cs.slang',
    'Source/Modules/ReSTIRPathTracing/LightField.h',
    'Source/Modules/ReSTIRPathTracing/LightField.cpp',
    'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracing.h',
    'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp',
    'Source/Modules/ReSTIRPathTracing/CMakeLists.txt',
    'Source/RenderPasses/PathTracer/PathTracer.cpp',
    'Source/Tools/FalcorTest/Tests/Rendering/LFSSATOptimizedTests.cs.slang',
    'Source/Tools/FalcorTest/Tests/Rendering/LightFieldTests.cpp',
    'tests/light_field/run_ssat_optimized.py',
    'tests/light_field/render_selection_quality.py',
    'docs/light_field/SSAT_QUERY_NEIGHBORS.md',
]
provenance = {}
for rel in sources:
    src = root/rel
    provenance[rel] = hashlib.sha256(src.read_bytes()).hexdigest()
    dest = out/'current-source'/rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    previous = root/'build/lf-envelope-35/before'/src.name
    if previous.exists():
        (out/(src.name+'.diff')).write_text(''.join(difflib.unified_diff(
            previous.read_text().splitlines(keepends=True), src.read_text().splitlines(keepends=True),
            fromfile='before/'+rel, tofile='after/'+rel)))
deploy = root/'build/windows-ninja-msvc/bin/Release'
for rel in ['Mogwai.exe', 'plugins/PathTracer.dll', 'FalcorTest.exe']:
    provenance['deployed/'+rel] = hashlib.sha256((deploy/rel).read_bytes()).hexdigest()
for run in ['20260928T224430Z', '20260928T224539Z']:
    hashes = json.loads((root/'build/lf-ssat-optimized'/run/'provenance.json').read_text())
    for name, expected in hashes.items():
        if name.endswith('.slang'):
            source = root/'Source/Modules/ReSTIRPathTracing'/name
            deployed = deploy/'shaders/ReSTIRPathTracing'/name
            assert source.read_bytes() == deployed.read_bytes()
            assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
        else:
            deployed = deploy/('plugins/'+name if name.endswith('.dll') else name)
            assert hashlib.sha256(deployed.read_bytes()).hexdigest() == expected
(out/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')

readme = f'''# Envelope: 35-slot layout and fixed-proposal experiment

The 35-slot layout is retained. Fixed-envelope proposals are available as an
experimental option and remain disabled by default: they are slower here.

## Matched native result

RTX PRO 6000 Blackwell Workstation Edition, D3D12, 1440x2560 Go interlaced Cornell.
Repurposing OFF, temporal OFF, one reuse round, six neighbors, Direct scheduling,
Reconnection, Gaussian LF filter, 1 fresh path per target, equal three-bounce
limits. Static camera; three timed frames after six warmups. Diagnostic counters
are disabled during headline timings. This is a short focused comparison, not a
new multi-seed quality or broad regression campaign.

| Variant | Frame ms | Selection GPU ms | Attempts/target | Fallback targets |
| --- | ---: | ---: | ---: | ---: |
'''
for r in rows:
    readme += f"| {r['variant']} | {r['frameMs']:.2f} | {r['selectionMs']:.2f} | {r['attemptsPerTarget']:.3f} | {r['fallbackTargets']:,} |\n"
readme += f'''
The layout reduces frame time by {results['frameReductionPercent']:.1f}% and
selection by {results['selectionReductionPercent']:.1f}%. Its raw HDR capture is
bitwise identical to the 70-slot baseline: zero changed RGB components.

Fixed sampling raises frame time by {results['fixedFrameIncreasePercent']:.1f}%
relative to 35-slot deletion. It keeps proposing from the original distribution
and rejects committed IDs. Increased proposal work and fallback searches
outweigh avoiding mass updates. Fallback affects {rows[2]['fallbackTargetPercent']:.3f}%
of targets versus {rows[1]['fallbackTargetPercent']:.6f}% with deletion. Counters
do not separately count duplicates, so extra attempts are not all attributed
to duplicates. The two variants retain the same ideal sequential weighted law;
seeded choices need not agree.

## Separate setup/sampling diagnostic

Mean GPU milliseconds across three full-panel sweeps, each using bounded
65,536-target batches:

| Diagnostic | Deletion ms | Fixed ms |
| --- | ---: | ---: |
'''
for label, key in [('Setup + state write', 'setupWithStoreMs'), ('Sampling + state read','samplingWithLoadMs'), ('Combined diagnostic','combinedMs')]:
    readme += f"| {label} | {rows[1]['phaseDiagnostic'][key]:.2f} | {rows[2]['phaseDiagnostic'][key]:.2f} |\n"
readme += '''
**These are not additive production timings.** Splitting forces a 1,036-byte
state per target through a global buffer (about 11.46 GB written plus 11.46 GB
read per sweep), changes shader compilation/liveness and prevents cross-phase
optimization. The combined diagnostic also changes batching and writes per-target
statistics, explaining why it is not interchangeable with headline selection
time; the exact compiler/hardware cause of its fixed-variant overhead is unmeasured.
The setup/sampling shares inside the production kernel therefore remain unresolved.
The comparison locates the fixed variant's additional work after setup, but
does not establish a numerical production setup fraction or measured spill count.

Profiler scratch is bounded at 70,516,752 bytes (67.25 MiB). Normal rendering
does not allocate or dispatch this diagnostic. Every selected ID from both
split and combined routes matched the actual renderer; zero bound violations.
CPU waits/readbacks and ID-validation dispatches are outside GPU timestamps.

## Implementation and focused correctness

- One interval per family/row gives 35 component slots instead of 70. At radius
  one, the five-pixel row union spans 14 subpixel-address units. The gap between
  adjacent angular intervals, including both 1/32-address pads, is
  `L*(1-12/66)-2/32 = 15.0321359`, with ample margin for native FP32 coordinate
  rounding. The shader checks for two intersecting intervals and invokes the
  complete residual race rather than dropping one if the layout is unexpected.
- Component state shrinks from 1,716 to 880 declared bytes; mixture scans shrink
  from 7+10 to 7+5. This is declared state, not a hardware spill measurement.
- `lightFieldOptions.ssatEnvelopeFixedProposal=true` skips accepted-label
  deletion and mass updates; duplicate rejection occurs before W/H evaluation.
  The 64-attempt cap retains its independent residual weighted-race completion.
  Default false; invalid use with another sampler is rejected.
- Both `LightFieldSSATEnvelope` and `LightFieldSSATEnvelopeFixed` passed D3D12.
  These cover full-neighborhood bounds, discrete mass updates/reset, positive
  distinct choices, three chained draws and weighted first/ordered-pair
  probabilities for normal and forced-fallback paths. The native layout check
  covers all 11,059,200 addresses in each view direction, distributing eight
  shears across addresses. These are selector tests, not a transport re-proof.
- Native outputs finite/nonblank, all bound counters zero, source/deployed
  hashes matched and Mogwai child processes completed. No dense PT reference,
  three-round timing, quilt suite or full transport suite was rerun.

## Reproduction and evidence

`tests/light_field/run_ssat_optimized.py` accepts:
`SSAT_BENCH_SAMPLERS=Envelope`, `SSAT_BENCH_ROUNDS=1`,
`SSAT_ENVELOPE_FIXED=0` or `1`, `SSAT_ENVELOPE_PHASE_PROFILE=1`.

Explicit phase API after a completed single-round Envelope frame:
`renderer.profileLightFieldEnvelope()`. Returned phase timings include three
repeats, scratch size, state stride, ID mismatch and bound violation counters.

Source run directories relative to Falcor:

- Baseline: `build/lf-ssat-optimized/20260928T220422Z`
- 35-slot deletion: `build/lf-ssat-optimized/20260928T224430Z`
- 35-slot fixed: `build/lf-ssat-optimized/20260928T224539Z`

Each run contains settings, shader/binary provenance, captures, timing samples
and counters. New runs include `Envelope-1round/envelope-phases.json`.
`results.json` consolidates the numbers and image agreement. `gpu-tests.log`
records both focused GPU gates. `current-source/` snapshots the implementation;
diffs are included for files that had pre-experiment snapshots.
'''
(out/'README.md').write_text(readme)
print(json.dumps(dict(output=str(out), frameReductionPercent=results['frameReductionPercent'],
    selectionReductionPercent=results['selectionReductionPercent'], fixedFrameIncreasePercent=results['fixedFrameIncreasePercent']), indent=2))

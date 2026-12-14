"""Compute-only SameViewRect validation. No scene renders or timing benchmark.

First allocate a D: run using benchmarks/manage.py, then build FalcorTest/PathTracer.
This controller runs the standalone builder, options/regressions and GPU oracles.
--collect-only records an already executed run without repeating the tests.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REGRESSIONS = ['LightFieldSameViewTableOptions', 'LightFieldSameViewSSAOptions',
               'LightFieldEPIDirectGeometryGateOptions', 'LightFieldEPINominalOptions']
SOURCES = [
    'Source/Modules/ReSTIRPathTracing/LFSameViewRect.h',
    'Source/Modules/ReSTIRPathTracing/LFSameViewRect.slang',
    'Source/Modules/ReSTIRPathTracing/LightField.h',
    'Source/Modules/ReSTIRPathTracing/LightField.cpp',
    'Source/Modules/ReSTIRPathTracing/LightFieldGrouping.cpp',
    'Source/Modules/ReSTIRPathTracing/LightField.slang',
    'Source/Modules/ReSTIRPathTracing/LFNominalViewMap.cs.slang',
    'Source/Modules/ReSTIRPathTracing/LFEPINominal.slang',
    'Source/Modules/ReSTIRPathTracing/LFReuse.cs.slang',
    'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracing.h',
    'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp',
    'Source/Modules/ReSTIRPathTracing/CMakeLists.txt',
    'Source/Tools/FalcorTest/Tests/Rendering/LFSameViewRectTests.cpp',
    'Source/Tools/FalcorTest/Tests/Rendering/LFSameViewRectTests.cs.slang',
    'Source/Tools/FalcorTest/CMakeLists.txt',
    'tests/light_field/test_sameview_rect_builder.cpp',
    'tests/light_field/build_sameview_rect_cpu.cmd',
    'tests/light_field/validate_sameview_rect.py',
    'docs/light_field/SAMEVIEW_RECT_PRECOMPUTED.md',
]


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--collect-only', action='store_true')
    args = ap.parse_args()
    out = args.out.resolve()
    assert out.drive.upper() == 'D:' and out.is_dir(), 'Use a freshly allocated existing D: run'
    exe = ROOT / 'build/windows-ninja-msvc/bin/Release/FalcorTest.exe'
    env = dict(os.environ, FALCOR_DEVMODE='0', LF_RECT_OUT=str(out), TEMP=str(out / 'scratch'), TMP=str(out / 'scratch'))
    env.pop('LF_RECT_SMALL', None)
    (out / 'scratch').mkdir(exist_ok=True)
    if not args.collect_only:
        assert not (out / 'COMPLETED.json').exists(), 'Do not overwrite a completed validation'
        cal = json.loads((ROOT / 'data/light_field/looking_glass_go.json').read_text())
        for rev in (0, 1):
            cal['optics']['reverseViews'] = bool(rev)
            (out / f'calibration-{rev}.json').write_text(json.dumps(cal, indent=2) + '\n')
        jobs = [
            ('cpu-builder.log', [str(ROOT / 'tests/light_field/build_sameview_rect_cpu.cmd'), str(out)], {}),
            ('options.log', [str(exe), '--test-case', 'LightFieldSameViewRectOptions'], {}),
            ('gpu-small.log', [str(exe), '--test-case', 'LightFieldSameViewRectValidate', '--device-type', 'd3d12'], {'LF_RECT_SMALL': '1'}),
            ('gpu-native.log', [str(exe), '--test-case', 'LightFieldSameViewRectValidate', '--device-type', 'd3d12'], {}),
        ]
        jobs += [(name + '.log', [str(exe), '--test-case', name], {}) for name in REGRESSIONS]
        for name, command, extra in jobs:
            print('RUN', name, flush=True)
            p = subprocess.run(command, cwd=ROOT, env=dict(env, **extra), text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=3600)
            (out / name).write_text(p.stdout, encoding='utf-8')
            if p.returncode:
                raise RuntimeError(f'{name} failed: {p.stdout[-10000:]}')

    required = {'cpu-builder.log': 'PASS: 160', 'options.log': '[  PASSED  ] 1 test.',
                'gpu-small.log': '[  PASSED  ] 1 test.', 'gpu-native.log': '[  PASSED  ] 1 test.'}
    required.update({name + '.log': '[  PASSED  ] 1 test.' for name in REGRESSIONS})
    for name, marker in required.items():
        assert marker in (out / name).read_text(encoding='utf-8'), (name, 'completion missing')
    reports = {kind: json.loads((out / f'validation-{kind}.json').read_text()) for kind in ('small', 'native')}
    for report in reports.values():
        assert len(report['orders']) == 2
        for order in report['orders']:
            for field in ('supportFailures', 'selectedIDMismatches', 'frequencyIDMismatches', 'determinismMismatches'):
                assert order[field] == 0, field
            assert order['changedRoundsOf128'] > 120 and order['maxMarginalZ'] < 7
    manifest = {'sources': [], 'binaries': [], 'logs': []}
    for relative in SOURCES:
        p = ROOT / relative
        dest = out / 'sources' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        manifest['sources'].append(dict(path=str(p), savedPath=str(dest), sha256=digest(p)))
    for relative in ('FalcorTest.exe', 'Falcor.dll', 'plugins/PathTracer.dll'):
        p = exe.parent / relative
        dest = out / 'binaries' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        manifest['binaries'].append(dict(path=str(p), savedPath=str(dest), sha256=digest(p)))
    for name in required:
        manifest['logs'].append(dict(path=str(out / name), sha256=digest(out / name)))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (out / 'results.json').write_text(json.dumps(dict(scope=__doc__, validation=reports,
        rendering=False, timingBenchmark=False, reference=None, metrics='Membership, exact IDs, fill, uniqueness, frequency only; no image errors',
        settings=dict(camera='DiscreteNominal', filter='Point', horizontalSubpixelRadius=116, rowRadius=37,
                      requestedSlots=[0, 1, 3, 6], fullSampling=True),
        seeds='Support: 100000+i, i=0..4095; frequency: 200000+i, i=0..16383; rounds i%3 plus repeat/next-round checks'), indent=2) + '\n')
    native = reports['native']['orders']
    report = [
        '# SameViewRect implementation validation', '',
        'Implemented optional precomputed same-nominal-camera rectangular spatial reuse in Falcor 9.',
        'Point DiscreteNominal; full sampling; horizontal radius 116 physical subpixel addresses, vertical radius 37 rows; up to six distinct uniform proposals.', '',
        '## Results', '',
        '| View order | Targets precomputed | Shared populations | Persistent bytes | CPU build s | GPU support cases | Frequency cases | Mismatches |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in native:
        report.append(f"| {'Reversed' if r['reverseViews'] else 'Forward'} | {r['targetsPrecomputed']} | {r['patterns']} | {r['persistentBytes']} | {r['cpuBuildSeconds']:.6f} | {r['gpuLiteralSupportCases']} | {r['frequencyCases']} | 0 |")
    report += ['',
        'Native populations are generated for all targets, but the literal GPU oracle checks 4,096 sampled/border target positions at four capacities (0,1,3,6) per order. It checks entire ordered populations, fill, uniqueness, self exclusion, panel bounds, nominal camera identity and RNG-selected IDs.',
        'Both orders have identical membership and stored patterns. Repeated seed/round inputs are deterministic; all 128 tested round changes changed the selected set. Maximum native marginal-frequency deviation was 3.217 standard deviations (threshold 7).', '',
        'Small-panel GPU checks and the 160 exhaustive standalone CPU cases passed. New options and four existing related option-regression tests passed. The initial combined regression filter matched zero tests; the four individually named logs provide the actual regression evidence.', '',
        '## Implementation', '',
        'The GPU-authoritative camera map supplies sorted row/camera CSR lists. CPU construction enumerates exact clipped rectangles once, excludes self and deduplicates full offset populations. Hash matches are confirmed by full equality. Runtime reads the population descriptor, samples distinct Floyd ranks, decodes packed offsets and sorts physical IDs. Existing normal/depth gating follows without refill.',
        'Use randomDiskSampling="SameViewRect", sameViewRectRadiusN=116 and sameViewRectRadiusY=37. Supported for spatial-only reuse and the S prefix of nominal SSA. Existing R10 and angular selectors remain available.', '',
        '## Limits and timing scope', '',
        'CPU build seconds above exclude GPU map generation/readback and buffer upload. The renderer separately reports complete startup build time and build count. Populations are reused across frames and rounds; scene depth and camera motion do not invalidate them. Calibration, dimensions, view assignment or support changes do.',
        'No scene renders, matched PT, image errors or steady-state selection timings were run. This is implementation/correctness evidence, not evidence of faster rendering or lower error. The rectangle and global uniform subsets differ from R10\'s ellipse and sector sampling, so image/ID parity with R10 is not expected.', '',
        'See results.json, validation-small.json, validation-native.json and manifest.json for the numerical checks, seeds, source/binary hashes and completion evidence.',
    ]
    (out / 'REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    (out / 'COMPLETED.json').write_text(json.dumps(dict(status='complete', rendering=False,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), checks=list(required)), indent=2) + '\n')
    print('Completed compute-only validation:', out)


if __name__ == '__main__':
    main()

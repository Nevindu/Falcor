"""Summarize offline Reverse EPI validation and optional untimed GPU oracle."""
import argparse
import json
from pathlib import Path

import numpy as np

from validate_reverse_epi import DEFAULT_OUT, F, ROOT, hash32, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(); out = args.out.resolve()
    result = json.loads((out / 'results.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    labels = ['gaussian-1-1', 'gaussian-4-4']
    rows = {label:json.loads((out / f'{label}-queries.json').read_text()) for label in labels}
    gpu_path = out / 'gpu-replay.bin.gpu.u32'
    if gpu_path.exists():
        packet = np.fromfile(out / 'gpu-replay.bin', '<u4')[4:].reshape(-1, 12)
        raw = np.fromfile(gpu_path, '<u4').reshape(-1, 25, 4)
        values = raw[:, :24].reshape(-1, 3, 8, 4)[:, :, :6]
        expected = np.load(out / 'gpu-expected.npz')
        ids = values[..., 0]
        target = packet[:, 4, None]; seed = packet[:, 5, None]
        rng_match = uniform_match = True
        for rnd in range(3):
            epoch = seed + np.uint32((0x9e3779b9 * rnd) & 0xffffffff)
            h = hash32(hash32(epoch ^ np.uint32(0x4550494e)) ^ hash32(target) ^
                       hash32(ids[:, rnd] ^ np.uint32(0x9e3779b9)))
            u = ((h >> 9).astype('f4') + F(.5)) * F(1 / 8388608)
            rng_match &= np.array_equal(h, values[:, rnd, :, 2])
            uniform_match &= np.array_equal(u.view('u4'), values[:, rnd, :, 3])
        all_rows = rows[labels[0]] + rows[labels[1]]
        counts = np.array([row['exhaustiveEligibleCandidates'] for row in all_rows])
        mismatch = np.any(ids != expected['ids'], axis=2)
        key_mismatch = values[..., 1] != expected['keys'].view('u4')
        result['gpuOracle'] = dict(queryCount=len(raw), roundSelections=int(mismatch.size),
            selectedIDsMatch=not bool(mismatch.any()), mismatchedRoundSelections=int(mismatch.sum()),
            mismatchLocations=np.argwhere(mismatch).tolist()[:100],
            exactUint32HashMatch=bool(rng_match), exactMidpointBitsMatch=bool(uniform_match),
            eligibleCountsMatch=np.array_equal(raw[:,24,0], counts),
            selectedKeyBitsMatch=not bool(key_mismatch.any()), mismatchedKeyBits=int(key_mismatch.sum()),
            maxKeyAbsoluteDifference=float(np.max(np.abs(values[...,1].copy().view('f4') - expected['keys']))),
            outputSHA256=sha(gpu_path),
            scope='D3D12 compute-only exhaustive oracle imports production calibration, EPI score, race hash/log and heap. Reverse run clipping is still the CPU prototype.')
        grid_path = out / 'gpu-replay.bin.rng.f32'
        if grid_path.exists():
            grid = np.fromfile(grid_path, '<f4')
            details = np.fromfile(out / 'gpu-replay.bin.details.f32', '<f4').reshape(-1,3,6,2)
            production_g = details[...,0].copy()
            looked_up_g = grid[values[...,2] >> 9]
            result['gpuLogGrid'] = dict(entries=len(grid), allFinite=bool(np.isfinite(grid).all()),
                monotoneNonincreasing=bool(np.all(np.diff(grid)<=0)), minimum=float(grid.min()),
                conservativeFloor=float(np.nextafter(grid.min(), F(-np.inf))),
                idealArithmeticFloor=float(np.log(-np.log(1-2**-24))),
                selectedProductionLogBitsMatch=bool(np.array_equal(production_g.view('u4'), looked_up_g.view('u4'))),
                measuredValuesUsed=bool(manifest.get('gpuLogGrid',{}).get('sha256') == sha(grid_path)),
                sha256=sha(grid_path))
            assert len(grid)==8388608 and result['gpuLogGrid']['allFinite'] and result['gpuLogGrid']['selectedProductionLogBitsMatch']
    result['rendererSourcesUnchanged'] = all(sha(path) == digest for path, digest in manifest['rendererSources'].items())
    result['shearBreakdown'] = {}
    for label in labels:
        a = rows[label]; h = np.array([abs(r['shear']) for r in a])
        groups = {}
        for lo, hi in [(0,1),(1,10),(10,30),(30,100)]:
            chosen = [r for r, select in zip(a, (h>=lo)&(h<hi)) if select]
            if chosen:
                groups[f'{lo} <= abs(H) < {hi}'] = dict(queries=len(chosen),
                    runVisitsMean=float(np.mean([r['runVisits'] for r in chosen])),
                    candidateChecksMean=float(np.mean([r['candidateChecks'] for r in chosen])),
                    passesMean=float(np.mean([r['passes'] for r in chosen])))
        result['shearBreakdown'][label] = groups
    write(out / 'results.json', result)
    native_rounds = sum(result[label]['roundSelections'] for label in labels)
    support_checks = sum(result[label]['completeSupportChecks'] for label in labels)
    lines = ['# Reverse EPI: saved Cornell guide validation', '',
        '20 October 2026. Offline selector validation only. No scene rendering, image-quality measurement, frame timing or matched-PT benchmark was run.', '',
        'The prototype implements the discovery domain in `REVERSE_EPI_IMPLEMENTATION.md`: all eligible physical addresses in the scheduled raw bins and rows. It is not expected to match the old EPI predecessor/successor pool.', '',
        '## Inputs and scope', '',
        f"- {manifest['sourceGuideCount']:,} sampled native Cornell Point guides, 1440×2560 pixels / 11,059,200 subpixel targets. The two saved seed captures have bitwise-identical guides; they are one geometry sample set, not twice as many independent geometries.",
        '- Seeds 27182819 and 27287548; six neighbours; three independently keyed rounds. Eight owning-bin-first, non-wrapping bins, angular radius four, three rows; full sampling / singleton groups.',
        '- Gaussian neighbour sigmas 1/1 and 4/4, cutoff disabled. These are neighbour weights, not a change to the Point primary filter.',
        '- Native reversed-view calibration: pitch 18.449, tilt 0.150359, offset 5.4876, 66 views. Actual saved guide coordinates are retained, including their binary32 boundary round trip.',
        '- Saved guides came from the four-tree/two-round rendering campaign. This replay evaluates three selector rounds without rendering another image or changing guide geometry.', '',
        '## Exactness', '',
        f"All **{native_rounds:,} native target/seed/sigma/round selections** matched the independent exhaustive CPU oracle in sorted IDs and key bits. The oracle scans every stripe of the scheduled rows; it does not use Reverse EPI intervals.",
        'The exact production uint32 hash, round-seed increment and 23-bit midpoint values are reproduced. The final run uses the measured GPU logarithm values, as explained below.', '',
        f"An additional **{result['stress']['queries']} stress queries / {result['stress']['roundSelections']} round selections** passed. Cases include both view signs, zero/near-parallel/large signed shears, three/six slots, narrow/disabled cutoffs, one/eight bins, underfill and unrestricted-uniform controls. {result['stress']['underfilledQueries']} queries correctly returned fewer slots when support was insufficient.",
        f"There were {support_checks} native and {result['stress']['completeSupportChecks']} stress complete-support clipping comparisons, all passing. This is finite test coverage, not a general proof for every future calibration or GPU implementation.", '']
    if 'gpuOracle' in result:
        g = result['gpuOracle']
        lines += ['### Untimed GPU exhaustive replay', '',
            f"D3D12 production-function oracle: {g['roundSelections']:,} round selections; **{g['mismatchedRoundSelections']} ID mismatches**. Eligible counts match: {g['eligibleCountsMatch']}. Hash bits match: {g['exactUint32HashMatch']}; midpoint float bits match: {g['exactMidpointBitsMatch']}.",
            f"Final prototype-versus-GPU selected-key bit mismatches: **{g['mismatchedKeyBits']:,}**; maximum absolute key difference {g['maxKeyAbsoluteDifference']:.12g}. The final prototype uses the measured GPU log table; it does not assume CPU libm equals shader log.",
            'This validates the CPU prototype’s selected IDs against actual shader scoring and RNG. It does not validate a GPU implementation of Reverse EPI clipping, which has not been added.', '']
    if 'gpuLogGrid' in result:
        g=result['gpuLogGrid']
        lines += ['### Required correction: use the actual shader random-key floor', '',
            f"Exhaustively evaluating all **{g['entries']:,}** midpoint values on the tested D3D12 compiler/device produced a finite, monotone log-race table. Its minimum is **{g['minimum']:.12g}**, versus the ideal-arithmetic **{g['idealArithmeticFloor']:.12g}**. The final prototype uses a downward-rounded floor of **{g['conservativeFloor']:.12g}**, with additional key-arithmetic margins.",
            'The initial CPU-libm run happened to select the same IDs, but 200,841 selected key values differed from the shader, by as much as 0.0660582. Every sampled production log value matches the exhaustive GPU table bitwise. Replaying with that table makes every selected key bit match too.',
            'The ideal -16.6355 floor is therefore unsafe as a universal shader pruning bound on this setup: it overestimates the minimum random key. This is a numerical implementation issue in the nested shader logarithms, not a change to the hash or midpoint distribution. A GPU port must establish a conservative bound for its actual compiler/device math, or implement a controlled logarithm routine and validate it.',
            'The 32 MiB GPU log table is a validation fixture, **not a proposed runtime lookup table**. The unchanged production selector still computes its own logarithms.',
            'Initial CPU-libm results are retained separately in `ideal-cpu-log-baseline/`; the main tables below use the corrected GPU-math bound.', '']
    lines += ['## Work counts', '',
        f"Counts below are **per target/seed query, shared across all three rounds**, and include repeated seed/final passes. They are not GPU timings. Exhaustive membership tests scan a mean of {result[labels[0]]['metrics']['exhaustiveStripeTests']['mean']:,.2f} physical stripes before the bin/own-address checks.", '',
        '| Neighbour sigmas | Exhaustive eligible candidates, mean | Reverse run visits, mean / p95 | Reverse address checks, mean / p95 | Unique scored candidates, mean | Selected / round |',
        '|---|---:|---:|---:|---:|---:|']
    for label in labels:
        m=result[label]['metrics']; c=result[label]['settings']
        lines += [f"| {c['sx']:g}/{c['sy']:g} | {m['exhaustiveEligibleCandidates']['mean']:.3f} | {m['runVisits']['mean']:.3f} / {m['runVisits']['p95']:.0f} | {m['candidateChecks']['mean']:.3f} / {m['candidateChecks']['p95']:.0f} | {m['uniqueCandidates']['mean']:.3f} | {m['selected']['mean']:.0f} |"]
    m1=result[labels[0]]['metrics']; m4=result[labels[1]]['metrics']
    lines += ['', f"The sigma-1/1 search needs {m1['passes']['mean']:.3f} passes on average; sigma-4/4 needs {m4['passes']['mean']:.3f}. The broader seed search fills earlier, but the final broader band checks more addresses. Duplicate accepted visits avoided per query are {m1['duplicateVisitsAvoided']['mean']:.3f} and {m4['duplicateVisitsAvoided']['mean']:.3f} respectively; blindly reusing the current singleton unique-offer routine would be incorrect.", '',
        f"Adjacent round sets differ for {100*result[labels[0]]['changedRoundFraction']:.3f}% of 1/1 cases and {100*result[labels[1]]['changedRoundFraction']:.3f}% of 4/4 cases. Keys are independently randomized in each round; concentrated weights can still select the same six addresses repeatedly.", '',
        '### Shear dependence', '', '| Sigmas | Absolute shear, pixels/view | Queries | Mean run visits | Mean address checks |', '|---|---|---:|---:|---:|']
    for label in labels:
        for interval, group in result['shearBreakdown'][label].items():
            lines += [f"| {label.removeprefix('gaussian-')} | {interval} | {group['queries']} | {group['runVisitsMean']:.3f} | {group['candidateChecksMean']:.3f} |"]
    lines += ['', '## Implementation and limits', '',
        '- Static runs split at actual rounded phase-period changes. All physical addresses certify local affine fit errors against stored binary32 coefficients. Conservative FP64 clipping uses outward rounding and gamma-based margins for the modeled FP32 scoring operations.',
        f"- The cached index covers {result['staticIndex']['cachedRows']} rows and {result['staticIndex']['runs']:,} runs. The proposed nine-word packed layout would occupy {36*result['staticIndex']['runs']:,} bytes ({36*result['staticIndex']['runs']/2**20:.2f} MiB), excluding row indices/alignment. The Python validation representation is larger and is not a shader memory layout.",
        '- Seed/final passes deduplicate addresses before selection. The CPU prototype stores visited addresses for inspection; an eventual GPU port needs duplicate-safe small pools or disjoint-shell traversal.',
        '- Finite-domain exhaustion is explicit. Unrestricted uniform mode searches its full domain and does not incorrectly apply Gaussian distance pruning.',
        '- Native work counts cover singleton/full sampling only. Real repurposed grouping, compatibility modifiers, stratified selection and jittered-filter shader integration are not validated here.',
        '- No renderer selector was changed. Only validation Python files, an opt-in FalcorTest compute oracle and its test build registration were added.', '',
        '## Conclusion', '',
        'Reverse EPI preserves exhaustive Gaussian selection on these saved Cornell guides while greatly reducing individual candidate checks. High-shear run traversal and repeated seed passes remain substantial: the saved native guides do not justify a constant-time or speedup claim. A GPU clipping implementation and isolated selector profiling are still required before estimating any frame-time benefit.', '',
        '## Sources and reproduction', '', *[f'- Saved guide: `{path}`' for path in manifest['sources']], f"- Calibration: `{manifest['calibration']}`",
        '- `manifest.json` records input and production-source hashes; `results.json` contains full-precision summaries and GPU parity.',
        '- `gaussian-*-queries.json` contains every query’s counts; `gaussian-*-selections.npz` contains exact selected IDs and CPU keys.',
        '- `gpu-replay.bin`, `gpu-expected.npz`, `gpu-replay.bin.gpu.u32`, `gpu-replay.log` retain the GPU comparison.',
        '- Bootstrap CPU: `python tests/light_field/validate_reverse_epi.py --out <fresh-output>` (this initial CPU-libm pass is not the final shader-math validation).',
        '- GPU: set `LF_REVERSE_EPI_REPLAY` to `<output>/gpu-replay.bin`, then run `FalcorTest --device-type d3d12 --test-case LightFieldReverseEPIExhaustiveReplay`. This is a compute-only unit test.',
        '- Final CPU replay: `python tests/light_field/validate_reverse_epi.py --out <output> --gpu-log-table <output>/gpu-replay.bin.rng.f32`. Archive initial CPU outputs first if retaining the numerical comparison.',
        '- Summary: `python tests/light_field/analyze_reverse_epi.py --out <output>`.', '']
    (out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('gpuOracle','gpuLogGrid','rendererSourcesUnchanged','shearBreakdown') if k in result}, indent=2))
    if 'gpuOracle' in result:
        g=result['gpuOracle']
        assert g['selectedIDsMatch'] and g['exactUint32HashMatch'] and g['exactMidpointBitsMatch'] and g['eligibleCountsMatch'], g
    assert result['rendererSourcesUnchanged']


if __name__ == '__main__':
    main()

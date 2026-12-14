"""Report a conservative PT match after an unstable integer timing boundary.

Selection uses timing only. Preserve the original campaign and add the lower
PT count, fresh rotating verification, and both boundary image comparisons.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil

from single_view_separate_di_1tree import SeparateDI
from single_view_equal_time import read, write, sha


def main(out):
    out=out.resolve()
    initial=out/'results-pre-boundary.json'
    if not initial.exists():
        result=read(out/'results.json')
        assert result['comparisons'][0]['timingStatus']=='unresolved-integer-boundary'
        shutil.copy2(out/'results.json',initial)
        shutil.copy2(out/'results-16384.json',out/'results-16384-pre-boundary.json')
        shutil.copy2(out/'REPORT.md',out/'REPORT-pre-boundary.md')
    previous=read(initial)
    original=previous['comparisons'][0]
    old_timing=read(out/'timing-v2/trees-1/comparison.json')
    upper=original['ptSpp']; lower=upper-1
    # The lower arm is dictated by the failed pre-quality timing check.
    assert old_timing['pre']['pt']['robustMedianMs']>old_timing['pre']['reuse']['robustMedianMs']
    campaign=SeparateDI(out)
    campaign.progress(f'Adding conservative PT{lower} and retaining PT{upper} boundary sensitivity')
    folder=campaign.worker(f'boundary/quality-pt{lower}',campaign.config(False,lower,'quality'))
    timing=campaign.interleaved('boundary/final-verification',1,lower)
    assert timing['cvValid'] and timing['pt']['robustMedianMs']<=timing['reuse']['robustMedianMs']
    comparison=dict(trees=1,ptSpp=lower,post=timing,
        status='conservative-match-integer-boundary-unstable',
        quality=dict(reuse=old_timing['quality']['reuse'],pt=str(folder.relative_to(out)),ptNext=old_timing['quality']['pt']),
        boundaryNote=f'PT{lower} is the conservative under-budget comparison. PT{upper} crossed the reuse budget across earlier calibration checks, so it is retained as a sensitivity arm. No unique stable largest-integer match is claimed. The original higher-SPP sensitivity captures and all failed brackets are preserved.')
    write(out/'boundary/comparison.json',comparison)
    result=campaign.score([comparison],16384)
    for rel,digest in campaign.manifest['frozenHashes'].items():
        assert sha(out/rel)==digest,('Frozen input changed',rel)
    result.update(status='complete-with-timing-boundary-limit',frozenInputsUnchanged=True,
        configuration=previous['configuration'],lighting=previous['lighting'],
        selectionBasis='Timing only: lower adjacent PT count added after the pre-quality boundary checks crossed; both counts reported',
        originalResult='results-pre-boundary.json')
    write(out/'results.json',result)
    c=result['comparisons'][0]
    lines=['# Single-view one-tree separate-DI equal-time benchmark','',
        'Completed with an integer timing-boundary limitation. The conservative PT comparison fits the measured budget; the adjacent count is also reported.','',
        'CornellBox, native 1440x2560, fixed pixel-centre single-view RGB. One initial RIS tree, three spatial rounds, six unpaired disk neighbours, radius 10, Reconnection shifts. Direct lighting remains in the final image but is excluded from reservoirs. Decoupled shading, temporal reuse, denoising and accumulation are off.','',
        '| Method | Trees / SPP | Frame ms | RMSE | relRMSE | MAPE % | ms x RMSE^2 | ms x relRMSE^2 | ms x MAPE^2 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method,a in c['arms'].items():
        e=a['metrics']; name='Separate-DI ReSTIR' if method=='reuse' else f"PT{a['spp']}"+(' (boundary sensitivity)' if method=='ptNext' else ' (conservative match)')
        lines.append(f"| {name} | {a['spp']} | {a['frameMs']:.4f} | {e['RMSE']['mean']:.6f} | {e['relRMSE']['mean']:.6f} | {100*e['MAPE']['mean']:.4f} | {e['RMSE']['timeError']:.6f} | {e['relRMSE']['timeError']:.6f} | {e['MAPE']['timeError']:.6f} |")
    lines+=['',comparison['boundaryNote'],'',f"Conservative PT budget utilization: {100*c['budgetUtilization']:.2f}%.",'',
        'Eight independent raw-frame errors per arm, measured on individual linear RGB components against the existing compatible 16,384-SPP split reference. Same RMSE, relRMSE and MAPE formulas as the preceding benchmarks; relative denominator is reference + 0.01*mean(reference RGB). Time-error is frame ms * mean(per-seed squared error); MAPE uses fractions and its time product is heuristic.','',
        f"Reference noise gate passed: {result['referenceAccepted']}; noise/error fractions: {result['referenceNoiseFractions']}. MAPE ordering agrees against both independent reference halves: {c['halfMapeOrderingAgrees']}.",'',
        'ReSTIR/PT error and time-error ratios (lower is better):']
    for key,d in c['pairedDifferences'].items():
        lines.append(f"- {key}: error ratio {d['errorRatio']:.4f}; time-error ratio {d['timeErrorRatio']:.4f}; paired 95% difference interval {d['ci95']}.")
    lines+=['','Timing includes VBufferRT, PathTracer and GPU completion, excluding compilation, capture and profiling. Three processes per setting use two seconds of preconditioning, 24 warmups and 16 measured frames. Final reported times are from fresh rotating-order verification of ReSTIR and both reported PT counts.','',
        'Validation: native same-seed replay and archived PT21 reproduction are bitwise identical; camera, device and effective settings are audited. Frozen renderer/source/reference hashes passed final checks. One noisy initial PT1 triplet failed the 5% CV gate and was retained and repeated unchanged; see timing-retry-1.json.','',
        'The renderer and estimator settings match the archived 32-tree Reconnection separate-DI case except for the initial tree count. This single-view measurement has fixed primary rays and spatial neighbours; LF instead has Gaussian spatial/angular filtering and joint neighbours, so absolute errors across modes are not directly comparable. See results.json for all per-seed scores and paired comparisons, and boundary/comparison.json for final timing.','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    m=read(out/'manifest.json');m.update(status=result['status'],finishedUTC=datetime.now(timezone.utc).isoformat(),
        frozenInputsUnchanged=True,finalization=dict(controller=Path(__file__).name,sha256=sha(Path(__file__)),
        reason='Report lower PT count and adjacent sensitivity after a timing-only boundary ambiguity'))
    write(out/'manifest.json',m)
    campaign.progress('Benchmark complete with conservative match and boundary sensitivity',ptSpp=lower,nextPtSpp=upper)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)

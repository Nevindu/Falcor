"""LF Hybrid/Reconnection x radius 8/10 with retained primary emission.

Full sampling, native Point Cornell, one tree, three rounds, six gated disk
proposals. Reuse the validated renderer, not its historical timings. No renderer
edits, accumulated rendering, repurposing, or selector changes are made here.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st
import traceback

import numpy as np
import benchmark_primary_emission_shift_radius as p

b = p.b
ROOT = b.ROOT
HISTORY = ROOT / 'build/primary-emission-shift-radius/20261013'
OUT = ROOT / 'build/lf-joint-primary-equal-time/20261013/campaign-v3'
ARMS = ['lf-disk', 'lf-epi-uniform', 'lf-pruned-uniform', 'lf-pruned-gaussian']
b.OUT = p.OUT = OUT
b.ARMS = p.ARMS = ARMS
read, write, sha, rgb = b.read, b.write, b.sha, b.rgb


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'manifest.json').exists():
        m = read(OUT / 'manifest.json')
        for path, digest in m['controllerSources'].items():
            assert sha(Path(path)) == digest, path
        return
    assert shutil.disk_usage(OUT).free > 20 * (1 << 30)
    b.progress('Freezing validated primary-emission renderer and LF joint-selector comparison')
    history = read(HISTORY / 'manifest.json')
    assert history['status'] == 'complete' and history['frozenInputsUnchanged']
    for rel, digest in history['frozenHashes'].items():
        assert sha(HISTORY / rel) == digest, rel
    for name in ['runtime', 'source']:
        shutil.copytree(HISTORY / name, OUT / name, ignore=b.IGNORE)
    shutil.copy2(ROOT/'build/windows-ninja-msvc/bin/Release/plugins/PathTracer.dll', OUT/'runtime/plugins/PathTracer.dll')
    shutil.copy2(ROOT/'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp', OUT/'source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp')
    for name in ['lf-worker.py', 'cornell_box.pyscene', 'calibration.json']:
        shutil.copy2(HISTORY / name, OUT / name)
    write(OUT / 'references.json', {'lf': read(HISTORY / 'references.json')['lf']})
    previous = read(HISTORY / 'configs.json')
    configs = {}
    for arm in ARMS + ['lf-pt']:
        cfg = copy.deepcopy(previous['lf-pt' if arm == 'lf-pt' else 'lf-primary'])
        cfg['scene'] = str(OUT / 'cornell_box.pyscene')
        lf = cfg['options']['lightFieldOptions']
        lf['calibrationProfile'] = str(OUT / 'calibration.json')
        if arm != 'lf-pt':
            lf.update(spatialRadius=8., separatePrimaryEmission=True)
            cfg['options']['reSTIRPathTracingOptions']['shiftMapping'] = 'Hybrid'
            if arm != 'lf-disk':
                lf.update(neighbors='JointSpatioAngular', jointNeighborSelection='Weighted',
                          randomDiskGeometry='None', randomDiskSampling='Distinct', angularRefill=False,
                          uniformNeighborFastPath=True, ssatCompatibility='None')
                if arm == 'lf-epi-uniform':
                    lf.update(jointPoolBuilder='EPI', spatialNeighbors=0, angularNeighbors=0,
                              epiNeighbors=6, epiSourceViewBudget=8, epiRowRadius=1,
                              epiScoreMode='Uniform', epiSigmaX=1., epiSigmaY=1., epiDistanceCutoff=0.,
                              epiLookup='Arithmetic', epiGuidance='PrimaryHit', epiSharedCandidates=True,
                              epiOccupiedPeriods=True, epiCompatibilityAlpha=0.)
                else:
                    lf.update(jointPoolBuilder='SSAT', spatialNeighbors=3, angularNeighbors=3,
                              ssatSampler='PrunedRace', ssatGatherRadius=1,
                              ssatSpatialSigma=3., ssatAngularSigma=.5,
                              ssatPrunedViewCutoff=6 if arm.endswith('uniform') else 2,
                              ssatScoreMode='Uniform' if arm.endswith('uniform') else 'Gaussian',
                              ssatUniformSpatialStep=3, ssatUniformAngularCutoff=2)
        configs[arm] = cfg
    write(OUT / 'configs.json', configs)
    controllers = [Path(__file__), Path(p.__file__), Path(b.__file__),
                   Path(b.__file__).with_name('single_view_equal_time.py'),
                   Path(b.__file__).with_name('diagnose_di_policy_regions.py')]
    for path in controllers:
        shutil.copy2(path, OUT / path.name)
    frozen = {str(path.relative_to(OUT)): sha(path)
              for name in ['runtime', 'source'] for path in b.files(OUT / name)}
    for name in ['lf-worker.py', 'configs.json', 'references.json',
                 'cornell_box.pyscene', 'calibration.json']:
        frozen[name] = sha(OUT / name)
    write(OUT / 'manifest.json', dict(
        status='prepared', controllerSHA256=sha(Path(__file__)),
        controllerSources={str(path): sha(path) for path in controllers},
        frozenHashes=frozen, seeds=b.SEEDS,
        inheritedRenderer=str(HISTORY), inheritedValidation=read(HISTORY / 'validation.json'),
        initialFreeBytes=shutil.disk_usage(OUT).free,
        conditions='Cornell native 1440x2560; Point; full LF sampling (repurposing OFF); '
                   '1 tree; 3 rounds; 6 gated disk proposals; temporal OFF; '
                   'Hybrid; gated disk radius 8, uniform EPI, uniform and original Gaussian PrunedRace; point primary-hit cache ON. '
                   'Primary emission retained outside reservoirs; first-surface DI reused.',
        timing='2s preconditioning, 24 warmups + 16 fenced frames per process. '
               'Three rotated processes before and after quality; median of six process medians. '
               'PT is the largest integer fitting both timing blocks, with adjacent SPP reported. '
               'Profiler, captures, statistics readback, and seed assignment excluded.',
        quality='Eight independent raw frames per setting. Physical LF component errors; '
                'no luminance conversion, accumulation, denoising, or reference-noise subtraction.'))


def validate():
    if (OUT/'validation.json').exists():
        assert read(OUT/'validation.json')['passed']; return
    checks=[]
    for arm in ARMS:
        cfg=b.config(arm,seeds=[100000,204729,100000]);cfg['dimensions']=[144,256]
        cfg['options']['lightFieldOptions']['neighborDiagnosticSamples']=65536
        folder=p.launch('validation/'+arm,cfg,'lf')
        ims=p.images(folder)
        assert all(np.isfinite(im).all() and im.min()>=0 for im in ims)
        assert np.array_equal(ims[0],ims[2]) and not np.array_equal(ims[0],ims[1])
        oracle=p.oracle(folder)
        for row in read(folder/'samples.json'):
            s=row['statistics']; assert s['reuseCandidateSlots']==6 and s['anchorShifts']==0
            n=row['neighbors']; path=folder/Path(n['path']).name
            ids=np.fromfile(path,dtype='<u4').reshape(n['rounds'],n['sampleCount'],n['slots'])
            assert ids.shape[0]==3 and ids.shape[2]==6
            assert np.any(ids!=0xffffffff)
            assert np.all(ids[ids!=0xffffffff]<144*256*3)
            if arm=='lf-epi-uniform': assert s['epiInversePeriodSteps']>0 and s['epiOccupiedPeriodBytes']>0
            if arm!='lf-disk':
                ordered=np.sort(ids,axis=-1)
                assert not np.any((ordered[...,1:]==ordered[...,:-1]) & (ordered[...,1:]!=0xffffffff))
                assert not np.array_equal(ids[0],ids[1])
        checks.append(dict(arm=arm,finite=True,replay=True,resolve=oracle,neighborAddressChecks=True))
    history=ROOT/'build/lf-hybrid-primary-equal-time/20261013'
    for arm,old,spp in [('lf-disk','lf-hybrid8',None),('lf-pt','lf-pt18',18)]:
        folder=p.launch('validation/replay-'+arm,b.config(arm,spp=spp,seeds=[100000]),'lf')
        assert np.array_equal(p.images(folder)[0],p.images(history/'quality'/old)[0])
        checks.append(dict(arm=arm,nativeHistoricalReplay=True))
    write(OUT/'validation.json',dict(passed=True,checks=checks))


def report(results,regions):
    lines=['# LF joint selectors with retained primary emission','',read(OUT/'manifest.json')['conditions'],'',
           'All arms: native Cornell Point, full sampling, 1 tree, 3 rounds, 6 neighbor slots, Hybrid, temporal OFF. Primary emission outside reservoirs; first-surface DI inside. Initial RIS target remains luminance. Production fix: initialize the current reuse-slot count before allocating EPI inverse metadata. The failed startup validation is preserved in the parent folder; all methods use the same rebuilt plugin.','',
           'Fixed presets: gated disk radius 8 with single-view geometry gates; uniform EPI 8 bins x 3 rows x 2 addresses (maximum 48), arithmetic primary-hit guidance, occupied-period skipping and shared geometry across rounds; uniform PrunedRace XY {-3,0,3}, cutoff 2; original Gaussian PrunedRace XY {-1,0,1}, sigma 3/0.5, cutoff 2. Both PrunedRace presets use 63 queries and radius-one gathers. Compatibility weighting disabled. Uniform fast paths enabled.','',
           'Selector guidance and per-frame candidate construction are included in timing; immutable scene/calibration setup and shader compilation are excluded. Geometry sharing across three rounds is enabled; these are steady-state frame measurements, not cold-start offline budgets.','',
           '| Arm / estimate | SPP | Frame ms | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in results.items():
        for name,x in r['rows'].items():
            e=x['metrics'];lines.append(f"| {arm} / {name} | {x['spp']} | {x['frameMs']:.4f} | {e['RMSE']['mean']:.6f} | {e['relRMSE']['mean']:.6f} | {100*e['MAPE']['mean']:.4f} | {e['RMSE']['timeError']:.6f} | {e['relRMSE']['timeError']:.6f} | {e['MAPE']['timeError']:.6f} |")
    lines+=['','Eight independent raw frames. Physical LF component errors, no luminance conversion. RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)); epsilon=.01*mean(R). Time-error=frame ms * mean(per-seed error squared); MAPE uses fractions and its time product is heuristic.','',read(OUT/'manifest.json')['timing'],'',
            '| Arm | Error ratios to PT: RMSE / relRMSE / MAPE | Time-error ratios to PT | Timing CV / drift | Reference gate | Stable PT boundary |', '|---|---|---|---|---|---|']
    for arm,r in results.items():
        ratios=lambda key:' / '.join(f"{r['ratios'][k][key]:.3f}" for k in b.METRICS)
        lines.append(f"| {arm} | {ratios('error')} | {ratios('timeError')} | {100*r['timingMaxCV']:.2f}% / {100*r['timingMaxDrift']:.2f}% | {r['referencePasses5Percent']} | {r['matching']['boundaryStable']} |")
    lines+=['','Ratios below 1 favor reuse. A moved PT boundary uses the highest count fitting both timing blocks. Adjacent PT, paired confidence intervals and per-seed errors are in results.json.','',
            '| Arm | MSE outside emitter % | Other-region RMS |', '|---|---:|---:|']
    for arm,r in regions['lf'].items():
        other=r['regions']['other'];lines.append(f"| {arm} | {100*other['fractionOfTotalSquaredError']:.2f}% | {other['rmsOverSeeds']:.6f} |")
    lines+=['','Emitter diagnostic mask: reference component >=10; primary metrics always include the whole image. Reference is the validated 16,384-SPP Point LF reference. Native disk/PT replay, deterministic seed replay, finite images, explicit resolve oracle and selected-address checks are required before timing. Prior rare transport identity/inverse failures remain documented in the preceding Hybrid campaign; this test does not establish unbiasedness.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['validate', 'run', 'analyze'])
    args = parser.parse_args()
    try:
        prepare()
        b.launch = p.launch; b.validate = validate; b.diagnose = lambda: None
        b.analyze = p.analyze; p.report = report
        if args.phase == 'validate':
            validate()
        elif args.phase == 'run':
            b.run()
        else:
            p.analyze()
    except BaseException:
        write(OUT / 'failure.json', dict(traceback=traceback.format_exc(),
                                       utc=datetime.now(timezone.utc).isoformat()))
        raise

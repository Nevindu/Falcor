"""Single-view one-tree separate-DI counterpart of the LF Cornell comparison.

Runs explicitly; uses the established single-view frozen runtime and split
reference. All new artifacts are isolated from the preceding experiments.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import traceback

import numpy as np

from single_view_equal_time import Campaign, ROOT, HERE, PLAN, WORKER, IGNORE, files, read, write, sha, rgb

BASE = ROOT / 'build/single-view-restir-equal-time/20261012-cornell'


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out/'manifest.json').exists():
        m = read(out/'manifest.json')
        assert m['controllerSHA256'] == sha(Path(__file__))
        return
    assert not (out/'runtime').exists(), 'Incomplete freeze retained'
    assert shutil.disk_usage(out).free > (12 << 30)
    old = read(BASE/'manifest.json')
    # Validate the renderer before cloning the existing, tested single-view build.
    for rel, digest in old['frozenHashes'].items():
        if Path(rel).parts[0] in ('runtime', 'source') or rel == 'cornell_box.pyscene':
            assert sha(BASE/rel) == digest, ('Changed archived input', rel)
    for name in ('runtime', 'source'):
        shutil.copytree(BASE/name, out/name, ignore=IGNORE)
    shutil.copy2(BASE/'cornell_box.pyscene', out/'cornell_box.pyscene')
    plan = copy.deepcopy(read(BASE/PLAN.name))
    plan.update(schema='single-view-separate-di-1tree-v1', status='running',
        interpretation='Full-light, one initial tree; DI outside path reservoirs; no decoupled shading',
        arms=[dict(name='Separate-DI ReSTIR-1', useReSTIRPT=True, samplesPerPixel=1),
              dict(name='Matched PT', useReSTIRPT=False, samplesPerPixel=None)])
    plan['reSTIRPathTracingOptions'].update(sampleDI=False, useDecoupledShading=False,
        shiftMapping='Reconnection', spatialGatherRadius=10)
    write(out/PLAN.name, plan)
    for p in (Path(__file__), HERE/'single_view_equal_time.py', WORKER, HERE/'gris_32_tree_equal_time.py'):
        shutil.copy2(p, out/p.name)
    ref = BASE/'reference/16384'
    ref_out = out/'reference/16384'
    ref_out.mkdir(parents=True)
    ref_provenance = read(ref/'provenance.json')
    for name in ('reference.npy', 'half-0.npy', 'half-1.npy'):
        assert sha(ref/name) == ref_provenance['hashes'][name]
        shutil.copy2(ref/name, ref_out/name)
    shutil.copy2(ref/'provenance.json', ref_out/'provenance.json')
    frozen = {str(p.relative_to(out)):sha(p) for folder in ('runtime','source','reference') for p in files(out/folder)}
    for p in out.iterdir():
        if p.is_file() and p.suffix in ('.py','.pyscene','.json'):
            frozen[p.name] = sha(p)
    write(out/'manifest.json', dict(createdUTC=datetime.now(timezone.utc).isoformat(),
        status='prepared', controllerSHA256=sha(Path(__file__)), frozenHashes=frozen,
        inheritedRuntime=str(BASE/'runtime'), inheritedManifestSHA256=sha(BASE/'manifest.json'),
        inheritedReference=str(ref), supportValidation=str(BASE/'validation.json'),
        measurement='1440x2560, pixel-centre single-view full linear RGB',
        comparison='Same settings as archived separateDI Reconnection 32-tree test, except initial trees=1',
        timing='Fresh timing search plus rotating pre/post verification, 2s preconditioning, 24 warmup/16 measured frames, 3 processes per setting',
        quality='Eight fresh raw frames per arm; no accumulation, denoising or temporal reuse',
        initialFreeBytes=shutil.disk_usage(out).free))


class SeparateDI(Campaign):
    def validate(self):
        target = self.root/'validation.json'
        if target.exists():
            assert read(target)['passed']
            return
        cfg = self.config(True, 1, 'quality', seeds=[100000,204729,100000])
        f = self.worker('validation/reuse-native', cfg)
        rows = read(f/'samples.json')
        images = [rgb(f/r['image'], self.plan['dimensions']) for r in rows]
        assert np.array_equal(images[0],images[2]), 'Same-seed native replay changed'
        cfg = self.config(False, 21, 'quality', seeds=[100000])
        f = self.worker('validation/pt21-native', cfg)
        current = rgb(f/read(f/'samples.json')[0]['image'])
        historical = BASE/'timing-v2/trees-1/quality-pt'
        first = read(historical/'samples.json')[0]
        assert first['seed'] == 100000
        assert np.array_equal(current,rgb(historical/first['image'])), 'PT differs from reference-compatible archived renderer'
        write(target, dict(passed=True, nativeReplay='bitwise identical',
            historicalPT21Replay='bitwise identical', effectiveSettingsAudited=True,
            inheritedValidation=str(BASE/'validation.json'),
            limitations=['Existing single-view implementation; no new production renderer changes.',
                          'Pixel-centre primary rays differ from the Gaussian-filtered LF measurement.']))

    def run_one(self):
        self.validate()
        comparison = self.comparison(1)
        result = self.score([comparison],16384)
        for rel,digest in self.manifest['frozenHashes'].items():
            assert sha(self.root/rel)==digest, ('Frozen input changed',rel)
        result.update(frozenInputsUnchanged=True,
            status='accepted' if comparison['status']=='accepted' and result['referenceAccepted'] else 'complete-with-limitations',
            lighting='Direct lighting retained in image but excluded from reservoirs',
            configuration=dict(initialTrees=1, rounds=3, neighbors=6, radius=10,
                shiftMapping='Reconnection', sampleDI=False, useDecoupledShading=False,
                useTemporalResampling=False, primarySampling='Center', dimensions=[1440,2560]))
        write(self.root/'results.json',result)
        c=result['comparisons'][0]
        lines=['# Single-view one-tree separate-DI equal-time benchmark','',
            f"Status: {result['status']}; timing: {c['timingStatus']}; reference noise gate passed: {result['referenceAccepted']}.",'',
            'CornellBox, 1440x2560, pixel-centre single-view full RGB. One initial tree, three spatial rounds, six unpaired disk neighbours, radius 10, Reconnection shifts. DI remains in the image and is excluded from path reservoirs. Decoupled shading, temporal reuse, denoising and image accumulation are off. The frozen renderer and settings match the archived 32-tree Reconnection separate-DI case except for the initial tree count.','',
            '| Method | Trees / SPP | Frame ms | RMSE | relRMSE | MAPE % | ms x RMSE^2 | ms x relRMSE^2 | ms x MAPE^2 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name,a in c['arms'].items():
            e=a['metrics']; label='Separate-DI ReSTIR' if name=='reuse' else 'PT'+(' boundary sensitivity' if name=='ptNext' else '')
            lines.append(f"| {label} | {a['spp']} | {a['frameMs']:.4f} | {e['RMSE']['mean']:.6f} | {e['relRMSE']['mean']:.6f} | {100*e['MAPE']['mean']:.4f} | {e['RMSE']['timeError']:.6f} | {e['relRMSE']['timeError']:.6f} | {e['MAPE']['timeError']:.6f} |")
        lines += ['',f"PT budget utilization: {100*c['budgetUtilization']:.2f}%. Next PT count: {c['ptSpp']+1} SPP, {comparison['post']['nextPt']['robustMedianMs']:.4f} ms.",'',
            'Means of eight independent raw-frame errors; full per-pixel RGB, not luminance. Reference: existing compatible 16,384-SPP split PT reference. Epsilon is 0.01 times mean reference RGB. RMSE=sqrt(mean(error^2)); relRMSE=sqrt(mean((error/(reference+epsilon))^2)); MAPE=mean(abs(error)/(reference+epsilon)). Time-error is frame milliseconds times mean per-seed squared error, with MAPE as a fraction. The MAPE time product is heuristic.','',
            f"Reference-noise/error ratios: {result['referenceNoiseFractions']}; independent-half MAPE ordering agrees: {c['halfMapeOrderingAgrees']}.",'',
            'ReSTIR/PT ratios (lower is better):']
        for key,d in c['pairedDifferences'].items():
            lines.append(f"- {key}: error {d['errorRatio']:.4f}; time-error {d['timeErrorRatio']:.4f}; paired 95% difference interval {d['ci95']}.")
        if 'boundaryNote' in c: lines+=['',c['boundaryNote']]
        lines+=['','Validation: native same-seed replay and archived PT21 reproduction are bitwise identical; camera, effective settings and device audited. Frozen runtime/source/reference hashes are unchanged. Timing includes VBufferRT, PathTracer and GPU completion, with capture and profiling excluded. Three rotating-order processes per setting before and after quality use two seconds of preconditioning, 24 warmups and 16 measured frames.','',
            'This is the single-view counterpart in estimator settings, not an identical LF measurement: LF uses three physical subpixel targets with Gaussian spatial/angular filtering and a joint neighbour selector. Absolute errors across those measurements are not directly comparable. See results.json and timing-v2/trees-1/comparison.json for all samples, uncertainty and timing acceptance.','']
        (self.root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        m=read(self.manifest_path);m.update(status=result['status'],finishedUTC=datetime.now(timezone.utc).isoformat(),frozenInputsUnchanged=True)
        write(self.manifest_path,m)
        self.progress('Benchmark complete',status=result['status'],ptSpp=c['ptSpp'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out=args.output.resolve()
    try:
        print('Freezing existing single-view renderer and split reference',flush=True)
        freeze(out)
        SeparateDI(out).run_one()
    except BaseException:
        write(out/'failure.json',dict(timeUTC=datetime.now(timezone.utc).isoformat(),traceback=traceback.format_exc()))
        raise

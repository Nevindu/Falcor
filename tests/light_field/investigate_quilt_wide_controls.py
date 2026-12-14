"""Isolate out-of-bounds losses in the saved 18.409167 mm quilt experiment.

Only a private runtime's LFQuiltDisk shader changes. Every variant retains six
geometry-selected slots, the same independent selection RNG, and pairwise MIS.
"""
import copy
from pathlib import Path
import shutil
import numpy as np

import benchmark_quilt_view_ablation as b
from benchmark_quilt_18mm import WideQuiltCampaign, OUT as BASE
from single_view_equal_time import read, write, rgb, sha, IGNORE

OUT = b.ROOT / 'build/lf-quilt-wide-investigation/controls'
RUNTIME = OUT / 'runtime'
SHADER = RUNTIME / 'shaders/ReSTIRPathTracing/LFQuiltDisk.slang'
ORIGINAL = b.DEPLOY / 'shaders/ReSTIRPathTracing/LFQuiltDisk.slang'
MARKER = '            selected[i] = target(lf, id, view, shear, (start + i) & (offsetCount - 1u));'
VARIANTS = {
    'same-view-masked66': MARKER + '''
            // Counterfactual: retain N66's invalid mask, use own-view disk donors.
            if (selected[i] != 0xffffffffu)
                selected[i] = target(lf, id, lf.quiltView(lf.pixel(id)), shear, (start + i) & (offsetCount - 1u));''',
    'angular66-fallback': MARKER + '''
            // Geometry-only fallback; no visibility/weight/shift outcome inspected.
            if (selected[i] == 0xffffffffu)
                selected[i] = target(lf, id, lf.quiltView(lf.pixel(id)), shear, (start + i) & (offsetCount - 1u));''',
}


def main():
    parent = WideQuiltCampaign()
    original = ORIGINAL.read_text()
    assert original.count(MARKER) == 1
    if not (OUT / 'manifest.json').exists():
        assert not OUT.exists()
        assert shutil.disk_usage(b.ROOT).free > 12 * 2**30
        OUT.mkdir(parents=True)
        shutil.copytree(b.DEPLOY, RUNTIME, ignore=IGNORE)
        for name in ('calibration.json', 'cornell_box.pyscene', 'native-device-camera.json'):
            shutil.copy2(BASE / name, OUT / name)
        # Existing diagnostic worker discards unused multi-GB reservoir sidecars.
        shutil.copy2(BASE / 'diagnostics/worker.py', OUT / 'worker.py')
        shutil.copy2(Path(__file__), OUT / 'controller.py')
        write(OUT / 'manifest.json', dict(parent=str(BASE), rendererHashes=parent.manifest['rendererHashes'],
            workerHash=sha(OUT/'worker.py'), controllerHash=sha(Path(__file__)),
            sharedShaderHash=sha(ORIGINAL), seeds=b.SEEDS,
            variants=VARIANTS, dimensions=[4092,4092], radius=10, slots=6,
            purpose='Causal selection controls, not a proposed production implementation; no equal-time claim.'))
    manifest = read(OUT/'manifest.json')
    assert manifest['controllerHash'] == sha(Path(__file__))
    assert manifest['workerHash'] == sha(OUT/'worker.py')
    # Campaign launch calls the global deploy path for executable only;
    # restore it while checking shared provenance.
    shared_deploy = b.DEPLOY

    class Controls(b.Campaign):
        def __init__(self):
            self.out = OUT
            self.manifest = manifest
            self.variant = 'original'

        def check_runtime(self):
            active_deploy = b.DEPLOY
            try:
                b.DEPLOY = shared_deploy
                parent.check_runtime()
            finally:
                b.DEPLOY = active_deploy
            expected = original if self.variant == 'original' else original.replace(MARKER, VARIANTS[self.variant])
            assert SHADER.read_text() == expected

        def cfg(self, phase, seeds, small=False):
            cfg = parent.cfg('quilt66', phase, seeds=seeds, small=small)
            # Identical scene/profile content, private filenames.
            cfg['scene'] = str(OUT/'cornell_box.pyscene')
            cfg['options']['lightFieldOptions']['calibrationProfile'] = str(OUT/'calibration.json')
            return cfg

    campaign = Controls()
    b.DEPLOY = RUNTIME
    try:
        SHADER.write_text(original)
        control = campaign.launch('identity-control', campaign.cfg('quality', b.SEEDS[:1]))
        source = BASE/'quality/quilt66'
        assert np.array_equal(rgb(control/read(control/'samples.json')[0]['image']),
                              rgb(source/read(source/'samples.json')[0]['image']))
        reference = rgb(BASE/'reference.exr').astype('f8')
        epsilon = read(BASE/'reference.json')['epsilon']
        emitter = reference.max(axis=2) > 20
        metrics = {}
        checks = {}
        for variant, replacement in VARIANTS.items():
            campaign.variant = variant
            SHADER.write_text(original.replace(MARKER, replacement))
            shutil.copy2(SHADER, OUT/(variant+'.slang'))
            validation = campaign.launch('validation/'+variant, campaign.cfg('validation',[713,714,715],True))
            for row in read(validation/'samples.json'):
                stats = row['statistics']
                assert all(stats[k] == 0 for k in b.FAILURES), (variant, stats)
                assert stats['reuseInverseTests'] > 0
            checks[variant] = read(validation/'samples.json')
            folder = campaign.launch('quality/'+variant, campaign.cfg('quality', b.SEEDS))
            rows=[]
            for sample in read(folder/'samples.json'):
                error=rgb(folder/sample['image']).astype('f8')-reference
                sq=np.mean(error*error,axis=2)
                rows.append(dict(seed=sample['seed'], image=str(folder/sample['image']),
                    **b.score_error(error,reference,epsilon), mse=float(sq.mean()),
                    nonEmitterMSE=float(sq[~emitter].mean())))
            metrics[variant]=rows
            write(OUT/'metrics.json',metrics)
            campaign.launch('diagnostics/'+variant,campaign.cfg('diagnostics',b.SEEDS[:1]))
            print(variant, {k:float(np.mean([r[k] for r in rows])) for k in ('RMSE','relRMSE','mse','nonEmitterMSE')},flush=True)
        write(OUT/'validation.json',dict(identityControlBitwiseEqual=True,variants=checks))
    finally:
        SHADER.write_text(original)
        b.DEPLOY = shared_deploy
        parent.check_runtime()
        write(OUT/'restoration.json',dict(sharedRendererUnchanged=True,isolatedShaderRestored=SHADER.read_text()==original))
    write(OUT/'completion.json',dict(complete=True))


if __name__ == '__main__':
    main()

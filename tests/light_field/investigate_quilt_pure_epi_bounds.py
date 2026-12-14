"""Isolate missing-slot losses in the frozen pure-EPI quilt benchmark.

Only a new private runtime's selector shader changes. Production and parent
benchmark sources/binaries remain untouched. No timing conclusions are drawn.
"""
import copy
from pathlib import Path
import shutil
import numpy as np

import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import OUT as PARENT, runtime_hashes
from single_view_equal_time import read, write, rgb, sha, IGNORE

BASE = PARENT / '18p409167mm'
OUT = b.ROOT / 'build/lf-quilt-pure-epi-investigation/20261028/controls'
RUNTIME = OUT / 'runtime'
REL_SHADER = 'shaders/ReSTIRPathTracing/LFQuiltDisk.slang'
SHADER = RUNTIME / REL_SHADER
MARKER = '            selected[i] = target(lf, id, view, shear, (start + i) & (offsetCount - 1u));'
HELPER = '''
    // Diagnostic: reproduce the existing same-view Falcor disk address using
    // the same start/slot offset, without consuming any additional random draws.
    uint spatialTarget(LightField lf, uint id, uint offsetIndex)
    {
        uint2 size = lf.tileDim(), pixel = lf.pixel(id);
        float2 p = float2(pixel % size) + trunc(offsets[offsetIndex] * radius);
        if (!all(isfinite(p)) || any(p < 0.f) || any(p >= float2(size))) return 0xffffffffu;
        return lf.targetID((pixel / size) * size + uint2(p), 0);
    }

'''
VARIANTS = {
    'spatial-masked': '''
            // Impose the original pure-EPI availability mask on spatial donors.
            if (selected[i] != 0xffffffffu)
                selected[i] = spatialTarget(lf, id, (start + i) & (offsetCount - 1u));''',
    'epi-fallback': '''
            // Keep every valid angular donor. Fill only out-of-bounds addresses.
            // This never inspects radiance, visibility, or path-shift success.
            if (selected[i] == 0xffffffffu)
                selected[i] = spatialTarget(lf, id, (start + i) & (offsetCount - 1u));''',
}


def prepare():
    original = (PARENT / 'runtime' / REL_SHADER).read_text()
    assert original.count(MARKER) == 1
    variants = {'original': original}
    for name, patch in VARIANTS.items():
        variants[name] = original.replace('    void select(', HELPER + '    void select(').replace(MARKER, MARKER + patch)
    if not (OUT / 'manifest.json').exists():
        assert not OUT.exists()
        assert shutil.disk_usage(PARENT).free > 12 * 2**30
        OUT.mkdir(parents=True)
        parent_hashes = runtime_hashes(PARENT / 'runtime')
        assert parent_hashes == read(PARENT / 'manifest.json')['runtimeHashes']
        shutil.copytree(PARENT / 'runtime', RUNTIME, ignore=IGNORE)
        assert runtime_hashes(RUNTIME) == parent_hashes
        for name in ('worker.py', 'cornell_box.pyscene', 'calibration.json', 'native-device-camera.json'):
            shutil.copy2(BASE / name, OUT / name)
        shutil.copy2(Path(__file__), OUT / 'controller.py')
        for name, source in variants.items(): (OUT / (name + '.slang')).write_text(source)
        write(OUT / 'manifest.json', dict(parent=str(BASE), runtimeHashes=parent_hashes,
            controllerHash=sha(Path(__file__)), inputHashes={name: sha(OUT / name) for name in
                ('worker.py', 'cornell_box.pyscene', 'calibration.json', 'native-device-camera.json')},
            parentReferenceHash=sha(BASE / 'reference.exr'), seeds=b.SEEDS,
            protocol='32/66 views; six fixed slots; all settings and seeds match the original 18.409167mm campaign. '
                'Two complementary interventions: spatial masked by original pure-EPI bounds; pure EPI with '
                'same-view disk fallback only for out-of-bounds slots. No refill based on transport success. '
                'Three strict reduced-resolution validation seeds, eight native paired quality seeds, '
                'one native diagnostic seed per control. Verify source IDs exactly against parent captures. '
                'Verify unmodified private-runtime renders bitwise against parent at both view counts. '
                'These controls diagnose causes; they are not production edits or equal-time comparisons.'))
    manifest = read(OUT / 'manifest.json')
    assert manifest['controllerHash'] == sha(Path(__file__))
    return manifest, variants


class Control(b.Campaign):
    def __init__(self, manifest, variants):
        self.out, self.manifest, self.variants = OUT, manifest, variants
        self.variant = 'original'

    def check_runtime(self):
        expected = dict(self.manifest['runtimeHashes'])
        assert SHADER.read_text() == self.variants[self.variant]
        expected[str(Path(REL_SHADER))] = sha(SHADER)
        assert runtime_hashes(RUNTIME) == expected
        for name, digest in self.manifest['inputHashes'].items(): assert sha(OUT / name) == digest
        assert sha(BASE / 'reference.exr') == self.manifest['parentReferenceHash']

    def cfg(self, count, phase, seeds=None, small=False):
        cfg = copy.deepcopy(read(BASE / f'quality/epi{count}/settings.json'))
        cfg.update(phase=phase, arm=f'{self.variant}{count}', seeds=b.SEEDS if seeds is None else seeds,
            dimensions=[352,192] if small else [4092,4092], scene=str(OUT / 'cornell_box.pyscene'))
        cfg['options']['lightFieldOptions'].update(calibrationProfile=str(OUT / 'calibration.json'),
            validateTransport=phase=='validation', neighborDiagnosticSamples=4096 if phase=='diagnostics' else 0,
            measureReuseSuccess=phase=='diagnostics')
        return cfg

    def verify_ids(self, folder, count):
        row = read(folder / 'samples.json')[0]
        meta = row['neighbors']; assert meta['slots'] == 6 and meta['rounds'] == 1
        ids = np.fromfile(folder / 'neighbors-00.u32', dtype='<u4').reshape(meta['sampleCount'], 6)
        original = np.fromfile(BASE / f'diagnostics/epi{count}/neighbors-00.u32', dtype='<u4').reshape(ids.shape)
        spatial = np.fromfile(BASE / 'diagnostics/spatial/neighbors-00.u32', dtype='<u4').reshape(ids.shape)
        expected = np.where(original != meta['invalidId'], spatial, meta['invalidId']) if self.variant == 'spatial-masked' else np.where(original != meta['invalidId'], original, spatial)
        assert np.array_equal(ids, expected), self.variant
        s = row['statistics']
        assert s['neighborProposalSlots'] == 6 * 4092**2 and s['temporalDomains'] == 0
        return dict(exactAddressMatch=True, samples=meta['sampleCount'], statistics=s,
            originalMissingSampleFraction=float((original == meta['invalidId']).mean()),
            remainingMissingSampleFraction=float((ids == meta['invalidId']).mean()))


def main():
    manifest, variants = prepare()
    campaign = Control(manifest, variants)
    previous_deploy = b.DEPLOY
    b.DEPLOY = RUNTIME
    checks, scores, diagnostics = {}, {}, {}
    try:
        SHADER.write_text(variants['original'])
        for count in (32,66):
            folder = campaign.launch(f'identity/epi{count}', campaign.cfg(count, 'quality', b.SEEDS[:1]))
            sample = read(folder / 'samples.json')[0]
            parent = BASE / f'quality/epi{count}'
            assert np.array_equal(rgb(folder / sample['image']), rgb(parent / read(parent / 'samples.json')[0]['image']))
        write(OUT / 'identity.json', dict(bitwiseEqual=True, viewCounts=[32,66]))
        reference = rgb(BASE / 'reference.exr').astype('f8')
        epsilon = read(BASE / 'reference.json')['epsilon']
        for variant in VARIANTS:
            campaign.variant = variant
            SHADER.write_text(variants[variant])
            for count in (32,66):
                arm = f'{variant}{count}'
                f = campaign.launch('validation/'+arm, campaign.cfg(count, 'validation', [713,714,715], True))
                checks[arm] = read(f/'samples.json')
                for row in checks[arm]:
                    s = row['statistics']
                    assert s['reuseInverseTests'] > 0 and all(s[k] == 0 for k in b.FAILURES), (arm,s)
                f = campaign.launch('quality/'+arm, campaign.cfg(count, 'quality'))
                rows=[]
                for row in read(f/'samples.json'):
                    path=f/row['image']; error=rgb(path).astype('f8')-reference
                    rows.append(dict(seed=row['seed'], image=str(path.relative_to(OUT)),sha256=sha(path),
                        mse=float(np.mean(error*error)), **b.score_error(error,reference,epsilon)))
                scores[arm]=rows; write(OUT/'metrics.json',scores)
                f = campaign.launch('diagnostics/'+arm, campaign.cfg(count,'diagnostics',b.SEEDS[:1]))
                diagnostics[arm]=campaign.verify_ids(f,count)
                write(OUT/'diagnostics.json',diagnostics)
        write(OUT/'validation.json',checks)
        parent=read(BASE/'quality-metrics.json')
        existing={a: v['samples'] for a,v in parent.items()}
        all_scores={**existing,**scores}
        bs=np.random.default_rng(20261028).integers(0,8,(20000,8))
        ratios={}
        for arm, rows in scores.items():
            ratios[arm]={}
            count=32 if arm.endswith('32') else 66
            for base in ('spatial', f'epi{count}'):
                x=np.array([r['mse'] for r in rows]); y=np.array([r['mse'] for r in all_scores[base]])
                ratios[arm][base]=dict(ratio=float(x.mean()/y.mean()),
                    ci95=np.percentile(x[bs].mean(1)/y[bs].mean(1),[2.5,97.5]).tolist(),seedsWon=int((x<y).sum()))
        write(OUT/'comparisons.json',ratios)
    finally:
        SHADER.write_text(variants['original'])
        b.DEPLOY=previous_deploy
        assert runtime_hashes(PARENT/'runtime') == manifest['runtimeHashes']
        write(OUT/'restoration.json',dict(parentRuntimeUnchanged=True,privateShaderRestored=True))
    write(OUT/'completion.json',dict(complete=True,newQualityImages=32,strictValidationPassed=True,
        nativeSourceIDsMatchExpected=True,noProductionChanges=True))
    print(ratios,flush=True)


if __name__ == '__main__': main()

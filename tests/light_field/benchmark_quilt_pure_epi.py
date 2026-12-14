"""Freeze and run the preregistered six-slot quilt sampler comparison.

Use the analysis Python with numpy/OpenEXR. Completed workers are audited on
resume; incomplete workers stop the campaign and are retained for investigation.
"""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil

import numpy as np

import benchmark_quilt_view_ablation as b
from single_view_equal_time import read, write, sha, rgb, files, IGNORE

OUT = b.ROOT / 'build/lf-quilt-pure-epi/20261027'
RUNTIME = OUT / 'runtime'
BASE = b.ROOT / 'build/lf-quilt-view-ablation/20261022'
ARMS = ['spatial', 'disk8', 'epi8', 'disk32', 'epi32', 'disk66', 'epi66']
SPACINGS = {'5mm': .005, '18p409167mm': .018409167}


def runtime_hashes(root):
    return {str(p.relative_to(root)): sha(p) for p in files(root)
            if p.suffix.lower() in ('.exe', '.dll', '.slang', '.slangh', '.json')}


def prepare():
    if (OUT / 'manifest.json').exists():
        manifest = read(OUT / 'manifest.json')
        assert manifest['controllerHash'] == sha(Path(__file__)), 'Controller changed after freeze'
        assert runtime_hashes(RUNTIME) == manifest['runtimeHashes']
        return manifest
    assert shutil.disk_usage(OUT).free > 30 * 2**30
    provenance = b.provenance()  # Verify source/deployed shader equality before freezing.
    shutil.copytree(b.DEPLOY, RUNTIME, ignore=IGNORE)
    assert b.provenance() == provenance
    for folder in ('Source/Modules/ReSTIRPathTracing', 'Source/RenderPasses/PathTracer'):
        shutil.copytree(b.ROOT / folder, OUT / 'source' / folder)
    shutil.copy2(Path(__file__), OUT / 'controller.py')
    shutil.copy2(b.ROOT / 'docs/light_field/QUILT_PURE_EPI_BENCHMARK.md', OUT / 'protocol.md')
    worker = b.WORKER.read_text()
    marker = "            row['neighbors'] = renderer.writeLightFieldNeighborSelections(str(out / f'neighbors-{i:02d}.u32'))"
    assert worker.count(marker) == 1
    cleanup = '''
            discarded = []
            for suffix in ('.reservoirs.bin', '.primary-emission.f32'):
                sidecar = (out / (f'neighbors-{i:02d}.u32' + suffix)).resolve()
                assert sidecar.is_relative_to(out.resolve())
                if sidecar.exists():
                    discarded.append(dict(path=sidecar.name, bytes=sidecar.stat().st_size))
                    sidecar.unlink()
            save(f'discarded-sidecars-{i:02d}.json', discarded)
'''
    worker = worker.replace(marker, marker + cleanup)
    # Same worker supports the small before/after interlaced regression only.
    worker = worker.replace("assert cfg['options']['lightFieldOptions']['representation'] == 'Quilt'",
                            "assert cfg['options']['lightFieldOptions']['representation'] in ('Quilt', 'DirectInterlaced')")
    for label, spacing in SPACINGS.items():
        folder = OUT / label
        folder.mkdir()
        (folder / 'worker.py').write_text(worker)
        shutil.copy2(BASE / 'cornell_box.pyscene', folder / 'cornell_box.pyscene')
        profile = read(BASE / 'calibration.json')
        profile['camera']['viewSpacing'] = spacing
        profile['camera']['totalBaseline'] = 66 * spacing
        profile['profileId'] += '-pure-epi-' + label
        profile.pop('integrity', None)
        write(folder / 'calibration.json', profile)
    manifest = dict(createdUTC=datetime.now(timezone.utc).isoformat(),
        controllerHash=sha(Path(__file__)), rendererHashes=provenance,
        runtimeHashes=runtime_hashes(RUNTIME), arms=ARMS, spacings=SPACINGS,
        seeds=b.SEEDS, frozenRuntime=str(RUNTIME), primaryEmissionSeparated=True,
        inputHashes={str(p.relative_to(OUT)): sha(p) for label in SPACINGS
            for p in (OUT / label).iterdir() if p.is_file()})
    write(OUT / 'manifest.json', manifest)
    return manifest


class Experiment(b.Campaign):
    def __init__(self, label, manifest):
        self.out = OUT / label
        self.manifest = manifest
        self.expected_runtime = manifest['runtimeHashes']

    def check_runtime(self):
        assert runtime_hashes(b.DEPLOY) == self.expected_runtime, 'Frozen runtime changed'
        for rel, digest in self.manifest['inputHashes'].items():
            assert sha(OUT / rel) == digest, rel

    def cfg(self, arm, phase, spp=1, seeds=None, small=False):
        base_arm = 'pt' if arm == 'pt' else ('quilt1' if arm == 'spatial' else 'quilt' + arm.lstrip('diskepi'))
        cfg = super().cfg(base_arm, phase, spp, seeds, small)
        cfg['arm'] = arm
        cfg['options']['lightFieldOptions'].update(separatePrimaryEmission=True, quiltPureEPI=arm.startswith('epi'))
        cfg['options']['reSTIRPathTracingOptions']['temporalUpdateForDynamicScene'] = False
        return cfg

    def validate(self):
        checks = []
        for arm in ARMS:
            f = self.launch('validation/' + arm, self.cfg(arm, 'validation', seeds=[713, 714, 715], small=True))
            rows = read(f / 'samples.json')
            for row in rows:
                s = row['statistics']
                rgb(f / row['image'], [352, 192])
                assert s['reuseInverseTests'] > 0 and s['temporalDomains'] == 0
                assert all(s[k] == 0 for k in b.FAILURES), (arm, row['seed'], {k: s[k] for k in b.FAILURES})
            checks.append(dict(arm=arm, strictTransportPassed=True, samples=rows))
        write(self.out / 'validation.json', checks)

    def measure(self):
        for repetition in range(3):
            for arm in ARMS[repetition:] + ARMS[:repetition]:
                self.launch(f'timing/{arm}/{repetition}', self.cfg(arm, 'timing', seeds=[]))
        timings = {a: b.summarize([read(self.out / f'timing/{a}/{i}/timing.json')['samplesMs']
                                  for i in range(3)]) for a in ARMS}
        write(self.out / 'timings.json', timings)
        return timings

    def diagnostics(self):
        results = {}
        for arm in ARMS:
            f = self.launch('diagnostics/' + arm, self.cfg(arm, 'diagnostics', seeds=b.SEEDS[:3]))
            samples = []
            for i, row in enumerate(read(f / 'samples.json')):
                meta = row['neighbors']
                assert meta['slots'] == 6 and meta['rounds'] == 1
                ids = np.fromfile(f / f'neighbors-{i:02d}.u32', dtype='<u4').reshape(meta['sampleCount'], 6)
                valid = ids != meta['invalidId']
                assert np.all(ids[valid] < 4092**2)
                target = np.arange(meta['sampleCount'], dtype='i8') * meta['sampleStride']
                own = (5 - (target // 4092) // 682) * 11 + target % 4092 // 372
                q = np.where(valid, ids, 0).astype('i8')
                views = (5 - (q // 4092) // 682) * 11 + q % 4092 // 372
                count = 1 if arm == 'spatial' else int(arm.lstrip('diskepi'))
                first = np.clip(own - count // 2, 0, 66 - count)
                assert np.all(((views >= first[:, None]) & (views < first[:, None] + count))[valid])
                dy = q // 4092 % 682 - (target // 4092 % 682)[:, None]
                if arm.startswith('epi'):
                    assert np.all(dy[valid] == 0) and np.all((views != own[:, None])[valid])
                else:
                    assert np.all(abs(dy[valid]) <= 10)
                duplicate = np.zeros(ids.shape, bool)
                for j in range(1, 6):
                    duplicate[:, j] = valid[:, j] & np.any(ids[:, j, None] == ids[:, :j], axis=1)
                assert row['statistics']['temporalDomains'] == 0
                samples.append(dict(seed=row['seed'], validFraction=float(valid.mean()),
                    duplicateFraction=float(duplicate.mean()), selfFraction=float(((ids == target[:, None]) & valid).mean()),
                    sameViewFraction=float(((views == own[:, None]) & valid).mean()),
                    meanAbsViewOffset=float(abs(views - own[:, None])[valid].mean()), statistics=row['statistics']))
            results[arm] = samples
        write(self.out / 'diagnostics.json', results)

    def score(self, reference, epsilon):
        results = {}
        non_emitter = reference.max(axis=2) <= 20
        for arm in ARMS:
            samples = []
            folder = self.out / 'quality' / arm
            for row in read(folder / 'samples.json'):
                path = folder / row['image']
                error = rgb(path, [4092, 4092]).astype('f8') - reference
                sq = np.mean(error * error, axis=2)
                score = b.score_error(error, reference, epsilon)
                samples.append(dict(seed=row['seed'], image=str(path.relative_to(self.out)), sha256=sha(path),
                    mse=float(sq.mean()), nonEmitterMSE=float(sq[non_emitter].mean()), **score))
            results[arm] = dict(samples=samples, RMSE=float(np.mean([x['RMSE'] for x in samples])),
                relRMSE=float(np.mean([x['relRMSE'] for x in samples])),
                perViewRMSE=np.mean([x['perViewRMSE'] for x in samples], axis=0).tolist())
            self.progress('Scored ' + self.out.name + '/' + arm)
        write(self.out / 'quality-metrics.json', results)
        return results

    def run(self):
        self.validate()
        timings = self.measure()
        for arm in ARMS:
            self.launch('quality/' + arm, self.cfg(arm, 'quality'))
        batches = 2
        while True:
            reference, epsilon, noise = self.reference(batches)
            results = self.score(reference, epsilon)
            fractions = {k: noise[k] / min(r[k] for r in results.values()) for k in ('RMSE', 'relRMSE')}
            passed = all(x <= .05 for x in fractions.values())
            write(self.out / 'reference-noise-check.json', dict(spp=2048*batches, fractions=fractions, passed=passed))
            if passed: break
            batches *= 2
            assert batches <= 32
        del reference
        self.diagnostics()
        bs = np.random.default_rng(20261027).integers(0, 8, size=(20000, 8))
        comparisons = {}
        pairs = [(a, 'spatial') for a in ARMS[1:]] + [(f'epi{n}', f'disk{n}') for n in (8, 32, 66)]
        for a, baseline in pairs:
            entry = {}
            for metric in ('mse', 'nonEmitterMSE'):
                x = np.array([s[metric] for s in results[a]['samples']])
                y = np.array([s[metric] for s in results[baseline]['samples']])
                ratio = float(x.mean()/y.mean())
                entry[metric] = dict(ratio=ratio, ci95=np.percentile(x[bs].mean(1)/y[bs].mean(1), [2.5,97.5]).tolist(),
                    seedsWon=int((x < y).sum()), timeMSEProxyRatio=ratio*timings[a]['medianMs']/timings[baseline]['medianMs'])
            entry['viewsWon'] = int(np.sum(np.array(results[a]['perViewRMSE']) < results[baseline]['perViewRMSE']))
            comparisons[a+'/'+baseline] = entry
        write(self.out / 'paired-comparisons.json', comparisons)
        self.check_runtime()
        write(self.out / 'completion.json', dict(complete=True, strictTransportPassed=True,
            primaryEmissionSeparated=True, images=56, referenceSPP=2048*batches, frozenRuntime=True))
        self.progress(self.out.name + ' comparison complete')


def regression(manifest):
    """Identical default configurations against the frozen pre-edit renderer."""
    campaign = Experiment('5mm', manifest)
    old = OUT / 'before/runtime'
    old_hashes = runtime_hashes(old)
    pairs = []
    for mode in ('disk', 'interlaced'):
        cfg = campaign.cfg('disk8', 'quality', seeds=[713, 714, 715], small=True)
        cfg['options']['lightFieldOptions'].pop('quiltPureEPI')
        if mode == 'interlaced':
            cfg['options']['lightFieldOptions'].update(representation='DirectInterlaced', neighbors='SpatialOnly',
                spatialNeighbors=6, quiltViewCount=0)
        folders = []
        for name, runtime, hashes in [('before', old, old_hashes), ('after', RUNTIME, manifest['runtimeHashes'])]:
            b.DEPLOY = runtime
            campaign.expected_runtime = hashes
            folders.append(campaign.launch('regression/'+mode+'/'+name, copy.deepcopy(cfg)))
        for a, c in zip(read(folders[0]/'samples.json'), read(folders[1]/'samples.json')):
            x, y = rgb(folders[0]/a['image']), rgb(folders[1]/c['image'])
            assert np.array_equal(x, y), (mode, a['seed'], float(abs(x-y).max()))
        pairs.append(dict(mode=mode, bitwiseEqual=True, seeds=cfg['seeds']))
    b.DEPLOY = RUNTIME
    write(OUT/'regression.json', pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare', 'regression', 'validate', 'run'], default='run')
    args = parser.parse_args()
    manifest = prepare()
    b.DEPLOY = RUNTIME
    if args.stage == 'prepare': pass
    elif args.stage == 'regression': regression(manifest)
    else:
        if args.stage == 'run': regression(manifest)
        for label in SPACINGS:
            getattr(Experiment(label, manifest), 'validate' if args.stage == 'validate' else 'run')()
        if args.stage == 'run': write(OUT/'completion.json', dict(complete=True, spacings=list(SPACINGS), arms=ARMS))

"""Repeat the four-arm quilt control at 18.409167 mm adjacent-view spacing.

Uses the existing renderer and frozen render worker. Only camera spacing changes
from the emission-separated 5 mm control. All images and timings are fresh.
"""
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil

import numpy as np

from benchmark_quilt_view_ablation import Campaign, ROOT, SEEDS, FAILURES, summarize, score_error
from single_view_equal_time import read, write, rgb, sha

BASE = ROOT / 'build/lf-quilt-view-ablation/20261022'
OLD = ROOT / 'build/lf-quilt-one-view-control/20261022'
OUT = ROOT / 'build/lf-quilt-view-ablation/20261022-18p409167mm'
ARMS = ['quilt1', 'quilt8', 'quilt32', 'quilt66']
SPACING = 0.018409167


class WideQuiltCampaign(Campaign):
    def __init__(self):
        super().__init__(BASE)
        original_manifest = copy.deepcopy(self.manifest)
        self.out = OUT
        if not (OUT / 'manifest.json').exists():
            assert not OUT.exists(), 'Incomplete preparation retained; inspect before resuming'
            assert shutil.disk_usage(BASE).free > 15 * 2**30
            OUT.mkdir()
            for name in ('worker.py', 'cornell_box.pyscene', 'native-device-camera.json'):
                shutil.copy2(BASE / name, OUT / name)
            profile = read(BASE / 'calibration.json')
            profile['camera']['viewSpacing'] = SPACING
            profile['camera']['totalBaseline'] = 66 * SPACING
            profile['profileId'] += '-quilt-spacing-18p409167mm'
            profile['provenance'].update(originalProfileSHA256=sha(BASE / 'calibration.json'),
                note='Quilt spacing-only ablation; original view order and all other rendering inputs retained.')
            profile.pop('integrity', None)  # Do not retain a stale source-profile digest.
            write(OUT / 'calibration.json', profile)
            diagnostic_root = OUT / 'diagnostics'
            diagnostic_root.mkdir()
            shutil.copy2(BASE / 'native-device-camera.json', diagnostic_root / 'native-device-camera.json')
            worker = (OUT / 'worker.py').read_text()
            marker = "            row['neighbors'] = renderer.writeLightFieldNeighborSelections(str(out / f'neighbors-{i:02d}.u32'))"
            assert worker.count(marker) == 1
            cleanup = """
            discarded = []
            for suffix in ('.reservoirs.bin', '.primary-emission.f32'):
                sidecar = (out / (f'neighbors-{i:02d}.u32' + suffix)).resolve()
                assert sidecar.is_relative_to(out.resolve())
                if sidecar.exists():
                    discarded.append(dict(path=sidecar.name, bytes=sidecar.stat().st_size,
                        reason='Unneeded full-buffer readback; neighbor addresses and statistics retained'))
            save(f'discarded-sidecars-{i:02d}.json', discarded)
            for item in discarded:
                (out / item['path']).unlink()
"""
            (diagnostic_root / 'worker.py').write_text(worker.replace(marker, marker + cleanup))
            shutil.copy2(Path(__file__), OUT / 'controller.py')
            self.manifest = dict(original_manifest, status='prepared',
                createdUTC=datetime.now(timezone.utc).isoformat(), views=[1, 8, 32, 66],
                parent=str(OLD), primaryEmissionSeparated=True, spacingMeters=SPACING,
                discreteCameraSpanMeters=65 * SPACING, nominalProfileBaselineMeters=66 * SPACING,
                referenceInitialSPP=4096)
            self.manifest['inputHashes'] = {name: sha(OUT / name) for name in (
                'worker.py', 'cornell_box.pyscene', 'calibration.json', 'diagnostics/worker.py', 'controller.py')}
            write(OUT / 'manifest.json', self.manifest)
            write(OUT / 'protocol.json', dict(views=[1, 8, 32, 66], renderedViews=66,
                dimensions=[4092, 4092], tileDimensions=[372, 682], radiusPixels=10, proposals=6,
                seeds=SEEDS, spacingMeters=SPACING, discreteSpanMeters=65 * SPACING,
                reverseViews=profile['optics']['reverseViews'], convergenceDistanceMeters=1.2,
                primaryEmissionSeparated=True, directLightReuse=True, temporalReuse=False,
                change='Only camera spacing and dependent baseline metadata change from the 5 mm control.',
                quality='Eight fresh paired seeds per arm; RGB/relative RMSE and per-view errors against a fresh PT reference.',
                timing='Three rotated processes per arm; 2 s preconditioning, 24 warmups, 16 fenced frames; captures/profiler/statistics excluded.',
                reference='Start at 4096 spp from independent equal-SPP halves; double until noise/error <=5% in RGB and relative RMSE.',
                diagnostics='Three native seeds per arm; selected addresses/counters retained, full reservoir/emission sidecars discarded.',
                rendererHashes=self.manifest['rendererHashes']))
        self.manifest = read(OUT / 'manifest.json')
        assert self.manifest['rendererHashes'] == original_manifest['rendererHashes']
        assert sha(Path(__file__)) == self.manifest['inputHashes']['controller.py']
        self.check_runtime()

    def check_runtime(self):
        super().check_runtime()
        if self.out == OUT and 'inputHashes' in self.manifest:
            for name, digest in self.manifest['inputHashes'].items():
                assert sha(OUT / name) == digest, name

    def cfg(self, arm, phase, spp=1, seeds=None, small=False):
        c = super().cfg(arm, phase, spp, seeds, small)
        c['options']['lightFieldOptions']['separatePrimaryEmission'] = True
        return c

    def validate(self):
        checks = []
        for arm in ARMS:
            f = self.launch('validation/' + arm, self.cfg(arm, 'validation', seeds=[713, 714, 715], small=True))
            tests = []
            for row in read(f / 'samples.json'):
                s = row['statistics']
                assert all(s[k] == 0 for k in FAILURES), (arm, row['seed'], s)
                assert s['reuseInverseTests'] > 0 and s['temporalDomains'] == 0
                rgb(f / row['image'], [352, 192])
                tests.append(dict(seed=row['seed'], identityTests=s['identityTests'],
                    reuseInverseTests=s['reuseInverseTests'], failures={k: s[k] for k in FAILURES}))
            checks.append(dict(arm=arm, passed=True, tests=tests))
        write(OUT / 'validation.json', dict(passed=True, checks=checks))

    def measure(self):
        for repetition in range(3):
            for arm in ARMS[repetition:] + ARMS[:repetition]:
                self.launch(f'timing/{arm}/{repetition}', self.cfg(arm, 'timing', seeds=[]))
        result = {}
        for arm in ARMS:
            runs = [read(OUT / f'timing/{arm}/{i}/timing.json') for i in range(3)]
            assert all(len(r['samplesMs']) == 16 and not r['statisticsReadback'] for r in runs)
            result[arm] = summarize([r['samplesMs'] for r in runs])
        write(OUT / 'timings.json', result)

    def diagnostics(self):
        # Same original render worker plus post-export removal of unused sidecars.
        exporter = copy.copy(self)
        exporter.out = OUT / 'diagnostics'
        result = {}
        for arm in ARMS:
            f = exporter.launch(arm, self.cfg(arm, 'diagnostics', seeds=SEEDS[:3]))
            rows = []
            for i, row in enumerate(read(f / 'samples.json')):
                meta = row['neighbors']
                assert meta['slots'] == 6 and meta['rounds'] == 1
                ids = np.fromfile(f / f'neighbors-{i:02d}.u32', dtype='<u4').reshape(meta['sampleCount'], 6)
                valid = ids != meta['invalidId']
                assert np.all(ids[valid] < 4092**2)
                target = np.arange(meta['sampleCount']) * meta['sampleStride']
                own = (5 - (target // 4092) // 682) * 11 + (target % 4092) // 372
                q = np.where(valid, ids, 0).astype('i8')
                views = (5 - (q // 4092) // 682) * 11 + (q % 4092) // 372
                n = int(arm[5:])
                first = np.clip(own.astype('i8') - n // 2, 0, 66 - n)
                assert np.all(((views >= first[:, None]) & (views < first[:, None] + n))[valid])
                dy = q // 4092 % 682 - (target // 4092 % 682)[:, None]
                assert np.all(abs(dy[valid]) <= 10)
                if n == 1:
                    assert np.all((views == own[:, None])[valid])
                    dx = q % 4092 - (target % 4092)[:, None]
                    assert np.all((dx * dx + dy * dy)[valid] <= 100)
                s = row['statistics']
                assert s['temporalDomains'] == 0 and s['reuseSuccessMeasured']
                rows.append(dict(seed=row['seed'], sampledTargets=meta['sampleCount'],
                    sampledValidFraction=float(valid.mean()),
                    sampledMeanAbsViewOffset=float(abs(views - own[:, None])[valid].mean()),
                    sampledSelfFraction=float(((ids == target[:, None]) & valid).mean()),
                    sampledSameViewFraction=float((views == own[:, None])[valid].mean()),
                    statistics=s))
            result[arm] = rows
        self.check_runtime()
        write(OUT / 'diagnostics.json', result)

    def quality(self):
        for arm in ARMS:
            self.launch('quality/' + arm, self.cfg(arm, 'quality'))

    def score_regions(self, reference, epsilon):
        # Stream images; do not retain all 32 full quilts in memory.
        emitter = reference.max(axis=2) > 20
        masks = {'all': np.ones(emitter.shape, bool), 'emitter': emitter, 'non_emitter': ~emitter}
        write(OUT / 'masks.json', {k: dict(pixels=int(m.sum()), fraction=float(m.mean())) for k, m in masks.items()})
        results = {}
        for arm in ARMS:
            samples = []
            folder = OUT / 'quality' / arm
            for row in read(folder / 'samples.json'):
                path = folder / row['image']
                error = rgb(path, [4092, 4092]).astype('f8') - reference
                sq = np.mean(error * error, axis=2)
                relsq = np.mean((error / (reference + epsilon))**2, axis=2)
                samples.append(dict(seed=row['seed'], image=str(path.relative_to(OUT)), sha256=sha(path),
                    **score_error(error, reference, epsilon),
                    regions={k: dict(mse=float(sq[m].mean()), rmse=float(np.sqrt(sq[m].mean())),
                        relmse=float(relsq[m].mean()), relrmse=float(np.sqrt(relsq[m].mean())),
                        totalSSEShare=float(sq[m].sum() / sq.sum())) for k, m in masks.items()}))
            results[arm] = dict(samples=samples, RMSE=float(np.mean([s['RMSE'] for s in samples])),
                relRMSE=float(np.mean([s['relRMSE'] for s in samples])),
                perViewRMSE=np.mean([s['perViewRMSE'] for s in samples], axis=0).tolist(),
                regions={k: {metric: float(np.mean([s['regions'][k][metric] for s in samples]))
                    for metric in ('mse', 'rmse', 'relmse', 'relrmse', 'totalSSEShare')} for k in masks})
        write(OUT / 'quality-metrics.json', results)
        return results

    def run(self):
        self.validate()
        self.measure()
        self.quality()
        batches = 2
        while True:
            reference, epsilon, noise = self.reference(batches)
            scores = self.score_regions(reference, epsilon)
            fractions = {k: noise[k] / min(s[k] for s in scores.values()) for k in ('RMSE', 'relRMSE')}
            passed = all(v <= .05 for v in fractions.values())
            write(OUT / 'reference-noise-check.json', dict(spp=2048 * batches, fractions=fractions, passed=passed))
            if passed:
                break
            batches *= 2
            assert batches <= 32, 'Reference convergence needs investigation'
            self.progress('Extending fresh reference: noise/error ' + str(fractions))
        del reference
        self.diagnostics()
        rng = np.random.default_rng(20261023)
        bs = rng.integers(0, 8, size=(20000, 8))
        pairs = {}
        for arm in ARMS[1:]:
            pairs[arm + '/quilt1'] = {}
            for region in ('all', 'emitter', 'non_emitter'):
                x = np.array([s['regions'][region]['mse'] for s in scores[arm]['samples']])
                y = np.array([s['regions'][region]['mse'] for s in scores['quilt1']['samples']])
                ratios = x[bs].mean(axis=1) / y[bs].mean(axis=1)
                pairs[arm + '/quilt1'][region] = dict(mseRatio=float(x.mean() / y.mean()),
                    ci95=np.percentile(ratios, [2.5, 97.5]).tolist(), seedsWon=int((x < y).sum()))
        write(OUT / 'paired-comparisons.json', pairs)
        self.check_runtime()
        self.manifest.update(status='complete', completedUTC=datetime.now(timezone.utc).isoformat())
        write(OUT / 'manifest.json', self.manifest)
        write(OUT / 'completion.json', dict(complete=True, rendererUnchanged=True, newQualityImages=32,
            referenceSPP=2048 * batches, strictTransportPassed=True, neighborhoodWindowsVerified=True))
        self.progress('18.409167 mm quilt rendering and scoring complete')
        print({a: dict(RMSE=scores[a]['RMSE'], relRMSE=scores[a]['relRMSE'],
            ms=read(OUT / 'timings.json')[a]['medianMs']) for a in ARMS}, flush=True)
        print(pairs, flush=True)


if __name__ == '__main__':
    WideQuiltCampaign().run()

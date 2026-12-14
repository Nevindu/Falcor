"""Validate all-in-bounds Pure EPI selection, without running a quality benchmark.

Run prepare before editing/building, freeze after building, then run. Frozen
runtimes and completed results are retained; incomplete workers are not replaced.
"""
import argparse
import copy
from pathlib import Path
import shutil

import numpy as np
import benchmark_quilt_view_ablation as b
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, rgb, sha, IGNORE

PARENT = b.ROOT / 'build/lf-quilt-pure-epi/20261027/18p409167mm'
DEFAULT_OUT = b.ROOT / 'build/lf-quilt-inbounds-epi/20261028'
SOURCES = [
    'Source/Modules/ReSTIRPathTracing/LFQuiltDisk.slang',
    'Source/Modules/ReSTIRPathTracing/LightField.cpp',
    'Source/Modules/ReSTIRPathTracing/LightField.h',
    'Source/RenderPasses/PathTracer/PathTracer.cpp',
    'Source/Tools/FalcorTest/Tests/Rendering/LFQuiltDiskTests.cpp',
    'Source/Tools/FalcorTest/Tests/Rendering/LFQuiltDiskTests.cs.slang',
    'docs/light_field/QUILT_PURE_EPI_BENCHMARK.md',
    'docs/light_field/CONFIGURATION.md',
]


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    for rel in SOURCES:
        dest = out / 'before' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(b.ROOT / rel, dest)
    shutil.copytree(b.DEPLOY, out / 'before/runtime', ignore=IGNORE)
    write(out / 'before.json', dict(runtimeHashes=runtime_hashes(out / 'before/runtime'),
          sourceHashes={p: sha(b.ROOT / p) for p in SOURCES}))


def freeze(out):
    assert not (out / 'manifest.json').exists()
    before = read(out / 'before.json')
    assert runtime_hashes(out / 'before/runtime') == before['runtimeHashes']
    source = b.ROOT / SOURCES[0]
    assert sha(source) == sha(b.DEPLOY / 'shaders/ReSTIRPathTracing/LFQuiltDisk.slang')
    shutil.copytree(b.DEPLOY, out / 'runtime', ignore=IGNORE)
    for name in ('worker.py', 'cornell_box.pyscene', 'calibration.json'):
        shutil.copy2(PARENT / name, out / name)
    for rel in SOURCES:
        dest = out / 'source' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(b.ROOT / rel, dest)
    write(out / 'manifest.json', dict(before=before['runtimeHashes'],
          after=runtime_hashes(out / 'runtime'), controllerHash=sha(Path(__file__)),
          sourceHashes={p: sha(b.ROOT / p) for p in SOURCES},
          inputs={n: sha(out / n) for n in ('worker.py', 'cornell_box.pyscene', 'calibration.json')}))


class Checks(b.Campaign):
    def __init__(self, out):
        self.out = out
        self.manifest = read(out / 'manifest.json')
        assert self.manifest['controllerHash'] == sha(Path(__file__))
        self.version = 'after'

    def check_runtime(self):
        assert runtime_hashes(b.DEPLOY) == self.manifest[self.version]
        for name, digest in self.manifest['inputs'].items():
            assert sha(self.out / name) == digest

    def cfg(self, count, phase, small=True):
        cfg = copy.deepcopy(read(PARENT / 'quality/epi8/settings.json'))
        cfg.update(arm='epi-all-inbounds', phase=phase, seeds=[713, 714, 715] if small else [b.SEEDS[0]],
                   scene=str(self.out / 'cornell_box.pyscene'), dimensions=[352, 192] if small else [4092, 4092])
        cfg['options']['lightFieldOptions'].update(calibrationProfile=str(self.out / 'calibration.json'),
            quiltViewCount=count, validateTransport=phase == 'validation',
            neighborDiagnosticSamples=4096 if phase == 'diagnostics' else 0,
            measureReuseSuccess=phase == 'diagnostics')
        assert cfg['options']['lightFieldOptions']['separatePrimaryEmission']
        return cfg


def compare_images(a, z):
    for x, y in zip(read(a / 'samples.json'), read(z / 'samples.json')):
        assert np.array_equal(rgb(a / x['image']), rgb(z / y['image']))


def run(out):
    c = Checks(out)
    regression = []
    for mode in ('disk', 'interlaced'):
        cfg = c.cfg(8, 'quality')
        cfg['options']['lightFieldOptions']['quiltPureEPI'] = False
        if mode == 'interlaced':
            cfg['options']['lightFieldOptions'].update(representation='DirectInterlaced',
                neighbors='SpatialOnly', quiltViewCount=0, spatialNeighbors=6)
        folders = []
        for version, runtime in [('before', out / 'before/runtime'), ('after', out / 'runtime')]:
            c.version = version
            b.DEPLOY = runtime
            folders.append(c.launch(f'regression/{mode}/{version}', cfg))
        compare_images(*folders)
        regression.append(dict(mode=mode, bitwiseEqual=True, seeds=cfg['seeds']))
    write(out / 'regression.json', regression)

    b.DEPLOY = out / 'runtime'
    c.version = 'after'
    validations = []
    for count in (0, 1, 8, 66):
        folder = c.launch(f'validation/count{count}', c.cfg(count, 'validation'))
        for row in read(folder / 'samples.json'):
            stats = row['statistics']
            assert stats['reuseInverseTests'] > 0 and stats['temporalDomains'] == 0
            assert all(stats[k] == 0 for k in b.FAILURES), (count, row['seed'], stats)
            rgb(folder / row['image'], [352, 192])
        validations.append(folder)
    for folder in validations[1:]:
        compare_images(validations[0], folder)

    # Native diagnostics confirm all six addresses are valid and distinct when
    # enough views cover the target. Exact interval completeness, including low
    # counts, is tested by the GPU exhaustive-projection unit test.
    diagnostics = {}
    native = []
    for count in (1, 66):
        folder = c.launch(f'diagnostics/count{count}', c.cfg(count, 'diagnostics', False))
        native.append(folder)
        row = read(folder / 'samples.json')[0]
        meta = row['neighbors']
        assert meta['slots'] == 6 and meta['rounds'] == 1
        ids = np.fromfile(folder / 'neighbors-00.u32', dtype='<u4').reshape(meta['sampleCount'], 6)
        valid = ids != meta['invalidId']
        assert np.all(ids[valid] < 4092**2)
        target = np.arange(meta['sampleCount'], dtype='i8') * meta['sampleStride']
        own = (5 - target // 4092 // 682) * 11 + target % 4092 // 372
        q = np.where(valid, ids, 0).astype('i8')
        views = (5 - q // 4092 // 682) * 11 + q % 4092 // 372
        assert np.all((views != own[:, None])[valid])
        assert np.all((q // 4092 % 682 == (target // 4092 % 682)[:, None])[valid])
        for i in range(6):
            for j in range(i):
                assert not np.any(valid[:, i] & valid[:, j] & (views[:, i] == views[:, j]))
        assert not np.any(valid[:, 1:] & ~valid[:, :-1])  # Empty slots only trail.
        stats = row['statistics']
        assert stats['neighborProposalSlots'] == 6 * 4092**2 and stats['temporalDomains'] == 0
        diagnostics[count] = dict(sampledTargets=meta['sampleCount'], duplicateViews=0, sameViewDonors=0,
            validCountHistogram=np.bincount(valid.sum(axis=1), minlength=7).tolist(),
            sampledValidFraction=float(valid.mean()), sixEstimatorSlots=True, statistics=stats)
    # Diagnostic workers export donor IDs and counters, not HDR images. Image
    # parity across ignored counts is covered by the strict validation frames.
    assert (native[0] / 'neighbors-00.u32').read_bytes() == (native[1] / 'neighbors-00.u32').read_bytes()
    write(out / 'diagnostics.json', diagnostics)
    c.check_runtime()
    write(out / 'completion.json', dict(complete=True, strictValidationFrames=12,
          ignoredViewCounts=[0, 1, 8, 66], ignoredViewCountsBitwiseEqual=True,
          nativeDiagnostics=[1, 66], diskAndInterlacedBitwiseUnchanged=True,
          primaryEmissionSeparated=True, sourceMatchesTestedShader=
          sha(b.ROOT / SOURCES[0]) == sha(b.DEPLOY / 'shaders/ReSTIRPathTracing/LFQuiltDisk.slang'),
          note='Correctness verification only; no new quality or timing claims.'))
    print('All-in-bounds Pure EPI integration checks passed.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'freeze', 'run'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    globals()[args.action](args.output.resolve())

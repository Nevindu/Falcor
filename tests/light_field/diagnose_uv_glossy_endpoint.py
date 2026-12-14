"""Controlled UV-grid glossy endpoint-consistency diagnostic; no production edits.

Uses a fresh D: output directory under an allocated diagnostic campaign. Executes
two existing small validation seeds and three existing full-resolution quality
seeds with only the previously tested NEE endpoint patch in a private runtime.
"""
import argparse
import copy
import difflib
import os
import shutil
from pathlib import Path

import numpy as np
import benchmark_textured_cornell_ssa8 as protocol
from benchmark_quilt_pure_epi import runtime_hashes
from single_view_equal_time import read, write, sha, rgb, IGNORE

SOURCE = Path('D:/Falcor9-Benchmarks/cornell-uv-glossy-ssa8-matched-pt/20261109T180552028621Z')
SHIFT = Path('shaders/ReSTIRPathTracing/Shift.slang')
COUNTERS = ['identityTests', 'identityFailures', 'repeatedIdentityFailures',
            'reuseInverseTests', 'reuseInverseFailures', 'reuseIdentityFailures']


def patch_endpoint(text):
    """Match initial emissive NEE direction and visibility, unchanged thresholds."""
    text = 'import Utils.Geometry.GeometryHelpers;\n' + text
    condition = ('rcVertexHitExists && isRcVertexEmissive && isLightPathNEE && '
                 'srcReservoir.pathFlags.lightType() == (uint)LightType::Emissive')
    common = '''        TriangleHit triangle = rcVertexHit.getTriangleHit();
        uint lightIndex = gScene.lightCollection.getTriangleIndex(triangle.instanceID, triangle.primitiveIndex);
        EmissiveTriangle light = gScene.lightCollection.getTriangle(lightIndex, isPrevFrame);
'''
    for needle, assignment in [
        ('    shiftedDisp = rcVertexSd.posW - dstPrimarySd.posW;\n',
         'shiftedDisp = computeRayOrigin(light.getPosition(triangle.getBarycentricWeights()), light.normal) - dstPrimarySd.posW;'),
        ('    float3 shadowDestination = rcVertexHitExists ? rcVertexSd.posW : rcVertexWi;\n',
         'shadowDestination = computeRayOrigin(light.getPosition(triangle.getBarycentricWeights()), light.normal);'),
    ]:
        assert text.count(needle) == 1
        replacement = ('#if USE_LIGHT_FIELD\n    // Match the initial NEE sampler endpoints.\n'
                       f'    if ({condition})\n    {{\n' + common +
                       '        ' + assignment + '\n    }\n#endif\n')
        text = text.replace(needle, needle + replacement)
    return text


class Experiment:
    def __init__(self, out):
        self.out = out
        assert out.drive.upper() == 'D:', 'All new output belongs on D:'
        out.mkdir(parents=True, exist_ok=True)
        if not (out / 'manifest.json').exists():
            assert shutil.disk_usage(out).free > 5 * 2**30, 'Need runtime/captures plus 4GiB reserve'
            original = read(SOURCE / 'manifest.json')['runtimeHashes']
            assert runtime_hashes(SOURCE / 'runtime') == original
            shutil.copytree(SOURCE / 'runtime', out / 'runtime', ignore=IGNORE)
            shutil.copytree(SOURCE / 'scenes', out / 'scenes')
            for name in ['worker.py', 'calibration.json', 'native-device-camera.json']:
                shutil.copy2(SOURCE / name, out / name)
            before = (out / 'runtime' / SHIFT).read_text(encoding='utf8')
            after = patch_endpoint(before)
            (out / 'runtime' / SHIFT).write_text(after, encoding='utf8')
            (out / 'endpoint.patch').write_text(''.join(difflib.unified_diff(
                before.splitlines(True), after.splitlines(True),
                fromfile='original/Shift.slang', tofile='diagnostic/Shift.slang')), encoding='utf8')
            actual = runtime_hashes(out / 'runtime')
            changed = [k for k in original if original[k] != actual.get(k)]
            assert set(actual) == set(original) and changed == [str(SHIFT)]
            write(out / 'plan.json', dict(source=str(SOURCE), kind='controlled endpoint sensitivity',
                material='UV-grid glossy dielectric roughness0.20', schedule='SSA8, one tree, six neighbors',
                decoupledShading=True, temporal=False, validationSeeds=[713, 714],
                qualitySeeds=protocol.SEEDS[:3], dimensions=[4092, 4092],
                change='Match NEE light endpoint for direction and visibility only',
                tolerancesUnchanged=True, nativePTAndReferenceUnchanged=True,
                metrics='Same RGB/Rec709 absolute and relative MSE as source; emission excluded; full-quilt denominator',
                timing='No timing; this is a paired image-impact diagnosis, not a replacement benchmark',
                storage='Private runtime and captures on D; 4GiB minimum reserve before launch'))
            inputs = list((out / 'scenes').rglob('*')) + [out / n for n in
                ['worker.py', 'calibration.json', 'plan.json', 'endpoint.patch']]
            write(out / 'manifest.json', dict(runtimeHashes=actual, originalRuntimeHashes=original,
                changedRuntimeFiles=changed, sourceManifestSHA256=sha(SOURCE / 'manifest.json'),
                controllerSHA256=sha(Path(__file__)), protocolSHA256=sha(Path(protocol.__file__)),
                inputs={str(p.relative_to(out)): sha(p) for p in inputs if p.is_file()}))
            shutil.copy2(__file__, out / Path(__file__).name)
        self.manifest = read(out / 'manifest.json')
        assert self.manifest['controllerSHA256'] == sha(Path(__file__))
        protocol.b.DEPLOY = out / 'runtime'
        (out / 'scratch').mkdir(exist_ok=True)
        os.environ.update(TEMP=str(out / 'scratch'), TMP=str(out / 'scratch'), PYTHONDONTWRITEBYTECODE='1')
        self.check_runtime()

    def check_runtime(self):
        assert runtime_hashes(self.out / 'runtime') == self.manifest['runtimeHashes']
        for name, digest in self.manifest['inputs'].items():
            assert sha(self.out / name) == digest, name

    def progress(self, message):
        print(message, flush=True)
        write(self.out / 'progress.json', dict(message=message))

    def cfg(self, small):
        source = SOURCE / ('validation/SSA/settings.json' if small else 'pilot/SSA/settings.json')
        cfg = copy.deepcopy(read(source))
        cfg['seeds'] = [713, 714] if small else protocol.SEEDS[:3]
        cfg['scene'] = str(self.out / 'scenes/cornell_uv_glossy.pyscene')
        cfg['options']['lightFieldOptions']['calibrationProfile'] = str(self.out / 'calibration.json')
        return cfg

    def launch(self, label, cfg):
        assert shutil.disk_usage(self.out).free > 4 * 2**30, 'D: reserve reached; preserve evidence'
        return protocol.b.Campaign.launch(self, label, cfg)


def load_reference(out):
    level = read(SOURCE / 'reference-level.json')
    ref = np.zeros((4092, 4092, 3), dtype=np.float64)
    inputs = []
    for folders in level['halves']:
        for folder in folders:
            folder = Path(folder)
            row = read(folder / 'reference.json')
            path = folder / row['image']
            ref += rgb(path).astype('f8') * (row['spp'] / level['spp'])
            inputs.append(dict(path=str(path), sha256=sha(path), spp=row['spp']))
    assert sum(r['spp'] for r in inputs) == level['spp']
    maskpath = protocol.ROOT / 'build/lf-quilt-lambertian-support/20261028/analysis/primary-emitter-mask.npz'
    mask = np.load(maskpath)['mask'].reshape(4092, 4092)
    assert np.max(abs(ref[mask] - [85, 60, 20])) < 1e-5
    ref[mask] = 0
    write(out / 'reference-provenance.json', dict(spp=level['spp'], inputs=inputs,
        maskPath=str(maskpath), maskSHA256=sha(maskpath)))
    return ref, mask


def run(out):
    e = Experiment(out)
    validation = e.launch('validation', e.cfg(True))
    old = {r['seed']: r for r in read(SOURCE / 'validation/SSA/samples.json')}
    checks = []
    for row in read(validation / 'samples.json'):
        checks.append(dict(seed=row['seed'], before={k:old[row['seed']]['statistics'][k] for k in COUNTERS},
                           after={k:row['statistics'][k] for k in COUNTERS}))
    write(out / 'validation-comparison.json', checks)
    quality = e.launch('quality', e.cfg(False))
    ref, mask = load_reference(out)
    baseline = {r['seed']:r for r in read(SOURCE / 'analysis/full-scores.json')['arms']['SSA']['perSeed']}
    rows = []
    for sample in read(quality / 'samples.json'):
        oldrow = baseline[sample['seed']]
        oldpath, newpath = Path(oldrow['source']['path']), quality / sample['image']
        assert sha(oldpath) == oldrow['source']['sha256']
        before, after = rgb(oldpath), rgb(newpath)
        assert np.max(abs(after[mask] - [85, 60, 20])) < .002
        oldscore, newscore = protocol.score(before, ref, mask), protocol.score(after, ref, mask)
        assert all(np.isclose(oldscore[k], oldrow['metrics'][k], rtol=2e-10, atol=1e-12) for k in protocol.KEYS)
        before[mask] = 0; after[mask] = 0
        delta = after.astype('f8') - before
        squared = np.mean(delta**2, axis=-1)
        y = delta @ protocol.W
        rows.append(dict(seed=sample['seed'], before=oldscore, after=newscore,
            MSEChangePercent={k:100*(newscore[k]/oldscore[k]-1) for k in protocol.KEYS},
            imageDifference=dict(RGBMSE=float(squared.mean()), Rec709MSE=float(np.mean(y*y)),
                maxAbsoluteRGB=float(np.abs(delta).max()), signedMeanRGB=delta.mean(axis=(0,1)).tolist(),
                changedPixelFraction=float(np.any(delta != 0, axis=-1).mean()),
                maxDifferencePixelYX=list(map(int, np.unravel_index(squared.argmax(), squared.shape)))),
            original=dict(path=str(oldpath), sha256=sha(oldpath)), diagnostic=dict(path=str(newpath),sha256=sha(newpath))))
        del before, after, delta, squared, y
    means = {side:{k:float(np.mean([r[side][k] for r in rows])) for k in protocol.KEYS} for side in ['before','after']}
    changes = {k:100*(means['after'][k]/means['before'][k]-1) for k in protocol.KEYS}
    summary = dict(source=str(SOURCE), qualitySeeds=len(rows), rows=rows, means=means,
        meanMSEChangePercent=changes, validation=checks, tolerancesUnchanged=True,
        interpretation='Paired three-seed sensitivity to NEE endpoint consistency only; not proof of unbiasedness or complete transport correctness')
    write(out / 'summary.json', summary)
    e.check_runtime()
    assert runtime_hashes(SOURCE / 'runtime') == e.manifest['originalRuntimeHashes']
    write(out / 'completion.json', dict(complete=True, validationSeeds=2, qualitySeeds=3,
        sourceRuntimeUnchanged=True, summarySHA256=sha(out / 'summary.json')))
    print('ENDPOINT_DIAGNOSTIC_COMPLETE', changes, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out.resolve())

"""Render the unchanged PSF scene with a Point-filtered quilt, then interlace."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import OpenEXR
from PIL import Image
from single_view_equal_time import read, write, sha, IGNORE, subset
from benchmark_quilt_pure_epi import runtime_hashes
from convert_psf_quilt_interlaced import run as interlace

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
PRIOR = Path('D:/Falcor9-Benchmarks/psf-point-quilt-4096spp/20261119T222003444268Z')


def prepare(out):
    assert out.drive.upper() == 'D:' and (out / 'benchmark-registration.json').exists()
    assert not (out / 'manifest.json').exists(), 'Preserve the prior attempt.'
    assert shutil.disk_usage(out).free > 8 * 2**30
    parent = read(PRIOR / 'manifest.json')
    assert runtime_hashes(PRIOR / 'runtime') == parent['runtimeHashes']
    print('Freezing original PSF quilt runtime and assets on D:', flush=True)
    shutil.copytree(PRIOR / 'runtime', out / 'runtime', ignore=IGNORE)
    assets = out / 'data/light_field/psf_point'
    shutil.copytree(PRIOR / 'data/light_field/psf_point', assets)
    script = (PRIOR / 'scripts/LightFieldPSF.py').read_text()
    assert script.count("'filter': 'Box'") == 1
    script = script.replace("'filter': 'Box'", "'filter': 'Point'")
    script = script.replace('raw, pixel-antialiased Go quilt', 'raw, Point-filtered Go quilt')
    ast.parse(script)
    (out / 'scripts').mkdir()
    (out / 'scripts/LightFieldPSF.py').write_text(script)
    shutil.copy2(PRIOR / 'worker.py', out / 'worker.py')
    shutil.copy2(__file__, out / 'controller.py')
    shutil.copy2(Path(__file__).with_name('convert_psf_quilt_interlaced.py'), out / 'converter-source.py')
    for name in ['analysis', 'scratch', 'local-appdata']:
        (out / name).mkdir()
    plan = read(PRIOR / 'plan.json')
    plan.update(scene=str(assets / 'point_source.pyscene'), filter='Point',
        parentRun=str(PRIOR), sourceChange="Only the quilt primary filter changes from Box to Point.",
        quiltReverseViews=False, conversionReverseViews=True, conversionSpatialFilter='Bilinear',
        note='The unchanged subpixel-sized emitter may be missed by all fixed quilt primary rays; high spp does not jitter Point rays.')
    write(out / 'plan.json', plan)
    source_files = [p for p in assets.iterdir() if p.is_file()]
    source_files += [out / 'worker.py', out / 'controller.py', out / 'converter-source.py', out / 'scripts/LightFieldPSF.py', out / 'plan.json']
    manifest = dict(runtimeSource=str(PRIOR / 'runtime'), runtimeHashes=runtime_hashes(out / 'runtime'),
        parentManifestSHA256=sha(PRIOR / 'manifest.json'), parentSourceHashes=parent['sourceHashes'],
        inputs={str(p.relative_to(out)): sha(p) for p in source_files})
    assert manifest['runtimeHashes'] == parent['runtimeHashes']
    write(out / 'manifest.json', manifest)
    return manifest


def analyze(out):
    cfg = read(out / 'plan.json')
    rec = read(out / 'reference.json')
    assert rec['spp'] == 4096 and rec['frames'] == 64 and len(rec['seeds']) == 64
    with OpenEXR.File(str(out / rec['image'])) as exr:
        im = np.ascontiguousarray(next(iter(exr.channels().values())).pixels[..., :3])
    assert im.shape == (4092, 4092, 3) and np.isfinite(im).all() and im.min() >= 0 and im.max() <= 1
    assert np.array_equal(im[:, :, 0], im[:, :, 1]) and np.array_equal(im[:, :, 0], im[:, :, 2])
    assert np.all((im == 0) | (im == 1)), 'Point emitter samples should be binary.'
    s = cfg['sourceSettings']
    z = s['convergenceDistanceMeters'] + s['depthOffsetMeters']
    radius = s['emitterDiameterMeters'] / 2
    assert s['emitterXYMeters'][1] == 0, 'The centered-sphere row proof assumes Y=0.'
    f = 682 * s['focalLengthMillimeters'] / s['frameHeightMillimeters']
    cy = (682 - 1) / 2
    projected_radius = f * radius / math.sqrt(z * z - radius * radius)
    eligible_rows = list(range(math.ceil(cy - projected_radius), math.floor(cy + projected_radius) + 1))
    nearest_row_slope = .5 / f
    closest_row_plane_distance = z * nearest_row_slope / math.sqrt(1 + nearest_row_slope**2)
    assert not eligible_rows and closest_row_plane_distance > radius
    assert not np.any(im), 'Geometry predicts all point-sampled quilt rays should miss.'
    views = []
    for v in range(66):
        tile = im[(5 - v // 11) * 682:(6 - v // 11) * 682, (v % 11) * 372:(v % 11 + 1) * 372]
        views.append(dict(view=v, litPixels=int(np.count_nonzero(np.any(tile > 0, axis=2)))))
    result = dict(complete=True, filter='Point', spp=4096, dimensions=[4092, 4092],
        sourceSHA256=sha(out / rec['image']), finiteNonnegative=True, allBlack=True,
        litPixels=0, litRGBComponents=0, views=views,
        geometry=dict(projectedCenterY=cy, projectedVerticalRadiusPixels=projected_radius,
            projectedVerticalDiameterPixels=2 * projected_radius,
            verticalSilhouettePixelCoordinates=[cy - projected_radius, cy + projected_radius],
            eligiblePointSampleRows=eligible_rows, sphereRadiusMeters=radius,
            nearestRowRayPlaneDistanceMeters=closest_row_plane_distance,
            missMarginMeters=closest_row_plane_distance - radius,
            explanation='Every ray in a fixed image row lies in the same Y/Z plane across horizontal camera translations. Even the nearest row planes miss the sphere; its tessellated surface lies within that sphere.'),
        originalSceneUnchanged=True, quiltReverseViews=False, interlacerReverseViews=True,
        conversionSpatialFilter='Bilinear', render=rec)
    write(out / 'analysis/summary.json', result)
    # Black is a validated result, not a missing/failed capture.
    png = Image.fromarray(np.rint(im * 255).astype('u1'))
    png.save(out / 'analysis/quilt.png')
    png.crop((10 * 372, 3 * 682, 11 * 372, 4 * 682)).save(out / 'analysis/view32.png')
    return result


def run(out):
    manifest = prepare(out)
    env = {k: v for k, v in os.environ.items() if not k.startswith('LF_')}
    env.update(LF_PSF_OUTPUT=str(out), FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1',
        TEMP=str(out / 'scratch'), TMP=str(out / 'scratch'), LOCALAPPDATA=str(out / 'local-appdata'))
    cmd = [str(out / 'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12',
        '--shadercache', str(out / 'runtime/.shadercache'), '--script', str(out / 'worker.py')]
    print('Rendering unchanged scene as Point-filtered 4096-spp quilt', flush=True)
    start = time.perf_counter()
    with (out / 'process.log').open('w') as log:
        proc = subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
    write(out / 'process-result.json', dict(exitCode=proc.returncode, seconds=time.perf_counter() - start, command=cmd))
    assert proc.returncode == 0 and read(out / 'worker-completion.json')['complete']
    assert runtime_hashes(out / 'runtime') == manifest['runtimeHashes']
    assert all(sha(out / p) == h for p, h in manifest['inputs'].items())
    props = read(out / 'effective-properties.json')
    expected = read(PRIOR / 'effective-properties.json')
    expected['lightFieldOptions']['filter'] = 'Point'
    expected['lightFieldOptions']['calibrationProfile'] = str(out / 'data/light_field/psf_point/calibration.json')
    subset(props, expected)
    result = analyze(out)
    interlace(out, out / 'analysis/interlaced-reversed', True)
    conversion = read(out / 'analysis/interlaced-reversed/completion.json')
    assert conversion['checks']['sourceAllBlack'] and conversion['checks']['outputAllBlack']
    g = result['geometry']
    report = f'''<!doctype html><meta charset="utf-8"><title>Point-filtered PSF quilt</title>
<style>body{{font:17px system-ui;max-width:1150px;margin:32px auto;background:#eee}}a{{color:#165b95}}</style>
<h1>Point-filtered quilt and reversed interlacing</h1>
<p>Completed: 4092×4092 quilt, 66 views, 4096 spp, native PT, Point filtering. The interlaced output is 1440×2560, reverseViews=true, with the previous bilinear conversion. The source scene, emitter size and placement, camera and baseline are unchanged.</p>
<p><strong>Both images are entirely black.</strong> This is the expected fixed-sample result, verified in the captured EXR and in every view.</p>
<p>The emitter's projected center is y={g['projectedCenterY']:.1f}, between sample rows 340 and 341. Its exact projected vertical radius is {g['projectedVerticalRadiusPixels']:.9f} quilt pixels, less than 0.5. Its silhouette extends from y={g['verticalSilhouettePixelCoordinates'][0]:.9f} to {g['verticalSilhouettePixelCoordinates'][1]:.9f}, containing no point-sample row. Horizontal view changes cannot fix this vertical miss.</p>
<p>At world scale, the nearest row's ray plane misses the emitter by {g['missMarginMeters'] * 1e6:.3f} micrometers. Every triangle is inside the analytical sphere. The saved radiance is exactly zero throughout all 66 views. The former Box filter sampled within the pixels and could hit the source; Point repeats the same misses. Bilinear conversion cannot recover a source absent from the quilt.</p>
<p><a href="quilt.png">Full quilt PNG</a> · <a href="../{result['render']['image']}">Quilt linear EXR</a> · <a href="interlaced-reversed/psf-interlaced.png">Reversed interlaced PNG</a> · <a href="interlaced-reversed/psf-interlaced-linear.exr">Interlaced linear EXR</a> · <a href="summary.json">Geometry and per-view checks</a> · <a href="../manifest.json">Source/runtime hashes</a></p>
<p>No scene repositioning or resizing was applied. Prior results are preserved. All output is on D:. Point filtering causes deterministic aliasing here; this is not a measured optical PSF.</p>'''
    (out / 'analysis/report.html').write_text(report, encoding='utf8')
    write(out / 'completion.json', dict(complete=True, spp=4096, filter='Point',
        quiltDimensions=[4092, 4092], interlacedDimensions=[1440, 2560],
        allBlack=True, expectedFromGeometry=True, conversionReverseViews=True,
        report=str(out / 'analysis/report.html'), runtimeUnchanged=True))
    print('Verified: all 66 views and reversed interlaced output are black, as predicted by geometry.', flush=True)
    subprocess.run([sys.executable, str(WORK / 'benchmarks/manage.py'), 'refresh'], cwd=WORK, check=True)
    print('COMPLETE ' + str(out / 'analysis/report.html'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out.resolve())

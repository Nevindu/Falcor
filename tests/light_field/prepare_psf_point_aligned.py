"""Prepare a pixel-aligned PSF scene and check its fixed quilt camera rays.

This script writes scene assets and small geometry-check metadata only. It does
not launch Falcor or produce a render/benchmark capture.
"""
import ast
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/light_field/psf_point'
DEST = ROOT / 'data/light_field/psf_point_aligned'
GRAPH = ROOT / 'scripts/LightFieldPSFPointAligned.py'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hits(settings, profile):
    w, h = [int(a / b) for a, b in zip(settings['quiltDimensions'], settings['quiltGrid'])]
    f = h * settings['focalLengthMillimeters'] / settings['frameHeightMillimeters']
    z0 = settings['convergenceDistanceMeters']
    z = z0 + settings['depthOffsetMeters']
    radius = settings['emitterDiameterMeters'] / 2
    xx, yy = settings['emitterXYMeters']
    b = profile['camera']['viewSpacing']
    view_count = profile['optics']['viewCount']
    shift = f * b * (1 / z0 - 1 / z)
    rows = []
    for v in range(view_count):
        u = v - (view_count - 1) / 2
        ox = u * b
        px = (w - 1) / 2 + f * (xx / z + ox * (1 / z0 - 1 / z))
        py = (h - 1) / 2 - f * yy / z
        hits, nearest = [], float('inf')
        # The source is under 1.1 pixels across. A 6x6 neighborhood safely
        # covers the complete footprint; the cone geometry bounds all others.
        for iy in range(int(np.floor(py)) - 2, int(np.ceil(py)) + 3):
            for ix in range(int(np.floor(px)) - 2, int(np.ceil(px)) + 3):
                d = np.array([(ix - (w - 1) / 2) * z0 / f - ox,
                              -(iy - (h - 1) / 2) * z0 / f, -z0])
                to_center = np.array([xx - ox, yy, -z])
                distance = float(np.linalg.norm(np.cross(d, to_center)) / np.linalg.norm(d))
                nearest = min(nearest, distance)
                if 0 <= ix < w and 0 <= iy < h and distance < radius and np.dot(d, to_center) > 0:
                    hits.append(dict(pixel=[ix, iy], centerDistanceMeters=distance,
                                     idealSphereInteriorMarginMeters=radius - distance))
        rows.append(dict(view=v, projectedCenter=[px, py], hits=hits,
                         closestRayInteriorMarginMeters=radius - nearest))
    return dict(geometry='Ideal ray-sphere intersection with off-axis quilt camera model',
        viewsWithHits=sum(bool(r['hits']) for r in rows), totalHits=sum(len(r['hits']) for r in rows),
        weakestClosestRayMarginMeters=min(r['closestRayInteriorMarginMeters'] for r in rows),
        disparityPixelsPerView=shift, views=rows)


def main():
    assert not DEST.exists() and not GRAPH.exists(), 'Preserve existing variants.'
    source_hashes = {n: sha(SOURCE / n) for n in ['settings.json', 'point_source.pyscene', 'calibration.json']}
    original = json.loads((SOURCE / 'settings.json').read_text())
    profile = json.loads((SOURCE / 'calibration.json').read_text())
    settings = dict(original)
    w, h = [int(a / b) for a, b in zip(settings['quiltDimensions'], settings['quiltGrid'])]
    f = h * settings['focalLengthMillimeters'] / settings['frameHeightMillimeters']
    z0 = settings['convergenceDistanceMeters']
    z = z0 + settings['depthOffsetMeters']
    anchor_view, target = 32, [184, 340]
    camera_x = (anchor_view - (profile['optics']['viewCount'] - 1) / 2) * profile['camera']['viewSpacing']
    settings['emitterXYMeters'] = [
        z * ((target[0] - (w - 1) / 2) / f - camera_x * (1 / z0 - 1 / z)),
        z * ((h - 1) / 2 - target[1]) / f,
    ]
    before = check_hits(original, profile)
    after = check_hits(settings, profile)
    assert before['viewsWithHits'] == 0 and before['totalHits'] == 0
    assert after['viewsWithHits'] == 66 and after['totalHits'] == 68
    assert np.allclose(after['views'][anchor_view]['projectedCenter'], target, rtol=0, atol=1e-10)
    assert after['weakestClosestRayMarginMeters'] > 20e-6
    assert set(k for k in settings if settings[k] != original[k]) == {'emitterXYMeters'}
    DEST.mkdir()
    (DEST / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf8')
    for name in ['point_source.pyscene', 'calibration.json']:
        shutil.copy2(SOURCE / name, DEST / name)
    graph_source = ROOT / 'scripts/LightFieldPSF.py'
    graph = graph_source.read_text()
    graph = graph.replace('raw, pixel-antialiased Go quilt', 'pixel-aligned, Point-filtered Go quilt')
    graph = graph.replace("'data/light_field/psf_point'", "'data/light_field/psf_point_aligned'")
    assert graph.count("'filter': 'Box'") == 1
    graph = graph.replace("'filter': 'Box'", "'filter': 'Point'")
    graph = graph.replace('LightFieldPSF', 'LightFieldPSFPointAligned')
    ast.parse(graph)
    ast.parse((DEST / 'point_source.pyscene').read_text())
    GRAPH.write_text(graph, encoding='utf8')
    result = dict(complete=True, kind='Scene setup and CPU geometry validation; no renderer run',
        rendererRun=False, scene=str(DEST / 'point_source.pyscene'), graph=str(GRAPH),
        sourceAssets=str(SOURCE), sourceSHA256=source_hashes, changedSetting='emitterXYMeters',
        alignment=dict(view=anchor_view, localPixel=target, sourcePositionMeters=[*settings['emitterXYMeters'], -z],
                       displacementMillimeters=[1000 * x for x in settings['emitterXYMeters']]),
        original=before, aligned=after,
        qualification='Counts here are CPU ideal-sphere predictions. Saved Falcor mesh rendering has not yet been run for this variant.')
    writeup = f'''# Point-filtered, pixel-aligned PSF source

Load `Falcor/scripts/LightFieldPSFPointAligned.py` in Mogwai. It selects native PT,
Point filtering, a 4092x4092 quilt (66 views), primary emission included, and double
accumulation. It does not run a benchmark or automatically save captures.

The scene is identical to `../psf_point` except for emitter XY placement:

- X = {settings['emitterXYMeters'][0]:.15f} m (**+{settings['emitterXYMeters'][0] * 1000:.6f} mm**).
- Y = {settings['emitterXYMeters'][1]:.15f} m (**+{settings['emitterXYMeters'][1] * 1000:.6f} mm**, upward).
- Z = -1.5 m, still 0.3 m behind the convergence plane.
- Diameter stays 1.5 mm; emission stays linear RGB (1, 1, 1).
- Baseline stays 18.409167 mm/view; convergence stays 1.2 m.

The source center projects exactly to quilt-local pixel **(184, 340) in view 32**.
This moves it away from the previous position between rows 340 and 341. All views
project to row 340. Horizontal disparity remains **{after['disparityPixelsPerView']:.9f} px/view**.

`creation-checks.json` records independent CPU ray-sphere checks: the original
placement gives zero hits, while this variant predicts **66/66 visible views**
and **68 total white pixel hits**. The weakest closest-ray margin inside the
ideal sphere is **{after['weakestClosestRayMarginMeters'] * 1e6:.3f} micrometers**.
These are analytical checks, not a saved Falcor capture.

`mesh-checks.json` also records CPU ray/triangle checks against a reconstruction
of Falcor's 64x32-segment sphere mesh. They confirm the same 66 visible views and
68 lit pixels, including the exact hit coordinates. This is CPU validation,
not a bit-exact GPU traversal test or a renderer capture.

The quilt camera order stays unreversed (view 0 at bottom-left). For consistency
with recent display tests, apply reversed view selection in the subsequent quilt
interlacer. Do not reverse both the rendered camera ordering and the conversion.
The existing bilinear interlacer will still spread lit quilt pixels; Point
filtering here controls primary rendering only.

Changing emitter depth, size, calibration or camera parameters can change the
Point-sample coverage. For a new benchmark allocate its captures/runtime on D:.
The original scene and all previous captures remain unchanged.
'''
    (DEST / 'README.md').write_text(writeup, encoding='utf8')
    assert {n: sha(SOURCE / n) for n in source_hashes} == source_hashes
    result['outputSHA256'] = {str(p): sha(p) for p in [DEST / 'settings.json', DEST / 'point_source.pyscene', DEST / 'calibration.json', GRAPH]}
    (DEST / 'creation-checks.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    from validate_psf_point_aligned_mesh import validate
    validate(DEST)
    print(json.dumps(dict(scene=result['scene'], graph=result['graph'], alignment=result['alignment'],
        predictedVisibleViews=after['viewsWithHits'], predictedPixelHits=after['totalHits'],
        minimumClosestRayMarginMicrometers=after['weakestClosestRayMarginMeters'] * 1e6), indent=2))


if __name__ == '__main__':
    main()

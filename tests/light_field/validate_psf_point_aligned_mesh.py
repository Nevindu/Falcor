"""CPU ray/triangle checks for the aligned PSF assets; does not run Falcor."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'data/light_field/psf_point_aligned'


def validate(assets=ASSETS):
    settings = json.loads((assets / 'settings.json').read_text())
    profile = json.loads((assets / 'calibration.json').read_text())
    ideal = json.loads((assets / 'creation-checks.json').read_text())['aligned']
    segments_u, segments_v = 64, 32
    radius = np.float32(settings['emitterDiameterMeters'] / 2)
    u = np.arange(segments_u + 1, dtype='f4') / np.float32(segments_u)
    v = np.arange(segments_v + 1, dtype='f4') / np.float32(segments_v)
    theta = (u * np.float32(2)) * np.float32(np.pi)
    phi = v * np.float32(np.pi)
    x = np.cos(theta)[None, :] * np.sin(phi)[:, None]
    y = np.broadcast_to(np.cos(phi)[:, None], x.shape)
    z = np.sin(theta)[None, :] * np.sin(phi)[:, None]
    vertices = (np.stack([x, y, z], axis=-1) * radius).reshape(-1, 3).astype('f8')
    indices = []
    for j in range(segments_v):
        for i in range(segments_u):
            a = j * (segments_u + 1) + i
            b = (j + 1) * (segments_u + 1) + i
            indices.extend([[a, a + 1, b], [b, a + 1, b + 1]])
    triangles = vertices[np.array(indices)]
    a = triangles[:, 0]
    e1, e2 = triangles[:, 1] - a, triangles[:, 2] - a
    normals = np.cross(e1, e2)
    normal_lengths = np.linalg.norm(normals, axis=1)
    valid = normal_lengths > 1e-14
    inradius = np.min(np.abs(np.einsum('ij,ij->i', normals[valid], a[valid])) / normal_lengths[valid])
    width, height = [int(q / n) for q, n in zip(settings['quiltDimensions'], settings['quiltGrid'])]
    focal = height * settings['focalLengthMillimeters'] / settings['frameHeightMillimeters']
    z0 = settings['convergenceDistanceMeters']
    depth = z0 + settings['depthOffsetMeters']
    center = np.array([*settings['emitterXYMeters'], -depth])
    results = []
    for row in ideal['views']:
        view = row['view']
        ox = (view - (profile['optics']['viewCount'] - 1) / 2) * profile['camera']['viewSpacing']
        origin = np.array([ox, 0, 0]) - center
        cx, cy = row['projectedCenter']
        hits = []
        for iy in range(int(np.floor(cy)) - 2, int(np.ceil(cy)) + 3):
            for ix in range(int(np.floor(cx)) - 2, int(np.ceil(cx)) + 3):
                direction = np.array([(ix - (width - 1) / 2) / focal * z0 - ox,
                                      ((height - 1) / 2 - iy) / focal * z0, -z0])
                direction /= np.linalg.norm(direction)
                h = np.cross(np.broadcast_to(direction, e2.shape), e2)
                det = np.einsum('ij,ij->i', e1, h)
                inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det) > 1e-20)
                s = origin - a
                bu = np.einsum('ij,ij->i', s, h) * inv
                q = np.cross(s, e1)
                bv = q @ direction * inv
                distance = np.einsum('ij,ij->i', e2, q) * inv
                hit = ((abs(det) > 1e-20) & (bu >= -1e-10) & (bv >= -1e-10)
                       & (bu + bv <= 1 + 1e-10) & (distance > 0))
                if hit.any():
                    hits.append([ix, iy])
        assert sorted(hits) == sorted(h['pixel'] for h in row['hits'])
        results.append(dict(view=view, pixels=hits))
    report = dict(complete=True, rendererRun=False,
        method='CPU ray-triangle tests of reconstructed TriangleMesh::createSphere(64,32)',
        qualification='Float32 local mesh positions and float64 CPU intersection arithmetic; not a bit-exact emulation of GPU traversal.',
        sourceImplementation=str(ROOT / 'Source/Falcor/Scene/TriangleMesh.cpp'),
        vertices=len(vertices), triangles=len(triangles), nondegenerateTriangles=int(valid.sum()),
        minimumFacePlaneRadiusMeters=float(inradius), maximumTessellationSagMeters=float(radius) - float(inradius),
        visibleViews=sum(bool(r['pixels']) for r in results), totalLitPixels=sum(len(r['pixels']) for r in results),
        matchesIdealSphereHitCoordinates=True, views=results,
        inputSHA256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [assets / 'settings.json', assets / 'point_source.pyscene', assets / 'calibration.json', Path(__file__)]})
    assert report['visibleViews'] == 66 and report['totalLitPixels'] == 68
    (assets / 'mesh-checks.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps({k: v for k, v in report.items() if k not in ['views', 'inputSHA256']}, indent=2))
    return report


if __name__ == '__main__':
    validate()

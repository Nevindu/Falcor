"""Convert a saved PSF quilt to the calibrated Go panel, without rendering."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct

import numpy as np
import OpenEXR
from PIL import Image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def f32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def run(root, out=None, reverse_views=None, spatial_filter='Bilinear'):
    assert spatial_filter in ('Bilinear', 'Nearest')
    out = out or root / 'analysis/interlaced'
    assert not out.exists(), 'Keep previous conversions; choose a new output directory.'
    ref = json.loads((root / 'reference.json').read_text())
    source = root / ref['image']
    calibration = root / 'data/light_field/psf_point/calibration.json'
    settings = json.loads((root / 'data/light_field/psf_point/settings.json').read_text())
    profile = json.loads(calibration.read_text())
    source_reverse_views = profile['optics']['reverseViews']
    if reverse_views is not None:
        profile['optics']['reverseViews'] = reverse_views
    panel, optics = profile['panel'], profile['optics']
    assert panel['subpixelOrder'] == ['R', 'G', 'B'] and panel['origin'] == 'topLeft'
    pw, ph = panel['width'], panel['height']
    cols, rows = settings['quiltGrid']
    views = optics['viewCount']
    assert views == cols * rows
    with OpenEXR.File(str(source)) as exr:
        channels = exr.channels()
        quilt = np.ascontiguousarray(channels.get('RGB', channels.get('RGBA')).pixels[..., :3], dtype=np.float32)
    qh, qw, _ = quilt.shape
    assert [qw, qh] == settings['quiltDimensions'] and qw % cols == 0 and qh % rows == 0
    assert np.isfinite(quilt).all() and quilt.min() >= 0 and quilt.max() <= 1
    tw, th = qw // cols, qh // rows
    pitch, tilt, offset = [np.float32(optics[k]) for k in ('lineCount', 'tanTilt', 'offset')]
    reverse = optics['reverseViews']
    result = np.zeros((ph, pw, 3), dtype=np.float32)
    counts = np.zeros(views, dtype=np.int64)
    xs = np.arange(pw, dtype=np.float32)[None, :]
    # Pixel-center alignment and tile-local clamping match QuiltToLKGInterlacePass.
    sx = np.clip((xs + np.float32(.5)) * np.float32(tw) / np.float32(pw) - np.float32(.5), 0, tw - 1)
    ix = np.floor(sx).astype(np.int32)
    jx = np.minimum(ix + 1, tw - 1)
    fx = sx - ix.astype(np.float32)
    for start in range(0, ph, 128):
        end = min(start + 128, ph)
        ys = np.arange(start, end, dtype=np.float32)[:, None]
        sy = np.clip((ys + np.float32(.5)) * np.float32(th) / np.float32(ph) - np.float32(.5), 0, th - 1)
        iy = np.floor(sy).astype(np.int32)
        jy = np.minimum(iy + 1, th - 1)
        fy = sy - iy.astype(np.float32)
        tilted_y = (np.float64(3) * ys.astype(np.float64) * np.float64(tilt)).astype(np.float32)
        for ch in range(3):
            numerator = ((3 * xs + ch) + tilted_y) - offset
            # Falcor 9 phase(): round the exact calibrated quotient to FP32 once.
            raw = (numerator.astype(np.float64) / np.float64(pitch)).astype(np.float32)
            phase = raw - np.floor(raw)
            view = np.minimum((phase * np.float32(views)).astype(np.int32), views - 1)
            if reverse:
                view = views - 1 - view
            counts += np.bincount(view.ravel(), minlength=views)
            ox = (view % cols) * tw
            oy = (rows - 1 - view // cols) * th
            if spatial_filter == 'Nearest':
                nx = np.minimum(np.floor(sx + np.float32(.5)).astype(np.int32), tw - 1)
                ny = np.minimum(np.floor(sy + np.float32(.5)).astype(np.int32), th - 1)
                result[start:end, :, ch] = quilt[oy + ny, ox + nx, ch]
                continue
            a = quilt[oy + iy, ox + ix, ch]
            b = quilt[oy + iy, ox + jx, ch]
            c = quilt[oy + jy, ox + ix, ch]
            d = quilt[oy + jy, ox + jx, ch]
            top = a + fx * (b - a)
            bottom = c + fx * (d - c)
            result[start:end, :, ch] = top + fy * (bottom - top)

    # Independent scalar indexing/weights at every nonzero subpixel and random background samples.
    probes = list(zip(*np.nonzero(result)))
    rng = np.random.default_rng(20261120)
    probes += list(zip(rng.integers(ph, size=1024), rng.integers(pw, size=1024), rng.integers(3, size=1024)))
    max_error = 0.
    for y, x, ch in probes:
        num = f32(f32(3 * int(x) + int(ch) + f32(3 * int(y) * float(tilt))) - float(offset))
        raw = f32(num / float(pitch))
        v = min(int(f32((raw - math.floor(raw)) * views)), views - 1)
        if reverse:
            v = views - 1 - v
        u = min(max(f32(f32(f32((int(x) + .5) * tw) / pw) - .5), 0), tw - 1)
        z = min(max(f32(f32(f32((int(y) + .5) * th) / ph) - .5), 0), th - 1)
        x0, y0 = math.floor(u), math.floor(z)
        du, dv = u - x0, z - y0
        tile_x, tile_y = (v % cols) * tw, (rows - 1 - v // cols) * th
        expected = 0.
        if spatial_filter == 'Nearest':
            expected = float(quilt[tile_y + min(math.floor(z + .5), th - 1), tile_x + min(math.floor(u + .5), tw - 1), ch])
        else:
            for dx, wx in [(0, 1 - du), (1, du)]:
                for dy, wy in [(0, 1 - dv), (1, dv)]:
                    expected += wx * wy * float(quilt[tile_y + min(y0 + dy, th - 1), tile_x + min(x0 + dx, tw - 1), ch])
        max_error = max(max_error, abs(expected - float(result[y, x, ch])))
    assert max_error < 2e-7 and counts.sum() == pw * ph * 3 and np.all(counts > 0)
    assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= quilt.max() + 1e-7
    yy, xx = np.nonzero(np.any(result > 0, axis=2))
    bbox = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1] if len(xx) else None

    out.mkdir(parents=True)
    OpenEXR.File({}, {'RGB': result}).write(str(out / 'psf-interlaced-linear.exr'))
    encoded = np.where(result <= .0031308, 12.92 * result, 1.055 * result ** (1 / 2.4) - .055)
    png = Image.fromarray(np.rint(np.clip(encoded, 0, 1) * 255).astype(np.uint8))
    png.save(out / 'psf-interlaced.png')
    crop = ((max(0, bbox[0] - 12), max(0, bbox[1] - 12), min(pw, bbox[2] + 12), min(ph, bbox[3] + 12))
            if bbox else (pw // 2 - 100, ph // 2 - 12, pw // 2 + 100, ph // 2 + 12))
    small = png.crop(crop)
    small.resize((small.width * 3, small.height * 3), Image.Resampling.NEAREST).save(out / 'signal-crop-3x.png')
    with OpenEXR.File(str(out / 'psf-interlaced-linear.exr')) as saved:
        assert np.array_equal(saved.channels()['RGB'].pixels, result)
    assert Image.open(out / 'psf-interlaced.png').size == (pw, ph)
    shutil.copy2(__file__, out / 'converter.py')
    (out / 'calibration.json').write_text(json.dumps(profile, indent=2), encoding='utf8')
    workspace = Path(__file__).resolve().parents[3]
    code_paths = [workspace / 'Reservoir-Splatting/Source/RenderPasses/QuiltToLKGInterlacePass/QuiltToLKGInterlacePass.cs.slang',
                  workspace / 'Falcor/Source/Modules/ReSTIRPathTracing/LightField.slang']
    metadata = dict(complete=True, operation='Offline quilt-to-interlaced conversion; no new rendering',
        source=str(source), sourceSHA256=sha(source), sourceSpp=ref['spp'],
        sourceCalibrationSHA256=sha(calibration), calibrationSHA256=sha(out / 'calibration.json'),
        sourceQuiltReverseViews=source_reverse_views, reverseViews=reverse,
        dimensions=[pw, ph], quiltDimensions=[qw, qh], quiltGrid=[cols, rows], tileDimensions=[tw, th],
        viewCount=views, viewZero='bottom-left', panel=panel, optics=optics, flipY=False,
        viewSelection='floor(frac((3*x+channel+3*y*tanTilt-offset)/lineCount)*66); optional reverse',
        phasePrecision='FP32 calibrated parameters and staged operations; quotient rounded once from FP64, matching current Falcor 9 phase()',
        quiltLookupFilter=spatial_filter,
        spatialSampling=f'{spatial_filter}, pixel-center aligned, clamped within selected tile', angularInterpolation=False,
        displayTransfer='Standard linear-to-sRGB for PNG; EXR remains linear; no tone mapping/exposure/denoising',
        calibrationQualification=profile['provenance']['note'],
        sourceCodeHashes={str(p): sha(p) for p in code_paths},
        checks=dict(scalarProbes=len(probes), scalarMaxError=max_error, perViewSubpixels=counts.tolist(),
                    finiteNonnegative=True, exrRoundtripExact=True, nonzeroPixels=len(xx),
                    nonzeroSubpixels=int(np.count_nonzero(result)), signalBoundingBox=bbox, peak=float(result.max()),
                    sourceAllBlack=bool(not np.any(quilt)), outputAllBlack=bool(not np.any(result))),
        outputHashes={name: sha(out / name) for name in ['psf-interlaced-linear.exr', 'psf-interlaced.png', 'signal-crop-3x.png', 'converter.py']})
    (out / 'completion.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    report = f'''<!doctype html><html><meta charset="utf-8"><title>PSF interlaced image</title>
<style>body{{font:17px system-ui;max-width:1200px;margin:32px auto;background:#eee}}img{{max-width:100%;image-rendering:pixelated}}</style>
<h1>PSF quilt converted to interlaced Go image</h1>
<p>1440 × 2560 RGB panel image, derived from the 4096-spp, 66-view PT quilt. Each RGB subpixel selects its calibrated discrete view; <strong>{spatial_filter}</strong> spatial sampling remains inside that tile. View 0 is bottom-left; no vertical flip or angular interpolation.</p>
<p>Reverse views: <strong>{str(reverse).lower()}</strong>. {'The selected quilt view is 65 minus the phase-selected view index.' if reverse else 'The phase-selected view index is used directly.'} The source quilt is unchanged.</p>
<p><a href="psf-interlaced.png">Native-resolution sRGB PNG</a> · <a href="psf-interlaced-linear.exr">Linear EXR</a> · <a href="completion.json">Provenance and checks</a> · <a href="{(root / 'analysis/report.html').as_uri()}">Source quilt report</a></p>
<p>Use the PNG as an already interlaced image at 1:1 panel pixels, without scaling or a second interlacing stage. The EXR has no display transfer applied. No exposure adjustment or tone mapping was used.</p>
<p>Optical constants are the saved Go defaults, not measured per-device calibration. {'Bilinear reconstruction can enlarge nonzero source footprints.' if spatial_filter == 'Bilinear' else 'Nearest lookup preserves individual source pixel values, with no interpolation; source pixels still occupy a larger panel-space footprint after scaling.'} This is a display stimulus, not a measured optical PSF.</p>
<h2>{'Signal' if bbox else 'Central'} crop, enlarged 3×</h2><p>{'The colored subpixels are the intentional interlacing pattern.' if bbox else 'The converted image is entirely black; inspect the source-render report for the sampling explanation.'} Nearest-neighbor enlargement is for inspection only.</p><img src="signal-crop-3x.png">
<p>{len(xx)} nonzero panel pixels. Bounding box: {bbox}. Checked {len(probes)} scalar samples; maximum linear error {max_error:.3g}. All 66 views are addressed.</p>
</html>'''
    (out / 'report.html').write_text(report, encoding='utf8')
    print(json.dumps(dict(output=str(out), checks=metadata['checks']), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--reverse-views', action='store_const', const=True, default=None)
    parser.add_argument('--spatial-filter', choices=['Bilinear', 'Nearest'], default='Bilinear')
    args = parser.parse_args()
    run(args.run.resolve(), args.out.resolve() if args.out else None, args.reverse_views, args.spatial_filter)

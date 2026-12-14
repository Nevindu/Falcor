"""Compare existing reversed PSF captures. CPU analysis only; no rendering."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont

RUN = Path('D:/Falcor9-Benchmarks/psf-point-reversed-views-4096spp/20261120T202842509811Z')
QUILT = Path('D:/Falcor9-Benchmarks/psf-point-quilt-4096spp/20261119T222003444268Z')
OUT = RUN / 'analysis/quilt-vs-direct'


def read(path):
    return json.loads(path.read_text())


def rgb(path):
    with OpenEXR.File(str(path)) as f:
        return next(iter(f.channels().values())).pixels[..., :3].copy()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(im, origin_y=0):
    mask = np.any(im > 0, axis=2)
    yy, xx = np.where(mask)
    return dict(litPixels=int(mask.sum()), litSubpixels=int(np.count_nonzero(im)),
        bbox=[int(xx.min()), int(yy.min()) + origin_y, int(xx.max()) + 1, int(yy.max()) + 1 + origin_y],
        occupiedRows=int(len(np.unique(yy))), peak=float(im.max()),
        sumRGB=im.sum(axis=(0, 1), dtype=np.float64).tolist(), sumAll=float(im.sum(dtype=np.float64)),
        channelCounts=np.count_nonzero(im, axis=(0, 1)).tolist(),
        aboveThreshold={str(t): int(np.count_nonzero(im > t)) for t in [0, .001, .01, .1, .5]})


def main():
    assert not OUT.exists(), 'Preserve previous analysis.'
    profile = read(RUN / 'data/light_field/psf_point/calibration.json')
    settings = read(RUN / 'data/light_field/psf_point/settings.json')
    converted_path = RUN / 'quilt-conversion/psf-interlaced-linear.exr'
    direct_path = RUN / read(RUN / 'reference.json')['image']
    quilt_path = QUILT / read(QUILT / 'reference.json')['image']
    converted, direct, quilt = [rgb(p) for p in [converted_path, direct_path, quilt_path]]
    assert profile['optics']['reverseViews']
    assert converted.shape == direct.shape == (2560, 1440, 3)
    y_start, y_end = 1268, 1292
    # This ROI covers all possible hits of the sphere; outside it all rays have
    # vertical miss distances larger than its radius, regardless of camera X.
    assert not np.any(direct[:y_start]) and not np.any(direct[y_end:])
    assert not np.any(converted[:y_start]) and not np.any(converted[y_end:])
    x = np.arange(1440, dtype='f4')[None, :, None]
    y = np.arange(y_start, y_end, dtype='f4')[:, None, None]
    c = np.arange(3, dtype='f4')[None, None, :]
    o = profile['optics']
    tilt, pitch, offset = [np.float32(o[k]) for k in ['tanTilt', 'lineCount', 'offset']]
    numerator = (3 * x + c) + (3 * y.astype('f8') * float(tilt)).astype('f4') - offset
    raw = (numerator.astype('f8') / float(pitch)).astype('f4')
    phase = raw - np.floor(raw)
    v_cont = -(phase * np.float32(66) - np.float32(33))
    v_disc = np.float32(32.5) - np.floor(phase * np.float32(66))

    def geometry(view, aspect, common_pixel_center=False):
        ix = x.astype('f8') + (.5 if common_pixel_center else (c.astype('f8') + .5) / 3)
        iy = y.astype('f8') + .5
        z0 = settings['convergenceDistanceMeters']
        z = z0 + settings['depthOffsetMeters']
        r = settings['emitterDiameterMeters'] / 2
        tan_half_fov = settings['frameHeightMillimeters'] / (2 * settings['focalLengthMillimeters'])
        ox = view.astype('f8') * profile['camera']['viewSpacing']
        dx = (2 * ix / 1440 - 1) * aspect * tan_half_fov * z0 - ox
        dy = (1 - 2 * iy / 2560) * tan_half_fov * z0
        dz, lx, lz = -z0, -ox, -z
        # Ray-to-sphere-center distance via the cross product, avoiding
        # cancellation when measuring a submillimeter radius at meter depth.
        cross2 = (dy * lz)**2 + (dz * lx - dx * lz)**2 + (-dy * lx)**2
        return (cross2 / (dx * dx + dy * dy + dz * dz) <= r * r) & (dx * lx + dz * lz > 0)

    controls = {}
    for name, v, aspect, common in [
        ('analytic_native_point', v_cont, 1440 / 2560, False),
        ('analytic_discrete_camera_only', v_disc, 1440 / 2560, False),
        ('analytic_discrete_common_pixel_center', v_disc, 1440 / 2560, True),
        ('analytic_discrete_common_center_quilt_aspect', v_disc, 372 / 682, True),
    ]:
        values = geometry(v, aspect, common)
        controls[name] = stats(values.astype('f4'), y_start)
        controls[name]['hitMaskDifferencesFromActualDirect'] = int(np.count_nonzero(values != (direct[y_start:y_end] > 0)))
    assert controls['analytic_native_point']['hitMaskDifferencesFromActualDirect'] == 0
    # Actual saved quilt pixels, switching only bilinear -> nearest sampling.
    views = (65 - np.floor(phase * 66)).astype('i4')
    sx = (x + .5) * np.float32(372) / np.float32(1440) - .5
    sy = (y + .5) * np.float32(682) / np.float32(2560) - .5
    qx = np.floor(sx + .5).astype('i4') + views % 11 * 372
    qy = np.floor(sy + .5).astype('i4') + (5 - views // 11) * 682
    nearest = quilt[qy, qx, c.astype('i4')]
    controls['saved_quilt_nearest_sampling'] = stats(nearest, y_start)

    focal_px = 2560 * settings['focalLengthMillimeters'] / settings['frameHeightMillimeters']
    z0 = settings['convergenceDistanceMeters']
    z = z0 + settings['depthOffsetMeters']
    disparity = focal_px * profile['camera']['viewSpacing'] * (1 / z0 - 1 / z)
    result = dict(complete=True, method='Saved-image analysis plus CPU ideal-sphere controls; no new GPU renders',
        sourceHashes={str(p): sha(p) for p in [converted_path, direct_path, quilt_path]},
        actual=dict(quiltConversion=stats(converted), directPT=stats(direct)), controls=controls,
        controlsQualification='Analytic controls use an ideal sphere rather than the tessellated mesh. The native-control hit mask agrees exactly with the saved mesh render. Other controls are sampling counterfactuals, not new Falcor renders. Lit-subpixel counts are not error metrics.',
        scale=dict(quiltPixelPanelSize=[1440 / 372, 2560 / 682],
            emitterQuiltDiameterPixels=682 * settings['focalLengthMillimeters'] / settings['frameHeightMillimeters'] * settings['emitterDiameterMeters'] / z,
            emitterPanelDiameterPixels=focal_px * settings['emitterDiameterMeters'] / z,
            panelDisparityPerView=disparity, maximumDiscreteContinuousProjectionDifference=disparity / 2,
            maximumDiscreteContinuousCameraDifferenceMeters=profile['camera']['viewSpacing'] / 2,
            horizontalAspectRatioScale=(1440 / 2560) / (372 / 682)),
        studioQualification='User reports visual similarity. No Studio capture or proprietary algorithm was inspected; similarity is consistent with reconstructing the same prefiltered quilt, not proof of identical interlacing.',
        sumsQualification='Raw sums of linear RGB sample values, not measured optical power or calibrated display luminance.')
    OUT.mkdir()
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    shutil.copy2(__file__, OUT / 'analysis.py')

    def encode(a):
        a = np.clip(a, 0, 1)
        return Image.fromarray(np.rint(255 * np.where(a <= .0031308, 12.92 * a, 1.055 * a**(1 / 2.4) - .055)).astype('u1'))

    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 20)
    image = Image.new('RGB', (1640, 204), (235, 235, 235))
    draw = ImageDraw.Draw(image)
    for i, (label, data) in enumerate([('Quilt -> interlaced: 425 lit subpixels; Box tile filter + bilinear reconstruction', converted), ('Direct interlaced PT: 43 lit subpixels; Point filter, continuous camera positions', direct)]):
        top = i * 102
        draw.text((20, top + 8), label, font=font, fill=(15, 15, 15))
        crop = encode(data[1268:1292, 320:1120])
        image.paste(crop.resize((1600, 48), Image.Resampling.NEAREST), (20, top + 40))
    image.save(OUT / 'same-crop.png')
    # Magnify the same small region further to show binary vs fractional values.
    detail = Image.new('RGB', (1280, 270), (235, 235, 235))
    dd = ImageDraw.Draw(detail)
    for i, (label, data) in enumerate([('Quilt conversion', converted), ('Direct Point PT', direct)]):
        dd.text((20 + 640 * i, 12), label, font=font, fill=(15, 15, 15))
        detail.paste(encode(data[1268:1292, 680:744]).resize((576, 216), Image.Resampling.NEAREST), (20 + 640 * i, 44))
    detail.save(OUT / 'detail-crop.png')
    rows = ''.join(f'<tr><td>{label}</td><td>{d["litSubpixels"]}</td><td>{d["occupiedRows"]}</td><td>{d["peak"]:.6f}</td><td>{d["sumAll"]:.6f}</td><td>{d["channelCounts"]}</td></tr>' for label, d in [('Saved quilt conversion', result['actual']['quiltConversion']), ('Saved native PT', result['actual']['directPT'])])
    control_rows = ''.join(f'<tr><td>{name}</td><td>{d["litSubpixels"]}</td><td>{d["channelCounts"]}</td></tr>' for name, d in controls.items())
    report = f'''<!doctype html><meta charset="utf-8"><title>Why the PSF point differs</title>
<style>body{{font:17px system-ui;max-width:1300px;margin:32px auto;background:#f4f4f4;color:#18232c}}img{{max-width:100%}}td,th{{padding:9px;text-align:left;border-bottom:1px solid #bbb}}table{{border-collapse:collapse}}a{{color:#176799}}</style>
<h1>Reversed quilt conversion versus direct PT</h1>
<p>Both saved images are 1440×2560 and use reversed view ordering. The quilt was rendered at 4096 spp; direct PT used 4096 spp per RGB subpixel. They do not use matching primary sampling and reconstruction filters.</p>
<table><tr><th>Image</th><th>Lit subpixels</th><th>Occupied rows</th><th>Peak linear value</th><th>Sum of RGB sample values</th><th>R/G/B hit counts</th></tr>{rows}</table>
<p>Here lit means strictly positive linear EXR value. Each lit pixel in these two captures has only one positive RGB channel, so lit-pixel counts equal lit-subpixel counts. RGB sums are not calibrated optical power.</p>
<h2>Identical crop, common display mapping</h2><p>Panel x=320–1119, y=1268–1291; standard sRGB transfer, no exposure adjustment, 2× nearest-neighbor enlargement.</p><a href="same-crop.png"><img src="same-crop.png"></a>
<h2>Why the footprint differs</h2>
<p>The source diameter is {result['scale']['emitterQuiltDiameterPixels']:.3f} quilt pixels. Each quilt pixel is an average of jittered rays over a pixel box. Each tile is only 372×682; converting it to a 1440×2560 panel stretches a tile pixel to 3.871×3.754 panel pixels. Bilinear reconstruction then spreads nonzero values to neighboring samples. The stored quilt values are fractional coverage estimates.</p>
<p>The direct run uses Point filtering. Every primary sample for a given RGB subpixel traces the same ray. It either hits the unit-emission source (1) or misses (0). Repeating 4096 times does not add antialiasing. The geometric source diameter is {result['scale']['emitterPanelDiameterPixels']:.3f} panel pixels, consistent with its four occupied rows.</p>
<p>The actual linear RGB sums are 34.774 versus 43.000: the quilt has more lit samples, but they are much weaker. Its peak is only 0.373, versus 1.000 for direct PT.</p>
<h2>Exact geometry and sampling controls</h2><p>All controls below are CPU analysis, not new renderer captures.</p><table><tr><th>Control</th><th>Lit subpixels</th><th>R/G/B counts</th></tr>{control_rows}</table>
<p>An independent ideal ray–sphere intersection calculation reproduces all 43 direct hits, with zero differences from the saved render. The direct pattern is consistent with the configured sampling, including zero red hits at this exact source placement. Replacing only bilinear lookup with nearest lookup on the saved quilt reduces 425 lit samples to 191. This isolates bilinear spreading; the nearest control still contains the quilt's coarse-pixel Box averaging.</p>
<h2>Other sampling differences</h2><p>For q=66×phase, reversed quilt cameras use u=32.5−floor(q), whereas direct Continuous uses u=33−q. Their maximum separation is half a view, or 9.205 mm. At this depth that moves the point by up to {disparity/2:.3f} panel pixels, larger than its 3.733-pixel geometric diameter. This changes which locations and channels light up.</p>
<p>The converter uses the shared RGB pixel center x+0.5. Direct PT uses physical RGB subpixel centers x+(c+0.5)/3. Camera aspect also differs: 372/682 for quilt versus 1440/2560 for direct, a 3.125% horizontal scale difference.</p>
<h2>Magnified common central patch</h2><p>Panel x=680–743, y=1268–1291, 9× nearest-neighbor enlargement.</p><img src="detail-crop.png">
<h2>Interpretation for the display test</h2><p>The user's observation that Studio and our converted quilt look similar is consistent with both displaying the same already filtered low-resolution quilt. It does not prove identical interlacing algorithms; no Studio output was measured here.</p>
<p>The direct Point stimulus is sharper but aliased; the quilt stimulus includes pixel averaging and reconstruction blur. A controlled comparison must match camera aspect, discrete/continuous view positions, RGB sampling coordinates, and the effective filter. Switching native direct PT to Box alone would not reproduce the quilt: native Box uses a coupled spatial–angular filter, while quilt Pixel2D averages spatially at fixed view and is later bilinearly reconstructed.</p>
<p><a href="summary.json">Metrics, controls and input hashes</a> · <a href="../../quilt-conversion/psf-interlaced.png">Converted quilt PNG</a> · <a href="../psf-direct-interlaced.png">Direct PT PNG</a></p>'''
    (OUT / 'report.html').write_text(report, encoding='utf8')
    print(json.dumps(dict(report=str(OUT / 'report.html'), actual=result['actual'], controls={k:v['litSubpixels'] for k,v in controls.items()}), indent=2))


if __name__ == '__main__':
    main()

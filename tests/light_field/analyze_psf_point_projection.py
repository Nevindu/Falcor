"""Analytic zero-size point projection; nearest assignment, no renderer launch.

Native direct assignment chooses the nearest pixel in each color channel's
sample lattice. It does not force the pixel to belong to the desired view:
the calibrated reversed interlacer must select that camera at the address.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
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

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
ASSETS = ROOT / 'data/light_field/psf_point_aligned'
LABELS = ['R', 'G', 'B']


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def project(settings, profile, width, height):
    """Continuous image EDGE coordinates: ordinary pixel centers are i+.5."""
    z0 = settings['convergenceDistanceMeters']
    z = z0 + settings['depthOffsetMeters']
    px, py = settings['emitterXYMeters']
    b = profile['camera']['viewSpacing']
    v = np.arange(profile['optics']['viewCount'], dtype='f8')
    ox = (v - .5 * (len(v) - 1)) * b
    focal = height * settings['focalLengthMillimeters'] / settings['frameHeightMillimeters']
    x = width / 2 + focal * (px / z + ox * (1 / z0 - 1 / z))
    y = np.full_like(x, height / 2 - focal * py / z)
    # Independent construction: intersect the line camera->point with the
    # common convergence plane and convert that plane position to film pixels.
    plane_x = ox + (px - ox) * z0 / z
    plane_y = py * z0 / z
    check_x = width / 2 + focal * plane_x / z0
    check_y = height / 2 - focal * plane_y / z0
    error = max(float(np.max(np.abs(x - check_x))), float(np.max(np.abs(y - check_y))))
    assert error < 1e-9
    return x, y, ox, error


def phase_views(x, y, channel, optics):
    """Falcor's staged FP32 calibration arithmetic, reversed nominal views."""
    x, y = np.asarray(x, dtype='f4'), np.asarray(y, dtype='f4')
    pitch, tilt, offset = [np.float32(optics[k]) for k in ('lineCount', 'tanTilt', 'offset')]
    tilted = (3 * y.astype('f8') * np.float64(tilt)).astype('f4')
    numerator = (np.float32(3) * x + np.float32(channel) + tilted) - offset
    raw = (numerator.astype('f8') / np.float64(pitch)).astype('f4')
    phase = raw - np.floor(raw)
    view = np.minimum((phase * np.float32(optics['viewCount'])).astype('i4'), optics['viewCount'] - 1)
    return optics['viewCount'] - 1 - view


def scalar_view(x, y, channel, optics):
    # Separate scalar oracle, with each binary32 rounding made explicit.
    f = lambda a: float(np.float32(a))
    numerator = f(f(3 * x + channel + f(3 * y * f(optics['tanTilt']))) - f(optics['offset']))
    raw = f(numerator / f(optics['lineCount']))
    raw_view = min(int(f((raw - math.floor(raw)) * optics['viewCount'])), optics['viewCount'] - 1)
    return optics['viewCount'] - 1 - raw_view


def nearest_lookup(size, source_size):
    p = np.arange(size, dtype='f4')
    q = np.clip((p + np.float32(.5)) * np.float32(source_size) / np.float32(size) - np.float32(.5), 0, source_size - 1)
    return np.minimum(np.floor(q + np.float32(.5)).astype('i4'), source_size - 1)


def image_stats(im, rows):
    ys, xs = np.where(np.any(im != 0, axis=2))
    return dict(litPixels=len(xs), litSubpixels=int(np.count_nonzero(im)),
        channelCounts=np.count_nonzero(im, axis=(0, 1)).tolist(),
        rowsInclusive=[int(ys.min()), int(ys.max())] if len(xs) else None,
        columnsInclusive=[int(xs.min()), int(xs.max())] if len(xs) else None,
        distinctSelectedViews=len(set(r['view'] for r in rows)),
        selectedViews=sorted(set(r['view'] for r in rows)),
        sumRGB=im.sum(axis=(0, 1), dtype='f8').tolist(),
        positiveMaskSHA256=hashlib.sha256(np.ascontiguousarray(im > 0, dtype='u1').tobytes()).hexdigest())


def save_image(folder, stem, im):
    assert im.dtype == np.float32 and np.all((im == 0) | (im == 1))
    png = folder / (stem + '.png')
    exr = folder / (stem + '.exr')
    Image.fromarray((im * 255).astype('u1')).save(png)
    OpenEXR.File({}, {'RGB': np.ascontiguousarray(im)}).write(str(exr))
    with OpenEXR.File(str(exr)) as check:
        assert np.array_equal(im, check.channels()['RGB'].pixels)
    assert np.array_equal(np.asarray(Image.open(png)), (im * 255).astype('u1'))


def table(rows, fields):
    return '<table><thead><tr>' + ''.join('<th>' + html.escape(f) + '</th>' for f in fields) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + html.escape(str(row[f])) + '</td>' for f in fields) + '</tr>' for row in rows) + '</tbody></table>'


def main(out):
    start = time.perf_counter()
    assert out.drive.upper() == 'D:' and (out / 'benchmark-registration.json').exists()
    assert not (out / 'plan.json').exists(), 'Preserve prior attempts.'
    assert shutil.disk_usage(out).free > 2 * 2**30
    for name in ['analysis', 'images', 'inputs', 'scratch']:
        (out / name).mkdir()
    os.environ['MPLCONFIGDIR'] = str(out / 'scratch/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    s, profile = read(ASSETS / 'settings.json'), read(ASSETS / 'calibration.json')
    for name in ['settings.json', 'calibration.json']:
        shutil.copy2(ASSETS / name, out / 'inputs' / name)
    shutil.copy2(__file__, out / 'analysis-source.py')
    optics = profile['optics']
    assert profile['panel']['subpixelOrder'] == LABELS and profile['panel']['origin'] == 'topLeft'
    views = optics['viewCount']
    pw, ph = [profile['panel'][k] for k in ('width', 'height')]
    qw, qh = s['quiltDimensions']; cols, grids_y = s['quiltGrid']
    tw, th = qw // cols, qh // grids_y
    assert cols * grids_y == views and qw % cols == qh % grids_y == 0
    actual_profile = json.loads(json.dumps(profile))
    actual_profile['optics']['reverseViews'] = True
    write(out / 'inputs/reversed-calibration.json', actual_profile)
    point = [*s['emitterXYMeters'], -(s['convergenceDistanceMeters'] + s['depthOffsetMeters'])]
    plan = dict(operation='Analytic zero-size point projection; no PT render',
        pointWorldMeters=point, convergenceDistanceMeters=s['convergenceDistanceMeters'],
        offsetBehindConvergenceMeters=s['depthOffsetMeters'], emitterDiameterMeters=0,
        previousSphereDiameterMeters=s['emitterDiameterMeters'],
        panelDimensions=[pw, ph], quiltDimensions=[qw, qh], tileDimensions=[tw, th], quiltGrid=[cols, grids_y],
        viewCount=views, reverseViews=True, interlacedViewMode='DiscreteNominal',
        sourceQuiltStoredViewOrder='Normal, view 0 bottom-left; reverse only during display selection',
        sourceValueRGB=[1, 1, 1], sourceMeaning='Unit binary diagnostic impulse per view/channel, not radiometrically normalized energy',
        projectionPrecision='Float64 ideal off-axis geometry from saved settings; staged Falcor FP32 optical phase',
        quiltAssignment='Nearest common RGB pixel center, index floor(projected edge coordinate)',
        directAssignment='Nearest pixel on each channel lattice: x=floor(projected edge x-(c+.5)/3+.5), y=floor(projected edge y); keep only if calibrated view matches',
        controlAssignment='Nearest common RGB pixel: x=floor(projected edge x), y=floor(projected edge y); keep each channel only if calibrated view matches',
        rounding='Exact half-way ties go to larger index; drop out-of-frame projections; no forced angular reassignment',
        lookup='Nearest quilt-to-panel at shared RGB pixel center, same mapping as existing converter',
        filters='Nearest raster assignment and nearest lookup; not zero-area emitter camera-ray intersection',
        cameraAspect=dict(quilt=tw / th, native=pw / ph),
        seeds=None, spp=None, timing='CPU analytic construction and file generation; not a renderer performance comparison',
        calibrationQualification=profile['provenance']['note'])
    write(out / 'plan.json', plan)
    qx, qy, origin_x, q_error = project(s, profile, tw, th)
    dx, dy, _, d_error = project(s, profile, pw, ph)
    qix, qiy = np.floor(qx).astype('i4'), np.floor(qy).astype('i4')
    projections = []
    quilt = np.zeros((qh, qw, 3), dtype='f4')
    for v in range(views):
        assert 0 <= qix[v] < tw and 0 <= qiy[v] < th
        atlas_x, atlas_y = (v % cols) * tw + qix[v], (grids_y - 1 - v // cols) * th + qiy[v]
        quilt[atlas_y, atlas_x] = 1
        projections.append(dict(view=v, camera_x_m=float(origin_x[v]),
            quilt_x_center_index=float(qx[v] - .5), quilt_y_center_index=float(qy[v] - .5),
            quilt_nearest_x=int(qix[v]), quilt_nearest_y=int(qiy[v]), atlas_x=int(atlas_x), atlas_y=int(atlas_y),
            native_x_edge=float(dx[v]), native_y_edge=float(dy[v]),
            native_nearest_R=int(math.floor(dx[v] - 1/6 + .5)),
            native_nearest_G=int(math.floor(dx[v])), native_nearest_B=int(math.floor(dx[v] - 5/6 + .5))))
    save_csv(out / 'analysis/view-projections.csv', projections)
    write(out / 'analysis/view-projections.json', projections)
    save_image(out / 'images', 'analytic-quilt', quilt)
    assert np.count_nonzero(np.any(quilt, axis=2)) == views

    converted = np.zeros((ph, pw, 3), dtype='f4')
    direct = np.zeros_like(converted)
    rgb_control = np.zeros_like(converted)
    map_x, map_y = nearest_lookup(pw, tw), nearest_lookup(ph, th)
    # Full gather construction uses exactly one calibrated view per address.
    xs = np.arange(pw)[None, :]
    for y0 in range(0, ph, 128):
        y1 = min(y0 + 128, ph)
        ys = np.arange(y0, y1)[:, None]
        for ch in range(3):
            v = phase_views(xs, ys, ch, optics)
            atlas_x = (v % cols) * tw + map_x[None, :]
            atlas_y = (grids_y - 1 - v // cols) * th + map_y[y0:y1, None]
            converted[y0:y1, :, ch] = quilt[atlas_y, atlas_x, ch]
            nearest_x = np.floor(dx[v] - (ch + .5) / 3 + .5).astype('i4')
            nearest_y = np.floor(dy[v]).astype('i4')
            direct[y0:y1, :, ch] = (xs == nearest_x) & (ys == nearest_y)
            rgb_control[y0:y1, :, ch] = (xs == np.floor(dx[v])) & (ys == nearest_y)

    # Independent sparse scatter oracle enumerates only source impulses and
    # every possible mapped pixel, then evaluates optical phase with scalars.
    expected = {k: set() for k in ['quilt_to_interlaced', 'direct_native', 'direct_rgb_control']}
    candidates = []
    for v in range(views):
        for y in np.flatnonzero(map_y == qiy[v]):
            for x in np.flatnonzero(map_x == qix[v]):
                for ch in range(3):
                    if scalar_view(int(x), int(y), ch, optics) == v:
                        expected['quilt_to_interlaced'].add((int(y), int(x), ch))
        for method in ['direct_native', 'direct_rgb_control']:
            for ch in range(3):
                offset = (ch + .5) / 3 if method == 'direct_native' else .5
                x, y = math.floor(dx[v] - offset + .5), math.floor(dy[v])
                in_frame = 0 <= x < pw and 0 <= y < ph
                selected = scalar_view(x, y, ch, optics) if in_frame else -1
                accepted = in_frame and selected == v
                candidates.append(dict(method=method, view=v, channel=LABELS[ch], x=x, y=y,
                    selected_view=selected, kept=accepted,
                    projected_x_edge=float(dx[v]), projected_y_edge=float(dy[v]),
                    residual_x_pixels=float(dx[v] - (x + offset)), residual_y_pixels=float(dy[v] - (y + .5))))
                if accepted:
                    expected[method].add((y, x, ch))
    save_csv(out / 'analysis/direct-assignment-candidates.csv', candidates)

    images = dict(quilt_to_interlaced=converted, direct_native=direct, direct_rgb_control=rgb_control)
    locations, stats = {}, {}
    for method, im in images.items():
        actual = {tuple(map(int, p)) for p in np.argwhere(im != 0)}
        assert actual == expected[method], method
        rows = []
        for y, x, ch in sorted(actual):
            v = scalar_view(x, y, ch, optics)
            rows.append(dict(x=x, y=y, channel=LABELS[ch], channel_index=ch,
                physical_subpixel_index=3*x+ch, physical_subpixel_center_x=x+(ch+.5)/3,
                view=v, raw_view=views-1-v, camera_x_m=float(origin_x[v]), value=1,
                source_quilt_x=int(qix[v]), source_quilt_y=int(qiy[v]),
                projected_native_x_edge=float(dx[v]), projected_native_y_edge=float(dy[v])))
        assert rows, method
        locations[method] = rows
        stats[method] = image_stats(im, rows)
        save_csv(out / 'analysis' / (method + '-locations.csv'), rows)
        write(out / 'analysis' / (method + '-locations.json'), rows)
        save_image(out / 'images', method.replace('_', '-'), im)
    shared = expected['quilt_to_interlaced'] & expected['direct_native']
    union = expected['quilt_to_interlaced'] | expected['direct_native']
    per_view = []
    for v in range(views):
        row = dict(view=v)
        for method in images:
            row[method] = sum(r['view'] == v for r in locations[method])
        per_view.append(row)
    save_csv(out / 'analysis/per-view-counts.csv', per_view)

    # A separate mapped-ray control evaluates the analytic quilt's quantized
    # impulse directly at the selected quilt sample, without reading its atlas.
    control_mismatches = 0
    for y0 in range(0, ph, 128):
        y1 = min(y0 + 128, ph); ys = np.arange(y0, y1)[:, None]
        for ch in range(3):
            v = phase_views(xs, ys, ch, optics)
            control = (map_x[None, :] == qix[v]) & (map_y[y0:y1, None] == qiy[v])
            control_mismatches += int(np.count_nonzero(control != converted[y0:y1, :, ch]))
    assert control_mismatches == 0

    # Record robustness to FP32 parameter rounding without changing the stated
    # Float64 analytic source geometry or importing the mesh's finite extent.
    sf, pf = json.loads(json.dumps(s)), json.loads(json.dumps(profile))
    for key in ['convergenceDistanceMeters', 'depthOffsetMeters', 'focalLengthMillimeters', 'frameHeightMillimeters']:
        sf[key] = float(np.float32(sf[key]))
    sf['emitterXYMeters'] = [float(np.float32(a)) for a in sf['emitterXYMeters']]
    pf['camera']['viewSpacing'] = float(np.float32(pf['camera']['viewSpacing']))
    ax, ay, _, _ = project(sf, pf, tw, th)
    bx, by, _, _ = project(sf, pf, pw, ph)
    rounding_changes = int(np.count_nonzero(np.floor(ax) != qix) + np.count_nonzero(np.floor(ay) != qiy))
    for ch in range(3):
        rounding_changes += int(np.count_nonzero(np.floor(bx-(ch+.5)/3+.5) != np.floor(dx-(ch+.5)/3+.5)))
    rounding_changes += int(np.count_nonzero(np.floor(by) != np.floor(dy)))
    assert rounding_changes == 0
    checks = dict(passed=True, sourceQuiltLitRGBPixels=views,
        sparseScatterMatchesFullGather=True, mappedQuiltControlMismatchComponents=control_mismatches,
        geometricProjectionOracleMaxErrorPixels=max(q_error, d_error),
        parameterFP32RoundingChanges=rounding_changes, pngAndEXRRoundtripExact=True,
        geometry='Zero-size point; sphere diameter is not used in projection or assignment')
    write(out / 'analysis/validation.json', checks)

    # Shared axes show actual physical subpixel centers; tables retain integer
    # panel pixel + channel, so plotted and recorded addresses are unambiguous.
    all_rows = [r for rows in locations.values() for r in rows]
    xmin = min(r['x'] for r in all_rows) - 16; xmax = max(r['x'] for r in all_rows) + 16
    ymin = min(r['y'] for r in all_rows) - 1; ymax = max(r['y'] for r in all_rows) + 1
    colors = ['#da2938', '#168246', '#235ed6']
    fig, axes = plt.subplots(2, 1, figsize=(15, 5.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, method, title in zip(axes, ['quilt_to_interlaced', 'direct_native'],
        ['Quilt to interlaced: nearest RGB pixel per view, then nearest lookup',
         'Direct interlaced: nearest sample in each native color-channel grid']):
        rows = locations[method]
        for ch, color in zip(LABELS, colors):
            cr = [r for r in rows if r['channel'] == ch]
            ax.scatter([r['physical_subpixel_center_x'] for r in cr], [r['y'] for r in cr], c=color, label=f'{ch}: {len(cr)}', s=32)
        ax.set_title(title + f' — {len(rows)} lit subpixels', fontsize=11, loc='left')
        ax.set_ylabel('Panel row y'); ax.set_ylim(ymax+.3, ymin-.3)
        ax.set_xlim(xmin, xmax); ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.grid(alpha=.22)
        ax.legend(loc='upper right', ncol=3, fontsize=9)
        if method == 'direct_native':
            for i, r in enumerate(rows):
                ax.annotate(f"({r['x']}, {r['y']}, {r['channel']})\nview {r['view']}",
                    (r['physical_subpixel_center_x'], r['y']), xytext=(0, 16 if i%2 == 0 else -32),
                    textcoords='offset points', ha='center', fontsize=8)
    axes[-1].set_xlabel('Panel x coordinate (dots at physical RGB subpixel centers)')
    fig.suptitle('Analytic point at depth 1.5 m | convergence 1.2 m | reversed discrete views', fontsize=13)
    fig.savefig(out / 'analysis/lit-locations.png', dpi=160)
    fig.savefig(out / 'analysis/lit-locations.svg'); plt.close(fig)
    # Expanded RGB-stripe diagnostic: show each channel as its own cell.
    crop_y0, crop_y1 = ymin, ymax+1
    stripe_width = 3 * (xmax-xmin+1)
    canvas = Image.new('RGB', (stripe_width, (crop_y1-crop_y0)*3), (15, 15, 15))
    for row_index, method in enumerate(images):
        a = np.zeros((crop_y1-crop_y0, stripe_width, 3), dtype='u1')
        for r in locations[method]:
            a[r['y']-crop_y0, 3*(r['x']-xmin)+r['channel_index'], r['channel_index']] = 255
        canvas.paste(Image.fromarray(a), (0, row_index*(crop_y1-crop_y0)))
    canvas.resize((stripe_width, canvas.height*12), Image.Resampling.NEAREST).save(out / 'analysis/subpixel-stripes.png')

    summary = dict(operation=plan['operation'], pointWorldMeters=point, reverseViews=True,
        quilt=dict(litRGBPixels=views, litRGBComponents=views*3, perViewNearestPixels=1),
        outputs=stats, sharedLitSubpixels=len(shared), unionLitSubpixels=len(union),
        quiltOnlyLitSubpixels=len(expected['quilt_to_interlaced']-expected['direct_native']),
        directOnlyLitSubpixels=len(expected['direct_native']-expected['quilt_to_interlaced']),
        directLocations=locations['direct_native'],
        checks=checks, cpuAnalysisAndIOSeconds=time.perf_counter()-start,
        qualification='Nearest assignment is a binary digital stimulus, not an energy-normalized image or measured optical PSF. Direct compares each channel on its own native lattice; the separate common-RGB-pixel control specifies the alternate convention.')
    write(out / 'analysis/summary.json', summary)
    names = dict(quilt_to_interlaced='Quilt → interlaced', direct_native='Direct, native RGB sample centers', direct_rgb_control='Control: direct, common RGB pixel center')
    stats_rows = [dict(Method=names[m], **{'Lit subpixels':d['litSubpixels'], 'R/G/B':d['channelCounts'],
        'Rows (inclusive)':d['rowsInclusive'], 'Columns (inclusive)':d['columnsInclusive'], 'Views represented':d['distinctSelectedViews']}) for m,d in stats.items()]
    image_links = ''.join(f'<li>{names[m]}: <a href="../images/{m.replace("_","-")}.png">panel PNG</a> · <a href="../images/{m.replace("_","-")}.exr">linear EXR</a> · <a href="{m}-locations.csv">all locations CSV</a> · <a href="{m}-locations.json">JSON</a></li>' for m in images)
    location_tables = ''.join(f'<details {"open" if m == "direct_native" else ""}><summary>{names[m]} — all {len(rows)} lit addresses</summary>{table(rows,["x","y","channel","physical_subpixel_index","view","source_quilt_x","source_quilt_y"])}</details>' for m,rows in locations.items())
    page = f'''<!doctype html><meta charset="utf-8"><title>Analytic point: nearest quilt and direct interlacing</title>
<style>body{{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 18px;background:#f5f6f8;color:#17202b}}img{{max-width:100%}}table{{border-collapse:collapse;margin:18px 0}}th,td{{padding:8px 12px;border-bottom:1px solid #ccd1d8;text-align:left}}th{{background:#e4eaf0}}a{{color:#14559b}}details{{margin:20px 0}}summary{{font-weight:600;cursor:pointer}}code{{background:#e6e9ee;padding:2px 4px}}</style>
<h1>Analytic point projection: nearest assignment</h1>
<p>Exact source point <strong>({point[0]:.12g}, {point[1]:.12g}, {point[2]:.12g}) m</strong>; depth 1.5 m, convergence 1.2 m, 0.3 m behind the focal plane. Same X/Y as the aligned PSF scene. Zero source diameter. This was computed analytically; no PT render or spp is involved.</p>
<p>66 off-axis cameras, spacing {profile['camera']['viewSpacing']*1000:.6f} mm; 4092×4092 quilt (11×6 tiles of 372×682), 1440×2560 panel. Reversed DiscreteNominal view selection for every RGB subpixel; stored source quilt remains in ordinary view order.</p>
{table(stats_rows,list(stats_rows[0]))}
<p>The analytic quilt contains exactly <strong>66 white RGB pixels</strong>, one per view. The main two panel patterns share {len(shared)} lit subpixels; {summary['quiltOnlyLitSubpixels']} are quilt-only and {summary['directOnlyLitSubpixels']} are direct-only.</p>
<img src="lit-locations.png" alt="All lit physical subpixel locations in the two main images">
<h2>Assignment rule</h2>
<p>Projection coordinates use image edges: an ordinary RGB pixel center is (x+0.5,y+0.5). Quilt projection uses its tile aspect. We assign a unit white impulse to <code>(floor(projectedX),floor(projectedY))</code> in each view, then use the existing converter's calibrated view selection and nearest, clamped spatial lookup.</p>
<p>The main direct result preserves Falcor's native sample centers: component c is at <code>(x+(c+0.5)/3,y+0.5)</code>. In each view and channel we choose <code>x=floor(projectedX-(c+0.5)/3+0.5)</code> and <code>y=floor(projectedY)</code>. We retain that address only if its calibrated reversed view is the source view. We never move the impulse farther away to force a particular view to appear.</p>
<p>This is nearest assignment <em>within each color-channel lattice</em>, whose horizontal spacing is one panel pixel. It is not integration over a 1/3-pixel-wide physical stripe. The common-RGB-pixel control uses the same <code>floor(projectedX)</code> for all channels. These two explicit conventions produce different counts.</p>
<p>Both methods use the same 3D point and vertical FOV, but retain their existing camera aspects: 372/682 for quilt views and 1440/2560 for native direct. Therefore this comparison includes both quilt spatial quantization and the existing aspect convention. It is not the previous QuiltNearest matched-ray test. A supplementary computation of the quantized quilt impulse at matched quilt coordinates agrees with the converted image at every panel component ({control_mismatches} mismatches).</p>
<p>A true point is geometrically projected to fractional coordinates before rounding. Nearest assignment deliberately introduces a finite sampling cell and quantization; it is not a camera ray intersecting zero-size geometry. Values are binary unit impulses, so counts/sums describe coverage, not equal total emitted power or optical brightness.</p>
<h2>Images and exact addresses</h2><ul>{image_links}
<li><a href="../images/analytic-quilt.png">Full analytic quilt PNG</a> · <a href="../images/analytic-quilt.exr">EXR</a> · <a href="view-projections.csv">66 continuous projections and assigned pixels</a></li>
<li><a href="direct-assignment-candidates.csv">All 396 direct/control channel assignments, including view mismatches</a> · <a href="per-view-counts.csv">Counts per view</a></li></ul>
<p>Coordinates below are zero-based with top-left origin. View is the physical camera index after reversal. The flattened physical horizontal subpixel index is 3x+c. PNGs are already interlaced; display at 1:1 without applying another interlacer.</p>
{location_tables}
<h2>Checks and scope</h2><p>Independent projection through the convergence plane agrees within {max(q_error,d_error):.3g} pixel. Independent sparse scatter and full-panel gather produce identical complete masks. Rounding geometry parameters to FP32 changes {rounding_changes} assignments. Saved EXR and PNG values round-trip exactly. Calibration remains the saved Go defaults, not a measurement of an individual device.</p>
<p>This is a digital geometric impulse experiment, not an optical PSF measurement. Sparse view selection can discard a source view's nearest sample; no rule guarantees all 66 cameras appear in the panel pattern.</p>
<p><a href="summary.json">Summary</a> · <a href="validation.json">Validation</a> · <a href="../plan.json">Exact definitions</a> · <a href="../manifest.json">Provenance</a></p>'''
    (out / 'analysis/report.html').write_text(page,encoding='utf8')
    source_paths = [Path(__file__), ASSETS/'settings.json', ASSETS/'calibration.json',
        ROOT/'tests/light_field/convert_psf_quilt_interlaced.py', ROOT/'Source/Modules/ReSTIRPathTracing/LightField.slang']
    manifest = dict(createdUTC=datetime.now(timezone.utc).isoformat(), rendererLaunched=False,
        inputs={str(p):sha(p) for p in source_paths},
        runtime=dict(python=sys.version,numpy=np.__version__,OpenEXR=OpenEXR.__version__,matplotlib=matplotlib.__version__),
        outputs={str(p.relative_to(out)):sha(p) for p in out.rglob('*')
                 if p.is_file() and 'scratch' not in p.parts and p.suffix != '.log'})
    write(out/'manifest.json',manifest)
    write(out/'completion.json',dict(complete=True,operation=plan['operation'],rendererLaunched=False,
        validationPassed=True,report=str(out/'analysis/report.html'),results=stats))
    subprocess.run([sys.executable,'-B',str(WORK/'benchmarks/manage.py'),'refresh'],cwd=WORK,check=True)
    print(json.dumps(summary,indent=2))
    print('COMPLETE '+str(out/'analysis/report.html'),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    main(parser.parse_args().out.resolve())

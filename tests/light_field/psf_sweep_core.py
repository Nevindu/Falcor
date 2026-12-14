"""Pure CPU geometry and sparse sampling for the PSF disparity experiment.

No renderer, filesystem writes, or third-party imports at module import time.
Coordinates use image edges; pixel centers are i + .5.
"""
from __future__ import annotations

import math
import struct

CHANNELS = ('R', 'G', 'B')


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def selected_view(x, y, channel, optics):
    """Staged FP32 calibration matching LightField.phase(), nominal views."""
    tilt, pitch, offset = (f32(optics[k]) for k in ('tanTilt', 'lineCount', 'offset'))
    numerator = f32(f32(3*x + channel + f32(3*y*tilt)) - offset)
    raw = f32(numerator / pitch)
    view = min(int(f32((raw - math.floor(raw))*optics['viewCount'])), optics['viewCount']-1)
    return optics['viewCount']-1-view if optics['reverseViews'] else view


def tile_dimensions(settings):
    return tuple(q//g for q, g in zip(settings['quiltDimensions'], settings['quiltGrid']))


def focal_pixels(settings, height):
    return height*settings['focalLengthMillimeters']/settings['frameHeightMillimeters']


def disparity(settings, profile, depth, height):
    return focal_pixels(settings, height)*profile['camera']['viewSpacing']*(
        1/settings['convergenceDistanceMeters'] - 1/depth)


def depth_from_disparity(settings, profile, value):
    focal = focal_pixels(settings, tile_dimensions(settings)[1])
    inverse = 1/settings['convergenceDistanceMeters'] - value/(focal*profile['camera']['viewSpacing'])
    if not math.isfinite(inverse) or inverse <= 0:
        raise ValueError('Disparity has no finite positive camera-space depth')
    return 1/inverse


def project(settings, profile, width, height, view):
    z0 = settings['convergenceDistanceMeters']
    z = z0 + settings['depthOffsetMeters']
    X, Y = settings['emitterXYMeters']
    ox = (view-(profile['optics']['viewCount']-1)/2)*profile['camera']['viewSpacing']
    focal = focal_pixels(settings, height)
    return width/2+focal*(X/z+ox*(1/z0-1/z)), height/2-focal*Y/z


def nearest_lookup(pixel, panel_size, source_size):
    value = f32(f32(f32(pixel+.5)*source_size)/panel_size)
    value = min(max(f32(value-.5), 0), source_size-1)
    return min(math.floor(f32(value+.5)), source_size-1)


def make_cases(settings, profile, config):
    """Keep X/Z and Y/Z fixed so depth alone changes the EPI slope."""
    import copy
    z_ref = settings['convergenceDistanceMeters']+settings['depthOffsetMeters']
    result = []
    if config['includeReferenceCase']:
        result.append(dict(id='reference', kind='regression', depthMeters=z_ref,
                           disparityQuiltPixelsPerView=disparity(settings, profile, z_ref, tile_dimensions(settings)[1]),
                           settings=copy.deepcopy(settings)))
    for i, d in enumerate(config['disparitiesQuiltPixelsPerView']):
        z = depth_from_disparity(settings, profile, d)
        s = copy.deepcopy(settings)
        s['depthOffsetMeters'] = z-settings['convergenceDistanceMeters']
        s['emitterXYMeters'] = [v*z/z_ref for v in settings['emitterXYMeters']]
        if config.get('sourcePolicy') == 'fixed-quilt-pixel-diameter-and-radiance':
            s['emitterDiameterMeters'] = config['sourcePixelDiameter']*z/focal_pixels(settings,tile_dimensions(settings)[1])
        result.append(dict(id=f'depth-{i:02d}', kind='sweep', depthMeters=z,
                           disparityQuiltPixelsPerView=d, settings=s))
    return result


def sample_record(x, y, channel, value, view, settings, profile, route):
    pw, ph = (profile['panel'][k] for k in ('width', 'height'))
    if route == 'direct':
        width, height = pw, ph
        rx, ry = x+(channel+.5)/3, y+.5
        units = 'native panel pixels'
    else:
        width, height = tile_dimensions(settings)
        rx = nearest_lookup(x, pw, width)+.5
        ry = nearest_lookup(y, ph, height)+.5
        units = 'quilt tile pixels'
    ideal_x, ideal_y = project(settings, profile, width, height, view)
    return dict(x=int(x), y=int(y), channel=CHANNELS[channel], channelIndex=int(channel),
                view=int(view), value=float(value), physicalSubpixelX=x+(channel+.5)/3,
                rayX=rx, rayY=ry, idealX=ideal_x, idealY=ideal_y,
                residualX=rx-ideal_x, residualY=ry-ideal_y, residualUnits=units)


def analytic_samples(settings, profile, route):
    """Nearest unit impulse; retain only addresses selecting the source camera.

The direct branch never moves a sample farther to force angular coverage.
The quilt branch is a sparse evaluation of nearest quilt interlacing and does
not need to allocate a full source atlas.
"""
    if route not in ('direct', 'quilt-nearest'):
        raise ValueError(route)
    pw, ph = (profile['panel'][k] for k in ('width', 'height'))
    tw, th = tile_dimensions(settings)
    rows, rejected = [], []
    if route == 'quilt-nearest':
        inverse_x, inverse_y = {}, {}
        for x in range(pw):
            inverse_x.setdefault(nearest_lookup(x, pw, tw), []).append(x)
        for y in range(ph):
            inverse_y.setdefault(nearest_lookup(y, ph, th), []).append(y)
    for v in range(profile['optics']['viewCount']):
        px, py = project(settings, profile, pw if route == 'direct' else tw,
                         ph if route == 'direct' else th, v)
        if route == 'direct':
            candidates = [(math.floor(px-(c+.5)/3+.5), math.floor(py), c) for c in range(3)]
        else:
            candidates = [(x,y,c) for x in inverse_x.get(math.floor(px), [])
                          for y in inverse_y.get(math.floor(py), []) for c in range(3)]
        for x, y, c in candidates:
            inside = 0 <= x < pw and 0 <= y < ph
            actual = selected_view(x,y,c,profile['optics']) if inside else None
            if inside and actual == v:
                rows.append(sample_record(x,y,c,1,v,settings,profile,route))
            else:
                rejected.append(dict(x=x,y=y,channel=CHANNELS[c],intendedView=v,
                                     selectedView=actual,reason='view mismatch' if inside else 'outside panel'))
    rows.sort(key=lambda r:(r['y'],r['x'],r['channelIndex']))
    return rows, rejected


def summarize(rows, view_count):
    """Sample sums are not emitted power. Empty responses have undefined widths."""
    per_view = [dict(view=v,R=0.,G=0.,B=0.,sum=0.,count=0) for v in range(view_count)]
    channels = {}
    for row in rows:
        entry = per_view[row['view']]
        entry[row['channel']] += row['value']
        entry['sum'] += row['value']
        entry['count'] += 1
    for label in CHANNELS:
        subset = [r for r in rows if r['channel']==label]
        total = sum(r['value'] for r in subset)
        mx = sum(r['value']*r['residualX'] for r in subset)/total if total else None
        my = sum(r['value']*r['residualY'] for r in subset)/total if total else None
        channels[label] = dict(count=len(subset),sampleSum=total,
            representedViews=len({r['view'] for r in subset}),
            centroidResidualX=mx,centroidResidualY=my,
            rmsResidualX=math.sqrt(sum(r['value']*r['residualX']**2 for r in subset)/total) if total else None,
            rmsResidualY=math.sqrt(sum(r['value']*r['residualY']**2 for r in subset)/total) if total else None,
            standardDeviationX=math.sqrt(sum(r['value']*(r['residualX']-mx)**2 for r in subset)/total) if total else None)
    count = len({r['view'] for r in rows})
    summary = dict(litSubpixels=len(rows),litPixels=len({(r['x'],r['y']) for r in rows}),
        representedViews=count,missingViewFraction=1-count/view_count,channels=channels,
        residualUnits=rows[0]['residualUnits'] if rows else None,
        signalBounds=[min(r['x'] for r in rows),min(r['y'] for r in rows),
                      max(r['x'] for r in rows),max(r['y'] for r in rows)] if rows else None,
        qualification='Coverage and sample-value sums, not optical angular PSF or radiometric throughput; widths exclude intended parallax.')
    return summary, per_view

"""Render the aligned PSF quilt and direct interlaced PT, then convert the quilt."""
import argparse
import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont
from single_view_equal_time import read, write, sha, IGNORE, subset
from benchmark_quilt_pure_epi import runtime_hashes
from convert_psf_quilt_interlaced import run as interlace

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
PRIOR = Path('D:/Falcor9-Benchmarks/psf-point-quilt-4096spp/20261119T222003444268Z')
ASSETS = ROOT / 'data/light_field/psf_point_aligned'


def load_rgb(path):
    with OpenEXR.File(str(path)) as image:
        result = next(iter(image.channels().values())).pixels[..., :3].copy()
    assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
    return result


def display(values):
    values = np.clip(values, 0, 1)
    return Image.fromarray(np.rint(255 * np.where(values <= .0031308, values * 12.92,
        1.055 * values ** (1 / 2.4) - .055)).astype('u1'))


def stats(im):
    yy, xx = np.where(np.any(im > 0, axis=2))
    return dict(litPixels=len(xx), litSubpixels=int(np.count_nonzero(im)),
        signalBoundingBox=[int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1] if len(xx) else None,
        occupiedRows=len(np.unique(yy)), peak=float(im.max()),
        channelCounts=np.count_nonzero(im, axis=(0, 1)).tolist(),
        sumRGB=im.sum(axis=(0, 1), dtype='f8').tolist())


def prepare(out):
    assert out.drive.upper() == 'D:' and (out / 'benchmark-registration.json').exists()
    assert not (out / 'manifest.json').exists(), 'Preserve existing attempts.'
    assert shutil.disk_usage(out).free > 8 * 2**30
    parent = read(PRIOR / 'manifest.json')
    assert runtime_hashes(PRIOR / 'runtime') == parent['runtimeHashes']
    print('Freezing aligned scene and original PSF runtime on D:', flush=True)
    shutil.copytree(PRIOR / 'runtime', out / 'runtime', ignore=IGNORE)
    (out / 'analysis').mkdir()
    shutil.copy2(__file__, out / 'controller.py')
    shutil.copy2(Path(__file__).with_name('convert_psf_quilt_interlaced.py'), out / 'converter-source.py')
    inputs = [out / 'controller.py', out / 'converter-source.py']
    s = read(ASSETS / 'settings.json')
    for label, representation in [('quilt', 'Quilt'), ('direct', 'DirectInterlaced')]:
        job = out / label
        assets = job / 'data/light_field/psf_point'
        shutil.copytree(ASSETS, assets)
        profile = read(assets / 'calibration.json')
        profile['optics']['reverseViews'] = label == 'direct'
        write(assets / 'calibration.json', profile)
        options = dict(samplesPerPixel=64, tracePassMode='MinimalPayload', useReSTIRPT=False,
            useRTXDI=False, useNEE=False, maxSurfaceBounces=1, maxDiffuseBounces=1,
            maxSpecularBounces=1, maxTransmissionBounces=0, colorFormat='RGBA32F',
            reSTIRPathTracingOptions=dict(useTemporalResampling=False),
            lightFieldOptions=dict(representation=representation,
                interlacedViewMode='DiscreteNominal' if label == 'direct' else 'Continuous',
                calibrationProfile=str(assets / 'calibration.json'),
                convergenceDistance=s['convergenceDistanceMeters'], filter='Point',
                quiltGrid=s['quiltGrid'], quiltAspectRatio=0.0, quiltFilter='Pixel2D',
                primarySampling='Independent', repurposing=False, separatePrimaryEmission=False,
                neighbors='QuiltEPIDisk' if label == 'quilt' else 'SpatialOnly', rounds=1))
        for folder in ['scripts', 'analysis', 'scratch', 'local-appdata']:
            (job / folder).mkdir()
        graph = "from falcor import *\nLightFieldPSF = RenderGraph('PSFAlignedPoint')\n"
        graph += f"LightFieldPSF.addPass(createPass('PathTracer', {options!r}), 'PathTracer')\n"
        graph += "LightFieldPSF.addPass(createPass('AccumulatePass', {'enabled': True, 'precisionMode': 'Double', 'autoReset': False, 'maxFrameCount': 0}), 'Accumulate')\n"
        graph += "LightFieldPSF.addEdge('PathTracer.color', 'Accumulate.input')\nLightFieldPSF.markOutput('Accumulate.output')\n"
        ast.parse(graph)
        (job / 'scripts/LightFieldPSF.py').write_text(graph)
        worker = (PRIOR / 'worker.py').read_text()
        if label == 'direct':
            worker = worker.replace('quilt frames', 'direct-interlaced frames').replace('PSF_QUILT_COMPLETE', 'PSF_DIRECT_COMPLETE')
        (job / 'worker.py').write_text(worker)
        plan = dict(dimensions=s['quiltDimensions'] if label == 'quilt' else [1440, 2560],
            scene=str(assets / 'point_source.pyscene'), sourceSettings=s, options=options,
            spp=4096, sppPerFrame=64, frames=64, seeds=[1410000001 + 104729 * i for i in range(64)],
            renderer='Native PT', filter='Point', representation=representation,
            reverseViews=label == 'direct', interlacedViewMode=options['lightFieldOptions']['interlacedViewMode'],
            primaryEmissionIncluded=True, accumulation='Double', temporalReuse=False, denoising=False,
            toneMapping=False, timing='Fenced render frames; compilation/warmup/capture excluded, no performance comparison.')
        write(job / 'plan.json', plan)
        inputs += [p for p in assets.iterdir() if p.is_file()]
        inputs += [job / 'plan.json', job / 'worker.py', job / 'scripts/LightFieldPSF.py']
    write(out / 'plan.json', dict(sceneVariant='psf_point_aligned', sourceSettings=s,
        jobs=['quilt', 'direct'], spp=4096, primaryFilter='Point',
        mainQuiltConversion=dict(reverseViews=True, spatialFilter='Nearest'),
        supplementalQuiltConversion=dict(reverseViews=True, spatialFilter='Bilinear'),
        directViewMode='DiscreteNominal', directReverseViews=True, outputsOnD=True))
    inputs.append(out / 'plan.json')
    manifest = dict(parentRun=str(PRIOR), parentManifestSHA256=sha(PRIOR / 'manifest.json'),
        runtimeHashes=runtime_hashes(out / 'runtime'), parentSourceHashes=parent['sourceHashes'],
        sourceAssetHashes={str(p): sha(p) for p in ASSETS.iterdir() if p.is_file()},
        inputs={str(p.relative_to(out)): sha(p) for p in inputs})
    assert manifest['runtimeHashes'] == parent['runtimeHashes']
    write(out / 'manifest.json', manifest)
    return manifest


def render_job(out, label):
    job = out / label
    env = {k: v for k, v in os.environ.items() if not k.startswith('LF_')}
    env.update(LF_PSF_OUTPUT=str(job), FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1',
        TEMP=str(job / 'scratch'), TMP=str(job / 'scratch'), LOCALAPPDATA=str(job / 'local-appdata'))
    cmd = [str(out / 'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12',
        '--shadercache', str(out / 'runtime/.shadercache'), '--script', str(job / 'worker.py')]
    print(f'Rendering {label}: aligned scene, Point, 4096 spp', flush=True)
    begin = time.perf_counter()
    with (job / 'process.log').open('w') as log:
        process = subprocess.run(cmd, cwd=job, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
    write(job / 'process-result.json', dict(exitCode=process.returncode, seconds=time.perf_counter() - begin, command=cmd))
    assert process.returncode == 0 and read(job / 'worker-completion.json')['complete'], f'Inspect {job}/process.log'
    cfg, reference = read(job / 'plan.json'), read(job / 'reference.json')
    subset(read(job / 'effective-properties.json'), cfg['options'])
    assert reference['spp'] == 4096 and reference['frames'] == 64 and reference['seeds'] == cfg['seeds']
    image = load_rgb(job / reference['image'])
    assert image.shape == (cfg['dimensions'][1], cfg['dimensions'][0], 3)
    assert np.all((image == 0) | (image == 1)) and np.any(image)
    if label == 'quilt':
        assert np.array_equal(image[:, :, 0], image[:, :, 1]) and np.array_equal(image[:, :, 0], image[:, :, 2])
        expected = read(job / 'data/light_field/psf_point/mesh-checks.json')
        for v in expected['views']:
            ox, oy = (v['view'] % 11) * 372, (5 - v['view'] // 11) * 682
            yy, xx = np.where(image[oy:oy + 682, ox:ox + 372, 0] > 0)
            assert sorted(zip(xx.tolist(), yy.tolist())) == sorted(tuple(p) for p in v['pixels']), v['view']
        display(image).save(job / 'analysis/quilt.png')
        display(image[3 * 682:4 * 682, 10 * 372:11 * 372]).save(job / 'analysis/view32.png')
    else:
        display(image).save(job / 'analysis/psf-direct-interlaced.png')
    measured = stats(image)
    measured.update(complete=True, spp=4096, filter='Point', representation=cfg['representation'],
        reverseViews=cfg['reverseViews'], interlacedViewMode=cfg['interlacedViewMode'],
        inputSceneSettings=cfg['sourceSettings'], imageSHA256=sha(job / reference['image']))
    write(job / 'analysis/summary.json', measured)
    write(job / 'completion.json', dict(complete=True, spp=4096, filter='Point',
        representation=cfg['representation'], image=str(job / reference['image'])))
    print(f'Validated {label}: {measured["litPixels"]} lit pixels, {measured["litSubpixels"]} lit RGB components', flush=True)
    return image, measured


def report(out, quilt_stats, direct, direct_stats):
    nearest = load_rgb(out / 'quilt/analysis/interlaced-point-reversed/psf-interlaced-linear.exr')
    bilinear = load_rgb(out / 'quilt/analysis/interlaced-bilinear-reversed/psf-interlaced-linear.exr')
    assert np.all((nearest == 0) | (nearest == 1))
    results = dict(quilt=quilt_stats, nearestConversion=stats(nearest), direct=direct_stats,
                   supplementalBilinearConversion=stats(bilinear))
    write(out / 'analysis/summary.json', dict(complete=True, scene='psf_point_aligned', results=results,
        qualification='Point primary rendering for both PT images; nearest conversion is the main all-Point output. Bilinear conversion is supplemental. Quilt and direct retain their original tile/panel aspect and RGB spatial-coordinate conventions.'))
    canvas = Image.new('RGB', (1640, 306), (235, 235, 235))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 20)
    for i, (name, values) in enumerate([('Point quilt -> nearest interlaced', nearest),
                                      ('Direct Point PT, DiscreteNominal', direct),
                                      ('Supplemental: Point quilt -> bilinear interlaced', bilinear)]):
        draw.text((20, i * 102 + 8), name, font=font, fill=(15, 15, 15))
        canvas.paste(display(values[1266:1290, 320:1120]).resize((1600, 48), Image.Resampling.NEAREST), (20, i * 102 + 40))
    canvas.save(out / 'analysis/same-crop.png')
    rows = ''.join(f'<tr><td>{label}</td><td>{d["litPixels"]}</td><td>{d["litSubpixels"]}</td><td>{d["occupiedRows"]}</td><td>{d["peak"]:.6f}</td></tr>' for label, d in [
        ('Quilt (66 packed views)', quilt_stats), ('Quilt -> nearest interlaced', results['nearestConversion']),
        ('Direct interlaced, DiscreteNominal', direct_stats), ('Supplemental bilinear conversion', results['supplementalBilinearConversion'])])
    html = f'''<!doctype html><meta charset="utf-8"><title>Aligned PSF: Point rendering</title>
<style>body{{font:17px system-ui;max-width:1350px;margin:32px auto;background:#eee}}td,th{{padding:9px;border-bottom:1px solid #bbb;text-align:left}}table{{border-collapse:collapse}}img{{max-width:100%}}a{{color:#165b95}}</style>
<h1>Aligned PSF: Point-filtered quilt and direct PT</h1>
<p>Both renderer jobs completed 64×64 = 4096 spp, native PT, Point filtering, double accumulation, ReSTIR and temporal reuse off. Emitter center X=+0.038892 mm, Y=+0.754085 mm, Z=−1.5 m; diameter 1.5 mm; convergence 1.2 m; baseline 18.409167 mm/view.</p>
<p>The 4092×4092 quilt has 66 views. GPU hit coordinates match the CPU mesh prediction in all views: 68 lit RGB pixels. The main 1440×2560 conversion uses <strong>nearest-neighbor</strong> lookup and reversed view selection. Direct interlaced PT uses <strong>DiscreteNominal</strong> and reversed views. The extra bilinear conversion is clearly labelled as supplemental.</p>
<table><tr><th>Image</th><th>Lit pixels</th><th>Lit RGB components</th><th>Occupied image rows</th><th>Peak linear</th></tr>{rows}</table>
<p>Quilt statistics cover its packed tile layout, so its row count is not a per-view footprint. Point sampling is deterministic for this isolated constant emitter. Nearest lookup avoids interpolation but still enlarges the low-resolution quilt pixels. Direct rendering samples native panel subpixels and retains a different aspect ratio (1440/2560 versus 372/682).</p>
<h2>Requested images</h2><ul>
<li>Point quilt: <a href="../quilt/analysis/quilt.png">PNG</a> · <a href="../quilt/psf-4096spp.Accumulate.output.0.exr">Linear EXR</a> · <a href="../quilt/analysis/view32.png">View 32</a></li>
<li>Nearest interlaced conversion: <a href="../quilt/analysis/interlaced-point-reversed/psf-interlaced.png">PNG</a> · <a href="../quilt/analysis/interlaced-point-reversed/psf-interlaced-linear.exr">Linear EXR</a></li>
<li>Direct interlaced PT: <a href="../direct/analysis/psf-direct-interlaced.png">PNG</a> · <a href="../direct/psf-4096spp.Accumulate.output.0.exr">Linear EXR</a></li>
<li>Supplemental bilinear conversion: <a href="../quilt/analysis/interlaced-bilinear-reversed/psf-interlaced.png">PNG</a> · <a href="../quilt/analysis/interlaced-bilinear-reversed/psf-interlaced-linear.exr">Linear EXR</a></li></ul>
<p>The PNGs use the standard sRGB transfer only. Display interlaced files at 1:1 panel pixels without another interlacing stage. Saved optical defaults are used; they are not measured per-device calibration.</p>
<h2>Same panel crop, enlarged 2× without smoothing</h2><p>x=320–1119, y=1266–1289. Common display mapping, no exposure adjustment.</p><img src="same-crop.png">
<p><a href="summary.json">Measurements</a> · <a href="../manifest.json">Source/runtime hashes</a> · <a href="../plan.json">Campaign settings</a></p>'''
    (out / 'analysis/report.html').write_text(html, encoding='utf8')
    return results


def run(out):
    manifest = prepare(out)
    _, quilt_stats = render_job(out, 'quilt')
    interlace(out / 'quilt', out / 'quilt/analysis/interlaced-point-reversed', True, 'Nearest')
    interlace(out / 'quilt', out / 'quilt/analysis/interlaced-bilinear-reversed', True, 'Bilinear')
    direct, direct_stats = render_job(out, 'direct')
    assert runtime_hashes(out / 'runtime') == manifest['runtimeHashes']
    assert all(sha(out / p) == value for p, value in manifest['inputs'].items())
    results = report(out, quilt_stats, direct, direct_stats)
    write(out / 'completion.json', dict(complete=True, jobsCompleted=['quilt', 'direct'],
        conversionsCompleted=['Nearest reversed', 'Bilinear reversed (supplemental)'],
        sppPerRender=4096, primaryFilter='Point', scene='psf_point_aligned', runtimeUnchanged=True,
        report=str(out / 'analysis/report.html'), litPixels={k: v['litPixels'] for k, v in results.items()}))
    subprocess.run([sys.executable, str(WORK / 'benchmarks/manage.py'), 'refresh'], cwd=WORK, check=True)
    print('COMPLETE ' + str(out / 'analysis/report.html'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out.resolve())

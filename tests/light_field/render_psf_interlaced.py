"""Render native Point LF PT from the saved PSF scene; no quilt conversion."""
import argparse
import ast
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from single_view_equal_time import read, write, sha, rgb, IGNORE, subset
from benchmark_quilt_pure_epi import runtime_hashes

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
PRIOR = Path('D:/Falcor9-Benchmarks/psf-point-quilt-4096spp/20261119T222003444268Z')


def prepare(out, reverse_views=False, view_mode='Continuous'):
    assert view_mode in ('Continuous', 'DiscreteNominal')
    assert out.drive.upper() == 'D:' and (out / 'benchmark-registration.json').exists()
    assert not (out / 'manifest.json').exists(), 'Existing render retained; inspect before resuming.'
    assert shutil.disk_usage(out).free > 8 * 2**30
    parent = read(PRIOR / 'manifest.json')
    assert runtime_hashes(PRIOR / 'runtime') == parent['runtimeHashes']
    print('Freezing the previous PSF runtime and scene on D:', flush=True)
    shutil.copytree(PRIOR / 'runtime', out / 'runtime', ignore=IGNORE)
    assets = out / 'data/light_field/psf_point'
    shutil.copytree(PRIOR / 'data/light_field/psf_point', assets)
    settings = read(assets / 'settings.json')
    profile = read(assets / 'calibration.json')
    profile['optics']['reverseViews'] = reverse_views
    write(assets / 'calibration.json', profile)
    options = dict(samplesPerPixel=64, tracePassMode='MinimalPayload', useReSTIRPT=False,
        useRTXDI=False, useNEE=False, maxSurfaceBounces=1, maxDiffuseBounces=1,
        maxSpecularBounces=1, maxTransmissionBounces=0, colorFormat='RGBA32F',
        reSTIRPathTracingOptions=dict(useTemporalResampling=False),
        lightFieldOptions=dict(representation='DirectInterlaced', interlacedViewMode=view_mode,
            calibrationProfile=str(assets / 'calibration.json'),
            convergenceDistance=settings['convergenceDistanceMeters'], filter='Point',
            primarySampling='Independent', repurposing=False, separatePrimaryEmission=False,
            neighbors='SpatialOnly', rounds=1))
    (out / 'scripts').mkdir()
    script = "from falcor import *\nLightFieldPSF = RenderGraph('PSFNativeInterlacedPT')\n"
    script += f"LightFieldPSF.addPass(createPass('PathTracer', {options!r}), 'PathTracer')\n"
    script += "LightFieldPSF.addPass(createPass('AccumulatePass', {'enabled': True, 'precisionMode': 'Double', 'autoReset': False, 'maxFrameCount': 0}), 'Accumulate')\n"
    script += "LightFieldPSF.addEdge('PathTracer.color', 'Accumulate.input')\nLightFieldPSF.markOutput('Accumulate.output')\n"
    ast.parse(script)
    (out / 'scripts/LightFieldPSF.py').write_text(script)
    worker_source = Path(__file__).with_name('render_psf_quilt_worker.py')
    worker = worker_source.read_text().replace('64-spp quilt frames', '64-spp direct-interlaced frames')
    worker = worker.replace('psf-4096spp', 'psf-interlaced-4096spp').replace('PSF_QUILT_COMPLETE', 'PSF_DIRECT_INTERLACED_COMPLETE')
    ast.parse(worker)
    (out / 'worker.py').write_text(worker)
    shutil.copy2(__file__, out / 'controller.py')
    for name in ['scratch', 'local-appdata', 'analysis']:
        (out / name).mkdir()
    seeds = [1410000001 + 104729 * i for i in range(64)]
    write(out / 'plan.json', dict(dimensions=[profile['panel']['width'], profile['panel']['height']],
        scene=str(assets / 'point_source.pyscene'), options=options, spp=4096, sppPerFrame=64,
        frames=64, seeds=seeds, method='Native direct-interlaced PT; independent RGB-subpixel ray domains',
        reuse=False, temporal=False, filter='Point', interlacedViewMode=view_mode, reverseViews=reverse_views,
        primaryEmissionIncluded=True, accumulation='Double', denoising=False, toneMapping=False,
        reference='Requested high-spp image, not an error-comparison benchmark.',
        sourceSettings=settings, parentRun=str(PRIOR),
        note='Point primary rays are deterministic; this isolated emissive source should be noise-free even at low spp. All 4096 requested samples are still traced.',
        timing='Fenced frames, excluding warmup, compilation and capture; not an equal-time comparison.'))
    input_paths = list(assets.iterdir()) + [out / 'worker.py', out / 'controller.py', out / 'scripts/LightFieldPSF.py', out / 'plan.json']
    manifest = dict(runtimeSource=str(PRIOR / 'runtime'), runtimeHashes=runtime_hashes(out / 'runtime'),
        parentManifestSHA256=sha(PRIOR / 'manifest.json'), parentSourceHashes=parent['sourceHashes'],
        controllerSHA256=sha(Path(__file__)), workerTemplateSHA256=sha(worker_source),
        inputs={str(p.relative_to(out)): sha(p) for p in input_paths if p.is_file()})
    assert manifest['runtimeHashes'] == parent['runtimeHashes']
    write(out / 'manifest.json', manifest)
    return manifest


def analyze(out):
    cfg = read(out / 'plan.json')
    calibration = read(out / 'data/light_field/psf_point/calibration.json')
    assert calibration['optics']['reverseViews'] == cfg['reverseViews']
    ref = read(out / 'reference.json')
    assert ref['spp'] == 4096 and ref['frames'] == 64 and len(set(ref['seeds'])) == 64
    im = rgb(out / ref['image'], cfg['dimensions'])
    assert im.max() <= 1.00001
    # The only radiance is camera-visible emission: 0 for misses and 1 for hits.
    assert np.all((im == 0) | (im == 1)), 'Unexpected transport or filtering for this Point-emission scene'
    yy, xx = np.nonzero(np.any(im > 0, axis=2))
    bbox = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
    assert max(abs(yy - (im.shape[0] - 1) / 2)) < 4
    assert xx.min() > 200 and xx.max() < im.shape[1] - 200
    encoded = np.where(im <= .0031308, 12.92 * im, 1.055 * im ** (1 / 2.4) - .055)
    png = Image.fromarray(np.rint(255 * np.clip(encoded, 0, 1)).astype('uint8'))
    a = out / 'analysis'
    png.save(a / 'psf-direct-interlaced.png')
    crop = png.crop((max(0, bbox[0] - 12), max(0, bbox[1] - 12), min(im.shape[1], bbox[2] + 12), min(im.shape[0], bbox[3] + 12)))
    crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.NEAREST).save(a / 'signal-crop-3x.png')
    result = dict(spp=4096, dimensions=cfg['dimensions'], reverseViews=cfg['reverseViews'],
        interlacedViewMode=cfg['interlacedViewMode'], imageSHA256=sha(out / ref['image']),
        finiteNonnegative=True, binaryPrimaryEmission=True, nonzeroPixels=len(xx),
        nonzeroSubpixels=int(np.count_nonzero(im)), signalBoundingBox=bbox,
        perChannelPositiveCounts=[int(np.count_nonzero(im[:, :, c])) for c in range(3)],
        previewTransfer='Standard linear-to-sRGB only; no tone mapping or exposure adjustment.',
        render=ref)
    write(a / 'summary.json', result)
    report = f'''<!doctype html><html><meta charset="utf-8"><title>PSF native interlaced PT</title>
<style>body{{font:17px system-ui;max-width:1200px;margin:32px auto;background:#eee}}img{{max-width:100%;image-rendering:pixelated}}</style>
<h1>PSF source: native interlaced PT, 4096 spp</h1>
<p>1440 × 2560. Native Falcor PT traces each RGB subpixel's calibrated camera ray directly. View mode: <strong>{cfg['interlacedViewMode']}</strong>. {'Each subpixel selects one of the 66 nominal camera centers.' if cfg['interlacedViewMode'] == 'DiscreteNominal' else 'Camera positions vary continuously with calibrated phase.'} No quilt conversion, ReSTIR, temporal reuse, denoising or tone mapping. 64 frames × 64 spp per subpixel; double-precision accumulation, warmup excluded.</p>
<p>Reverse views: <strong>{str(cfg['reverseViews']).lower()}</strong>. {'The camera coordinate is negated; the image is not horizontally flipped.' if cfg['reverseViews'] else 'The original camera coordinate is used.'}</p>
<p><a href="psf-direct-interlaced.png">Native-resolution sRGB PNG</a> · <a href="../{ref['image']}">Linear HDR EXR</a> · <a href="../plan.json">Settings</a> · <a href="summary.json">Checks</a> · <a href="../manifest.json">Source and runtime hashes</a></p>
<p>Same 1.5 mm emitter at 1.5 m; convergence 1.2 m; virtual spacing 18.409167 mm. Uses the saved Go optical defaults, not measured per-device calibration. Direct rendering uses the native 1440:2560 camera aspect; quilt tiles used 372:682.</p>
<p>Point filtering fixes the primary ray at each subpixel. With only a constant emissive source in a black scene, samples are deterministic: the saved radiance is exactly 0 or 1. The 4096 spp therefore do not add antialiasing or simulated display blur.</p>
<p>Present the PNG at 1:1 panel pixels, without a second interlacing step. This is a point-response stimulus, not a measured optical PSF.</p>
<h2>Signal crop, enlarged 3×</h2><img src="signal-crop-3x.png">
<p>{len(xx)} lit panel pixels / {result['nonzeroSubpixels']} lit RGB subpixels. Render-only fenced time: {ref['renderSeconds']:.3f} s; setup/compile/capture excluded.</p></html>'''
    (a / 'report.html').write_text(report, encoding='utf8')
    return result


def run(out, reverse_views=False, view_mode='Continuous'):
    manifest = prepare(out, reverse_views, view_mode)
    env = {k: v for k, v in os.environ.items() if not k.startswith('LF_')}
    env.update(LF_PSF_OUTPUT=str(out), FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1',
        TEMP=str(out / 'scratch'), TMP=str(out / 'scratch'), LOCALAPPDATA=str(out / 'local-appdata'))
    cmd = [str(out / 'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12',
        '--shadercache', str(out / 'runtime/.shadercache'), '--script', str(out / 'worker.py')]
    print(f'Rendering native DirectInterlaced PT, {view_mode}, 4096 spp per RGB subpixel', flush=True)
    start = time.perf_counter()
    with (out / 'process.log').open('w') as log:
        proc = subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
    write(out / 'process-result.json', dict(exitCode=proc.returncode, seconds=time.perf_counter() - start, command=cmd))
    assert proc.returncode == 0 and (out / 'worker-completion.json').exists(), 'Inspect process.log'
    assert runtime_hashes(out / 'runtime') == manifest['runtimeHashes']
    assert all(sha(out / p) == h for p, h in manifest['inputs'].items())
    subset(read(out / 'effective-properties.json'), read(out / 'plan.json')['options'])
    result = analyze(out)
    write(out / 'completion.json', dict(complete=True, spp=4096, dimensions=[1440, 2560],
        report=str(out / 'analysis/report.html'), image=str(out / result['render']['image']),
        renderer='Native PT', representation='DirectInterlaced', interlacedViewMode=view_mode,
        reverseViews=reverse_views, runtimeUnchanged=True))
    subprocess.run([sys.executable, str(WORK / 'benchmarks/manage.py'), 'refresh'], cwd=WORK, check=True)
    print('COMPLETE ' + str(out / 'analysis/report.html'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reverse-views', action='store_true')
    parser.add_argument('--view-mode', choices=['Continuous', 'DiscreteNominal'], default='Continuous')
    args = parser.parse_args()
    run(args.out.resolve(), args.reverse_views, args.view_mode)

"""Render the aligned Point PSF with QuiltNearest primary rays and audit equality.

Explicit invocation renders one new native-PT image. The completed quilt and its
nearest conversion remain read-only inputs. All new artifacts go to an allocated
D: run, including the frozen current runtime, sources, cache and scratch.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
PRIOR = Path('D:/Falcor9-Benchmarks/psf-point-aligned-point-4096spp/20261120T225009594619Z')
CONVERSION = PRIOR / 'quilt/analysis/interlaced-point-reversed'
REFERENCE = CONVERSION / 'psf-interlaced-linear.exr'
ASSETS = ROOT / 'data/light_field/psf_point_aligned'
EXPECTED_MASK_SHA256 = '413d788e7543c1d916ff6dab8fe843886abd732621ded3c69610adbb1707d07d'
IGNORE = shutil.ignore_patterns('*.pdb', '*.lib', '*.exp', '*.obj', '*.log', '*.pyc', '__pycache__', '.shadercache')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding='utf8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def files(root):
    for directory, dirs, names in os.walk(root):
        excluded = IGNORE(directory, dirs + names)
        dirs[:] = [name for name in dirs if name not in excluded]
        for name in names:
            if name not in excluded:
                yield Path(directory) / name


def hashes(root):
    return {str(path.relative_to(root)): sha(path) for path in files(root)}


def runtime_hashes(root):
    # Runtime-generated cache/log files are not immutable renderer inputs.
    return {str(path.relative_to(root)): sha(path) for path in files(root)
            if path.suffix.lower() in ('.exe', '.dll', '.slang', '.slangh', '.json')}


def load_rgb(path):
    with OpenEXR.File(str(path)) as image:
        channels = image.channels()
        if 'RGB' in channels:
            result = channels['RGB'].pixels.copy()
        elif 'RGBA' in channels:
            result = channels['RGBA'].pixels[..., :3].copy()
        else:
            result = np.stack([channels[c].pixels for c in 'RGB'], axis=-1)
    assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1, path
    assert result.dtype == np.float32
    return result


def display(values):
    values = np.clip(values, 0, 1)
    return Image.fromarray(np.rint(255 * np.where(values <= .0031308, values * 12.92,
        1.055 * values ** (1 / 2.4) - .055)).astype('u1'))


def stats(image):
    yy, xx = np.where(np.any(image > 0, axis=2))
    return dict(litPixels=len(xx), litSubpixels=int(np.count_nonzero(image)),
        channelCounts=np.count_nonzero(image, axis=(0, 1)).tolist(),
        rowsInclusive=[int(yy.min()), int(yy.max())] if len(yy) else None,
        columnsInclusive=[int(xx.min()), int(xx.max())] if len(xx) else None,
        occupiedRows=len(np.unique(yy)), peak=float(image.max()),
        sumRGB=image.sum(axis=(0, 1), dtype='f8').tolist(),
        positiveMaskSHA256=hashlib.sha256(np.asarray(image > 0, dtype=np.uint8).tobytes()).hexdigest(),
        floatRGBSHA256=hashlib.sha256(np.ascontiguousarray(image, dtype='<f4').tobytes()).hexdigest())


def subset(actual, expected, prefix=''):
    for key, value in expected.items():
        got = actual.get(key)
        if isinstance(value, dict):
            subset(got or {}, value, prefix + key + '.')
        elif isinstance(value, list):
            assert got is not None and np.allclose(got, value, rtol=1e-6, atol=1e-7), (prefix + key, got, value)
        elif isinstance(value, float):
            assert got is not None and math.isclose(got, value, rel_tol=1e-6, abs_tol=1e-7), (prefix + key, got, value)
        else:
            assert got == value, (prefix + key, got, value)


def prepare(out, runtime):
    assert out.drive.upper() == 'D:' and (out / 'benchmark-registration.json').exists()
    assert not (out / 'manifest.json').exists(), 'Preserve existing attempts; allocate a fresh run.'
    assert (runtime / 'Mogwai.exe').is_file() and (runtime / 'plugins/PathTracer.dll').is_file()
    assert shutil.disk_usage(out).free > 8 * 2**30
    assert read(PRIOR / 'completion.json')['complete']
    assert read(PRIOR / 'quilt/completion.json')['complete']
    settings = read(ASSETS / 'settings.json')
    assert settings == read(PRIOR / 'quilt/data/light_field/psf_point/settings.json')
    assert sha(ASSETS / 'point_source.pyscene') == sha(PRIOR / 'quilt/data/light_field/psf_point/point_source.pyscene')
    assert read(ASSETS / 'calibration.json') == read(PRIOR / 'quilt/data/light_field/psf_point/calibration.json')
    reference_image = load_rgb(REFERENCE)
    assert reference_image.shape == (2560, 1440, 3)
    assert stats(reference_image)['positiveMaskSHA256'] == EXPECTED_MASK_SHA256
    assert np.all((reference_image == 0) | (reference_image == 1))

    print('Freezing current built runtime and source snapshot on D:', flush=True)
    deployed_sources = {}
    for source, deployed in [
        ('Modules/ReSTIRPathTracing/LightField.slang', 'ReSTIRPathTracing/LightField.slang'),
        ('Modules/ReSTIRPathTracing/LightFieldTypes.slang', 'ReSTIRPathTracing/LightFieldTypes.slang'),
        ('RenderPasses/PathTracer/PathTracer.slang', 'RenderPasses/PathTracer/PathTracer.slang'),
        ('RenderPasses/PathTracer/TracePassMinimalPayload.rt.slang', 'RenderPasses/PathTracer/TracePassMinimalPayload.rt.slang'),
    ]:
        source_hash = sha(ROOT / 'Source' / source)
        assert source_hash == sha(runtime / 'shaders' / deployed), ('Source/deployed shader mismatch', source)
        deployed_sources[source] = source_hash
    built_hashes = runtime_hashes(runtime)
    shutil.copytree(runtime, out / 'runtime', ignore=IGNORE)
    assert runtime_hashes(out / 'runtime') == built_hashes
    shutil.copytree(ROOT / 'Source', out / 'source', ignore=IGNORE)
    (out / 'analysis').mkdir(exist_ok=True)
    shutil.copy2(__file__, out / 'controller.py')
    shutil.copy2(Path(__file__).with_name('convert_psf_quilt_interlaced.py'), out / 'converter-source.py')
    for args, name in [(['status', '--short'], 'git-status.txt'), (['diff', '--binary'], 'working-tree.diff'),
                       (['rev-parse', 'HEAD'], 'git-head.txt')]:
        result = subprocess.run(['git', *args], cwd=ROOT, capture_output=True, check=True)
        (out / name).write_bytes(result.stdout)

    job = out / 'direct'
    assets = job / 'data/light_field/psf_point'
    shutil.copytree(ASSETS, assets)
    profile = read(assets / 'calibration.json')
    profile['optics']['reverseViews'] = True
    write(assets / 'calibration.json', profile)
    options = dict(samplesPerPixel=64, tracePassMode='MinimalPayload', useReSTIRPT=False,
        useRTXDI=False, useNEE=False, maxSurfaceBounces=1, maxDiffuseBounces=1,
        maxSpecularBounces=1, maxTransmissionBounces=0, colorFormat='RGBA32F',
        reSTIRPathTracingOptions=dict(useTemporalResampling=False),
        lightFieldOptions=dict(representation='DirectInterlaced',
            interlacedViewMode='DiscreteNominal', interlacedSpatialMode='QuiltNearest',
            interlacedQuiltDimensions=settings['quiltDimensions'],
            calibrationProfile=str(assets / 'calibration.json'),
            convergenceDistance=settings['convergenceDistanceMeters'], filter='Point',
            quiltGrid=settings['quiltGrid'], quiltAspectRatio=0.0, quiltFilter='Pixel2D',
            primarySampling='Independent', repurposing=False, separatePrimaryEmission=False,
            neighbors='SpatialOnly', rounds=1))
    for folder in ['scripts', 'analysis', 'scratch', 'local-appdata']:
        (job / folder).mkdir()
    graph = "from falcor import *\nLightFieldPSF = RenderGraph('PSFQuiltNearestMatch')\n"
    graph += f"LightFieldPSF.addPass(createPass('PathTracer', {options!r}), 'PathTracer')\n"
    graph += "LightFieldPSF.addPass(createPass('AccumulatePass', {'enabled': True, 'precisionMode': 'Double', 'autoReset': False, 'maxFrameCount': 0}), 'Accumulate')\n"
    graph += "LightFieldPSF.addEdge('PathTracer.color', 'Accumulate.input')\nLightFieldPSF.markOutput('Accumulate.output')\n"
    ast.parse(graph)
    (job / 'scripts/LightFieldPSF.py').write_text(graph)
    worker = (PRIOR / 'direct/worker.py').read_text()
    marker = "ns = runpy.run_path(str(out / 'scripts/LightFieldPSF.py'))"
    assert worker.count(marker) == 1
    guard = '''# Negative configuration check, before constructing the valid native-PT graph.
guard_options = json.loads(json.dumps(cfg['options']))
guard_options['useReSTIRPT'] = True
try:
    invalid_pass = createPass('PathTracer', guard_options)
except Exception as error:
    message = str(error)
    assert 'QuiltNearest supports native PT only' in message, message
    save('native-pt-only-guard.json', dict(passed=True, exception=message))
else:
    raise AssertionError('QuiltNearest unexpectedly accepted useReSTIRPT=True')

'''
    worker = worker.replace(marker, guard + marker)
    ast.parse(worker)
    (job / 'worker.py').write_text(worker)
    plan = dict(dimensions=[1440, 2560], scene=str(assets / 'point_source.pyscene'), sourceSettings=settings,
        options=options, spp=4096, sppPerFrame=64, frames=64,
        seeds=[1410000001 + 104729 * i for i in range(64)], renderer='Native PT', filter='Point',
        representation='DirectInterlaced', reverseViews=True, interlacedViewMode='DiscreteNominal',
        interlacedSpatialMode='QuiltNearest', reference=str(REFERENCE),
        primaryEmissionIncluded=True, accumulation='Double', temporalReuse=False,
        denoising=False, toneMapping=False,
        timing='Fenced render frames; compilation/warmup/capture excluded. Correctness render, not an equal-time comparison.')
    write(job / 'plan.json', plan)
    write(out / 'plan.json', dict(sceneVariant='psf_point_aligned', jobs=['direct'],
        newRender=plan, reusedReference=str(REFERENCE), sourceQuilt=str(PRIOR / 'quilt'),
        comparison='All 1440x2560x3 linear FP32 RGB components, no tolerance or masking.',
        expectedLitSubpixels=51, expectedChannelCounts=[18, 17, 16],
        expectedMaskSHA256=EXPECTED_MASK_SHA256,
        qualification='Exact primary ray sampling is tested separately. This constant-emitter Point scene is deterministic; arbitrary transport with independently keyed RNG need not produce identical finite-spp images.'))
    references = [REFERENCE, CONVERSION / 'completion.json', PRIOR / 'manifest.json',
        PRIOR / 'quilt/psf-4096spp.Accumulate.output.0.exr',
        PRIOR / 'quilt/plan.json', PRIOR / 'quilt/reference.json',
        PRIOR / 'direct/psf-4096spp.Accumulate.output.0.exr', PRIOR / 'direct/plan.json']
    inputs = [out / 'controller.py', out / 'converter-source.py', out / 'plan.json',
        out / 'git-status.txt', out / 'working-tree.diff', out / 'git-head.txt',
        job / 'plan.json', job / 'worker.py', job / 'scripts/LightFieldPSF.py']
    inputs += [path for path in assets.iterdir() if path.is_file()]
    manifest = dict(createdUTC=datetime.now(timezone.utc).isoformat(), renderer='Falcor 9 native PT',
        runtimeSource=str(runtime), runtimeHashes=built_hashes, sourceHashes=hashes(out / 'source'),
        sourceDeployedShaderAgreement=deployed_sources,
        sourceRoot=str(ROOT / 'Source'), gitHead=(out / 'git-head.txt').read_text().strip(),
        referenceHashes={str(path): sha(path) for path in references},
        inputHashes={str(path.relative_to(out)): sha(path) for path in inputs})
    write(out / 'manifest.json', manifest)
    return manifest


def render(out):
    job = out / 'direct'
    env = {key: value for key, value in os.environ.items() if not key.startswith('LF_')}
    env.update(LF_PSF_OUTPUT=str(job), FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1',
        TEMP=str(job / 'scratch'), TMP=str(job / 'scratch'), LOCALAPPDATA=str(job / 'local-appdata'))
    cmd = [str(out / 'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12',
        '--shadercache', str(out / 'runtime/.shadercache'), '--script', str(job / 'worker.py')]
    print('Rendering aligned Point PSF: QuiltNearest, reversed views, 4096 spp', flush=True)
    begin = time.perf_counter()
    with (job / 'process.log').open('w') as log:
        process = subprocess.run(cmd, cwd=job, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
    write(job / 'process-result.json', dict(exitCode=process.returncode, seconds=time.perf_counter() - begin, command=cmd))
    assert process.returncode == 0 and read(job / 'worker-completion.json')['complete'], f'Inspect {job}/process.log'
    assert read(job / 'native-pt-only-guard.json')['passed']
    plan, capture = read(job / 'plan.json'), read(job / 'reference.json')
    subset(read(job / 'effective-properties.json'), plan['options'])
    assert capture['spp'] == 4096 and capture['frames'] == 64 and capture['seeds'] == plan['seeds']
    image_path = job / capture['image']
    image = load_rgb(image_path)
    assert image.shape == (2560, 1440, 3)
    assert np.all((image == 0) | (image == 1)) and np.any(image)
    display(image).save(job / 'analysis/psf-direct-quilt-nearest.png')
    measured = stats(image)
    measured.update(image=str(image_path), imageSHA256=sha(image_path), spp=4096,
        filter='Point', reverseViews=True, interlacedSpatialMode='QuiltNearest',
        renderSeconds=capture['renderSeconds'], meanFrameMs=float(np.mean(capture['frameMs'])))
    write(job / 'analysis/summary.json', measured)
    write(job / 'completion.json', dict(complete=True, spp=4096, image=str(image_path),
        imageSHA256=sha(image_path), interpretation='Renderer completed; image-equivalence result is recorded at campaign level.'))
    return image, measured


def analyze(out, image, measured):
    reference = load_rgb(REFERENCE)
    old = load_rgb(PRIOR / 'direct/psf-4096spp.Accumulate.output.0.exr')
    delta = image.astype('f8') - reference.astype('f8')
    difference = image != reference
    bit_difference = image.view(np.uint32) != reference.view(np.uint32)
    comparison = dict(comparedRGBComponents=int(image.size), mismatchComponents=int(np.count_nonzero(difference)),
        mismatchPixels=int(np.count_nonzero(np.any(difference, axis=2))),
        bitMismatchComponents=int(np.count_nonzero(bit_difference)),
        maxAbsoluteError=float(np.max(np.abs(delta))), meanSquaredRGBError=float(np.mean(delta * delta)),
        exactRGBMatch=bool(not np.any(bit_difference)), comparisonTolerance=0,
        reference=stats(reference), newDirect=measured, previousNativeDirect=stats(old))
    write(out / 'analysis/comparison.json', comparison)
    display(reference).save(out / 'analysis/reference-nearest.png')
    display(np.abs(delta)).save(out / 'analysis/absolute-difference.png')
    canvas = Image.new('RGB', (1640, 408), (235, 235, 235))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 20)
    panels = [('Saved Point quilt -> nearest interlaced', reference),
              ('Direct Point PT, QuiltNearest rays (new)', image),
              ('Absolute linear RGB difference (no amplification)', np.abs(delta)),
              ('Earlier native-subpixel direct PT (different rays)', old)]
    for i, (title, values) in enumerate(panels):
        draw.text((20, i * 102 + 8), title, font=font, fill=(15, 15, 15))
        canvas.paste(display(values[1266:1290, 320:1120]).resize((1600, 48), Image.Resampling.NEAREST),
                     (20, i * 102 + 40))
    canvas.save(out / 'analysis/same-crop.png')
    rows = ''.join(f'<tr><td>{label}</td><td>{value["litSubpixels"]}</td><td>{value["channelCounts"]}</td>'
        f'<td>{value["rowsInclusive"]}</td><td>{value["columnsInclusive"]}</td></tr>' for label, value in [
        ('Saved nearest-converted Point quilt', comparison['reference']), ('New direct PT: QuiltNearest', measured),
        ('Earlier direct PT: native subpixel centers', comparison['previousNativeDirect'])])
    verdict = 'Exact linear RGB match' if comparison['exactRGBMatch'] else 'Images differ — inspect comparison.json'
    html = f'''<!doctype html><meta charset="utf-8"><title>Aligned PSF: exact quilt-nearest rays</title>
<style>body{{font:17px system-ui;max-width:1500px;margin:32px auto;background:#eee}}td,th{{padding:9px;border-bottom:1px solid #bbb;text-align:left}}table{{border-collapse:collapse}}img{{max-width:100%}}a{{color:#165b95}}code{{background:#ddd;padding:2px 4px}}</style>
<h1>{verdict}</h1>
<p>Native direct interlaced PT, 1440×2560, reversed views, Point filtering, 4096 spp (64 frames × 64 spp), double accumulation. The 4092×4092 source quilt and its nearest conversion were reused from the completed aligned-point campaign. No reference rerender was needed.</p>
<p><strong>{comparison['mismatchComponents']} unequal RGB components out of {comparison['comparedRGBComponents']:,}</strong>; bitwise mismatches: {comparison['bitMismatchComponents']}. Maximum absolute linear error: {comparison['maxAbsoluteError']:.9g}. RGB MSE: {comparison['meanSquaredRGBError']:.9g}. The entire image is compared without a signal mask or error tolerance.</p>
<table><tr><th>Output</th><th>Lit RGB subpixels</th><th>R/G/B counts</th><th>Rows, inclusive</th><th>Columns, inclusive</th></tr>{rows}</table>
<h2>Ray configuration</h2>
<p><code>interlacedSpatialMode=QuiltNearest</code> selects the nearest source pixel at the common RGB panel-pixel center. Calibrated reversed nominal view selection still depends on the RGB subpixel. The ray uses that 372×682 tile's pixel center and quilt camera aspect. This is an opt-in native-PT mode; ordinary interlaced sampling is unchanged. The point source remains at Z=−1.5 m, 0.3 m behind the 1.2 m convergence plane.</p>
<p>This isolated constant emitter gives a deterministic Point-filtered image. Matching primary rays does not by itself guarantee identical finite-spp images of arbitrary scenes: subsequent path-sampling RNG streams can differ.</p>
<h2>Images</h2><ul>
<li>New direct image: <a href="../direct/analysis/psf-direct-quilt-nearest.png">PNG</a> · <a href="../direct/{Path(measured['image']).name}">linear EXR</a></li>
<li>Reused nearest reference: <a href="reference-nearest.png">PNG preview</a> · <a href="{REFERENCE.as_uri()}">original linear EXR</a></li>
<li>Full-resolution <a href="absolute-difference.png">absolute difference</a> (black means equal).</li></ul>
<h2>Identical panel crop, enlarged 2× without smoothing</h2>
<p>x=320–1119, y=1266–1289. Common sRGB display transfer, no exposure adjustment. The last row is the earlier native-ray control.</p><img src="same-crop.png">
<p>Fenced new render time: {measured['renderSeconds']:.3f} s; mean 64-spp frame: {measured['meanFrameMs']:.3f} ms. Warmup, compilation and capture are excluded. This is a correctness check, not a performance comparison.</p>
<p><a href="comparison.json">Exact measurements and hashes</a> · <a href="../manifest.json">Runtime/source/input provenance</a> · <a href="../plan.json">Settings and seeds</a> · <a href="../validation/">Separate ray-validation logs</a></p>'''
    (out / 'analysis/report.html').write_text(html, encoding='utf8')
    return comparison


def run(out, runtime):
    manifest = prepare(out, runtime)
    image, measured = render(out)
    comparison = analyze(out, image, measured)
    assert runtime_hashes(out / 'runtime') == manifest['runtimeHashes'], 'Frozen runtime changed during render'
    assert hashes(out / 'source') == manifest['sourceHashes'], 'Frozen source changed during render'
    assert all(sha(out / path) == value for path, value in manifest['inputHashes'].items()), 'Frozen input changed'
    assert all(sha(Path(path)) == value for path, value in manifest['referenceHashes'].items()), 'Prior reference changed'
    checks = dict(exactRGBMatch=comparison['exactRGBMatch'],
        nativePTOnlyGuard=read(out / 'direct/native-pt-only-guard.json')['passed'],
        expectedPositiveMask=measured['positiveMaskSHA256'] == EXPECTED_MASK_SHA256,
        expectedLitSubpixels=measured['litSubpixels'] == 51,
        expectedChannelCounts=measured['channelCounts'] == [18, 17, 16])
    write(out / 'analysis/validation.json', dict(passed=all(checks.values()), checks=checks,
        runtimeAndSourcesUnchanged=True, priorReferencesUnchanged=True))
    write(out / 'completion.json', dict(complete=True, jobsCompleted=['direct'], spp=4096,
        comparisonPassed=all(checks.values()), exactRGBMatch=comparison['exactRGBMatch'],
        report=str(out / 'analysis/report.html'), sourceQuiltReused=True, priorInputsPreserved=True))
    subprocess.run([sys.executable, '-B', str(WORK / 'benchmarks/manage.py'), 'refresh'], cwd=WORK, check=True)
    print('COMPLETE ' + str(out / 'analysis/report.html'), flush=True)
    assert all(checks.values()), 'Completed render did not match; inspect analysis/report.html'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, default=ROOT / 'build/windows-ninja-msvc/bin/Release')
    args = parser.parse_args()
    run(args.out.resolve(), args.runtime.resolve())

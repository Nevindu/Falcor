"""Validation only: output/reservoir parity, emission, defaults and histories."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
from single_view_equal_time import rgb, read, write, sha

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT/'build/windows-ninja-msvc/bin/Release'
BASE = ROOT/'build/lf-quilt-lambertian-support/20261028'
OLD = BASE/'ssa8-matched-pt/runtime'
FAILURES = ['identityFailures', 'inverseFailures', 'repeatedIdentityFailures', 'reuseInverseFailures',
            'reuseIdentityFailures', 'rejectedDeltaConnectionFailures']


def cases():
    o = dict(samplesPerPixel=1, fixedSeed=713, tracePassMode='MinimalPayload', useReSTIRPT=True,
             useSER=False, maxSurfaceBounces=6, maxDiffuseBounces=6, maxSpecularBounces=6,
             maxTransmissionBounces=6, useRussianRoulette=True, emissiveSampler='Power', colorFormat='RGBA32F',
             reSTIRPathTracingOptions=dict(sampleDI=True, useAreaReservoirs=False, useTemporalResampling=False,
                 shiftMapping='Hybrid', retraceScheduleType='Compact', maxHistoryLength=20),
             lightFieldOptions=dict(representation='Quilt', filter='Point', repurposing=False,
                 calibrationProfile=str(BASE/'calibration.json'), neighbors='QuiltEPIDisk', rounds=1,
                 spatialRadius=10., quiltViewCount=9, quiltPureEPI=True, reuseSchedule='Direct',
                 separatePrimaryEmission=True, neighborDiagnosticSamples=2048, validateTransport=True))
    base = dict(options=o, scene='test_scenes/cornell_box.pyscene', dimensions=[176, 96], frames=3)
    result = {}
    def add(name, lf=None, restir=None, **kw):
        c = copy.deepcopy(base); c.update(kw)
        c['options']['lightFieldOptions'].update(lf or {})
        c['options']['reSTIRPathTracingOptions'].update(restir or {})
        result[name] = c
    add('point-one-round')
    add('point-three-round-temporal', dict(rounds=3), dict(useTemporalResampling=True), frames=4, cameraMotion=True)
    add('compact-spatial-separated-DI', dict(quiltPureEPI=False, quiltViewCount=1, rounds=3, reuseSchedule='Compact'), dict(sampleDI=False))
    add('fused-disk-views', dict(quiltPureEPI=False, quiltViewCount=66, rounds=2, reuseSchedule='Fused'))
    add('gaussian', dict(filter='Gaussian', quiltPureEPI=False, quiltFilter='Pixel2D', validateTransport=False))
    add('eight-rounds', dict(rounds=8), frames=2)
    # Every Falcor disk offset is outside a tile at this radius. Pure EPI's
    # current in-bounds selector intentionally ignores quiltViewCount.
    add('empty-disk-slots', dict(quiltPureEPI=False, quiltViewCount=1, spatialRadius=1e6), frames=2)
    add('no-neighbors', dict(neighbors='None', quiltPureEPI=False, neighborDiagnosticSamples=0), dict(useTemporalResampling=True), cameraMotion=True)
    add('emitter', dict(quiltPureEPI=False, quiltViewCount=66, rounds=3), scene=str(ROOT/'data/light_field/validation_transport.pyscene'), sceneKind='emitter', strict=True)
    add('emitter-in-reservoir', dict(quiltPureEPI=False, quiltViewCount=66, separatePrimaryEmission=False),
        scene=str(ROOT/'data/light_field/validation_transport.pyscene'), sceneKind='emitter', strict=True, frames=2)
    add('dynamic-temporal', dict(rounds=3, quiltPureEPI=False, validateTransport=False), dict(useTemporalResampling=True, temporalUpdateForDynamicScene=True),
        scene=str(ROOT/'data/light_field/validation_quilt_motion.pyscene'), frames=4, dynamic=True, cameraMotion=True)
    add('resize', dimensions=[88, 48], resize=True)
    add('defaults', checkDefaults=True, frames=1)
    add('interlaced', dict(representation='DirectInterlaced', neighbors='RandomScreenDisk', quiltPureEPI=False,
        randomDiskSampling='SingleView', spatialNeighbors=6, angularNeighbors=0), dimensions=[64, 48])
    return result


def launch(out, name, cfg, runtime=RUNTIME):
    directory = out/name
    if (directory/'complete.json').exists(): return directory
    directory.mkdir(parents=True, exist_ok=True)
    c = copy.deepcopy(cfg); c['output'] = str(directory)
    write(directory/'config.json', c)
    env = {k:v for k,v in os.environ.items() if not k.startswith('LF_')}
    env['LF_DECOUPLED_CONFIG'] = str(directory/'config.json')
    print('Validating', name, flush=True)
    with (directory/'process.log').open('w') as log:
        p = subprocess.run([str(runtime/'Mogwai.exe'), '--headless', '--device-type', 'd3d12', '--script',
            str(ROOT/'tests/light_field/render_quilt_decoupled.py')], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
    assert p.returncode == 0 and (directory/'complete.json').exists(), (name, directory/'process.log')
    return directory


def compare(a, b, cfg, exact=False, onlyFrames=None):
    left, right = read(a/'frames.json'), read(b/'frames.json')
    assert len(left) == len(right) == cfg['frames'], (a.name, b.name, 'frame count')
    checks = []
    for x, y in zip(left, right):
        frame = x['frame']; assert frame == y['frame']
        if onlyFrames is not None and frame not in onlyFrames: continue
        assert x['statistics'] == y['statistics'], (a.name, frame, 'statistics')
        im = rgb(next(a.glob(f'frame-{frame}.*.exr'))).astype('f8')
        other = rgb(next(b.glob(f'frame-{frame}.*.exr'))).astype('f8')
        if exact: assert np.array_equal(im, other), (a.name, frame, 'RGB')
        ydiff = abs((im-other) @ np.array([.299, .587, .114]))
        assert np.allclose(im @ [.299,.587,.114], other @ [.299,.587,.114], rtol=5e-5, atol=2e-5), (a.name, frame, ydiff.max())
        blobs = []
        if 'neighbors' in x:
            for p in a.glob(f'neighbors-{frame}.u32*'):
                q = b/p.name
                # Full selected reservoir bytes and retained light buffer, not
                # merely counters or luminance, establish history preservation.
                assert p.read_bytes() == q.read_bytes(), (a.name, frame, p.name)
                blobs.append(p.name)
            if 'empty-disk-slots' in a.name:
                ids = np.fromfile(a/f'neighbors-{frame}.u32', dtype='<u4')
                assert np.all(ids == 0xffffffff), 'Expected six empty proposal slots'
        failures = {k:x['statistics'][k] for k in FAILURES}
        if cfg.get('strict'): assert not any(failures.values()), (a.name, failures)
        if cfg['options']['reSTIRPathTracingOptions']['useTemporalResampling'] and frame > 0:
            assert x['statistics']['temporalDomains'] > 0 and x['statistics']['temporalForwardShifts'] > 0
        if cfg.get('sceneKind') == 'emitter':
            assert np.allclose(im, [0,1,0], rtol=1e-5, atol=1e-5)
            assert np.allclose(other, [0,1,0], rtol=1e-5, atol=1e-5)
        checks.append(dict(frame=frame, shaderYMaxAbsDifference=float(ydiff.max()), exactRGB=bool(np.array_equal(im,other)),
            exactDiagnosticFiles=blobs, transportFailures=failures, temporalDomains=x['statistics']['temporalDomains'],
            temporalForwardShifts=x['statistics']['temporalForwardShifts']))
    return checks


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--case', default=''); p.add_argument('--old-interlaced', action='store_true'); args=p.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    result = read(out/'results.json') if (out/'results.json').exists() else dict(benchmarksRun=False, timingMeasured=False, cases={})
    for name, cfg in cases().items():
        if args.case and args.case != name: continue
        if name == 'defaults':
            auto = launch(out, name+'-auto', cfg)
            c = copy.deepcopy(cfg); c['options']['reSTIRPathTracingOptions']['useDecoupledShading'] = True
            on = launch(out, name+'-true', c)
            result['cases'][name] = compare(auto, on, cfg, True)
        elif name == 'interlaced':
            auto = launch(out, name+'-auto', cfg)
            assert read(auto/'effective-properties.json')['reSTIRPathTracingOptions']['useDecoupledShading'] is False
            c = copy.deepcopy(cfg); c['options']['reSTIRPathTracingOptions']['useDecoupledShading'] = False
            off = launch(out, name+'-false', c)
            result['cases'][name] = compare(auto, off, cfg, True)
            if args.old_interlaced:
                # The archived SSA binary predates this feature, but its private
                # StandardMaterial override is emission-only. Restore the stock
                # material in a validation copy so both run the same scene.
                baseline = out/'interlaced-baseline-runtime'
                if not baseline.exists(): shutil.copytree(OLD, baseline)
                material = Path('shaders/Rendering/Materials/StandardMaterialInstance.slang')
                shutil.copy2(RUNTIME/material, baseline/material)
                before = launch(out, name+'-old-matched-material', c, baseline)
                result['cases'][name+'-old-matched-material'] = compare(before, off, cfg, True)
                result['archivedInterlacedBaseline'] = dict(source=str(OLD), copy=str(baseline),
                    materialOverrideRemoved=str(material), materialSHA256=sha(baseline/material),
                    note='Archived private quilt scheduling is inactive for interlaced rendering.')
        else:
            c = copy.deepcopy(cfg); c['options']['reSTIRPathTracingOptions']['useDecoupledShading'] = False
            off = launch(out, name+'-false', c)
            c['options']['reSTIRPathTracingOptions']['useDecoupledShading'] = True
            on = launch(out, name+'-true', c)
            result['cases'][name] = compare(off, on, cfg, name == 'no-neighbors')
        write(out/'results.json', result)
        print(name, 'PASS', flush=True)
    if not args.case or args.case == 'toggle':
        cfg = cases()['point-one-round']; cfg['toggle'] = True
        cfg['options']['reSTIRPathTracingOptions']['useDecoupledShading'] = True
        toggled = launch(out, 'toggle', cfg)
        checks = compare(out/'point-one-round-true', toggled, cfg, True, {0,2})
        checks += compare(out/'point-one-round-false', toggled, cfg, True, {1})
        result['cases']['toggle'] = checks
        write(out/'results.json', result)
    result['sourceSHA256'] = {str(p.relative_to(ROOT)):sha(p) for folder in [ROOT/'Source/Modules/ReSTIRPathTracing',ROOT/'Source/RenderPasses/PathTracer']
                              for p in folder.iterdir() if p.suffix in ['.slang','.cpp','.h']}
    write(out/'results.json', result)


if __name__ == '__main__': main()

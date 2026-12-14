"""Untimed primary-emission decomposition of the Gaussian equal-time campaign.

Private shaders export EPI's retained primary buffer and PT's primary-only
contribution. All full images and both reference halves must replay bitwise.
"""
import argparse
import copy
import difflib
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from single_view_equal_time import read, write, sha, rgb, subset, IGNORE

R = Path(__file__).resolve().parents[2]
P = R / 'build/lf-gaussian-two-round-equal-time/20261014'
O = R / 'build/lf-gaussian-primary-diagnosis/20261014'
TRACE = 'shaders/RenderPasses/PathTracer/PathTracer.slang'
RESOLVE = 'shaders/RenderPasses/PathTracer/ResolveLightField.cs.slang'


def progress(message):
    print(message, flush=True)
    write(O / 'progress.json', dict(message=message, updated=time.time()))


def replace_one(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def diagnostic_trace(original):
    # PT does not otherwise use restirPTData.pathL0. Preserve path.L and every
    # transport/RNG operation; only export the selected physical channel in w.
    s = replace_one(original,
        '            attenuatedEmission = path.thp * misWeight * bsdfProperties.emission;',
        '''            attenuatedEmission = path.thp * misWeight * bsdfProperties.emission;
#if USE_LIGHT_FIELD && !USE_RESTIRPT
            if (isPrimaryHit) path.restirPTData.pathL0 = attenuatedEmission;
#endif''')
    s = replace_one(s, '            addToPathContribution(path, emitterRadiance);',
        '''            addToPathContribution(path, emitterRadiance);
#if USE_LIGHT_FIELD && !USE_RESTIRPT
            if (path.getVertexIndex() == 1) path.restirPTData.pathL0 = path.thp * emitterRadiance;
#endif''')
    s = replace_one(s,
        '        lfTargetColor[id] = float4(accumulated + color / float(kSamplesPerPixel), 1.f);',
        '''#if !USE_RESTIRPT
        float diagnosticAccumulated = path.getSampleIdx() == kSamplesPerPixel - 1 ? 0.f : lfTargetColor[id].w;
        float diagnosticPrimary = diagnosticAccumulated + path.restirPTData.pathL0[id % 3u] / float(kSamplesPerPixel);
        lfTargetColor[id] = float4(accumulated + color / float(kSamplesPerPixel), diagnosticPrimary);
#else
        lfTargetColor[id] = float4(accumulated + color / float(kSamplesPerPixel), 1.f);
#endif''')
    return s


def primary_resolve(original):
    s = replace_one(original, '    return gTargetColor[id].xyz + r.integrand * r.weight;',
                    '    return gTargetColor[id].xyz; // Untimed retained-primary export.')
    # The remaining occurrence belongs to the conventional PT branch.
    marker = '#else\n    return gTargetColor[id].xyz;\n#endif\n}'
    return replace_one(s, marker,
        '#else\n    return float3(gTargetColor[id].w); // Untimed PT-primary export.\n#endif\n}')


def prepare():
    O.mkdir(parents=True, exist_ok=True)
    if (O / 'manifest.json').exists():
        assert read(O / 'manifest.json')['controllerSHA256'] == sha(Path(__file__))
        return
    parent = read(P / 'manifest.json')
    assert parent['status'] == 'complete'
    assert shutil.disk_usage(O).free > 6 * 2**30
    source = Path(parent['runtime'])
    for p, h in parent['runtimeHashes'].items():
        assert sha(source / p) == h, p
    progress('Preparing private diagnostic runtime')
    shutil.copytree(source, O / 'runtime', ignore=IGNORE)
    shutil.copy2(P / 'worker.py', O / 'worker.py')
    shutil.copy2(Path(__file__), O / Path(__file__).name)
    patch = []
    for rel, transform in [(TRACE, diagnostic_trace), (RESOLVE, primary_resolve)]:
        original = (O / 'runtime' / rel).read_text()
        (O / ('original-' + Path(rel).name)).write_bytes((O / 'runtime' / rel).read_bytes())
        changed = transform(original)
        (O / ('diagnostic-' + Path(rel).name)).write_text(changed, encoding='utf-8')
        patch.extend(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
                                        fromfile=rel, tofile='diagnostic/' + rel))
    (O / 'diagnostic-only.patch').write_text(''.join(patch), encoding='utf-8')
    write(O / 'manifest.json', dict(status='prepared', parent=str(P),
        parentManifestSHA256=sha(P / 'manifest.json'), sourceRuntime=str(source),
        runtimeHashes=parent['runtimeHashes'], controllerSHA256=sha(Path(__file__)),
        workerSHA256=sha(O / 'worker.py'), seeds=parent['seeds'],
        scope='Primary camera-visible emission versus remaining DI+indirect lighting. Eight native paired seeds for EPI/PT22/PT23; same-filter 16384-SPP split component reference. No timing reruns or production changes.',
        diagnostic='PT primary contribution is recorded without changing path.L, RNG, MIS, or bounce settings. EPI exports its existing retained-primary buffer. Resolve-only mode selects the component. Full-image replay is mandatory.'))


def launch(label, c, mode):
    f = O / label
    if not (f / 'completion.json').exists():
        assert not f.exists(), f
        assert shutil.disk_usage(O).free > 4 * 2**30
        busy = subprocess.run(['powershell', '-NoProfile', '-Command',
            '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
        assert not busy.stdout.strip(), 'Renderer already active'
        shutil.copy2(O / ('diagnostic-' + Path(TRACE).name), O / 'runtime' / TRACE)
        shutil.copy2(O / (('original-' if mode == 'full' else 'diagnostic-') + Path(RESOLVE).name), O / 'runtime' / RESOLVE)
        f.mkdir(parents=True)
        write(f / 'settings.json', c)
        write(f / 'diagnostic.json', dict(mode=mode, shaderHashes={x: sha(O / 'runtime' / x) for x in [TRACE, RESOLVE]}))
        env = {k:v for k,v in os.environ.items() if not k.startswith(('LF_', 'SV_EQUAL_TIME'))}
        env.update(LF_EQUAL_TIME_OUTPUT=str(f), LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),
                   FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
        progress('Running ' + label)
        with (f / 'process.log').open('w') as log:
            result = subprocess.run([str(O/'runtime/Mogwai.exe'), '--headless', '--device-type', 'd3d12',
                '--script', str(O/'worker.py')], cwd=R, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900)
        assert result.returncode == 0 and (f / 'completion.json').exists(), f
    assert read(f/'settings.json') == c
    assert read(f/'diagnostic.json')['mode'] == mode
    subset(read(f/'effective-properties.json'), {k:v for k,v in c['options'].items() if k != 'fixedSeed'})
    assert read(f/'configuration.json')['camera'] == read(P/'quality/epi/configuration.json')['camera']
    assert read(f/'device.json') == read(P/'quality/epi/device.json')
    assert '(Error)' not in (f/'process.log').read_text(errors='replace')
    return f


def image_rows(folder):
    return [rgb(folder / x['image']) for x in read(folder/'samples.json')]


def check_replay(folder, old):
    a, z = read(folder/'samples.json'), read(old/'samples.json')
    assert len(a) == len(z)
    for x,y in zip(a,z):
        assert x['seed'] == y['seed']
        assert np.array_equal(rgb(folder/x['image']).view('u4'), rgb(old/y['image']).view('u4')), (folder,x['seed'])
    write(folder/'replay.json', dict(bitwiseEqual=True, images=len(a), historical=str(old)))


def validate_export():
    if (O/'export-validation.json').exists():
        assert read(O/'export-validation.json')['passed']
        return
    epi = copy.deepcopy(read(P/'configs.json')['epi'])
    epi.update(dimensions=[144,256], seeds=[100000,204728],
        scene=str(R/'build/primary-emission-shift-radius/20261013/emitter-only.pyscene'))
    pt = copy.deepcopy(epi)
    pt['method']='pt'
    pt['options']['useReSTIRPT']=False
    pt['options']['lightFieldOptions'].update(neighbors='None', separatePrimaryEmission=False,
                                            jointPoolBuilder='Analytic', jointNeighborSelection='RankedPool')
    # EPI's filter stride is 4+2 here; PT's stride is 4. Match seed*stride.
    pt['seeds']=[150000,307092]
    a=launch('validation/emitter-epi',epi,'primary')
    z=launch('validation/emitter-pt',pt,'primary')
    full=launch('validation/emitter-pt-full',pt,'full')
    checks=[]
    for x,y,q in zip(image_rows(a),image_rows(z),image_rows(full)):
        assert np.array_equal(x.view('u4'),y.view('u4')), float(abs(x-y).max())
        assert np.allclose(y,q,rtol=0,atol=2e-5), float(abs(y-q).max())
        checks.append(dict(alignedFilterPrimaryBitwiseEqual=True, emitterOnlyFullMaxAbs=float(abs(y-q).max())))
    write(O/'export-validation.json',dict(passed=True,checks=checks,
        note='Single planar emitter, no indirect illumination. Matched primary-filter RNG streams; EPI retained buffer agrees bitwise with PT diagnostic export.'))


def run():
    prepare()
    # Verify the PT instrumentation on the actual native benchmark before references.
    for arm in ['pt22','epi','pt23']:
        c=read(P/f'quality/{arm}/settings.json')
        f=launch('full/'+arm,c,'full')
        check_replay(f,P/'quality'/arm)
    validate_export()
    for arm in ['epi','pt22','pt23']:
        c=read(P/f'quality/{arm}/settings.json')
        f=launch('primary/'+arm,c,'primary')
        images=image_rows(f)
        assert np.array_equal(images[0].view('u4'),images[-1].view('u4'))
    for half in range(2):
        old=P/f'reference/half-{half}-chunk-0'
        c=read(old/'settings.json')
        f=launch(f'reference/full-{half}',c,'full')
        x=rgb(f/read(f/'reference.json')['image'])
        y=rgb(old/read(old/'reference.json')['image'])
        assert np.array_equal(x.view('u4'),y.view('u4'))
        write(f/'replay.json',dict(bitwiseEqual=True,historical=str(old)))
        launch(f'reference/primary-{half}',c,'primary')
    # Restore private shader copies as well as checking the unchanged source runtime.
    for rel in [TRACE,RESOLVE]:
        shutil.copy2(O/('original-'+Path(rel).name),O/'runtime'/rel)
    m=read(O/'manifest.json')
    for rel,h in m['runtimeHashes'].items():
        assert sha(Path(m['sourceRuntime'])/rel)==h,rel
        assert sha(O/'runtime'/rel)==h,rel
    m.update(status='captures-complete',sourceRuntimeUnchanged=True,privateRuntimeRestored=True,
             fullImagesReplayedBitwise=27,referenceHalvesReplayedBitwise=2)
    write(O/'manifest.json',m)
    progress('Primary-emission diagnostic captures complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','run'])
    args=parser.parse_args()
    if args.stage=='prepare': prepare()
    else: run()

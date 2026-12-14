"""Small SA correctness captures, without timing or image-quality benchmarks.

Run with a Python environment containing numpy and OpenCV with EXR support.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess

os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'build/windows-ninja-msvc/bin/Release'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    busy = subprocess.run(['powershell', '-NoProfile', '-Command',
        '@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'], capture_output=True, text=True)
    assert not busy.stdout.strip(), 'Another Falcor process is active; do not disrupt it'
    options = dict(samplesPerPixel=1, fixedSeed=713, tracePassMode='MinimalPayload', useReSTIRPT=True,
        useSER=False, maxSurfaceBounces=6, maxDiffuseBounces=6, maxSpecularBounces=6,
        maxTransmissionBounces=6, useRussianRoulette=True, emissiveSampler='Power', colorFormat='RGBA32F',
        reSTIRPathTracingOptions=dict(sampleDI=True, useAreaReservoirs=False, useTemporalResampling=False,
            useDecoupledShading=True, shiftMapping='Hybrid', retraceScheduleType='Compact', maxHistoryLength=20),
        lightFieldOptions=dict(representation='Quilt', filter='Point', repurposing=False,
            calibrationProfile=str(ROOT / 'data/light_field/looking_glass_go.json'),
            neighbors='QuiltEPIDisk', quiltCombinedSA=True, quiltPureEPI=False, rounds=1,
            spatialNeighbors=3, angularNeighbors=3, spatialRadius=10., quiltAngularViewCount=8,
            reuseSchedule='Direct', separatePrimaryEmission=True, neighborDiagnosticSamples=512,
            validateTransport=False))
    cases = {
        'sa-3-3': {},
        'sa-8-8': dict(spatialNeighbors=8, angularNeighbors=8, quiltAngularViewCount=0),
        'sa-empty-spatial': dict(spatialRadius=1e6),
        'sa-0-0': dict(spatialNeighbors=0, angularNeighbors=0, neighborDiagnosticSamples=0),
        's-legacy': dict(quiltCombinedSA=False, quiltViewCount=1),
        'sa-6-0': dict(spatialNeighbors=6, angularNeighbors=0),
        'a-legacy': dict(quiltCombinedSA=False, quiltPureEPI=True),
        'sa-0-6': dict(spatialNeighbors=0, angularNeighbors=6, quiltAngularViewCount=0),
    }
    result = dict(benchmarksRun=False, timingMeasured=False, dimensions=[176, 96], framesPerCase=1, cases={})
    images = {}
    for name, overrides in cases.items():
        folder = out / name
        folder.mkdir(exist_ok=True)
        o = copy.deepcopy(options)
        o['lightFieldOptions'].update(overrides)
        cfg = dict(options=o, scene='test_scenes/cornell_box.pyscene', dimensions=[176, 96],
            frames=1, output=str(folder))
        (folder/'config.json').write_text(json.dumps(cfg, indent=2))
        env = {k: v for k, v in os.environ.items() if not k.startswith('LF_')}
        env.update(LF_DECOUPLED_CONFIG=str(folder/'config.json'), FALCOR_DEVMODE='0', PYTHONDONTWRITEBYTECODE='1')
        print('Checking', name, flush=True)
        with (folder/'process.log').open('w') as log:
            proc = subprocess.run([str(RUNTIME/'Mogwai.exe'), '--headless', '--device-type', 'd3d12',
                '--script', str(ROOT/'tests/light_field/render_quilt_decoupled.py')], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, timeout=240, creationflags=subprocess.CREATE_NO_WINDOW)
        assert proc.returncode == 0 and (folder/'complete.json').exists(), (name, folder/'process.log')
        log = (folder/'process.log').read_text(errors='replace')
        assert '(Error)' not in log and 'error C' not in log, (name, folder/'process.log')
        frame = json.loads((folder/'frames.json').read_text())[0]
        image = cv2.imread(str(next(folder.glob('frame-0.*.exr'))), cv2.IMREAD_UNCHANGED)
        assert image is not None and np.isfinite(image).all() and np.any(image[..., :3] > 0), name
        images[name] = image
        info = dict(finiteNonzeroImage=True)
        if 'neighbors' in frame:
            meta = frame['neighbors']
            expected = o['lightFieldOptions']['spatialNeighbors'] + o['lightFieldOptions']['angularNeighbors'] if o['lightFieldOptions']['quiltCombinedSA'] else 6
            assert meta['slots'] == expected and meta['rounds'] == 1, (name, meta)
            ids = np.fromfile(folder/'neighbors-0.u32', dtype='<u4').reshape(meta['sampleCount'], expected)
            targets = np.arange(meta['sampleCount'], dtype=np.uint32) * meta['sampleStride']
            def view(v):
                return (5 - (v // 176) // 16) * 11 + (v % 176) // 16
            if o['lightFieldOptions']['quiltCombinedSA']:
                s = o['lightFieldOptions']['spatialNeighbors']
                valid = ids != np.uint32(0xffffffff)
                own = np.broadcast_to(view(targets)[:, None], ids.shape)
                donor = view(np.where(valid, ids, 0))
                assert np.all(donor[:, :s][valid[:, :s]] == own[:, :s][valid[:, :s]]), name
                assert np.all(donor[:, s:][valid[:, s:]] != own[:, s:][valid[:, s:]]), name
                target_y = np.broadcast_to(((targets // 176) % 16)[:, None], ids.shape)
                donor_y = (ids // 176) % 16
                assert np.all(donor_y[:, s:][valid[:, s:]] == target_y[:, s:][valid[:, s:]]), name
                if name == 'sa-empty-spatial':
                    assert not valid[:, :s].any() and valid[:, s:].any(), name
            info['slots'] = expected
        result['cases'][name] = info
    result['endpointParity'] = {}
    for old, new in [('s-legacy', 'sa-6-0'), ('a-legacy', 'sa-0-6')]:
        assert np.array_equal(images[old], images[new]), (old, new, 'image mismatch')
        for suffix in ['', '.reservoirs.bin']:
            assert (out/old/('neighbors-0.u32'+suffix)).read_bytes() == (out/new/('neighbors-0.u32'+suffix)).read_bytes(), (old, new, suffix)
        result['endpointParity'][new] = dict(exactRGB=True, exactDonorIDs=True, exactReservoirs=True)
    (out/'results.json').write_text(json.dumps(result, indent=2))
    print('QUILT_SA_VALIDATION_PASS: finite output, donor partition, slot counts and exact S/A endpoints; no benchmarks.', flush=True)


if __name__ == '__main__':
    main()

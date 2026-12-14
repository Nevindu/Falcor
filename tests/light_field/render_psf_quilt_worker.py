"""Private native-PT worker: exactly 64 independent 64-spp quilt frames."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import runpy
import time
from falcor import *

out = Path(os.environ['LF_PSF_OUTPUT'])
cfg = json.loads((out / 'plan.json').read_text())

def save(name, value):
    (out / name).write_text(json.dumps(value, indent=2, default=str))

ns = runpy.run_path(str(out / 'scripts/LightFieldPSF.py'))
graph = ns['LightFieldPSF']
renderer = graph.getPass('PathTracer')
accumulator = graph.getPass('Accumulate')
output = 'Accumulate.output'
m.addGraph(graph)
m.resizeFrameBuffer(*cfg['dimensions'])
m.loadScene(str(out / 'data/light_field/psf_point/point_source.pyscene'))
m.clock.pause()
m.ui = False
m.profiler.enabled = False
camera = m.scene.camera
assert camera.apertureRadius == 0
assert m.scene.stats['materialCount'] == 1
material = m.scene.get_material(0)
assert material.name == 'PSFEmitter' and material.emissive
camera_info = {k: [getattr(camera, k).x, getattr(camera, k).y, getattr(camera, k).z]
               for k in ['position', 'target', 'up']}
camera_info.update({k: getattr(camera, k) for k in ['focalLength', 'frameHeight', 'aspectRatio', 'focalDistance', 'apertureRadius']})
save('configuration.json', dict(camera=camera_info, sceneStats=dict(m.scene.stats), options=dict(renderer.properties), accumulation='Double', primaryEmissionIncluded=True))
print('SCENE_LOADED', flush=True)
renderer.fixedSeed = 901
m.renderFrame()
device = graph.get_output(output).device
device.wait()
save('device.json', dict(adapter=device.info.adapter_name, api=device.info.api_name))
save('effective-properties.json', dict(renderer.properties))
assert graph.get_output(output).width == cfg['dimensions'][0]
assert graph.get_output(output).height == cfg['dimensions'][1]
accumulator.reset()  # The warmup frame is not part of the 4096-spp result.
times = []
started = time.perf_counter()
for i, seed in enumerate(cfg['seeds']):
    renderer.fixedSeed = seed
    begin = time.perf_counter()
    m.renderFrame()
    device.wait()
    times.append(1000 * (time.perf_counter() - begin))
    if (i + 1) % 8 == 0:
        progress = dict(completedFrames=i+1, completedSPP=(i+1)*64, totalSPP=4096, seconds=time.perf_counter()-started)
        save('progress.json', progress)
        print(json.dumps(progress), flush=True)

m.frameCapture.outputDir = str(out)
m.frameCapture.baseFilename = 'psf-4096spp'
m.frameCapture.capture()
device.wait()
create = ctypes.windll.kernel32.CreateFileW
create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
create.restype = wintypes.HANDLE
close = ctypes.windll.kernel32.CloseHandle
close.argtypes = [wintypes.HANDLE]
deadline = time.monotonic() + 120
while time.monotonic() < deadline:
    paths = list(out.glob('psf-4096spp.Accumulate.output.*.exr'))
    if len(paths) == 1 and paths[0].stat().st_size > 0:
        handle = create(str(paths[0]), 0x80000000, 0, None, 3, 0, None)
        if handle != ctypes.c_void_p(-1).value:
            close(handle)
            break
    time.sleep(.05)
else:
    raise RuntimeError('EXR writer did not finish')
save('reference.json', dict(image=paths[0].name, spp=4096, frames=64, sppPerFrame=64,
     seeds=cfg['seeds'], frameMs=times, renderSeconds=sum(times)/1000, elapsedSeconds=time.perf_counter()-started,
     timing='Fenced frame times; excludes warmup, compilation and capture from renderSeconds. Not an equal-time benchmark.'))
save('worker-completion.json', dict(complete=True))
print('PSF_QUILT_COMPLETE', flush=True)
exit()

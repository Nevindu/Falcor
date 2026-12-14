"""Headless worker for the native, fixed-work nominal-camera comparison."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import time
from falcor import *

out = Path(os.environ['LF_COMPARISON_OUTPUT'])
cfg = json.loads((out / 'settings.json').read_text())

def save(name, value):
    (out / name).write_text(json.dumps(value, indent=2, default=str))

reference = cfg['phase'] == 'reference'
graph = RenderGraph('NominalCameraComparison')
renderer = createPass('PathTracer', cfg['options'])
graph.addPass(renderer, 'PathTracer')
output = 'PathTracer.color'
if reference:
    accumulator = createPass('AccumulatePass', dict(enabled=True, precisionMode='Double', autoReset=False, maxFrameCount=0))
    graph.addPass(accumulator, 'Accumulate')
    graph.addEdge(output, 'Accumulate.input')
    output = 'Accumulate.output'
graph.markOutput(output)
m.addGraph(graph)
m.loadScene(cfg['scene'])
m.resizeFrameBuffer(*cfg['dimensions'])
m.clock.pause()
m.ui = False
m.profiler.enabled = False
camera = m.scene.camera
camera_state = {k: [getattr(camera, k).x, getattr(camera, k).y, getattr(camera, k).z]
                for k in ('position', 'target', 'up')}
camera_state.update({k: getattr(camera, k) for k in
                    ('aspectRatio', 'focalLength', 'frameHeight', 'focalDistance', 'apertureRadius')})
save('configuration.json', dict(options=cfg['options'], dimensions=cfg['dimensions'], camera=camera_state,
     scene=cfg['scene'], accumulation='Double' if reference else 'None', profilerEnabled=False))
for i in range(3):
    renderer.fixedSeed = 900000 + i
    m.renderFrame()
device = graph.get_output(output).device
device.wait()
save('device.json', dict(adapter=device.info.adapter_name, api=device.info.api_name))
save('effective-properties.json', dict(renderer.properties))
save('scene-stats.json', dict(m.scene.stats))
m.frameCapture.outputDir = str(out)

def estimate(seed):
    renderer.fixedSeed = seed
    start = time.perf_counter()
    m.renderFrame()
    device.wait()
    return 1000 * (time.perf_counter() - start)

def capture(label):
    m.frameCapture.baseFilename = label
    m.frameCapture.capture()
    device.wait()
    create = ctypes.windll.kernel32.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = ctypes.windll.kernel32.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        paths = list(out.glob(label + '.' + output + '.*.exr'))
        if len(paths) == 1 and paths[0].stat().st_size > 0:
            handle = create(str(paths[0]), 0x80000000, 0, None, 3, 0, None)
            if handle != ctypes.c_void_p(-1).value:
                close(handle)
                return paths[0].name
        time.sleep(.02)
    raise RuntimeError('Capture writer did not finish: ' + label)

if cfg['phase'] == 'timing':
    times = []
    for i in range(40):
        elapsed = estimate(700000 + 1000003 * i)
        if i >= 24:
            times.append(elapsed)
    save('timing.json', dict(samplesMs=times, warmupTrials=24, measuredTrials=16,
         profilerEnabled=False, captureEnabled=False, statisticsReadback=False, seedAssignmentTimed=False))
elif reference:
    rows = []
    for half, seeds in enumerate(cfg['referenceSeeds']):
        accumulator.reset()
        started = time.perf_counter()
        for i, seed in enumerate(seeds):
            estimate(seed)
            if (i + 1) % 16 == 0 or i + 1 == len(seeds):
                save('progress.json', dict(half=half, completedFrames=i+1, totalFrames=len(seeds),
                     completedSPP=(i+1)*cfg['options']['samplesPerPixel'], seconds=time.perf_counter()-started))
        rows.append(dict(half=half, image=capture(f'half-{half}'), frames=len(seeds),
                         spp=len(seeds)*cfg['options']['samplesPerPixel']))
        save('reference.json', rows)
else:
    rows = []
    for i, seed in enumerate(cfg['seeds']):
        elapsed = estimate(seed)
        row = dict(seed=seed, elapsedMs=elapsed, image=capture(f'sample-{i:02d}'))
        row['statistics'] = renderer.readLightFieldStatistics()
        rows.append(row)
        save('samples.json', rows)
save('completion.json', dict(complete=True))
print('LF_NOMINAL_COMPARISON_DONE', cfg['phase'], flush=True)
exit()

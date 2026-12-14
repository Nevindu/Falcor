"""Mogwai worker: independent estimates averaged on the GPU, then captured once."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import statistics
import time
from falcor import *

out = Path(os.environ['SV_ACCUM_OUTPUT'])
cfg = json.loads(Path(os.environ['SV_ACCUM_SETTINGS']).read_text())


def save(name, value):
    target = out / name
    temp = target.with_suffix(target.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str))
    for attempt in range(500):
        try:
            temp.replace(target)
            return
        except PermissionError:
            if attempt == 499:
                raise
            time.sleep(.01)


graph = RenderGraph('SingleViewAccumulated')
renderer = createPass('PathTracer', cfg['options'])
primary = createPass('VBufferRT', cfg['vbufferOptions'])
accum = createPass('AccumulatePass', cfg['accumulationOptions'])
graph.addPass(primary, 'VBufferRT')
graph.addPass(renderer, 'PathTracer')
graph.addPass(accum, 'AccumulatePass')
for name in ('vbuffer', 'viewW', 'mvec'):
    graph.addEdge('VBufferRT.' + name, 'PathTracer.' + name)
graph.addEdge('PathTracer.color', 'AccumulatePass.input')
graph.markOutput('AccumulatePass.output')
if cfg['phase'] == 'validate':
    graph.markOutput('PathTracer.color')
m.addGraph(graph)
m.loadScene(cfg['scene'])
m.resizeFrameBuffer(*cfg['dimensions'])
m.clock.pause()
m.ui = False
m.profiler.enabled = False
camera = m.scene.camera
for key, value in cfg['camera'].items():
    setattr(camera, key, float3(*value) if isinstance(value, list) else value)
for i in range(3):
    renderer.fixedSeed = 900000 + i
    m.renderFrame()
device = graph.get_output('AccumulatePass.output').device
device.wait()
camera_state = {k: [getattr(camera, k).x, getattr(camera, k).y, getattr(camera, k).z]
                for k in ('position', 'target', 'up')}
camera_state.update({k: getattr(camera, k) for k in
                    ('aspectRatio', 'focalLength', 'frameHeight', 'focalDistance',
                     'apertureRadius', 'nearPlane', 'farPlane')})
save('configuration.json', dict(dimensions=cfg['dimensions'], camera=camera_state,
     scene=cfg['scene'], graph='VBufferRT -> PathTracer -> AccumulatePass',
     accumulation=dict(accum.properties), profilerEnabled=False))
save('effective-properties.json', dict(renderer.properties))
save('vbuffer-properties.json', dict(primary.properties))
save('device.json', dict(adapter=device.info.adapter_name, api=device.info.api_name))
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
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = ctypes.windll.kernel32.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    outputs = ['AccumulatePass.output']
    if cfg['phase'] == 'validate':
        outputs.append('PathTracer.color')
    result = {}
    deadline = time.monotonic() + 120
    while len(result) != len(outputs):
        assert time.monotonic() < deadline, 'Asynchronous capture did not finish'
        for output in outputs:
            if output in result:
                continue
            paths = list(out.glob(label + '.' + output + '.*.exr'))
            if len(paths) == 1 and paths[0].stat().st_size > 0:
                handle = create(str(paths[0]), 0x80000000, 0, None, 3, 0, None)
                if handle != ctypes.c_void_p(-1).value:
                    close(handle)
                    result[output] = paths[0].name
        if len(result) != len(outputs):
            time.sleep(.02)
    return result


if cfg['phase'] == 'validate':
    rows = []
    # Every sequence follows unrelated warmup frames, then an explicit reset.
    for sequence in range(2):
        for i in range(3):
            estimate(19000000 + 10 * sequence + i)
        accum.reset()
        for i, seed in enumerate(cfg['seeds']):
            elapsed = estimate(seed)
            rows.append(dict(sequence=sequence, index=i, seed=seed, elapsedMs=elapsed,
                             images=capture(f'seq{sequence}-frame{i}')))
    save('validation-frames.json', rows)
else:
    # Pilot samples determine N before drawing any scored samples. The scored
    # run has a fixed N, avoiding a stopping rule based on its own ray costs.
    start = time.perf_counter()
    i = 0
    while time.perf_counter() - start < 2:
        estimate(21000000 + i)
        i += 1
    calibration = [estimate(22000000 + j) for j in range(24)]
    save('calibration.json', dict(samplesMs=calibration, meanMs=statistics.mean(calibration),
                                preconditionFrames=i))
    if cfg['phase'] != 'pilot':
        count = cfg.get('frameCount') or max(1, round(cfg['budgetMs'] / statistics.mean(calibration)))
        accum.reset()
        times = []
        start = time.perf_counter()
        last_progress = start
        for i in range(count):
            times.append(estimate(cfg['seedStart'] + i))
            if time.perf_counter() - last_progress > 20:
                save('progress.json', dict(frames=i + 1, totalFrames=count, renderMs=sum(times)))
                last_progress = time.perf_counter()
        loop_wall = 1000 * (time.perf_counter() - start)
        images = capture('accumulated')
        save('result.json', dict(frames=count, samplesPerFrame=cfg['options']['samplesPerPixel'],
             initialPathsPerPixel=count * cfg['options']['samplesPerPixel'],
             seedStart=cfg['seedStart'], seedEnd=cfg['seedStart'] + count - 1,
             renderMs=sum(times), loopWallMs=loop_wall, frameTimesMs=times,
             images=images, warmupExcluded=True, captureExcluded=True,
             timingScope='sum(renderFrame + device.wait), including VBuffer, PathTracer and double GPU accumulation',
             seedAssignmentTimed=False, fixedFrameCountChosenBeforeScoredSeeds=True))
save('completion.json', dict(complete=True))
print('SINGLE_VIEW_ACCUMULATED_DONE', cfg['phase'], flush=True)
exit()

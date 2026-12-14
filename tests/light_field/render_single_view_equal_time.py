"""Dedicated Mogwai worker for the normal single-view equal-time campaign."""
import json
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import time
from falcor import *

out = Path(os.environ['SV_EQUAL_TIME_OUTPUT'])
cfg = json.loads(Path(os.environ['SV_EQUAL_TIME_SETTINGS']).read_text())


def save(name, data):
    target = out / name
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, default=str))
    # Windows readers can briefly deny deletion of the old metadata file.
    # Keep the replacement atomic and retry outside the timed render region.
    for attempt in range(500):
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if attempt == 499:
                raise
            time.sleep(.01)


graph = RenderGraph('SingleViewEqualTime')
renderer = createPass('PathTracer', cfg['options'])
primary = createPass('VBufferRT', cfg['vbufferOptions'])
graph.addPass(renderer, 'PathTracer')
graph.addPass(primary, 'VBufferRT')
for name in ('vbuffer', 'viewW', 'mvec'):
    graph.addEdge('VBufferRT.' + name, 'PathTracer.' + name)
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
device = graph.get_output('PathTracer.color').device
device.wait()
camera_state = {k: [getattr(camera, k).x, getattr(camera, k).y, getattr(camera, k).z]
                for k in ('position', 'target', 'up')}
camera_state.update({k: getattr(camera, k) for k in
                    ('aspectRatio', 'focalLength', 'frameHeight', 'focalDistance',
                     'apertureRadius', 'nearPlane', 'farPlane')})
save('configuration.json', dict(options=cfg['options'], dimensions=cfg['dimensions'],
     camera=camera_state, scene=cfg['scene'], accumulation='None', profilerEnabled=False,
     graph='VBufferRT(vbuffer,viewW,mvec) -> PathTracer.color',
     cameraMatrices='Not exposed by the Falcor camera Python binding; audited lens and pose instead'))
save('effective-properties.json', dict(renderer.properties))
save('vbuffer-properties.json', dict(primary.properties))
save('device.json', dict(adapter=device.info.adapter_name, api=device.info.api_name))
save('scene-stats.json', dict(m.scene.stats))
m.frameCapture.outputDir = str(out)


def estimate(seed):
    renderer.fixedSeed = seed
    start = time.perf_counter()
    m.renderFrame()
    device.wait()
    return 1000 * (time.perf_counter() - start)


def completed_capture(label):
    # FrameCapture writes EXRs on a CPU thread. device.wait() fences the GPU,
    # not that file write. An exclusive read handle proves the writer closed.
    create = ctypes.windll.kernel32.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = ctypes.windll.kernel32.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        paths = list(out.glob(label + '.PathTracer.color.*.exr'))
        if len(paths) == 1 and paths[0].stat().st_size > 0:
            handle = create(str(paths[0]), 0x80000000, 0, None, 3, 0, None)
            if handle != ctypes.c_void_p(-1).value:
                close(handle)
                return paths[0]
        time.sleep(.02)
    raise RuntimeError('Asynchronous capture did not finish: ' + label)


if cfg['phase'] == 'timing':
    precondition_start = time.perf_counter()
    precondition_frames = 0
    while time.perf_counter() - precondition_start < cfg.get('preconditioningSeconds', 0):
        estimate(1700000 + 7919 * precondition_frames)
        precondition_frames += 1
    times = []
    for i in range(24 + 16):
        elapsed = estimate(700000 + 1000003 * i)
        if i >= 24:
            times.append(elapsed)
    save('timing.json', dict(samplesMs=times, warmupTrials=24, measuredTrials=16,
         profilerEnabled=False, captureEnabled=False, statisticsReadback=False,
         seedAssignmentTimed=False, preconditioningSeconds=cfg.get('preconditioningSeconds', 0),
         preconditioningFrames=precondition_frames))
else:
    rows = []
    for index, seed in enumerate(cfg['seeds']):
        elapsed = estimate(seed)
        label = f'sample-{index:04d}'
        m.frameCapture.baseFilename = label
        m.frameCapture.capture()
        device.wait()
        captured = completed_capture(label)
        rows.append(dict(index=index, seed=seed, elapsedMs=elapsed, image=captured.name))
        save('samples.json', rows)
        if cfg.get('streaming'):
            # Bound disk use to one completed image. Only the external reducer
            # reads/deletes it, after acknowledging a completed capture.
            deadline = time.monotonic() + 300
            while not (out / f'ack-{index:04d}').exists():
                if time.monotonic() > deadline:
                    raise RuntimeError('Reference reducer did not acknowledge frame')
                time.sleep(.02)
        print('SINGLE_VIEW_SAMPLE', cfg['phase'], index, seed, flush=True)
save('completion.json', dict(complete=True))
print('SINGLE_VIEW_DONE', cfg['phase'], flush=True)
exit()

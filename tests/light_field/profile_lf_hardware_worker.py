"""Steady native workload for headless Nsight GPU Trace; no timed readbacks."""
import os
from pathlib import Path

# Reuse exactly the graph/camera setup and capture implementation used by the
# accepted benchmark. The frozen setup ends before its phase-specific runner.
source = Path(os.environ['LF_HW_BASE_WORKER']).read_text(encoding='utf-8')
prefix = source.split("if cfg['phase'] == 'profile':", 1)[0]
assert len(prefix) < len(source), 'Frozen benchmark phase boundary changed'
exec(compile(prefix, os.environ['LF_HW_BASE_WORKER'], 'exec'), globals())

assert not m.profiler.enabled
for i in range(32):
    estimate(1700000 + 7919 * i)
estimate(100000)
save('validation.json', dict(image=capture('validation')))
save('ready.json', dict(ready=True, profilerEnabled=False, elapsedClock=time.perf_counter()))
print('LF_HARDWARE_READY', flush=True)
start = time.perf_counter()
frame = 0
while time.perf_counter() - start < cfg['hardwareLoopSeconds']:
    estimate(3700000 + 7919 * (frame % 32))
    frame += 1
save('completion.json', dict(complete=True, steadyFrames=frame,
     steadySeconds=time.perf_counter()-start, hardwareTimingIsNotBenchmarkTiming=True))
print('LF_HARDWARE_DONE', flush=True)
exit()

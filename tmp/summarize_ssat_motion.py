"""Summarize the matched static/moving benchmark without additional renders."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
out = root / 'build/lf-ssat-optimized/20260929T001936Z'
report = json.loads((out / 'report.json').read_text())
assert len(report) == 8, 'Wait for all four configurations to complete'

def event(row, name):
    matches = [v for k, v in row['events'].items() if k.endswith('/'+name+'/gpu_time')]
    assert len(matches) <= 1, (name, matches)
    return matches[0] if matches else 0.

rows = []
for rounds in [1, 3]:
    for sampler in ['PrunedRace', 'Envelope']:
        pair = {r['phase']: r for r in report if r['rounds'] == rounds and r['sampler'] == sampler}
        static, moving = pair['static'], pair['moving']
        builds = moving['timingStatistics']['jointCacheBuilds'] - static['timingStatistics']['jointCacheBuilds']
        assert builds == 10, (sampler, rounds, builds)
        assert moving['timingStatistics']['jointCacheBuildsThisFrame'] == 1
        assert static['timingStatistics']['jointCacheBuildsThisFrame'] == 0
        assert moving['finiteNonblank'] and moving['processReaped']
        rows.append(dict(sampler=sampler, rounds=rounds,
            staticMs=static['wallMs'], movingMs=moving['wallMs'], extraMs=moving['wallMs']-static['wallMs'],
            extraPercent=100*(moving['wallMs']/static['wallMs']-1),
            staticSelectionMs=event(static,'LF weighted neighbor preselection'),
            movingSelectionMs=event(moving,'LF weighted neighbor preselection'),
            movingGuidanceMs=event(moving,'LF joint guidance'),
            movingCacheBuildMs=event(moving,'LF joint cache build'),
            movingPathShiftsMs=event(moving,'LF path shifts'),
            movingGatherMs=event(moving,'LF reservoir gather'),
            staticSamplesMs=static['wallSamplesMs'], movingSamplesMs=moving['wallSamplesMs'],
            motionGuidanceRefreshes=builds))

(out/'motion-summary.json').write_text(json.dumps(rows,indent=2)+'\n')
text='''# PrunedRace and Envelope with camera motion

Native 1440x2560 Go interlaced Cornell, Direct3D 12, NVIDIA RTX PRO 6000
Blackwell Workstation Edition. Repurposing OFF, temporal reuse OFF, six neighbors
per round, Gaussian LF filter, Reconnection, Direct scheduling, equal three-bounce
limits and one fresh path per subpixel. Envelope uses 35 slots with deletion;
fixed proposals are disabled. No renderer shaders were changed for this benchmark.

Each process measures static first, then translates both camera position and
target by +0.00025 world-X scene units per frame. This preserves orientation and
exercises horizontal camera motion. Each phase has six warmups and three measured
frames, plus the profiler's final drain frame. Means below are renderFrame plus
device.wait wall time; image captures and statistics reads are outside timed
intervals. Diagnostic atomics are disabled during timings. This is a short,
small-translation timing probe, not a general camera trajectory or temporal test.

| Method | Rounds | Static ms | Moving ms | Extra ms | Extra % |
| --- | ---: | ---: | ---: | ---: | ---: |
'''
for r in rows:
    text+=f"| {r['sampler']} | {r['rounds']} | {r['staticMs']:.3f} | {r['movingMs']:.3f} | {r['extraMs']:.3f} | {r['extraPercent']:.2f} |\n"
text+='''
Selected GPU stage means (part of, not additional to, full-frame timings):

| Method | Rounds | Static selection ms | Moving selection ms | Moving guidance ms | Moving shifts ms | Moving gather ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
'''
for r in rows:
    text+=f"| {r['sampler']} | {r['rounds']} | {r['staticSelectionMs']:.3f} | {r['movingSelectionMs']:.3f} | {r['movingGuidanceMs']:.3f} | {r['movingPathShiftsMs']:.3f} | {r['movingGatherMs']:.3f} |\n"
text+='''
Both modes already perform weighted neighbor selection every frame, including
when static. Motion adds a guidance refresh; it does not newly trigger an expensive
ranked-pool rebuild. All ten moving-frame guidance refreshes were confirmed for
each case, and each static final frame had zero refreshes. Camera start/end
positions are recorded in timings.json.

All initial and post-motion raw HDR images are finite and nonblank. Moving images
were captured after the timed interval. Initial Envelope diagnostic captures had
zero bound violations; bound counters were disabled during moving timing, so that
does not constitute a measured moving-frame bound gate. All child processes
completed, and the runner verified deployed shaders against source before launch.
No mathematical test suite, reference PT generation or image-quality campaign was
rerun for this timing question.

`report.json` includes raw wall samples, all profiler events and separate initial
capture/timing statistics. `motion-summary.json` contains this table and stage
details. Each configuration directory contains settings, camera poses, profiler
records, static and moving HDR captures and completion logs. `provenance.json`
records shader and executable hashes; render.py and runner.py snapshot the scripts.
'''
(out/'README.md').write_text(text)
print(json.dumps(rows,indent=2))

from pathlib import Path
import json
import numpy as np
import OpenEXR

root = Path(__file__).resolve().parents[1] / 'build/lf-ssat-optimized'
run = root / '20260928T235931Z'
rows = json.loads((run / 'report.json').read_text())
checks = []
for sampler, previous in [('PrunedRace', root/'20260928T211402Z/Race-3round'),
                          ('Envelope', root/'20260928T220422Z/Envelope-3round')]:
    current = run / (sampler+'-3round')
    def read(directory):
        with OpenEXR.File(str(next(directory.glob('sample-00.*.exr')))) as image:
            return next(iter(image.channels().values())).pixels[..., :3].copy()
    a, b = read(previous), read(current)
    changed = int(np.count_nonzero(a != b))
    checks.append(dict(sampler=sampler, baseline=str(previous), changedComponents=changed,
        bitwiseEqual=bool(np.array_equal(a, b)), maxAbsDifference=float(np.max(np.abs(a-b)))))
    assert checks[-1]['bitwiseEqual'], checks[-1]
(run/'image-agreement.json').write_text(json.dumps(checks, indent=2)+'\n')
key='/onFrameRender/RenderGraphExe::execute()/PathTracer/LF reservoir pipeline/LF spatial angular reuse/LF weighted neighbor preselection/gpu_time'
text='''# Current PrunedRace and Envelope: three reuse rounds

Native 1440x2560 Cornell, D3D12, RTX PRO 6000 Blackwell Workstation Edition.
Static camera, repurposing OFF, temporal OFF, six neighbors per round, Gaussian
LF filter, Direct scheduling, Reconnection, three equal bounce limits and one
fresh path per physical subpixel. Three timed frames after six warmups; counters
disabled during timings. Envelope uses 35 slots with deletion (fixed proposal OFF).

| Current implementation | Full frame ms | Selection GPU ms |
| --- | ---: | ---: |
'''
for row in rows:
    text += f"| {row['sampler']} | {row['wallMs']:.3f} | {row['events'][key]:.3f} |\n"
text+='''
Envelope is 5.05 ms faster than PrunedRace in this run. The previous best
recorded PrunedRace three-round mean was 103.89 ms before the recent row/bound
optimization; the current run does not demonstrate a three-round improvement.
The lowest recorded means for each are therefore about 103.89 ms (PrunedRace,
older code) and 104.58 ms (Envelope, current code), not a same-build tie claim.
The previous 70-slot Envelope three-round mean was 180.87 ms.

The current PrunedRace capture is bitwise identical to the saved original Race
three-round capture. The current Envelope capture is bitwise identical to the
saved 70-slot Envelope three-round capture. Both HDR outputs are finite/nonblank.
Envelope had zero bound violations and 306 fallback targets across three rounds.
Deployed shaders matched source; both child processes completed. Only these two
native cases were run; no additional test suite or PT reference was generated.

`report.json` contains all wall samples, stage GPU timings and counters.
`image-agreement.json` records the saved-image comparisons. Per-mode directories
contain full configuration, captures and logs; `provenance.json` records hashes.
'''
(run/'README.md').write_text(text)
print(json.dumps(checks, indent=2))

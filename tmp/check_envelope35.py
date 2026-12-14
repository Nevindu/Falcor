from pathlib import Path
import sys, json
import numpy as np
import OpenEXR
root = Path(__file__).resolve().parents[1]
bench = root / 'build/lf-ssat-optimized'
directory = bench / sys.argv[1] / 'Envelope-1round'
baseline = bench / '20260928T220422Z/Envelope-1round'
def image(path):
    with OpenEXR.File(str(next(path.glob('sample-00.*.exr')))) as f:
        return next(iter(f.channels().values())).pixels[..., :3].copy()
a, b = image(directory), image(baseline)
result = dict(bitwiseEqual=bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))),
    changedComponents=int(np.count_nonzero(a != b)), maxAbsoluteDifference=float(np.max(np.abs(a-b))),
    baseline=str(baseline), current=str(directory))
assert result['bitwiseEqual'], result
(directory / '70-slot-image-agreement.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))

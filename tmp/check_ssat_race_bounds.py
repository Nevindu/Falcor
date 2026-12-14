from pathlib import Path
import sys, json
import numpy as np
import OpenEXR

root = Path(__file__).resolve().parents[1]
run = root / 'build/lf-ssat-optimized' / sys.argv[1]
baseline = root / 'build/lf-ssat-optimized/20260928T211402Z'
checks = []
for directory in run.glob('PrunedRace-*round'):
    rounds = int(directory.name.split('-')[1].replace('round', ''))
    original_settings = json.loads((baseline / directory.name / 'settings.json').read_text())
    settings = json.loads((directory / 'settings.json').read_text())
    assert original_settings == settings
    current_file = next(directory.glob('sample-00.*.exr'))
    baseline_file = next((baseline / f'Race-{rounds}round').glob('sample-00.*.exr'))
    with OpenEXR.File(str(current_file)) as f:
        current = next(iter(f.channels().values())).pixels[..., :3].copy()
    with OpenEXR.File(str(baseline_file)) as f:
        old = next(iter(f.channels().values())).pixels[..., :3].copy()
    changed = int(np.count_nonzero(current != old))
    assert np.isfinite(current).all() and np.any(current > 0)
    result = dict(rounds=rounds, changedRGBComponents=changed,
        bitwiseEqual=bool(np.array_equal(current.view(np.uint32), old.view(np.uint32))),
        maxAbsoluteDifference=float(np.max(np.abs(current - old))),
        settingsMatchBaseline=True, reference=str(baseline_file), current=str(current_file))
    checks.append(result)
    assert result['bitwiseEqual'], result
(run / 'baseline-image-agreement.json').write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2))

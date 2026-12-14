"""Offline checker for validate_single_view_support.py captures (no renderer)."""
import argparse
import json
from pathlib import Path
import numpy as np
import OpenEXR


def check(folder):
    done = json.loads((folder / 'completion.json').read_text())
    assert done['complete'] and not done['timingsMeasured'] and not done['referenceGenerated']
    rows = json.loads((folder / 'records.json').read_text())
    images = {}
    for row in rows:
        files = list(folder.glob(row['label'] + '.PathTracer.color.*.exr'))
        assert len(files) == 1, (row['label'], files)
        with OpenEXR.File(str(files[0])) as f:
            image = next(iter(f.channels().values())).pixels[..., :3].copy()
        assert image.shape == (done['dimensions'][1], done['dimensions'][0], 3)
        assert np.isfinite(image).all() and image.min() >= 0 and image.max() > 0
        images[row['label']] = image
    comparisons = []
    if not done['native']:
        for spp in (1, 16, 17, 32, 64, 128):
            a, b = images[f'pt{spp}-color'], images[f'pt{spp}-buffered']
            # Reverse summation order may differ by float32 rounding.
            np.testing.assert_allclose(a, b, rtol=3e-6, atol=3e-6)
            comparisons.append(dict(spp=spp, maxAbsoluteDifference=float(np.max(np.abs(a-b)))))
        for spp in (17, 128):
            np.testing.assert_array_equal(images[f'pt{spp}-color'], images[f'pt{spp}-repeat'])
        for label in ('default', 'ser'):
            a, b = images[f'{label}-pt32-color'], images[f'{label}-pt32-buffered']
            np.testing.assert_allclose(a, b, rtol=3e-6, atol=3e-6)
            comparisons.append(dict(scheduler=label, spp=32, maxAbsoluteDifference=float(np.max(np.abs(a-b)))))
        for label in images:
            if (label.startswith('live-') and label.endswith('unpaired6')) or label == 'restir32-after-rejected-option':
                np.testing.assert_array_equal(images['restir32-unpaired6'], images[label])
        for a, b in ((1, 16), (16, 17), (17, 32)):
            assert not np.array_equal(images[f'restir{a}-unpaired6'], images[f'restir{b}-unpaired6'])
        assert (folder / 'rejected-paired6.txt').is_file()
    result = dict(status='passed', native=done['native'], captures=len(rows),
                  serialVsBuffered=comparisons, benchmarkRun=False)
    (folder / 'validation.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(check(parser.parse_args().folder), indent=2))

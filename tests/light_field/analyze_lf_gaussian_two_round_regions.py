"""Read-only image diagnostics for the completed Gaussian matched-frame test."""
import json
from pathlib import Path
import numpy as np
from single_view_equal_time import read, write, rgb

R = Path(__file__).resolve().parents[2]
O = R / 'build/lf-gaussian-two-round-equal-time/20261014'


def main():
    manifest = read(O / 'manifest.json')
    assert manifest['status'] == 'complete'
    results = read(O / 'results.json')
    ref = np.load(manifest['reference'])
    point_manifest = read(Path(manifest['parent']) / 'manifest.json')
    point = np.load(point_manifest['reference'])
    masks = {
        'bright_reference_gt10': ref > 10,
        'remaining_reference_le10': ref <= 10,
        'filter_changes_reference_gt1': abs(ref - point) > 1,
        'filter_changes_reference_le1': abs(ref - point) <= 1,
    }
    out = dict(
        note='Masks apply independently to physical subpixel components, without luminance conversion. Bright-reference and Point-vs-Gaussian masks are descriptive; they do not isolate direct/indirect illumination or prove an error mechanism.',
        masks={k: dict(count=int(v.sum()), fraction=float(v.mean())) for k, v in masks.items()},
        methods={})
    for arm in results['results']:
        folder = O / 'quality' / arm
        sums = {k: 0. for k in masks}
        total = 0.
        rows = read(folder / 'samples.json')[:-1]
        for row in rows:
            image = rgb(folder / row['image']).astype('f8')
            e2 = (image - ref)**2
            total += float(e2.sum())
            for k, mask in masks.items():
                sums[k] += float(e2[mask].sum())
        out['methods'][arm] = {
            k: dict(RMSE=float(np.sqrt(sums[k] / (mask.sum() * len(rows)))),
                    fractionOfTotalSquaredError=sums[k]/total)
            for k, mask in masks.items()}
    write(O / 'regions.json', out)
    lines = ['', 'Saved-image regional diagnostics', '', out['note'], '',
             '| Mask | Components % | Method | Regional RMSE | Share of full squared error % |',
             '|---|---:|---|---:|---:|']
    for k, meta in out['masks'].items():
        for arm, data in out['methods'].items():
            d = data[k]
            lines.append(f"| {k} | {meta['fraction']*100:.3f} | {arm} | {d['RMSE']:.6f} | {d['fractionOfTotalSquaredError']*100:.2f} |")
    report = O / 'REPORT.md'
    original = report.read_text(encoding='utf-8').split('\nSaved-image regional diagnostics')[0]
    report.write_text(original.rstrip() + '\n' + '\n'.join(lines), encoding='utf-8')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()

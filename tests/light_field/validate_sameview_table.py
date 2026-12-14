"""CPU support/format validation. Does not launch Falcor or render images."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import lf_sameview_table as table


def renderer_bin(n, y):
    f = np.float32
    tilted = (np.asarray(y, dtype=np.float64) * 3 * float(f(.150359))).astype(f)
    total = (np.asarray(n, dtype=np.float64) + tilted.astype(np.float64)).astype(f)
    num = (total.astype(np.float64) - float(f(5.4876))).astype(f)
    raw = (num.astype(np.float64) / float(f(18.449))).astype(f)
    phase = (raw - np.floor(raw)).astype(f)
    return np.minimum((phase.astype(np.float64) * 66).astype(f).astype(np.int64), 65)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--supplied', type=Path)
    a = ap.parse_args()
    t = table.build_table(10 * table.PX_PER_TILE_X, 10 * table.PX_PER_TILE_Y)
    root = Path(__file__).resolve().parents[2]
    header = (root / 'Source/Modules/ReSTIRPathTracing/LFSameViewR10.slangh').read_text()
    entries = np.array([(int(x, 16), int(y)) for x, y in re.findall(r'uint2\(0x([0-9a-f]+)u, (\d+)u\)', header)], dtype=np.uint32)
    ranges = np.array([tuple(map(int, x)) for x in re.findall(r'uint4\((\d+), (\d+), (\d+), (\d+)\)', header)])
    expected = np.column_stack((t['packed'], t['tau'].astype(np.uint32)))
    assert np.array_equal(entries, expected) and np.array_equal(ranges, t['ranges'])
    if a.supplied:
        src = np.load(str(a.supplied) + '.npz')
        for key in ('dn', 'dy', 'tau', 'packed', 'ranges'):
            assert np.array_equal(src[key], t[key]), key
        binary = np.fromfile(str(a.supplied) + '.bin', dtype='<u4')
        assert np.array_equal(binary[:4], [0x5653464C, 1, 6, 844])
        assert np.array_equal(binary[4:32], ranges.ravel())
        assert np.array_equal(binary[32:], entries.ravel())
    stats = table.validate(t, 600, seed=731)
    assert stats['mismatched_targets'] == 0
    # Check each switch immediately below, at, and above its threshold, rather
    # than trusting only random residues. Independent modular condition is oracle.
    residues = np.unique(np.clip(np.r_[0, table.W_T-1, t['tau']-1, t['tau'], t['tau']+1], 0, table.W_T-1))
    off, na, offb, nb = t['ranges'][-1]
    dn, dy = t['dn'][off:offb+nb], t['dy'][off:offb+nb]
    zeta = (table.TPC * dn + table.B_T * dy) % table.L_T
    for r in residues:
        oracle = set(zip(dn[(zeta+r) % table.L_T < table.W_T], dy[(zeta+r) % table.L_T < table.W_T]))
        assert table.valid_set(t, -1, int(r)) == oracle
        union = set()
        for sector in range(6):
            sector_set = table.valid_set(t, sector, int(r))
            assert not union.intersection(sector_set)
            union.update(sector_set)
        assert union == oracle
    differences = 0
    examples = []
    for y0 in range(0, table.H, 64):
        n, y = np.meshgrid(np.arange(table.WS), np.arange(y0, min(y0+64, table.H)))
        exact, residue = table.residue(n, y)
        fp = renderer_bin(n, y)
        bad = exact != fp
        differences += int(bad.sum())
        if len(examples) < 16:
            for yy, xx in np.argwhere(bad)[:16-len(examples)]:
                examples.append(dict(n=int(n[yy,xx]), y=int(y[yy,xx]), exact=int(exact[yy,xx]), renderer=int(fp[yy,xx])))
    result = dict(tableRegeneration='identical', suppliedFormats='identical' if a.supplied else 'not requested',
                  exhaustiveTargets=stats, thresholdResiduesChecked=len(residues),
                  nativeSubpixels=table.WS*table.H, integerVsRendererBinDisagreements=differences,
                  disagreementExamples=examples,
                  note='GPU selected-address verification enforces the renderer bin; integer proposal support is not claimed identical to FP32 support.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

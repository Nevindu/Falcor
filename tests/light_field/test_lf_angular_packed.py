"""CPU checks for the packed A6 representation and indirect queue layout."""
import itertools
import random
import unittest


def encode(slots, active):
    words = [int(active) << 30, 0]
    ends = [0, 0]
    for i, target in enumerate(slots):
        code = 511
        if target is not None:
            dy, dx = target
            if dy < 0:
                ends[0] = i + 1
            if dy <= 0:
                ends[1] = i + 1
            if abs(dx) <= 255:
                code = dx + 255
            else:
                words[1] |= 1 << 30
        words[i // 3] |= code << (9 * (i % 3))
    return tuple(w | (e << 27) for w, e in zip(words, ends))


def peer(record, slots, delta, same_batch=True):
    if not same_batch:
        return 0
    row, dx = delta
    if abs(dx) > 255:
        return slots.index(delta) + 1 if delta in slots else 0
    a, b = [(w >> 27) & 7 for w in record]
    lo, hi = [(0, a), (a, b), (b, 6)][row + 1]
    for j in range(lo, hi):
        if ((record[j // 3] >> (9 * (j % 3))) & 511) == dx + 255:
            return j + 1
    return 0


class PackedAngular(unittest.TestCase):
    def test_all_row_splits_and_gate_masks(self):
        offsets = (-256, -255, -1, 1, 255, 256)
        for rows in itertools.combinations_with_replacement((-1, 0, 1), 6):
            before = list(zip(rows, offsets))
            for mask in range(64):
                slots = [d if mask >> i & 1 else None for i, d in enumerate(before)]
                for active in (False, True):
                    rec = encode(slots, active)
                    self.assertEqual(rec[0] >> 30, int(active))
                    self.assertEqual(rec[1] >> 30, int(any(d and abs(d[1]) > 255 for d in slots)))
                    tags = 0
                    for i, d in enumerate(before):
                        tags |= peer(rec, slots, d) << (3 * i)
                        self.assertEqual(peer(rec, slots, d, False), 0)
                        self.assertEqual(peer(rec, slots, (-1 if d[0] == 1 else 1, d[1])), 0)
                    for i, d in enumerate(slots):
                        self.assertEqual((tags >> (3 * i)) & 7, i + 1 if d else 0)

    def test_same_column_across_rows(self):
        slots = [(-1, 0), None, None, None, None, (1, 0)]
        rec = encode(slots, True)
        self.assertEqual([peer(rec, slots, (r, 0)) for r in (-1, 0, 1)], [1, 0, 6])

    def test_indirect_grid(self):
        rng = random.Random(173)
        for n in [1, 63, 64, 127, 128, 129, 65537, 51840, 174720]:
            for kind in ['empty', 'random', 'full']:
                tiles = [min(n - i, 128) * 6 for i in range(0, n, 128)]
                if kind == 'empty':
                    tiles = [0] * len(tiles)
                elif kind == 'random':
                    tiles = [rng.randint(0, t) for t in tiles]
                rng.shuffle(tiles)
                for forward in (0, 6 * n):
                    head = groups = 0
                    for count in tiles:
                        head += count
                        groups = max(groups, (forward + head + 63) // 64)
                    self.assertLessEqual(head, 6 * n)
                    self.assertEqual(groups, (forward + sum(tiles) + 63) // 64)
                    self.assertLessEqual(groups, 65535)


if __name__ == '__main__':
    unittest.main()

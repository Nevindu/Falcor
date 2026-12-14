"""Exact small-neighborhood oracle for LFReuse's stochastic reverse compensation."""
import itertools
import unittest
from collections import Counter
from fractions import Fraction


def draw_mask(valid, ranks):
    remaining = valid
    for rank in ranks:
        bits = remaining
        for _ in range(rank):
            bits &= bits - 1
        remaining ^= bits & -bits
    return valid ^ remaining


class ReverseMISTest(unittest.TestCase):
    def test_all_six_slot_geometry_masks(self):
        # Exhaust the rank choices rather than fitting a noisy Monte Carlo tolerance.
        for valid, budget in itertools.product(range(64), (1, 2)):
            slots = [i for i in range(6) if valid & (1 << i)]
            k = len(slots)
            m = min(k, budget)
            if k <= budget:
                outcomes = [valid]
            else:
                draws = itertools.product(*(range(k - i) for i in range(m)))
                outcomes = [draw_mask(valid, ranks) for ranks in draws]
            expected = {sum(1 << s for s in subset) for subset in itertools.combinations(slots, m)}
            self.assertEqual(set(outcomes), expected)
            self.assertEqual(len(set(Counter(outcomes).values())), 1)
            if k == 0:
                continue  # Copy through. No shifts or normalization.
            # Include zero reverse scores (failed mappings) and unequal finite scores.
            r = {s: Fraction(1, 1 + k * s) for s in slots}
            estimates = []
            for mask in outcomes:
                # Reproduce the rank-to-slot lookup of the compact reverse dispatch.
                selected = []
                for lane in range(budget):
                    bits = mask if lane == 0 else mask & (mask - 1)
                    if bits:
                        selected.append((bits & -bits).bit_length() - 1)
                self.assertEqual(len(set(selected)), m)
                estimates.append(1 + Fraction(k, m) * sum(r[s] for s in selected))
            self.assertEqual(sum(estimates) / len(estimates), 1 + sum(r.values()))


if __name__ == "__main__":
    unittest.main()

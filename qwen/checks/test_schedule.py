"""Standalone CPU tests. Run python checks/test_schedule.py from qwen."""
from itertools import accumulate, combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schedule import _align, _cuts, make_plan


class ScheduleTest(unittest.TestCase):
    def test_equal_rows_against_reference_dp(self):
        for h in range(1, 10):
            for t in range(1, 24):
                for g in range(1, min(65, h * t + 1)):
                    self.assertEqual(_cuts(t, h, g, "align"),
                                     _align(list(range(0, h * t + 1, t)), g))

    def test_balanced_optimum(self):
        for h in range(1, 7):
            for t in range(1, 9):
                for g in range(1, min(10, h * t + 1)):
                    q, r = divmod(h * t, g)

                    def score(cuts):
                        hits = sum(x % t == 0 for x in cuts[1:-1])
                        counts = [1] * h
                        for pos in cuts[1:-1]:
                            if pos % t:
                                counts[pos // t] += 1
                        return (hits, -max(counts), -sum(k * k for k in counts))

                    def candidate(longs):
                        return [0, *accumulate(q + (i in longs) for i in range(g))]

                    expected = max(score(candidate(p)) for p in combinations(range(g), r))
                    self.assertEqual(score(_cuts(t, h, g, "balanced")), expected)

    def test_whole_range(self):
        align_unbalanced = []
        for t in range(16, 1025):
            plans = [make_plan([64 * t], 8, 64, 72, m) for m in ("lean", "align", "balanced")]
            for plan in plans:
                h, a, b, slot = plan.tasks.T
                self.assertEqual(a[0], 0)
                self.assertEqual(b[-1], 8 * t * 64)
                self.assertTrue(np.all(a[1:] == b[:-1]))
                self.assertTrue(np.all(h == a // (t * 64)))
                self.assertTrue(np.all(h == (b - 1) // (t * 64)))
                self.assertTrue(np.all(slot == np.arange(len(slot))))
                loads = np.add.reduceat((b - a) // 64, plan.cta_offsets[:-1])
                self.assertEqual(len(loads), 72)
                self.assertLessEqual(max(loads) - min(loads), 1)
            if max(np.diff(plans[1].head_offsets)) > 9:
                align_unbalanced.append(t)
            self.assertEqual(len(plans[1].tasks), 72)
            self.assertEqual(len(plans[2].tasks), 72)
            self.assertEqual(np.diff(plans[2].head_offsets).tolist(), [9] * 8)
            self.assertEqual(loads[::9].tolist(), [t // 9] * 8)
        self.assertEqual(align_unbalanced, [16, 20, 21, 22, 23, 24, 30, 31, 32, 40])

    def test_padded_reuse(self):
        for t in [16, 17, 18, 23, 33, 41, 128, 513, 1024]:
            for g in (71, 72, 144):
                for m in ("lean", "align", "balanced", "fi", "fd"):
                    layouts = []
                    for n in [64 * t - 63, 64 * t - 1, 64 * t]:
                        p = make_plan([n], 8, 64, g, m, splits=9)
                        h, a, b, slot = p.tasks.T
                        self.assertTrue(np.all(a < b))
                        self.assertTrue(np.all((a - h * n) % 64 == 0))
                        self.assertTrue(np.all(h == (b - 1) // n))
                        perm = np.argsort(slot)
                        self.assertEqual(a[perm][0], 0)
                        self.assertEqual(b[perm][-1], 8 * n)
                        self.assertTrue(np.all(a[perm][1:] == b[perm][:-1]))
                        layouts.append((h.tolist(), (a - h * n).tolist(),
                                        np.minimum((b - h * n + 63) // 64, t).tolist(),
                                        slot.tolist(), p.cta_offsets.tolist(), p.head_offsets.tolist()))
                    self.assertEqual(layouts[0], layouts[1])
                    self.assertEqual(layouts[1], layouts[2])


if __name__ == "__main__":
    unittest.main()

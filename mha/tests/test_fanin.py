"""CPU invariants of the fan-in controls."""
import unittest

import numpy as np

from fanin import make_fanin_plan
from schedule import make_plan


class FanInTest(unittest.TestCase):
    def test_controls(self):
        args = ([3072], 8, 64, 216)
        for method, k in [("fan48", 24), ("fan41", 25), ("fan34", 26),
                          ("fan27", 27), ("fan27short", 27)]:
            p = make_fanin_plan(*args, method)
            h, a, b, s = p.tasks.T
            loads = (b - a) // 64
            self.assertEqual(np.diff(p.head_offsets).tolist(), [k] * 7 + [216 - 7 * k])
            self.assertEqual(s.tolist(), list(range(216)))
            self.assertEqual(p.cta_offsets.tolist(), list(range(217)))
            self.assertEqual(a[1:].tolist(), b[:-1].tolist())
            self.assertEqual((a[0], b[-1]), (0, 3072 * 8))
            self.assertEqual((a // 3072).tolist(), h.tolist())
            self.assertEqual(((b - 1) // 3072).tolist(), h.tolist())
            self.assertEqual(sorted(loads), [1] * 48 + [2] * 168)
            expected = [1] * 8 if method == "fan27short" else [2] * 7 + [1]
            self.assertEqual(loads[p.head_offsets[:-1]].tolist(), expected)
            self.assertEqual(p.stats()["cross_count"], 0)
            if method == "fan48":
                self.assertEqual(p.stats()["plan_hash"], make_plan(*args, "align").stats()["plan_hash"])

"""Run from mha with python -m unittest discover -s tests -p test_schedule.py."""
from itertools import accumulate, combinations, product
from random import Random
import unittest

import numpy as np

from schedule import _align, _equal, make_plan


def loads(plan):
    return [sum((int(end - start) + plan.tile - 1) // plan.tile
                for _, start, end, _ in plan.tasks[i:j])
            for i, j in zip(plan.cta_offsets, plan.cta_offsets[1:])]


class ScheduleTest(unittest.TestCase):
    def test_example(self):
        lean, align, host, both = [make_plan([320], 2, 64, 4, m)
                                   for m in ("lean", "align", "host", "both")]
        self.assertEqual(loads(lean), [3, 3, 2, 2])
        self.assertEqual(loads(align), [3, 2, 3, 2])
        self.assertEqual(loads(both), [2, 3, 2, 3])
        self.assertEqual(lean.stats()["plan_hash"], host.stats()["plan_hash"])
        self.assertEqual([p.stats()["cross_count"] for p in (lean, align, both)], [1, 0, 0])
        self.assertEqual([p.host_moves for p in (host, both)], [0, 2])
        # The lightest pure receiver is last, beyond a heavier intermediate CTA.
        self.assertEqual(loads(make_plan([8], 1, 1, 3, "host")), [2, 3, 3])
        # If all loads are identical, shifting work can increase maximum load.
        self.assertEqual(loads(make_plan([6], 1, 1, 3, "host")), [1, 3, 2])

    def test_dp_against_all_orders(self):
        for counts in product(range(1, 5), repeat=3):
            edges = [0, *accumulate(counts)]
            n = edges[-1]
            for g in range(1, min(10, n) + 1):
                q, r = divmod(n, g)
                initial = _equal(n, g)

                def score(cuts):
                    return (sum(p in edges for p in cuts[1:-1]),
                            -sum(abs(x - y) for x, y in zip(cuts, initial)))

                def candidate(long_ctas):
                    return [0, *accumulate(q + (i in long_ctas) for i in range(g))]

                best = max(score(candidate(order)) for order in combinations(range(g), r))
                self.assertEqual(score(_align(edges, g)), best)

    def test_lpt(self):
        # cap = 4 tokens. Queue 0 receives 4, queue 1 receives 3, queue 2 gets 2+1.
        p = make_plan([3, 4, 1, 2], 1, 1, 3, "fi")
        self.assertEqual(p.chunk_tokens, 4)
        self.assertEqual(p.tasks[:, 3].tolist(), [1, 0, 3, 2])
        self.assertEqual(p.cta_offsets.tolist(), [0, 1, 2, 4])
        # cap = 2 tiles when assigning 4 tiles over 3 CTAs.
        p = make_plan([256], 1, 64, 3, "fi")
        self.assertEqual(p.stats()["idle_count"], 1)

    def test_fd(self):
        p = make_plan([257, 64], 1, 64, 3, "fd", splits=4)
        self.assertEqual(p.blocks, 5)
        self.assertEqual(loads(p), [2, 1, 1, 1, 1])

    def assert_coverage(self, plan, lengths):
        tasks = plan.tasks
        for a in (tasks, plan.cta_offsets, plan.head_offsets):
            self.assertEqual(a.dtype, np.int32)
            self.assertTrue(a.flags.c_contiguous)
        for ptr in (plan.cta_offsets, plan.head_offsets):
            self.assertEqual(ptr[0], 0)
            self.assertEqual(ptr[-1], len(tasks))
            self.assertTrue(np.all(np.diff(ptr) >= 0))
        if plan.fused:
            self.assertTrue(np.all(np.diff(plan.cta_offsets) > 0))
            self.assertEqual(tasks[:, 3].tolist(), list(range(len(tasks))))
        ordered = tasks[np.argsort(tasks[:, 3])]
        self.assertEqual(ordered[:, 3].tolist(), list(range(len(tasks))))
        start = 0
        for h, n in enumerate(lengths):
            left, right = plan.head_offsets[h:h + 2]
            self.assertLess(left, right)
            rows = ordered[left:right]
            self.assertTrue(np.all(rows[:, 0] == h))
            self.assertEqual(rows[0, 1], start)
            self.assertEqual(rows[-1, 2], start + n)
            self.assertTrue(np.all(rows[:, 1] < rows[:, 2]))
            self.assertTrue(np.all((rows[:, 1] - start) % plan.tile == 0))
            self.assertTrue(np.all(rows[:-1, 2] == rows[1:, 1]))
            start += n
        self.assertEqual(sum(loads(plan)), sum((n + plan.tile - 1) // plan.tile for n in lengths))

    def test_ragged_randomized(self):
        rng = Random(7961)
        for _ in range(120):
            lengths = [rng.randrange(1, 3073) for _ in range(rng.randint(1, 5))]
            heads, g = rng.randint(1, 5), rng.randint(1, 85)
            plans = [make_plan(lengths, heads, 64, g, m, splits=8)
                     for m in ("lean", "align", "host", "both", "fd", "fi")]
            for plan in plans:
                self.assert_coverage(plan, lengths * heads)
            lean, align, host, both = plans[:4]
            self.assertLessEqual(len(align.tasks), len(lean.tasks))
            self.assertEqual(sorted(loads(lean)), sorted(loads(align)))
            for base, changed in ((lean, host), (align, both)):
                self.assertEqual(base.cta_offsets.tolist(), changed.cta_offsets.tolist())
                self.assertEqual(base.tasks[:, 0].tolist(), changed.tasks[:, 0].tolist())
                self.assertEqual(base.head_offsets.tolist(), changed.head_offsets.tolist())
                delta = [a - b for a, b in zip(loads(base), loads(changed))]
                self.assertEqual(delta.count(1), changed.host_moves)
                self.assertEqual(delta.count(-1), changed.host_moves)
                self.assertTrue(all(abs(d) <= 1 for d in delta))


if __name__ == "__main__":
    unittest.main()

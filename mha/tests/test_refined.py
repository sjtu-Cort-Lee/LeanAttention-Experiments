"""Run from mha with python -m unittest discover -s tests -p test_refined.py."""
from itertools import accumulate, combinations, product
import unittest

from refined import _refined, make_refined_plan
from schedule import _equal, make_plan


class RefinedTest(unittest.TestCase):
    def test_all_orders(self):
        for lengths in product(range(1, 5), repeat=3):
            edges = [0, *accumulate(lengths)]
            n = edges[-1]
            for g in range(1, min(10, n) + 1):
                q, r = divmod(n, g)
                initial = _equal(n, g)

                def score(cuts):
                    # Independent host detection using the original row spans.
                    hosts = sum(b - a > q and any(a <= x < b < y
                                                  for x, y in zip(edges, edges[1:]))
                                for a, b in zip(cuts, cuts[1:]))
                    return (sum(p in edges for p in cuts[1:-1]), -hosts,
                            -sum(abs(x - y) for x, y in zip(cuts, initial)))

                def candidate(long_ctas):
                    return [0, *accumulate(q + (i in long_ctas) for i in range(g))]

                best = max(score(candidate(order)) for order in combinations(range(g), r))
                self.assertEqual(score(_refined(edges, g)), best)

    def test_main_and_validation(self):
        for start, expected in [(4096, [325, 48]), (3072, [239, 8])]:
            totals = [0, 0]
            for h, i in product((8, 12, 16, 32), range(5)):
                n = start << i
                old = make_plan([n], h, 64, 216, "align").stats()
                new = make_refined_plan([n], h, 64, 216).stats()
                for key in ("cross_count", "host_count", "boundary_hits",
                            "max_tiles", "partial_count"):
                    self.assertEqual(old[key], new[key])
                self.assertLess(new["mean_host_tiles"], old["mean_host_tiles"])
                for j, plan in enumerate((old, new)):
                    q = h * n // 64 // 216
                    totals[j] += round((plan["mean_host_tiles"] - q) * plan["host_count"])
            self.assertEqual(totals, expected)

    def test_partial_tiles(self):
        lengths = [1, 64, 4103, 2, 707] * 3
        for g in (1, 4, 18, 216, 512):
            plan = make_refined_plan(lengths, 1, 64, g)
            aligned = make_plan(lengths, 1, 64, g, "align")
            self.assertEqual(plan.stats()["boundary_hits"], aligned.stats()["boundary_hits"])
            self.assertEqual(plan.stats()["max_tiles"], aligned.stats()["max_tiles"])
            t = 0
            for h, n in enumerate(lengths):
                lo, hi = plan.head_offsets[h:h + 2]
                end = t + n
                self.assertLess(lo, hi)
                for k in range(lo, hi):
                    row, a, b, slot = plan.tasks[k]
                    self.assertEqual((row, a, slot), (h, t, k))
                    self.assertLess(a, b)
                    t = b
                self.assertEqual(t, end)


if __name__ == "__main__":
    unittest.main()

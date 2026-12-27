"""Synthetic inputs only. No CUDA, user data, or permanent output."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from summarize import inspect_run, stats, summarize, write


def fixture(run):
    plans, timings, checks = [], [], []
    for method, base in (("lean", 10), ("align", 10), ("host", 5),
                         ("both", 5), ("fd1", 12), ("fd4", 20)):
        meta = dict(shape_id="H8_L4096", phase="main", method=method)
        plans.append(dict(**meta, heads=8, lengths="[4096]", plan_us=2,
                          plan_hash=str(base), cross_count=1, partial_count=8))
        for seed in (1, 2):
            checks.append(dict(**meta, seed=seed, max_abs=0, rmse=0, passed=True))
            for i, factor in enumerate((1, 1, 10)):
                latency = base * factor * seed
                if method == "host" and i == 2:
                    latency *= 2
                timings.append(dict(**meta, seed=seed, round=i, latency_us=latency))
    write(run / "timings.csv", timings)
    write(run / "plans.csv", plans)
    write(run / "correctness.csv", checks)
    (run / "winner.json").write_text(json.dumps({"H8_L4096": "fd4"}))
    return timings


class AnalysisTest(unittest.TestCase):
    def test_paired(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            fixture(root)
            _, paired, _ = summarize(root, "main", root / "out")
            table = {r["method"]: r for r in paired if r["reference"] == "lean"}
            self.assertEqual(set(table), {"align", "host", "both", "fd"})
            self.assertAlmostEqual(table["host"]["speedup"], 2)
            self.assertEqual(table["host"]["n_pairs"], 6)
            self.assertTrue(table["host"]["changed"])
            self.assertFalse(table["align"]["changed"])
            self.assertAlmostEqual(table["fd"]["speedup"], 0.5)
            reverse = next(r for r in paired if r["reference"] == "fd" and r["method"] == "lean")
            self.assertAlmostEqual(reverse["speedup"], 2)

    def test_seed_weight(self):
        x = stats({(s,i):v for s,vs in enumerate([[1,2,100],[7,8,9]]) for i,v in enumerate(vs)})
        self.assertAlmostEqual(x["speedup"],4)
        self.assertEqual(x["seed_min"],2)
        self.assertEqual(x["seed_max"],8)

    def test_reject_incorrect(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            path = root / "correctness.csv"
            path.write_text(path.read_text().replace("True","False",1))
            with self.assertRaisesRegex(ValueError,"Failed numerical check"):
                inspect_run(root, "main")

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = fixture(root)
            for bad in (rows[1:], rows + rows[:1], [dict(rows[0], latency_us="NaN")] + rows[1:]):
                write(root / "timings.csv", bad)
                with self.assertRaises(ValueError):
                    inspect_run(root, "main")


if __name__ == "__main__":
    unittest.main()

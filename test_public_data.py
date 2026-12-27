"""CPU tests for public data isolation and per-step class comparisons."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

from public_data import ROOT, prepare

sys.path.insert(0, str(ROOT / "qwen" / "analysis"))
from decode_stats import load_sequence, match
sys.path.pop(0)


class PublicDataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()

    def test_refuse_input_or_existing_output(self):
        with self.assertRaises(ValueError):
            prepare(self.data, self.data / "analysis")
        with self.assertRaises(ValueError):
            prepare(self.data, ROOT / "qwen" / "runs" / "new")
        out = self.root / "out"
        prepare(self.data, out)
        with self.assertRaises(FileExistsError):
            prepare(self.data, out)

    def sample(self, method, values, inputs, raw=False):
        info = dict(tag="main", method=method, corpus="zh", prompt=512,
                    steps=3, mode="replay", repeat=0)
        folder = self.data / method
        folder.mkdir(exist_ok=True)
        summary = folder / "summary.json"
        summary.write_text(json.dumps(dict(**info, success=True, peak_bytes=100,
                                        methods=["a", "b"], input_hash="same",
                                        predicted_hash=method, prompt_hash="same")))
        labels = ("token", "prediction") if raw else ("input_class", "prediction_class")
        with (folder / "tokens.csv").open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow([*info, "step", "kv_length", "ms", *labels])
            for i, (x, y) in enumerate(zip(inputs, values), 1):
                w.writerow([*info.values(), i, 512 + i, 0.5, x, y])
        return summary

    def test_equal_predictions_without_ids(self):
        left = load_sequence(self.sample("a", [17, 20, 86], [13, 14, 15], True))
        right = load_sequence(self.sample("b", [17, 22, 86], [13, 14, 15], True))
        expected = match(left[0], right[0], left[1:], right[1:])
        a = load_sequence(self.sample("a", [0, 0, 0], [0, 0, 0]), redacted=True)
        b = load_sequence(self.sample("b", [0, 1, 0], [0, 0, 0]), redacted=True)
        actual = match(a[0], b[0], a[1:], b[1:])
        self.assertEqual(actual, expected)
        self.assertEqual((actual["matches"], actual["first_difference"]), (2, 2))

    def test_reject_mismatched_replay_or_bad_classes(self):
        for values, inputs, raw in [([0, 0, 0], [0, 1, 0], False),
                                    ([2, 0, 0], [0, 0, 0], False),
                                    ([0, 0, 0], [0, 0, 0], True)]:
            with self.assertRaises(ValueError):
                load_sequence(self.sample("a", values, inputs, raw), redacted=True)


if __name__ == "__main__":
    unittest.main()

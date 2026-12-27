"""CPU-only tests for the serial replay guard and the optional thermal policy."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import revision_queue as queue
import revision_power as power
import thermal


class QueueTests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(thermal.recovery_target(85,79),74)
        self.assertEqual([thermal.recovery_target(t,78,True) for t in (78,82,83,84,85,86)],
                         [75,75,74,74,72,72])
        with self.assertRaises(ValueError):
            thermal.recovery_target(83,79,True)

    def test_suspend_not_wall_clock_jump(self):
        start = dict(tick_ms=1000, unbiased_100ns=10000000, wall=10)
        now = dict(tick_ms=6000, unbiased_100ns=60000000, wall=125)
        self.assertAlmostEqual(power.suspended_seconds(start,now),0.)
        now["tick_ms"] += 5000
        self.assertAlmostEqual(power.suspended_seconds(start,now),5.)

    def test_queue(self):
        rows = [task for task in queue.tasks() if task.stage=="first"]
        self.assertEqual(len(rows),18)
        self.assertEqual(len(set(p for t in rows for p in t.outputs)),216)
        for t in rows:
            self.assertEqual(t.command[-1],"0,1")
            self.assertEqual(len(t.outputs),12)

    def test_stop_and_quarantine(self):
        with TemporaryDirectory() as path:
            root=Path(path)
            with patch.object(queue,"RUNS",root), patch.object(power,"STOP",root/"STOP"):
                trial=queue.replay_task("first","zh",512,2048,0)
                for p in trial.outputs[:2]:
                    p.parent.mkdir(parents=True)
                    p.write_text("{}")
                power.STOP.write_text("manual pause")
                power.alert({},root/"power.json")
                self.assertEqual(power.STOP.read_text(),"manual pause")
                queue.quarantine(trial,"20260101","test")
                self.assertFalse(any(p.exists() for p in trial.outputs))
                self.assertEqual(len(list((root/"inference"/"excluded").rglob("summary.json"))),2)


if __name__=="__main__":
    unittest.main()

"""Recompute the structural diagnostics with python checks/schedule_cpu.py."""
import csv
from collections import Counter
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from schedule import make_plan


def records():
    for t in range(16, 1025):
        for method in ("lean", "align", "balanced"):
            plan = make_plan([t * 64], 8, 64, 72, method)
            fanins = np.diff(plan.head_offsets)
            _, a, b, _ = plan.tasks.T
            loads = np.add.reduceat((b - a) // 64, plan.cta_offsets[:-1])
            host_ids = np.searchsorted(plan.cta_offsets[1:], plan.head_offsets[:-1], side="right")
            assert np.all(fanins > 1)
            yield dict(tiles=t, first_length=max(1024, 64 * (t - 1) + 1),
                       last_length=64 * t, method=method,
                       max_fanin=max(fanins), cross_count=sum(np.diff(plan.cta_offsets) > 1),
                       long_hosts=sum(loads[host_ids] > t // 9),
                       **{f"row{h}": k for h, k in enumerate(fanins)})


if __name__ == "__main__":
    data = list(records())
    with (HERE / "schedule_p72.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    for method in ("lean", "align", "balanced"):
        print(method)
        for key in ("max_fanin", "cross_count", "long_hosts"):
            print(key, dict(sorted(Counter(int(r[key]) for r in data if r["method"] == method).items())))

"""Controlled measurement on eight equal 48-tile rows and 216 resident CTAs."""
from itertools import accumulate

import numpy as np

if __package__:
    from .schedule import Plan
else:
    from schedule import Plan


FIRST_SEVEN = {"fan48": 24, "fan41": 25, "fan34": 26, "fan27": 27, "fan27short": 27}


def make_fanin_plan(lengths, heads, tile, blocks, method):
    """Keep 168 two-tile and 48 one-tile CTAs. Each CTA touches just one row."""
    if (list(lengths), heads, tile, blocks) != ([3072], 8, 64, 216):
        raise ValueError("fanin requires H=8 L=3072 T=64 P=216 and batch size 1")
    k = FIRST_SEVEN[method]
    counts = [k] * 7 + [blocks - 7 * k]
    tasks = []
    for h, count in enumerate(counts):
        # x+y=count and 2*x+y=48. Assign a short CTA to the final row's
        # reduction. The final control also shortens the first seven hosts.
        long_count = 48 - count
        short_count = count - long_count
        short_host = int(h == 7 or method == "fan27short")
        loads = [1] * short_host + [2] * long_count + [1] * (short_count - short_host)
        start = h * 3072
        for length in loads:
            end = start + length * tile
            tasks.append((h, start, end, len(tasks)))
            start = end
    return Plan(np.asarray(tasks, dtype=np.int32), np.arange(blocks + 1, dtype=np.int32),
                np.asarray([0, *accumulate(counts)], dtype=np.int32), True, tile)

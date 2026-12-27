"""Shared utilities for the CPU-only analysis of Qwen measurements."""
import csv
import json
from pathlib import Path
from statistics import geometric_mean

import numpy as np


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write(path, rows):
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(first))
        w.writeheader()
        w.writerow(first)
        w.writerows(rows)


def groups(rows, keys):
    fields = keys.split()
    out = {}
    for row in rows:
        k = tuple(row[f] for f in fields)
        out.setdefault(k, []).append(row)
    for k, block in sorted(out.items()):
        yield dict(zip(fields,k)), block


def percentiles(values):
    return dict(zip(("p50","p95","p99"), np.percentile(values, [50,95,99])))


def ratios(values):
    nums = np.asarray(values, dtype=float)
    return dict(n=len(nums), wins=int(np.sum(nums>1)), speedup=geometric_mean(nums),
                low=min(nums), high=max(nums))

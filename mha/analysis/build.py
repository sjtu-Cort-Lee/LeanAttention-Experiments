"""Regenerate the numerical tables for completed runs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from summarize import summarize, write
from traces import analyze


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


def output(run_id):
    run = RUNS / run_id
    out = HERE / run_id
    with (run / "plans.csv").open(encoding="utf-8-sig", newline="") as stream:
        phases = set(r["phase"] for r in csv.DictReader(stream))
    if phases == {"diag"}:
        analyze(run, out)
        return
    results = {phase:summarize(run, phase, out / phase)
               for phase in sorted(phases)}
    for phase,(abs_rows,_,_) in results.items():
        cpu = []
        for m in sorted({r["method"] for r in abs_rows}):
            values = [float(r["plan_us"]) for r in abs_rows if r["method"] == m
                      and (run_id != "p216" or r["family"] == "single")]
            if values:
                cpu.append(dict(method=m, count=len(values), plan_us=median(values)))
        write(out / phase / "cpu.csv",cpu)
    if "tune" in phases:
        winner = json.loads((run/"winner.json").read_text(encoding="utf-8-sig"))
        if (run / "grid.json").exists():
            capacities = json.loads((run / "grid.json").read_text(encoding="utf-8-sig"))
            winner = {sid:f"lean{p}" for sid,p in capacities.items()}
            for row in results["main"][0]:
                if row["method"] in ("lean","align") and int(row["capacity"]) != int(capacities[row["shape_id"]]):
                    raise ValueError(f"Wrong grid size for {row['shape_id']}")
        tuned = results["tune"][0]
        for sid in {r["shape_id"] for r in tuned}:
            delays = {r["method"]:r["raw_median_us"] for r in tuned if r["shape_id"] == sid}
            if delays[winner[sid]] != min(delays.values()):
                raise ValueError(f"Winner was not fastest for {sid}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="Run IDs. Defaults to all completed batches")
    args = parser.parse_args()
    for run_id in args.runs or ["p216", *sorted(r.parent.name for prefix in ("warm_", "stable_", "grid", "fanin")
                                               for r in RUNS.glob(prefix+"*/complete.json"))]:
        output(run_id)

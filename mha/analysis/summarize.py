"""CPU only. Check and summarize one phase of a paired CUDA experiment."""
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm, median
import argparse
import csv
import json
import math
import re

import numpy as np


def load(path, phase, keys):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["phase"] != phase:
                continue
            key = tuple(row[k] for k in keys.split())
            if key in result:
                raise ValueError(f"Duplicate {path}, {key}")
            result[key] = row
    if not result:
        raise ValueError(f"No {phase} entries in {path}")
    return result


def write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def positive(x):
    x = float(x)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"Invalid latency {x}")
    return x


def by_seed(paired):
    parts = defaultdict(list)
    for (seed, _), x in paired.items():
        parts[seed].append(x)
    return {s: median(v) for s, v in parts.items()}


def stats(paired):
    mids = by_seed(paired)
    q1, q3 = np.percentile(list(paired.values()), [25, 75])
    return dict(n_seeds=len(mids), n_pairs=len(paired),
                speedup=gm(mids.values()), q25=q1, q75=q3,
                seed_min=min(mids.values()), seed_max=max(mids.values()),
                seeds_faster=sum(x > 1 for x in mids.values()))


def aggregate(rows):
    vals = [r["speedup"] for r in rows]
    return dict(shapes=len(vals), faster=sum(x > 1 for x in vals),
                all_seeds_faster=sum(r["seed_min"] > 1 for r in rows),
                gmean=gm(vals), low=min(vals), high=max(vals),
                inverse_gmean=1 / gm(vals), inverse_low=1 / max(vals),
                inverse_high=1 / min(vals))


def group_rows(rows):
    groups = defaultdict(list)
    for r in rows:
        for family in ("all", r["family"]):
            scopes = ["all"]
            if r["changed"] != "":
                scopes.append("changed" if r["changed"] else "same")
            if (r["changed"] and "d_max_tiles" in r and
                (r["method"] == "host" or
                 (r["reference"] == "align" and r["method"] == "both"))):
                scopes.append("raised_tail" if r["d_max_tiles"] > 0 else "same_tail")
            for scope in scopes:
                groups[r["reference"], r["method"], family, scope].append(r)
    return [dict(reference=a, method=b, family=c, scope=d, **aggregate(v))
            for (a, b, c, d), v in sorted(groups.items())]


def breakdown(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r["reference"], r["method"], r[key]].append(r)
    return [dict(reference=a, method=b, **{key:c}, **aggregate(v))
            for (a,b,c),v in sorted(groups.items())]


def inspect_run(run, phase):
    plans = load(run / "plans.csv", phase, "shape_id method")
    checks = load(run / "correctness.csv", phase, "shape_id method seed")
    timings = load(run / "timings.csv", phase, "shape_id method seed round")
    for k, row in checks.items():
        if row["passed"].lower() not in ("true", "1", "yes", "pass"):
            raise ValueError(f"Failed numerical check at {k}")
        if any(not math.isfinite(float(row[v])) for v in ("max_abs", "rmse")):
            raise ValueError(f"Non-finite error at {k}")
    data = defaultdict(lambda: defaultdict(dict))
    for (shape, m, s, i), row in timings.items():
        if (shape, m, s) not in checks or (shape, m) not in plans:
            raise ValueError(f"Missing check or plan at {(shape, m, s)}")
        data[shape][m][s, i] = positive(row["latency_us"])
    if set(checks) != {k[:3] for k in timings} or set(plans) != {k[:2] for k in timings}:
        raise ValueError("Unexpected untimed checks or plans. Is the run complete?")
    for shape, methods in data.items():
        first = next(iter(methods.values()))
        if any(d.keys() != first.keys() for d in methods.values()):
            raise ValueError(f"Unpaired methods for {shape}")
        counts = [sum(key[0] == s for key in first) for s in by_seed(first)]
        if len(set(counts)) > 1:
            raise ValueError(f"Unequal round counts for {shape}")
    manifest_path = run / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        seeds = [manifest["tune_seed"]] if phase == "tune" else manifest["seeds"]
        expected = {(str(s), str(i)) for s in seeds for i in range(int(manifest["args"]["rounds"]))}
        for shape, methods in data.items():
            if next(iter(methods.values())).keys() != expected:
                raise ValueError(f"Expected different rounds or seeds for {shape}")
        if phase != "tune" and len(data) != len(manifest["cases"]):
            raise ValueError(f"Incomplete run: {len(data)} shapes, expected {len(manifest['cases'])}")
        if not (run / "complete.json").exists():
            raise ValueError("Run not marked complete")
    return data, plans, checks, timings


def summarize(run, phase, out):
    data, plans, checks, timings = inspect_run(run, phase)
    winner_path = run / "winner.json"
    winners = json.loads(winner_path.read_text(encoding="utf-8-sig")) if (
        winner_path.exists() and phase != "tune") else {}
    comparisons, latencies, per_seed = [], [], []
    for shape, methods in sorted(data.items()):
        first = plans[shape, next(iter(methods))]
        lengths = json.loads(first["lengths"])
        meta = dict(shape_id=shape, heads=int(first["heads"]), lengths=first["lengths"],
                    family="single" if len(lengths) == 1 else "batch")
        aliases = {m: m for m in methods}
        if shape in winners:
            aliases["fd"] = winners[shape]
        for method, actual in aliases.items():
            plan = plans[shape, actual]
            if first["heads"] != plan["heads"] or json.loads(plan["lengths"]) != lengths:
                raise ValueError(f"Inconsistent dimensions at {shape}, {actual}")
            times = methods[actual]
            medians = by_seed(times)
            rows = [checks[shape, actual, s] for s in medians]
            latencies.append(dict(**meta, method=method, actual=actual,
                us=gm(medians.values()), raw_median_us=median(times.values()),
                min_seed_us=min(medians.values()), max_seed_us=max(medians.values()),
                max_abs=max(float(c["max_abs"]) for c in rows),
                rmse_max=max(float(c["rmse"]) for c in rows),
                **{k:v for k,v in plan.items() if k not in (*meta, "phase", "method")}))
            for ref in ("lean", "align", "host", "lean_sep", "fd", "fan48", "fan27"):
                if ref == method or ref not in aliases:
                    continue
                if ref == "fan27" and method != "fan27short":
                    continue
                if ref == "fd" and method not in ("lean", "align"):
                    continue
                if ref in ("align", "host") and method != "both" and not (ref == "align" and method == "refined"):
                    continue
                if ref == "lean_sep" and method not in ("fi", "fd"):
                    continue
                if method != "fd" and shape in winners and re.fullmatch("fd[0-9]+", method):
                    continue
                ref_times = methods[aliases[ref]]
                ratios = {k: ref_times[k] / t for k, t in times.items()}
                base = plans[shape, aliases[ref]]
                changed = ""
                if ref != "fd" and method in ("host", "align", "both", "refined"):
                    changed = plan["plan_hash"] != base["plan_hash"]
                features = ("cross_count", "partial_count", "max_tiles",
                            "mean_host_tiles", "max_host_tiles", "max_fanin",
                            "host_count", "boundary_hits")
                delta = {"d_"+k:float(plan[k]) - float(base[k]) for k in features
                         if k in plan and k in base}
                identity = dict(**meta, reference=ref, method=method, actual=actual, changed=changed)
                comparisons.append(dict(**identity, **stats(ratios), **delta))
                for s, x in by_seed(ratios).items():
                    per_seed.append(dict(**identity, seed=s, speedup=x,
                        reference_us=by_seed(ref_times)[s], method_us=medians[s]))
    summary = group_rows(comparisons)
    audit = dict(run=run.name, phase=phase, shapes=len(data), plans=len(plans),
                 checks=len(checks), timings=len(timings),
                 max_abs=max(float(c["max_abs"]) for c in checks.values()),
                 rmse_max=max(float(c["rmse"]) for c in checks.values()))
    for k in ("temp_c", "clock_mhz", "power_w", "repeats"):
        values = [float(row[k]) for row in timings.values()
                  if row.get(k, "").strip().lower() not in ("", "none", "na", "nan")]
        if values:
            audit[k] = [min(values), median(values), max(values)]
    out.mkdir(exist_ok=True, parents=True)
    write(out / "absolute.csv", latencies)
    write(out / "paired.csv", comparisons)
    write(out / "per_seed.csv", per_seed)
    write(out / "aggregate.csv", summary)
    write(out / "lengths.csv", breakdown(comparisons, "lengths"))
    write(out / "seeds.csv", breakdown([dict(r,seed_min=r["speedup"]) for r in per_seed], "seed"))
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(audit)
    for r in summary:
        if r["family"] == "all":
            print("{reference}/{method} ({scope}) {gmean:.4f} "
                  "[{low:.4f}, {high:.4f}] {faster}/{shapes}".format(**r))
    return latencies, comparisons, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--phase", default="main")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summarize(args.run, args.phase, args.out or Path(__file__).parent / args.run.name / args.phase)

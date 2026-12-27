"""Summarize clock64() durations within each CTA. Do not compare timestamps across SMs."""
import argparse
import json
from pathlib import Path
import sys
from statistics import median
import numpy as np

from summarize import load, write
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schedule import make_plan


def roles(plan):
    hosts = []
    for l, r in zip(plan.cta_offsets, plan.cta_offsets[1:]):
        hosts.append(any(slot == plan.head_offsets[h] and plan.head_offsets[h+1] > slot+1
                         for h, _, _, slot in plan.tasks[l:r]))
    return np.array(hosts)


def durations(trace, host):
    start, end, wait, merge = trace.T
    elapsed = end - start
    if (elapsed <= 0).any() or (wait < 0).any() or (merge < 0).any() or (elapsed < wait + merge).any():
        raise ValueError("Invalid clock64 durations")
    if np.any(wait[~host]):
        raise ValueError("Unexpected non-host wait")
    return dict(host_wait=np.mean(wait[host]), host_merge=np.mean(merge[host]),
                host_other=np.mean((elapsed - wait - merge)[host]),
                host_wait_fraction=np.sum(wait[host])/np.sum(elapsed[host]),
                host_elapsed=np.mean(elapsed[host]), host_max=np.max(elapsed[host]),
                nonhost_elapsed=np.mean(elapsed[~host]), nonhost_max=np.max(elapsed[~host]),
                max_elapsed=np.max(elapsed))


def analyze(run, out):
    if not (run / "complete.json").exists():
        raise ValueError("Run incomplete")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8-sig"))
    plans = load(run / "plans.csv", "diag", "shape_id method")
    checks = load(run / "correctness.csv", "diag", "shape_id method seed")
    detail, summary, heads = [], [], []
    for (sid, m), row in plans.items():
        p = int(row["capacity"])
        args = (json.loads(row["lengths"]), int(row["heads"]), 64, p)
        if m == "refined":
            from refined import make_refined_plan
            plan = make_refined_plan(*args)
        else:
            plan = make_plan(*args, m)
        if plan.stats()["plan_hash"] != row["plan_hash"]:
            raise ValueError("Plan mismatch")
        archive = run / f"{sid}_{m}.npz"
        if archive.exists():
            with np.load(archive, allow_pickle=False) as z:
                for key in ("tasks","head_offsets","cta_offsets"):
                    if not np.array_equal(z[key],getattr(plan,key)):
                        raise ValueError("Plan archive mismatch")
        host = roles(plan)
        if host.sum() != int(row["host_count"]) or not 0 < host.sum() < len(host):
            raise ValueError("Host partition invalid")
        meta = dict(shape_id=sid, method=m, p=p, n_host=host.sum())
        vals, samples = [], []
        for s in manifest["seeds"]:
            if checks[sid, m, str(s)]["passed"] != "True":
                raise ValueError("Incorrect results")
            for i in range(int(manifest["args"]["rounds"])):
                trace = np.load(run / f"{sid}_{m}_{s}_{i}.npy", allow_pickle=False)
                if trace.shape != (len(host), 4):
                    raise ValueError(f"Bad trace array {trace.shape}")
                v = durations(trace, host)
                samples.append(trace)
                detail.append(dict(**meta, seed=s, round=i, **v))
                vals.append(v)
        summary.append(dict(**meta, rounds=len(vals),
                            **{k:median(r[k] for r in vals) for k in vals[0]}))
        traces = np.stack(samples, axis=0)
        for h, (lo, hi) in enumerate(zip(plan.head_offsets,plan.head_offsets[1:])):
            first = int(np.searchsorted(plan.cta_offsets,lo,side="right")-1)
            if plan.tasks[lo,0] != h or plan.tasks[lo,3] != lo:
                raise ValueError("Expected a continuous, ordered plan")
            start,end,wait,merge = traces[:,first,:].T
            heads.append(dict(**meta,head=h,block=first,segments=hi-lo,
                              first_segment_tiles=(int(plan.tasks[lo,2]-plan.tasks[lo,1])+63)//64,
                              elapsed=median(end-start),wait=median(wait),merge=median(merge),
                              other=median(end-start-wait-merge)))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "cycles.csv", summary)
    write(out / "trace_rounds.csv", detail)
    write(out / "heads.csv", heads)
    print(len(plans), "plans,",len(checks),"checks,",len(detail),"traces")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    analyze(args.run, Path(__file__).parent / args.run.name)

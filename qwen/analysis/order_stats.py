"""Check the effect of Q-head order at fixed workload assignments."""
from collections import defaultdict
from statistics import median

from tables import groups, read, read_json, write
import numpy as np


PATTERNS=("AAAABBBB","AABBBBAA","AABBAABB","AABBBAAB")
STARTS=(513,720,990)


def summarize(run,out):
    if not (run/"complete.json").exists():
        raise ValueError("Incomplete order control")
    cfg=read_json(run/"meta.json")
    plans=defaultdict(set)
    measurements=defaultdict(dict)
    for path in sorted((run/"chunks").glob("*.csv")):
        for r in read(path):
            t=int(r["length"])//64
            if t*64!=int(r["length"]) or r["passed"].lower() not in ("1","true"):
                raise ValueError(f"Unverified record in {path}")
            if (int(r["nblocks"])!=72 or int(r["repeat"])!=4 or
                list(map(int,r["pi"]))!=cfg["patterns"][r["pattern"]]):
                raise ValueError(f"Changed control in {path}")
            plans[t,r["method"]].add(r["plan_hash"])
            key=r["pattern"],r["method"],int(r["seed"]),t
            i=int(r["round"])
            if i in measurements[key] or not np.isfinite(float(r["us"])) or float(r["us"])<=0:
                raise ValueError(f"Invalid record {key}, {i}")
            measurements[key][i]=float(r["us"])
    if len(measurements)!=480 or len(plans)!=60 or any(len(v)!=1 for v in plans.values()):
        raise ValueError("Mismatched plans or incomplete control")
    detail=[]
    cycles=[]
    for pattern in PATTERNS:
        for method in ("lean","align"):
            for seed in (7961,7962):
                for start in STARTS:
                    group=[]
                    for t in range(start,start+10):
                        x=measurements[pattern,method,seed,t]
                        if len(x)!=15:
                            raise ValueError(f"Missing rounds at {pattern}, {method}, {seed}, {t}")
                        group.append(median(x.values()))
                    fit=np.linspace(group[0],group[-1],10)
                    delta=100*(np.array(group)/fit-1)
                    meta=dict(pattern=pattern,method=method,seed=seed,start=start)
                    cycles.append(dict(**meta,mid_pct=np.mean(delta[4:6]),peak=int(np.argmax(delta)),
                                       peak_pct=max(delta)))
                    for s in range(10):
                        detail.append(dict(**meta,s=s,length=64*(start+s),us=group[s],
                                           baseline=fit[s],delta_pct=delta[s]))
    summary=[]
    for k,v in groups(cycles,"pattern method"):
        y=[r["mid_pct"] for r in v]
        summary.append(dict(**k,n=len(v),median=median(y),low=min(y),high=max(y),
                            peaks_45=sum(r["peak"] in (4,5) for r in v)))
    write(out/"measurements.csv",detail)
    write(out/"cycles.csv",cycles)
    write(out/"summary.csv",summary)
    write(out/"medians.csv",[dict(**k,delta_pct=median(r["delta_pct"] for r in v))
                              for k,v in groups(detail,"method pattern s")])

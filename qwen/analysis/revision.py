"""CPU-only, paired numerical analysis of the Qwen follow-up experiments."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product, permutations
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean as gm, median, mean
import sys

import numpy as np

from tables import HERE, RUNS, read, read_json, write, groups

sys.path.insert(0, str(HERE.parent))
from variants import PAIRS, METHODS, FUSED, checked_plans


def require(ok, message):
    if not ok:
        raise ValueError(message)


def latency(value):
    x = float(value)
    require(isfinite(x) and x > 0, f"Invalid duration {value}")
    return x


def distribution(v, prefix):
    return {prefix + label: x for label, x in zip(
        ("min", "q25", "median", "q75", "max"), np.percentile(v, [0, 25, 50, 75, 100]))}


def describe(rows, unit):
    ratios = [r["speedup"] for r in rows]
    diff = [r["saving_" + unit] for r in rows]
    return dict(n=len(rows), wins=sum(x > 1 for x in ratios), ties=sum(x == 1 for x in ratios),
                speedup=gm(ratios), **distribution(ratios, "speedup_"),
                **distribution(diff, "saving_" + unit + "_"))


def summarize(rows, dimensions, unit):
    return [dict(**key, **describe(block, unit))
            for key, block in groups(rows, "reference method " + dimensions)]


def bridge(rows, dimensions, exact=False):
    """Use the same units and weights for the three ratios; retain the residual."""
    out = []
    b, s, f = "balanced", "balanced_sep", "fi"
    for key, block in groups(rows, dimensions):
        parts = []
        for ref, method in ((b, f), (b, s), (s, f)):
            parts.append([r["speedup"] for r in block if r["reference"] == ref and r["method"] == method])
        require(len({len(v) for v in parts}) == 1 and parts[0], "Missing bridge comparison")
        direct, merge, schedule = map(gm, parts)
        if exact:
            require(isclose(direct, merge*schedule, rel_tol=1e-11), f"Broken ratio identity at {key}")
        out.append(dict(**key, n=len(parts[0]), B_over_F=direct, B_over_S=merge,
                        S_over_F=schedule, product=merge*schedule,
                        relative_gap_pct=100*(merge*schedule/direct-1)))
    return out


@lru_cache(maxsize=None)
def plan_stats(length):
    return {m:p.stats() for m,p in checked_plans(length).items()}


def check_chunk(path, session, corpus, length, layer, rounds):
    """Each graph has one set of checks and exactly one observation in each round."""
    expected = plan_stats(length)
    timings = {m:{} for m in METHODS}
    info, telemetry = {}, {}
    for r in read(path):
        m, i, j = r["method"], int(r["round"]), int(r["order"])
        require(m in expected and i in range(rounds) and i not in timings[m] and
                (int(r["session"]), r["corpus"], int(r["length"]), int(r["layer"])) ==
                (session, corpus, length, layer), f"Incorrect key in {path}")
        require(r["available"] == r["passed"] == "1" and int(r["repeat"]) == 4 and
                r["mode"] == ("fused" if m in FUSED else "split") and
                int(r["fused"]) == int(m in FUSED), f"Invalid execution at {path}, {m}")
        for field in ("plan_hash", "nblocks", "cross_count", "partial_count", "max_fanin",
                      "max_tiles", "idle_count"):
            require(str(expected[m][field]) == r[field], f"Unexpected {field} in {path}, {m}")
        metrics = {k:r[k] for k in ("capture_order", "output_hash", "max_abs", "rel_l2", "cosine",
                                    "pair_max_abs", "pair_rel_l2")}
        require(info.setdefault(m, metrics) == metrics, f"Inconsistent checks in {path}, {m}")
        state = (int(r["clock_mhz"]), int(r["temp_c"]), float(r["power_w"]))
        require(telemetry.setdefault(i,state)==state and state[0]>0,
                f"Inconsistent round telemetry in {path}")
        require(all(isfinite(float(r[k])) for k in ("max_abs","rel_l2","cosine")) and
                0 <= float(r["rel_l2"]) <= .03 and float(r["cosine"]) >= .999,
                f"Failed numerical check in {path}, {m}")
        timings[m][i] = latency(r["us"]),j
    require(all(len(t)==rounds for t in timings.values()), f"Incomplete chunk {path}")
    require(sorted(int(v["capture_order"]) for v in info.values()) == list(range(len(METHODS))),
            f"Bad capture order {path}")
    for i in range(rounds):
        require(sorted(t[i][1] for t in timings.values()) == list(range(len(METHODS))),
                f"Bad execution order at {path}, round {i}")
    for a,b in PAIRS:
        gaps = [timings[a][i][1] - timings[b][i][1] for i in range(rounds)]
        require(all(abs(d)==1 for d in gaps) and abs(sum(gaps)) <= 1, f"Unbalanced order at {path}")
        for field in ("pair_max_abs", "pair_rel_l2"):
            val = float(info[a][field])
            require(isfinite(val) and val >= 0 and info[a][field]==info[b][field] and
                    (field!="pair_rel_l2" or val<=.03), f"Pair check failed at {path}")
    return timings,info,telemetry


def clock_masks(values):
    """One NVML snapshot follows each round. Select whole rounds for all methods."""
    return {
        "ge2400":[i for i,v in values.items() if v[0]>=2400],
        "lt2400":[i for i,v in values.items() if v[0]<2400],
        "eq2685":[i for i,v in values.items() if v[0]==2685],
        "eq2670":[i for i,v in values.items() if v[0]==2670],
        "all_rounds_eq2685":list(values) if all(v[0]==2685 for v in values.values()) else []}


def sensitivity(out,telemetry,subsets,pooled,sessions):
    write(out/"clock_rounds.csv",telemetry)
    counts=Counter((r["session"],r["clock_mhz"]) for r in telemetry)
    write(out/"clock_histogram.csv",[dict(session=s,clock_mhz=c,rounds=count)
                                    for (s,c),count in sorted(counts.items())])
    session_rows=[]
    for key,b in groups(telemetry,"session"):
        clocks=[r["clock_mhz"] for r in b]
        session_rows.append(dict(**key,rounds=len(b),lt2400=sum(v<2400 for v in clocks),
                                 eq2685=clocks.count(2685),eq2670=clocks.count(2670),
                                 **distribution(clocks,"clock_")))
    write(out/"clock_sessions.csv",session_rows)
    result=[]
    for meta,block in groups(subsets,"reference method subset"):
        for complete in (False,True):
            selected=[r for r in block if not complete or r["sessions"]==sessions]
            if not selected:
                continue
            result.append(dict(**meta,coverage="every_session" if complete else "any_session",
                               n=len(selected),session_inputs=sum(r["sessions"] for r in selected),
                               rounds=sum(r["rounds"] for r in selected),
                               wins=sum(r["speedup"]>1 for r in selected),
                               speedup=gm(r["speedup"] for r in selected),
                               matched_full=gm(r["full"] for r in selected)))
    write(out/"clock_sensitivity.csv",result)
    write(out/"clock_by_session.csv",pooled)


def ablation(run, out):
    meta = read_json(run/"meta.json")
    complete = read_json(run/"complete.json")
    rounds, sessions = meta["rounds"], meta["sessions"]
    require(tuple(meta["methods"]) == METHODS and tuple(map(tuple, meta["pairs"])) == PAIRS and
            meta["blocks"] == 72 and meta["repeat"] == 4, "Mismatched ablation protocol")
    cases = list(product(meta["corpora"],meta["lengths"],meta["layers"]))
    expected = len(cases)*sessions
    require(expected == complete["chunks"] == meta["expected_chunks"] ==
            len(list((run/"chunks").glob("*.csv"))) and complete["rows"]==expected*rounds*len(METHODS),
            "Ablation grid incomplete")
    if run.name == "ablation":
        require(rounds==15 and sessions==3 and set(cases)==set(product(("zh","en","code"),
                [1024*2**i for i in range(7)],range(3,24,4))), "Expected three full 126-input sessions")
    latency_rows, paired, checks, telemetry, subsets = [], [], [], [], []
    session_subsets=defaultdict(list)
    by_round=defaultdict(list)
    for corpus, n, h in cases:
        local=defaultdict(list)
        full=defaultdict(list)
        for session in range(sessions):
            path=run/"chunks"/f"{session}_{corpus}_{n}_{h}.csv"
            ts,info,states=check_chunk(path,session,corpus,n,h,rounds)
            identity=dict(corpus=corpus,length=n,layer=h,session=session)
            masks=clock_masks(states)
            for i,(clock,temp,power) in states.items():
                telemetry.append(dict(**identity,round=i,clock_mhz=clock,temp_c=temp,power_w=power))
            for m in METHODS:
                entry=info[m]
                latency_rows.append(dict(**identity,method=m,us=median(v[0] for v in ts[m].values()),
                                         **entry, **plan_stats(n)[m]))
            for a,b in permutations(METHODS,2):
                ratios,delta,first,second=[],[],[],[]
                for i in range(rounds):
                    x,ox=ts[a][i]
                    y,oy=ts[b][i]
                    ratios.append(x/y)
                    delta.append(x-y)
                    (first if oy<ox else second).append(x/y)
                paired.append(dict(**identity,reference=a,method=b,speedup=median(ratios),
                                   saving_us=median(delta),first_n=len(first),
                                   method_first=median(first) if first else "",
                                   reference_first=median(second) if second else ""))
                full[a,b].append(median(ratios))
                if (a,b) in PAIRS:
                    for i,v in enumerate(ratios):
                        by_round[a,b,i].append(v)
                for label,slots in masks.items():
                    if slots:
                        value=median(ratios[i] for i in slots)
                        local[a,b,label].append((value,len(slots)))
                        session_subsets[session,a,b,label].append((value,len(slots)))
            for a,b in PAIRS:
                checks.append(dict(**identity,fused=a,separate=b,
                                   identical=int(info[a]["output_hash"]==info[b]["output_hash"]),
                                   max_abs=float(info[a]["pair_max_abs"]),rel_l2=float(info[a]["pair_rel_l2"])))
        for (a,b,label),values in local.items():
            subsets.append(dict(reference=a,method=b,subset=label,sessions=len(values),
                                rounds=sum(nr for _,nr in values),speedup=gm(x for x,_ in values),
                                full=gm(full[a,b])))
    pooled=[dict(session=s,reference=a,method=b,subset=label,n=len(values),
                 rounds=sum(nr for _,nr in values),speedup=gm(x for x,_ in values))
            for (s,a,b,label),values in sorted(session_subsets.items())]
    sensitivity(out,telemetry,subsets,pooled,sessions)
    per_input=[]
    for k,block in groups(paired,"corpus length layer reference method"):
        x=[r["speedup"] for r in block]
        per_input.append(dict(**k,speedup=gm(x),saving_us=mean(r["saving_us"] for r in block),
                              wins=sum(v>1 for v in x),low=min(x),high=max(x)))
    absolute=[]
    for k,b in groups(latency_rows,"length method"):
        absolute.append(dict(**k,n=len(b)//sessions,us=gm(r["us"] for r in b),
                             max_abs=max(float(r["max_abs"]) for r in b),
                             rel_l2=max(float(r["rel_l2"]) for r in b),
                             cosine=min(float(r["cosine"]) for r in b)))
    order=[]
    for k,b in groups(paired,"reference method"):
        if (k["reference"],k["method"]) not in PAIRS:
            continue
        order.append(dict(**k,n=len(b),method_first=gm(r["method_first"] for r in b),
                          reference_first=gm(r["reference_first"] for r in b)))
    write(out/"absolute.csv",absolute)
    write(out/"samples.csv",latency_rows)
    write(out/"checks.csv",checks)
    write(out/"session_ratios.csv",paired)
    write(out/"inputs.csv",per_input)
    write(out/"order.csv",order)
    write(out/"sessions.csv",summarize(paired,"session","us"))
    write(out/"rounds.csv",[dict(reference=a,method=b,round=i,n=len(v),wins=sum(x>1 for x in v),
                                 ties=sum(x==1 for x in v),speedup=gm(v))
                            for (a,b,i),v in sorted(by_round.items())])
    controls=[r for r in per_input if (r["reference"],r["method"]) in
              (("fd9_fused","align"),("fd9","align_sep")) and
              plan_stats(r["length"])[r["reference"]]["plan_hash"]==
              plan_stats(r["length"])[r["method"]]["plan_hash"]]
    write(out/"same_plan.csv",summarize(controls,"","us"))
    write(out/"all.csv",summarize(per_input,"","us"))
    write(out/"lengths.csv",summarize(per_input,"length","us"))
    write(out/"corpora.csv",summarize(per_input,"corpus","us"))
    write(out/"without_1k.csv",summarize([r for r in per_input if r["length"]!=1024],"","us"))
    write(out/"bridge.csv",bridge(per_input,""))
    write(out/"bridge_lengths.csv",bridge(per_input,"length"))
    print(f"{len(cases)} inputs, {sessions} sessions, {complete['rows']} observations, "
          f"{sum(r['identical'] for r in checks)}/{len(checks)} identical BF16 pairs")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=("ablation","ablation_smoke","corrected","original"))
    p.add_argument("--runs",type=Path,default=RUNS)
    p.add_argument("--out",type=Path)
    p.add_argument("--redacted",action="store_true",help="Corrected replay with per-step equivalence classes")
    args=p.parse_args()
    dest=args.out or HERE/args.name
    if args.name.startswith("ablation"):
        ablation(args.runs/args.name,dest)
    elif args.name=="corrected":
        from revision_replay import replay
        replay(args.runs/"inference"/args.name,dest,redacted=args.redacted)
    else:
        from revision_original import original
        original(args.runs,dest)

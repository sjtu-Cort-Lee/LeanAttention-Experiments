"""Pair by input and round. Analyze attention measurements without loading CUDA."""
import argparse
from collections import defaultdict
from math import isfinite, log
from pathlib import Path
from statistics import median, geometric_mean

import numpy as np

from tables import HERE, groups, ratios, read, read_json, write


PLAN = ("nblocks","cross_count","partial_count","max_tiles","max_fanin")
IDENTITY = "corpus layer length"


def measurements(path, methods, rounds):
    grouped = defaultdict(lambda:defaultdict(dict))
    for r in read(path):
        sid = r["corpus"], int(r["layer"]), int(r["length"]), int(r["seed"])
        method = r["method"]
        slot = grouped[sid][method]
        i = int(r["round"])
        if i in slot:
            raise ValueError(f"Duplicate sample at {path}, {sid}, {method}, {i}")
        if r["passed"].lower() not in {"1","true","yes","pass"}:
            raise ValueError(f"Failed check at {path}, {sid}, {method}")
        t = float(r["us"])
        if not isfinite(t) or t <= 0:
            raise ValueError(f"Invalid latency at {path}, {sid}, {method}")
        slot[i] = t,r
    for sid, values in grouped.items():
        if values.keys() != set(methods):
            raise ValueError(f"Missing methods in {path}, {sid}: {values.keys()}")
        first = sorted(values[methods[0]])
        if len(first) != rounds or any(sorted(d)!=first for d in values.values()):
            raise ValueError(f"Inconsistent rounds at {path}, {sid}")
        times = {m:[d[i][0] for i in first] for m,d in values.items()}
        info = {m:d[first[0]][1] for m,d in values.items()}
        yield sid, times, info


def key_stats(v):
    if not len(v):
        return {}
    return dict(n=len(v),faster=int((v>1).sum()),gmean=np.exp(np.log(v).mean()),
                p05=np.percentile(v,5),p50=np.median(v),p95=np.percentile(v,95),
                low=min(v),high=max(v))


def input_files(run):
    if not (run/"complete.json").exists():
        raise ValueError(f"Run not complete: {run}")
    cfg = read_json(run/"meta.json")
    chunks = sorted((run/"chunks").glob("*.csv"))
    if not chunks or len(chunks)!=cfg["expected_chunks"]:
        raise ValueError(f"Missing chunks at {run}")
    return cfg,chunks


def error_stats(row):
    error = [float(row[k]) for k in ("max_abs","rel_l2","cosine")]
    if not all(map(isfinite,error)):
        raise ValueError("Non-finite accuracy measure")
    return error


def scan(run, cfg, files, out):
    methods = cfg["methods"]
    lengths = np.array(sorted(cfg.get("lengths") or range(cfg["lo"],cfg["hi"]+1,cfg["step"])))
    index = {n:i for i,n in enumerate(lengths)}
    seeds = range(cfg["first_seed"],cfg["first_seed"]+cfg["seeds"])
    if len(index)!=len(lengths):
        raise ValueError("Repeated lengths")
    # Store only a few numbers per method per length, even for a long sweep.
    data = {}
    for m in methods:
        data[m] = {k:np.zeros(len(lengths)) for k in
                   ("us","vs_lean","vs_align","spread","max_abs","rel_l2","changed","changed_align",*PLAN)}
        data[m]["cosine"] = np.full(len(lengths),np.inf)
    seen = {s:np.zeros(len(lengths),dtype=bool) for s in seeds}
    origin = set()
    for f in files:
        for (cp,layer,n,s), times, records in measurements(f, methods, cfg["rounds"]):
            i=index[n]
            origin.add((cp,layer))
            if seen[s][i]:
                raise ValueError(f"Duplicate length and seed {n}, {s}")
            seen[s][i] = True
            for m in methods:
                d = data[m]
                t = times[m]
                row = records[m]
                d["us"][i] += log(median(t))
                d["spread"][i] += log(max(t)/min(t))
                for ref in ("lean","align"):
                    if ref in times:
                        d["vs_"+ref][i] += log(median(a/b for a,b in zip(times[ref],t)))
                absolute, relative, cosine = error_stats(row)
                d["max_abs"][i] = max(d["max_abs"][i],absolute)
                d["rel_l2"][i] = max(d["rel_l2"][i],relative)
                d["cosine"][i] = min(d["cosine"][i],cosine)
                for k in PLAN:
                    d[k][i] = int(row[k] or -1)
                d["changed"][i] = int(row["plan_hash"]!=records["lean"]["plan_hash"])
                if "align" in records:
                    d["changed_align"][i] = int(row["plan_hash"]!=records["align"]["plan_hash"])
    if len(origin)!=1 or any(not v.all() for v in seen.values()):
        raise ValueError(f"Incomplete or mixed sweep: {origin}")
    summary, edges, strata, tile_rows = [], [], [], []
    tiles = (lengths + 63)//64
    tile_ids, starts, counts = np.unique(tiles,return_index=True,return_counts=True)
    boundary = np.diff(tiles)>0
    adjacent = np.diff(lengths)==1
    for m,d in data.items():
        for k in ("us","vs_lean","vs_align","spread"):
            d[k] = np.exp(d[k]/len(seeds))
        t = d["us"]
        summary.append(dict(method=m, **key_stats(d["vs_lean"]),med_us=np.median(t),
                            rel_l2_max=d["rel_l2"].max(),abs_max=d["max_abs"].max(),
                            cosine_min=d["cosine"].min(),median_repeat_ratio=np.median(d["spread"]),
                            p95_repeat_ratio=np.percentile(d["spread"],95)))
        jump = 100*np.diff(t)/t[:-1]
        fan_jump = np.diff(d["max_fanin"])
        for name,mask in [("inside",~boundary),("edge",boundary),("fan_up",boundary&(fan_jump>0)),
                          ("fan_down",boundary&(fan_jump<0)),("fan_equal",boundary&(fan_jump==0))]:
            v = jump[adjacent & mask]
            if len(v):
                edges.append(dict(method=m,group=name,n=len(v),median_pct=np.median(v),
                                  abs_p50=np.median(abs(v)),abs_p95=np.percentile(abs(v),95),
                                  abs_p99=np.percentile(abs(v),99),min_pct=min(v),max_pct=max(v)))
        for tile,start,cnt in zip(tile_ids,starts,counts):
            sl=slice(start,start+cnt)
            tile_rows.append(dict(method=m,tile=tile,first=lengths[start],last=lengths[start+cnt-1],
                                  n=cnt,us=np.median(t[sl]),p05=np.percentile(t[sl],5),
                                  p95=np.percentile(t[sl],95),max_fanin=d["max_fanin"][start],
                                  cross=d["cross_count"][start],max_tiles=d["max_tiles"][start],
                                  ratio=np.exp(np.log(d["vs_lean"][sl]).mean()),
                                  vs_align=np.exp(np.log(d["vs_align"][sl]).mean())))
        for ref in ("lean","align"):
            if ref not in data or m==ref:
                continue
            change = d["max_fanin"]-data[ref]["max_fanin"]
            masks = {"all":np.ones(len(lengths),bool),"lower":change<0,"same":change==0,
                     "higher":change>0,"short":lengths<=8192,"middle":(lengths>8192)&(lengths<=32768),
                     "long":lengths>32768}
            if ref=="align" and m=="balanced" and cfg["actual_blocks"]==72 and min(tiles)>=16:
                opportunity=np.isin(tiles,[16,20,21,22,23,24,30,31,32,40])
                identical=tiles%9==0
                if not (np.array_equal(change<0,opportunity) and
                        np.array_equal(d["changed_align"]==0,identical) and
                        (d["max_fanin"]==9).all()):
                    raise ValueError("Measured plans differ from the predicted 72-block partition")
                masks.update(opportunity=opportunity,identical=identical,
                             reordered=~opportunity&~identical,
                             short_control=(lengths<=2560)&~opportunity,after=lengths>2560)
            for label,mask in masks.items():
                if mask.any():
                    strata.append(dict(reference=ref,method=m,group=label,**key_stats(d["vs_"+ref][mask])))
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out/"tokens.npz",lengths=lengths,methods=np.array(methods),
                        **{m+"__"+k:d[k] for m,d in data.items() for k in d})
    write(out/"summary.csv",summary)
    write(out/"edges.csv",edges)
    write(out/"strata.csv",strata)
    write(out/"tiles.csv",tile_rows)
    changes=[]
    for meta,block in groups(tile_rows,"method"):
        for before,after in zip(block,block[1:]):
            if not (before["n"]==after["n"]==64 and before["tile"]+1==after["tile"]):
                continue
            df=after["max_fanin"]-before["max_fanin"]
            changes.append(dict(**meta,first=after["first"],tile=after["tile"],
                                previous=before["us"],current=after["us"],
                                change_pct=100*(after["us"]/before["us"]-1),
                                d_fanin=df,group="up" if df>0 else "down" if df<0 else "same"))
    write(out/"changes.csv",changes)
    overview=[]
    for meta,block in groups(changes,"method group"):
        pct=np.array([r["change_pct"] for r in block])
        overview.append(dict(**meta,n=len(block),median_pct=np.median(pct),
                             abs_p50=np.median(abs(pct)),abs_p95=np.percentile(abs(pct),95)))
    write(out/"changes_by_fanin.csv",overview)
    print(f"{len(lengths)} lengths, {len(seeds)} seeds, {len(methods)} methods, {cfg['rounds']} rounds")


def compare(run,cfg,files,out):
    methods=cfg["methods"]
    absolute, paired = [], []
    seen=set()
    for f in files:
        for sid,times,info in measurements(f,methods,cfg["rounds"]):
            if sid in seen:
                raise ValueError(f"Duplicate {sid}")
            seen.add(sid)
            meta=dict(zip((IDENTITY+" seed").split(),sid))
            for m in methods:
                t=times[m]
                a,l,c=error_stats(info[m])
                absolute.append(dict(**meta,method=m,us=median(t),p25=np.percentile(t,25),p75=np.percentile(t,75),
                                     max_abs=a,rel_l2=l,cosine=c,**{k:info[m][k] for k in PLAN}))
                for ref in methods:
                    if m==ref:
                        continue
                    r=[a/b for a,b in zip(times[ref],t)]
                    paired.append(dict(**meta,reference=ref,method=m,speedup=median(r),
                                       p25=np.percentile(r,25),p75=np.percentile(r,75)))
    write(out/"absolute.csv",absolute)
    write(out/"paired.csv",paired)
    for label,dims in [("all",""),("corpus","corpus"),("length","length"),("layer","layer"),
                       ("by_input","corpus length")]:
        results=[]
        for meta,block in groups(paired,dims+" reference method"):
            results.append(dict(**meta,**ratios([r["speedup"] for r in block])))
        write(out/(label+".csv"),results)
    errors=[]
    for meta,block in groups(absolute,"corpus method"):
        errors.append(dict(**meta,n=len(block),max_abs=max(r["max_abs"] for r in block),
                           rel_l2_max=max(r["rel_l2"] for r in block),
                           rel_l2_median=median(r["rel_l2"] for r in block),
                           cosine_min=min(r["cosine"] for r in block)))
    write(out/"errors.csv",errors)
    real = [r for r in absolute if r["corpus"]!="random"]
    ref={(r["length"],r["method"],r["seed"]):r["us"] for r in absolute if r["corpus"]=="random"}
    controls=[]
    for r in real:
        random=ref[r["length"],r["method"],r["seed"]]
        controls.append(dict(**r,random_us=random,real_over_random=r["us"]/random))
    write(out/"controls.csv",controls)
    for dims,label in [("method","all"),("length method","length"),("corpus method","corpus"),
                       ("layer method","layer")]:
        by_real=[]
        for k,b in groups(controls,dims):
            v=[r["real_over_random"] for r in b]
            by_real.append(dict(**k,n=len(b),us=geometric_mean(r["us"] for r in b),
                                random_us=geometric_mean(r["random_us"] for r in b),
                                ratio=geometric_mean(v),median_ratio=median(v),
                                low=min(v),high=max(v),rel_l2_max=max(r["rel_l2"] for r in b),
                                abs_max=max(r["max_abs"] for r in b),cos_min=min(r["cosine"] for r in b)))
        write(out/("real_"+label+".csv"),by_real)
        by_pair=[]
        for k,b in groups([r for r in paired if r["corpus"]!="random"],"reference "+dims):
            by_pair.append(dict(**k,**ratios([r["speedup"] for r in b])))
        write(out/("relative_"+label+".csv"),by_pair)
    print(f"{len(seen)} inputs, {len(methods)} methods, {cfg['rounds']} rounds")


def diagnose(run, out):
    cfg=read_json(run/"meta.json")
    files=sorted((run/"traces").glob("*.csv"))
    if len(files)!=read_json(run/"complete.json")["chunks"]:
        raise ValueError("Incomplete diagnostic")
    detail,heads=[],[]
    for f in files:
        observed=list(read(f))
        for meta,b in groups(observed,"seed length method round"):
            if len({r["cta"] for r in b})!=len(b):
                raise ValueError(f"Duplicate CTA in {meta}")
            host=[]
            for r in b:
                elapsed=int(r["end"])-int(r["start"])
                wait,merge=int(r["wait"]),int(r["merge"])
                if min(wait,merge,elapsed-wait-merge)<0 or not elapsed:
                    raise ValueError(f"Invalid diagnostic at {meta}")
                if int(r["head"])>=0:
                    host.append(dict(**meta,head=int(r["head"]),fanin=int(r["fanin"]),
                                     cycles=elapsed,wait=wait,merge=merge,other=elapsed-wait-merge))
            if not host:
                raise ValueError(f"No hosts at {meta}")
            heads.extend(host)
            detail.append(dict(**meta,host_count=len(host),max_fanin=max(r["fanin"] for r in host),
                               **{key:np.mean([r[key] for r in host]) for key in ("cycles","wait","merge","other")},
                               max_cycles=max(r["cycles"] for r in host)))
    if len(detail)!=len(files)*len(cfg["methods"])*cfg["rounds"]:
        raise ValueError("Missing methods or rounds")
    for src,dims,label in [(heads,"length method head","heads"),(detail,"length method","cycles")]:
        rows=[]
        for meta,b in groups(src,dims):
            fields={k:median(r[k] for r in b) for k in b[0] if k not in (*meta,"seed","round")}
            rows.append(dict(**meta,n=len(b),**fields))
        write(out/(label+".csv"),rows)
    write(out/"rounds.csv",detail)


def overlap_check(old,new):
    """Overlap check. The terminal 65536 entry preserves strides, outside the overlap range."""
    result, sensitivity=[],[]
    with np.load(old/"tokens.npz",allow_pickle=False) as a, np.load(new/"tokens.npz",allow_pickle=False) as b:
        ka,kb=a["lengths"],b["lengths"]
        for label,lo,hi in (("all",5057,7424),("80-97",5057,6208),("98-116",6209,7424)):
            ia=(ka>=lo)&(ka<=hi)
            ib=(kb>=lo)&(kb<=hi)
            if not (np.array_equal(ka[ia],kb[ib]) and ia.sum()==hi-lo+1):
                raise ValueError(f"Missing expected overlap lengths for {label}")
            for m in a["methods"]:
                for metric in ("us","vs_lean","vs_align"):
                    field=m+"__"+metric
                    x,y=a[field][ia],b[field][ib]
                    result.append(dict(group=label,method=m,metric=metric,n=len(x),
                                       before=np.exp(np.log(x).mean()),after=np.exp(np.log(y).mean()),
                                       ratio=np.exp(np.log(y/x).mean()),
                                       abs_diff_pct_p50=np.median(100*abs(y/x-1)),
                                       abs_diff_pct_p95=np.percentile(100*abs(y/x-1),95)))
                    if label=="all":
                        original=a[field]
                        replaced=original.copy()
                        replaced[ia]=y
                        sensitivity.append(dict(method=m,metric=metric,n=len(ka),overlap=len(y),
                                                original=np.exp(np.log(original).mean()),
                                                replaced=np.exp(np.log(replaced).mean()),
                                                excluded=np.exp(np.log(original[~ia]).mean())))
    write(new/"overlap.csv",result)
    write(new/"sensitivity.csv",sensitivity)


def periods(root):
    """Nine tile counts per period. Subtract each method's own local linear baseline."""
    lookup={(r["method"],int(r["tile"])):float(r["us"]) for r in read(root/"tiles.csv")
            if int(r["n"])==64}
    rows,cycles=[],[]
    for method in ("lean","align","balanced"):
        for q in range(57,113):
            start=9*q
            t0,t9=lookup[method,start],lookup[method,start+9]
            group=[]
            for s in range(10):
                actual=lookup[method,start+s]
                fit=t0+(t9-t0)*s/9
                delta=100*(actual/fit-1)
                group.append(delta)
                rows.append(dict(method=method,q=q,s=s,tile=start+s,length_end=(start+s)*64,
                                 us=actual,baseline_us=fit,delta_pct=delta,
                                 long_block_excess=4*min(s,9-s) if method=="lean" else 0))
            cycles.append(dict(method=method,q=q,first_tile=start,last_tile=start+9,
                               peak=int(np.argmax(group)),mid_pct=(group[4]+group[5])/2))
    write(root/"periods.csv",rows)
    write(root/"peaks.csv",cycles)
    summary=[]
    for meta,b in groups(rows,"method s"):
        v=[r["delta_pct"] for r in b]
        summary.append(dict(**meta,n=len(v),positive=sum(x>0 for x in v),
                            p25=np.percentile(v,25),median=median(v),p75=np.percentile(v,75)))
    write(root/"residuals.csv",summary)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    cfg,files=input_files(args.run)
    {"scan":scan,"compare":compare}[cfg["phase"]](args.run,cfg,files,HERE/args.run.name)

"""Summarize one complete inference tag without importing Torch."""
import argparse
from pathlib import Path

import numpy as np

from tables import HERE, groups, percentiles, ratios, read, read_json, write


KEY = "tag corpus prompt steps mode repeat"


def load_sequence(summary, redacted=False):
    info = read_json(summary)
    if info.get("success") is not True:
        raise ValueError(f"Unsuccessful run in {summary}")
    rows = list(read(summary.with_name("tokens.csv")))
    if len(rows) != int(info["steps"]) or not rows:
        raise ValueError(f"Invalid decode length at {summary}")
    for j,r in enumerate(rows, 1):
        if (int(r["step"]) != j or int(r["kv_length"])!=int(info["prompt"])+j
                or any(str(info[k]) != str(r[k]) for k in (KEY+" method").split())):
            raise ValueError(f"Inconsistent metadata at step {j} of {summary}")
    ms = np.array([float(r["ms"]) for r in rows])
    if not np.isfinite(ms).all() or not (ms > 0).all():
        raise ValueError(f"Invalid TPOT at {summary}")
    attention = [float(r["attn_ms"]) for r in rows if r.get("attn_ms","").strip()]
    if attention and (len(attention)!=len(ms) or min(attention)<0 or not np.isfinite(attention).all()):
        raise ValueError(f"Incomplete attention measurement in {summary}")
    identity = {k:info[k] for k in (KEY+" method").split()}
    metrics = dict(**identity, total_ms=sum(ms), tpot_ms=ms.mean(),
                   tokens_s=1000/ms.mean(), **percentiles(ms),
                   attn_ms=np.mean(attention) if attention else "",
                   attn_pct=100*sum(attention)/sum(ms) if attention else "",
                   peak_mib=info["peak_bytes"]/1048576, plan_ms=info.get("plan_ms",""),
                   wall_s=info.get("wall_s",""), wall_tps=info.get("wall_tps",""),
                   first_eos_step=info.get("first_eos_step",""),
                   prompt_hash=info.get("prompt_hash",""), input_hash=info["input_hash"],
                   predicted_hash=info["predicted_hash"])
    if redacted:
        if any("token" in r or "prediction" in r for r in rows):
            raise ValueError(f"Unexpected token IDs in public data: {summary}")
        labels = np.array([[int(r["input_class"]), int(r["prediction_class"])] for r in rows], dtype=np.int64)
        if (labels < 0).any() or (labels >= len(info["methods"])).any():
            raise ValueError(f"Invalid per-step class: {summary}")
        if info["mode"] == "replay" and labels[:, 0].any():
            raise ValueError(f"Fixed-input replay changed: {summary}")
    else:
        labels = np.array([[int(r["token"]),int(r["prediction"])] for r in rows],dtype=np.int64)
    return metrics, ms, labels


def match(ref, test, rseq, tseq):
    if ref["prompt_hash"] != test["prompt_hash"]:
        raise ValueError(f"Mismatched prompts: {test}")
    replay = test["mode"] == "replay"
    if replay and ref["input_hash"] != test["input_hash"]:
        raise ValueError(f"Mismatched replay sequences: {test}")
    rms, rrows = rseq
    tms, trows = tseq
    if replay and not np.array_equal(rrows[:,0],trows[:,0]):
        raise ValueError(f"Unpaired KV lengths or replay tokens at {test}")
    mismatch = (np.flatnonzero(rrows[:,1]!=trows[:,1])+1).tolist()
    return dict(reference=ref["method"], method=test["method"],
                speedup=ref["total_ms"]/test["total_ms"],
                step_ratio_p50=np.median(rms/tms) if replay else "",
                first_difference=mismatch[0] if mismatch else "",
                prefix=len(trows) if not mismatch else mismatch[0]-1,
                matches=len(trows)-len(mismatch), total=len(trows),
                same_sequence=not mismatch)


def summarize(tag, baseline, out, partial=False, redacted=False):
    seq, index = [], {}
    paths = sorted(tag.glob("*/summary.json"))
    available=set()
    for path in paths:
        info=read_json(path)
        available.add(tuple(info[k] for k in (KEY+" method").split()))
    for path in paths:
        info=read_json(path)
        sid=tuple(info[k] for k in KEY.split())
        if not all(sid+(m,) in available for m in info["methods"]):
            if partial:
                continue
            raise ValueError(f"Incomplete set of methods at {sid}")
        r, ms, rows = load_sequence(path, redacted=redacted)
        key = tuple(r[k] for k in (KEY+" method").split())
        if key in index:
            raise ValueError(f"Duplicate sequence {key}")
        index[key] = ms, rows
        seq.append(r)
    if not seq:
        raise ValueError(f"No completed inference runs at {tag}")
    comparisons,more,windows,joint = [],[],[],[]
    for meta, group in groups(seq, KEY):
        by_method = {r["method"]:r for r in group}
        if baseline not in by_method:
            raise ValueError(f"Missing {baseline} for {meta}")
        predictions=np.stack([index[tuple(meta.values())+(m,)][1][:,1] for m in by_method])
        agree=predictions.max(axis=0)==predictions.min(axis=0)
        joint.append(dict(**meta,methods=len(group),matches=int(agree.sum()),total=len(agree),
                          same_sequence=bool(agree.all())))
        for m,r in by_method.items():
            times,_=index[tuple(meta.values())+(m,)]
            for i in range(0,len(times),256):
                local=times[i:i+256]
                windows.append(dict(**meta,method=m,start=i+1,end=i+len(local),
                                  kv_first=meta["prompt"]+i+1,kv_last=meta["prompt"]+i+len(local),
                                  ms=local.mean(),**percentiles(local)))
            for other in by_method:
                if other!=m:
                    current=index[tuple(meta.values())+(m,)][1][:,1]
                    reference=index[tuple(meta.values())+(other,)][1][:,1]
                    more.append(dict(**meta,reference=other,method=m,
                                     speedup=by_method[other]["total_ms"]/r["total_ms"],
                                     matches=int((current==reference).sum()),total=len(current)))
            if m == baseline:
                continue
            key = tuple(meta.values())
            comparisons.append(dict(**meta,**match(by_method[baseline],r,index[key+(baseline,)],index[key+(m,)])))
    def total(key,group):
        latency = np.concatenate([index[tuple(r[k] for k in (KEY+" method").split())][0] for r in group])
        if len({bool(r["attn_ms"] != "") for r in group}) > 1:
            raise ValueError(f"Mixed diagnostics {key}")
        attn = sum(r["attn_ms"]*r["steps"] for r in group if r["attn_ms"] != "")
        return dict(**key, sequences=len(group),tokens=len(latency),total_ms=sum(latency),
                           tpot_ms=latency.mean(),tokens_s=1000/latency.mean(),**percentiles(latency),
                           wall_tps=len(latency)/sum(r["wall_s"] for r in group) if all(r["wall_s"] for r in group) else "",
                           wall_s=sum(r["wall_s"] for r in group) if all(r["wall_s"] for r in group) else "",
                           plan_total_ms=sum(r["plan_ms"] for r in group),
                           plan_median_ms=np.median([r["plan_ms"] for r in group]),
                           peak_mib=max(r["peak_mib"] for r in group),
                           attn_ms=attn/len(latency) if attn else "",
                           attn_pct=100*attn/sum(latency) if attn else "")
    totals=[total(k,b) for k,b in groups(seq,"tag mode method")]
    prompts=[total(k,b) for k,b in groups(seq,"tag mode prompt steps method")]
    relative = []
    for key, group in groups(comparisons,"tag mode reference method"):
        relative.append(dict(**key,**ratios([r["speedup"] for r in group]),
                             matches=sum(r["matches"] for r in group),
                             total=sum(r["total"] for r in group),
                             same_sequences=sum(r["same_sequence"] for r in group)))
    write(out / "sequences.csv",seq)
    write(out / "paired.csv",comparisons)
    write(out / "total.csv",totals)
    write(out / "joint.csv",joint)
    write(out / "prompts.csv",prompts)
    write(out / "relative.csv",relative)
    write(out / "windows.csv",windows)
    for fields,label in [("","pairs"),("prompt steps","pairs_prompt")]:
        write(out/(label+".csv"),[dict(**k,**ratios([r["speedup"] for r in group]),
                                       matches=sum(r["matches"] for r in group),total=sum(r["total"] for r in group))
                                   for k,group in groups(more,"tag mode reference method "+fields)])
    for r in totals + relative:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag",type=Path)
    p.add_argument("--baseline",default="sdpa_grouped")
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    summarize(args.tag,args.baseline,HERE/("partial" if args.partial else "inference")/args.tag.name,args.partial)

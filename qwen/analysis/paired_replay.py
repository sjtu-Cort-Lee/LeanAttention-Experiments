"""Fixed-token paired replay. The unit of comparison is one input trajectory."""
from itertools import permutations
from math import isclose
from statistics import geometric_mean as gm, mean

import numpy as np

from paired_stats import require, latency, distribution, describe, bridge, groups, read, read_json, write
from inference.protocol import CORPORA, LENGTHS, STEPS, METHODS, method_order, digest


def masks(prompt, steps):
    t = (np.arange(1, steps+1)+prompt+63)//64
    q, s = np.divmod(t, 9)
    require((q>0).all(), "Fewer than nine tiles per head")
    # An aligned row can have 8 or 10 blocks instead of 9 iff 10q <= t <= 8(q+1).
    fanin = (q<=s) & (s<=8-q)
    return {"all":np.ones(steps,dtype=bool), "fanin":fanin, "identical":s==0,
            "reorder":~fanin & (s!=0)}


def segment_stats(times, clocks, temperatures):
    """Flag unusually long intervals; a flag does not identify the cause."""
    y=np.asarray(times,dtype=float).reshape(-1,64)
    elapsed=y.sum(axis=1)
    for i,segment in enumerate(y):
        peers=[k for k in range(max(0,i-4),min(len(y),i+5)) if k!=i] or [i]
        baseline=np.median(elapsed[peers])
        typical_step=np.median(y[peers])
        pos=int(segment.argmax())
        long_segment=elapsed[i]>1.5*baseline
        long_step=segment[pos]>3*typical_step
        yield dict(segment=i,first_step=64*i+1,last_step=64*(i+1),
                   segment_ms=elapsed[i],neighbor_ms=baseline,segment_ratio=elapsed[i]/baseline,
                   peak_step=64*i+pos+1,peak_ms=segment[pos],neighbor_step_ms=typical_step,
                   peak_ratio=segment[pos]/typical_step,clock_before=clocks[2*i],
                   clock_after=clocks[2*i+1],temp_before=temperatures[2*i],
                   temp_after=temperatures[2*i+1],long_segment=int(long_segment),
                   long_step=int(long_step),flag=int(long_segment or long_step),
                   first_ms=segment[0],first8_ms=segment[:8].mean(),rest56_ms=segment[8:].mean(),
                   first16_ms=segment[:16].mean(),rest48_ms=segment[16:].mean(),
                   extreme_steps=" ".join(str(64*i+j+1) for j in np.flatnonzero(segment>3*typical_step)))


def retained(steps,segments):
    """Match all 12 evaluations by position, including exclusions that affect just one run."""
    indices=np.arange(steps)
    bad_segments={s["segment"] for s in segments if s["long_segment"]}
    bad_steps={int(x) for s in segments for x in s["extreme_steps"].split()}
    return {"skip8": indices%64>=8,"skip16": indices%64>=16,
            "drop_long_segments":~np.isin(indices//64,list(bad_segments)),
            "drop_long_steps":~np.isin(indices+1,list(bad_steps))}


def load(run, corpus, prompt, steps, repeat, m, fixed, redacted, segments=None):
    order=method_order(corpus,prompt,repeat)
    folder=run/f"{corpus}_{prompt}_{steps}_replay_{repeat}_{m}"
    info=read_json(folder/"summary.json")
    meta=dict(tag=run.name,corpus=corpus,prompt=prompt,steps=steps,mode="replay",
              repeat=repeat,method=m,order_index=order.index(m))
    expected=dict(**meta,methods=list(order),success=True,graphs=True,blocks=72,
                  prefix_verified=True,diagnose=False,input_hash=fixed["input_hash"],
                  prompt_hash=fixed["prompt_hash"],trajectory_hash=fixed["trajectory_hash"],
                  source_steps=steps,source_input_hash=fixed["input_hash"])
    for k,v in expected.items():
        require(info[k]==v, f"{folder}: {k} mismatch")
    times, predictions, clocks, temperatures = [], [], [], []
    for j,r in enumerate(read(folder/"tokens.csv"),1):
        require(j<=steps and int(r["step"])==j and int(r["kv_length"])==prompt+j and
                int(r["segment"])==(j-1)//64 and
                all(r[k]==str(v) for k,v in meta.items()), f"{folder}: bad step {j}")
        if redacted:
            require("token" not in r and "prediction" not in r and r["input_class"]=="0" and
                    0<=int(r["prediction_class"])<2*len(METHODS),f"{folder}: class mismatch at {j}")
        else:
            require(int(r["token"])==fixed["ids"][j-1], f"{folder}: changed input at {j}")
        require(r["finite"]==("1" if j%64==0 or j==steps else "") and r["attn_ms"]=="",
                f"{folder}: invalid diagnostic at step {j}")
        times.append(latency(r["ms"]))
        predictions.append(int(r["prediction_class" if redacted else "prediction"]))
        if j%64==0 or j==steps:
            clocks.extend((int(r["clock_before_mhz"]),int(r["clock_mhz"])))
            temperatures.extend((int(r["temp_before_c"]),int(r["temp_c"])))
    require(len(times)==steps and (redacted or digest(predictions)==info["predicted_hash"]) and
            isclose(steps*1000/sum(times),info["event_tps"],rel_tol=1e-10),
            f"{folder}: bad duration or prediction summary")
    if not redacted:
        samples=read_json(folder/"logits.json")
        require([r["step"] for r in samples]==list(range(64,steps+1,64)),
                f"{folder}: missing segment checks")
        for r in samples:
            require(np.isfinite(r["values"]).all() and (r["values"][0]==r["values"][1] or
                    r["top5"][0]==predictions[r["step"]-1]), f"{folder}: bad logits record")
    total=sum(times)
    gap=info["wall_s"]-total/1000
    if segments is not None:
        for entry in segment_stats(times,clocks,temperatures):
            segments.append(dict(**meta,**entry,peak_kv_length=prompt+entry["peak_step"]))
    summary=dict(**meta,ms=total,plan_ms=info["plan_ms"],wall_s=info["wall_s"],
                 wall_minus_cuda_s=gap,wall_gap_flag=int(abs(gap)>max(2,total/100000)),
                 prefix_verified=info["prefix_verified"],trajectory_hash=info["trajectory_hash"],
                 input_hash=info["input_hash"],trajectory_origin=info["trajectory_origin"],
                 source_summary_verified=info["source_summary_verified"],predicted_hash=info["predicted_hash"],
                 temp_max=max(temperatures),clock_min=min(clocks),clock_max=max(clocks),
                 peak_mib=info["peak_bytes"]/1048576)
    return np.array(times), np.array(predictions), summary


def reference(run, corpus, prompt, steps, redacted):
    base=f"{corpus}_{prompt}_{steps}_replay_0"
    source=run.parent/"main"
    record=source/(base+"_trajectory.json")
    summary=source/(base+"_sdpa_grouped")/"summary.json"
    if redacted:
        fixed=read_json(run/(base+"_lean")/"summary.json")
        require(all(len(fixed[k])==64 for k in ("input_hash","prompt_hash","trajectory_hash")),
                "Missing input fingerprints")
        if summary.exists():
            reference_run=read_json(summary)
            require(all(reference_run[k]==fixed[k] for k in ("input_hash","prompt_hash")),
                    "Input fingerprint differs from reference_run")
        return fixed
    fixed=read_json(run/f"{corpus}_{prompt}_{steps}_fixed.json")
    require(fixed["backend"]=="sdpa_grouped" and len(fixed["ids"])==steps, "Wrong fixed trajectory")
    fixed["trajectory_hash"]=digest(fixed["ids"])
    if record.exists() or summary.exists():
        raw, reference_run=read_json(record),read_json(summary)
        require(raw["ids"]==fixed["ids"] and reference_run["input_hash"]==fixed["input_hash"] and
                reference_run["prompt_hash"]==fixed["prompt_hash"], "Trajectory differs from reference_run")
    return fixed


def compare(times, orders, mask, a, b):
    # Take ratios after summing the selected steps, not a mean of step-level ratios.
    x,y=times[a][mask].sum(),times[b][mask].sum()
    return dict(reference=a,method=b,reference_ms=x,method_ms=y,speedup=x/y,saving_ms=x-y,
                saving_us_per_step=(x-y)*1000/mask.sum(),method_first=int(orders.index(b)<orders.index(a)))


def pool(block):
    first=[r["speedup"] for r in block if r["method_first"]]
    second=[r["speedup"] for r in block if not r["method_first"]]
    require(len(first)==len(second) and first,"Expected balanced execution orders")
    return dict(nsteps=block[0]["nsteps"],speedup=gm(r["speedup"] for r in block),
                saving_ms=mean(r["saving_ms"] for r in block),
                saving_us_per_step=mean(r["saving_us_per_step"] for r in block),
                method_first=gm(first),reference_first=gm(second),
                first_over_second=gm(first)/gm(second),
                wins=sum(r["speedup"]>1 for r in block),rounds=len(block))


def aggregate(rows,dims=""):
    result=[]
    for k,g in groups(rows,"reference method window "+dims):
        vals=describe(g,"ms")
        vals.update(distribution([abs(r["saving_ms"]) for r in g],"absolute_difference_ms_"))
        vals.update(distribution([r["saving_us_per_step"] for r in g],"saving_us_per_step_"))
        vals.update(steps=sum(r["nsteps"] for r in g))
        if "rounds" in g[0]:
            vals.update(all_faster=sum(r["wins"]==r["rounds"] for r in g),
                        first_wins=sum(r["method_first"]>1 for r in g),
                        second_wins=sum(r["reference_first"]>1 for r in g),
                        method_first=gm(r["method_first"] for r in g),
                        reference_first=gm(r["reference_first"] for r in g),
                        first_over_second=gm(r["first_over_second"] for r in g))
        result.append(dict(**k,**vals))
    return result


def interruption_subsets(rows):
    """Fixed sensitivity sets. Keep each uninterrupted trajectory in both orders."""
    code4,zh4,code8=("code",4096),("zh",4096),("code",8192)
    for name,excluded in (("without_code_4k",{code4}),("without_zh_4k",{zh4}),
                          ("without_code_8k",{code8}),("without_both_4k",{code4,zh4}),
                          ("without_resumed",{code4,zh4,code8})):
        yield name,[r for r in rows if (r["corpus"],r["prompt"]) not in excluded]


def replay(run,out,redacted=False):
    rounds=2
    required={f"{c}_{p}_{n}_replay_{r}_{m}" for c in CORPORA for p,n in zip(LENGTHS,STEPS)
              for r in (0,1) for m in METHODS}
    require({p.parent.name for p in run.glob("*/summary.json")}==required,
            "Expected exactly rounds 0 and 1 for 18 trajectories and six methods")
    samples,raw,stability,matches=[],[],[],[]
    segments,sensitivity=[],[]
    for c in CORPORA:
        for p,n in zip(LENGTHS,STEPS):
            fixed=reference(run,c,p,n,redacted)
            windows=masks(p,n)
            initial,hashes,round_times={},{},[]
            local=[]
            for r in range(rounds):
                order=method_order(c,p,r)
                if r%2:
                    require(order==method_order(c,p,r-1)[::-1],"Order not reversed")
                times,preds={},{}
                for m in METHODS:
                    t,y,stats=load(run,c,p,n,r,m,fixed,redacted,local)
                    samples.append(stats)
                    times[m],preds[m]=t,y
                    if r==0:
                        initial[m]=y
                        hashes[m]=stats["predicted_hash"]
                    else:
                        require(np.array_equal(initial[m],y)==(hashes[m]==stats["predicted_hash"]),
                                f"Inconsistent cross-round prediction labels: {c} {p} {m}")
                        stability.append(dict(corpus=c,prompt=p,steps=n,method=m,repeat=r,
                                              differences=int((initial[m]!=y).sum())))
                round_times.append(times)
                for a,b in permutations(METHODS,2):
                    matches.append(dict(corpus=c,prompt=p,steps=n,repeat=r,reference=a,method=b,
                                        differences=int((preds[a]!=preds[b]).sum())))
                    for label,mask in windows.items():
                        if mask.any():
                            raw.append(dict(corpus=c,prompt=p,steps=n,window=label,nsteps=int(mask.sum()),
                                            repeat=r,pair=r//2,**compare(times,order,mask,a,b)))
            segments.extend(local)
            # Match exclusions across all methods and both orders for the sensitivity table only.
            for label,selected in retained(n,local).items():
                if selected.any():
                    for r,times in enumerate(round_times):
                        order=method_order(c,p,r)
                        for a,b in permutations(METHODS,2):
                            sensitivity.append(dict(corpus=c,prompt=p,steps=n,window=label,
                                nsteps=int(selected.sum()),repeat=r,**compare(times,order,selected,a,b)))
    fields="corpus prompt steps reference method window"
    trajectory=[dict(**k,**pool(v)) for k,v in groups(raw,fields)]
    pairs=[dict(**k,**pool(v)) for k,v in groups(raw,fields+" pair")]
    write(out/"sequences.csv",samples)
    write(out/"segments.csv",segments)
    subset=[dict(**k,**pool(v)) for k,v in groups(sensitivity,fields)]
    write(out/"sensitivity.csv",aggregate(subset))
    write(out/"sensitivity_trajectories.csv",subset)
    write(out/"without_first.csv",aggregate([r for r in trajectory+subset if not
          (r["corpus"]==CORPORA[0] and r["prompt"]==LENGTHS[0])]))
    for name,selected in interruption_subsets(trajectory+subset):
        write(out/(name+".csv"),aggregate(selected))
    leave_one=[]
    for c in CORPORA:
        for p in LENGTHS:
            retained_rows=[r for r in trajectory+subset if (r["corpus"],r["prompt"])!=(c,p)
                           and r["window"] in ("all","skip8","skip16")]
            for k,b in groups(retained_rows,"reference method window"):
                leave_one.append(dict(**k,excluded_corpus=c,excluded_prompt=p,n=len(b),
                                      wins=sum(r["speedup"]>1 for r in b),
                                      speedup=gm(r["speedup"] for r in b)))
    write(out/"leave_one_out.csv",leave_one)
    diagnostics=[]
    for k,g in groups(segments,"corpus prompt method repeat"):
        diagnostics.append(dict(**k,segments=len(g),long_segments=sum(x["long_segment"] for x in g),
            long_steps=sum(len(x["extreme_steps"].split()) for x in g),
            cold_starts=sum(x["clock_before"]<2400 for x in g),
            **{field:mean(x[field] for x in g) for field in
               ("first_ms","first8_ms","rest56_ms","first16_ms","rest48_ms")}))
    write(out/"segment_summary.csv",diagnostics)
    cold=[]
    for key,g in groups(segments,"method"):
        for label,lo,hi in [("all",0,100000),("lt2400",0,2400),("ge2400",2400,100000)]:
            selected=[r for r in g if lo<=r["clock_before"]<hi]
            if selected:
                offsets=[(int(v)-1)%64 for r in selected for v in r["extreme_steps"].split()]
                cold.append(dict(**key,clock=label,n=len(selected),long_steps=len(offsets),
                                 long_first8=sum(i<8 for i in offsets),long_first16=sum(i<16 for i in offsets),
                                 long_segments=sum(r["long_segment"] for r in selected),
                                 **{f:mean(r[f] for r in selected) for f in
                                    ("first_ms","first8_ms","rest56_ms","first16_ms","rest48_ms")}))
    write(out/"recovery.csv",cold)
    write(out/"stability.csv",stability)
    write(out/"predictions.csv",matches)
    write(out/"paired.csv",raw)
    write(out/"trajectories.csv",trajectory)
    write(out/"reverse_pairs.csv",pairs)
    write(out/"all.csv",aggregate(trajectory))
    write(out/"prompts.csv",aggregate(trajectory,"prompt"))
    write(out/"rounds.csv",aggregate(raw,"repeat"))
    write(out/"pair_summary.csv",aggregate(pairs,"pair"))
    write(out/"bridge.csv",bridge(trajectory,"window",exact=True))
    write(out/"bridge_prompts.csv",bridge(trajectory,"window prompt",exact=True))
    for dims,name in (("method","absolute"),("prompt method","absolute_prompts")):
        absolute=[]
        for k,g in groups(samples,dims):
            ms=sum(r["ms"] for r in g)
            count=sum(r["steps"] for r in g)
            absolute.append(dict(**k,n=len(g)//rounds,rounds=rounds,steps=count,total_ms=ms,
                                 tpot_ms=ms/count,tokens_s=1000*count/ms,
                                 plan_ms=sum(r["plan_ms"] for r in g),wall_s=sum(r["wall_s"] for r in g),
                                 peak_mib=max(r["peak_mib"] for r in g)))
        write(out/(name+".csv"),absolute)
    print(f"{len(samples)} complete sequences, {sum(r['steps'] for r in samples)} timed steps")

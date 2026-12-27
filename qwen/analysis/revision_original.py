"""Independent checks against the unmodified timing CSVs of the original Qwen study."""
from collections import defaultdict
from statistics import geometric_mean as gm, median

import numpy as np

from revision import require, latency, read_json, read, write, groups
from revision_replay import masks
from schedule import _cuts, _align, make_plan


def partition():
    zones = {}
    for t in range(16,1025):
        cuts=np.array(_cuts(t,8,72,"align"))
        require(np.array_equal(cuts,_align([i*t for i in range(9)],72)), f"DP mismatch: {t}")
        fd=make_plan([64*t],8,64,72,"fd",splits=9)
        fixed=((fd.tasks[:,2]-fd.tasks[:,1])//64).reshape(8,9)
        balanced=np.diff(_cuts(t,8,72,"balanced")).reshape(8,9)
        require(np.array_equal(np.roll(fixed,1,axis=1),balanced), f"Rotation mismatch: {t}")
        same=np.array_equal(np.diff(cuts),balanced.ravel())
        zones[t]="identical" if same else ("reorder" if np.array_equal(np.diff(cuts),fixed.ravel()) else "fanin")
    return zones


def summary(rows, labels):
    result=[]
    for k,b in groups(rows,labels):
        v=[r["speedup"] for r in b]
        result.append(dict(**k,n=len(b),wins=sum(x>1 for x in v),ties=sum(x==1 for x in v),
                           speedup=gm(v),observations=sum(r["observations"] for r in b)))
    return result


def snapshot(run, phases):
    config=read_json(run/"meta.json")
    files=sorted((run/"chunks").glob("*.csv"))
    require(len(files)==read_json(run/"complete.json")["chunks"]==config["expected_chunks"],
            "Missing original data")
    count=config["rounds"]
    methods=config["methods"]
    for path in files:
        points=defaultdict(dict)
        for r in read(path):
            if phases=="real" and r["corpus"]=="random":
                continue
            key=(r["corpus"],int(r["layer"]),int(r["length"]),int(r["seed"]))
            idx=(r["method"],int(r["round"]))
            require(idx not in points[key] and r["passed"]=="1",f"Bad data at {path}")
            points[key][idx]=latency(r["us"])
        for (c,h,n,s),obs in points.items():
            require(len(obs)==len(methods)*count,"Incomplete pairing")
            for m in methods:
                if m!="balanced":
                    yield dict(corpus=c,layer=h,length=n,seed=s,reference=m,observations=1,
                               speedup=median(obs[m,i]/obs["balanced",i] for i in range(count)))


def replay_snapshot(run):
    for path in sorted(run.glob("*_balanced/summary.json")):
        info=read_json(path)
        methods=info["methods"]
        order=methods.index("balanced")-methods.index("lean")
        data={}
        prompt,steps=info["prompt"],info["steps"]
        for m in methods:
            directory=path.parent.with_name(path.parent.name.removesuffix("balanced")+m)
            ref=read_json(directory/"summary.json")
            require(ref["input_hash"]==info["input_hash"] and ref["success"],"Input changed")
            rows=list(read(directory/"tokens.csv"))
            require(len(rows)==steps and all(int(r["step"])==i and int(r["kv_length"])==prompt+i
                    for i,r in enumerate(rows,1)), "Missing decode steps")
            data[m]=np.array([latency(r["ms"]) for r in rows])
        segments=masks(prompt,steps)
        segments["not_identical"]=~segments["identical"]
        if prompt>=4096:
            segments["long_prompt"]=segments["all"]
        for label,mask in segments.items():
            if not mask.any():
                continue
            for m in methods:
                if m=="balanced":
                    continue
                x,y=data[m][mask].sum(),data["balanced"][mask].sum()
                yield dict(corpus=info["corpus"],prompt=prompt,window=label,reference=m,
                           observations=int(mask.sum()),reference_ms=x,balanced_ms=y,
                           speedup=x/y,lean_immediately_before=int(order==1))


def original(root,out):
    zones=partition()
    scan=[]
    for r in snapshot(root/"continuous","scan"):
        scan.append(dict(**r,window=zones[(r["length"]+63)//64]))
    real=list(snapshot(root/"real_qkv_v2","real"))
    replay=list(replay_snapshot(root/"inference"/"main"))
    require(sum(r["reference"]=="align" for r in scan)==64513,"Expected full scan")
    require(sum(r["reference"]=="align" for r in real)==126,"Expected full QKV study")
    main=[r for r in replay if r["reference"]=="lean" and r["window"]=="all"]
    require(len(main)==18 and sum(r["observations"] for r in main)==116736,"Expected all trajectories")
    write(out/"scan.csv",summary(scan,"reference"))
    write(out/"scan_windows.csv",summary(scan,"reference window"))
    write(out/"real.csv",summary(real,"reference"))
    write(out/"real_without_1k.csv",summary([r for r in real if r["length"]!=1024],"reference"))
    write(out/"trajectories.csv",replay)
    write(out/"replay.csv",summary(replay,"reference window"))
    write(out/"totals.csv",[dict(trajectories=len(main),steps=sum(r["observations"] for r in main),
          lean_immediately_before=sum(r["lean_immediately_before"] for r in main),
          throughput_ratio=sum(r["reference_ms"] for r in main)/sum(r["balanced_ms"] for r in main),
          trajectory_ratio=gm(r["speedup"] for r in main))])
    print("Validated 1009 tile counts, 64513 lengths, 126 QKV inputs and 18 trajectories")

"""Diagnostic-only per-CTA clocks for the three fused methods."""
from scan import bench
import json, random, os, sys
from pathlib import Path

def owners(plan):
    slots={int(left):(h,int(right-left)) for h,(left,right)
           in enumerate(zip(plan.head_offsets,plan.head_offsets[1:])) if right-left>1}
    result=[]
    for a,b in zip(plan.cta_offsets,plan.cta_offsets[1:]):
        hosts=[slots[int(row[3])] for row in plan.tasks[a:b] if int(row[3]) in slots]
        if len(hosts)>1: raise ValueError("multiple host rows")
        result.append(hosts[0] if hosts else (-1,0))
    return result

def diagnose(args):
    if args.phase!="scan" or not set(args.methods)<=set(("lean","align","balanced")):
        raise ValueError("Use scan --methods lean,align,balanced")
    lengths=args.lengths or list(range(args.lo,args.hi+1,args.step))
    kernels=Kernels()
    blocks=min(args.blocks,(kernels.max_blocks//8)*8)
    root=bench.ROOT/"runs"/args.name
    out=root/"traces"
    out.mkdir(exist_ok=True,parents=True)
    meta=dict(vars(args),phase_diag=True,actual_blocks=blocks,capacity=kernels.max_blocks)
    path=root/"meta.json"
    if path.exists() and json.loads(path.read_text())!=meta: raise ValueError("Changed config")
    bench.atomic_json(path,meta)
    for seed in range(args.first_seed,args.first_seed+args.seeds):
        inputs=bench.random_input(max(lengths),seed)
        for length in lengths:
            dest=out/f"{seed}_{length}.csv"
            if dest.is_file(): continue
            checkpoint()
            plans={m:make_plan([length],8,64,blocks,m) for m in args.methods}
            labels={m:owners(p) for m,p in plans.items()}
            fns={m:kernels.prepare(p,diagnostic=True) for m,p in plans.items()}
            ref=bench.reference(*inputs,length)
            for fn in fns.values():
                for _ in range(5): val=fn(*inputs,length)
                if not (bench.metrics(val,ref)[1].item()<=.03): raise ValueError("Invalid diagnostic")
            order=list(fns)
            rng=random.Random(f"{seed}-{length}")
            rows=[]
            for r in range(args.rounds):
                rng.shuffle(order)
                for m in order:
                    fn=fns[m]
                    fn(*inputs,length)
                    for c,(a,b,w,z) in enumerate(fn.trace.cpu().tolist()):
                        h,count=labels[m][c]
                        if a>=b or min(w,z)<0: raise ValueError("Invalid clock")
                        rows.append(dict(method=m,seed=seed,length=length,round=r,cta=c,
                                         head=h,fanin=count,start=a,end=b,wait=w,merge=z))
            bench.atomic_csv(dest,rows)
            print(dest.name, len(rows))
    bench.atomic_json(root/"complete.json",{"chunks":len(lengths)*args.seeds})

if __name__=="__main__":
    args=bench.parse()
    if not os.environ.get("QWEN_BUDGET"): raise SystemExit("Use guard.py")
    import torch
    from thermal import checkpoint
    from schedule import make_plan
    from kernel import Kernels
    bench.torch=torch
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        diagnose(args)

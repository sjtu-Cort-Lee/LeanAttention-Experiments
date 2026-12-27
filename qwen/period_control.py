"""GQA period control. Run python guard.py period_control.py, or --cpu-test without guard.

The physical Q/K/V buffers, output layout, CTA queues, head boundaries, and
logical scratch slots are invariant within a given (method,T,seed). Only the
query/KV/output addresses used by a given logical head change. The metadata
copy is outside the timed event pair and is identical in size for each pattern.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

from scan import bench
from schedule import make_plan
from thermal import checkpoint, snapshot

ROOT = Path(__file__).resolve().parent
BLOCKS = 72
REPEAT = 4
PATTERNS = ("AAAABBBB", "AABBBBAA", "AABBAABB", "AABBBAAB")
METHODS = ("lean","align")
TILES = [base+i for base in (513,720,990) for i in range(10)]
SEEDS = [7961,7962]


def permutation(pattern):
    # Rank within each group is preserved, so each physical head occurs once.
    ids = {"A":iter(range(4)), "B":iter(range(4,8))}
    pi = np.array([next(ids[x]) for x in pattern],dtype=np.int32)
    assert sorted(pi.tolist()) == list(range(8))
    return pi


def encode(tasks, pattern):
    packed = tasks.copy()
    logical = tasks[:,0]
    packed[:,0] |= permutation(pattern)[logical] << 3
    return packed


def build(offline=False):
    """Construct a private, temporary package. Never edit the scan kernel."""
    src = (ROOT/"kernel"/"decode.cu").read_text(encoding="utf8")
    edits = [
        ("int h=task.x,slot=task.w,kv=h/4;",
         "int h=task.x&7,phys=task.x>>3,slot=task.w,kv=phys/4;"),
        ("evaluate(q+h*q_stride,", "evaluate(q+phys*q_stride,"),
        ("\n                finish(out,h,s);", "\n                finish(out,phys,s);"),
    ]
    for old,new in edits:
        if src.count(old)!=1:
            raise RuntimeError("Unexpected kernel source: "+old)
        src=src.replace(old,new)
    with tempfile.TemporaryDirectory() as work:
        pkg=Path(work)/"period_private_kernel"
        pkg.mkdir()
        for name in ("__init__.py","build.py"):
            shutil.copyfile(ROOT/"kernel"/name,pkg/name)
        (pkg/"decode.cu").write_bytes(src.encode("utf8"))
        sys.path.insert(0,work)
        try:
            import period_private_kernel as impl
            if offline:
                print(impl.compile_decode()[1]["log"])
                return impl.localize
            kernels=impl.Kernels()
            if kernels.max_blocks<BLOCKS: raise RuntimeError("Insufficient occupancy")
            return kernels,impl.localize
        finally:
            sys.path.pop(0)


def cpu_test():
    localize=build(offline=True)
    count=0
    for t in TILES:
        for m in METHODS:
            plan=make_plan([64*t],8,64,BLOCKS,m)
            tasks,cta,head,low,high=localize(plan)
            assert plan.fused and plan.blocks==BLOCKS and high==64*t
            for pattern in PATTERNS:
                data=encode(tasks,pattern)
                assert np.array_equal(data[:,1:],tasks[:,1:])
                assert np.array_equal(data[:,0]&7,tasks[:,0])
                phys=data[:,0]>>3
                assert "".join("AB"[p//4] for p in phys[head[:-1]])==pattern
                for h in range(8):
                    rows=data[phys==h]
                    assert rows[0,1]==0 and rows[-1,2]==64*t
                    assert np.array_equal(rows[:-1,2],rows[1:,1])
                count+=1
    print("Verified",count,"queue permutations")


def measure(kernels,localize,qkv,t,seed,rounds,first):
    stream=torch.cuda.current_stream()
    n=64*t
    devlen=torch.full((1,),n,dtype=torch.int32,device="cuda")
    rng=random.Random(f"order:{t}:{seed}")
    methods=list(METHODS)
    rng.shuffle(methods)
    maps,graphs,table,stats={},{},{},{}
    for m in methods:
        plan=make_plan([n],8,64,BLOCKS,m)
        assert plan.fused and plan.blocks==BLOCKS
        stats[m]=plan.stats()
        fn=kernels.prepare(plan)
        tasks=localize(plan)[0]
        table[m]=fn.buffers[0]
        for p in PATTERNS:
            maps[m,p]=torch.as_tensor(encode(tasks,p),device="cuda")
        table[m].copy_(maps[m,PATTERNS[0]])
        graphs[m]=bench.capture(lambda f=fn:f(*qkv,devlen),REPEAT,stream)

    # The same graph and output pointer serve all four permutations per method.
    variants=list(maps)
    rng.shuffle(variants)
    reference=bench.reference(*qkv,n)
    errors={}
    for m,p in variants:
        graph,out,_=graphs[m]
        table[m].copy_(maps[m,p])
        out.fill_(float("nan"))
        graph.replay()
        errors[m,p]=bench.metrics(out,reference)
    vals=torch.stack(list(errors.values())).cpu().tolist()
    checks=dict(zip(errors,vals))
    for key,(x,y,z) in checks.items():
        if not (all(map(math.isfinite,(x,y,z))) and y<=0.005 and z>=0.999):
            raise RuntimeError((t,seed,key,x,y,z))
    del reference
    if first: bench.warm(graphs,stream,.35)
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
            for _ in range(5*len(variants))]
    for a,b in events:
        a.record()
        b.record()
    stream.synchronize()
    rows=[]
    for start in range(0,rounds,5):
        checkpoint()
        records=[]
        for r in range(start,min(start+5,rounds)):
            rng.shuffle(variants)
            for index,(m,p) in enumerate(variants):
                a,b=events[len(records)]
                table[m].copy_(maps[m,p])
                a.record()
                graphs[m][0].replay()
                b.record()
                records.append((r,index,m,p,a,b))
        stream.synchronize()
        telemetry=snapshot()
        for r,index,m,p,a,b in records:
            us=a.elapsed_time(b)*1000/REPEAT
            if not (math.isfinite(us) and us>0): raise RuntimeError("Invalid timing")
            x,y,z=checks[m,p]
            rows.append(dict(T=t,length=n,seed=seed,round=r,order=index,method=m,
                             pattern=p,pi="".join(map(str,permutation(p))),us=us,repeat=REPEAT,
                             max_abs=x,rel_l2=y,cosine=z,passed=1,**telemetry,
                             plan_hash=stats[m]["plan_hash"],nblocks=BLOCKS))
    return rows


def run(args):
    bench.torch=torch
    bench.checkpoint=checkpoint
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    out=ROOT/"runs"/args.name
    (out/"chunks").mkdir(parents=True,exist_ok=True)
    tiles=[513,517] if args.smoke else TILES
    seeds=SEEDS[:1] if args.smoke else SEEDS
    rounds=2 if args.smoke else 15
    kernels,localize=build()
    sources=[Path(__file__),ROOT/"scan"/"bench.py",ROOT/"schedule.py",ROOT/"thermal.py",
             *(ROOT/"kernel"/x for x in ("decode.cu","build.py","__init__.py"))]
    meta=dict(blocks=BLOCKS,repeat=REPEAT,rounds=rounds,methods=list(METHODS),tiles=tiles,
              patterns={p:permutation(p).tolist() for p in PATTERNS},seeds=seeds,
              expected_chunks=len(tiles)*len(seeds),gpu=torch.cuda.get_device_name(),
              torch=str(torch.__version__),cuda=torch.version.cuda,kernel=kernels.info,
              source_hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in sources})
    path=out/"meta.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8"))!=meta:
        raise RuntimeError("Choose another output name for changed configuration")
    bench.atomic_json(path,meta)
    start=time.monotonic()
    jobs=0
    for seed in seeds:
        checkpoint()
        qkv=bench.random_input(65536,seed)
        order=tiles.copy()
        random.Random(seed).shuffle(order)
        for t in order:
            path=out/"chunks"/f"tile{t:05d}_{seed}.csv"
            if path.exists(): continue
            checkpoint()
            rows=measure(kernels,localize,qkv,t,seed,rounds,jobs==0)
            bench.atomic_csv(path,rows)
            jobs+=1
            print(f"{jobs} T={t} seed={seed} elapsed={time.monotonic()-start:.2f}s",snapshot())
        del qkv
    bench.atomic_json(out/"complete.json",dict(chunks=meta["expected_chunks"],
                                               elapsed_this_process=time.monotonic()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",default="period_control")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--cpu-test",action="store_true")
    args=parser.parse_args()
    if args.cpu_test:
        cpu_test()
    elif not os.environ.get("QWEN_BUDGET"):
        raise SystemExit("Use guard.py")
    else:
        if not args.name or Path(args.name).name!=args.name: parser.error("Invalid name")
        with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
            run(args)

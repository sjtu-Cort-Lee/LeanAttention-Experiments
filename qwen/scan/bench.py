"""Continuous BF16 GQA scan and paired, per-layer Qwen QKV replay."""
import argparse, csv, hashlib, json, math, os, random, sys, time
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
TILE = 64
CUSTOM = {"lean", "align", "balanced", "fi", "lean_sep"}
STATS = ("nblocks","cross_count","partial_count","max_tiles","max_fanin","plan_hash","idle_count")
DEFAULT_METHODS = "lean,align,balanced,fi,fd8"

def custom(m):
    return m in CUSTOM or (m.startswith("fd") and m[2:].isdigit())

def ints(value):
    return sorted(set(map(int, value.split(","))))

def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["scan","compare"])
    parser.add_argument("--name",required=True)
    parser.add_argument("--lo",type=int,default=1024)
    parser.add_argument("--hi",type=int,default=65536)
    parser.add_argument("--step",type=int,default=1)
    parser.add_argument("--lengths",type=ints)
    parser.add_argument("--seeds",type=int,default=1)
    parser.add_argument("--first-seed",type=int,default=7961)
    parser.add_argument("--rounds",type=int,default=3)
    parser.add_argument("--repeat",type=int,default=4)
    parser.add_argument("--blocks",type=int,default=72)
    parser.add_argument("--methods",default=DEFAULT_METHODS)
    parser.add_argument("--qkv",default="qkv")
    parser.add_argument("--stop-after",type=int,default=0)
    parser.add_argument("--warmup",type=float,default=0.5)
    parser.add_argument("--random-only",action="store_true")
    parser.add_argument("--layers",type=ints)
    parser.add_argument("--corpora")
    args = parser.parse_args(argv)
    args.methods = args.methods.split(",")
    if (len(set(args.methods))!=len(args.methods) or args.lo>args.hi or
        min(args.lo,args.step,args.seeds,args.rounds,args.repeat,args.blocks)<=0 or
        (args.lengths and min(args.lengths)<=0) or not args.name or Path(args.name).name!=args.name):
        parser.error("bad configuration")
    if args.phase=="scan" and not all(map(custom,args.methods)):
        parser.error("Only custom dynamic-length methods in scan. Use compare --random-only for fixed lengths.")
    if args.phase=="compare" and args.random_only and not args.lengths:
        parser.error("Specify --lengths with --random-only")
    return args

def chunks(args):
    if args.phase=="scan":
        seq = args.lengths or range(args.lo, args.hi+1, args.step)
        return [(f"tile{t:05d}",list(g),None) for t,g in groupby(seq,lambda n:(n+63)//64)]
    files = []
    if not args.random_only:
        for p in sorted((ROOT/args.qkv).glob("*/*/*.pt")):
            if not p.stem.isdigit() or not p.parent.name.isdigit(): continue
            c,n,h = p.parent.parent.name,int(p.parent.name),int(p.stem)
            if args.lengths and n not in args.lengths: continue
            if args.layers and h not in args.layers: continue
            if args.corpora and c not in args.corpora.split(","): continue
            files.append((f"{c}_{n}_{h}",[n],p))
        if not files: raise ValueError("No QKV files under "+str(ROOT/args.qkv))
    ns = sorted({g[0] for _,g,_ in files}) or args.lengths
    if args.lengths and set(ns)!=set(args.lengths):
        raise ValueError("Missing lengths: "+str(sorted(set(args.lengths)-set(ns))))
    # Each random control is shared across real layers/corpora with the same L.
    return [(f"random_{n}",[n],None) for n in ns]+files

def atomic_json(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding="utf8")
    tmp.replace(path)

def atomic_csv(path,rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def random_input(n,seed):
    g=torch.Generator(device="cuda").manual_seed(seed)
    return tuple(torch.randn(shape,device="cuda",dtype=torch.bfloat16,generator=g)
                 for shape in ((8,256),(2,n,256),(2,n,256)))

def load_input(p,n):
    sample=torch.load(p,map_location="cpu",weights_only=True)
    values=tuple(sample[item] for item in ("q","k","v"))
    c,h=p.parent.parent.name,int(p.stem)
    if (int(sample["length"])!=n or int(sample["layer"])!=h or str(sample["corpus"])!=c or
        [tuple(t.shape) for t in values]!=[(8,256),(2,n,256),(2,n,256)] or
        any(t.dtype!=torch.bfloat16 for t in values)):
        raise ValueError("Invalid QKV shape, dtype or metadata: "+str(p))
    return tuple(t.contiguous().cuda() for t in values),c,h

def reference(q,k,v,n):
    # Compute each head separately, no batched matmul, no KV replication.
    qf,kf,vf=q.float(),k[:,:n].float(),v[:,:n].float()
    heads=[]
    for h in range(8):
        probs=torch.softmax(torch.mv(kf[h//4],qf[h])/16,dim=0)
        heads.append(torch.mv(vf[h//4].T,probs))
    return torch.stack(heads)

def metrics(y,ref):
    a,b=y.float().flatten(),ref.flatten()
    diff=a-b
    return torch.stack((diff.abs().max(), diff.norm()/b.norm().clamp_min(1e-20),
                        torch.nn.functional.cosine_similarity(a,b,dim=0,eps=1e-20)))

def make_callable(method,qkv,n,devlen,kernels,blocks):
    q,k,v=qkv
    if custom(method):
        base="lean" if method=="lean_sep" else method
        splits=None
        if method.startswith("fd"):
            base,splits="fd",int(method[2:])
        plan=make_plan([n],8,64,blocks,base,splits=splits)
        if method=="lean_sep": plan.fused=False
        fn=kernels.prepare(plan)
        stat=plan.stats()
        return (lambda:fn(q,k,v,devlen)),{x:stat[x] for x in STATS},None
    from baseline import attention,describe
    desc=describe(method,q,k,v)
    if not desc["available"]: raise RuntimeError(str(desc))
    return lambda:attention(method,q,k,v),dict.fromkeys(STATS,""),desc

def capture(fn,repeats,stream):
    for _ in range(3): fn()
    stream.synchronize()
    graph=torch.cuda.CUDAGraph()
    # Raw capture avoids torch.cuda.graph's collect/empty_cache between methods.
    graph.capture_begin()
    for _ in range(repeats):
        out=fn()
    graph.capture_end()
    if out.shape!=(8,256): raise ValueError(f"Shape {out.shape}")
    graph.replay()
    return (graph,out,fn)  # fn retains plan/workspace references

def warm(graphs,stream,seconds):
    start=time.perf_counter()
    while time.perf_counter()-start<seconds:
        for _ in range(3):
            for g,_,_ in graphs.values(): g.replay()
        stream.synchronize()
        checkpoint()

def measure(args,name,lengths,seed,qkv,corpus,layer,kernels,blocks,initial):
    stream=torch.cuda.current_stream()
    methods=list(args.methods)
    sample=name+"_"+str(seed)
    rng=random.Random(sample)
    rng.shuffle(methods)
    n=lengths[-1]
    devlen=torch.full((1,),n,device="cuda",dtype=torch.int32)
    stats,graphs,backends={},{},{}
    for m in methods:
        fn,stats[m],desc=make_callable(m,qkv,n,devlen,kernels,blocks)
        if desc is not None: backends[m]=desc
        graphs[m]=capture(fn,args.repeat,stream)
    reference(*qkv,n)
    stream.synchronize()
    if initial: warm(graphs,stream,args.warmup)
    rows=[]
    # Bounded queues keep the guard responsive during long graph replays.
    batchsize=max(1,min(8,96//(args.rounds*len(methods))))
    events=[(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(batchsize*args.rounds*len(methods))]
    for a,b in events: a.record(); b.record()
    stream.synchronize()
    for i in range(0,len(lengths),batchsize):
        before=time.perf_counter()
        checkpoint()
        if time.perf_counter()-before>0.1: warm(graphs,stream,min(.25,args.warmup))
        timings=[]
        errors=[]
        for length in lengths[i:i+batchsize]:
            devlen.fill_(length)
            for r in range(args.rounds):
                rng.shuffle(methods)
                for o,m in enumerate(methods):
                    a,b=events[len(timings)]
                    a.record()
                    graphs[m][0].replay()
                    b.record()
                    timings.append((length,r,o,m,a,b))
            # Check the captured path at this exact, possibly unaligned, length.
            ref=reference(*qkv,length)
            for m in args.methods:
                errors.append(metrics(graphs[m][1],ref))
        vals=torch.stack(errors).reshape(-1,len(methods),3).cpu().tolist()
        telemetry=snapshot()
        for length,r,o,m,a,b in timings:
            us=a.elapsed_time(b)*1000/args.repeat
            x,y,z=vals[length-lengths[i] if not args.lengths and args.step==1 else lengths.index(length)-i][args.methods.index(m)]
            ok=all(map(math.isfinite,[us,x,y,z])) and us>0 and y<=.03 and z>=.999
            row=dict(phase=args.phase,corpus=corpus,layer=layer,length=length,seed=seed,
                     round=r,order=o,method=m,us=us,repeat=args.repeat,**telemetry,
                     max_abs=x,rel_l2=y,cosine=z,passed=int(ok),ref="fp32",dtype="bf16",
                     **stats[m])
            rows.append(row)
            if not ok: raise RuntimeError("Reference check failed: "+str(row))
    return rows,backends

def run(args):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.first_seed)
    out=ROOT/"runs"/args.name
    (out/"chunks").mkdir(parents=True,exist_ok=True)
    kernels=Kernels()
    blocks=min(args.blocks,(kernels.max_blocks//8)*8)
    if blocks<=0: raise ValueError("Insufficient grid capacity")
    tasklist=chunks(args)
    files=[ROOT/"scan"/"bench.py",ROOT/"schedule.py",*sorted((ROOT/"kernel").glob("*.cu")),
           *sorted((ROOT/"kernel").glob("*.py"))]
    if any(not custom(m) for m in args.methods):
        files.append(ROOT/"baseline"/"__init__.py")
    if "flashinfer" in args.methods:
        files.append(ROOT/"baseline"/"fi.dll")
    meta=dict(vars(args),expected_chunks=len(tasklist)*args.seeds,capacity=kernels.max_blocks,
              actual_blocks=blocks,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
              cuda=torch.version.cuda,source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              inputs=[str(p.relative_to(ROOT)) for _,_,p in tasklist if p is not None])
    meta.pop("stop_after")
    metap=out/"meta.json"
    if metap.exists() and json.loads(metap.read_text(encoding="utf8"))!=meta:
        raise ValueError("Configuration changed. Choose a fresh run name.")
    atomic_json(metap,meta)
    backends=out/"backends"
    backends.mkdir(exist_ok=True)
    jobs=[(args.first_seed+s,name,lengths,p)
          for s in range(args.seeds) for name,lengths,p in tasklist
          if not (out/"chunks"/(str(args.first_seed+s)+"_"+name+".csv")).is_file()]
    print(f"Total {meta['expected_chunks']} pending {len(jobs)}, capacity {kernels.max_blocks}, P={blocks}",flush=True)
    start=time.perf_counter()
    active=None
    for j,(seed,name,lengths,p) in enumerate(jobs,1):
        checkpoint()
        stem=f"{seed}_{name}"
        if args.phase=="scan":
            if active!=seed:
                shared=random_input(max(tasklist[-1][1]),seed)
                active=seed
            qkv,c,h=shared,"random",-1
        elif p:
            qkv,c,h=load_input(p,lengths[0])
        else:
            qkv,c,h=random_input(lengths[0],seed),"random",-1
        rows,desc=measure(args,name,lengths,seed,qkv,c,h,kernels,blocks,j==1)
        if desc: atomic_json(backends/(stem+".json"),desc)
        atomic_csv(out/"chunks"/(stem+".csv"),rows)
        if j<=3 or j%10==0 or j==len(jobs):
            dt=time.perf_counter()-start
            print(f"{j}/{len(jobs)} {stem} t={dt:.2f}s ETA={dt/j*(len(jobs)-j):.2f}s {snapshot()}",flush=True)
        if args.stop_after and j>=args.stop_after and j<len(jobs): return
    atomic_json(out/"complete.json",dict(chunks=meta["expected_chunks"],elapsed_this_process=time.perf_counter()-start))

if __name__=="__main__":
    args=parse()
    if not os.environ.get("QWEN_BUDGET"): raise SystemExit("Use guard.py")
    import torch
    from thermal import checkpoint,snapshot
    from schedule import make_plan
    from kernel import Kernels
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run(args)

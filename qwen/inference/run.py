"""Fixed-path and free-running benchmark with one-tile plan reuse."""
from pathlib import Path
import csv, json, time, hashlib, struct
import torch
from .engine import Session, Decoder, WEIGHTS
from corpus import get_ids
from thermal import checkpoint, snapshot
from baseline import attention, NAMES
from schedule import make_plan
from kernel import Kernels

def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I",*ids)).hexdigest()

def write(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    tmp.replace(path)

def plans(args,kernels,method):
    t=time.perf_counter()
    if method in NAMES:
        def fn(q,k,v,L):
            return attention(method,q,k[:,:L],v[:,:L])
        return [fn]*args.steps,0.,0
    lookup={}
    for L in range(args.prompt+1,args.prompt+args.steps+1):
        tile=(L-1)//64
        if tile not in lookup:
            p=make_plan([L],8,64,min(args.blocks,kernels.max_blocks,8*(tile+1)),method)
            lookup[tile]=kernels.prepare(p)
    torch.cuda.current_stream().synchronize()
    elapsed=(time.perf_counter()-t)*1000
    return [lookup[(args.prompt+i)//64] for i in range(args.steps)],elapsed,len(lookup)

def reset(d,first):
    d.s.restore()
    d.token.copy_(first.reshape_as(d.token))

def trajectory(d,first,n,path,signature):
    if path.exists():
        obj=json.loads(path.read_text())
        assert obj["prompt_hash"]==signature and len(obj["ids"])==n
        return torch.tensor(obj["ids"],device="cuda",dtype=torch.long)
    reset(d,first)
    targets=torch.empty(n,device="cuda",dtype=torch.long)
    for i in range(n):
        targets[i:i+1].copy_(d.token.view(-1))
        d.step(None)
        if (i+1)%64==0:
            torch.cuda.current_stream().synchronize()
            checkpoint()
    write(path,dict(prompt_hash=signature,ids=targets.tolist(),backend="sdpa_grouped"))
    return targets

def event():
    return torch.cuda.Event(enable_timing=True)

def bench(args,d,first,targets,fn,audit=None):
    warm=min(8,args.steps)
    for _ in range(2):
        reset(d,first)
        for i in range(warm):
            d.step(fn[i],forced=targets[i:i+1].view(1,1) if audit is not None else None)
    torch.cuda.synchronize()
    checkpoint()
    reset(d,first)
    if audit is not None:
        audit.restore()
    n=args.steps
    preds=torch.empty(n,dtype=torch.long,device="cuda")
    starts=[event() for _ in range(65)]
    evs=[[event() for _ in range(12)] for i in range(64)] if args.diagnose else None
    for e in starts:
        e.record()
    if evs:
        for es in evs:
            for e in es:
                e.record()
    torch.cuda.current_stream().synchronize()
    ms,attn,telemetry,logits=[],[],[],[]
    elapsed=0.
    for a in range(0,n,64):
        state=checkpoint()
        b=min(n,a+64)
        if audit is not None:
            audit.before(a,b,state)
        mark=time.perf_counter()
        starts[0].record()
        for j,i in enumerate(range(a,b)):
            pred,y=d.step(fn[i],evs[j] if evs else None,
                          None if targets is None else targets[i:i+1].view(1,1))
            preds[i:i+1].copy_(pred.reshape(-1))
            starts[j+1].record()
        starts[b-a].synchronize()
        elapsed+=time.perf_counter()-mark
        ms.extend(starts[i].elapsed_time(starts[i+1]) for i in range(b-a))
        if evs:
            attn.extend(sum(es[k].elapsed_time(es[k+1]) for k in range(0,12,2)) for es in evs[:b-a])
        else:
            attn.extend([""]*(b-a))
        telemetry.extend([snapshot()]*(b-a))
        if not y.isfinite().all():
            raise RuntimeError(f"nonfinite logits at step {b}")
        vals,ids=y.flatten().topk(5)
        logits.append(dict(step=b,top5=ids.tolist(),values=vals.tolist()))
        if b%1024==0:
            print("tokens",b,"ms",sum(ms[-1024:])/1024,telemetry[-1])
    pred_ids=preds.tolist()
    fed=targets.tolist() if targets is not None else [int(first.item()),*pred_ids[:-1]]
    return fed,pred_ids,ms,attn,telemetry,logits,elapsed

def run(model,args):
    root=Path("runs/inference")/args.tag
    root.mkdir(exist_ok=True,parents=True)
    base=f"{args.corpus}_{args.prompt}_{args.steps}_{args.mode}_{args.repeat}"
    def dest(m):
        return root/f"{base}_{m}"
    methods=[m for m in args.methods if not (dest(m)/"summary.json").exists()]
    if not methods: return
    prompt=get_ids(args.corpus,args.prompt)
    s=Session(model,args.prompt+args.steps)
    t=time.perf_counter()
    logits=s.prefill(prompt,args.chunk,checkpoint)
    assert logits.isfinite().all()
    first=logits.argmax(-1)
    print("prefill",time.perf_counter()-t,"first",first.item(),snapshot())
    d=Decoder(s,first,not args.eager)
    kernels=Kernels() if any(m not in NAMES for m in methods) else None
    print("graphs ready",checkpoint())
    signature=digest(prompt)
    targets=trajectory(d,first,args.steps,root/f"{base}_trajectory.json",signature) if args.mode=="replay" else None
    if targets is not None:
        assert targets[0].item()==first.item()
    for method in methods:
        folder=dest(method)
        folder.mkdir(parents=True,exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        fn,plan_ms,num_plans=plans(args,kernels,method)
        print(method,"plans",num_plans,plan_ms)
        fed,pred_ids,ms,attn,telemetry,samples,elapsed=bench(args,d,first,targets,fn)
        del fn
        info=dict(tag=args.tag,corpus=args.corpus,prompt=args.prompt,steps=args.steps,
                  mode=args.mode,repeat=args.repeat,method=method)
        with (folder/"tokens.csv").open("w",newline="",encoding="utf8") as fp:
            for i,tok in enumerate(fed):
                rec=dict(**info,step=i+1,kv_length=args.prompt+i+1,token=tok,prediction=pred_ids[i],
                         ms=ms[i],attn_ms=attn[i],**telemetry[i])
                if i==0:
                    w=csv.DictWriter(fp,fieldnames=list(rec))
                    w.writeheader()
                w.writerow(rec)
        eos=model.config.eos_token_id
        first_eos=next((i for i,tok in enumerate([fed[0],*pred_ids]) if tok==eos),None)
        summary=dict(**info,success=True,prompt_hash=signature,input_hash=digest(prompt+fed),
                     predicted_hash=digest(pred_ids),first_eos_step=first_eos,methods=args.methods,
                     peak_bytes=torch.cuda.max_memory_allocated(),wall_s=elapsed,graphs=not args.eager,
                     blocks=args.blocks,plan_ms=plan_ms,num_plans=num_plans,diagnose=args.diagnose,
                     event_tps=args.steps*1000/sum(ms),wall_tps=args.steps/elapsed)
        if args.mode=="free":
            from tokenizers import Tokenizer
            tok=Tokenizer.from_file(str(WEIGHTS/"tokenizer.json"))
            (folder/"continuation.txt").write_text(tok.decode([fed[0],*pred_ids],skip_special_tokens=False),
                                                encoding="utf8")
        write(folder/"logits.json",samples)
        write(folder/"summary.json",summary)
        print(summary)

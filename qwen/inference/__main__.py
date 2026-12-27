"""Guarded evaluation entry point. Run in qwen via guard.py."""
import os, csv, time, json, hashlib, argparse, struct
from pathlib import Path
import torch
from .engine import Session, Decoder, load, WEIGHTS, FULL
from thermal import checkpoint, snapshot
from corpus import get_ids
from baseline import attention, NAMES
from schedule import make_plan
from kernel import Kernels

def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)

def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I",*ids)).hexdigest()

def delta(ref,out):
    a,b=ref.float().flatten(),out.float().flatten()
    assert a.isfinite().all() and b.isfinite().all()
    return dict(max_abs=(b-a).abs().max().item(),cosine=torch.cosine_similarity(a,b,dim=0).item(),
                same_top1=bool(a.argmax()==b.argmax()))

def smoke(model,graphs):
    ids=get_ids("zh",145)
    x=torch.tensor([ids],device="cuda")
    native=model(x[:,:132],use_cache=True,logits_to_keep=1)
    s=Session(model,180)
    y=s.prefill(ids[:132],64,checkpoint)
    result={"prefill":delta(native.logits,y),"steps":[],"graphs":graphs}
    print("prefill",result["prefill"])
    d=Decoder(s,x[:,132:133],graphs)
    for i in range(132,len(ids)):
        native=model(x[:,i:i+1],past_key_values=native.past_key_values,use_cache=True)
        y=d.step(None,forced=x[:,i:i+1])[1]
        result["steps"].append(delta(native.logits,y))
    # Same prefilled state, single-token eager vs graph. Compare each step.
    s.restore()
    simple=Decoder(s,x[:,132:133],False)
    refs=[simple.step(None,forced=x[:,i:i+1])[1].clone() for i in range(132,len(ids))]
    s.restore()
    checks=[delta(r,d.step(None,forced=x[:,i:i+1])[1]) for i,r in enumerate(refs,132)]
    result["graph_against_eager"]=checks
    print(result)
    if min(z["cosine"] for z in [result["prefill"],*result["steps"]])<0.98:
        raise RuntimeError("Check chunked path against native logits")
    if min(z["cosine"] for z in checks)<0.99999:
        raise RuntimeError("Check graph path")
    dest=Path("runs/inference")
    dest.mkdir(parents=True,exist_ok=True)
    write(dest/("smoke.json" if graphs else "smoke_eager.json"),result)

def extract(model,args):
    source=get_ids(args.corpus,max(args.lengths))
    s=Session(model,len(source))
    root=Path("qkv")/args.corpus
    def complete(n):
        return ((root/str(n)/"complete.json").exists()
                and all((root/str(n)/f"{i}.pt").exists() for i in FULL))
    remaining=[n for n in args.lengths if not complete(n)]
    if not remaining:
        return
    for n in sorted(set(args.lengths)):
        if n>max(remaining):
            break
        path=root/str(n)
        path.mkdir(parents=True,exist_ok=True)
        def save(i,q,k,v):
            def cpu(t):
                assert torch.isfinite(t).all()
                return t.to("cpu",memory_format=torch.contiguous_format)
            assert k.size(1)==n
            f=path/f"{i}.pt"
            tmp=f.with_suffix(".tmp")
            torch.save(dict(layer=i,corpus=args.corpus,length=n,q=cpu(q),k=cpu(k),v=cpu(v)),tmp)
            tmp.replace(f)
        # Reconstruct the earlier cache boundaries on resume. A different chunk
        # partition of the prefix can produce slightly different BF16 values.
        resume=complete(n)
        t=time.monotonic()
        # Run the last input position as a single token, with the previous cache.
        if s.pos<n-1:
            s.prefill(source[s.pos:n-1],args.chunk,checkpoint)
        y=s.prefill([source[n-1]],args.chunk,checkpoint,None if resume else save)
        assert y.isfinite().all()
        if resume:
            continue
        row=dict(length=n,corpus=args.corpus,layers=FULL,prompt_hash=digest(source[:n]),
                 elapsed_s=time.monotonic()-t,**snapshot())
        write(path/"complete.json",row)
        print(row)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["smoke","extract","run","replay"])
    p.add_argument("--rounds",default="0,1",help="ordered replay rounds, e.g. 0,1 or 2,3")
    p.add_argument("--orders",help="optional semicolon-separated per-round method lists")
    p.add_argument("--trajectory",type=Path,help="existing grouped SDPA trajectory (read only)")
    p.add_argument("--reference-summary",type=Path,help="grouped SDPA summary used to verify input_hash")
    p.add_argument("--tag",default="pilot")
    p.add_argument("--corpus",default="zh")
    p.add_argument("--chunk",default=2048,type=int)
    p.add_argument("--prompt",default=512,type=int)
    p.add_argument("--steps",default=128,type=int)
    p.add_argument("--repeat",default=0,type=int)
    p.add_argument("--methods",default="sdpa_grouped,lean,balanced")
    p.add_argument("--blocks",default=72,type=int)
    p.add_argument("--mode",default="replay",choices=["replay","free"])
    p.add_argument("--diagnose",action="store_true")
    p.add_argument("--eager",action="store_true")
    p.add_argument("--lengths",default="1024,2048,4096,8192,16384,32768,65536")
    args=p.parse_args()
    if not os.getenv("QWEN_BUDGET"):
        raise RuntimeError("use guard.py -m inference")
    args.lengths=list(map(int,args.lengths.split(",")))
    args.methods=args.methods.split(",")
    print(vars(args))
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        model=load()
        print("loaded",sum(p.numel() for p in model.parameters()),checkpoint())
        if args.action=="smoke":
            smoke(model,not args.eager)
        elif args.action=="extract":
            extract(model,args)
        elif args.action=="replay":
            from .replay import replay
            replay(model,args)
        else:
            from .run import run
            run(model,args)
        torch.cuda.synchronize()

if __name__=="__main__":
    main()

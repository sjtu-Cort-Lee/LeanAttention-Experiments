from . import attention,describe,NAMES
import torch,json,sys

@torch.inference_mode()
def test(device="cpu"):
    torch.manual_seed(1745)
    for dt in (torch.bfloat16,torch.float16):
        for n in ([17,257,4097,65536] if device=="cuda" else [17,257]):
            q=torch.randn(8,256,dtype=dt,device=device)
            k,v=[torch.randn(2,n+33,256,dtype=dt,device=device)[:,:n] for _ in range(2)]
            qt=q.reshape(2,4,256).double()
            ref=torch.bmm(torch.softmax(qt@k.double().mT / 16,-1),v.double()).view(8,256)
            for name in NAMES:
                if device=="cpu" and name not in ("eager","sdpa","sdpa_grouped"):
                    continue
                d=describe(name,q,k,v)
                if d["available"]:
                    y=attention(name,q,k,v)
                    if device=="cuda":
                        stream=torch.cuda.current_stream()
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g,stream=stream):
                            z=attention(name,q,k,v)
                        z.fill_(float("nan"))
                        g.replay()
                        d["graph_diff"]=(z-y).abs().max().item()
                        assert d["graph_diff"]==0,d
                    diff=y.double()-ref
                    d.update(max_err=diff.abs().max().item(),relative=(diff.norm()/ref.norm()).item())
                    assert d["relative"]<0.025,d
                print(json.dumps(dict(n=n,dtype=str(dt),**d)),flush=True)
                if name in ("eager","sdpa","sdpa_grouped","flashinfer"):
                    assert d["available"],d

if __name__=="__main__":
    if "--cuda" in sys.argv:
        with torch.cuda.stream(torch.cuda.Stream()):
            test("cuda")
    else:
        test()

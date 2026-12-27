"""Check aliasing, tails, graph length updates and BF16 arithmetic."""
import csv, json, math, os
from pathlib import Path
from thermal import checkpoint
import torch, numpy as np
from kernel import Kernels
from schedule import make_plan

def validate(out):
    checkpoint()
    kernels=Kernels()
    g=torch.Generator(device='cuda').manual_seed(2601)
    torch.set_grad_enabled(False)
    powers=sorted({min(72, kernels.max_blocks//8*8),kernels.max_blocks//8*8})
    print('safe caps',powers)
    out.mkdir(exist_ok=False,parents=True)
    (out/'kernel.json').write_text(json.dumps(kernels.info,indent=2),encoding='utf8')
    with (out/'check.csv').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['blocks','method','length','max_abs','rmse','relative_l2','reference_rounding'])
        stream=torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for lmax in [64,576,1024,1088,3072,3136,32768,65536,73728]:
                checkpoint()
                q,k,v=[torch.randn(*s,device='cuda',dtype=torch.bfloat16,generator=g) for s in [(8,256),(2,lmax+5,256),(2,lmax+5,256)]]
                dl=torch.tensor([lmax],dtype=torch.int32,device='cuda')
                # Sentinel rows catch any accidental use of padded rows.
                k[:,lmax:]=float('nan')
                v[:,lmax:]=float('nan')
                lengths=[lmax,lmax-1,lmax-63]
                refs={}
                qc,kc,vc=[a.float().cpu().numpy().astype(np.float64) for a in (q,k,v)]
                for n in lengths:
                    rows=[]
                    for head in range(8):
                        scores=kc[head//4,:n]@qc[head]/16
                        probs=np.exp(scores-scores.max())
                        rows.append((probs@vc[head//4,:n])/probs.sum())
                    refs[n]=torch.tensor(np.array(rows),device='cuda')
                del qc,kc,vc
                for p in powers:
                    for m in ('lean','align','balanced','fd','fi'):
                        plan=make_plan([lmax],8,64,p,m,splits=8 if m=='fd' else None)
                        fn=kernels.prepare(plan)
                        y=fn(q,k,v,lmax)
                        stream.synchronize()
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=stream):
                            for _ in range(2): y=fn(q,k,v,dl)
                        for n in lengths:
                            dl.fill_(n)
                            y.fill_(float('nan'))
                            graph.replay()
                            r=refs[n]
                            d=y.reshape(8,256).double()-r
                            a=d.abs().max().item()
                            e=d.square().mean().sqrt().item()
                            ratio=(d.norm()/r.norm()).item()
                            rnd=(r-r.bfloat16().double()).abs().max().item()
                            writer.writerow([p,m,n,a,e,ratio,rnd])
                            if not (math.isfinite(a) and ratio<.005 and a<=.004*r.abs().max().item()+1e-4):
                                raise RuntimeError((p,m,n,a,e,ratio,rnd))
                fp.flush()
                print('pass', lmax)
if __name__=='__main__':
    import sys
    validate(Path('checks')/sys.argv[1])

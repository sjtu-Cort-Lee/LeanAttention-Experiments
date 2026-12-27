"""Independent CPU float64 cross-checks, plus a stagewise diagnostic of batched matmul."""
from pathlib import Path
import csv, os
import numpy as np
from thermal import checkpoint
import torch
from baseline import attention

torch.backends.cuda.matmul.allow_tf32=False
def reference(q,k,v,n):
    rows=[]
    for h in range(8):
        scores=k[h//4,:n]@q[h]/16
        probs=np.exp(scores-scores.max())
        rows.append((probs@v[h//4,:n])/probs.sum())
    return np.array(rows)
def test(n,fp):
    checkpoint()
    torch.manual_seed(2601)
    cap=(n+63)//64*64+5
    q,k,v=[torch.randn(*s,device='cuda',dtype=torch.bfloat16) for s in [(8,256),(2,cap,256),(2,cap,256)]]
    cpu=reference(*[a.float().cpu().numpy().astype(np.float64) for a in (q,k,v)],n)
    gpu=torch.tensor(cpu,device='cuda')
    qf,kf,vf=q.float(),k[:,:n].float(),v[:,:n].float()
    ys=[]
    for h in range(8):
        probs=torch.softmax(torch.mv(kf[h//4],qf[h])/16,dim=0)
        ys.append(torch.mv(vf[h//4].T,probs))
    xs={'mv32':torch.stack(ys)}
    for method in ('sdpa','sdpa_grouped','flashinfer','flash_attn','eager'):
        xs[method]=attention(method,q,k[:,:n].contiguous(),v[:,:n].contiguous())
    for m,y in xs.items():
        d=y.reshape(8,256).double()-gpu
        err=d.abs().max().item()
        rel=(d.norm()/gpu.norm()).item()
        fp.writerow([n,m,err,rel])
        if not rel<(.0001 if m=='mv32' else .03): raise ValueError((n,m,err,rel))
    if n>2048: return
    qd,kd,vd=q.double(),k[:,:n].double(),v[:,:n].double()
    score=qd.reshape(2,4,256)@kd.transpose(1,2)/16
    prob=torch.softmax(score,dim=-1)
    bmm=prob@vd
    explicit_score=(qd.reshape(2,4,1,256)*kd[:,None,:,:]).sum(-1)/16
    tmp=score-score.amax(-1,keepdim=True)
    explicit_prob=tmp.exp()/tmp.exp().sum(-1,keepdim=True)
    explicit_y=(prob[:,:,:,None]*vd[:,None,:,:]).sum(-2)
    checks=[(score,explicit_score),(prob,explicit_prob),(bmm,explicit_y),(bmm,gpu.reshape_as(bmm))]
    print(n,'FP64 max error: score/softmax/output/final',*[round((a-b).abs().max().item(),10) for a,b in checks])
if __name__=='__main__':
    Path('checks').mkdir(exist_ok=True)
    with open('checks/references.csv','w',newline='') as out:
        fp=csv.writer(out)
        fp.writerow(['length','method','max_abs','relative_l2'])
        for n in [512,513,514,515,575,576,1024,1025,1031,2047,2048,3071,3072,3073,16384,65535,65536]:
            test(n,fp)

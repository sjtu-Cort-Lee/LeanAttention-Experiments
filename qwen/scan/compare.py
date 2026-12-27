"""Bound the lifetime of each graph batch; track memory outside CUDA timings."""
from pathlib import Path
import gc,hashlib,json,os
import torch
from . import bench
from thermal import checkpoint,snapshot
from schedule import make_plan
from kernel import Kernels

def memory():
    return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                free=torch.cuda.mem_get_info()[0],peak=torch.cuda.max_memory_allocated())
def release():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return memory()
def main():
    if not os.getenv('QWEN_BUDGET'): raise SystemExit('Use guard.py')
    args=bench.parse()
    if args.phase!='compare': raise ValueError('Use compare mode')
    out=bench.ROOT/'runs'/args.name/'memory'
    out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),bench.ROOT/'baseline'/'__init__.py',bench.ROOT/'baseline'/'fi.dll',bench.ROOT/'baseline'/'fa.dll']
    hashes={str(p.relative_to(bench.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    signature=out/'hashes.json'
    if signature.exists() and json.loads(signature.read_text())!=hashes: raise RuntimeError('Driver changed')
    bench.atomic_json(signature,hashes)
    measure=bench.measure
    def sample(args,name,lengths,seed,qkv,corpus,layer,kernels,blocks,initial):
        stem=f'{seed}_{name}'
        release()
        torch.cuda.reset_peak_memory_stats()
        before=memory()
        rows,backends=measure(args,name,lengths,seed,qkv,corpus,layer,kernels,blocks,initial)
        after=memory()
        clean=release()
        values=dict(before=before,after=after,clean=clean)
        bench.atomic_json(out/(stem+'.json'),values)
        if clean['allocated']>before['allocated']+64*1024**2:
            raise RuntimeError('GPU graph memory still live '+str(values))
        return rows,backends
    bench.torch,bench.Kernels,bench.make_plan=torch,Kernels,make_plan
    bench.checkpoint,bench.snapshot=checkpoint,snapshot
    bench.measure=sample
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        bench.run(args)
if __name__=='__main__':
    main()

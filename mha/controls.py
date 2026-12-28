"""Controlled measurements. Shares all measurement and validation code with benchmark.py."""
import time
import numpy as np

def shapes(mode):
    if mode=='fanin': return [(8,[3072],216)]
    if mode=='near': return [(8,[n],216) for n in range(2816,3329,64)]
    if mode=='neartrace': return [(8,[n],216) for n in [3008,3072,3136]]
    if mode=='cache': return [(8,[4096],216)]
    if mode=='refined':
        return [(h,[n],216) for h in [8,12,16,32] for n in [3072,6144,12288,24576,49152]]
    if mode=='edge':
        return [(h,[n+d],216) for h,n in [(32,1856),(36,7488),(54,8128)] for d in [-64,0,64]]
    if mode=='ragged':
        return [(8,l,p) for l in [[8192]*4,[4096,4096,8192,16384],[1024,2048,4096,25600],
                 [1024,1024,1024,29696]] for p in [48,216]]
    scan=[(8,[4096],p) for p in range(24,217,24)]
    if mode=='scan': return scan
    if mode=='trace':
        return scan+[(h,[n],216) for h,n in [(32,1856),(36,7488),(54,8128),(8,16384)]]
    raise ValueError(mode)

def run(b,args,cases):
    start=time.monotonic()
    phase='diag' if args.mode in ('trace','neartrace') else 'main'
    methods=b.METHODS[:4]
    if args.mode in ('near','neartrace'): methods=['lean','align','refined']
    if args.mode=='fanin': methods=['fan48','fan41','fan34','fan27','fan27short']
    if args.mode=='refined': methods+=['refined']
    if args.mode=='cache': methods=b.METHODS+['fd1','fd32','fd16']
    if args.mode=='scan': methods+=['lean_sep']
    if args.mode=='ragged': methods=['lean','lean_sep','fi']
    for h,l,p in cases:
        sid=b.shape_name(h,l)
        if args.mode not in ('edge','cache','refined','near','neartrace','fanin'): sid+=f'_P{p}'
        if p>b.kernels.max_blocks: raise ValueError('Grid too large')
        plans=b.plans_for(phase,sid,h,l,p,methods)
        for m,plan in plans.items():
            np.savez(b.out/f'{sid}_{m}.npz',tasks=plan.tasks,cta_offsets=plan.cta_offsets,
                     head_offsets=plan.head_offsets)
        print(sid,p,time.monotonic()-start)
        for seed in b.SEEDS[:args.seeds]:
            b.measure_seed(phase,sid,h,l,plans,seed,args.rounds,phase=='diag')
        b.torch.cuda.empty_cache()
    b.save(b.out/'complete.json',dict(elapsed_s=time.monotonic()-start))

"""Run via budget.py in the active CUDA environment. Data are written incrementally."""
import argparse, csv, ctypes as C, hashlib, json, os, random, statistics, sys, time
from pathlib import Path
if not os.getenv('GPU_ABSOLUTE_DEADLINE'):
    raise SystemExit('Run budget.py, which enforces the time limit.')
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
def check():
    if (HERE.parent/'STOP').exists() or time.monotonic()>=float(os.environ['GPU_ABSOLUTE_DEADLINE']):
        raise SystemExit('Stopped')

class Telemetry:
    def __init__(self):
        self.lib=C.WinDLL('nvml.dll')
        self.dev=C.c_void_p()
        for result in (self.lib.nvmlInit_v2(),self.lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.dev))):
            if result: raise RuntimeError('NVML error %d'%result)
        ver=C.create_string_buffer(96)
        self.lib.nvmlSystemGetDriverVersion(ver,len(ver))
        self.driver=ver.value.decode()
    def read(self,func,*args):
        value=C.c_uint()
        if getattr(self.lib,'nvmlDeviceGet'+func)(self.dev,*args,C.byref(value)):
            return float('nan')
        return value.value
    def snapshot(self):
        row=dict(temp_c=self.read('Temperature',0),clock_mhz=self.read('ClockInfo',1),power_w=self.read('PowerUsage')/1000)
        if row['temp_c']>=87: raise SystemExit('Temperature limit')
        return row

def save(filename,data):
    filename.write_text(json.dumps(data,indent=2),encoding='utf-8')

def row(name, **data):
    p=out/(name+'.csv')
    new=not p.exists()
    with p.open('a',encoding='utf8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(data))
        if new: writer.writeheader()
        writer.writerow(data)

def environment():
    global mon
    mon=Telemetry()
    files=[f for f in [*HERE.glob('*.py'),*HERE.glob('kernel/*.py'),*HERE.glob('kernel/*.cu')] if f.is_file()]
    data=dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda,driver=mon.driver,
        gpu=str(torch.cuda.get_device_properties(0)),free_bytes=torch.cuda.mem_get_info()[0],telemetry=mon.snapshot(),
        sha256={str(f.relative_to(HERE)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    print(data)
    return data

if __name__=='__main__' and sys.argv[1:]==['probe']:
    environment()
    raise SystemExit()

from kernel import Kernels
from schedule import make_plan

SEEDS=[1301,1302,1303,1304,1305]
TUNE_SEED=9041
METHODS=['lean','align','host','both','fi','lean_sep']
TILE=64
D=128
FD_SPLITS=[1,2,4,8,16,32,64]
def build(method,lengths,heads,blocks):
    if method.startswith('fan'):
        from fanin import make_fanin_plan
        return make_fanin_plan(lengths,heads,TILE,blocks,method)
    if method.startswith('lean') and method[4:].isdigit():
        return make_plan(lengths,heads,TILE,int(method[4:]),'lean')
    if method=='refined':
        from refined import make_refined_plan
        return make_refined_plan(lengths,heads,TILE,blocks)
    name,splits=method,None
    if method.startswith('fd'):
        name,splits='fd',int(method[2:])
    if method=='lean_sep': name='lean'
    p=make_plan(lengths,heads,TILE,blocks,name,splits=splits)
    if method=='lean_sep': p.fused=False
    return p

def plans_for(phase,shape_id,heads,lengths,blocks,methods):
    plans={}
    for m in methods:
        durations=[]
        plan=build(m,lengths,heads,blocks)
        for i in range(5):
            tic=time.perf_counter_ns()
            plan=build(m,lengths,heads,blocks)
            durations.append((time.perf_counter_ns()-tic)*.001)
        plans[m]=plan
        actual_cap=plan.blocks if m.startswith('lean') and m[4:].isdigit() else blocks
        entry=dict(phase=phase,shape_id=shape_id,method=m,heads=heads,lengths=json.dumps(lengths),
                   plan_us=statistics.median(durations),capacity=actual_cap)
        stats=plan.stats()
        entry.update({k:v for k,v in stats.items() if k not in entry})
        row('plans',**entry)
    return plans

def inputs(heads,lengths,seed):
    rng=torch.Generator(device='cuda').manual_seed(seed)
    rows=heads*sum(lengths)
    q,k,v=[torch.randn(n,D,device='cuda',generator=rng,dtype=torch.float16) for n in (heads*len(lengths),rows,rows)]
    refs=[]
    lo=0
    for h,n in enumerate(lengths*heads):
        hi=lo+n
        probs=torch.softmax((k[lo:hi].double()@q[h].double())/D**.5,dim=0)
        refs.append(probs@v[lo:hi].double())
        lo=hi
    return q,k,v,torch.stack(refs)

def verify(phase,shape_id,m,seed,y,ref):
    delta=y.double()-ref
    mx=delta.abs().max().item()
    rmse=delta.square().mean().sqrt().item()
    ok=mx<=1.e-4 and rmse<=1.e-5
    row('correctness',phase=phase,shape_id=shape_id,method=m,seed=seed,max_abs=mx,rmse=rmse,passed=ok)
    if not ok: raise RuntimeError(f'{shape_id} {m} {seed} {mx} {rmse}')

def measure_seed(phase,shape_id,heads,lengths,plans,seed,rounds,diagnostic=False):
    check()
    q,k,v,ref=inputs(heads,lengths,seed)
    copies=8 if CACHE_MODE else 1
    buffers=[(q,k,v)] + [(q.clone(),k.clone(),v.clone()) for _ in range(copies-1)]
    stream=torch.cuda.current_stream()
    methods=list(plans)
    rng=random.Random(str((phase,shape_id,seed)))
    rng.shuffle(methods)
    graphs={}
    # About 1 GiB KV reads per sample, clamped to keep tiny and large cases manageable.
    repeats=max(4,min(64,(1<<30)//(heads*sum(lengths)*4*D)))
    for m in methods:
        p=plans[m]
        launches=[kernels.prepare(a,b,c,p.tasks,p.cta_offsets,p.head_offsets,fused=p.fused,diagnostic=diagnostic)
                  for a,b,c in buffers]
        for fn in launches: y=fn()
        stream.synchronize()
        if diagnostic:
            verify(phase,shape_id,m,seed,y,ref)
            graphs[m]=fn
            continue
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            ys=[None]*copies
            for i in range(repeats):
                ys[i%copies]=launches[i%copies]()
        for y in ys: y.fill_(float('nan'))
        for _ in range(2): graph.replay()
        if copies>1: assert all(torch.equal(y,ys[0]) for y in ys[1:])
        verify(phase,shape_id,m,seed,ys[0],ref)
        graphs[m]=(graph,launches,ys)
    if SEED_WARMUP:
        start=time.monotonic()
        cycles=0
        while True:
            check()
            for m in methods:
                if diagnostic: graphs[m]()
                else: graphs[m][0].replay()
            cycles+=1
            stream.synchronize()
            dt=time.monotonic()-start
            if dt>=SEED_WARMUP:
                telemetry=mon.snapshot()
                if telemetry['clock_mhz']>=2400: break
                if dt>SEED_WARMUP+8: raise RuntimeError('Clock below 2400 MHz')
        row('seed_warmup',phase=phase,shape_id=shape_id,seed=seed,
            seconds=dt,cycles=cycles,**telemetry)
    # Warm the event objects before the first recorded sample.
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    begin.record()
    end.record()
    end.synchronize()
    values={m:[] for m in methods}
    for i in range(rounds):
        check()
        rng.shuffle(methods)
        for j,m in enumerate(methods):
            if diagnostic:
                fn=graphs[m]
                fn()
                trace=fn.trace.cpu().numpy()
                np.save(out/f'{shape_id}_{m}_{seed}_{i}.npy',trace)
                mon.snapshot()
                continue
            graph,fn,y=graphs[m]
            begin.record()
            graph.replay()
            end.record()
            end.synchronize()
            us=begin.elapsed_time(end)*1000/repeats
            if not us>0: raise RuntimeError('Invalid CUDA duration')
            values[m].append(us)
            row('timings',phase=phase,shape_id=shape_id,seed=seed,round=i,method=m,
                latency_us=us,order=j,repeats=repeats,**mon.snapshot())
    return values

def shape_name(heads,lengths):
    return f'H{heads}_L'+'-'.join(map(str,lengths))

def run(args,cases,winners):
    start=time.monotonic()
    grid={}
    for heads,lengths in cases:
        sid=shape_name(heads,lengths)
        phase=args.mode
        cap=min(args.cap or kernels.max_blocks,heads*sum((n+TILE-1)//TILE for n in lengths))
        assert cap<=kernels.max_blocks
        fds=[f'fd{x}' for x in FD_SPLITS if x<=(min(lengths)+TILE-1)//TILE]
        print(f'{sid} {cap} blocks, {time.monotonic()-start:.1f}s elapsed')
        if phase=='grid':
            # Provide a gap for heat dissipation. Seed-specific warm-ups follow.
            if grid:
                time.sleep(1)
                while mon.snapshot()['temp_c']>=75:
                    check()
                    time.sleep(1)
            if sid not in winners: raise ValueError('grid requires prior FD winners')
            names=[f'lean{n}' for n in range(24,217,24)]
            tune=plans_for('tune',sid,heads,lengths,cap,names)
            times=measure_seed('tune',sid,heads,lengths,tune,TUNE_SEED,args.rounds)
            choice=min(names,key=lambda m:statistics.median(times[m]))
            cap=grid[sid]=int(choice[4:])
            save(out/'grid.json',grid)
            save(out/'winner.json',winners)
            plans=plans_for('main',sid,heads,lengths,cap,['lean','align',winners[sid]])
            for seed in SEEDS[:args.seeds]:
                measure_seed('main',sid,heads,lengths,plans,seed,args.rounds)
            torch.cuda.empty_cache()
            continue
        if phase=='main':
            if sid not in winners:
                tune=plans_for('tune',sid,heads,lengths,cap,fds)
                times=measure_seed('tune',sid,heads,lengths,tune,TUNE_SEED,args.rounds)
                winners[sid]=min(fds,key=lambda m:statistics.median(times[m]))
            save(out/'winner.json',winners)
            fds=[winners[sid]]
            if sid=='H8_L4096':
                fds=list(dict.fromkeys(fds+['fd1','fd32']))
        methods=(METHODS[:4] if phase=='diag' else METHODS+fds)
        plans=plans_for(phase,sid,heads,lengths,cap,methods)
        for seed in SEEDS[:args.seeds]:
            data=measure_seed(phase,sid,heads,lengths,plans,seed,args.rounds,phase=='diag')
            print(seed,{m:round(statistics.median(v),2) for m,v in data.items() if v})
        torch.cuda.empty_cache()
    print('Completed in %.1fs'%(time.monotonic()-start))
    save(out/'complete.json',dict(elapsed_s=time.monotonic()-start))

def preheat(seconds):
    q,k,v,_=inputs(8,[4096],778)
    p=build('lean',[4096],8,kernels.max_blocks)
    fn=kernels.prepare(q,k,v,p.tasks,p.cta_offsets,p.head_offsets,fused=True)
    fn()
    stream=torch.cuda.current_stream()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for _ in range(64): fn()
    readings=[]
    start=time.monotonic()
    while True:
        check()
        for _ in range(8): graph.replay()
        stream.synchronize()
        elapsed=time.monotonic()-start
        if not readings or elapsed-readings[-1]['seconds']>=.25:
            readings.append(dict(seconds=elapsed,**mon.snapshot()))
        if elapsed>=seconds:
            if min(r['clock_mhz'] for r in readings[-3:])>=2400: break
            if elapsed>=seconds+10: raise RuntimeError('SM frequency unstable before measurement')
    readings.append(dict(seconds=elapsed,**mon.snapshot()))
    print('Warm-up:',readings[-1])
    save(out/'preheat.json',readings)

def main():
    global out,kernels,CACHE_MODE,SEED_WARMUP
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['pilot','main','diag','compile','edge','scan','trace','ragged','cache','refined','near','neartrace','grid','fanin'])
    p.add_argument('run_id')
    p.add_argument('--cap',type=int)
    p.add_argument('--cases',type=Path)
    p.add_argument('--winners',type=Path)
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--seeds',type=int,choices=[1,2,3,4,5],default=3)
    p.add_argument('--preheat',type=float,default=0)
    p.add_argument('--seed-offset',type=int,default=0)
    p.add_argument('--seed-warmup',type=float,default=0)
    args=p.parse_args()
    SEED_WARMUP=args.seed_warmup
    SEEDS[:]=[s+args.seed_offset for s in SEEDS]
    CACHE_MODE=args.mode=='cache'
    out=HERE/'runs'/args.run_id
    out.mkdir(parents=True,exist_ok=False)
    cases=([[h,[l]] for h in (8,12,16,32) for l in (4096,8192,16384,32768,65536)]
           +[[8,[8192]*4],[8,[1024,2048,4096,25600]],[8,[1024,1024,1024,32768]]])
    if args.mode=='pilot':
        cases=[[3,[1,3,15,64,65,137]],[8,[4096]],[8,[1024,2048,4096,25600]],[32,[65536]]]
    if args.cases: cases=json.loads(args.cases.read_text(encoding='utf-8-sig'))
    winners=json.loads(args.winners.read_text(encoding='utf-8-sig')) if args.winners else {}
    winners={shape_name(h,l):winners[shape_name(h,l)] for h,l in cases if shape_name(h,l) in winners}
    import followups
    custom=args.mode in ('edge','scan','trace','ragged','cache','refined','near','neartrace','fanin')
    if custom: cases=followups.shapes(args.mode)
    data=environment()
    kernels=Kernels()
    print('Kernel resources:',kernels.info)
    save(out/'manifest.json',dict(**data,kernel=kernels.info,cases=cases,
        args={k:str(v) for k,v in vars(args).items()},seeds=SEEDS[:args.seeds],tune_seed=TUNE_SEED))
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream),torch.inference_mode():
        if args.preheat: preheat(args.preheat)
        if custom: followups.run(sys.modules[__name__],args,cases)
        elif args.mode!='compile': run(args,cases,winners)

if __name__=='__main__':
    main()

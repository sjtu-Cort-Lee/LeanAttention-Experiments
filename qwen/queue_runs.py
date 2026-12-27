"""Run only one benchmark child at a time. Skip tasks with complete outputs."""
from pathlib import Path
import os,subprocess,sys,time,json,datetime, argparse
ROOT=Path(__file__).resolve().parent
LENGTHS=[1024,2048,4096,8192,16384,32768,65536]
CORPORA=['zh','en','code']
PRIMARY=['sdpa_grouped','lean','balanced','flashinfer','flash_attn']
SHAPES=[(512,2048),(4096,4096),(8192,8192),(16384,8192),(32768,8192),(65536,8192)]
def csv(vals): return ','.join(map(str,vals))
def cmd(mode,arg): return ['-m',mode,*arg.split()]
def suite():
    for c in CORPORA:
        yield 'extract_'+c,cmd('inference',f'extract --corpus {c}'),[f'qkv/{c}/{L}/complete.json' for L in LENGTHS]
    def scan(name,args,program='scan.bench'):
        return name,cmd(program,f'{args} --name {name}'),[f'runs/{name}/complete.json']
    yield scan('real_qkv_v2',f'compare --lengths {csv(LENGTHS)} --methods lean,align,balanced,fi,fd8,eager,sdpa,sdpa_grouped,flashinfer,flash_attn --rounds 15 --repeat 8','scan.compare')
    yield scan('continuous','scan --lo 1024 --hi 65536 --rounds 3 --repeat 4 --seeds 1')
    # Include the last point to preserve the main scan's random storage capacity.
    check=[*range(5057,7425),65536]
    yield scan('recheck72',f'scan --blocks 72 --seeds 1 --lengths {csv(check)} --rounds 3 --repeat 4')
    points=sorted(set([1024,2561]+[k+x for k in range(1024,2560,64) for x in (1,32,64)]))
    yield scan('short72',f'scan --blocks 72 --seeds 3 --lengths {csv(points)} --rounds 15 --repeat 64')
    p216=sorted([*range(2048,8193,64),3071,3073])
    yield scan('sparse216',f'scan --blocks 216 --seeds 3 --lengths {csv(p216)} --rounds 15 --repeat 32')
    yield scan('diag72','scan --methods lean,align,balanced --lengths 2048,3071,3072,3073,4096,8192,16384,32768,65536 --blocks 72 --seeds 3 --rounds 7','scan.diag')
    yield 'period_control',['period_control.py'],['runs/period_control/complete.json']
    def infer(tag,c,p,s,order):
        mode='free' if tag=='free' else 'replay'
        names=PRIMARY[order:]+PRIMARY[:order]
        base=f'{c}_{p}_{s}_{mode}_0'
        extra='--diagnose' if tag=='diag' else ''
        arg=f'run --tag {tag} --corpus {c} --prompt {p} --steps {s} --methods {csv(names)} --blocks 72 --mode {mode} {extra}'
        return f'{tag}_{c}_{p}_{s}',cmd('inference',arg),[f'runs/inference/{tag}/{base}_{m}/summary.json' for m in names]
    for i,c in enumerate(CORPORA):
        for j,(p,s) in enumerate(SHAPES):
            yield infer('main',c,p,s,(i+j)%len(PRIMARY))
    for i,c in enumerate(CORPORA):
        yield infer('free',c,512,512,i)
    for i,p in enumerate((512,32768)):
        yield infer('diag','zh',p,512,i)
def qkv_complete(markers):
    """Each marker corresponds to all six full-attention layers."""
    return all((ROOT/path).is_file() and
               all((ROOT/path).with_name(f"{h}.pt").is_file() for h in (3,7,11,15,19,23))
               for path in markers)


def launch(name,args,outputs):
    if name.startswith("extract_"):
        if qkv_complete(outputs):
            return
    elif all((ROOT/path).is_file() for path in outputs):
        return
    if name == "real_qkv_v2":
        markers = [f"qkv/{c}/{n}/complete.json" for c in CORPORA for n in LENGTHS]
        if not qkv_complete(markers):
            raise SystemExit("Missing QKV. Run --only extract_zh extract_en extract_code first.")
    if (ROOT.parent/'STOP').exists():raise SystemExit('STOP')
    stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    path=ROOT/'logs'/f'{stamp}_{name}.log'
    path.parent.mkdir(exist_ok=True)
    print('START',name,stamp,flush=True)
    with path.open('wb') as fp:
        result=subprocess.run([sys.executable,'-u','guard.py',*args],cwd=ROOT,stdout=fp,stderr=subprocess.STDOUT)
    if result.returncode or not all((ROOT/f).exists() for f in outputs):
        print(path.read_text(encoding='utf8',errors='replace')[-1800:])
        raise SystemExit(f'Stopped at {name} ({result.returncode})')
    print('DONE',name,datetime.datetime.now().isoformat(timespec='seconds'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--only',nargs='+')
    p.add_argument('--dry-run',action='store_true')
    opts=p.parse_args()
    unknown = set(opts.only or []) - {name for name,_,_ in suite()}
    if unknown: p.error("Unknown task: "+", ".join(sorted(unknown)))
    for name,args,outputs in suite():
        if opts.only and name not in opts.only: continue
        if opts.dry_run:print(name, ' '.join(args)); continue
        launch(name,args,outputs)

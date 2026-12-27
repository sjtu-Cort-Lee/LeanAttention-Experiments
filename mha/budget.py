"""Account conservatively for the full wall time of each benchmark subprocess."""
from pathlib import Path
import datetime as dt
import json, os, subprocess, sys, time, msvcrt

HERE = Path(__file__).resolve().parent
ledger = HERE.parent/'gpu_budget.jsonl'
STOP = HERE.parent/'STOP'
LIMIT = 24*3600

def stamp():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')

def append(**kw):
    with ledger.open('a', encoding='utf-8') as fp:
        print(json.dumps(dict(time=stamp(), **kw)), file=fp, flush=True)
        os.fsync(fp.fileno())

def main():
    with (HERE.parent/'.gpu.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        rows = [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
        if rows and rows[-1]['event']!='end':
            sys.exit('Unclosed run in ledger. Check process and account for its full runtime first.')
        spent=sum(r.get('elapsed_s',0.) for r in rows)
        if STOP.exists() or spent>=LIMIT-10:
            sys.exit('STOP or budget exhausted')
        start=time.monotonic()
        end=start+LIMIT-spent-5
        append(event='begin',argv=sys.argv[1:],used_s=spent)
        code=1
        proc=None
        try:
            env=dict(os.environ, GPU_ABSOLUTE_DEADLINE=str(end), OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            proc=subprocess.Popen([sys.executable,'-u',str(HERE/'benchmark.py'), *sys.argv[1:]],cwd=HERE,env=env)
            while proc.poll() is None:
                if STOP.exists() or time.monotonic()>=end:
                    proc.kill()
                    break
                time.sleep(.2)
            code=proc.wait()
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            elapsed=time.monotonic()-start
            append(event='end',elapsed_s=elapsed,used_s=spent+elapsed,returncode=code)
            print('Budget %.1f/%d seconds (includes initialization, CPU work and teardown)'%(spent+elapsed,LIMIT))
        return code
if __name__=='__main__':
    sys.exit(main())

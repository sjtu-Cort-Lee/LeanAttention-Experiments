"""Windows single-GPU time and temperature guard for local child scripts."""
from pathlib import Path
import datetime as dt
import json, os, subprocess, sys, time, msvcrt, ctypes as C
HERE=Path(__file__).resolve().parent
ledger=HERE.parent/'gpu_budget.jsonl'
STOP=HERE.parent/'STOP'
LIMIT=int(os.environ.get("QWEN_BUDGET_SECONDS",24*3600))
CUTOFF=float(os.environ.get("QWEN_UTC_CUTOFF","inf"))
def append(**kw):
    with ledger.open('a',encoding='utf8') as fp:
        print(json.dumps(dict(time=dt.datetime.now().astimezone().isoformat(timespec='seconds'),**kw)),file=fp,flush=True)
        os.fsync(fp.fileno())
class ChildJob:
    """Tear down the GPU child if its supervisor disappears unexpectedly."""
    def __init__(self):
        self.lib=lib=C.WinDLL('kernel32',use_last_error=True)
        lib.CreateJobObjectW.restype=C.c_void_p
        job=lib.CreateJobObjectW(None,None)
        if not job: raise C.WinError(C.get_last_error())
        self.handle=C.c_void_p(job)
        class Limits(C.Structure):
            _fields_=[('process_time',C.c_longlong),('job_time',C.c_longlong),('flags',C.c_uint32),
                      ('min_ws',C.c_size_t),('max_ws',C.c_size_t),('process_limit',C.c_uint32),
                      ('affinity',C.c_size_t),('priority',C.c_uint32),('sched',C.c_uint32),
                      ('io',C.c_uint64*6),('memory',C.c_size_t*4)]
        limits=Limits()
        limits.flags=0x2000 # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not lib.SetInformationJobObject(self.handle,9,C.byref(limits),C.sizeof(limits)):
            raise C.WinError(C.get_last_error())
    def attach(self,proc):
        if not self.lib.AssignProcessToJobObject(self.handle,C.c_void_p(int(proc._handle))):
            raise C.WinError(C.get_last_error())

def main():
    with (HERE.parent/'.gpu.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        rows=[json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
        if rows and rows[-1]['event']!='end': sys.exit('Unclosed run. Check child process and ledger.')
        spent=sum(r.get('elapsed_s',0.) for r in rows)
        if STOP.exists() or spent>=LIMIT-10 or time.time()>=CUTOFF-10: sys.exit('STOP or budget exhausted')
        start=time.monotonic()
        end=min(start+LIMIT-spent,start+CUTOFF-time.time())-5
        append(event='begin',argv=sys.argv[1:],used_s=spent,budget_s=LIMIT,
               deadline_utc=os.environ.get('QWEN_UTC_CUTOFF'),
               adaptive=os.environ.get('QWEN_ADAPTIVE_COOLING')=='1',
               trigger_c=int(os.environ.get('QWEN_COOL_LIMIT','79')))
        code=1
        proc=None
        peak=0
        reason='process'
        cooldown=0.0
        child_pid=None
        try:
            # Allow the preceding child to release the GPU before opening NVML.
            # The gap is included in this run's elapsed time and safety checks.
            if rows and rows[-1].get('time'):
                previous=dt.datetime.fromisoformat(rows[-1]['time']).timestamp()
                while time.time()-previous<10 and time.monotonic()-start<10:
                    if STOP.exists() or time.monotonic()>=end or time.time()>=CUTOFF-5:
                        reason='STOP or budget in release gap'
                        raise SystemExit('Stopped before NVML init')
                    time.sleep(.1)
            lib=C.WinDLL('nvml.dll')
            dev=C.c_void_p()
            if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(dev)): raise RuntimeError('NVML failed')
            def temperature():
                v=C.c_uint()
                if lib.nvmlDeviceGetTemperature(dev,0,C.byref(v)): raise RuntimeError('Temperature probe failed')
                return v.value
            env=dict(os.environ, GPU_ABSOLUTE_DEADLINE=str(end), OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QWEN_BUDGET='1')
            while True:
                temp=temperature()
                cooldown=time.monotonic()-start
                if temp<=72: break
                if int(cooldown)%10==0:print('initial cooling',temp,round(cooldown,1),flush=True)
                if STOP.exists() or time.monotonic()>=end or time.time()>=CUTOFF-5:
                    reason='STOP or budget in cooldown'
                    raise SystemExit('Stopped in cooldown')
                if cooldown>=100:
                    reason='cooldown timeout'
                    raise SystemExit('GPU temperature has not returned to baseline')
                time.sleep(1)
            cooldown=time.monotonic()-start
            job=ChildJob()
            proc=subprocess.Popen([sys.executable,'-u',*sys.argv[1:]],cwd=HERE,env=env)
            child_pid=proc.pid
            job.attach(proc)
            while proc.poll() is None:
                temp=temperature()
                peak=max(peak,temp)
                if STOP.exists() or time.monotonic()>=end or time.time()>=CUTOFF-5 or temp>=87:
                    reason='STOP' if STOP.exists() else ('temperature' if temp>=87 else 'budget')
                    proc.kill()
                    break
                time.sleep(.15)
            code=proc.wait()
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            elapsed=time.monotonic()-start
            append(event='end',elapsed_s=elapsed,used_s=spent+elapsed,returncode=code,reason=reason,peak_c=peak,child_pid=child_pid,initial_cooldown_s=cooldown)
            print(f'Budget {spent+elapsed:.3f}/{LIMIT:.0f}s, peak {peak} C, end: {reason}')
        return code
if __name__=='__main__':
    sys.exit(main())

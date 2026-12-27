"""Record GPU state and insert rest periods only outside timed sections."""
import ctypes as C
import os, time, json, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
_lib=None
_dev=C.c_void_p()
def _read(func,*args):
    global _lib
    if _lib is None:
        if not os.getenv("QWEN_BUDGET"):
            raise RuntimeError("Please run with guard.py")
        _lib=C.WinDLL("nvml.dll")
        if _lib.nvmlInit_v2() or _lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(_dev)):
            raise RuntimeError("NVML failed")
    v=C.c_uint()
    e=getattr(_lib,'nvmlDeviceGet'+func)(_dev,*args,C.byref(v))
    if e: raise RuntimeError(f'NVML {func} returned {e}')
    return v.value

def snapshot():
    return dict(temp_c=_read("Temperature",0),clock_mhz=_read("ClockInfo",1),power_w=_read("PowerUsage")/1000)

def recovery_target(peak_c, limit_c, adaptive=False):
    """Hysteresis for a pause outside the timed interval."""
    if not adaptive:
        return min(74, limit_c - 4)
    if limit_c != 78:
        raise ValueError("Adaptive policy requires a 78 C trigger")
    return 72 if peak_c >= 85 else 74 if peak_c >= 83 else 75


def checkpoint():
    limit=int(os.getenv("QWEN_COOL_LIMIT","79"))
    adaptive=os.getenv("QWEN_ADAPTIVE_COOLING")=="1"
    peak=0
    target=recovery_target(peak,limit,adaptive)
    wait=False
    if "scan" in Path(sys.argv[0]).parts:
        # Only between measured batches. Avoid continuous bursts near thermal limits.
        t0=time.monotonic()
        reading=snapshot()
        if reading['temp_c']>=87: raise SystemExit("Temperature limit")
        if reading['temp_c']>=72:
            time.sleep(.04 if reading['temp_c']<=75 else .07)
            with (HERE/"microcool.csv").open("a",encoding="utf8") as fp:
                print(os.getpid(), time.time(), round(time.monotonic()-t0,4), reading['temp_c'],sep=',',file=fp)
    while True:
        if (HERE/"STOP").exists() or time.monotonic()>=float(os.environ["GPU_ABSOLUTE_DEADLINE"]):
            raise SystemExit("STOP or budget exhausted")
        data=snapshot()
        if data["temp_c"]>=87:
            raise SystemExit("Temperature limit")
        peak=max(peak,data["temp_c"])
        target=recovery_target(peak,limit,adaptive)
        if (not wait and data["temp_c"]<limit) or data["temp_c"]<=target:
            if wait:
                with (HERE/"cooling.jsonl").open("a",encoding="utf8") as fp:
                    print(json.dumps(dict(pid=os.getpid(),time=time.time(),elapsed_s=time.monotonic()-tic,start=start,end=data,limit=limit,target=target,peak_c=peak,adaptive=adaptive)),file=fp)
            return data
        if not wait:
            tic=time.monotonic()
            start=data
        wait=True
        time.sleep(.08)

"""Observe Windows suspension outside the measured process. Never inhibit sleep."""
from datetime import datetime, timezone
import ctypes as C
import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs" / "revision" / "power"
STOP = ROOT.parent / "STOP"


def clocks():
    k = C.WinDLL("kernel32", use_last_error=True)
    k.GetTickCount64.restype = C.c_ulonglong
    unbiased = C.c_ulonglong()
    for _ in range(10):
        tick0 = k.GetTickCount64()
        if not k.QueryUnbiasedInterruptTime(C.byref(unbiased)):
            raise C.WinError(C.get_last_error())
        tick1 = k.GetTickCount64()
        if tick1 - tick0 < 50:
            return dict(utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        tick_ms=tick1, unbiased_100ns=unbiased.value, wall=time.time())
    raise RuntimeError("Unable to take a consistent clock sample")


def suspended_seconds(start, now):
    return ((now["tick_ms"] - start["tick_ms"]) / 1000 -
            (now["unbiased_100ns"] - start["unbiased_100ns"]) / 10_000_000)


def record(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as fp:
        json.dump(data, fp, indent=2)
        fp.flush()
        os.fsync(fp.fileno())
    tmp.replace(path)


def alert(data, path):
    data["status"] = "suspected_suspend"
    record(path, data)
    try:
        with STOP.open("x", encoding="utf8") as f:
            f.write("Suspend detected. Inspect " + str(path))
    except FileExistsError:
        pass


def observe(pid, name, initial=None):
    k = C.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = C.c_void_p
    handle = C.c_void_p(k.OpenProcess(0x00100000, False, pid))
    if not handle:
        raise C.WinError(C.get_last_error())
    try:
        start = initial or clocks()
        path = LOGS / f"{name}_{pid}_{int(start['wall'])}.json"
        data = dict(name=name, pid=pid, start=start, status="observing")
        record(path, data)
        previous = start["tick_ms"]
        while True:
            result = k.WaitForSingleObject(handle, 1000)
            if result not in (0, 258):
                raise C.WinError(C.get_last_error())
            now = clocks()
            gap = suspended_seconds(start, now)
            data.update(last=now, suspended_s=gap)
            if gap > .5:
                alert(data, path)
                return False
            if result == 0:
                data["status"] = "stopped" if STOP.exists() else "finished"
                record(path, data)
                return True
            if now["tick_ms"] - previous >= 30000:
                previous = now["tick_ms"]
                record(path, data)
    finally:
        k.CloseHandle(handle)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pid", type=int)
    p.add_argument("name")
    args = p.parse_args()
    if Path(args.name).name != args.name:
        p.error("Expected a local name")
    raise SystemExit(0 if observe(args.pid, args.name) else 1)

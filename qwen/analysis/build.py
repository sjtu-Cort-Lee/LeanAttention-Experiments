"""CPU-only reduction of complete benchmark outputs. No GPU dependencies."""
import argparse

from decode_stats import summarize
from kernels import compare, diagnose, input_files, periods, recheck, scan
from tables import HERE, RUNS, read_json


def process(name):
    root=RUNS / name
    dest=HERE / name
    if name=="period_control":
        from order_stats import summarize as summarize_order
        summarize_order(root,dest)
    elif (root/"meta.json").exists():
        if read_json(root/"meta.json").get("phase_diag"):
            diagnose(root,dest)
            return
        cfg,files=input_files(root)
        {"scan":scan,"compare":compare}[cfg["phase"]](root,cfg,files,dest)
        if name=="recheck72" and (HERE/"continuous"/"tokens.npz").exists():
            recheck(HERE/"continuous",dest)
        if name=="continuous":
            periods(dest)
    else:
        if not (RUNS/"inference"/name).is_dir():
            raise ValueError(f"No measurements for {name}")
        target=HERE/"inference"/name
        summarize(RUNS/"inference"/name,"sdpa_grouped",target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("names",nargs="*")
    args=p.parse_args()
    for name in args.names or ["continuous","recheck72","short72","sparse216","diag72","period_control","real_qkv_v2","main","free","diag"]:
        print(name,flush=True)
        process(name)

"""Build summaries from redacted release data in a fresh output directory."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
JOBS = ("mha", "operators", "decode", "original", "ablation", "corrected")
MHA = ("p216", "grid", "fanin", "warm_cache", "warm_edge", "warm_fdcheck",
       "warm_near", "warm_neartrace", "warm_p216", "warm_p48", "warm_ragged",
       "warm_refined", "warm_scan", "warm_trace")
OPS = ("continuous", "recheck72", "short72", "sparse216", "diag72",
       "period_control", "real_qkv_v2")


def prepare(data, out):
    data, out = data.resolve(), out.resolve()
    if not data.is_dir():
        raise FileNotFoundError(f"Missing data folder: {data}")
    for protected in (data, ROOT / "mha/runs", ROOT / "qwen/runs"):
        if out.is_relative_to(protected.resolve()):
            raise ValueError(f"Choose a new output directory outside {protected}")
    out.mkdir(parents=True, exist_ok=False)
    return data, out


def run(job, data, out):
    # MHA and Qwen each have modules named schedule and build. Keep the imports
    # separate and never put the user-supplied data directory on sys.path.
    package = "mha" if job == "mha" else "qwen"
    runs = data / package / "runs"
    if not runs.is_dir():
        raise FileNotFoundError(f"Missing {runs}. See PUBLIC_DATA.md")
    prepare(data, out / job)
    source = ROOT / package / "analysis"
    if job in ("original", "ablation", "corrected"):
        cmd = [sys.executable, "-B", str(source / "revision.py"), job,
               "--runs", str(runs), "--out", str(out / job)]
        if job == "corrected":
            cmd.append("--redacted")
        subprocess.run(cmd, check=True)
        return
    sys.path.insert(0, str(source))
    import build
    build.RUNS = runs
    build.HERE = out / job
    if job == "mha":
        for batch in MHA:
            build.output(batch)
    elif job == "operators":
        for batch in OPS:
            build.process(batch)
    elif job == "decode":
        for tag in ("main", "free", "diag"):
            build.summarize(runs / "inference" / tag, "sdpa_grouped",
                            out / "decode" / tag, redacted=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--out", type=Path, default=ROOT / "public-results")
    cli.add_argument("--only", choices=JOBS, nargs="+", default=JOBS)
    cli.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        run(args.worker, args.data, args.out)
        return
    data, out = prepare(args.data, args.out)
    print("Public data contains per-step equality classes, not vocabulary IDs. "
          "Original token hashes cannot be recomputed from these classes.", flush=True)
    for job in dict.fromkeys(args.only):
        print(f"Building {job}", flush=True)
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                        "--data", str(data), "--out", str(out), "--worker", job], check=True)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()

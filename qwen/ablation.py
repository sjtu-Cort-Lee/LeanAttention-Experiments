"""Paired reduction ablation on archived Qwen QKV. Run via guard.py ablation.py."""
import argparse
import csv
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import time

import torch

from kernel import Kernels
from scan import bench
from thermal import checkpoint, snapshot
from variants import METHODS, PAIRS, checked_plans

ROOT = Path(__file__).resolve().parent
CORPORA = ("zh", "en", "code")
LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
LAYERS = (3, 7, 11, 15, 19, 23)
BLOCKS, REPEAT = 72, 4


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            digest.update(buf)
    return digest.hexdigest()


def orders(key, rounds):
    """Randomize graph construction independently. Keep both sides adjacent.

    For every pair, each method comes first equally often (within one round).
    FI gets its own randomized position among the five pairs.
    """
    rng = random.Random(key)
    capture = list(METHODS)
    rng.shuffle(capture)
    flips = []
    for _ in PAIRS:
        first = rng.randrange(2)
        seq = [(first+i) % 2 for i in range(rounds)]
        rng.shuffle(seq)
        flips.append(seq)
    schedule = []
    for r in range(rounds):
        groups = [pair[::-1] if flips[i][r] else pair for i, pair in enumerate(PAIRS)]
        groups.append(("fi",))
        rng.shuffle(groups)
        schedule.append([m for group in groups for m in group])
    return capture, schedule


def measure(kernels, qkv, session, corpus, n, layer, rounds, initial):
    stream = torch.cuda.current_stream()
    plans = checked_plans(n, BLOCKS)
    stats = {m: p.stats() for m, p in plans.items()}
    for a, b in PAIRS:
        if stats[a]["plan_hash"] != stats[b]["plan_hash"]:
            raise ValueError("Unequal paired task tables")
    capture, order = orders(f"ablation:{session}:{corpus}:{n}:{layer}", rounds)
    devlen = torch.full((1,), n, device="cuda", dtype=torch.int32)
    graphs = {}
    for i, m in enumerate(capture):
        fn = kernels.prepare(plans[m])
        if fn.mode != ("fused" if plans[m].fused else "split"):
            raise RuntimeError(f"Unexpected kernel path {m}: {fn.mode}")
        graphs[m] = bench.capture(lambda f=fn: f(*qkv, devlen), REPEAT, stream)
        stats[m].update(capture_order=i, mode=fn.mode, fused=int(plans[m].fused))
    if initial:
        bench.warm(graphs, stream, 0.25)
    # Check the captured path against a per-head FP32 reference, then check
    # that the output stays identical after all timed graph replays.
    ref = bench.reference(*qkv, n)
    before = {}
    for m, (graph, y, _) in graphs.items():
        y.fill_(float("nan"))
        graph.replay()
        before[m] = y.clone()
    check = torch.stack([bench.metrics(before[m], ref) for m in METHODS]).cpu().tolist()
    for m, (x, y, z) in zip(METHODS, check):
        if not (all(map(math.isfinite, (x, y, z))) and y <= .03 and z >= .999):
            raise RuntimeError(("FP32 check failed", corpus, n, layer, m, x, y, z))
        stats[m].update(max_abs=x, rel_l2=y, cosine=z, passed=1, available=1,
                        output_hash=hashlib.sha256(before[m].view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
    for a, b in PAIRS:
        x, y, z = bench.metrics(before[a], before[b].float()).cpu().tolist()
        if not (all(map(math.isfinite, (x, y, z))) and y <= .03 and z >= .999):
            raise RuntimeError(("Pair mismatch", corpus, n, layer, a, b, x, y, z))
        for m in (a, b):
            stats[m].update(pair_max_abs=x, pair_rel_l2=y)
    stats["fi"].update(pair_max_abs="", pair_rel_l2="")
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in METHODS]
    for a, b in events:
        a.record()
        b.record()
    stream.synchronize()
    rows = []
    for r, sequence in enumerate(order):
        checkpoint()
        for m, (a, b) in zip(sequence, events):
            a.record()
            graphs[m][0].replay()
            b.record()
        stream.synchronize()
        telemetry = snapshot()
        for i, (m, (a, b)) in enumerate(zip(sequence, events)):
            us = a.elapsed_time(b)*1000/REPEAT
            if not (math.isfinite(us) and us > 0):
                raise RuntimeError(f"Invalid elapsed time {m} {us}")
            rows.append(dict(session=session, corpus=corpus, length=n, layer=layer, round=r,
                             order=i, method=m, us=us, repeat=REPEAT, **telemetry, **stats[m]))
    for m in METHODS:
        if not torch.equal(before[m], graphs[m][1]):
            raise RuntimeError(("Changed output on replay", session, corpus, n, layer, m))
    return rows


def validate_chunk(path, key, rounds):
    """Reject truncated, unpaired or mislabelled raw data when resuming."""
    with path.open("r", encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    session, corpus, length, layer = key
    capture, order = orders(f"ablation:{session}:{corpus}:{length}:{layer}", rounds)
    if len(rows) != rounds*len(METHODS):
        raise ValueError(f"Incomplete {path}")
    for index, row in enumerate(rows):
        r, i = divmod(index, len(METHODS))
        m = order[r][i]
        us = float(row["us"])
        if not (tuple(row[x] for x in ("session","corpus","length","layer")) == tuple(map(str,key))
                and int(row["round"]) == r and int(row["order"]) == i and row["method"] == m
                and int(row["capture_order"]) == capture.index(m) and row["passed"] == "1"
                and int(row["repeat"]) == REPEAT and math.isfinite(us) and us > 0):
            raise ValueError(f"Invalid row {index} in {path}")


def run(args):
    bench.torch, bench.checkpoint = torch, checkpoint
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    sessions, rounds = (1, 2) if args.smoke else (3, 15)
    corpora = CORPORA[:1] if args.smoke else CORPORA
    lengths = (1024,65536) if args.smoke else LENGTHS
    layers = LAYERS[:1] if args.smoke else LAYERS
    cases = list(product(corpora, lengths, layers))
    files = {(c,n,h): args.qkv/c/str(n)/f"{h}.pt" for c,n,h in cases}
    out = args.out or ROOT/"runs"/("ablation_smoke" if args.smoke else "ablation")
    chunks = out/"chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    checkpoint()
    inputs = {}
    for p in files.values():
        inputs[p.relative_to(args.qkv).as_posix()] = file_hash(p)
    kernels = Kernels()
    if kernels.max_blocks < BLOCKS:
        raise RuntimeError("Insufficient capacity for 72 cooperative CTAs")
    sources = ("ablation.py", "variants.py", "schedule.py", "kernel/__init__.py",
               "kernel/build.py", "kernel/decode.cu", "scan/bench.py", "thermal.py")
    meta = dict(sessions=sessions, rounds=rounds, repeat=REPEAT, lengths=list(lengths),
                layers=list(layers), corpora=list(corpora), methods=list(METHODS),
                pairs=[list(pair) for pair in PAIRS], blocks=BLOCKS, inputs=inputs,
                expected_chunks=sessions*len(cases), kernel=kernels.info,
                source_hashes={name: file_hash(ROOT/name) for name in sources},
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, ref="per-head FP32 mv", dtype="bf16")
    path = out/"meta.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != meta:
        raise ValueError("Input, code or environment changed. Choose a fresh --out.")
    bench.atomic_json(path, meta)
    start = time.monotonic()
    completed = measured = 0
    for session in range(sessions):
        jobs = cases.copy()
        random.Random(f"session:{session}").shuffle(jobs)
        first = True
        for c, n, h in jobs:
            checkpoint()
            path = chunks/f"{session}_{c}_{n}_{h}.csv"
            if not path.exists():
                qkv, corpus, layer = bench.load_input(files[c,n,h], n)
                rows = measure(kernels, qkv, session, corpus, n, layer, rounds, first)
                del qkv
                bench.atomic_csv(path, rows)
                measured += 1
                first = False
            validate_chunk(path, (session, c, n, h), rounds)
            completed += 1
            if completed <= 2 or completed % 10 == 0 or completed == meta["expected_chunks"]:
                print(completed, "/", meta["expected_chunks"], path.name,
                      round(time.monotonic()-start, 2), snapshot(), flush=True)
    bench.atomic_json(out/"complete.json", dict(chunks=completed, measured_this_process=measured,
                      rows=completed*rounds*len(METHODS), elapsed_this_process=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qkv", type=Path, default=ROOT/"qkv")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("QWEN_BUDGET"):
        raise SystemExit("Use guard.py ablation.py")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run(args)

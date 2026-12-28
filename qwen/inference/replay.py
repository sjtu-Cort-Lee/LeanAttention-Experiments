"""Repeated fixed-token decode using one common prefill per process."""
import csv
import math
from pathlib import Path
import tempfile
import time

import torch
from corpus import get_ids
from kernel import Kernels
from thermal import checkpoint
from variants import METHODS, make_variant

from .engine import Decoder, Session
from .protocol import LENGTHS, STEPS, digest, orders, read_json, validate
from .run import bench, reset, write


class StateCheck:
    """Verify prefix immutability and recurrent state restoration outside timings."""
    def __init__(self, session):
        self.s = session
        self.pos = session.pos
        self.prefix = {i: kv[:, :, :self.pos].clone() for i, kv in session.kv.items()}

    def check_prefix(self):
        for i, ref in self.prefix.items():
            if not torch.equal(self.s.kv[i][:, :, :self.pos], ref):
                raise RuntimeError(f"prefill KV changed in layer {i}")

    def restore(self):
        self.check_prefix()
        if self.s.pos != self.pos:
            raise RuntimeError("unexpected replay starting position")
        for i, c, r in self.s.snap:
            if not (torch.equal(c, self.s.cache.conv_states[i])
                    and torch.equal(r, self.s.cache.recurrent_states[i])):
                raise RuntimeError(f"GDN restore failed: layer {i}")
        # One persistent KV allocation per layer. Clear only the unused suffix.
        for kv in self.s.kv.values():
            kv[:, :, self.pos:].zero_()
        self.states = []

    def before(self, a, b, state):
        if self.s.pos != self.pos + a:
            raise RuntimeError("replay position changed")
        self.states.extend([state]*(b-a))


def get_trajectory(args, d, prompt, first, root):
    standard = STEPS[LENGTHS.index(args.prompt)]
    base = f"{args.corpus}_{args.prompt}"
    stored = root/f"{base}_{args.steps}_fixed.json"
    reference_run = Path("runs/inference/main")
    source = args.trajectory
    if source is None:
        for n in dict.fromkeys((args.steps, standard)):
            candidate = reference_run/f"{base}_{n}_replay_0_trajectory.json"
            if candidate.exists():
                source = candidate
                break
    summary_path = args.reference_summary
    if source is not None:
        obj = read_json(source)
        if summary_path is None:
            sibling = source.with_name(source.stem.removesuffix("_trajectory")+"_sdpa_grouped")
            summary_path = sibling/"summary.json"
        origin = "import"
    elif stored.exists():
        obj = read_json(stored)
        origin = "cached"
    else:
        n = read_json(summary_path)["steps"] if summary_path else args.steps
        if n != args.steps:
            raise ValueError("reconstruction requires the full reference length")
        reset(d, first)
        targets = torch.empty(n, device=d.s.device, dtype=torch.long)
        for i in range(n):
            targets[i:i+1].copy_(d.token.view(-1))
            d.step(None)
            if (i+1) % 64 == 0:
                torch.cuda.current_stream().synchronize()
                checkpoint()
        ids = targets.tolist()
        obj = dict(prompt_hash=digest(prompt), ids=ids, backend="sdpa_grouped",
                   input_hash=digest(prompt+ids))
        origin = "generated"
    summary = read_json(summary_path) if summary_path else None
    fed, full_hash = validate(obj, prompt, args.corpus, args.steps, first.item(),
                             d.s.cfg.vocab_size, summary)
    if stored.exists():
        previous, _ = validate(read_json(stored), prompt, args.corpus, args.steps,
                               first.item(), d.s.cfg.vocab_size)
        if previous != fed:
            raise ValueError("cached replay differs from requested trajectory")
    else:
        write(stored, dict(backend="sdpa_grouped", ids=fed, prompt_hash=digest(prompt),
                           input_hash=digest(prompt+fed)))
    meta = dict(trajectory_hash=digest(fed), input_hash=digest(prompt+fed),
                prompt_hash=digest(prompt), trajectory_origin=origin,
                source_input_hash=full_hash, source_steps=len(obj["ids"]),
                source_summary_verified=summary is not None)
    return torch.tensor(fed, device=d.s.device, dtype=torch.long), meta


def prepare(args, kernels, method):
    torch.cuda.current_stream().synchronize()
    start = time.perf_counter()
    fns, by_tile = [], {}
    for i in range(args.steps):
        length = args.prompt+i+1
        tile = (length-1)//64
        if tile not in by_tile:
            plan = make_variant(method, length, args.blocks)
            by_tile[tile] = kernels.prepare(plan)
        fns.append(by_tile[tile])
    torch.cuda.current_stream().synchronize()
    return fns, (time.perf_counter()-start)*1000, len(by_tile)


def save(folder, info, summary, result, states):
    fed, preds, ms, attn, telemetry, samples, wall_s = result
    # Same-volume directory rename publishes all three files together.
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".pending-") as temp:
        out = Path(temp)/"measurement"
        out.mkdir()
        with (out/"tokens.csv").open("w", newline="", encoding="utf8") as fp:
            for i, tok in enumerate(fed):
                rec = dict(**info, step=i+1, kv_length=info["prompt"]+i+1, token=tok,
                           prediction=preds[i], ms=ms[i], attn_ms=attn[i], **telemetry[i],
                           clock_before_mhz=states[i]["clock_mhz"], temp_before_c=states[i]["temp_c"],
                           segment=i//64, finite=1 if (i+1)%64 == 0 or i+1 == len(fed) else "")
                if not i:
                    w = csv.DictWriter(fp, fieldnames=list(rec))
                    w.writeheader()
                w.writerow(rec)
        write(out/"logits.json", samples)
        write(out/"summary.json", summary)
        out.rename(folder)


def replay(model, args):
    if args.mode != "replay" or args.tag in ("main", "diag", "free", "pilot", "", ".", ".."):
        raise ValueError("use --mode replay and a new output tag")
    if Path(args.tag).name != args.tag or args.steps < 1:
        raise ValueError("invalid tag or steps")
    order = orders(args.corpus, args.prompt, args.rounds, args.orders)
    if any(m not in METHODS for _, row in order for m in row):
        raise ValueError(f"methods must be selected from {METHODS}")
    root = Path("runs/inference")/args.tag
    root.mkdir(parents=True, exist_ok=True)
    prompt = get_ids(args.corpus, args.prompt)
    s = Session(model, args.prompt+args.steps)
    logits = s.prefill(prompt, args.chunk, checkpoint)
    if not torch.isfinite(logits).all():
        raise RuntimeError("nonfinite prefill")
    first = logits.argmax(-1)
    check = StateCheck(s)
    d = Decoder(s, first, not args.eager)
    kernels = Kernels()
    targets, hashes = get_trajectory(args, d, prompt, first, root)
    print("replay", hashes, order)
    for repeat, row in order:
        for index, method in enumerate(row):
            folder = root/f"{args.corpus}_{args.prompt}_{args.steps}_replay_{repeat}_{method}"
            info = dict(tag=args.tag, corpus=args.corpus, prompt=args.prompt, steps=args.steps,
                        mode="replay", repeat=repeat, method=method, order_index=index)
            required = dict(**info, methods=list(row), blocks=args.blocks, graphs=not args.eager,
                            chunk=args.chunk, diagnose=args.diagnose, success=True,
                            prefix_verified=True, input_hash=hashes["input_hash"])
            if folder.exists():
                old = read_json(folder/"summary.json")
                if any(old.get(k) != v for k, v in required.items()):
                    raise ValueError(f"incompatible previous run in {folder}")
                print("completed", folder)
                continue
            checkpoint()
            torch.cuda.reset_peak_memory_stats()
            fns, plan_ms, num_plans = prepare(args, kernels, method)
            print("starting", info, plan_ms, num_plans)
            result = bench(args, d, first, targets, fns, audit=check)
            del fns
            fed, preds, ms, attn, _, samples, elapsed = result
            check.check_prefix()
            if s.pos != args.prompt+args.steps or digest(fed) != hashes["trajectory_hash"]:
                raise RuntimeError("replay did not consume the intended input")
            if not all(0 <= t < s.cfg.vocab_size for t in preds):
                raise RuntimeError("invalid predicted token")
            if any(preds[x["step"]-1] != x["top5"][0] for x in samples
                   if x["values"][0] > x["values"][1]):
                raise RuntimeError("top-1 disagrees with an unambiguous logits sample")
            if not all(math.isfinite(x) and x > 0 for x in ms):
                raise RuntimeError("invalid CUDA event duration")
            eos = next((i for i,t in enumerate([fed[0],*preds]) if t==s.cfg.eos_token_id), None)
            summary = dict(required, **hashes, predicted_hash=digest(preds), first_eos_step=eos,
                           peak_bytes=torch.cuda.max_memory_allocated(), wall_s=elapsed,
                           plan_ms=plan_ms, num_plans=num_plans, event_tps=args.steps*1000/sum(ms),
                           wall_tps=args.steps/elapsed)
            save(folder, info, summary, result, check.states)
            print(summary)

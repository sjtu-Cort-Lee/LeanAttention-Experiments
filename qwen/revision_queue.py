"""Serial queue for the paired ablation and fixed-token replay experiments.

Run from qwen with the same Python used for guard.py. Examples:
    python revision_queue.py --dry-run
    python revision_queue.py --stage ablation pilot first
The default ends after rounds 0 and 1. The optional second stage (rounds 2
and 3) requires an explicit --stage second and is outside the reported run.
The ledger and STOP marker are at the parent of qwen, as in guard.py.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import revision_power as power

from inference.protocol import CORPORA, LENGTHS, STEPS, method_order

HERE = Path(__file__).resolve().parent
STAGES = ("ablation", "pilot", "first", "second")
RUNS = HERE / "runs"


@dataclass(frozen=True)
class Task:
    stage: str
    name: str
    command: tuple
    outputs: tuple


def replay_task(stage, corpus, prompt, steps, start):
    tag = "correction_pilot" if stage == "pilot" else "corrected"
    rounds = (start, start + 1)
    command = ("-m", "inference", "replay", "--tag", tag, "--corpus", corpus,
               "--prompt", str(prompt), "--steps", str(steps), "--blocks", "72",
               "--rounds", ",".join(map(str, rounds)))
    outputs = []
    for r in rounds:
        for method in method_order(corpus, prompt, r):
            folder = f"{corpus}_{prompt}_{steps}_replay_{r}_{method}"
            outputs.append(RUNS / "inference" / tag / folder / "summary.json")
    return Task(stage, f"{stage}_{corpus}_{prompt}_{steps}", command, tuple(outputs))


def tasks():
    for smoke in (True, False):
        name = "ablation_smoke" if smoke else "ablation"
        args = ("ablation.py", "--smoke") if smoke else ("ablation.py",)
        yield Task("ablation", name, args, (RUNS / name / "complete.json",))
    for p in (LENGTHS[0], LENGTHS[-1]):
        yield replay_task("pilot", "zh", p, 128, 0)
    # Alternate short and long prefixes. Rotate the corpus independently.
    # Each block of six jobs covers all six lengths, twice per corpus.
    interleaved = (0, 5, 1, 4, 2, 3)
    for offset, stage in enumerate(("first", "second")):
        for sweep in range(len(CORPORA)):
            for i, j in enumerate(interleaved):
                c = CORPORA[(sweep + i + offset) % len(CORPORA)]
                yield replay_task(stage, c, LENGTHS[j], STEPS[j], 2 * offset)


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def complete(task):
    if not all(p.is_file() for p in task.outputs):
        return False
    if task.stage == "ablation":
        target = task.outputs[0]
        n = 2 if task.name == "ablation_smoke" else 378
        return (read_json(target).get("chunks") == n and
                len(list((target.parent / "chunks").glob("*.csv"))) == n)
    hashes = set()
    for path in task.outputs:
        info = read_json(path)
        want = f"{info['corpus']}_{info['prompt']}_{info['steps']}_replay_{info['repeat']}_{info['method']}"
        if (not info["success"] or path.parent.name != want or
                not (path.parent / "tokens.csv").is_file()):
            raise ValueError(f"Invalid result in {path}")
        hashes.add(info["input_hash"])
    if len(hashes) != 1:
        raise ValueError(f"Methods used different input trajectories in {task.name}")
    return True


def source_hashes():
    sources = [HERE / f for f in ("revision_queue.py", "revision_power.py", "guard.py", "thermal.py", "ablation.py", "variants.py",
                                   "schedule.py", "scan/bench.py", "baseline/__init__.py",
                                   "corpus/__init__.py", "corpus/manifest.json")]
    for sub in ("kernel", "inference"):
        sources.extend(sorted(p for p in (HERE / sub).iterdir()
                              if p.suffix in (".py", ".cu") and not p.name.startswith("test_")))
    return {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources}


def deadline_utc(text):
    end = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return end.timestamp()


def quarantine(task, stamp, reason):
    """Remove interrupted pairs from analysis without deleting their raw files."""
    if task.stage not in ("first", "second", "pilot"):
        return
    excluded = RUNS / "inference" / "excluded" / (stamp + "_" + task.name)
    excluded.mkdir(parents=True, exist_ok=False)
    moved = []
    for path in task.outputs:
        folder = path.parent
        if folder.is_dir():
            if not folder.resolve().is_relative_to((RUNS / "inference").resolve()):
                raise RuntimeError("Unexpected path outside inference results")
            folder.rename(excluded / folder.name)
            moved.append(folder.name)
    power.record(excluded / "reason.json", dict(task=task.name, reason=reason, moved=moved))


def launch(task, logs, hashes, opts):
    deadline = opts.deadline_utc
    if (HERE.parent / "STOP").exists():
        raise SystemExit("STOP marker present")
    if source_hashes() != hashes:
        raise SystemExit("Source changed during the queue. Inspect the snapshot before resuming.")
    for log in (logs / "power").glob(task.name + "_*.json"):
        info = read_json(log)
        if info["status"] == "observing":
            raise SystemExit(f"Power record not closed: {log}. Check for a still active process or an interrupted pair.")
    if complete(task):
        print("Complete", task.name, flush=True)
        return
    remaining = None if deadline is None else deadline - time.time() - 5
    if remaining is not None and remaining < 10:
        raise SystemExit("Deadline reached")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = logs / f"{stamp}_{task.name}.log"
    print("Starting", task.name, path.name, flush=True)
    env = dict(os.environ)
    if opts.budget_hours is not None:
        env["QWEN_BUDGET_SECONDS"] = str(opts.budget_hours * 3600)
    if deadline is not None:
        env["QWEN_UTC_CUTOFF"] = str(deadline)
    if opts.adaptive_cooling:
        env.update(QWEN_COOL_LIMIT="78", QWEN_ADAPTIVE_COOLING="1")
    with path.open("xb") as fp:
        start = power.clocks()
        with subprocess.Popen([sys.executable, "-u", "guard.py", *task.command],
                              cwd=HERE, stdout=fp, stderr=subprocess.STDOUT, env=env) as guard:
            try:
                healthy = power.observe(guard.pid, task.name, initial=start)
                code = guard.wait()
            except BaseException:
                # Let the guard stop its child, reap it, then close the budget entry.
                (HERE.parent / "STOP").touch(exist_ok=True)
                guard.wait()
                quarantine(task, stamp, "interrupted supervision")
                raise
            if not healthy:
                quarantine(task, stamp, "suspension suspected during the protected pair")
                raise SystemExit("Suspension detected. Review the power log and STOP before resuming.")
    if code or not complete(task):
        print(path.read_text(encoding="utf8", errors="replace")[-2000:])
        raise SystemExit(f"Stopped at {task.name} (return code {code}). See {path}")
    if source_hashes() != hashes:
        raise SystemExit(f"Source changed while running {task.name}. Check results.")
    print("Finished", task.name, datetime.now().isoformat(timespec="seconds"), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=STAGES, nargs="+", default=STAGES[:3],
                     help="Default: ablation pilot first. Only first is used for the reported replay.")
    cli.add_argument("--only", nargs="+", help="Restrict to task names printed by --dry-run")
    cli.add_argument("--dry-run", action="store_true", help="Print commands, without importing torch or writing files")
    cli.add_argument("--deadline-utc", type=deadline_utc,
                     help="Optional UTC cutoff in ISO 8601 format, e.g. YYYY-MM-DDTHH:MM:SSZ")
    cli.add_argument("--adaptive-cooling", action="store_true",
                     help="Pause at 78 C, resume at 75/74/72 C for peaks below 83/85/87 C.")
    cli.add_argument("--budget-hours", type=int, help="Optional total ledger cap. Defaults to 24 hours.")
    opts = cli.parse_args()
    if opts.budget_hours is not None and opts.budget_hours <= 0:
        cli.error("Budget must be positive")
    selected = [t for t in tasks() if t.stage in opts.stage]
    if opts.only:
        missing = set(opts.only).difference(t.name for t in selected)
        if missing:
            cli.error(f"Unknown tasks for selected stages: {sorted(missing)}")
        selected = [t for t in selected if t.name in opts.only]
    if opts.dry_run:
        for t in selected:
            print(t.name, "python guard.py", *t.command)
        return
    logs = HERE / "logs" / "revision"
    logs.mkdir(parents=True, exist_ok=True)
    manifest = logs / "source_hashes.json"
    hashes = source_hashes()
    if manifest.exists():
        if read_json(manifest) != hashes:
            raise SystemExit("Revision sources differ from the previous run. Use a separate work directory.")
    else:
        with manifest.open("x", encoding="utf8") as fp:
            json.dump(hashes, fp, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
    for task in selected:
        launch(task, logs, hashes, opts)


if __name__ == "__main__":
    main()

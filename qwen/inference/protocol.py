"""CPU-only ordering and trajectory checks for the fixed-input replay."""
import hashlib
import json
import struct
from pathlib import Path

METHODS = ("lean", "balanced", "align", "fi", "fd8", "balanced_sep")
CORPORA = ("zh", "en", "code")
LENGTHS = (512, 4096, 8192, 16384, 32768, 65536)
STEPS = (2048, 4096, 8192, 8192, 8192, 8192)


def method_order(corpus, prompt, repeat):
    """Rows 0/1 and 2/3 are pairs of opposite orders."""
    if repeat not in range(4):
        raise ValueError("repeat must be 0, 1, 2 or 3")
    start = 2*CORPORA.index(corpus) + LENGTHS.index(prompt) + repeat//2
    row = tuple(METHODS[(start+k) % 6] for k in (0, 1, 5, 2, 4, 3))
    return row[::-1] if repeat % 2 else row


def orders(corpus, prompt, rounds, custom=None):
    indices = tuple(map(int, rounds.split(",")))
    if len(set(indices)) != len(indices) or any(i not in range(4) for i in indices):
        raise ValueError("pass distinct rounds from 0,1,2,3")
    if custom is None:
        return [(i, method_order(corpus, prompt, i)) for i in indices]
    rows = [tuple(x.strip() for x in row.split(",")) for row in custom.split(";")]
    if len(rows) != len(indices) or any(len(set(r)) != len(r) or not all(r) for r in rows):
        raise ValueError("supply one comma-separated list of distinct methods per round")
    return list(zip(indices, rows))


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate(obj, prompt_ids, corpus, steps, first, vocab, summary=None):
    """Check the *entire* source before taking any shorter benchmark prefix."""
    ids = obj.get("ids")
    if obj.get("backend") != "sdpa_grouped" or obj.get("prompt_hash") != digest(prompt_ids):
        raise ValueError("unexpected trajectory backend or prompt hash")
    if not isinstance(ids, list) or not 1 <= steps <= len(ids):
        raise ValueError("trajectory too short")
    if any(type(x) is not int or not 0 <= x < vocab for x in ids):
        raise ValueError("invalid token id")
    if ids[0] != first:
        raise ValueError("first replay token disagrees with prefill")
    full_hash = digest(prompt_ids + ids)
    if summary is not None:
        expected = dict(corpus=corpus, prompt=len(prompt_ids), steps=len(ids),
                        method="sdpa_grouped", mode="replay", success=True,
                        prompt_hash=digest(prompt_ids), input_hash=full_hash)
        for key, value in expected.items():
            if summary.get(key) != value:
                raise ValueError(f"source summary mismatch: {key}")
    elif obj.get("input_hash") != full_hash:
        raise ValueError("trajectory requires its grouped SDPA summary or an input_hash")
    return ids[:steps], full_hash

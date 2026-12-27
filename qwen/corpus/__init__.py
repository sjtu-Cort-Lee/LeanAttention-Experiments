"""CPU-only, deterministic Qwen3.5 corpus slices."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent
KINDS = ("zh", "en", "code")

@lru_cache(maxsize=3)
def _data(kind, fmt):
    if kind not in KINDS:
        raise ValueError(kind)
    name = f"{kind}.{fmt}"
    raw = (ROOT / name).read_bytes()
    meta = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))
    if hashlib.sha256(raw).hexdigest() != meta["files"][name]:
        raise ValueError(f"invalid corpus hash: {name}")
    return raw

def get_text(kind):
    return _data(kind, "txt").decode("utf8")

def _bounds(length, offset, n):
    if min(length, offset) < 0 or offset + length > n:
        raise ValueError(f"slice [{offset}, {offset + length}) outside {n} tokens")

def get_ids(kind, length, offset=0):
    """No BOS, EOS, chat template or padding. Return list[int]."""
    raw = _data(kind, "u32")
    _bounds(length, offset, len(raw)//4)
    return list(struct.unpack_from(f"<{length}I", raw, 4*offset))

def encode(tokenizer, kind, length, offset=0):
    ids = tokenizer.encode(get_text(kind), add_special_tokens=False)
    _bounds(length, offset, len(ids))
    return ids[offset:offset+length]

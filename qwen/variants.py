"""Fixed Qwen GQA variants. Each pair differs only in how partials are merged."""
from dataclasses import replace
import numpy as np

if __package__:
    from .schedule import make_plan, Plan
else:
    from schedule import make_plan, Plan

# (fused host reduction, separate reduction)
PAIRS = (("lean", "lean_sep"), ("align", "align_sep"),
         ("balanced", "balanced_sep"), ("fd8_fused", "fd8"), ("fd9_fused", "fd9"))
METHODS = tuple(m for pair in PAIRS for m in pair) + ("fi",)
FUSED = frozenset(a for a, _ in PAIRS)


def make_variant(method: str, length: int, blocks: int = 72) -> Plan:
    """Plan for one valid length. A prepared plan serves this whole ceil(L/64) bin.

    FD fixes the number of blocks per row and ignores the free grid setting.
    FI uses a reordered queue and must run with the separate reduction.
    kernels.prepare() checks the cooperative-launch limit for every fused plan.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown Qwen variant: {method!r}")
    base = method.removesuffix("_sep").removesuffix("_fused")
    splits = None
    if base.startswith("fd"):
        splits = int(base[2:])
        base = "fd"
    plan = make_plan([length], 8, 64, blocks, base, splits=splits)
    return replace(plan, fused=method in FUSED)


def checked_plans(length: int, blocks: int = 72) -> dict[str, Plan]:
    """Generate both paths independently and check all cuts, queue order and slots."""
    plans = {method: make_variant(method, length, blocks) for method in METHODS}
    for fused, separate in PAIRS:
        a, b = plans[fused], plans[separate]
        if not a.fused or b.fused or a.tile != b.tile:
            raise ValueError(f"Wrong execution modes for {fused} and {separate}")
        for attr in ("tasks", "cta_offsets", "head_offsets"):
            x, y = getattr(a, attr), getattr(b, attr)
            if x.dtype != y.dtype or not np.array_equal(x, y):
                raise ValueError(f"{attr} differs for {fused} and {separate}")
    return plans

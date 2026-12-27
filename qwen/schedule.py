"""CPU plans for equal-length decode. Q rows are logical, not physical KV heads.

Tasks use (query_head, global_begin, global_end_exclusive, slot). The kernel
adapter subtracts head * length from both endpoints before mapping Q to KV.
All choices, including FI queue order, depend only on the padded tile count.
"""
from dataclasses import dataclass
from hashlib import sha256
from heapq import heappop, heappush
from itertools import accumulate
from functools import lru_cache
from operator import index

import numpy as np


def _ceil(x, y):
    return (x + y - 1) // y


def _positive(x):
    x = index(x)
    if x <= 0:
        raise ValueError("expected a positive integer")
    return x


def _equal(n, g):
    # Microsoft ONNX Runtime lean_fwd_kernel.h: the first r CTAs get one extra tile.
    q, r = divmod(n, g)
    return [i * q + min(i, r) for i in range(g + 1)]


def _align(edges, g):
    """Among permutations of q/q+1, maximize boundary hits, then minimize L1 drift."""
    q, r = divmod(edges[-1], g)
    if r == 0:
        return _equal(edges[-1], g)
    boundaries = set(edges[1:-1])
    # After i CTAs with j long ones, the cut is iq+j, regardless of order.
    # Score is lexicographic (hits, negative distance from original cuts).
    old = {0: (0, 0)}
    parents = [{}]
    for i in range(1, g + 1):
        new, previous = {}, {}
        for j in range(max(0, i + r - g), min(i, r) + 1):
            p = j if j in old and (j - 1 not in old or old[j] >= old[j - 1]) else j - 1
            hits, drift = old[p]
            new[j] = hits + (i * q + j in boundaries), drift - (min(i, r) - j)
            previous[j] = p
        parents.append(previous)
        old = new
    cuts = [0] * (g + 1)
    j = r
    for i in range(g, 0, -1):
        cuts[i] = i * q + j
        j = parents[i][j]
    return cuts


@dataclass
class Plan:
    tasks: np.ndarray
    cta_offsets: np.ndarray
    head_offsets: np.ndarray
    fused: bool
    tile: int
    host_moves: int = 0
    chunk_tokens: int = 0

    @property
    def blocks(self):
        return len(self.cta_offsets) - 1

    def stats(self):
        fanin = np.diff(self.head_offsets)
        hosts, loads = [], []
        cross = 0
        for left, right in zip(self.cta_offsets, self.cta_offsets[1:]):
            segment = self.tasks[left:right]
            load = sum(_ceil(int(b - a), self.tile) for _, a, b, _ in segment)
            loads.append(load)
            cross += int(len(set(segment[:, 0])) > 1)
            if any(s == self.head_offsets[h] and fanin[h] > 1 for h, _, _, s in segment):
                hosts.append(load)
        # For LPT queues this metric is undefined; their task order isn't linear.
        hits = -1 if self.chunk_tokens else self.blocks - 1 - (len(self.tasks) - len(fanin))
        digest = sha256()
        for array in (self.tasks, self.cta_offsets, self.head_offsets):
            digest.update(array.tobytes())
        return dict(nblocks=self.blocks, cross_count=cross, partial_count=len(self.tasks),
                    max_tiles=max(loads), mean_host_tiles=sum(hosts) / max(1, len(hosts)),
                    max_host_tiles=max(hosts, default=0), max_fanin=int(max(fanin)),
                    host_moves=self.host_moves, boundary_hits=hits, host_count=len(hosts),
                    chunk_tokens=self.chunk_tokens, idle_count=loads.count(0),
                    plan_hash=digest.hexdigest())


def _partial_balance(t, h, g):
    """General DP if perfect alignment is impossible (not needed for G divisible by H).

    A state holds longs already issued, fan-in of the open row and maximum
    fan-in among finished rows. Compare complete paths by hits, worst fan-in,
    sum of squared fan-ins, fewer long split hosts, then distance from Lean.
    """
    q, r = divmod(t * h, g)
    if not r:
        return _equal(t * h, g)
    old = {(0, 0, 0): (0, 0, 0, 0)}
    parents = []
    for i in range(1, g + 1):
        new, prev = {}, {}
        for key, (hits, squares, hosts, drift) in old.items():
            j, active, peak = key
            a = (i - 1) * q + j
            for extra in (0, 1):
                k = j + extra
                if k > r or k < r - (g - i):
                    continue
                b = i * q + k
                done = b // t - a // t
                if done:
                    new_peak = max(peak, active + 1)
                    carry = int(b % t != 0)
                    cost = (active + 1) ** 2 + done - 1
                else:
                    new_peak, carry, cost = peak, active + 1, 0
                dest = (k, carry, new_peak)
                long_host = int(extra and b % t != 0 and a <= b - b % t)
                score = (hits + (b % t == 0), squares - cost,
                         hosts - long_host, drift - (min(i, r) - k))
                if dest not in new or score > new[dest]:
                    new[dest], prev[dest] = score, key
        old = new
        parents.append(prev)
    state = max(old, key=lambda s: (old[s][0], -s[2], *old[s][1:]))
    cuts = [0] * (g + 1)
    for i in range(g, 0, -1):
        cuts[i] = i * q + state[0]
        state = parents[i - 1][state]
    return cuts


@lru_cache(maxsize=4096)
def _cuts(t, h, g, method):
    """Work in tiles. The fast path is linear in the output size."""
    q, r = divmod(t * h, g)
    if method == "lean" or r == 0:
        return _equal(t * h, g)
    lo, hi = _ceil(t, q + 1), t // q
    if not lo * h <= g <= hi * h:
        if method == "align":
            return _align(list(range(0, t * h + 1, t)), g)
        return _partial_balance(t, h, g)
    # All rows can align. Each row may take any k in [lo,hi] with
    # t-k*q long blocks. Align places as many longs as possible early,
    # minimizing aggregate cut displacement exactly as in _align.
    loads = []
    for row in range(h):
        if method == "align":
            count = max(lo, g - len(loads) - (h - row - 1) * hi)
        else:
            # Balance the number of segments, attaining max fan-in ceil(g/h).
            count = g // h + (row >= h - g % h)
        longs = t - count * q
        short_first = int(method == "balanced" and count > 1 and longs < count)
        loads.extend([q] * short_first + [q + 1] * longs + [q] * (count - longs - short_first))
    return [0, *accumulate(loads)]


def make_plan(lengths, heads, tile, blocks, method, splits=None):
    """One sequence; heads counts output rows (8 for Qwen3.5-0.8B).

    FD uses splits CTAs per row, capped by its tile count. Other methods
    request blocks CTAs, capped by the total number of tiles. FI distributes
    chunks by descending padded length and estimated cost 2 + padded_tokens.
    """
    length, = lengths
    n, h, tile = _positive(length), _positive(heads), _positive(tile)
    if n * h > np.iinfo(np.int32).max:
        raise ValueError("logical token offset would overflow int32")
    t = _ceil(n, tile)
    g = min(_positive(blocks), t * h) if method != "fd" else None
    fused = method in ("lean", "align", "balanced")
    tasks, cta, by_head = [], [0], [0]
    chunk = 0
    if fused:
        cuts = _cuts(t, h, g, method)
        for a, b in zip(cuts, cuts[1:]):
            while a < b:
                row = a // t
                stop = min(b, (row + 1) * t)
                start = row * n + (a - row * t) * tile
                end = min((row + 1) * n, start + (stop - a) * tile)
                tasks.append((row, start, end, len(tasks)))
                if stop == (row + 1) * t:
                    by_head.append(len(tasks))
                a = stop
            cta.append(len(tasks))
    elif method == "fd":
        cuts = _equal(t, min(_positive(splits), t))
        for row in range(h):
            for i, j in zip(cuts, cuts[1:]):
                tasks.append((row, row * n + i * tile, row * n + min(n, j * tile), len(tasks)))
                cta.append(len(tasks))
            by_head.append(len(tasks))
    elif method == "fi":
        chunk = _ceil(h * t, g) * tile
        work = []
        for row in range(h):
            for a in range(0, n, chunk):
                cost = 2 + min(chunk, t * tile - a)
                work.append((cost, (row, row * n + a, row * n + min(n, a + chunk), len(work))))
            by_head.append(len(work))
        heap = [(0, i) for i in range(g)]
        queues = [[] for _ in range(g)]
        for cost, task in sorted(work, key=lambda x: -x[0]):
            load, i = heappop(heap)
            queues[i].append(task)
            heappush(heap, (load + cost, i))
        for queue in queues:
            tasks.extend(queue)
            cta.append(len(tasks))
    else:
        raise ValueError(f"unknown schedule {method!r}")
    return Plan(np.asarray(tasks, dtype=np.int32), np.asarray(cta, dtype=np.int32),
                np.asarray(by_head, dtype=np.int32), fused, tile, chunk_tokens=chunk)

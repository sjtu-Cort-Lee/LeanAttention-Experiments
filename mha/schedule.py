"""CPU schedules for single-query MHA. No GPU libraries are imported.

Logical output h * B + b owns one consecutive packed KV interval. A task is
(output_id, begin_token, end_token_exclusive, slot) in global token units.
Slots always follow KV order, even when execution order differs.
"""
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
from heapq import heappop, heappush
from itertools import accumulate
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


def _lighten(cuts, edges):
    """Move at most one tile per split output, preserving all CTA/output incidences."""
    moves = 0
    for lo, hi in zip(edges, edges[1:]):
        host = bisect_right(cuts, lo) - 1
        end = cuts[host + 1]
        if end >= hi or end - lo < 2:
            continue
        # All following pure CTAs of this output up to and including its end.
        stop = bisect_right(cuts, hi) - 1
        if host + 1 >= stop:
            continue
        target = min(range(host + 1, stop), key=lambda i: cuts[i + 1] - cuts[i])
        if cuts[target + 1] - cuts[target] > end - cuts[host]:
            continue
        # Shift the interval between donor and receiver left. Intermediate
        # CTAs get different tiles but keep their original amount of work.
        for k in range(host + 1, target + 1):
            cuts[k] -= 1
        moves += 1
    return moves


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


def make_plan(lengths, heads, tile, blocks, method, splits=None):
    """Plan 'lean', 'align', 'host', 'both', 'fd', or 'fi'. Lengths are per request.

    For FD only, splits is required and blocks is ignored. For other methods
    the requested grid is capped at the number of real tiles.
    """
    heads, tile = _positive(heads), _positive(tile)
    lengths = [_positive(n) for n in lengths] * heads
    if not lengths or sum(lengths) > np.iinfo(np.int32).max:
        raise ValueError("packed KV size must be positive and fit in int32")
    token = [0, *accumulate(lengths)]
    sizes = [_ceil(n, tile) for n in lengths]
    edges = [0, *accumulate(sizes)]
    g = min(_positive(blocks), edges[-1]) if method != "fd" else None
    fused = method in ("lean", "align", "host", "both")
    moves = chunk = 0
    tasks, cta, by_head = [], [0], [0]
    if fused:
        cuts = (_align(edges, g) if method in ("align", "both")
                else _equal(edges[-1], g))
        if method in ("host", "both"):
            moves = _lighten(cuts, edges)
        h = 0
        for left, right in zip(cuts, cuts[1:]):
            while left < right:
                stop = min(right, edges[h + 1])
                a = token[h] + (left - edges[h]) * tile
                b = min(token[h + 1], token[h] + (stop - edges[h]) * tile)
                tasks.append((h, a, b, len(tasks)))
                left = stop
                if left == edges[h + 1]:
                    h += 1
                    by_head.append(len(tasks))
            cta.append(len(tasks))
    elif method == "fd":
        splits = _positive(splits)
        for h, size in enumerate(sizes):
            cuts = _equal(size, min(splits, size))
            for i, j in zip(cuts, cuts[1:]):
                a, b = token[h] + i * tile, min(token[h + 1], token[h] + j * tile)
                tasks.append((h, a, b, len(tasks)))
                cta.append(len(tasks))
            by_head.append(len(tasks))
    elif method == "fi":
        # FlashInfer Algorithm 1, Tq=1. Round the mean KV length per CTA
        # up to a whole tile. Use scheduler.cuh cost_function(1, n) = 2+n.
        chunk = _ceil(token[-1], g * tile) * tile
        work = []
        for h in range(len(lengths)):
            for a in range(token[h], token[h + 1], chunk):
                work.append((h, a, min(a + chunk, token[h + 1]), len(work)))
            by_head.append(len(work))
        heap = [(0, i) for i in range(g)]
        queues = [[] for _ in range(g)]
        for item in sorted(work, key=lambda row: row[1] - row[2]):
            cost, i = heappop(heap)
            queues[i].append(item)
            heappush(heap, (cost + 2 + item[2] - item[1], i))
        for queue in queues:
            tasks.extend(queue)
            cta.append(len(tasks))
    else:
        raise ValueError(f"unknown method {method!r}")
    return Plan(np.asarray(tasks, dtype=np.int32), np.asarray(cta, dtype=np.int32),
                np.asarray(by_head, dtype=np.int32), fused, tile, moves, chunk)

"""Short-host schedule. Keep q/q+1 loads and favor short CTAs for split hosts."""
from bisect import bisect_right
from itertools import accumulate

import numpy as np

if __package__:
    from .schedule import Plan, _ceil, _equal, _positive
else:
    from schedule import Plan, _ceil, _equal, _positive


def _refined(edges, g):
    q, r = divmod(edges[-1], g)
    if not r:
        return _equal(edges[-1], g)
    old = {0: (0, 0, 0)}
    parents = [{}]
    for i in range(1, g + 1):
        new, prev = {}, {}
        for j in range(max(0, i + r - g), min(i, r) + 1):
            right = i * q + j
            start = edges[bisect_right(edges, right) - 1]
            # A long CTA ending inside a row hosts its reduction iff that
            # row began within the CTA, including its left endpoint.
            penalty = int(right - q - 1 <= start < right)
            if j - 1 in old:
                hits, hosts, drift = old[j - 1]
                long_score = (hits, hosts - penalty, drift)
            if j in old and (j - 1 not in old or old[j] >= long_score):
                prev[j] = j
                hits, hosts, drift = old[j]
            else:
                prev[j] = j - 1
                hits, hosts, drift = long_score
            new[j] = (hits + (start == right), hosts, drift - (min(i, r) - j))
        parents.append(prev)
        old = new
    cuts = [0] * (g + 1)
    j = r
    for i in range(g, 0, -1):
        cuts[i] = i * q + j
        j = parents[i][j]
    return cuts


def make_refined_plan(lengths, heads, tile, blocks):
    heads, tile = _positive(heads), _positive(tile)
    lengths = [_positive(n) for n in lengths] * heads
    if not lengths or sum(lengths) > np.iinfo(np.int32).max:
        raise ValueError("packed KV size must be positive and fit in int32")
    token = [0, *accumulate(lengths)]
    edges = [0, *accumulate(_ceil(n, tile) for n in lengths)]
    cuts = _refined(edges, min(_positive(blocks), edges[-1]))
    # Every segment ends on either a row edge or a CTA cut.
    points = sorted(set(edges).union(cuts))
    slot = {x: i for i, x in enumerate(points)}
    tasks = []
    for a, b in zip(points, points[1:]):
        h = bisect_right(edges, a) - 1
        first = token[h] + (a - edges[h]) * tile
        last = min(token[h + 1], first + (b - a) * tile)
        tasks.append((h, first, last, len(tasks)))
    return Plan(np.asarray(tasks, dtype=np.int32),
                np.asarray([slot[c] for c in cuts], dtype=np.int32),
                np.asarray([slot[e] for e in edges], dtype=np.int32), True, tile)

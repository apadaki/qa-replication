"""Query-aware placement: Algorithm 1 of the paper.

Fix the centroids and a probe count ell. Each learning query q probes its ell
best lists R(q). A demand pair (q, p) is a true neighbour p of q whose home
list q does not probe. A copy of p in a list j covers the demand pairs
(q, p) with j in R(q), and costs pi_j, the number of learning queries that
probe j: each of them will scan it. The cost-benefit greedy repeatedly adds
the copy that covers the most uncovered pairs per unit cost. Every prefix of
its order is the placement at that budget, so one run gives every size.

The paper starts from vanilla IVF, every vector stored in its home list. A
cold start (home=None) starts from an empty index instead: every pair (q, p)
is demand, and a vector the greedy never copies is not stored at all.
"""
import numba
import numpy as np


def instance(home, routes, gt, t):
    """The demand pairs and the copies that can cover them.

    home (n,): each vector's home list, or None for a cold start; routes
    (m, ell): the lists each learning query probes; gt (m, K): its true
    neighbours. Returns (cells, cells_of, cost): cells, sorted, are the
    eligible copies, copy c storing vector cells[c] // t in list cells[c] % t;
    row i of cells_of (pairs, ell) holds the copies that cover the i-th
    demand pair; cost[c] is the cost of copy c.
    """
    if home is None:
        q, k = np.nonzero(np.ones(gt.shape, bool))
    else:
        served = (home[gt][:, :, None] == routes[:, None, :]).any(2)
        q, k = np.nonzero(~served)
    p = gt[q, k].astype(np.int64)
    # eligible copies: (p, j) for every demand pair (q, p) and j in R(q)
    keys = p[:, None] * t + routes[q]
    cells, inverse = np.unique(keys.ravel(), return_inverse=True)
    small = len(cells) < np.iinfo(np.int32).max
    cells_of = inverse.reshape(keys.shape).astype(np.int32 if small else np.int64)
    cost = np.bincount(routes.ravel(), minlength=t)[cells % t].astype(np.float64)
    return cells, cells_of, cost


def greedy(home, routes, gt, t, max_copies=None):
    """The copies in the order the greedy adds them.

    Arguments as for instance(). Stops after max_copies copies, or when every
    demand pair is covered. Returns (points, lists, new, n_demand): the i-th
    copy stores points[i] in lists[i] and newly covers new[i] of the n_demand
    demand pairs.
    """
    cells, cells_of, cost = instance(home, routes, gt, t)
    sel, new = order(cells_of, cost, max_copies)
    return cells[sel] // t, cells[sel] % t, new, len(cells_of)


def order(cells_of, cost, max_copies=None):
    """The greedy on an instance(): the copies it adds, in order, as indices
    into cost, and how many demand pairs each newly covers."""
    ptr = np.zeros(len(cost) + 1, np.int64)
    np.cumsum(np.bincount(cells_of.ravel(), minlength=len(cost)), out=ptr[1:])
    # incidence: the demand pairs each copy covers
    pairs = (np.argsort(cells_of.ravel(), kind="stable") // cells_of.shape[1]).astype(np.int32)
    limit = len(cost) if max_copies is None else min(max_copies, len(cost))
    return _greedy(ptr, pairs, cells_of, cost, limit)


@numba.njit
def _greedy(ptr, pairs, cells_of, cost, limit):
    # An indexed min-heap on key = -gain / cost. Gains only fall, so keys only
    # rise, and sifting an updated copy down restores the heap.
    nc = len(cost)
    gain = ptr[1:] - ptr[:-1]
    key = -gain / cost
    heap = np.arange(nc)
    pos = np.arange(nc)
    for i in range(nc // 2 - 1, -1, -1):
        _sift_down(heap, pos, key, i, nc)
    covered = np.zeros(cells_of.shape[0], np.bool_)
    sel = np.empty(limit, np.int64)
    new = np.empty(limit, np.int64)
    size, ns = nc, 0
    while ns < limit:
        c = heap[0]
        if gain[c] == 0:            # nothing left to cover
            break
        size -= 1
        heap[0] = heap[size]
        pos[heap[0]] = 0
        _sift_down(heap, pos, key, 0, size)
        sel[ns], new[ns] = c, gain[c]
        ns += 1
        for e in range(ptr[c], ptr[c + 1]):
            d = pairs[e]
            if covered[d]:
                continue
            covered[d] = True
            for c2 in cells_of[d]:
                if c2 != c:
                    gain[c2] -= 1
                    key[c2] = -gain[c2] / cost[c2]
                    _sift_down(heap, pos, key, pos[c2], size)
    return sel[:ns], new[:ns]


@numba.njit
def _sift_down(heap, pos, key, i, size):
    while True:
        s, l = i, 2 * i + 1
        if l < size and key[heap[l]] < key[heap[s]]:
            s = l
        if l + 1 < size and key[heap[l + 1]] < key[heap[s]]:
            s = l + 1
        if s == i:
            return
        heap[i], heap[s] = heap[s], heap[i]
        pos[heap[i]], pos[heap[s]] = i, s
        i = s

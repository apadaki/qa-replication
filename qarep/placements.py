"""Query-agnostic placement rules: in which lists to store each base vector.

Every rule keeps each vector in its home list, the list of its nearest
centroid, and may add copies to other lists. All geometry is L2 on the base
vectors, like the home assignment, whatever metric the queries use. A
placement is returned as arrays (points, lists), one entry per stored copy.

Notation: x is a base vector, c its home centroid and c' another centroid;
r = x - c and r' = x - c' are the residuals.
"""
from dataclasses import dataclass

import faiss
import numba
import numpy as np


@dataclass
class Candidates:
    """The k nearest centroids of every base vector, nearest first."""
    ids: np.ndarray     # (n, k) int64; ids[:, 0] is the home list
    dist2: np.ndarray   # (n, k) float64, ||r'||^2
    dot: np.ndarray     # (n, k) float64, <r, r'>


CANDIDATES = 64     # nearest centroids kept per vector


def home(base, centroids):
    """Each vector's home list, its L2-nearest centroid, ranked as in
    candidates(): faiss can break float near-ties differently for other k,
    and every method must agree on the home list."""
    return faiss.knn(base, centroids, CANDIDATES)[1][:, 0]


def candidates(base, centroids, k=CANDIDATES):
    ids = faiss.knn(base, centroids, k)[1]
    dist2, dot = _residuals(base, centroids, ids)
    return Candidates(ids, dist2, dot)


@numba.njit(parallel=True)
def _residuals(base, centroids, ids):
    n, k = ids.shape
    dist2 = np.zeros((n, k))
    dot = np.zeros((n, k))
    for i in numba.prange(n):
        c = centroids[ids[i, 0]]
        for s in range(k):
            cs = centroids[ids[i, s]]
            for a in range(base.shape[1]):
                r, rs = base[i, a] - np.float64(c[a]), base[i, a] - np.float64(cs[a])
                dist2[i, s] += rs * rs
                dot[i, s] += r * rs
    return dist2, dot


def _entries(ids, keep):
    """The entries (i, ids[i, s]) for every candidate slot with keep[i, s]."""
    points = np.broadcast_to(np.arange(len(ids))[:, None], ids.shape)
    return points[keep], ids[keep]


def _home_plus(cand, slot):
    """Each vector in its home list and in candidate slot[i]."""
    keep = np.zeros(cand.ids.shape, bool)
    keep[:, 0] = True
    keep[np.arange(len(slot)), slot] = True
    return _entries(cand.ids, keep)


def top_r(cand, r):
    """Each vector in its r nearest lists; r = 1 is vanilla IVF."""
    keep = np.zeros(cand.ids.shape, bool)
    keep[:, :r] = True
    return _entries(cand.ids, keep)


def soar(base, centroids, home, lams, chunk=8192):
    """SOAR (Sun et al., NeurIPS 2023): one extra copy, in the list c' != c
    that minimises ||r'||^2 + lam <r, r'>^2 / ||r||^2 over all lists, which
    favours r' orthogonal to r. Returns one placement per lam in lams; a
    single product x C^T per chunk serves them all, since
    <r, r'> = ||x||^2 - <x, c> - <x, c'> + <c, c'>."""
    C = centroids.astype(np.float64)
    CC, C2 = C @ C.T, (C ** 2).sum(1)
    lams = np.asarray(lams, np.float64)
    spill = np.empty((len(lams), len(base)), np.int64)
    for s in range(0, len(base), chunk):
        x = base[s:s + chunk].astype(np.float64)
        spill[:, s:s + chunk] = _soar_spill(x @ C.T, (x ** 2).sum(1), home[s:s + chunk],
                                            C2, CC, lams)
    points = np.repeat(np.arange(len(base)), 2)
    return [(points, np.stack([home, sp], 1).ravel()) for sp in spill]


@numba.njit(parallel=True)
def _soar_spill(xc, x2, home, C2, CC, lams):
    n, t = xc.shape
    spill = np.empty((len(lams), n), np.int64)
    for i in numba.prange(n):
        h = home[i]
        r2 = x2[i] - 2 * xc[i, h] + C2[h]                       # ||r||^2
        if r2 <= 0:
            r2 = 1.0
        best = np.full(len(lams), np.inf)
        for j in range(t):
            if j == h:
                continue
            dist2 = x2[i] - 2 * xc[i, j] + C2[j]                # ||r'||^2
            dot = x2[i] - xc[i, h] - xc[i, j] + CC[h, j]        # <r, r'>
            penalty = dot * dot / r2
            for k in range(len(lams)):
                loss = dist2 + lams[k] * penalty
                if loss < best[k]:
                    best[k] = loss
                    spill[k, i] = j
    return spill


def spann(cand, centroids, eps, rng=True, max_copies=8):
    """SPANN (Chen et al., NeurIPS 2021): walk the candidates nearest first and
    store x in c' while ||r'|| <= (1 + eps) ||r|| (the closure) and, with
    rng, unless a list already chosen has a centroid c'' with
    ||c' - c''|| <= ||r'|| (SPANN's RNG rule at SPTAG's factor 1), in at most
    max_copies lists. Without rng this is plain eps-closure."""
    cc = faiss.pairwise_distances(centroids, centroids).astype(np.float64)
    keep = _spann_keep(cand.ids, cand.dist2, cc, (1 + eps) ** 2, rng,
                       max_copies)
    return _entries(cand.ids, keep)


@numba.njit(parallel=True)
def _spann_keep(ids, dist2, cc, ratio2, rng, max_copies):
    n, k = ids.shape
    keep = np.zeros((n, k), np.bool_)
    for i in numba.prange(n):
        chosen = 0
        for s in range(k):
            if chosen == max_copies or dist2[i, s] > ratio2 * dist2[i, 0]:
                break
            ok = True
            for u in range(s):
                if rng and keep[i, u] and cc[ids[i, u], ids[i, s]] <= dist2[i, s]:
                    ok = False
                    break
            if ok:
                keep[i, s] = True
                chosen += 1
    return keep


def rairs(cand, lam=0.5, n_cands=10, strict=False):
    """RAIRS's AIR rule (Yang & Chen, SIGMOD 2026): among the n_cands nearest
    lists, store a copy in the c' that minimises ||r'||^2 + lam <r, r'>, which
    favours r' opposite to r. The home list itself scores (1 + lam) ||r||^2:
    unless strict, a vector whose home list scores lowest keeps one copy."""
    loss = cand.dist2[:, :n_cands] + lam * cand.dot[:, :n_cands]
    if strict:
        loss[:, 0] = np.inf
    return _home_plus(cand, np.argmin(loss, axis=1))

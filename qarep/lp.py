"""How far from optimal the greedy is: the exact LP relaxation of its own
instance (the paper's Appendix C), solved by Lagrangian decomposition.

At the budget B a prefix of the greedy spends, the LP

    max  sum_g n_g y_g
    s.t. y_g <= sum_{c in S_g} x_c    for every group g of demand pairs
                                      covered by the same copies S_g
         sum_c cost_c x_c <= B
         0 <= x, y <= 1

bounds every placement of that budget from above, and the prefix is an
integral feasible point, so greedy <= LP. A demand pair concerns one vector,
and so do the copies that cover it, so only the budget row couples
different vectors: for a price lam on it the LP splits into one small LP per
vector, solved here in parallel chunks with HiGHS's dual simplex, and lam is
found by bisection on whether the solution spends more than B. Neither bound
is taken from the solver:
  upper(lam) = lam B + sum_g max(0, n_g - u_g)
                     + sum_c max(0, sum_{g with c in S_g} u_g - lam cost_c)
    holds for any u >= 0 (weak duality); u are the chunk LPs' row duals;
  lower = f(theta x_lo + (1 - theta) x_hi), the per-vector solutions at the
    two ends of the final bracket mixed to spend exactly B, with f evaluated
    exactly on the instance.

Ported from Jiaming's lp_decomp.py (the qa-ivf experiments).
"""
import math
import multiprocessing as mp
import time

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

# shared with the forked workers: the groups, their sizes, the costs, and the
# chunk boundaries in groups and in copies
_G = {}


def _fsum(a):
    return math.fsum(np.asarray(a, np.float64).tolist())


def _solve_chunk(args):
    k, lam = args
    g0, g1 = _G["ch_g"][k], _G["ch_g"][k + 1]
    c0, c1 = _G["ch_c"][k], _G["ch_c"][k + 1]
    grp = _G["groups"][g0:g1] - c0
    ng, cost = _G["n_g"][g0:g1], _G["cost"][c0:c1]
    gk, p = grp.shape
    ck = c1 - c0
    # variables (x for the chunk's copies, y for its groups); rows y_g - x_c <= 0
    a = sp.csr_matrix(
        (np.r_[-np.ones(gk * p), np.ones(gk)],
         (np.r_[np.repeat(np.arange(gk), p), np.arange(gk)],
          np.r_[grp.ravel(), ck + np.arange(gk)])),
        shape=(gk, ck + gk))
    res = linprog(np.r_[lam * cost, -ng], A_ub=a, b_ub=np.zeros(gk), bounds=(0, 1),
                  method="highs-ds")
    if res.status != 0:
        raise RuntimeError(f"chunk {k} lam {lam}: {res.message}")
    x = np.clip(res.x[:ck], 0.0, 1.0)
    u = np.maximum(-np.asarray(res.ineqlin.marginals), 0.0)
    red = np.bincount(grp.ravel(), weights=np.repeat(u, p), minlength=ck) - lam * cost
    upper = _fsum(np.maximum(0.0, ng - u)) + _fsum(np.maximum(0.0, red))
    return k, upper, _fsum(cost * x), x


def greedy_vs_lp(cells_of, cost, cell_vec, sel, workers=32, chunk=20000, tol=1e-9,
                 max_iters=80, log=print):
    """The greedy's coverage against the LP optimum at the budget it spends.

    cells_of (pairs, ell), cost: an instance from qarep.query_aware.instance;
    cell_vec: each copy's vector, non-decreasing; sel: the copies of the
    greedy's prefix. Returns a dict of counts of demand pairs (greedy,
    lp_lower, lp_upper), their ratio greedy / lp_upper, and the search trace.
    """
    t0 = time.perf_counter()
    n_pairs, p = cells_of.shape
    nc = len(cost)
    assert np.all(np.diff(cell_vec) >= 0), "copies are not sorted by vector"
    assert len(sel) > 0, "an empty prefix spends nothing, and the LP covers nothing either"
    chosen = np.zeros(nc, bool)
    chosen[sel] = True
    f_greedy = int(chosen[cells_of].any(axis=1).sum())
    budget = _fsum(cost[sel])

    groups, n_g = np.unique(np.sort(cells_of, axis=1), axis=0, return_counts=True)
    n_g = n_g.astype(np.float64)
    gv = cell_vec[groups]
    assert np.all(gv == gv[:, :1]), "a demand pair spans two vectors"
    gv = gv[:, 0]
    # chunks of about `chunk` groups, cut where a new vector starts; a vector's
    # copies are contiguous, so each chunk's groups use only its own copies
    starts = np.flatnonzero(np.r_[True, gv[1:] != gv[:-1]])
    cuts = [0]
    for s in starts[1:]:
        if s - cuts[-1] >= chunk:
            cuts.append(int(s))
    ch_g = np.array(cuts + [len(groups)], np.int64)
    ch_c = np.r_[np.searchsorted(cell_vec, gv[ch_g[:-1]]), nc].astype(np.int64)
    assert np.all(groups[ch_g[1:] - 1].max(axis=1) < ch_c[1:])
    _G.update(groups=groups, n_g=n_g, cost=cost, ch_g=ch_g, ch_c=ch_c)
    n_chunks = len(ch_g) - 1
    log(f"LP: {n_pairs:,} demand pairs in {len(groups):,} groups, {nc:,} copies, "
        f"budget {budget:.4f}, greedy covers {f_greedy:,}; {n_chunks} chunks")

    def f_exact(x):
        return _fsum(n_g * np.minimum(1.0, x[groups].sum(axis=1)))

    with mp.get_context("fork").Pool(workers) as pool:
        def evaluate(lam):
            x = np.empty(nc)
            ups, spends = [], []
            for k, up, spend, xk in pool.imap_unordered(
                    _solve_chunk, [(k, lam) for k in range(n_chunks)]):
                ups.append(up)
                spends.append(spend)
                x[ch_c[k]:ch_c[k + 1]] = xk
            return lam * budget + math.fsum(ups), math.fsum(spends), x

        # spend falls from everything near lam = 0 to nothing at lam_hi
        gain = np.bincount(groups.ravel(), weights=np.repeat(n_g, p), minlength=nc)
        lam_hi = float((gain / cost).max()) * 1.0001
        lam_lo = lam_hi * 1e-12
        best_up, best_lam, lower = math.inf, None, -math.inf
        x_lo = x_hi = sp_lo = sp_hi = None
        trace = []
        for it in range(max_iters):
            lam = (math.sqrt(lam_lo * lam_hi) if lam_hi / lam_lo > 1.5
                   else 0.5 * (lam_lo + lam_hi))
            s0 = time.perf_counter()
            up, spend, x = evaluate(lam)
            if up < best_up:
                best_up, best_lam = up, lam
            if spend > budget:
                lam_lo, x_lo, sp_lo = lam, x, spend
            else:
                lam_hi, x_hi, sp_hi = lam, x, spend
            if x_hi is not None:
                if x_lo is not None and sp_lo > sp_hi:
                    th = (budget - sp_hi) / (sp_lo - sp_hi)
                    xm = th * x_lo + (1 - th) * x_hi
                    s = _fsum(cost * xm)
                    if s > budget:
                        xm *= budget / s
                    lower = max(lower, f_exact(xm))
                lower = max(lower, f_exact(x_hi))
            gap = (best_up - lower) / best_up if lower > 0 else math.inf
            trace.append(dict(it=it, lam=lam, spend=spend, upper=up, best_upper=best_up,
                              lower=lower, gap=gap, seconds=time.perf_counter() - s0))
            log(f"  it {it:2d} lam {lam:.4e} spend {spend:12.4f} upper {best_up:,.3f} "
                f"lower {lower:,.3f} gap {gap:.1e}")
            if gap <= tol:
                break
    _G.clear()
    return dict(solver=f"HiGHS dual simplex (scipy {scipy.__version__} linprog, "
                       "highs-ds) on per-vector LPs; Lagrangian search on the budget",
                n_demand=int(n_pairs), n_groups=int(len(groups)), n_copies=int(nc),
                n_chosen=int(len(sel)), budget=budget, greedy=f_greedy,
                lp_lower=lower, lp_upper=best_up, lam=best_lam,
                gap=(best_up - lower) / best_up, ratio=f_greedy / best_up,
                iterations=len(trace), seconds=time.perf_counter() - t0, trace=trace)

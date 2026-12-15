"""IVF with a popular set: every query scans the R base vectors of most mass,
and probes its ell nearest lists, which hold every other vector.

    OMP_NUM_THREADS=32 NUMBA_NUM_THREADS=32 python -m scripts.hybrid llama-128-ip

Same clustering and probe rule as scripts/baselines.py. The R vectors of most
mass (ties by id) leave their home lists for a set every query scans, so the
index holds each vector once. A vector's mass counts the learning (query,
neighbour) pairs it is the neighbour of: all of them ("plain", as in
scripts/popular.py), or only those vanilla IVF misses when the learning query
probes ell_train lists ("residual<ell_train>": the demand pairs query-aware
IVF covers). A test query finds a neighbour if it is in the set or in a probed
list, so recall is exact; candidates are R plus the entries of the probed
lists. Every R of a log-spaced grid is scored at every ell: R = 0 is vanilla
IVF (checked against baselines.json), ell = 0 the popularity baseline
(checked against popular.json). Writes results/<dataset>/hybrid.json: per
mass, the cheapest (R, ell) reaching each recall, as in collect.curves().
"""
import argparse
import json
import os

import numpy as np

from qarep import ivf, placements as P
from scripts import common

ELL_TRAIN = (1, 2, 4)
GRID = 400            # R values, log-spaced from 10 to n, and R = 0


def masses(home, learn, learn_gt, centroids, metric, chunk=1 << 18):
    """Each vector's mass, by name: its count of learning pairs ("plain"),
    and per ell_train of those whose home list the learning query does not
    probe ("residual<ell_train>")."""
    n, res = len(home), {e: np.zeros(len(home), np.int64) for e in ELL_TRAIN}
    for s in range(0, len(learn), chunk):
        routes = ivf.route(learn[s:s + chunk], centroids, metric, max(ELL_TRAIN))
        gt = learn_gt[s:s + chunk]
        hit = home[gt][:, :, None] == routes[:, None, :]
        for e in ELL_TRAIN:
            res[e] += np.bincount(gt[~hit[:, :, :e].any(2)], minlength=n)
    return dict(plain=np.bincount(learn_gt.ravel(), minlength=n),
                **{f"residual{e}": m for e, m in res.items()})


def popular(mass, R):
    """The R vectors of most mass, ties by id."""
    return np.argsort(-mass, kind="stable")[:R]


def frontier(recall, cand, R, ell):
    """The cheapest point reaching each recall, thinned as common.thin()."""
    recall, cand = recall.ravel(), cand.ravel()
    o = np.lexsort((-recall, cand))
    # only points that raise the recall can be kept: drop the rest before building rows
    o = o[recall[o] > np.maximum.accumulate(np.r_[-1.0, recall[o][:-1]])]
    r_, l_ = np.unravel_index(o, (len(R), len(ell)))
    return common.thin([dict(recall=float(recall[i]), candidates=float(cand[i]), R=int(R[a]),
                             ell=int(ell[b])) for i, a, b in zip(o, r_, l_)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    log = common.Log()
    ds, t, centroids, learn, learn_gt, info = common.setup(args.dataset, "base", log)
    n, (nq, k) = len(ds.base), ds.gt.shape
    home = P.home(ds.base, centroids)
    del ds.base
    folder = os.path.join(args.out, ds.name)
    routes = ivf.route(ds.test, centroids, ds.metric, t)            # every list, best first
    pos = np.empty_like(routes)
    np.put_along_axis(pos, routes, np.arange(t)[None, :].repeat(nq, 0), 1)
    gpos = np.take_along_axis(pos, home[ds.gt], 1)                    # where each neighbour's list is probed
    # probes[r, j]: test queries whose r-th probe is list j
    probes = np.bincount((np.arange(t)[None, :] * t + routes).ravel(),
                         minlength=t * t).reshape(t, t)
    sizes = np.bincount(home, minlength=t)

    mass_of = masses(home, learn, learn_gt, centroids, ds.metric)
    log(f"masses: " + ", ".join(f"{name} {int((m > 0).sum()):,} vectors"
                                for name, m in mass_of.items()))
    R = np.unique(np.r_[0, np.round(np.geomspace(10, n, GRID))].astype(np.int64))
    ells = np.arange(t + 1)

    base = json.load(open(os.path.join(folder, "baselines.json")))
    ivf_rows = next(r["rows"] for r in base["runs"] if r["method"] == "ivf")
    pop = json.load(open(os.path.join(folder, "popular.json")))
    out = dict(dataset=ds.name, n=n, t=t, n_test=nq, k=k, n_learn=len(learn_gt),
               kmeans=info, ell_train=list(ELL_TRAIN), R=R.tolist(), masses={})
    for name, mass in mass_of.items():
        order = popular(mass, n)
        rank = np.empty(n, np.int64)
        rank[order] = np.arange(n)
        grank = rank[ds.gt]
        recall = np.empty((len(R), t + 1))
        cand = np.empty((len(R), t + 1))
        for i, r in enumerate(R):
            moved = grank < r
            hist = np.bincount(gpos[~moved], minlength=t)
            recall[i] = (moved.sum() + np.r_[0, np.cumsum(hist)]) / (nq * k)
            left = sizes - np.bincount(home[order[:r]], minlength=t)
            cand[i] = r + np.r_[0, np.cumsum(probes @ left)] / nq
        # checks: R = 0 is vanilla IVF; ell = 0 the popularity baseline
        for row in ivf_rows:
            assert abs(recall[0, row["ell"]] - row["recall"]) < 1e-9, (name, row)
            assert abs(cand[0, row["ell"]] - row["entries"]) < 1e-6 * row["entries"], (name, row)
        if name == "plain":
            ref = dict(zip(pop["curve"]["R"], pop["curve"]["recall"]))
            for i, r in enumerate(R):
                if r in ref:
                    assert abs(recall[i, 0] - ref[r]) < 1e-9, (r, recall[i, 0], ref[r])
        rows = frontier(recall, cand, R, ells)
        out["masses"][name] = dict(support=int((mass > 0).sum()), frontier=rows)
        log(f"{name}: " + "; ".join(
            f"{target}: {next((f'{x['candidates']:,.0f} (R {x['R']:,}, ell {x['ell']})' for x in rows if x['recall'] >= target), '-')}"
            for target in common.TARGETS))
    with open(os.path.join(folder, "hybrid.json"), "w") as f:
        json.dump(out, f, indent=1)
    log(f"wrote {folder}/hybrid.json")


if __name__ == "__main__":
    main()

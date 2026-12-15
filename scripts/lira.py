"""LIRA (Zeng et al., WWW 2025) on the same lists: its learned router and its
learned redundancy, crossed with the centroid router and query-aware IVF's
placement. Exact candidates, not timed.

    OMP_NUM_THREADS=32 NUMBA_NUM_THREADS=32 python -m scripts.lira llama-128-ip

Same clustering and lists as scripts/baselines.py. The router is LIRA's
two-branch MLP (MLP_2_Input in model_probing.py of
github.com/SimoneZeng/LIRA-ANN-search): from the query vector and its
standardized distances to the t centroids (L2, or minus the inner product on
"ip" data, as the probe rule ranks them) to one probability per list that the
list holds one of the query's k nearest. BCE loss, Adam at lr 1e-4, batch
512, shuffled, at least 10 epochs and STEPS steps. It is trained on
  base    a random 20% of the base vectors and their k nearest among the base
          vectors other than themselves (LIRA trains on base vectors); on the
          in-distribution datasets this is the learning set
  learn   the learning queries of query-aware IVF, on the datasets whose
          learning set is a query log (elsewhere the same as base)
Placements, each at the sizes SIZES (entries per vector):
  none        vanilla IVF, each vector in its home list
  lira        LIRA's learned redundancy: the vectors to which the router
              (run on the vector) gives the most lists of probability > 1/2
              each get one copy, in their most probable other list if its
              probability is > 1/2 (as the code; the router is not retrained)
  qa          query-aware IVF's warm greedy, the learning queries probing
              their ell_train nearest lists (scripts/query_aware.py)
  qa-router   the same greedy, the learning queries probing their ell_train
              most probable lists under the router
Probe rules: centroid (the ell nearest lists), threshold (LIRA's: the lists
of probability > sigma) and top (the ell most probable lists). Recall and
candidates (entries scanned, every copy counted) are exact, as in
ivf.evaluate(); the router's cost is not counted, as the ranking of the
centroids is not. Writes results/<dataset>/lira.json: per (router, rule,
placement) the cheapest setting reaching each recall, thinned as
collect.curves(). Routers and base-vector neighbours are cached in --cache.
"""
import argparse
import json
import math
import os
import time

import faiss
import h5py
import numba
import numpy as np
import torch
from torch import nn

from qarep import data, ivf, placements as P, query_aware as qa
from scripts import common

# numba's OpenMP layer and torch's OpenMP runtime nest their thread teams
# (threads squared) once both have run; numba's own layer does not
numba.config.THREADING_LAYER = "workqueue"

SIZES = (1.03, 1.1, 1.25, 1.5, 2.0)
ELL_TRAIN = (1, 2, 4)
BASE_FRACTION = 0.2
EPOCHS, STEPS, BATCH, LR = 10, 20_000, 512, 1e-4
SIGMAS = np.unique(np.round(np.r_[np.geomspace(1e-4, 0.1, 25), np.arange(0.1, 1.0, 0.02)], 6))
SEED = 1234


class Router(nn.Module):
    """LIRA's MLP_2_Input, returning logits (the sigmoid is in the loss)."""

    def __init__(self, t, d):
        super().__init__()
        self.distance_net = nn.Sequential(nn.Linear(t, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.vector_net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, t))

    def forward(self, dist, vec):
        return self.fc(torch.cat((self.distance_net(dist), self.vector_net(vec)), 1))


class Features:
    """Each query's distances to the centroids, standardized by the mean and
    deviation over the training queries (LIRA's StandardScaler)."""

    def __init__(self, centroids, metric, train, chunk=1 << 14):
        self.c = torch.from_numpy(centroids)
        self.c2 = (self.c ** 2).sum(1)
        self.ip = metric == "ip"
        s = s2 = 0
        for i in range(0, len(train), chunk):
            f = self.raw(torch.from_numpy(train[i:i + chunk])).double()
            s, s2 = s + f.sum(0), s2 + (f ** 2).sum(0)
        mean = s / len(train)
        std = (s2 / len(train) - mean ** 2).clamp(min=0).sqrt()
        self.mean, self.std = mean.float(), torch.where(std > 0, std, 1).float()

    def raw(self, x):
        dot = x @ self.c.T
        if self.ip:
            return -dot
        return ((x ** 2).sum(1, keepdim=True) - 2 * dot + self.c2).clamp(min=0).sqrt()

    def __call__(self, x):
        return (self.raw(x) - self.mean) / self.std


def train_router(x, gt, home, centroids, metric, test, test_gt, log):
    """Fit the router on queries x whose true neighbours are gt."""
    torch.manual_seed(SEED)
    (m, d), t = x.shape, len(centroids)
    feats = Features(centroids, metric, x)
    model = Router(t, d)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()
    labels_of = lambda g: torch.zeros(len(g), t).scatter_(1, torch.from_numpy(home[g]), 1.0)
    per_epoch = math.ceil(m / BATCH)
    epochs = max(EPOCHS, math.ceil(STEPS / per_epoch))
    rng = np.random.default_rng(SEED)
    tx, ty = torch.from_numpy(test), labels_of(test_gt)
    history = []
    for epoch in range(epochs):
        s0, total = time.perf_counter(), 0.0
        model.train()
        perm = rng.permutation(m)
        for b in range(per_epoch):
            idx = np.sort(perm[b * BATCH:(b + 1) * BATCH])
            xb = torch.from_numpy(x[idx])
            loss = loss_fn(model(feats(xb), xb), labels_of(gt[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            test_loss = loss_fn(model(feats(tx), tx), ty).item()
        history.append(dict(epoch=epoch, train_loss=total / per_epoch, test_loss=test_loss,
                            seconds=time.perf_counter() - s0))
        log(f"  epoch {epoch}: train loss {total / per_epoch:.5f}, test loss {test_loss:.5f}, "
            f"{time.perf_counter() - s0:.0f}s")
    return model, feats, dict(n_train=m, epochs=epochs, steps=epochs * per_epoch, history=history)


def infer(model, feats, x, reduce, chunk=8192):
    """reduce(probabilities, start) over x in chunks, without gradients."""
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            xb = torch.from_numpy(x[i:i + chunk])
            reduce(torch.sigmoid(model(feats(xb), xb)), i)


def base_sample(base, metric, k, cache, log):
    """A random BASE_FRACTION of the base vectors and their k nearest among
    the base vectors, themselves excluded."""
    if os.path.exists(cache):
        z = np.load(cache)
        return z["ids"], z["gt"]
    n = len(base)
    ids = np.sort(np.random.default_rng(SEED).choice(n, int(BASE_FRACTION * n), replace=False))
    log(f"exact {k} nearest of {len(ids):,} base vectors")
    gt = np.empty((len(ids), k), np.int64)
    fm = faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    chunk = 1 << 16
    for s in range(0, len(ids), chunk):
        nb = faiss.knn(base[ids[s:s + chunk]], base, k + 1, metric=fm)[1]
        own = nb == ids[s:s + chunk, None]
        # drop the vector itself, or the farthest if it is not among them
        own[~own.any(1), -1] = True
        gt[s:s + chunk] = nb[~own].reshape(-1, k)
    np.savez(cache, ids=ids, gt=gt)
    return ids, gt


@numba.njit(parallel=True)
def _first(pos, gt, vptr, vlists):
    """The probe position at which each true neighbour is first found."""
    nq, k = gt.shape
    out = np.empty((nq, k), np.int64)
    for q in numba.prange(nq):
        for i in range(k):
            p, b = gt[q, i], pos.shape[1]
            for e in range(vptr[p], vptr[p + 1]):
                b = min(b, pos[q, vlists[e]])
            out[q, i] = b
    return out


def evaluate(routes, pos, gt, home, copies, t, probs=None):
    """Recall and entries of vanilla IVF plus copies (points, lists) when each
    query probes a prefix of its routes: every length ell (rows of "ell"),
    or with probs, the lists of probability > sigma (rows of "sigma")."""
    (nq, k), n = gt.shape, len(home)
    points, lists = np.r_[np.arange(n), copies[0]], np.r_[home, copies[1]]
    order = np.argsort(points, kind="stable")
    vptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(points, minlength=n), out=vptr[1:])
    first = _first(pos, gt, vptr, lists[order])
    sizes = np.bincount(lists, minlength=t)
    csize = np.zeros((nq, t + 1))
    np.cumsum(sizes[routes], axis=1, out=csize[:, 1:])
    hist = np.bincount(first.ravel(), minlength=t + 1)[:t]
    out = dict(ell=dict(param=np.arange(t + 1),
                        recall=np.r_[0, np.cumsum(hist)] / (nq * k),
                        entries=csize.mean(0)))
    if probs is not None:
        cut = (probs[:, None, :] > SIGMAS[None, :, None]).sum(2)          # (nq, sigmas)
        found = (first[:, None, :] < cut[:, :, None]).sum((0, 2))
        out["sigma"] = dict(param=SIGMAS, recall=found / (nq * k),
                            entries=np.take_along_axis(csize, cut, 1).mean(0))
    return out


def frontier(sweep):
    """The cheapest setting reaching each recall, thinned as collect.thin()."""
    o = np.lexsort((-sweep["recall"], sweep["entries"]))
    rows = [dict(param=float(sweep["param"][i]), recall=float(sweep["recall"][i]),
                 candidates=float(sweep["entries"][i])) for i in o]
    return common.thin(rows)


def curve(router, rule, key, copies, n, sweep):
    name, placement_router, params = key
    ell_train, size_target = params or (None, None)
    return dict(router=router, rule=rule, placement=name, placement_router=placement_router,
                ell_train=ell_train, size_target=size_target, size=1 + len(copies[0]) / n,
                rows=frontier(sweep))


def ranking(probs):
    """Each query's lists, most probable first (ties by list), and the
    position of each list in that order."""
    routes = np.argsort(-probs, axis=1, kind="stable")
    pos = np.empty_like(routes)
    np.put_along_axis(pos, routes, np.arange(probs.shape[1])[None, :].repeat(len(probs), 0), 1)
    return routes, pos


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default="/mnt/data/ivf_proj/qa-replication-run/lira")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 32)))
    log = common.Log()
    os.makedirs(args.cache, exist_ok=True)
    ds, t, centroids, learn, learn_gt, info = common.setup(args.dataset, "base", log)
    n, (nq, k) = len(ds.base), ds.gt.shape
    with h5py.File(os.path.join(data.VIBE_DIR, ds.name + ".hdf5"), "r") as f:
        query_log = f.attrs.get("learn_source") != "corpus_sample"
    home = P.home(ds.base, centroids)
    folder = os.path.join(args.out, ds.name)
    out = dict(dataset=ds.name, n=n, d=ds.base.shape[1], metric=ds.metric, t=t, n_test=nq, k=k,
               n_learn=len(learn), learn_is_query_log=bool(query_log), kmeans=info,
               sizes=list(SIZES), ell_train=list(ELL_TRAIN), sigmas=SIGMAS.tolist(),
               routers={}, placements={}, curves=[])

    # placements that do not depend on the router: vanilla IVF and query-aware IVF
    learn_routes = ivf.route(learn, centroids, ds.metric, max(ELL_TRAIN))
    none = (np.zeros(0, np.int64), np.zeros(0, np.int64))
    placements = {("none", None, None): none}     # key (name, router, (ell_train, size)): copies

    def add_greedy(name, router, routes):
        for e in ELL_TRAIN:
            s0 = time.perf_counter()
            most = int((max(SIZES) - 1) * n)
            pts, lst, _, _ = qa.greedy(home, np.ascontiguousarray(routes[:, :e]), learn_gt, t,
                                       max_copies=most)
            for size in SIZES:
                c = min(int((size - 1) * n), len(pts))
                placements[(name, router, (e, size))] = (pts[:c], lst[:c])
            log(f"{name}{'' if router is None else ' (' + router + ')'} ell_train={e}: "
                f"{len(pts):,} copies, {time.perf_counter() - s0:.0f}s")

    add_greedy("qa", None, learn_routes)

    test_routes = ivf.route(ds.test, centroids, ds.metric, t)
    centroid_pos = np.empty_like(test_routes)
    np.put_along_axis(centroid_pos, test_routes, np.arange(t)[None, :].repeat(nq, 0), 1)

    trains = ["base", "learn"] if query_log else ["base"]
    for train in trains:
        path = os.path.join(args.cache, f"{ds.name}-{train}.pt")
        if train == "base" and query_log:
            ids, gt = base_sample(ds.base, ds.metric, k, os.path.join(
                args.cache, f"{ds.name}-base-sample.npz"), log)
            x = ds.base[ids]
        else:
            x, gt = learn, learn_gt
        log(f"router {train}: {len(x):,} training queries")
        s0 = time.perf_counter()
        model, feats, meta = train_router(x, gt, home, centroids, ds.metric, ds.test, ds.gt, log)
        meta["train_seconds"] = time.perf_counter() - s0
        torch.save(model.state_dict(), path)
        del x

        # the router on the test queries, the learning queries and the base vectors
        probs = np.empty((nq, t), np.float32)
        infer(model, feats, ds.test, lambda p, i: probs.__setitem__(slice(i, i + len(p)), p.numpy()))
        top_learn = np.empty((len(learn), max(ELL_TRAIN)), np.int64)
        infer(model, feats, learn, lambda p, i: top_learn.__setitem__(
            slice(i, i + len(p)), torch.topk(p, max(ELL_TRAIN), 1).indices.numpy()))
        n_probe = np.empty(n, np.int64)
        other, other_p = np.empty(n, np.int64), np.empty(n, np.float32)

        def base_reduce(p, i):
            sl = slice(i, i + len(p))
            n_probe[sl] = (p > 0.5).sum(1).numpy()
            p[torch.arange(len(p)), torch.from_numpy(home[sl])] = -1
            v, j = p.max(1)
            other[sl], other_p[sl] = j.numpy(), v.numpy()

        infer(model, feats, ds.base, base_reduce)
        meta["mean_lists_above_half"] = dict(test=float((probs > 0.5).sum(1).mean()),
                                             base=float(n_probe.mean()))
        out["routers"][train] = meta

        # LIRA's redundancy: most lists above 1/2 first (ties by id)
        order = np.argsort(-n_probe, kind="stable")
        order = order[other_p[order] > 0.5]
        for size in SIZES:
            c = min(int((size - 1) * n), len(order))
            pick = order[:c]
            placements[("lira", train, (None, size))] = (pick, other[pick])
        log(f"lira ({train}): {len(order):,} vectors may get a copy")
        add_greedy("qa-router", train, top_learn)

        routes, pos = ranking(probs)
        for key, copies in placements.items():
            if key[1] not in (None, train):
                continue
            res = evaluate(routes, pos, ds.gt, home, copies, t, probs)
            for rule, sweep in (("threshold", res["sigma"]), ("top", res["ell"])):
                out["curves"].append(curve(train, rule, key, copies, n, sweep))
        del probs, routes, pos

    # the centroid router on every placement of its own or LIRA's
    for key, copies in placements.items():
        if key[0] == "qa-router":
            continue
        res = evaluate(test_routes, centroid_pos, ds.gt, home, copies, t)
        if key[0] == "none":
            # check: the centroid router on vanilla IVF is baselines.json's ivf
            base = json.load(open(os.path.join(folder, "baselines.json")))
            for row in next(r["rows"] for r in base["runs"] if r["method"] == "ivf"):
                assert abs(res["ell"]["recall"][row["ell"]] - row["recall"]) < 1e-9, row
                assert abs(res["ell"]["entries"][row["ell"]] - row["entries"]) < 1e-6 * row["entries"]
        out["curves"].append(curve("centroid", "centroid", key, copies, n, res["ell"]))
    with open(os.path.join(folder, "lira.json"), "w") as f:
        json.dump(out, f)
    summary(out, log)
    log(f"wrote {folder}/lira.json")


def summary(out, log):
    """Candidates at recall 0.9 under each size cap, per router and placement."""
    for cap in (1.0,) + SIZES:
        parts = []
        for router, rule in [("centroid", "centroid")] + [(r, "threshold") for r in out["routers"]] \
                + [(r, "top") for r in out["routers"]]:
            for placement in ("none", "lira", "qa", "qa-router"):
                best = min((row["candidates"] for c in out["curves"]
                            if c["router"] == router and c["rule"] == rule and c["placement"] == placement
                            and c["size"] <= cap + 1e-9 for row in c["rows"] if row["recall"] >= 0.9),
                           default=None)
                if best is not None:
                    parts.append(f"{router}/{rule}/{placement} {best:,.0f}")
        log(f"recall 0.9, size <= {cap}: " + "; ".join(parts))


if __name__ == "__main__":
    main()

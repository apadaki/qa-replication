"""How far from optimal the greedy is (the paper's Appendix C), on one dataset.

    OMP_NUM_THREADS=32 NUMBA_NUM_THREADS=32 python -m scripts.lp llama-128-ip

Reads results/<dataset>/query_aware[_cold].json for its picks at recall
TARGET under size caps 3 and none (from its recall curve, which keeps both). For each, rebuilds the instance the greedy
solved (same clustering, learning queries and ell_train), checks that the
prefix it kept gives the training recall recorded there, and solves the LP
relaxation at the budget that prefix spends (qarep/lp.py). Coverage is the
fraction of the demand pairs covered; greedy / LP is a lower bound on the
greedy's approximation ratio. Writes results/<dataset>/lp[_cold].json.
"""
import argparse
import json
import os

import numpy as np

from qarep import ivf, lp, placements as P, query_aware as qa
from scripts import common

CAPS = ("3.00", "none")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--centroids", choices=list(common.CENTROIDS), default="base")
    ap.add_argument("--start", choices=["home", "empty"], default="home")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 32)))
    args = ap.parse_args()
    log = common.Log()
    warm = args.start == "home"
    suffix = "" if warm else "_cold"
    folder = os.path.join(args.out, args.dataset)
    qa_run = json.load(open(os.path.join(folder, f"query_aware{suffix}.json")))
    assert qa_run.get("format", 1) >= 3, "query_aware.json predates the home rule used here; redo it"
    picks = {}
    for cap in CAPS:
        b = qa_run["curve"][cap][str(qa_run["target"])]
        if b and b["params"]["copies"] == 0:
            log(f"pick under cap {cap} is vanilla IVF, no copies: nothing to compare")
        elif b:
            picks.setdefault((b["params"]["ell_train"], b["params"]["copies"]), (b, []))[1].append(cap)

    ds, t, centroids, learn, learn_gt, _ = common.setup(args.dataset, args.centroids, log)
    m, k = learn_gt.shape
    home = P.home(ds.base, centroids) if warm else None
    out = []
    for (ell_train, copies), (b, caps) in sorted(picks.items()):
        log(f"pick under caps {caps}: ell_train {ell_train}, {copies:,} copies "
            f"(size {b['size']:.2f}, ell {b['ell']}, recall {b['recall']:.4f})")
        cells, cells_of, cost = qa.instance(home, ivf.route(learn, centroids, ds.metric,
                                                            ell_train), learn_gt, t)
        sel, new = qa.order(cells_of, cost, copies)
        train = 1 - (len(cells_of) - new.sum()) / (m * k)
        run = next(r for r in qa_run["runs"] if r["params"] == b["params"])
        assert len(sel) == copies and abs(train - run["train_recall"]) < 1e-12, \
            "the rebuilt greedy does not match the recorded one"
        res = lp.greedy_vs_lp(cells_of, cost, cells // t, sel, workers=args.workers,
                              log=log)
        n = res["n_demand"]
        out.append(dict(caps=caps, ell_train=ell_train, copies=copies, size=b["size"],
                        ell=b["ell"], recall=b["recall"], train_recall=train,
                        greedy_coverage=res["greedy"] / n,
                        lp_coverage=res["lp_upper"] / n, **res))
        log(f"greedy covers {res['greedy'] / n:.5f} of {n:,} demand pairs, the LP "
            f"at most {res['lp_upper'] / n:.5f}: ratio {res['ratio']:.5f} "
            f"(bounds gap {res['gap']:.1e}, {res['seconds']:.0f}s)")

    path = os.path.join(folder, f"lp{suffix}.json")
    with open(path, "w") as f:
        json.dump(dict(dataset=ds.name, centroids=args.centroids, start=args.start,
                       target=qa_run["target"], n_learn=m, k=k, picks=out,
                       **common.environment(), seconds=log.seconds()), f, indent=1)
    log(f"wrote {path}")


if __name__ == "__main__":
    main()

"""Gather the results of every finished dataset into CSV files for figures.

    python -m scripts.collect

Reads every results/**/<dataset>/*.json (for example also
results/learn-centroids/<dataset>/) and writes to results/:
  points.csv      one row per baseline dot (its cheapest configuration of at
                  most 3 entries per vector) and per query-aware size cap up to
                  3, at recall@100 >= 0.9, with the timed latency
  configs.csv     every baseline configuration at its cheapest probe count
                  reaching recall@100 >= 0.9 (exact candidates, not timed)
  curves.csv      each method's recall-candidates frontier over all its
                  configurations of at most CAPS entries per vector (thinned
                  as common.thin, keeping the first point at each target)
  train_test.csv  query-aware training recall and candidates against test
                  recall and candidates at ell = ell_train, by size up to 3
                  (training candidates from scripts/train_test.py)
  lines.csv       query-aware IVF's cheapest configuration at recall 0.9 under
                  every size cap, from vanilla IVF (start home) and from an
                  empty index (start empty), up to the size of its cheapest
                  configuration with no cap
  picks.csv       every method's cheapest configuration at each recall
                  target under size caps 3 and none, timed, with its index
                  size, build time and copies per vector
  lp.csv          the greedy's coverage against the LP optimum
  learn_size.csv  query-aware IVF at recall 0.9 when the greedy sees only a
                  fraction of its learning queries
  retime.csv      the headline configurations re-timed by scripts/retime.py,
                  at each recall target re-timed
  retime_hybrid.csv  IVF with a popular set timed by scripts/retime_hybrid.py,
                  with the configurations it is compared with, timed in the
                  same rounds
  popular.csv     the popularity baseline of scripts/popular.py: recall
                  against R, the number of base vectors scanned
  hybrid.csv      IVF with a popular set (scripts/hybrid.py): per mass, the
                  cheapest (R, ell) reaching each recall
  lira.csv        LIRA's router and redundancy against the centroid router
                  and query-aware placement (scripts/lira.py): per router,
                  probe rule, placement and size, the recall-candidates
                  frontier over its settings (and over ell_train)
"""
import argparse
import csv
import glob
import json
import os

from scripts.common import thin

CAPS = (2.0, 3.0)
MAX_SIZE = 3.0


def key(run):
    return dict(dataset=run["dataset"], centroids=run["kmeans"]["trained_on"])


def config(b):
    return " ".join(f"{k}={v}" for k, v in b["params"].items())


def r(v, digits):
    return "" if v is None else round(v, digits)


def by_cap(qa):
    """A query-aware run's pick under each size cap, keyed as in its summary.
    A run stores the caps of its size grid only up to 1 above its largest
    configuration; a larger cap of the grid, up to MAX_SIZE, picks as no cap."""
    out = dict(qa["summary"])
    if qa.get("format", 1) >= 2:      # the first round scored every cap up to 3
        top = max(run["entries_per_vector"] for run in qa["runs"])
        for s in qa["sizes"]:
            if top <= s <= MAX_SIZE + 1e-9:
                out.setdefault(f"{s:.2f}", out["none"])
    return out


def capped(qa):
    """(cap, pick) for every numeric size cap with a pick."""
    return sorted(((float(c), b) for c, b in by_cap(qa).items() if b and c.lower() != "none"),
                  key=lambda cb: cb[0])


def points(base, qa):
    def row(method, cap, b):
        return dict(**key(base), n=base["n"], d=base["d"], t=base["t"],
                    metric=base["metric"], method=method, config=config(b),
                    cap=cap, size=round(b["size"], 4), ell=b["ell"],
                    recall=round(b["recall"], 5), candidates=round(b["entries"], 1),
                    distinct=round(b["distinct"], 1), latency_ms=round(b["latency_ms"], 4),
                    faiss_recall=round(b["faiss_recall"], 5))
    out = [row(m, base["max_size"], b) for m, b in base["timed"].items()]
    return out + [row("query-aware", c, b) for c, b in capped(qa)
                  if c <= MAX_SIZE + 1e-9 and "latency_ms" in b]


def configs(base):
    """Each baseline configuration at its cheapest probe count reaching the
    target recall (configurations that never reach it are left out)."""
    out = []
    for run in base["runs"]:
        rows = [r_ for r_ in run["rows"] if r_["recall"] >= base["target"]]
        if rows:
            b = min(rows, key=lambda r_: r_["entries"])
            out.append(dict(**key(base), method=run["method"], config=config(run),
                            size=round(run["entries_per_vector"], 4), ell=b["ell"],
                            recall=round(b["recall"], 5), candidates=round(b["entries"], 1)))
    return out


def curves(base, qa):
    """The lowest candidate count at each recall, over every configuration of a
    method with at most cap entries per vector."""
    out = []
    for cap in CAPS:
        for method in dict.fromkeys(r["method"] for r in base["runs"] + qa["runs"]):
            rows = sorted((row for run in base["runs"] + qa["runs"]
                           if run["method"] == method and run["entries_per_vector"] <= cap + 1e-9
                           for row in run["rows"]), key=lambda r: (r["entries"], -r["recall"]))
            for r_ in thin(rows):
                out.append(dict(**key(base), cap=cap, method=method,
                                recall=round(r_["recall"], 5), candidates=round(r_["entries"], 1)))
    return out


def train_test(qa, cost=None):
    train = {(c["ell_train"], c["copies"]): c["train_candidates"] for c in cost["rows"]} if cost else {}
    return [dict(**key(qa), ell_train=run["params"]["ell_train"],
                 size=round(run["entries_per_vector"], 2),
                 train_recall=round(run["train_recall"], 5),
                 test_recall=round(run["rows"][0]["recall"], 5),
                 train_candidates=r(train.get((run["params"]["ell_train"], run["params"]["copies"])), 1),
                 test_candidates=round(run["rows"][0]["entries"], 1))
            for run in qa["runs"]
            if run["entries_per_vector"] <= MAX_SIZE + 1e-9
            and round(run["entries_per_vector"] * 100) % 10 == 0]    # sizes 1.0, 1.1, ...


def lines(qa):
    start = qa.get("start", "home")
    pick = qa["summary"].get("none")
    end = pick["size"] if pick else MAX_SIZE
    return [dict(**key(qa), n=qa["n"], d=qa["d"], t=qa["t"], start=start,
                 format=qa.get("format", 1), cap=c, size=round(b["size"], 4),
                 ell_train=b["params"]["ell_train"], ell=b["ell"],
                 recall=round(b["recall"], 5), candidates=round(b["entries"], 1),
                 latency_ms=r(b.get("latency_ms"), 4), faiss_recall=r(b.get("faiss_recall"), 5))
            for c, b in capped(qa) if c <= max(end, MAX_SIZE) + 1e-9]


def picks(base, qas):
    """Rows of picks.csv from one baselines.json and its query_aware*.json."""
    out = []
    km = base["kmeans"]
    soar_s = max((r["placement_seconds"] for r in base["runs"] if r["method"] == "soar"),
                 default=0.0)       # SOAR computes all its lambdas at once
    seconds = {(r["method"], str(r["params"])): soar_s if r["method"] == "soar"
               else r["placement_seconds"] for r in base["runs"]}
    copies = {(r["method"], str(r["params"])): r for r in base["runs"]}

    def row(method, cap, target, b, build, run):
        timed = "latency_ms" in b
        return dict(**key(base), method=method, cap=cap, target=float(target),
                    config=config(b), size=round(b["size"], 4), ell=b["ell"],
                    recall=round(b["recall"], 5), candidates=round(b["entries"], 1),
                    latency_ms=r(b.get("latency_ms"), 4), faiss_recall=r(b.get("faiss_recall"), 5),
                    index_gb=round(b["index_bytes"] / 2 ** 30, 4) if timed else "",
                    build_seconds=round(build + b["add_seconds"], 2) if timed else "",
                    add_seconds=round(b["add_seconds"], 2) if timed else "",
                    copies_median=run["copies_median"], copies_max=run["copies_max"],
                    stored=round(run["stored"], 5))

    for cap, by_target in base["curve"].items():
        for target, by_method in by_target.items():
            for m, b in by_method.items():
                if b:
                    k = (m, str(b["params"]))
                    out.append(row(m, cap, target, b, km["kmeans_seconds"]
                                   + km["candidates_seconds"] + seconds[k], copies[k]))
    for qa in qas:
        method = "query-aware" + ("" if qa["start"] == "home" else "-cold")
        km = qa["kmeans"]
        solve = {s["ell_train"]: s["route_seconds"] + s["seconds"] for s in qa["solves"]}
        runs = {(r["params"]["ell_train"], r["params"]["copies"]): r for r in qa["runs"]}
        for cap, by_target in qa["curve"].items():
            for target, b in by_target.items():
                if b:
                    p = b["params"]
                    out.append(row(method, cap, target, b, km["kmeans_seconds"]
                                   + km["home_seconds"] + solve[p["ell_train"]],
                                   runs[p["ell_train"], p["copies"]]))
    return out


def lp(run):
    return [dict(dataset=run["dataset"], centroids=run["centroids"], start=run["start"],
                 caps=" ".join(p["caps"]), ell_train=p["ell_train"], size=round(p["size"], 4),
                 ell=p["ell"], demand_pairs=p["n_demand"],
                 greedy_coverage=round(p["greedy_coverage"], 6),
                 lp_coverage=round(p["lp_coverage"], 6), ratio=round(p["ratio"], 6),
                 bound_gap=p["gap"], seconds=round(p["seconds"], 1))
            for p in run["picks"]]


def learn_size(qa):
    out = []
    picks = by_cap(qa)
    for cap in ("2.00", "3.00", "none"):
        b = picks.get(cap)
        out.append(dict(**key(qa), fraction=qa.get("learn_fraction", 1.0),
                        n_learn=qa["n_learn"], cap=cap,
                        size=r(b and b["size"], 4), ell_train=b["params"]["ell_train"] if b else "",
                        ell=b["ell"] if b else "", candidates=r(b and b["entries"], 1)))
    return out


def retime(run):
    out = []
    for c in run["configs"]:
        means = c["round_means_ms"]
        out.append(dict(dataset=run["dataset"], centroids="base", target=run.get("target", 0.9),
                        method=c["method"],
                        config=" ".join(f"{k}={v}" for k, v in c["params"].items()),
                        caps=" ".join(c["caps"]), size=round(c["size"], 4), ell=c["ell"],
                        recall=round(c["recall"], 5), candidates=round(c["candidates"], 1),
                        faiss_recall=round(c["faiss_recall"], 5),
                        latency_ms=round(c["latency_ms"], 4),
                        latency_quiet_ms=r(c["latency_quiet_ms"], 4),
                        quiet_rounds=c["quiet_rounds"],
                        rounds=len(means), round_min_ms=round(min(means), 4),
                        round_max_ms=round(max(means), 4),
                        query_p50_ms=round(c["query_ms"]["p50"], 4),
                        query_p99_ms=round(c["query_ms"]["p99"], 4),
                        recorded_latency_ms=r(c["recorded"]["latency_ms"], 4)))
    return out


def retime_hybrid(run):
    """As retime(), with each configuration's search path and, for a
    popular set, the masses it is cheapest for."""
    return [dict(row, search=c["search"], masses=" ".join(c["masses"] or []))
            for row, c in zip(retime(run), run["configs"])]


def popular(run):
    n = run["n"]
    return [dict(dataset=run["dataset"], recall=round(v, 5), candidates=c, size=round(c / n, 6))
            for c, v in zip(run["curve"]["R"], run["curve"]["recall"])]


def hybrid(run):
    return [dict(dataset=run["dataset"], mass=mass, recall=round(x["recall"], 5),
                 candidates=round(x["candidates"], 1), R=x["R"], ell=x["ell"])
            for mass, m in run["masses"].items() for x in m["frontier"]]


def lira(run):
    """Curves that differ only in ell_train are merged into one frontier."""
    groups = {}
    for c in run["curves"]:
        router = "centroid" if c["router"] == "centroid" else "lira-" + c["router"]
        placement = c["placement"]
        if placement in ("lira", "qa-router"):
            placement += "-" + (c["placement_router"] or c["router"])
        key = (router, c["rule"], placement, c["size_target"] or 1.0)
        groups.setdefault(key, []).append(c)
    out = []
    for (router, rule, placement, target), cs in groups.items():
        rows = sorted((x for c in cs for x in c["rows"]), key=lambda x: (x["candidates"], -x["recall"]))
        size = max(c["size"] for c in cs)
        for x in thin(rows):
            out.append(dict(dataset=run["dataset"], router=router, rule=rule, placement=placement,
                            size_target=target, size=round(size, 4), recall=round(x["recall"], 5),
                            candidates=round(x["candidates"], 1)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    tables = {k: [] for k in ("points", "configs", "curves", "train_test", "lines", "picks",
                              "lp", "learn_size", "retime", "retime_hybrid", "popular",
                              "hybrid", "lira")}
    load = lambda path: json.load(open(path)) if os.path.exists(path) else None
    for path in sorted(glob.glob(os.path.join(args.out, "**", "baselines.json"),
                                 recursive=True)):
        folder = os.path.dirname(path)
        base, qa = load(path), load(os.path.join(folder, "query_aware.json"))
        if qa is None:
            continue
        cold = load(os.path.join(folder, "query_aware_cold.json"))
        cold = cold if cold and cold.get("format", 1) >= 2 else None
        tables["points"] += points(base, qa)
        tables["configs"] += configs(base)
        tables["curves"] += curves(base, qa)
        tables["train_test"] += train_test(qa, load(os.path.join(folder, "train_test.json")))
        for q in (qa, cold):
            if q:
                tables["lines"] += lines(q)
        if base.get("format", 1) >= 2 and qa.get("format", 1) >= 2:
            tables["picks"] += picks(base, [q for q in (qa, cold) if q])
        for name in ("lp.json", "lp_cold.json"):
            run = load(os.path.join(folder, name))
            if run:
                tables["lp"] += lp(run)
        for name, table in (("retime", retime), ("retime_hybrid", retime_hybrid)):
            for path in sorted(glob.glob(os.path.join(folder, name + ".json"))
                               + glob.glob(os.path.join(folder, name + "_[0-9]*.json"))):
                tables[name] += table(load(path))
        for name, table in (("popular", popular), ("hybrid", hybrid), ("lira", lira)):
            run = load(os.path.join(folder, name + ".json"))
            if run:
                tables[name] += table(run)
        if qa.get("format", 1) >= 2:
            ablation = [load(p) for p in sorted(glob.glob(os.path.join(folder, "query_aware_learn*.json")))]
            if ablation:
                for q in ablation + [qa]:
                    tables["learn_size"] += learn_size(q)
    for name, rows in tables.items():
        path = os.path.join(args.out, f"{name}.csv")
        if not rows:
            print(f"{path}: no rows yet")
            continue
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}: {len(rows)} rows")


if __name__ == "__main__":
    main()

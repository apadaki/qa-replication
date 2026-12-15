# qa-replication
query-aware replication for partition-based nearest neighbor search

## Layout

    qarep/data.py        load a VIBE dataset
    qarep/ivf.py         clustering, routing, exact evaluation of a placement, faiss index
    qarep/placements.py  query-agnostic placements: top-r, SOAR, SPANN / eps-closure, RAIRS
    qarep/query_aware.py query-aware placement (the paper's greedy), warm or cold start
    qarep/lp.py          the greedy against the exact LP optimum of its instance
    scripts/baselines.py   sweep every query-agnostic placement on one dataset, time the picks
    scripts/query_aware.py sweep query-aware placements up to full coverage, time the picks
    scripts/lp.py          greedy against LP at query-aware IVF's picks
    scripts/train_test.py  query-aware IVF's training against test candidates
    scripts/retime.py      re-time the headline configurations (retime_overhead.py, spin.c: its checks)
    scripts/popular.py     popularity baseline: scan the R most popular base vectors
    scripts/hybrid.py      IVF with a popular set every query scans
    scripts/retime_hybrid.py  time IVF with a popular set beside the headline configurations
    scripts/lira.py        LIRA's learned router and redundancy against query-aware placement
    scripts/common.py      what the scripts share: clustering, recall targets, timing
    scripts/plot_size.py   index size against candidates and latency at recall 0.9
    scripts/run_all.sh     all of the above on every VIBE dataset
    scripts/collect.py     every finished dataset's results as CSV files for figures
    EXPERIMENTS.md         the full experimental specification
    tests/               unit tests

## Running

Needs numpy, h5py, numba and the qa-ivf fork of faiss (for
`SearchParametersIVF.skip_duplicate_ids`); `scripts/lira.py` also needs
PyTorch (CPU is enough). On starling:

    source /mnt/data/ivf_proj/env.sh
    python -m unittest discover tests
    export OMP_NUM_THREADS=32 NUMBA_NUM_THREADS=32
    python -m scripts.baselines llama-128-ip
    python -m scripts.query_aware llama-128-ip
    python -m scripts.plot_size llama-128-ip
    sh scripts/run_all.sh                  # every dataset, smallest first

`--centroids learn` clusters the learning queries instead of the base vectors,
and `--centroids learn-split` a part of them, leaving the rest to the greedy
(used for the 9 OOD datasets, see EXPERIMENTS.md):

    CENTROIDS=learn OUT=results/learn-centroids sh scripts/run_all.sh <dataset ...>
    CENTROIDS=learn-split OUT=results/learn-split-centroids sh scripts/run_all.sh <dataset ...>

`scripts/run_all.sh` runs the baselines and the warm- and cold-start greedy;
`STEPS="lp lp_cold query_aware_learn10 query_aware_learn20 query_aware_learn50"`
runs the LP comparison and the learning-set-size ablation instead.

Results go to `results/<dataset>/`.

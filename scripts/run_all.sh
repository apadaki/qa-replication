#!/bin/sh
# Every VIBE dataset, fewest base vectors first: the steps below on each, then
# the size-vs-cost plot.
#
#     sh scripts/run_all.sh [dataset ...]
#     CENTROIDS=learn OUT=results/learn-centroids sh scripts/run_all.sh [dataset ...]
#     STEPS="lp query_aware_learn10" sh scripts/run_all.sh [dataset ...]
#
# CENTROIDS (base, learn or learn-split) says what k-means runs on; see
# scripts/common.py. The steps (default: the first three) and what they write
# in $OUT/<dataset>/:
#   baselines            baselines.json             query-agnostic placements
#   query_aware          query_aware.json           the greedy from vanilla IVF
#   query_aware_cold     query_aware_cold.json      the greedy from an empty index
#   lp, lp_cold          lp.json, lp_cold.json      greedy against the LP optimum
#   query_aware_learnP   query_aware_learnP.json    the greedy on P% of its
#                                                   learning queries (P = 10, 20, 50)
# A step whose file is current (FORMAT in scripts/common.py: 2 for
# baselines.json, 3 for the rest) is skipped, so an interrupted run picks up
# where it stopped; lp and lp_cold first bring the file they read up to date.
# A failed step is reported and the run goes on. Logs go to
# $OUT/<dataset>/<step>.log. On a machine with several NUMA nodes, run it on
# one node so the timed indexes sit in memory local to the core:
#
#     numactl --cpunodebind=1 --preferred=1 sh scripts/run_all.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-32} NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-32}
CENTROIDS=${CENTROIDS:-base}
OUT=${OUT:-results}
STEPS=${STEPS:-"baselines query_aware query_aware_cold"}
DATASETS=${*:-"yi-128-ip celeba-resnet-2048-cosine llama-128-ip
  simplewiki-openai-3072-normalized coco-nomic-768-normalized
  cqadupstack-lemur-2048-ip cqadupstack-muvera-5120-ip ccnews-nomic-768-normalized
  inaturalist-resnet-2048-cosine yahoo-minilm-384-normalized landmark-dino-768-cosine
  landmark-nomic-768-normalized agnews-mxbai-1024-euclidean yandex-200-cosine
  laion-clip-512-normalized glove-200-cosine imagenet-align-640-normalized
  imagenet-clip-512-normalized arxiv-nomic-768-normalized codesearchnet-jina-768-cosine
  gooaq-distilroberta-768-normalized hotpotqa-harrier-640-normalized
  msmarco-qwen-1024-normalized dpr-jina-768-normalized"}
current() {     # file, format: whether the file exists in that format or later
    v=$(grep -o '"format": [0-9]*' "$1" 2>/dev/null | tail -n 1 | cut -d' ' -f2)
    [ -n "$v" ] && [ "$v" -ge "$2" ]
}
for ds in $DATASETS; do
    mkdir -p $OUT/$ds
    todo=$(for step in $STEPS; do
        case $step in
            lp) echo query_aware ;;
            lp_cold) echo query_aware_cold ;;
        esac
        echo $step
    done)
    for step in $todo; do
        need=3; [ $step = baselines ] && need=2
        current $OUT/$ds/$step.json $need && continue
        case $step in
            baselines) cmd="scripts.baselines" ;;
            query_aware) cmd="scripts.query_aware" ;;
            query_aware_cold) cmd="scripts.query_aware --start empty" ;;
            lp) cmd="scripts.lp" ;;
            lp_cold) cmd="scripts.lp --start empty" ;;
            query_aware_learn*) cmd="scripts.query_aware --learn-fraction 0.${step#query_aware_learn}" ;;
            *) echo "unknown step $step"; exit 1 ;;
        esac
        python -m $cmd $ds --centroids $CENTROIDS --out $OUT > $OUT/$ds/$step.log 2>&1 ||
            echo "FAILED $ds $step ($CENTROIDS centroids), see $OUT/$ds/$step.log"
    done
    python -m scripts.plot_size $ds --out $OUT > /dev/null 2>&1 ||
        echo "FAILED $ds plot ($CENTROIDS centroids)"
    echo "done $ds ($CENTROIDS centroids: $STEPS)"
done

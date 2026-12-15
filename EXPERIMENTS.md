# Index size against search cost on VIBE: experimental specification

The question each plot answers: at a fixed recall (recall@100 >= 0.9), how
many candidates must a query scan, and how long does it take, as a function of
how much the index is allowed to grow through replication? Query-aware IVF is
a curve, since one greedy order gives every size from 1x to 3x. Each
query-agnostic rule is one point: its best setting with at most 3 entries per
vector.

Code: `scripts/baselines.py`, `scripts/query_aware.py`, `scripts/lp.py`,
`scripts/plot_size.py`, run for every dataset by `scripts/run_all.sh`.
Results: `results/<dataset>/{baselines,query_aware,query_aware_cold,lp,...}.json`,
`size_vs_cost.{png,pdf}` and the logs. `scripts/collect.py` gathers every
finished dataset into CSV files in `results/`:

| file | rows |
|---|---|
| `points.csv` | each baseline's cheapest configuration of size ≤ 3 and query-aware IVF's under each size cap up to 3, at recall 0.9, timed |
| `configs.csv` | every baseline configuration at its cheapest ℓ reaching recall 0.9 (exact, not timed) |
| `curves.csv` | each method's recall-candidates frontier within a size cap of 2x or 3x, keeping the exact cheapest point at each recall target (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99) |
| `train_test.csv` | query-aware training against test recall and candidates |
| `lines.csv` | query-aware IVF under every size cap, warm and cold start, with no upper cap |
| `picks.csv` | every method's cheapest configuration at each recall target, size caps 3 and none, timed, with index size, build time and copies per vector |
| `lp.csv` | the greedy against the LP optimum |
| `learn_size.csv` | query-aware IVF with a fraction of the learning queries |
| `retime.csv` | the headline configurations re-timed at recall 0.9 and 0.95 (see "Re-timing the headline latencies") |
| `popular.csv` | the popularity baseline: recall against the number of base vectors scanned (see "Popularity baseline") |
| `hybrid.csv` | IVF with a popular set: per mass, the cheapest (R, ℓ) at each recall (see "IVF with a popular set") |
| `retime_hybrid.csv` | IVF with a popular set timed beside the headline configurations (see "Timing IVF with a popular set") |
| `lira.csv` | LIRA's router and redundancy against the centroid router and query-aware placement (see "LIRA") |

The first round (2026-12-05/06) measured sizes up to 3x. The second round
(2026-12-06/07) adds everything from "No size cap" on below; the first
round's files are kept in `/mnt/data/ivf_proj/qa-replication-results-v1/`.
Its baselines (`"format": 2`) reproduce the first round's.
Until 2026-12-14 `curves.csv` kept a point only every 0.005 of recall, so
the first point at or above a target could cost more than the cheapest
point reaching it (median 0.3% more candidates at 0.9, 2.3% at 0.95, 9.9%
at 0.99); it now also keeps the cheapest point at each target, and no
value at a target went up. Its query-aware
files are `"format": 3`, which fixes two things in the first round and in the
first files of the second (`"format": 2`). The copies of a size were rounded
to the nearest integer, so a prefix could exceed its cap by one copy and drop
out of that cap, leaving the cap to a smaller size: llama at cap 1.5 (128,461
copies, 1 over, in `"format": 2`, 19% more candidates than the first round's
128,460), glove at caps 1.04 to 3 in the first round (up to 6% more
candidates than now). They are now rounded down, and the query-aware numbers
match the first round's wherever its prefix was within its cap (yandex: all
107 points). And the home list was faiss's nearest centroid at k = 1 while
the baselines took it from their 64 nearest, which faiss can rank
differently on float near-ties (3 of llama's 256,921 vectors, 1 of lemur's
457,149); every method now takes the home list from the 64 nearest
(`placements.home`).

## Datasets

All 24 datasets of the paper, from the VIBE benchmark (local copy:
`/mnt/data/ivf_proj/data/vibe/iclr-2027/*.hdf5`), run in this order (fewest
base vectors first):

| dataset | n | d | metric | t | learning queries | queries |
|---|---:|---:|---|---:|---:|---|
| yi-128-ip | 187,843 | 128 | ip | 433 | 186,843 | OOD |
| celeba-resnet-2048-cosine | 201,599 | 2048 | cosine | 448 | 40,320 | ID |
| llama-128-ip | 256,921 | 128 | ip | 506 | 255,921 | OOD |
| simplewiki-openai-3072-normalized | 260,372 | 3072 | normalized | 510 | 52,074 | ID |
| coco-nomic-768-normalized | 282,360 | 768 | normalized | 531 | 114,054 | OOD |
| cqadupstack-lemur-2048-ip | 457,149 | 2048 | ip | 676 | 1,331,947 | OOD |
| cqadupstack-muvera-5120-ip | 457,149 | 5120 | ip | 676 | 1,331,947 | OOD |
| ccnews-nomic-768-normalized | 495,328 | 768 | normalized | 703 | 99,066 | ID |
| inaturalist-resnet-2048-cosine | 499,000 | 2048 | cosine | 706 | 99,800 | ID |
| yahoo-minilm-384-normalized | 677,305 | 384 | normalized | 822 | 135,461 | ID |
| landmark-dino-768-cosine | 760,757 | 768 | cosine | 872 | 152,151 | ID |
| landmark-nomic-768-normalized | 760,757 | 768 | normalized | 872 | 152,151 | ID |
| agnews-mxbai-1024-euclidean | 769,382 | 1024 | euclidean | 877 | 153,876 | ID |
| yandex-200-cosine | 1,000,000 | 200 | cosine | 1000 | 1,000,000 | OOD |
| laion-clip-512-normalized | 1,000,448 | 512 | normalized | 1000 | 999,448 | OOD |
| glove-200-cosine | 1,192,514 | 200 | cosine | 1092 | 238,503 | ID |
| imagenet-align-640-normalized | 1,281,167 | 640 | normalized | 1131 | 315,648 | OOD |
| imagenet-clip-512-normalized | 1,281,167 | 512 | normalized | 1131 | 256,233 | ID |
| arxiv-nomic-768-normalized | 1,344,643 | 768 | normalized | 1159 | 268,929 | ID |
| codesearchnet-jina-768-cosine | 1,374,067 | 768 | cosine | 1172 | 274,813 | ID |
| gooaq-distilroberta-768-normalized | 1,475,024 | 768 | normalized | 1214 | 295,005 | ID |
| hotpotqa-harrier-640-normalized | 5,233,329 | 640 | normalized | 2287 | 96,845 | OOD |
| msmarco-qwen-1024-normalized | 8,840,823 | 1024 | normalized | 2973 | 1,768,165 | ID |
| dpr-jina-768-normalized | 20,969,760 | 768 | normalized | 4579 | 4,193,952 | ID |

- Base set: `train`. Test set: the 1000 `test` queries with their exact 100
  nearest neighbours (`neighbors`). Recall is recall@100 against these.
- Learning set (used only by query-aware IVF): `learn` with its exact 100
  nearest neighbours in the base set (`learn_neighbors`), K = 100. For the
  9 OOD datasets this is VIBE's query log. For the 15 ID datasets it is a
  random 20% of the base vectors, which stay in the base set (attribute
  `learn_source = corpus_sample`).
- Metric: `cosine` and `normalized` vectors are scaled to unit length and
  searched by L2, which ranks identically. `euclidean` is L2. `ip` is inner
  product.

## The index shared by every method

- t = floor(sqrt(n)) lists.
- Centroids: `faiss.Kmeans(d, t, niter=20, seed=1234)` on the base vectors
  (faiss trains on a random sample of 256 t base vectors), the same for every
  method, so only where the copies go differs.
- Home list of a base vector: its L2-nearest centroid, for every metric.
- Probe rule: a query probes its ell best lists, ranked by inner product with
  the centroids on `ip` datasets and by L2 otherwise.
- A placement is a set of entries (vector, list). Every method stores each
  vector in its home list and may add copies elsewhere. Size = entries per
  vector = entries / n, so vanilla IVF has size 1.

## Placements

Query-agnostic rules (`qarep/placements.py`). Their geometry is L2 on the
base vectors, like the home assignment. Notation: x a base vector, c its home
centroid, c' another centroid, r = x - c, r' = x - c'.

| method | rule | settings |
|---|---|---|
| vanilla IVF | home list only (top-r with r = 1) | |
| top-r | the r L2-nearest lists | r ∈ {2, 4, 8, 16, 32} |
| SOAR (Sun et al. 2023) | home plus one spill: the c' != c minimising ‖r'‖² + λ⟨r,r'⟩²/‖r‖² over all t lists (float64) | λ ∈ {0.5, 1, 1.5, 2} |
| ε-closure | every c' among the 64 nearest with ‖r'‖ ≤ (1+ε)‖r‖, nearest first, at most 8 copies | ε ∈ {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 10} |
| SPANN (Chen et al. 2021) | ε-closure plus the RNG rule at SPTAG's factor 1: skip c' if an already chosen c'' has ‖c'−c''‖² ≤ ‖r'‖² | same ε |
| RAIRS, AIR rule only (Yang & Chen 2026) | home plus the c' among the 10 nearest lists minimising ‖r'‖² + λ⟨r,r'⟩, λ = 0.5. Default: the home list competes (scoring (1+λ)‖r‖²) and a vector whose home wins keeps one copy. Strict: the home list is excluded, so always 2 copies | default, strict |

Query-aware IVF (`qarep/query_aware.py`, the paper's Algorithm 1):

- For a training probe count ell_train, each learning query q probes
  R(q) = its ell_train best lists. A demand pair is (q, p) with p one of q's
  K = 100 true neighbours whose home list is not in R(q). A copy of p in list
  j covers every demand pair (q, p) with j in R(q). Its cost is the number of
  learning queries that probe j.
- The greedy repeatedly adds the copy with the most newly covered demand pairs
  per unit cost (an indexed max-heap on that ratio), until every pair is
  covered. Its order is nested: the placement of size s is the home
  placement plus the first floor((s - 1) n) copies.
- ell_train ∈ {1, 2, 4} (the paper's setting); one greedy order per value.
- Sizes s ∈ {1.00, 1.02, ..., 3.00}, then steps of 0.1 to 5, 0.25 to 10, 0.5
  to 20, 1 to 100 and 10 to 1000, up to full coverage, which is always scored
  as well. Where the paper swept the training-recall target α_train, here the
  size cap picks the prefix. (The first round stopped the greedy at 2n copies
  and scored sizes up to 3.)

## Exact evaluation (candidates)

- For a placement and a probe count ell, a query finds a true neighbour if and
  only if the neighbour is stored in one of the ell probed lists. Recall@100
  is computed this way, exactly, which equals a flat scan of the probed lists
  keeping each vector once (checked against faiss below).
- Candidates = list entries scanned per query, every copy counted (as in the
  paper, and as faiss computes a distance for each). The number of distinct
  vectors scanned is recorded too.
- Each configuration is evaluated at every integer ell from 1 (baselines) or
  ell_train (query-aware) up to t. A sweep stops after the first ell whose mean
  recall reaches 0.995 or that scans more than n entries per query.
- A configuration's operating point is its smallest ell with mean recall@100
  ≥ 0.9 over the 1000 test queries; its cost is the candidates scanned there.
- Baseline dot: the method's cheapest configuration (fewest candidates) with
  size ≤ 3; also, under no cap, its cheapest at any size.
- Query-aware line: for each cap on the size grid and for no cap, the
  cheapest (ell_train, size ≤ cap, ell) reaching recall 0.9.
- Recall-latency curves: under caps 3 and none, each method's cheapest
  configuration reaching each recall target in {0.5, 0.6, 0.7, 0.8, 0.85,
  0.9, 0.95, 0.99}.

## Latency

- Every pick above (each baseline's under caps 1.5, 2, 3 and none, each
  distinct point on the query-aware lines, and every pick of the
  recall-latency curves) is built as a faiss `IndexIVFFlat` (qa-ivf fork of faiss 1.15.0, flat quantizer on the
  same centroids) holding exactly the placement's entries
  (`add_preassigned`). For the query-aware points of one ell_train, one index
  grows along the greedy order. Search uses
  `SearchParametersIVF(nprobe=ell, skip_duplicate_ids=True)`, k = 100, for
  every method.
- Protocol (the paper's): one thread (`omp_set_num_threads(1)`), one query
  per search call from Python, 50 untimed warm-up queries, then the first 200
  test queries timed; this is repeated 3 times and the median of the three
  per-query means is reported. The time includes ranking the t centroids and
  the Python/SWIG call overhead.
- The whole run is pinned to one NUMA node (`numactl --cpunodebind=1
  --preferred=1`), so the timed index sits in memory local to the timing core.
  Without it, the same vanilla index timed twice differed by up to 40% on the
  high-dimensional datasets.
- Check: the faiss recall over all 1000 test queries at the same ell is
  recorded beside the exact recall. They agree up to distance ties.
- An index larger than `MAX_INDEX_GB` (default 256 GB: entries × (4d + 8)
  bytes plus the centroids) is not built or timed; its pick keeps its exact
  candidates and recall, and its latency is left empty.

## Differences from the paper

- ell is swept densely (every integer) rather than over powers of 2: with
  exact evaluation every ell costs nothing extra, and a powers-of-2 grid can
  overstate a method's cost at a fixed recall by up to 2x.
- No ell cap (the paper capped at 256 for the baselines and 64 for
  query-aware IVF); the stop rule above bounds the sweep, and vanilla IVF
  reaches recall 0.9 on every dataset.
- Query-aware IVF uses the base-vector clustering of the other methods on
  every dataset (the paper clustered the learning set on OOD datasets), so the
  comparison isolates the placement. The 9 OOD datasets are also run with
  learning-set centroids (next section).
- The size cap replaces α_train.
- The first round restricted the baselines to configurations of size ≤ 3
  when plotted and timed, and top-r to r ∈ {1, 2}; the second round adds the
  cheapest configuration at any size and r up to 32.
- Builds use 32 threads (the paper used 8), which affects no reported number.

## Learning-set centroids (OOD datasets)

On laion and imagenet-align (text queries over image embeddings), a query's
neighbours are spread over hundreds of base-vector lists: vanilla IVF needs
ell = 352 of 1000 lists on laion to reach recall 0.9, and 99% of the
(learning query, neighbour) pairs miss the probed lists at ell_train = 1, far
more than 2n copies can fix. These two, and then the other 7 OOD datasets,
are therefore rerun with every setting above unchanged except the centroids: `faiss.Kmeans(d, t, niter=20,
seed=1234)` on the learning queries, with the same t = floor(sqrt(n)) and the
base vectors still assigned to their L2-nearest centroid. Every method,
baselines included, uses these centroids:

    python -m scripts.baselines laion-clip-512-normalized --centroids learn --out results/learn-centroids
    python -m scripts.query_aware laion-clip-512-normalized --centroids learn --out results/learn-centroids
    python -m scripts.plot_size laion-clip-512-normalized --out results/learn-centroids

or, for several datasets,

    CENTROIDS=learn OUT=results/learn-centroids sh scripts/run_all.sh yi-128-ip llama-128-ip ...

When query-aware IVF may use learning-set centroids, every other method gets
the same choice: on each OOD dataset, vanilla IVF, each baseline and
query-aware IVF (at each size cap) take whichever of the two centroid sources
gives them fewer candidates (or lower latency) at recall 0.9. That is the
fair comparison; base-vector baselines against learning-set query-aware IVF
would overstate the gain (on imagenet-align, RAIRS with learning-set
centroids scans 27,860 candidates against SPANN's 185,014 with base-vector
centroids).

Results go to `results/learn-centroids/<dataset>/`. On the two inner-product
datasets with 128 dimensions, the learning queries lie far from the base
vectors in L2, so with learning-set centroids most base vectors share one
home list: the largest holds 245,041 of llama's 256,921 vectors and 50,962
of yi's 187,843, and vanilla IVF then needs ell = 504 of 506 (llama) and 427
of 433 (yi) lists for recall 0.9. Base-vector centroids are the meaningful
setting there.

## No size cap

Query-aware IVF's greedy runs until it covers every demand pair, and its line
continues past 3x up to the size of its cheapest configuration with no cap,
where it goes flat. Each baseline's cheapest configuration at any size (top-r
now up to r = 32, ε-closure and SPANN up to 8 copies) is picked and timed as
well; on the size-vs-cost charts it is a hollow point where it differs from
the one of size ≤ 3.

## Cold start

`scripts/query_aware.py --start empty` runs the same greedy from an empty
index instead of vanilla IVF: every (learning query, true neighbour) pair is
demand, a copy of p in list j covers the pairs (q, p) with j in R(q) at the
same cost, and a vector the greedy never copies is not stored at all, so it
can be found by no query. Size = copies / n, so sizes below 1 exist; the size
grid starts at 0.05. Everything else (picks, timing) is as for the warm start.
Writes `query_aware_cold.json`. On the inner-product datasets yi and llama
the test queries' neighbours concentrate on few base vectors, and a cold-start
index storing a fraction of the vectors reaches recall 0.9. On hotpotqa no
cold-start size reaches recall 0.9, with any of the three centroid sources.

## Split learning-set centroids (OOD datasets)

`--centroids learn-split`: k-means runs on a random part of the learning
queries (`qarep.data.learn_split`, seed 1234) and the greedy uses only the
others, so centroids and copies are fitted on disjoint queries. The k-means
part holds 10% of the m learning queries, raised to 39 t (below which faiss
warns that k-means has too few points) but at most m / 2:

| dataset | m | k-means part |
|---|---|---|
| yi, llama, lemur, muvera, yandex, laion | | 10% |
| coco-nomic | 114,054 | 20,709 (18%) |
| imagenet-align | 315,648 | 44,109 (14%) |
| hotpotqa | 96,845 | 48,422 (50%; 21 per list, below 39) |

Every method uses these centroids, as with `learn`. Results go to
`results/learn-split-centroids/<dataset>/`.

## Greedy against the LP optimum (the paper's Appendix C)

`scripts/lp.py` takes query-aware IVF's picks at recall 0.9 under caps 3
and none, rebuilds the instance the greedy solved (checking that the prefix
reproduces the recorded training recall), and solves the LP relaxation of
the budgeted problem at the budget the prefix spends, by Lagrangian
decomposition over vectors with HiGHS's dual simplex (`qarep/lp.py`, ported
from Jiaming's `lp_decomp.py`). Both bounds are verified, not taken from the
solver: the upper one by weak duality, the lower one by evaluating a
feasible mix of the final bracket's solutions; the search stops when they
agree to 1e-9. Coverage is the fraction of the demand pairs covered;
greedy / LP is a lower bound on the greedy's approximation ratio. Writes
`lp.json` (and `lp_cold.json` for the cold start). A pick with no copies
(laion and imagenet-align, base-vector centroids, warm start) spends nothing
and is skipped. Unlike the paper, the
picks are those of this replication's size caps on each centroid source,
not one index per dataset at the paper's α.

## Learning-set size

`scripts/query_aware.py --learn-fraction F` (F = 0.1, 0.2, 0.5) runs the
warm-start greedy on a random fraction of its learning queries (nested: one
permutation, seed 4321, so smaller sets are subsets of larger ones), on a
coarser size grid (steps of 0.1 to 3), without timing. Same centroids as the
full run. Writes `query_aware_learn10.json` etc.

## Index size and build time

Each pick in `picks.csv` carries its index size (entries × (4d + 8) bytes
plus the centroids, the IndexIVFFlat layout), its median and largest number
of entries per vector (and the share of vectors stored, for cold starts),
and its build time: k-means, then for baselines the 64 nearest centroids
and residuals plus the placement rule, for query-aware IVF the home
assignment, the learning queries' routing and the greedy, then the faiss
adds. The greedy's time is for its whole order to full coverage, an upper
bound for a prefix; SOAR computes its four λ together and each is charged
the whole time. Builds run with 32 threads.

## How the second round was run

Four queues in the `qarep` tmux session, each
`numactl --cpunodebind=N --preferred=N`: base-vector centroids on node 1
(two queues, alternate datasets, both smallest first), learning-set and
split learning-set centroids on node 0. Each runs `scripts/run_all.sh` with
the default steps (baselines, query_aware, query_aware_cold) over its
datasets, then again with
`STEPS="lp query_aware_learn10 query_aware_learn20 query_aware_learn50 lp_cold"`.

## Training against test (generalization)

`train_test.csv`, with training candidates from `scripts/train_test.py`. For
query-aware IVF at each size from 1x to 3x in steps of 0.1, each ℓ_train and
all three kinds of centroids, at ℓ = ℓ_train (the probe count the greedy
optimises): recall and candidates on the learning queries the greedy saw
against those on the test queries.

- Training recall: the share of the learning (query, neighbour) pairs found
  by probing ℓ_train lists, as recorded by `scripts/query_aware.py`. Test
  recall: recall@100 of the test queries at ℓ = ℓ_train.
- Candidates: list entries scanned per query at ℓ = ℓ_train, averaged over
  the learning or the test queries. A query that probes ℓ_train lists scans
  all their entries, so the mean is Σ_j w_j |list j|, with w_j the share of
  the queries that probe list j. `scripts/train_test.py` solves the greedy
  again for the lists at each size and stops unless it reproduces the
  recorded training recall and test candidates.
- On the 15 ID datasets the learning queries are 20% of the base vectors, so
  each is its own nearest neighbour and always finds it: at most 0.01 of
  training recall.

Base-vector centroids, medians over datasets and ℓ_train (range):

| size | training − test recall, ID | OOD | training ÷ test candidates, ID | OOD |
|---|---|---|---|---|
| 1x | +0.001 (−0.017 to +0.027) | +0.004 (−0.009 to +0.014) | 1.00 (0.98 to 1.02) | 1.00 (0.96 to 1.12) |
| 2x | +0.057 (+0.044 to +0.088) | +0.014 (−0.001 to +0.037) | 1.00 (0.99 to 1.02) | 1.00 (0.98 to 1.03) |
| 3x | +0.094 (+0.075 to +0.140) | +0.023 (−0.001 to +0.058) | 1.00 (0.98 to 1.02) | 1.00 (0.97 to 1.02) |

The copies cost the same on the test queries as on the learning queries but
help the learning queries more: by about 0.09 of recall at 3x on ID
datasets, 0.02 on OOD datasets. With learning-set centroids the OOD gap is
about the same (+0.017 at 2x and +0.019 at 3x; split learning-set centroids
+0.019 and +0.020). On llama the learning-set lists that the queries probe
hold no base vectors at size 1x, so recall and candidates are 0 there.

## Popularity baseline

`scripts/popular.py`, `popular.csv` (2026-12-12). A baseline that uses the
learning queries but no IVF: a base vector's mass is the number of learning
queries (the same as query-aware IVF's) that have it among their 100
nearest neighbours, and the index is the R vectors of most mass (ties by
id). A query scans all R, so it finds exactly those of its neighbours that
are among them: candidates are R, and recall against R is exact, computed
from the neighbour lists alone. `popular.csv` has recall at 200 values of R
log-spaced from 100 to n and at the smallest R reaching each recall target
of the recall curves (0.5, ..., 0.99); `size` is R / n, the share of the
base vectors the index holds. It has no centroids to rank, which an IVF
search also pays for (t of them) but does not count as candidates.

At recall 0.9, against query-aware IVF's candidates at size ≤ 3x:

- llama: 3,051 against 1,761 (1.7x), yi: 11,389 against 3,639 (3.1x);
  0.09x and 0.50x vanilla IVF's. Their learning queries' neighbours
  cover 13% and 44% of the base vectors. On llama it scans fewer candidates
  than query-aware IVF below recall 0.62, but more than its cold start at
  every target.
- The other 22 datasets: the learning queries' neighbours cover 48–100% of
  the base vectors, and R at recall 0.9 is 48–78% of n: 2.3–309x query-aware
  IVF's candidates (median 47x) and 1.9–190x vanilla IVF's (median 26x).

## Re-timing the headline latencies

The latencies above time each configuration once per run, in one sitting
(3 back-to-back repeats of 200 queries), on a machine shared with other
users' jobs, and keep only the median. `scripts/retime.py` times the
configurations behind the headline latencies again, more carefully, at
recall 0.9 and 0.95 (2026-12-08).

**Scope.** Base-vector centroids, and separately recall@100 >= 0.9 and
>= 0.95: each baseline's cheapest configuration of at most 3 entries per
vector and query-aware IVF's cheapest configuration under size caps 1, 1.5,
2, 2.5 and 3, picked from the exact results (`ivf.cheapest`; at 0.9 the
configurations of `points.csv`). Configurations with the same placement
(vanilla IVF, query-aware IVF at cap 1, a SPANN setting that adds no copies)
share one index but are timed separately, which shows the noise between
identical indexes. 228 configurations at 0.9 and 223 at 0.95, on all 24
datasets. At 0.9 every one was timed in the original runs; at 0.95 the 168
picks of the recall curves were (each baseline and query-aware IVF at cap
3), the other 55 (query-aware IVF at caps 1 to 2.5) have no earlier time.

**Placements** (`retime.py place`). Each placement is rebuilt with the
original run's code and seeds: k-means, the 64 nearest centroids, the
placement rule, and for query-aware IVF the greedy, stopped after the
largest prefix needed. Its exact recall and candidates at its ℓ must equal
the recorded ones, or the run stops. Placements are saved, so the timed
indexes can be rebuilt.

**Timing** (`retime.py time`). One process per dataset and target, pinned to
one physical core (`sched_setaffinity`), faiss on one thread, its memory
bound to the core's NUMA node (`numactl --membind`). Each index is the same
IndexIVFFlat as before (now filled list by list, which stores the same
index, checked in `tests/test_ivf.py`), searched with nprobe = ℓ, k = 100
and duplicate ids skipped. 10 rounds; each round visits every configuration
of the dataset once, in a new random order (seed 1234), runs 50 untimed
searches of the first test queries, then searches all 1000 test queries one
per call and times each call (`ivf.query_times`). Built indexes are kept
between visits up to 180 GB (120 GB on dpr and msmarco), least recently
used dropped first, so on dpr and msmarco some are rebuilt for a later
visit. The faiss recall is checked on the first visit.

**Memory placement.** A first re-timing (2026-12-07) only preferred the
core's node for memory (`numactl --preferred`). The node was short of free
memory (most of it held by the page cache), and the kernel then takes pages
from the other node instead of reclaiming, so some indexes were in the other
node's memory and searched up to 17% slower than the same index in local
memory, with no sign in the results except their time per candidate. On
cqadupstack-lemur, for example, vanilla IVF, top-r, ε-closure and
query-aware IVF at caps 1.5 and 3 were 12–17% slower there than with the
memory bound. With `--membind`, the time per candidate scanned is within
13% across the configurations of every dataset (median 5–7%), except llama
and yi, where query-aware IVF's searches are so short (0.05–0.2 ms) that
the fixed cost of each query (ranking the centroids) is a large part of
them. The first re-timing is superseded and not kept in `results/`.

**Interference.** A process on the timing core's SMT sibling slows the
search: another user's numeric job there made every search about 50%
slower in a test. So a program that only executes PAUSE (`scripts/spin.c`)
runs pinned to the sibling during the timing, and the scheduler puts other
processes elsewhere. Against a sibling left to the scheduler it makes
vanilla IVF's search 8–11% slower on glove, yahoo and codesearchnet and 7%
faster on cqadupstack-lemur, where other processes may have used the free
sibling (`scripts/retime_overhead.py`, `results/retime_overhead.json`: 3
passes each way, alternating, on core 117 with the memory bound, while the
other three cores were timing). Each visit records the share of its time
that other processes ran on the timing CPU and on the sibling (from
`/proc/stat`, minus our own and the PAUSE program's CPU time). `/proc/stat`
counts in 10 ms ticks, so for the shortest visits (searches under about
0.1 ms, 0.1 s per visit) a single tick of another process already counts as
more than 5%.

**Statistics.** A configuration's latency is the median over the 10 rounds
of its mean time per query (the paper's statistic, over 10 repeats of 1000
queries instead of 3 of 200); `latency_quiet_ms` is the same median over
the rounds in which other processes took less than 5% of the visit on both
the CPU and its sibling. Also kept: each round's mean, per-query
percentiles, and every query's time (`retime.npz`). Because each round
interleaves the configurations, slow periods of the machine affect all the
methods of a dataset alike, so ratios between methods are more reliable
than absolute times.

**How it was run.** 2026-12-08, 16:27–20:47 UTC, on one AMD EPYC 9575F (2 ×
64 cores, SMT on, governor `performance`) shared with other users' jobs.
Placements for 0.95 on NUMA node 0 (two queues, 32 threads); those for 0.9
are the first re-timing's, built by the same code. Timing on node 1, four
processes at a time on cores 98, 110, 117 and 127 (siblings 226, 238, 245
and 255; one per 8-core CCD; this account could use CPUs 0–63, 96–191 and
224–255), with the memory bound to node 1. The machine's load average was
about 40 until 19:50 UTC and up to 100 for most of the last hour, from other
users' jobs on the same CCDs, which share the L3 cache and the memory
bandwidth (each round records the load). 18 of the 48 timings (dataset and
target) saw a load of 65 or more; in these a configuration's 10 round means
differ by up to 76%, against up to 43% in the others. Ratios between methods
held: the best baseline ÷ query-aware IVF at cap 3 in time per query,
divided by the same ratio in candidates, has a median of 0.98 (0.91–1.01) in
these and 0.99 (0.95–1.03) in the others (llama and yi left out). Every
timing ran the same code (the hashes in each `retime.json` agree): commit
a355dc8 plus the changes that add re-timing (`scripts/retime.py`,
`qarep/ivf.py`); commit dc572fe, made during the run, changes nothing the
timing uses. Outputs: `results/<dataset>/retime.json` and `retime.npz` at
0.9, `retime_0.95.json` and `retime_0.95.npz` at 0.95 (per configuration and
per round, with the machine, the core, the memory policy, the load, software
versions and hashes of the code); `scripts/collect.py` gathers them into
`retime.csv`, with a column `target`.

**Results** (`retime.csv`).

- Every faiss recall is within 7e-5 of the exact recall; 66 of the 451
  are below it, on ccnews, imagenet-align, imagenet-clip and laion, from
  ties in distance in the ground truth. Two fall just under the target:
  SOAR and ε-closure on laion at 0.95 (0.94999).
- All 10 rounds were quiet for 223 of the 228 configurations at 0.9 and
  217 of the 223 at 0.95. The others are query-aware IVF on llama and yi,
  the shortest searches (0.05–0.2 ms), where one tick of another process
  counts as more than 5%; for every configuration the median over all
  rounds and over the quiet rounds differ by at most 1.2%.
- A configuration's 10 round means differ by a median of 9% (largest
  against smallest).
- Configurations with the same placement (vanilla IVF and query-aware IVF
  with no copies) differ by a median of 1.0% at 0.9 (at most 3.8%) and
  0.7% at 0.95 (at most 2.9%); in the first timing they differed by a
  median of 11% (at most 62%).
- Among the configurations of a dataset, one that scans fewer candidates
  than another is more than 3% slower only when the two are within 3.5%
  in candidates.
- New against first timing, per configuration: median 1.11× at both
  targets (middle half 0.97–1.23× at 0.9), range 0.24–1.64×. The holder
  accounts for up to 11%; the first timing's protocol, run again on core
  117 with the sibling free, also gave 4–20% more than the first timing on
  glove, yahoo, codesearchnet and cqadupstack-lemur, while timing all 1000
  queries instead of the first 200 changed the mean by less than 1.5%. So
  the machine itself has slowed since the first timing; absolute times
  depend on its state, and methods are compared within a dataset.
- Best baseline ÷ query-aware IVF, median over the 24 datasets:

  | recall | ≤ 1.5× | ≤ 2× | ≤ 3× |
  |---|---|---|---|
  | 0.9, time per query | 1.26× | 1.30× | 1.34× |
  | 0.9, candidates | 1.30× | 1.35× | 1.37× |
  | 0.95, time per query | 1.18× | 1.25× | 1.25× |
  | 0.95, candidates | 1.19× | 1.27× | 1.27× |

  At 0.9 query-aware IVF is at least as fast as the best baseline on every
  dataset at ≤ 2× (on laion, 1.00×, it adds no copies, so both time the
  vanilla IVF index). At 0.95 it is slower on laion (0.99×: it adds no
  copies, and SPANN scans 1% fewer candidates) and on codesearchnet at ≤ 2×
  (0.94×; 1.04× at ≤ 3×). The largest gains are on llama (11.5× at 0.9,
  14.6× at 0.95) and yi (5.3×, 6.4× at ≤ 3×), less than in candidates (18×
  and 6–7×) because of the fixed cost of each query.

- The first re-timing (memory preferred, not bound) gave 1.35× and 1.36× at
  0.9; its gains differed from these on the datasets whose indexes were
  partly in the other node's memory (hotpotqa 1.58× there against 1.38×
  here, where SOAR's index was remote; cqadupstack-lemur 1.13× against
  1.40× at ≤ 3×, where query-aware IVF's was).

## IVF with a popular set

`scripts/hybrid.py`, `hybrid.csv` (2026-12-14). The popularity baseline
combined with IVF, at index size 1x: the R base vectors of most mass leave
their home lists for a set every query scans, and the query also probes its
ℓ nearest lists, which hold every other vector. Same clustering and probe
rule as the baselines. Two kinds of mass: `plain`, the popularity
baseline's (a vector's count of learning (query, neighbour) pairs), and
`residual<ℓ_train>` for ℓ_train = 1, 2, 4, which counts only the pairs whose
home list the learning query does not probe at ℓ_train: the pairs
query-aware IVF covers with copies. Recall is exact (a neighbour is found if
it is in the set or its home list is probed); candidates are R plus the
entries of the probed lists. Every R in {0} and 400 values log-spaced from
10 to n is scored at every ℓ from 0 to t: R = 0 is vanilla IVF (checked
against `baselines.json`) and ℓ = 0 the popularity baseline (checked against
`popular.json`). `hybrid.csv` has, per mass, the cheapest (R, ℓ) reaching
each recall, thinned as `curves.csv`. R and ℓ are picked on the test
queries, as every method's setting is.

At recall 0.9 (cheapest over the masses):

- Fewer candidates than vanilla IVF on 11 of the 24 datasets, always with
  a residual mass; on the other 13 its cheapest R is 0, so it is vanilla
  IVF.
- More candidates than query-aware IVF at ≤ 2x on 23 of 24: median 1.46x
  (0.97–2.21x). The exception is imagenet-align (0.97x), where query-aware
  IVF adds nothing over vanilla IVF at 0.9.
- Largest gains over vanilla IVF: llama 3,037 candidates (vanilla IVF
  32,564; query-aware IVF at ≤ 2x 1,761), yi 6,167 (23,004; 4,427), glove
  193,742 (291,076; 174,126).

## Timing IVF with a popular set

`scripts/retime_hybrid.py`, `retime_hybrid.csv` (2026-12-14, 13:29–16:12
UTC). Scope: the 27 (dataset, target) pairs where some mass's cheapest point
at the target has R > 0, 11 at recall 0.9 and 16 at 0.95; elsewhere IVF with
a popular set is vanilla IVF, timed in `retime.csv`.

**Placements** (`retime_hybrid.py place`). Per mass, the cheapest (R, ℓ) at
the target, rebuilt with the centroids `retime.py` saved; its exact recall
and candidates must equal the recorded ones. Masses giving the same set and
ℓ share a configuration.

**Search.** An IndexIVFFlat of t + 1 lists, the popular set in the last. A
query ranks the t centroids with a flat index for its ℓ nearest lists, and
one faiss call (`search_preassigned`, with the search parameters of
`retime.py`: nprobe ℓ + 1, duplicate ids skipped) scans the popular set and
then these lists. Both calls are timed. With ℓ = 0 no centroid is ranked.

**Timing** (`retime_hybrid.py time`). In the same rounds, from
`retime.py`'s configurations for the target and with its saved placements:
vanilla IVF, query-aware IVF under caps 2 and 3, and every baseline of at
most cap entries per vector whose latency in `retime.csv` was within 10%
of the fastest such baseline, for caps 2 and 3. Also timed is vanilla IVF
searched the popular-set way (R = 0, `config` `mass=None R=0`), to measure
that search path. Protocol of `retime.py`: 10 rounds in a new random order,
50 untimed searches, then the 1000 test queries one per call; one process per
(dataset, target) on core 98, 110, 117 or 127 with its sibling held, memory
bound to node 1, built indexes kept up to 80 GB. LIRA (below) ran on node 0
meanwhile.

Results:

- Every faiss recall matches the exact recall, except for the distance ties
  of the re-timing (ccnews, imagenet-align, imagenet-clip and laion; the
  other methods' configurations give the same faiss recall as in
  `retime.csv`). 14 popular-set configurations there fall up to 6e-5 under
  the target.
- Search path: vanilla IVF searched the popular-set way against the usual
  way, median 0.99x at 0.9 (0.975–1.002x) and 1.00x at 0.95
  (0.967–1.018x). It is up to 3% faster on the shortest searches (llama,
  yi), whose fixed cost per call it lowers; popular-set times are not
  corrected for this.
- In the same rounds, best baseline ÷ query-aware IVF agrees with
  `retime.csv`: median 0.99 times its value at 0.9, 1.00 at 0.95.
- Popularity + IVF ÷ query-aware IVF at ≤ 3x, on the timed datasets: median
  1.41x in time (1.62x in candidates) at 0.9, 1.34x (1.49x) at 0.95. The
  gap in time is much smaller than in candidates on llama (1.10x against
  1.74x at 0.9) and yi (1.24x against 1.69x). There the cheapest ℓ is small
  (0 on llama, so no centroid is ranked), and the fixed cost per query is a
  large part of a search.
- It is the fastest baseline on 4 of the 11 timed datasets at 0.9 (llama,
  yi, glove, imagenet-align) and 7 of 16 at 0.95.
- Best baseline ÷ query-aware IVF in time per query, median over the 24
  datasets, without and with popularity + IVF among the baselines (with: its
  ratio to query-aware IVF in the same rounds where it was timed, the rest
  from `retime.csv`):

  | recall | ≤ 2x | ≤ 3x |
  |---|---|---|
  | 0.9 | 1.30x → 1.26x | 1.34x → 1.29x |
  | 0.95 | 1.25x → 1.22x | 1.25x → 1.22x |

  Geometric means: 1.47x → 1.23x and 1.52x → 1.28x at 0.9, 1.41x → 1.16x
  and 1.45x → 1.20x at 0.95. The largest gains shrink: llama 11.5x → 1.10x
  and yi 5.27x → 1.24x at 0.9 (≤ 3x), glove 1.57x → 1.12x. Query-aware IVF
  is slower than the best baseline at 0.9 only on imagenet-align (0.98x).
  At 0.95 and ≤ 2x it is slower on 6 datasets (yi 0.98x, cqadupstack-lemur
  0.95x, laion 0.99x, glove 0.94x, imagenet-align 0.97x, and codesearchnet
  0.94x as before); at ≤ 3x on 4 (cqadupstack-lemur 0.98x, laion 0.99x,
  glove 0.94x, imagenet-align 0.97x).

## LIRA

`scripts/lira.py`, `lira.csv` (2026-12-14). LIRA (Zeng et al., WWW 2025;
github.com/SimoneZeng/LIRA-ANN-search) learns which lists to probe and which
vectors to copy. Exact candidates, not timed. Same clustering and lists as
the baselines.

- Router: LIRA's two-branch MLP (`MLP_2_Input`). Its inputs are the query
  and its standardized distances to the t centroids (L2, or minus the inner
  product on `ip` data, as the probe rule ranks them; LIRA's code uses L2).
  It outputs one probability per list that the list holds one of the query's
  100 nearest neighbours. BCE loss, Adam at lr 1e-4, batch 512, shuffled
  batches, at least 10 epochs and 20,000 steps.
- Training data: `base` is a random 20% of the base vectors with their 100
  nearest among the other base vectors (LIRA trains on base vectors; on the
  15 ID datasets this is the learning set's recipe), on every dataset.
  `learn` is query-aware IVF's learning queries, on the 9 OOD datasets
  (query logs).
- Probe rules: `threshold`, LIRA's (the lists of probability > σ, σ from
  LIRA's grid 0.1–0.98 in steps of 0.02 and 25 values log-spaced from 1e-4
  to 0.1, so that it reaches high recall); `top` (the ℓ most probable lists,
  every ℓ); `centroid` (the ℓ nearest lists).
- Placements at sizes 1.03, 1.1, 1.25, 1.5 and 2x:
  - `none`: vanilla IVF.
  - `lira`: LIRA's redundancy, as its code. The vectors to which the router
    (run on the vector) gives the most lists of probability > 1/2 get one
    copy each, in their most probable other list if its probability is
    > 1/2; the router is not retrained.
  - `qa`: query-aware IVF's warm greedy at ℓ_train = 1, 2, 4.
  - `qa-router`: the same greedy with the learning queries probing their
    ℓ_train most probable lists under the router.
- `lira.csv` has, per router, rule, placement and size, the
  recall-candidates frontier over σ or ℓ and ℓ_train. With the centroid
  router, `qa` reproduces `query_aware.json` exactly at recall 0.9 and 0.95
  at the sizes both have (1.1, 1.5, 2x), except for 8 of 288
  (ℓ_train, size, target) at 2x. There `query_aware.py`, which tries
  only ℓ ≥ ℓ_train and stops past n entries per query, misses a cheaper
  point that `lira.py`, trying every ℓ, finds. Query-aware IVF's cheapest
  point under a cap of 1.1, 1.5 or 2 (over all of `query_aware.py`'s
  sizes) is never more than `lira.py`'s, so no result above changes.
- The router's cost is not counted, as ranking the centroids is not. Its MLP
  costs as many multiply-adds as computing the distances to 170–1,700 base
  vectors: least on high-dimensional datasets, most on llama (1,400), yi
  (1,250), yandex (1,570), glove (1,690) and dpr (1,700).

At recall 0.9 and size ≤ 1.5x, cheapest over the probe rules. The router is
the one trained on the learning queries where there is one, else the base
one:

- LIRA's redundancy does not help: under its router it scans a median 1.04x
  the candidates of no copies (0.89–1.06x), fewer on 2 of 24 datasets.
- Query-aware copies placed for the router scan fewer candidates than
  LIRA's copies on all 24 datasets: median 0.79x (0.18–0.91x).
- Against query-aware IVF (centroid router): LIRA's router with its own
  copies, median 1.36x (0.05–6.54x); with query-aware copies, median 1.11x
  (0.04–1.62x), fewer candidates on 9 of 24.
- The router wins by far on the OOD datasets whose queries lie far from
  the base vectors and their centroids. Router alone, with query-aware
  copies, and query-aware IVF:
  - laion: 35,923, 25,606 and 322,096 (vanilla IVF 312,591);
  - imagenet-align: 9,868, 7,770 and 190,759;
  - coco: 5,382, 3,845 and 27,892.

  With centroids from the learning queries ("Learning-set centroids"),
  query-aware IVF reaches 7,977 on imagenet-align, but not on laion
  (856,953) or coco (33,558 with split centroids). On llama and yi the
  router with query-aware copies scans 3,183 and 4,893 against 2,685 and
  5,836; with the router's cost counted, it beats query-aware IVF on
  neither.
- The router trained on base vectors (LIRA as published) does poorly on
  the OOD datasets. On llama it needs 145,489 candidates with no copies
  (vanilla IVF 32,564), and its loss on the test queries rises during
  training (0.50 → 0.69) while its training loss falls. Over the 24
  datasets, with its own copies, median 1.90x query-aware IVF.

## Hardware and software

Dual-socket AMD EPYC 9575F (2 × 64 cores, 256 threads), 3 TB RAM, shared with
other users' jobs during the runs (load around 40 of 256 threads), so the
latencies are noisier than the paper's. Python 3.12.14, numpy 2.5.3,
numba 0.67.0, h5py 3.16.0, faiss 1.15.0 (qa-ivf fork). Exact evaluation
and the greedy run with `OMP_NUM_THREADS=NUMBA_NUM_THREADS=32`.

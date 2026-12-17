# Approximate nearest-neighbour search: results and limits

This page covers the from-scratch C++ HNSW index (`paper_search/native/`) and what was measured with it. The generated result files in `results/` are the source of truth. This page explains them and says what they do not show. If a number here disagrees with a file in `results/`, the file is right.

## What was built

- `hnsw_toy.py`: a small Python HNSW used to learn the algorithm.
- `paper_search/native/`: a header-only C++ HNSW (`ps::HnswIndex`) with a plain-C interface, called from Python through `ctypes` (`hnsw_native.py`).
- `dense_hnsw.py`: `HnswDenseSearcher`, a drop-in replacement for the exact dense searcher.
- Settings for every run below: m=16, ef_construction=200, seed=0. They were not tuned.

## Result 1: one million SIFT vectors (speed against recall)

Data: SIFT1M (1,000,000 vectors, 128 dimensions), squared L2 distance, k=10, one query at a time, one thread, through the Python wrapper. Recall is tie-aware: a returned vector counts if it is at least as close as the exact k-th neighbour.

| ef | recall@10 | queries/s | mean ms | distances/query |
|---:|---:|---:|---:|---:|
| 10 | 0.7421 | 5704 | 0.175 | 420 |
| 20 | 0.8575 | 4020 | 0.249 | 610 |
| 40 | 0.9374 | 2549 | 0.392 | 958 |
| 80 | 0.9785 | 1551 | 0.645 | 1606 |
| 160 | 0.9946 | 888 | 1.127 | 2772 |
| 320 | 0.9991 | 500 | 2.001 | 4813 |

Index build: 1749 s (about 29 minutes), 5,190,143,414 distance computations. Full report: `results/ann_sift_1m.md`.

Reading it: exact search compares the query with all 1,000,000 vectors. At ef=160 the index compares about 2,772, roughly 360 times fewer, and still finds 99.5% of the true top 10.

## Result 2: against FAISS (100,000 vectors)

FAISS 1.16.1 HNSW with the same m and ef_construction, same data, same machine. Full table: `results/compare_100k.md`.

- At the same ef, FAISS is about 1.9 to 2.0 times faster per query. Where both reach recall of at least 0.99: ours 1784 queries/s at ef=80, FAISS 3585.
- FAISS builds the index in 49.1 s, ours in 105.2 s.
- Ours does about 10% more distance computations at the same ef.

Likely reasons for the speed gap (NOT tested): we compile with `-O3` but without `-march=native`, so the distance loop may not use the wide vector instructions FAISS uses, and every query pays Python call overhead. Do not state these as facts.

`hnswlib` was not installed, so there is no comparison against it.

## Result 3: inside the SciFact search pipeline

Question: does swapping exact dense search for HNSW change search quality? Protocol: ef chosen on the train split by a rule written in the code before any result was seen (smallest ef in the grid with recall@100 of at least 0.99 against exact search); the test split was run once.

- ef=150 was chosen on train.
- Test split, 300 queries: nDCG@10 is 0.720 (dense) and 0.740 (hybrid) for exact search and for HNSW, identical on all 300 queries.
- The dense top-10 list differs from exact on 3 of 300 queries; none of those swaps changed nDCG@10.
- HNSW does about 30% of the distance computations of exact search but is slower in wall-clock time here (about 1.2 ms against 0.4 ms per query). SciFact has only 5,183 documents, so exact search is a single fast matrix product. No speed-up is claimed on SciFact.

Full report: `results/scifact_hnsw_test.md`. The train table that chose ef: `results/scifact_hnsw_train.md`.

## Claims this supports

- "From-scratch C++ HNSW reaching recall@10 of 0.995 on SIFT1M at 888 queries/s, single thread, with about 360 times fewer distance computations than brute force."
- "About 2 times slower than FAISS HNSW at equal recall (100k vectors, same machine)."
- "In a hybrid BM25 + dense search on SciFact, HNSW gave nDCG@10 0.740, identical to exact search on all 300 test queries."

## Claims this does NOT support

- Beating FAISS or any library. We lose on speed.
- A speed-up on SciFact. There is none.
- Anything about other datasets, other distances, other hardware, or concurrent use.

## Limits

- **Hardware-bound timing.** All speeds are from one Windows 11 machine (AMD64 Family 25 Model 68, 16 logical CPUs, Python 3.12.10, g++ 14.1.0 from MinGW). Run-to-run noise is about 10%. Recall and distance counts do not depend on the machine; speeds do.
- **One run per setting.** No repeated runs with error bars for speed.
- **FAISS compared at 100k only**, not at 1M.
- **Build time.** 29 minutes for 1M vectors, single thread. Not suitable for large corpora as it stands.
- **Not thread-safe in C++.** The Python wrapper adds a lock, so calls are serialised.
- **Exact duplicate vectors.** Many identical vectors can make later copies unreachable. The plan is to remove duplicate chunks before indexing (Step 29).
- **MSVC (`cl`) is untested.** The build was only tried with g++.
- **One metric per run.** Squared L2 on SIFT, cosine on SciFact; no inner-product mode.
- **Tests:** unit tests plus mutation checks (deliberately breaking the code and confirming a test fails). Survivors were reviewed one by one and were equivalent changes. This shows the tests are sensitive, not that the code is bug-free.

## Reproduce

```text
python -m paper_search.build_native
python -m paper_search.evaluate_ann --help
python -m paper_search.ann_compare --data data/sift --n 100000 --queries 1000 --out results/compare_100k.json
python -m paper_search.evaluate_hnsw_search
python -m paper_search.evaluate_hnsw_search --final
```

The SIFT 1M run is described in the header of `paper_search/evaluate_ann.py` and `paper_search/ann_benchmark.py`. The SIFT data is not in the repository.

## Credits and terms

- SIFT1M comes from the TEXMEX corpus (INRIA; Jegou, Douze, Schmid). Our copy came through the ann-benchmarks conversion because the original FTP server failed. Check the TEXMEX page for its terms of use before redistributing anything derived from it. The data is not included in this repository.
- SciFact: Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020, in BEIR format (Thakur et al., 2021). Licence CC BY-NC 2.0, non-commercial use only. The data is not included in this repository.
- HNSW algorithm: Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs", 2016/2018.
# HNSW search in SciFact (test split, 300 queries, 5183 documents)

ef = 150 was chosen on the train split by a rule fixed beforehand (smallest ef in the grid whose mean tie-aware recall@100 against exact search is at least 0.99). The test split chose nothing.
Reproduce with `python -m paper_search.evaluate_hnsw_search` and then `python -m paper_search.evaluate_hnsw_search --final`.

## Retrieval quality

| system | nDCG@10 | 95% interval | recall@10 | recall@100 | MRR@10 |
|---|---|---|---|---|---|
| dense, exact | 0.720 | 0.677 to 0.762 | 0.845 | 0.953 | 0.684 |
| dense, HNSW (ef=150) | 0.720 | 0.677 to 0.762 | 0.845 | 0.953 | 0.684 |
| hybrid, exact | 0.740 | 0.699 to 0.780 | 0.880 | 0.972 | 0.702 |
| hybrid, HNSW (ef=150) | 0.740 | 0.699 to 0.780 | 0.880 | 0.972 | 0.702 |

The exact rows are the dense and hybrid rows of `results/scifact_test.md` (same code path); the HNSW rows differ only by the approximation.

## Does the approximation change quality? (nDCG@10, same queries, difference = HNSW minus exact)

| comparison | difference | 95% interval | better / worse / equal queries | p (Holm) | verdict |
|---|---|---|---|---|---|
| dense: HNSW vs exact | +0.0000 | +0.0000 to +0.0000 | 0 / 0 / 300 | 1.000 | not clear |
| hybrid: HNSW vs exact | +0.0000 | +0.0000 to +0.0000 | 0 / 0 / 300 | 1.000 | not clear |

Paired bootstrap and sign-flip test with 10,000 resamples (seed 20240601), Holm correction for 2 comparisons. "not clear" means a difference of this size cannot be told from chance on these queries; it does not prove the two are identical.

## How close is HNSW to exact search?

- Mean recall@10 against exact search: 0.9990; recall@100: 0.9946 (tie-aware).
- Queries whose dense top-10 list is not identical to exact: 3 of 300; whose top-10 set differs: 3 of 300.

## Cost (this machine, one run)

| search | distance computations per query | share of exact | ms per query |
|---|---:|---:|---:|
| exact | 5183 | 100.0% | 0.44 |
| HNSW (ef=150) | 1542 | 29.7% | 1.23 |

Index build: 10.0 s. Settings: m=16, ef_construction=200, seed=0, cosine distance, top 100 per engine.
Measured on: Windows-11-10.0.26300-SP0, AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, Python 3.12.10. Timing is one query at a time, one thread, through the Python wrapper, dense search only (the query embedding is not included in either row).
SciFact has only a few thousand documents, so exact search is already fast and no large speed-up is expected here; the speed results on one million vectors are in `results/ann_sift_1m.md`.

## Data credit

SciFact: Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020, in BEIR format (Thakur et al., 2021). Licensed CC BY-NC 2.0, non-commercial use only; the data is not included in this repository.

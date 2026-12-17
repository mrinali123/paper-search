HNSW search inside SciFact: train split, 809 queries, 5183 documents
m=16, ef_construction=200, seed=0, cosine distance, top 100 per engine
index build: 9.7 s, 15,131,761 distance computations

| search | ef | recall@10 | recall@100 | distances/query | % of exact | ms/query | nDCG@10 dense | nDCG@10 hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exact | - | 1.000 | 1.000 | 5183 | 100.0% | 0.47 | 0.7524 | 0.7670 |
| HNSW | 100 | 0.999 | 0.984 | 1201 | 23.2% | 0.97 | 0.7527 | 0.7670 |
| HNSW | 150 | 0.999 | 0.995 | 1550 | 29.9% | 1.24 | 0.7524 | 0.7670 |
| HNSW | 200 | 1.000 | 0.998 | 1839 | 35.5% | 1.45 | 0.7524 | 0.7670 |
| HNSW | 300 | 1.000 | 0.999 | 2304 | 44.5% | 1.84 | 0.7524 | 0.7670 |
| HNSW | 500 | 1.000 | 1.000 | 2973 | 57.4% | 2.41 | 0.7524 | 0.7670 |
| HNSW | 1000 | 1.000 | 1.000 | 3938 | 76.0% | 3.32 | 0.7524 | 0.7670 |

rule (fixed before looking at results): smallest ef in the grid whose mean tie-aware recall@100 against exact search is at least 0.99
RESULT: ef = 150

measured on: Windows-11-10.0.26300-SP0, AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, Python 3.12.10
timing: one query at a time, one thread, through the Python wrapper; one run, so expect some noise

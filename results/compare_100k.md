HNSW comparison on 100,000 vectors of length 128, 1,000 queries
m=16, ef_construction=200, k=10, distance: l2 (squared Euclidean), one thread

Speed at matched recall (smallest ef in the sweep that reaches the target; queries per second, higher is better)

| recall >= | ours | faiss |
|---:|---:|---:|
| 0.90 | 4474 (ef=20) | 8824 (ef=20) |
| 0.95 | 3092 (ef=40) | 5690 (ef=40) |
| 0.99 | 1784 (ef=80) | 3585 (ef=80) |

Build

| library | version | build seconds | build distance computations |
|---|---|---:|---:|
| ours | - | 105.2 | 399,423,718 |
| faiss | 1.16.1 | 49.1 | n/a |

ours, full sweep

| ef | recall@10 | queries/s | mean ms | p50 ms | p99 ms | distances/query |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.8318 | 5615 | 0.178 | 0.160 | 0.510 | 351 |
| 20 | 0.9253 | 4474 | 0.223 | 0.216 | 0.424 | 515 |
| 40 | 0.9761 | 3092 | 0.323 | 0.318 | 0.664 | 811 |
| 80 | 0.9958 | 1784 | 0.561 | 0.544 | 1.076 | 1333 |
| 160 | 0.9996 | 1069 | 0.936 | 0.929 | 1.516 | 2206 |
| 320 | 1.0000 | 645 | 1.551 | 1.548 | 2.491 | 3624 |

faiss, full sweep

| ef | recall@10 | queries/s | mean ms | p50 ms | p99 ms | distances/query |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.7911 | 13842 | 0.072 | 0.065 | 0.201 | 315 |
| 20 | 0.9069 | 8824 | 0.113 | 0.100 | 0.339 | 461 |
| 40 | 0.9704 | 5690 | 0.176 | 0.167 | 0.339 | 730 |
| 80 | 0.9948 | 3585 | 0.279 | 0.270 | 0.497 | 1213 |
| 160 | 0.9993 | 1953 | 0.512 | 0.500 | 0.862 | 2035 |
| 320 | 0.9999 | 983 | 1.018 | 1.006 | 1.566 | 3379 |

not compared: hnswlib (not installed; pip install hnswlib)

note: Same data, m, ef_construction, k, ef list, true answers and recall measure for every library.
note: One thread, one query at a time from Python, same timing code: per-call Python overhead is included for all.
note: Each library is a separate compiled program with its own build options (ours: -O3, no -march=native), so a speed gap is not only about the algorithm.
note: Distance counts come from each library's own counter: FAISS counts search only, hnswlib has none (n/a).

measured on: Windows-11-10.0.26300-SP0, AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, 16 logical CPUs, Python 3.12.10

HNSW on 1,000,000 vectors of length 128, 10,000 queries
m=16, ef_construction=200, seed=0, k=10, distance: l2 (squared Euclidean)
build: 1749.1 s, 5,190,143,414 distance computations

| ef | recall@10 | queries/s | mean ms | p50 ms | p99 ms | distances/query |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.7421 | 5704 | 0.175 | 0.167 | 0.337 | 420 |
| 20 | 0.8575 | 4020 | 0.249 | 0.241 | 0.427 | 610 |
| 40 | 0.9374 | 2549 | 0.392 | 0.387 | 0.628 | 958 |
| 80 | 0.9785 | 1551 | 0.645 | 0.652 | 0.953 | 1606 |
| 160 | 0.9946 | 888 | 1.127 | 1.153 | 1.619 | 2772 |
| 320 | 0.9991 | 500 | 2.001 | 2.057 | 2.956 | 4813 |

measured on: Windows-11-10.0.26300-SP0, AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, 16 logical CPUs, Python 3.12.10
timing: one query at a time, one thread, through the Python wrapper

HNSW on 100,000 vectors of length 128, 1,000 queries
m=16, ef_construction=200, seed=0, k=10, distance: l2 (squared Euclidean)
build: 105.6 s, 388,858,183 distance computations

| ef | recall@10 | queries/s | mean ms | p50 ms | p99 ms | distances/query |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.8318 | 6240 | 0.160 | 0.150 | 0.354 | 351 |
| 20 | 0.9253 | 4582 | 0.218 | 0.204 | 0.506 | 515 |
| 40 | 0.9761 | 2963 | 0.338 | 0.326 | 0.671 | 811 |
| 80 | 0.9958 | 1712 | 0.584 | 0.563 | 1.105 | 1333 |
| 160 | 0.9996 | 1070 | 0.935 | 0.931 | 1.508 | 2206 |
| 320 | 1.0000 | 644 | 1.553 | 1.531 | 2.560 | 3624 |

measured on: Windows-11-10.0.26300-SP0, AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, 16 logical CPUs, Python 3.12.10
timing: one query at a time, one thread, through the Python wrapper

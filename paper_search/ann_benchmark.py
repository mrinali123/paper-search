"""Measure the C++ HNSW index on SIFT1M-style data: how many true neighbours it finds, and how fast.

    python -m paper_search.ann_benchmark --data data/sift --n 100000 --queries 1000 --out results/ann_sift_100k.json

The data folder must hold sift_base.fvecs and sift_query.fvecs, and may hold sift_groundtruth.ivecs
(see the README: the files are not in the repository).

WHAT IS MEASURED
  recall@k   Of the k vectors that are truly nearest to a query (found by checking EVERY vector),
             how many did the index return? 1.0 means all of them.
             "Truly nearest" is tie-aware: when several vectors are equally far away, any of them is a
             correct answer, so a returned vector counts if it is no farther than the true k-th nearest.
  QPS        queries per second, one query at a time on one thread, timed with perf_counter around each
             Python call. It includes the Python wrapper's overhead (checking the vector, a call to read the
             index size, buffer set-up), so it is the speed a Python program sees. A faster C++-only
             number would need a separate benchmark program.
  distances  how many distance computations a query needed (the index counts them). Unlike QPS this does
             not depend on the computer, so it is the number to quote for "how much work is saved".
HOW IT IS REPORTED
  One curve: the same list of `ef` values (the speed/accuracy knob), fixed before running. Nothing is
  picked after looking at the results, so there is no tuning on the data being reported.
  Speed numbers belong to the machine that produced them; the report records that machine.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from paper_search.hnsw_native import NativeHnsw
from paper_search.native import load
from paper_search.vecio import count_vectors, read_fvecs, read_ivecs

TOLERANCE = 1e-9          # slack when comparing two float distances (relative, plus a tiny absolute part)
DEFAULT_EFS = (10, 20, 40, 80, 160, 320)
WARMUP_QUERIES = 200
PROGRESS_EVERY = 50000   # print a progress line every this many inserted vectors


# ---- exact answers -------------------------------------------------------------------------------

def _matrix(name, array):
    array = np.asarray(array)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must be a 2-dimensional array with at least one row and one column")
    return array


def _whole(name, value, minimum=1):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < minimum:
        raise ValueError(f"{name} must be a whole number of at least {minimum}, got {value!r}")
    return int(value)


def exact_knn(base, queries, k, base_block=20000, query_block=64):
    """The k truly nearest base rows of every query by squared Euclidean distance, checking all of them.

    Returns (ids, distances), each of shape (number of queries, k), nearest first, equal distances in
    row-number order. The distances are exact. If several rows are tied for the k-th place, which of them
    is returned is not specified (any is a correct answer; recall_at_k treats them all as correct).
    The search uses the fast formula |b|^2 - 2 q.b (the squared distance minus |q|^2) in float64 to find candidates,
    then recomputes the distance of each chosen row directly as sum((q - b)^2), so the reported distances
    are exact for the stored float32 numbers (and exactly the integers for whole-number data like SIFT).
    """
    base = _matrix("base", base)
    queries = _matrix("queries", queries)
    if base.shape[1] != queries.shape[1]:
        raise ValueError(f"base has length-{base.shape[1]} vectors but queries have length {queries.shape[1]}")
    n, nq = len(base), len(queries)
    k = _whole("k", k)
    if k > n:
        raise ValueError(f"k = {k} is more than the {n} vectors there are")
    best_d = np.full((nq, k), np.inf)
    best_i = np.full((nq, k), -1, dtype=np.int64)
    q64 = queries.astype(np.float64)
    for b_start in range(0, n, base_block):
        b = base[b_start:b_start + base_block].astype(np.float64)
        b_sq = (b * b).sum(axis=1)
        b_ids = np.arange(b_start, b_start + len(b), dtype=np.int64)
        for q_start in range(0, nq, query_block):
            q_end = min(q_start + query_block, nq)
            # |q|^2 is the same for every row of one query, so leaving it out cannot change the ranking
            d = b_sq[None, :] - 2.0 * (q64[q_start:q_end] @ b.T)
            cand_d = np.concatenate([best_d[q_start:q_end], d], axis=1)
            cand_i = np.concatenate([best_i[q_start:q_end], np.broadcast_to(b_ids, (q_end - q_start, len(b)))], axis=1)
            keep = np.argpartition(cand_d, k - 1, axis=1)[:, :k]
            best_d[q_start:q_end] = np.take_along_axis(cand_d, keep, axis=1)
            best_i[q_start:q_end] = np.take_along_axis(cand_i, keep, axis=1)
    ids = np.empty((nq, k), dtype=np.int64)
    dists = np.empty((nq, k), dtype=np.float64)
    for r in range(nq):
        diff = base[best_i[r]].astype(np.float64) - q64[r]
        exact = (diff * diff).sum(axis=1)
        order = np.lexsort((best_i[r], exact))  # by distance, then by row number
        ids[r] = best_i[r][order]
        dists[r] = exact[order]
    return ids, dists


def recall_at_k(base, queries, found, kth_distance, k):
    """Tie-aware recall@k: per query, the share of the k true neighbours that `found` contains.

    found[r] is the list of row numbers returned for query r (repeats count once). kth_distance[r] is the
    squared distance of the true k-th nearest row. A returned row counts if its own squared distance
    is no larger than that (with a tiny tolerance for float rounding). Returns (mean, per-query array).
    """
    base = _matrix("base", base)
    queries = _matrix("queries", queries)
    k = _whole("k", k)
    kth = np.asarray(kth_distance, dtype=np.float64)
    if len(found) != len(queries) or kth.shape != (len(queries),):
        raise ValueError("found and kth_distance need one entry per query")
    per_query = np.zeros(len(queries))
    for r in range(len(queries)):
        rows = sorted({int(i) for i in found[r]})
        if not rows:
            continue
        if rows[0] < 0 or rows[-1] >= len(base):
            raise ValueError(f"query {r}: returned row {rows[0] if rows[0] < 0 else rows[-1]} does not exist")
        diff = base[rows].astype(np.float64) - queries[r].astype(np.float64)
        distance = (diff * diff).sum(axis=1)
        limit = kth[r] * (1.0 + TOLERANCE) + TOLERANCE
        per_query[r] = min(1.0, np.count_nonzero(distance <= limit) / k)
    return float(per_query.mean()), per_query


def kth_from_groundtruth(base, queries, groundtruth, k):
    """The squared distance of the k-th true neighbour of every query, from a file's list of true neighbours."""
    groundtruth = _matrix("groundtruth", groundtruth)
    if groundtruth.shape[0] != len(queries):
        raise ValueError(f"the ground truth has {groundtruth.shape[0]} rows for {len(queries)} queries")
    if groundtruth.shape[1] < k:
        raise ValueError(f"the ground truth lists only {groundtruth.shape[1]} neighbours per query, k = {k}")
    rows = groundtruth[:, k - 1].astype(np.int64)
    if rows.min() < 0 or rows.max() >= len(base):
        raise ValueError("the ground truth names a base vector that is not there (using a smaller --n than the file's ground truth is for?)")
    diff = base[rows].astype(np.float64) - queries.astype(np.float64)
    return (diff * diff).sum(axis=1)


def truth_distances(base, queries, k, groundtruth=None, verify=50):
    """The true k-th distance for every query.

    With a ground-truth array it is used, after checking `verify` queries against our own exact search:
    a wrong file, or the wrong subset of the base, is caught here instead of giving silently wrong recall.
    Without one, the exact search runs for every query (slow for a million vectors)."""
    if groundtruth is None:
        return exact_knn(base, queries, k)[1][:, k - 1]
    claimed = kth_from_groundtruth(base, queries, groundtruth, k)
    check = int(verify)                      # slicing stops at the number of queries
    ours = exact_knn(base, queries[:check], k)[1][:, k - 1]
    if not np.allclose(claimed[:check], ours, rtol=TOLERANCE, atol=TOLERANCE):
        raise ValueError("the ground-truth file disagrees with an exact search on the first "
                         f"{min(check, len(queries))} queries: it does not belong to this data")
    return claimed


# ---- timing --------------------------------------------------------------------------------------

def measure_search(index, queries, k, ef, clock=time.perf_counter_ns, warmup=WARMUP_QUERIES):
    """Search every query once, one at a time. Returns (found rows per query, seconds per query, distance count)."""
    for query in queries[:warmup]:
        index.search(query, k=k, ef=ef)
    before = index.distance_count
    found = []
    seconds = np.empty(len(queries))
    for r, query in enumerate(queries):
        start = clock()
        result = index.search(query, k=k, ef=ef)
        end = clock()
        seconds[r] = (end - start) / 1e9
        found.append([node for node, _ in result])
    return found, seconds, index.distance_count - before


def summarize_timing(seconds, distances):
    n = len(seconds)
    if not seconds.sum() > 0:      # also true for an empty list and for NaN
        raise ValueError("no time was measured (the timer did not advance); cannot compute queries per second")
    milliseconds = seconds * 1000.0
    return {
        "qps": float(n / seconds.sum()),
        "mean_ms": float(milliseconds.mean()),
        "p50_ms": float(np.percentile(milliseconds, 50)),
        "p99_ms": float(np.percentile(milliseconds, 99)),
        "distances_per_query": float(distances / n),
    }


def run_benchmark(base, queries, kth_distance, k, m, ef_construction, efs, seed=0, progress=None,
                  clock=time.perf_counter_ns, warmup=WARMUP_QUERIES, library=None):
    """Build an index over `base` (squared Euclidean) and measure it at every ef. Returns a plain dict."""
    base = _matrix("base", base)
    queries = _matrix("queries", queries)
    k = _whole("k", k)
    efs = sorted({_whole("ef", e) for e in efs})
    if not efs:
        raise ValueError("efs must hold at least one value")
    if len(base) <= k:
        raise ValueError(f"the base ({len(base)} vectors) must have more vectors than k = {k}")
    points = []
    with NativeHnsw(base.shape[1], m=m, ef_construction=ef_construction, metric="l2", seed=seed,
                    library=library) as index:
        start = time.perf_counter()
        for i, row in enumerate(base):
            index.add(row)
            if progress is not None and (i + 1) % PROGRESS_EVERY == 0:
                progress(f"  built {i + 1} of {len(base)} vectors, {time.perf_counter() - start:.0f} s")
        build_seconds = time.perf_counter() - start
        build_distances = index.distance_count
        layers = index.layer_sizes()
        for ef in efs:
            found, seconds, distances = measure_search(index, queries, k, ef, clock=clock, warmup=warmup)
            recall, _ = recall_at_k(base, queries, found, kth_distance, k)
            points.append({"ef": ef, "recall": recall, **summarize_timing(seconds, distances)})
            if progress is not None:
                progress(f"  ef={ef}: recall@{k} {recall:.4f}, {points[-1]['qps']:.0f} queries/s")
    return {
        "data": {"base_vectors": int(len(base)), "queries": int(len(queries)), "dim": int(base.shape[1])},
        "settings": {"k": k, "m": int(m), "ef_construction": int(ef_construction), "seed": int(seed), "metric": "l2 (squared Euclidean)"},
        "build": {"seconds": build_seconds, "distance_computations": int(build_distances), "layer_sizes": layers},
        "points": points,
    }


# ---- reporting -----------------------------------------------------------------------------------

def system_info(library=None):
    """What the numbers were measured on. Speed means nothing without this."""
    commit = None
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).resolve().parent)
        if out.returncode == 0:
            commit = out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "native_abi_version": (library if library is not None else load()).abi_version,
        "git_commit": commit,
        "timing": "one query at a time, one thread, through the Python wrapper",
    }


def format_table(report):
    data, settings, build = report["data"], report["settings"], report["build"]
    k = settings["k"]
    lines = [
        f"HNSW on {data['base_vectors']:,} vectors of length {data['dim']}, {data['queries']:,} queries",
        f"m={settings['m']}, ef_construction={settings['ef_construction']}, seed={settings['seed']}, "
        f"k={k}, distance: {settings['metric']}",
        f"build: {build['seconds']:.1f} s, {build['distance_computations']:,} distance computations",
        "",
        f"| ef | recall@{k} | queries/s | mean ms | p50 ms | p99 ms | distances/query |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in report["points"]:
        lines.append(f"| {p['ef']} | {p['recall']:.4f} | {p['qps']:.0f} | {p['mean_ms']:.3f} | "
                     f"{p['p50_ms']:.3f} | {p['p99_ms']:.3f} | {p['distances_per_query']:.0f} |")
    system = report.get("system")
    if system:
        lines += ["", f"measured on: {system['platform']}, {system['processor'] or system['machine']}, "
                      f"{system['cpu_count']} logical CPUs, Python {system['python']}",
                  f"timing: {system['timing']}"]
    return "\n".join(lines)


# ---- command line --------------------------------------------------------------------------------

def parse_efs(text):
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--ef must be whole numbers separated by commas, got {text!r}")
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError("--ef needs at least one value, each at least 1")
    return values


def main(argv=None, out=sys.stdout):
    parser = argparse.ArgumentParser(description="Measure recall and speed of the C++ HNSW index on SIFT1M-style data.")
    parser.add_argument("--data", required=True, type=Path, help="folder with sift_base.fvecs and sift_query.fvecs")
    parser.add_argument("--n", type=int, default=None, help="use only the first N base vectors (default: all)")
    parser.add_argument("--queries", type=int, default=None, help="use only the first Q queries (default: all)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef", type=parse_efs, default=list(DEFAULT_EFS), help="comma-separated search ef values")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="where to write the JSON report (a .md table goes next to it)")
    args = parser.parse_args(argv)

    base_path = args.data / "sift_base.fvecs"
    query_path = args.data / "sift_query.fvecs"
    truth_path = args.data / "sift_groundtruth.ivecs"
    for path in (base_path, query_path):
        if not path.is_file():
            parser.error(f"{path} was not found")

    def say(text):
        print(text, file=out, flush=True)

    base = read_fvecs(base_path, max_vectors=args.n)
    queries = read_fvecs(query_path, max_vectors=args.queries)
    if base.shape[1] != queries.shape[1]:
        parser.error("the base and query files have different vector lengths")
    full_base = len(base) == count_vectors(base_path)[0]
    groundtruth = read_ivecs(truth_path, max_vectors=len(queries)) if full_base and truth_path.is_file() else None
    say(f"{len(base):,} base vectors, {len(queries):,} queries, length {base.shape[1]}; "
        + ("using the ground-truth file (checked against an exact search)" if groundtruth is not None
           else "computing exact neighbours (the ground-truth file only fits the full base)"))
    kth = truth_distances(base, queries, args.k, groundtruth)
    report = run_benchmark(base, queries, kth, args.k, args.m, args.ef_construction, args.ef, seed=args.seed, progress=say)
    report["system"] = system_info()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    table = format_table(report)
    args.out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    say("")
    say(table)
    say(f"\nwrote {args.out} and {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
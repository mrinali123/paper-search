"""Compare our C++ HNSW index with FAISS's HNSW and with hnswlib, on the same data, settings and computer.

    python -m paper_search.ann_compare --data data/sift --n 100000 --queries 1000 --out results/compare_100k.json

WHAT IS THE SAME FOR EVERY LIBRARY
  data (the same vectors, the same queries), m, ef_construction, k, the list of ef values, the true answers,
  and the recall measure (tie-aware recall@k from ann_benchmark.py). Everything runs on ONE thread, queries
  are sent ONE AT A TIME from Python, and the timing code is the same function for all of them, so the
  per-call Python overhead is included for every library.
WHY RECALL IS MATCHED INSTEAD OF ef
  The `ef` number means slightly different things in different libraries, so "the same ef" is not a fair
  comparison. The fair question is: how fast is each library when it finds at least 95% of the true neighbours?
  So the summary table picks, for fixed recall targets chosen in advance (0.90, 0.95, 0.99), the smallest ef
  in the sweep that reaches the target, and shows the speed at that ef. "not reached" means no ef in the
  sweep got there.
WHAT IS NOT THE SAME (said in every report)
  Each library is its own compiled program. Ours is built with -O3 but without -march=native; FAISS and
  hnswlib come with their own build options. A speed difference can come from code quality or from how the
  program was compiled, not only from the algorithm. Distance counts come from each library's own counter
  (FAISS counts only during search; hnswlib has no counter), so they can differ a little in what they count.
  The random generators differ, so the graphs are not identical.
"""
import argparse
import gc
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np

from paper_search.ann_benchmark import (DEFAULT_EFS, PROGRESS_EVERY, WARMUP_QUERIES, _matrix, _whole, measure_search,
                                        parse_efs, recall_at_k, summarize_timing, system_info, truth_distances)
from paper_search.hnsw_native import NativeHnsw
from paper_search.native import load
from paper_search.vecio import count_vectors, read_fvecs, read_ivecs

_now = time.perf_counter     # a name of our own, so tests can fake the build clock without touching `time`
RECALL_TARGETS = (0.90, 0.95, 0.99)      # fixed before running, never adjusted after seeing results
LIBRARY_NAMES = ("ours", "faiss", "hnswlib")
NOTES = [
    "Same data, m, ef_construction, k, ef list, true answers and recall measure for every library.",
    "One thread, one query at a time from Python, same timing code: per-call Python overhead is included for all.",
    "Each library is a separate compiled program with its own build options (ours: -O3, no -march=native), so a "
    "speed gap is not only about the algorithm.",
    "Distance counts come from each library's own counter: FAISS counts search only, hnswlib has none (n/a).",
]


# ---- one small adapter per library: same four things, so the timing code can treat them alike ---------

class OursAdapter:
    """Our C++ index through the Python wrapper."""
    key = "ours"
    counts_distances = True

    def __init__(self, library=None):
        self._library = library
        self._index = None

    def version(self):
        return None

    def build(self, base, m, ef_construction, seed, progress=None):
        self._index = NativeHnsw(base.shape[1], m=m, ef_construction=ef_construction, metric="l2", seed=seed,
                                 library=self._library)
        start = _now()
        for i, row in enumerate(base):
            self._index.add(row)
            if progress is not None and (i + 1) % PROGRESS_EVERY == 0:
                progress(f"    ours: built {i + 1} of {len(base)} vectors, {_now() - start:.0f} s")

    def search(self, query, k, ef):
        return self._index.search(query, k=k, ef=ef)

    @property
    def distance_count(self):
        return self._index.distance_count

    def build_distance_computations(self):
        return self._index.distance_count

    def close(self):
        if self._index is not None:
            self._index.close()
            self._index = None


class FaissAdapter:
    """FAISS's IndexHNSWFlat (squared Euclidean distance)."""
    key = "faiss"
    counts_distances = True

    def __init__(self):
        import faiss
        self._faiss = faiss
        self._index = None
        self._ef = None

    def version(self):
        return importlib.metadata.version("faiss-cpu")

    def build(self, base, m, ef_construction, seed, progress=None):
        faiss = self._faiss
        faiss.omp_set_num_threads(1)
        index = faiss.IndexHNSWFlat(base.shape[1], m)
        index.hnsw.efConstruction = ef_construction
        if progress is not None:
            progress("    faiss: building (this library prints no progress)")
        index.add(np.ascontiguousarray(base, dtype=np.float32))
        self._index = index
        self._ef = None

    def search(self, query, k, ef):
        if ef != self._ef:
            self._index.hnsw.efSearch = ef
            self._ef = ef
        distances, ids = self._index.search(np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1), k)
        return [(int(i), float(d)) for i, d in zip(ids[0], distances[0]) if i >= 0]

    @property
    def distance_count(self):
        return int(self._faiss.cvar.hnsw_stats.ndis)

    def build_distance_computations(self):
        return None       # FAISS does not count distances while building

    def close(self):
        self._index = None


class HnswlibAdapter:
    """hnswlib (squared Euclidean distance)."""
    key = "hnswlib"
    counts_distances = False

    def __init__(self):
        import hnswlib
        self._hnswlib = hnswlib
        self._index = None
        self._ef = None

    def version(self):
        return importlib.metadata.version("hnswlib")

    def build(self, base, m, ef_construction, seed, progress=None):
        index = self._hnswlib.Index(space="l2", dim=base.shape[1])
        index.init_index(max_elements=len(base), ef_construction=ef_construction, M=m, random_seed=seed)
        index.set_num_threads(1)
        if progress is not None:
            progress("    hnswlib: building (this library prints no progress)")
        index.add_items(np.ascontiguousarray(base, dtype=np.float32), np.arange(len(base)))
        self._index = index
        self._ef = None

    def search(self, query, k, ef):
        if ef != self._ef:
            self._index.set_ef(ef)
            self._ef = ef
        labels, distances = self._index.knn_query(np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1), k=k)
        return [(int(i), float(d)) for i, d in zip(labels[0], distances[0])]

    @property
    def distance_count(self):
        return 0

    def build_distance_computations(self):
        return None

    def close(self):
        self._index = None


# ---- running and summarising ---------------------------------------------------------------------

def run_library(adapter, base, queries, kth_distance, k, m, ef_construction, efs, seed=0, progress=None,
                clock=time.perf_counter_ns, warmup=WARMUP_QUERIES):
    """Build one library's index and measure it at every ef. Returns a plain dict. Always closes the adapter."""
    try:
        start = _now()
        adapter.build(base, m, ef_construction, seed, progress=progress)
        build_seconds = _now() - start
        points = []
        for ef in efs:
            found, seconds, distances = measure_search(adapter, queries, k, ef, clock=clock, warmup=warmup)
            recall, _ = recall_at_k(base, queries, found, kth_distance, k)
            summary = summarize_timing(seconds, distances)
            if not adapter.counts_distances:
                summary["distances_per_query"] = None
            points.append({"ef": ef, "recall": recall, **summary})
            if progress is not None:
                progress(f"    {adapter.key}: ef={ef} recall@{k} {recall:.4f}, {summary['qps']:.0f} queries/s")
        return {"version": adapter.version(), "build": {"seconds": build_seconds,
                                                         "distance_computations": adapter.build_distance_computations()},
                "points": points}
    finally:
        adapter.close()
        gc.collect()


def matched_recall(libraries, targets=RECALL_TARGETS):
    """For every target and library: the first ef (smallest) whose recall reaches the target, or None."""
    table = {}
    for target in targets:
        row = {}
        for name, result in libraries.items():
            hit = next((p for p in sorted(result["points"], key=lambda p: p["ef"]) if p["recall"] >= target), None)
            row[name] = None if hit is None else {"ef": hit["ef"], "recall": hit["recall"], "qps": hit["qps"],
                                                  "mean_ms": hit["mean_ms"]}
        table[f"{target:.2f}"] = row
    return table


def run_comparison(base, queries, kth_distance, k, m, ef_construction, efs, adapters, seed=0, progress=None,
                   clock=time.perf_counter_ns, warmup=WARMUP_QUERIES):
    """Run every adapter in turn on the same data. Returns the report dict (without the system section)."""
    base = _matrix("base", base)
    queries = _matrix("queries", queries)
    k = _whole("k", k)
    efs = sorted({_whole("ef", e) for e in efs})
    if not efs:
        raise ValueError("efs must hold at least one value")
    if efs[0] < k:
        raise ValueError(f"every ef must be at least k = {k} (the libraries treat a smaller ef differently), "
                         f"got {efs[0]}")
    if len(base) <= k:
        raise ValueError(f"the base ({len(base)} vectors) must have more vectors than k = {k}")
    adapters = list(adapters)
    if not adapters:
        raise ValueError("no libraries to compare")
    libraries = {}
    for adapter in adapters:
        if progress is not None:
            progress(f"  {adapter.key}: building and measuring")
        libraries[adapter.key] = run_library(adapter, base, queries, kth_distance, k, m, ef_construction, efs,
                                             seed=seed, progress=progress, clock=clock, warmup=warmup)
    return {
        "data": {"base_vectors": int(len(base)), "queries": int(len(queries)), "dim": int(base.shape[1])},
        "settings": {"k": k, "m": int(m), "ef_construction": int(ef_construction), "seed": int(seed),
                     "metric": "l2 (squared Euclidean)", "recall_targets": list(RECALL_TARGETS)},
        "libraries": libraries,
        "matched_recall": matched_recall(libraries),
        "notes": NOTES,
    }


# ---- reporting -----------------------------------------------------------------------------------

def _cell(value, fmt):
    return "n/a" if value is None else format(value, fmt)


def format_comparison(report):
    data, settings, libraries = report["data"], report["settings"], report["libraries"]
    k = settings["k"]
    names = list(libraries)
    lines = [
        f"HNSW comparison on {data['base_vectors']:,} vectors of length {data['dim']}, {data['queries']:,} queries",
        f"m={settings['m']}, ef_construction={settings['ef_construction']}, k={k}, "
        f"distance: {settings['metric']}, one thread",
        "",
        "Speed at matched recall (smallest ef in the sweep that reaches the target; queries per second, higher is better)",
        "",
        "| recall >= | " + " | ".join(names) + " |",
        "|---:|" + "---:|" * len(names),
    ]
    for target, row in report["matched_recall"].items():
        cells = []
        for name in names:
            hit = row[name]
            cells.append("not reached" if hit is None else f"{hit['qps']:.0f} (ef={hit['ef']})")
        lines.append(f"| {target} | " + " | ".join(cells) + " |")
    lines += ["", "Build", "", "| library | version | build seconds | build distance computations |", "|---|---|---:|---:|"]
    for name in names:
        result = libraries[name]
        lines.append(f"| {name} | {result['version'] or '-'} | {result['build']['seconds']:.1f} | "
                     f"{_cell(result['build']['distance_computations'], ',d')} |")
    for name in names:
        lines += ["", f"{name}, full sweep", "",
                  f"| ef | recall@{k} | queries/s | mean ms | p50 ms | p99 ms | distances/query |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for p in libraries[name]["points"]:
            lines.append(f"| {p['ef']} | {p['recall']:.4f} | {p['qps']:.0f} | {p['mean_ms']:.3f} | {p['p50_ms']:.3f} | "
                         f"{p['p99_ms']:.3f} | {_cell(p['distances_per_query'], '.0f')} |")
    skipped = report.get("skipped")
    if skipped:
        lines += ["", "not compared: " + "; ".join(f"{name} ({why})" for name, why in skipped.items())]
    lines += [""] + [f"note: {note}" for note in report["notes"]]
    system = report.get("system")
    if system:
        lines += ["", f"measured on: {system['platform']}, {system['processor'] or system['machine']}, "
                      f"{system['cpu_count']} logical CPUs, Python {system['python']}"]
    return "\n".join(lines)


# ---- command line --------------------------------------------------------------------------------

def parse_libs(text):
    names = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [name for name in names if name not in LIBRARY_NAMES]
    if not names or unknown or len(set(names)) != len(names) or "ours" not in names:
        raise argparse.ArgumentTypeError(
            f"--libs must be a comma-separated list without repeats from {', '.join(LIBRARY_NAMES)} and include 'ours', "
            f"got {text!r}")
    return names


def make_adapter(name, library=None):
    if name == "ours":
        return OursAdapter(library=library)
    if name == "faiss":
        return FaissAdapter()
    return HnswlibAdapter()


def main(argv=None, out=sys.stdout):
    parser = argparse.ArgumentParser(description="Compare our HNSW with FAISS and hnswlib on SIFT-style data.")
    parser.add_argument("--data", required=True, type=Path, help="folder with sift_base.fvecs and sift_query.fvecs")
    parser.add_argument("--n", type=int, default=None, help="use only the first N base vectors (default: all)")
    parser.add_argument("--queries", type=int, default=None, help="use only the first Q queries (default: all)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef", type=parse_efs, default=list(DEFAULT_EFS), help="comma-separated search ef values")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--libs", type=parse_libs, default=None,
                        help="comma-separated: ours,faiss,hnswlib (default: all that are installed; 'ours' is required)")
    parser.add_argument("--out", type=Path, required=True, help="JSON report path (a .md copy goes next to it)")
    args = parser.parse_args(argv)

    base_path, query_path = args.data / "sift_base.fvecs", args.data / "sift_query.fvecs"
    truth_path = args.data / "sift_groundtruth.ivecs"
    for path in (base_path, query_path):
        if not path.is_file():
            parser.error(f"{path} was not found")

    def say(text):
        print(text, file=out, flush=True)

    # choose the libraries first: a missing one should stop the run before any long work
    wanted = args.libs if args.libs is not None else list(LIBRARY_NAMES)
    adapters, skipped = [], {}
    lib = load()
    for name in wanted:
        try:
            adapters.append(make_adapter(name, library=lib))
        except ImportError:
            hint = {"faiss": "pip install faiss-cpu", "hnswlib": "pip install hnswlib"}[name]
            if args.libs is not None:
                parser.error(f"{name} is not installed ({hint})")
            skipped[name] = f"not installed; {hint}"
            say(f"skipping {name}: not installed ({hint})")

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
    report = run_comparison(base, queries, kth, args.k, args.m, args.ef_construction, args.ef, adapters,
                            seed=args.seed, progress=say)
    system = system_info(lib)
    system["libraries"] = {a.key: a.version() for a in adapters}
    report["system"] = system
    if skipped:
        report["skipped"] = skipped
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    table = format_comparison(report)
    args.out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    say("")
    say(table)
    say(f"\nwrote {args.out} and {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""How much does approximate search (the toy HNSW) lose against exact search, and what does it save?

Run from the project root (after download_model and embed_corpus):
    python -m paper_search.evaluate_ann                      train queries, m=16, ef_construction=200
    python -m paper_search.evaluate_ann --m 8 --ef 10,20,50  other settings

What it does, on the real SciFact embeddings:
  1. Embeds the queries and finds the EXACT nearest documents for each (the brute-force dense search
     of step 10). This is the ground truth.
  2. Builds a toy HNSW index over the same document vectors (pure Python: expect a minute or so).
  3. For several values of ef, searches every query with the index and reports
       recall@10     how many of the exact top-10 the index found, on average
       distances     how many distances it computed per query (exact search computes one per
                     document). This is the cost that does not depend on the computer.
       ms/query      wall-clock time on THIS machine (it varies between machines)
       nDCG@10       the actual search quality on SciFact, to see whether approximation hurts it

Recall is measured by distance, not by document id: a result counts as correct if it is at least as
close to the query as the exact k-th nearest document. Otherwise two documents at exactly the same
distance would make the index look wrong for returning the other one.

Settings (m, ef_construction, which ef to use) are chosen on the TRAIN split. The test split is
locked here (--final) and is for the report in the step that plugs the index into search.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from paper_search.data import DatasetError, load_split
from paper_search.dense import DenseSearcher, top_documents
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR
from paper_search.embedder import Embedder, ModelNotFoundError
from paper_search.hnsw_toy import HNSWIndex
from paper_search.metrics import evaluate

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
DEFAULT_EF_VALUES = "10,20,40,80,160,320"
K = 10                       # results per query that are compared and scored
TIE_TOLERANCE = 1e-5         # two distances closer than this count as equal (float32 rounding)
TARGET_RECALLS = (0.95, 0.99)
PROGRESS_EVERY = 1000


def parse_ef_values(text):
    """'10,20,40' -> [10, 20, 40] (sorted, no repeats). Raises ValueError for anything else."""
    try:
        values = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(f"--ef must be whole numbers separated by commas, got {text!r}") from None
    if not values or any(value < 1 for value in values):
        raise ValueError(f"--ef values must be at least 1, got {text!r}")
    return sorted(set(values))


def kth_distances(distances, k):
    """For each query (row of distances), the distance of its k-th nearest document (k is capped at the document count)."""
    k = min(k, distances.shape[1])
    return np.partition(distances, k - 1, axis=1)[:, k - 1]


def query_recall(found_rows, query_distances, kth_distance, k):
    """Share of the k exact neighbours the index found for one query (0 to 1).

    A found document counts if it is at least as close as the exact k-th nearest (within the float
    tolerance); only the first k found are looked at. The share is out of min(k, number of documents).
    """
    k = min(k, len(query_distances))
    good = sum(1 for row in found_rows[:k] if query_distances[row] <= kth_distance + TIE_TOLERANCE)
    return good / k


def exact_reference(query_vectors, matrix, doc_ids, query_ids, k=K):
    """The ground truth from exact search: (distance of every query to every document,
    each query's k-th nearest distance, the exact top-k run {query_id: [doc_id, ...]}).
    The run is the same ranking dense search uses (best first, ties by document id)."""
    scores = query_vectors @ matrix.T
    distances = 1.0 - scores
    run = {q: [d for d, _ in top_documents(scores[i], doc_ids, k)] for i, q in enumerate(query_ids)}
    return distances, kth_distances(distances, k), run


def build_index(matrix, m, ef_construction, seed, progress=None):
    """Insert every row of matrix into a new HNSWIndex. progress(done, total) is called now and then."""
    index = HNSWIndex(m=m, ef_construction=ef_construction, metric="cosine", seed=seed)
    total = len(matrix)
    for done, row in enumerate(matrix, start=1):
        index.add(row)
        if progress is not None and done % PROGRESS_EVERY == 0:
            progress(done, total)
    return index


def sweep(index, query_vectors, distances, kth, doc_ids, query_ids, ef_values, k=K, clock=time.perf_counter):
    """Search every query at each ef. Returns one dict per ef with recall, cost, time and the run."""
    rows = []
    for ef in ef_values:
        index.distance_count = 0
        started = clock()
        found = [[node for node, _ in index.search(vector, k, ef)] for vector in query_vectors]
        elapsed = clock() - started
        count = len(query_vectors)
        recalls = [query_recall(found[i], distances[i], kth[i], k) for i in range(count)]
        rows.append({
            "ef": ef,
            "recall": float(np.mean(recalls)),
            "distances": index.distance_count / count,
            "ms": 1000.0 * elapsed / count,
            "run": {query_ids[i]: [doc_ids[node] for node in found[i]] for i in range(count)},
        })
    return rows


def smallest_ef(rows, target):
    """The smallest ef whose recall reaches the target, or None if none does."""
    for row in rows:
        if row["recall"] >= target:
            return row["ef"]
    return None


def report_lines(split_name, query_count, doc_count, settings, build_seconds, build_distances, layer_sizes,
                 rows, exact_ndcg, ndcgs):
    """The printed report."""
    m, ef_construction, seed = settings
    lines = [
        f"Toy HNSW vs exact search on SciFact ({split_name} split, {query_count} queries, {doc_count} documents)",
        f"index: m={m}, ef_construction={ef_construction}, seed={seed}, cosine; nodes per layer {layer_sizes}",
        f"build: {build_seconds:.1f} s, {build_distances:,} distance computations ({build_distances / doc_count:,.0f} per document)",
        "times are for this machine; the distance counts do not depend on it",
        "",
        f"{'ef':>6}{'recall@10':>11}{'distances/query':>17}{'of exact':>10}{'ms/query':>10}{'nDCG@10':>9}",
    ]
    for row, ndcg in zip(rows, ndcgs):
        lines.append(
            f"{row['ef']:>6}{row['recall']:>11.3f}{row['distances']:>17.0f}{row['distances'] / doc_count:>10.1%}"
            f"{row['ms']:>10.2f}{ndcg:>9.3f}"
        )
    lines.append(f"{'exact':>6}{1.0:>11.3f}{doc_count:>17}{1.0:>10.1%}{'':>10}{exact_ndcg:>9.3f}")
    lines.append("")
    for target in TARGET_RECALLS:
        found = smallest_ef(rows, target)
        lines.append(
            f"smallest ef with recall@10 >= {target:.2f}: " + (str(found) if found is not None else "none of the values tried")
        )
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare toy HNSW with exact search on SciFact.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where the document embeddings are kept")
    parser.add_argument("--split", default="train", help="which queries to use: train (test needs --final)")
    parser.add_argument("--final", action="store_true", help="allow the test split: only for the final report")
    parser.add_argument("--m", type=int, default=16, help="links per node (layer 0 allows twice as many)")
    parser.add_argument("--ef-construction", type=int, default=200, help="search width while building")
    parser.add_argument("--seed", type=int, default=0, help="seed for the random layer choice")
    parser.add_argument("--ef", default=DEFAULT_EF_VALUES, help="search widths to try, comma separated")
    args = parser.parse_args(argv)

    if args.split == "test" and not args.final:
        print("ERROR: the test split is locked until the final report (use --final then).", file=sys.stderr)
        return 1
    try:
        ef_values = parse_ef_values(args.ef)
        split = load_split(args.dir, args.split)
        embedder = Embedder.from_directory(args.model_dir, query_prefix="")
        dense = DenseSearcher.from_corpus(split.corpus, embedder, args.cache_dir)
        query_ids = list(split.queries)
        query_vectors = embedder.embed_queries([split.queries[q] for q in query_ids])
        distances, kth, exact_run = exact_reference(query_vectors, dense.matrix, dense.doc_ids, query_ids)
        exact_ndcg = evaluate(exact_run, split.qrels)["ndcg@10"]

        def progress(done, total):
            print(f"  inserted {done} of {total} documents...", file=sys.stderr, flush=True)

        print(f"building the index over {len(dense.matrix)} documents (pure Python: this takes a minute or so)...", file=sys.stderr, flush=True)
        started = time.perf_counter()
        index = build_index(dense.matrix, args.m, args.ef_construction, args.seed, progress)
        build_seconds = time.perf_counter() - started
        build_distances = index.distance_count
        rows = sweep(index, query_vectors, distances, kth, dense.doc_ids, query_ids, ef_values)
        ndcgs = [evaluate(row["run"], split.qrels)["ndcg@10"] for row in rows]
    except (DatasetError, ModelNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    lines = report_lines(split.name, len(query_ids), len(dense.matrix), (args.m, args.ef_construction, args.seed),
                         build_seconds, build_distances, index.layer_sizes(), rows, exact_ndcg, ndcgs)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
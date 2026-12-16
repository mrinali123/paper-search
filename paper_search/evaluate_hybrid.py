"""Run hybrid search (BM25 + dense, fused with RRF) on a split and compare it to each part.

Run from the project root (after download_model and embed_corpus):
    python -m paper_search.evaluate_hybrid                          train split, k=60, equal weights
    python -m paper_search.evaluate_hybrid --k 30 --dense-weight 2  other fusion settings (train)

The two parts are the setups already chosen in earlier steps, not re-chosen here:
  BM25   stemmed, default k1=1.2 and b=0.75          (steps 7 and 8, chosen on train)
  dense  no query instruction, exact cosine search   (step 11, chosen on train)

Step 12 uses the textbook RRF setting (k=60, equal weights) as a first look.
Step 13 will tune k and the weights on TRAIN and report once on test.
The test split is therefore locked here: it needs --final, which is for that last
report. Looking at test after every experiment would quietly tune on it.
"""
import argparse
import sys
from pathlib import Path

from paper_search.bm25 import BM25
from paper_search.data import DatasetError, load_split
from paper_search.dense import DenseSearcher
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR
from paper_search.embedder import Embedder, ModelNotFoundError
from paper_search.evaluate_bm25 import RESULT_DEPTH, queries_without_hits
from paper_search.evaluate_dense import SHOWN_METRICS, paired_counts
from paper_search.hybrid import DEFAULT_K, fuse_runs
from paper_search.index import InvertedIndex
from paper_search.metrics import evaluate
from paper_search.tokenizer import tokenize_stemmed

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"


def engine_runs(split, embedder, cache_dir):
    """Run BM25 (stemmed) and dense search once. Returns (bm25_run, dense_run), each top 100 per query."""
    bm25 = BM25(InvertedIndex.build(split.corpus, tokenizer=tokenize_stemmed))
    embedder.query_prefix = ""
    dense = DenseSearcher.from_corpus(split.corpus, embedder, cache_dir)
    return bm25.run(split.queries, top_k=RESULT_DEPTH), dense.run(split.queries, top_k=RESULT_DEPTH)


def report_lines(split, bm25_run, dense_run, hybrid_run, k, weights):
    """The printed report: one table and the per-query comparisons."""
    count = len(split.queries)
    scores = {
        "BM25": evaluate(bm25_run, split.qrels),
        "dense": evaluate(dense_run, split.qrels),
        "hybrid": evaluate(hybrid_run, split.qrels),
    }
    lines = [
        f"Hybrid search (BM25 + dense, RRF) on SciFact ({split.name} split, {count} queries)",
        f"settings: k={k:g}, weight BM25={weights[0]:g}, weight dense={weights[1]:g}, each engine contributes its top {RESULT_DEPTH}",
        "BM25 = stemmed, k1=1.2, b=0.75.  dense = bge-small-en-v1.5, no query instruction.",
        "",
        f"{'metric':<12}{'BM25':>9}{'dense':>9}{'hybrid':>9}{'hybrid - dense':>16}",
    ]
    for name in SHOWN_METRICS:
        lines.append(
            f"{name:<12}{scores['BM25'][name]:>9.3f}{scores['dense'][name]:>9.3f}{scores['hybrid'][name]:>9.3f}"
            f"{scores['hybrid'][name] - scores['dense'][name]:>+16.3f}"
        )
    misses = {
        label: len(queries_without_hits(run, split.qrels, 10))
        for label, run in (("BM25", bm25_run), ("dense", dense_run), ("hybrid", hybrid_run))
    }
    lines += [
        "",
        f"queries with no relevant paper in the top 10: BM25 {misses['BM25']}, dense {misses['dense']}, hybrid {misses['hybrid']} (of {count})",
    ]
    for label, other in (("dense", dense_run), ("BM25", bm25_run)):
        better, worse, same = paired_counts(other, hybrid_run, split.qrels)
        lines.append(f"per query (nDCG@10), hybrid vs {label}: better on {better}, worse on {worse}, equal on {same}")
    lines.append("(a rough picture only: proper significance tests come in step 14)")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate hybrid (BM25 + dense) search on SciFact.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where the document embeddings are kept")
    parser.add_argument("--split", default="train", help="which queries to use: train (test needs --final)")
    parser.add_argument("--final", action="store_true", help="allow the test split: only for the last report of step 13")
    parser.add_argument("--k", type=float, default=DEFAULT_K, help="RRF constant")
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    args = parser.parse_args(argv)

    if args.split == "test" and not args.final:
        print("ERROR: the test split is only for the final report of step 13 (use --final then).", file=sys.stderr)
        return 1
    weights = [args.bm25_weight, args.dense_weight]
    try:
        split = load_split(args.dir, args.split)
        embedder = Embedder.from_directory(args.model_dir)
        bm25_run, dense_run = engine_runs(split, embedder, args.cache_dir)
        hybrid_run = fuse_runs([bm25_run, dense_run], weights, args.k, RESULT_DEPTH)
    except (DatasetError, ModelNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("\n".join(report_lines(split, bm25_run, dense_run, hybrid_run, args.k, weights)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""Run BM25 on every SciFact query of a split and score it with the metrics.

Run from the project root:
    python -m paper_search.evaluate_bm25
    python -m paper_search.evaluate_bm25 --stem
    python -m paper_search.evaluate_bm25 --split train --stem
    python -m paper_search.evaluate_bm25 --k1 1.5 --b 0.6 --failures 10

Rule of this project: choices (stemming, k1, b, fusion weights) are made by
looking at the TRAIN split. The TEST split is only used to report the final
number of the chosen setup. Choosing by the test score would flatter it.
"""
import argparse
import sys
import time
from pathlib import Path

from paper_search.bm25 import DEFAULT_B, DEFAULT_K1, BM25
from paper_search.data import DatasetError, load_split
from paper_search.index import InvertedIndex
from paper_search.metrics import evaluate
from paper_search.tokenizer import tokenize, tokenize_stemmed

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
RESULT_DEPTH = 100  # how many results are kept per query (recall@100 needs 100)

# nDCG@10 of BM25 on the SciFact TEST split reported in the BEIR paper
# (Thakur et al., 2021). Their BM25 runs in Elasticsearch with its own text
# analysis, so a from-scratch version is expected to land close, not exactly.
PUBLISHED_NDCG10 = 0.665


def run_bm25(split, k1=DEFAULT_K1, b=DEFAULT_B, stem=False):
    """Search every query of the split. Returns (run, seconds spent searching)."""
    tokenizer = tokenize_stemmed if stem else tokenize
    engine = BM25(InvertedIndex.build(split.corpus, tokenizer=tokenizer), k1=k1, b=b)
    started = time.perf_counter()
    run = engine.run(split.queries, top_k=RESULT_DEPTH)
    return run, time.perf_counter() - started


def queries_without_hits(run, qrels, k):
    """Ids of queries that have no relevant document in the top k, in query order."""
    missed = []
    for query_id, judgments in qrels.items():
        relevant = {doc_id for doc_id, grade in judgments.items() if grade > 0}
        if not relevant.intersection(run[query_id][:k]):
            missed.append(query_id)
    return missed


def report(split, run, seconds, k1, b, failures=5, stem=False):
    """Return the lines of the printed report."""
    averages = evaluate(run, split.qrels)
    count = len(split.queries)
    missed_top10 = queries_without_hits(run, split.qrels, 10)
    missed_top100 = queries_without_hits(run, split.qrels, RESULT_DEPTH)
    ndcg_line = f"ndcg@10     {averages['ndcg@10']:.3f}"
    if split.name == "test":  # the published number is for the test split only
        difference = averages["ndcg@10"] - PUBLISHED_NDCG10
        ndcg_line += f"   (published BEIR BM25: {PUBLISHED_NDCG10:.3f}, difference {difference:+.3f})"
    lines = [
        f"BM25 on SciFact ({split.name} split, {count} queries)",
        f"settings: k1={k1}, b={b}, stop words removed, {'Porter stemming' if stem else 'no stemming'}",
        "",
        ndcg_line,
        f"recall@10   {averages['recall@10']:.3f}",
        f"recall@100  {averages['recall@100']:.3f}",
        f"mrr@10      {averages['mrr@10']:.3f}",
        "",
        f"queries with no relevant paper in the top 10:   {len(missed_top10)} of {count}",
        f"queries with no relevant paper in the top 100:  {len(missed_top100)} of {count}",
        f"search time (this computer): {seconds:.2f} s for {count} queries",
    ]
    if failures and missed_top100:
        lines += ["", f"examples of queries with no relevant paper in the top {RESULT_DEPTH}:"]
        for query_id in missed_top100[:failures]:
            lines.append(f"  [{query_id}] {split.queries[query_id]}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate BM25 on SciFact.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--split", default="test", help="which queries to use: train or test")
    parser.add_argument("--stem", action="store_true", help="use the Porter stemmer")
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    parser.add_argument("--failures", type=int, default=5, help="how many failed queries to show")
    args = parser.parse_args(argv)
    try:
        split = load_split(args.dir, args.split)
        run, seconds = run_bm25(split, args.k1, args.b, args.stem)
    except (DatasetError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("\n".join(report(split, run, seconds, args.k1, args.b, args.failures, args.stem)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
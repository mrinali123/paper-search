"""Run dense (meaning-based) search on every SciFact query of a split and score it.

Run from the project root (after download_model and embed_corpus):
    python -m paper_search.evaluate_dense --compare            decide the query instruction (TRAIN only)
    python -m paper_search.evaluate_dense --split train        one setting, no instruction
    python -m paper_search.evaluate_dense --split test         final number (add --instruction if it won)

Rule of this project: choices are made on the TRAIN split, and the TEST split
is used only to report the final number of the chosen setup.

The one choice made here is whether to put the bge "query instruction" in front
of every query. The rule is fixed BEFORE looking at any numbers: use the
instruction only if it raises nDCG@10 on the 809 train queries by at least
MIN_GAIN (0.005); otherwise keep the simpler setting, no instruction. There are
no other knobs, and the 809 queries are plenty for a yes/no choice, so no
cross-validation is needed (that was for k1/b, which had a whole grid).
--compare refuses to run on the test split, so the choice cannot be made there.

--compare also shows BM25 (stemmed, default k1 and b, the Step 7-8 setup) on the
same queries, and how the two engines overlap. That motivates Step 12 (fusion).
"""
import argparse
import sys
import time
from pathlib import Path

from paper_search.bm25 import BM25
from paper_search.data import DatasetError, load_split
from paper_search.dense import DenseSearcher
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR
from paper_search.embedder import QUERY_INSTRUCTION, Embedder, ModelNotFoundError
from paper_search.evaluate_bm25 import RESULT_DEPTH, queries_without_hits
from paper_search.index import InvertedIndex
from paper_search.metrics import evaluate, evaluate_per_query
from paper_search.tokenizer import tokenize_stemmed

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
MIN_GAIN = 0.005
TIE_TOLERANCE = 1e-9
SHOWN_METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr@10")


def run_dense(engine, split):
    """Search every query of the split. Returns (run, seconds spent searching)."""
    started = time.perf_counter()
    run = engine.run(split.queries, top_k=RESULT_DEPTH)
    return run, time.perf_counter() - started


def use_instruction(plain_ndcg, instruction_ndcg, min_gain=MIN_GAIN):
    """The fixed rule: the instruction must win by at least min_gain."""
    return instruction_ndcg - plain_ndcg >= min_gain


def paired_counts(run_a, run_b, qrels):
    """For each query compare nDCG@10 of run b against run a. Returns (b_better, b_worse, same)."""
    scores_a = evaluate_per_query(run_a, qrels)
    scores_b = evaluate_per_query(run_b, qrels)
    better = worse = same = 0
    for query_id in qrels:
        difference = scores_b[query_id]["ndcg@10"] - scores_a[query_id]["ndcg@10"]
        if difference > TIE_TOLERANCE:
            better += 1
        elif difference < -TIE_TOLERANCE:
            worse += 1
        else:
            same += 1
    return better, worse, same


def overlap_counts(run_a, run_b, qrels, k=10):
    """How many queries have a relevant paper in the top k of: both, only a, only b, neither."""
    missed_a = set(queries_without_hits(run_a, qrels, k))
    missed_b = set(queries_without_hits(run_b, qrels, k))
    both = only_a = only_b = neither = 0
    for query_id in qrels:
        a_hit, b_hit = query_id not in missed_a, query_id not in missed_b
        if a_hit and b_hit:
            both += 1
        elif a_hit:
            only_a += 1
        elif b_hit:
            only_b += 1
        else:
            neither += 1
    return both, only_a, only_b, neither


def report(split, run, seconds, instruction, failures=5):
    """Return the lines of the printed report for one setting."""
    averages = evaluate(run, split.qrels)
    count = len(split.queries)
    missed_top10 = queries_without_hits(run, split.qrels, 10)
    missed_top100 = queries_without_hits(run, split.qrels, RESULT_DEPTH)
    lines = [
        f"Dense search (bge-small-en-v1.5) on SciFact ({split.name} split, {count} queries)",
        f"settings: {'with' if instruction else 'no'} query instruction, exact cosine search",
        "",
        f"ndcg@10     {averages['ndcg@10']:.3f}",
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


def comparison_lines(split, run_plain, run_instruction, run_bm25):
    """The --compare report: table, paired counts, the decision, BM25 overlap."""
    plain = evaluate(run_plain, split.qrels)
    instructed = evaluate(run_instruction, split.qrels)
    bm25 = evaluate(run_bm25, split.qrels)
    count = len(split.queries)
    lines = [
        f"Choosing the query instruction on the {split.name} split ({count} queries)",
        "",
        f"{'metric':<12}{'no instruction':>16}{'instruction':>13}{'difference':>12}{'BM25 stemmed':>14}",
    ]
    for name in SHOWN_METRICS:
        lines.append(
            f"{name:<12}{plain[name]:>16.3f}{instructed[name]:>13.3f}"
            f"{instructed[name] - plain[name]:>+12.3f}{bm25[name]:>14.3f}"
        )
    better, worse, same = paired_counts(run_plain, run_instruction, split.qrels)
    lines += [
        "",
        f"per query (nDCG@10), the instruction is better on {better}, worse on {worse}, equal on {same} queries",
        "(a rough picture only: proper significance tests come in step 14)",
        "",
    ]
    chosen = use_instruction(plain["ndcg@10"], instructed["ndcg@10"])
    gain = instructed["ndcg@10"] - plain["ndcg@10"]
    if chosen:
        lines.append(f"RESULT: use the query instruction (nDCG@10 gain {gain:+.3f} is at least {MIN_GAIN}).")
    else:
        lines.append(f"RESULT: do not use the instruction (nDCG@10 gain {gain:+.3f} is below {MIN_GAIN}); keep the simpler setting.")
    best = run_instruction if chosen else run_plain
    both, only_bm25, only_dense, neither = overlap_counts(run_bm25, best, split.qrels, k=10)
    lines += [
        "",
        "BM25 (stemmed) vs the chosen dense setting, relevant paper in the top 10 for:",
        f"  both engines     {both:>4} queries",
        f"  only BM25        {only_bm25:>4} queries",
        f"  only dense       {only_dense:>4} queries",
        f"  neither          {neither:>4} queries",
    ]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate dense search on SciFact.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where the document embeddings are kept")
    parser.add_argument("--split", default="train", help="which queries to use: train or test")
    parser.add_argument("--instruction", action="store_true", help="put the query instruction before each query")
    parser.add_argument("--compare", action="store_true", help="compare with and without the instruction (train only)")
    parser.add_argument("--failures", type=int, default=5, help="how many failed queries to show")
    args = parser.parse_args(argv)

    if args.compare and args.split != "train":
        print("ERROR: --compare chooses a setting, so it only runs on the train split.", file=sys.stderr)
        return 1
    try:
        split = load_split(args.dir, args.split)
        embedder = Embedder.from_directory(args.model_dir)
    except (DatasetError, ModelNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    try:
        print("loading document embeddings (computed once, then cached)...", flush=True)
        engine = DenseSearcher.from_corpus(split.corpus, embedder, args.cache_dir, log=print)
        if args.compare:
            embedder.query_prefix = ""
            run_plain, _ = run_dense(engine, split)
            embedder.query_prefix = QUERY_INSTRUCTION
            run_instruction, _ = run_dense(engine, split)
            bm25 = BM25(InvertedIndex.build(split.corpus, tokenizer=tokenize_stemmed))
            run_bm25 = bm25.run(split.queries, top_k=RESULT_DEPTH)
            print("\n".join(comparison_lines(split, run_plain, run_instruction, run_bm25)))
        else:
            embedder.query_prefix = QUERY_INSTRUCTION if args.instruction else ""
            run, seconds = run_dense(engine, split)
            print("\n".join(report(split, run, seconds, args.instruction, args.failures)))
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
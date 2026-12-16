"""The final results table for SciFact: the one reproducible artifact behind the resume numbers.

Run from the project root (after download_model and embed_corpus):
    python -m paper_search.results

It runs the three setups chosen in earlier steps ONCE on the 300 TEST queries, adds
confidence intervals and paired significance tests, and writes the result to
results/scifact_test.md (small, no dataset content, safe to commit).

The setups are fixed in this file on purpose and cannot be changed from the command line:
  BM25    stemmed, k1=1.2, b=0.75                       chosen on train (steps 7, 8)
  dense   bge-small-en-v1.5, no query instruction       chosen on train (step 11)
  hybrid  RRF with k=20, dense weight 2, BM25 weight 1  chosen on train by cross-validation (step 13)
A script that can be re-run with other settings would invite choosing the best-looking row on
test, which is exactly the mistake this protocol avoids. To change a setup, redo its tuning step
on train, then change the constant here.

The unstemmed BM25 row is the setup other people publish, so it is the one to compare with
published BM25 numbers. It is a reference row, not a competitor.
"""
import argparse
import sys
from pathlib import Path

from paper_search.bm25 import BM25
from paper_search.data import DatasetError, load_split
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR
from paper_search.embedder import Embedder, ModelNotFoundError
from paper_search.evaluate_bm25 import RESULT_DEPTH
from paper_search.evaluate_hybrid import engine_runs
from paper_search.hybrid import fuse_runs
from paper_search.index import InvertedIndex
from paper_search.metrics import evaluate, evaluate_per_query
from paper_search.significance import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    bootstrap_ci,
    compare,
    holm,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = PROJECT_ROOT / "data" / "scifact"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "scifact_test.md"

HYBRID_K = 20
HYBRID_DENSE_WEIGHT = 2
HYBRID_BM25_WEIGHT = 1
ALPHA = 0.05

# Numbers other people published, for a sanity check only. Their protocols differ from ours.
PUBLISHED_BM25 = 0.665        # BEIR paper (Thakur et al., 2021), SciFact nDCG@10, plain BM25
PUBLISHED_BGE_SMALL = 0.713   # BAAI/bge-small-en-v1.5 model card, MTEB SciFact nDCG@10

SYSTEMS = ("BM25 (plain)", "BM25 (stemmed)", "dense", "hybrid")
COMPARISONS = (
    ("hybrid", "dense"),
    ("hybrid", "BM25 (stemmed)"),
    ("dense", "BM25 (stemmed)"),
)  # (system, baseline): the difference reported is system minus baseline
SHOWN_METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr@10")


def ndcg_by_query(run, qrels):
    per_query = evaluate_per_query(run, qrels, recall_ks=(10,))
    return {query_id: values["ndcg@10"] for query_id, values in per_query.items()}


def build_runs(split, embedder, cache_dir):
    """Run every system once on the split. Returns {system name: run}."""
    stemmed_run, dense_run = engine_runs(split, embedder, cache_dir)
    plain_run = BM25(InvertedIndex.build(split.corpus)).run(split.queries, top_k=RESULT_DEPTH)
    hybrid_run = fuse_runs(
        [stemmed_run, dense_run], [HYBRID_BM25_WEIGHT, HYBRID_DENSE_WEIGHT], HYBRID_K, RESULT_DEPTH
    )
    return {"BM25 (plain)": plain_run, "BM25 (stemmed)": stemmed_run, "dense": dense_run, "hybrid": hybrid_run}


def format_p(p_value):
    return "<0.001" if p_value < 0.001 else f"{p_value:.3f}"


def verdict(comparison, adjusted_p):
    """'clear' only if the interval excludes 0 AND the corrected p-value is below ALPHA."""
    interval_excludes_zero = comparison.ci_low > 0 or comparison.ci_high < 0
    return "clear" if interval_excludes_zero and adjusted_p < ALPHA else "not clear"


def report_lines(split, runs, resamples=DEFAULT_RESAMPLES, seed=DEFAULT_SEED):
    """The whole results file as a list of markdown lines."""
    count = len(split.queries)
    scores = {name: evaluate(run, split.qrels) for name, run in runs.items()}
    per_query = {name: ndcg_by_query(run, split.qrels) for name, run in runs.items()}

    lines = [
        f"# SciFact results ({split.name} split, {count} queries)",
        "",
        "Every number comes from one run of the three setups chosen on the train split;",
        "the test split was not used to choose anything. Reproduce with `python -m paper_search.results`.",
        "",
        "## Retrieval quality",
        "",
        "| system | nDCG@10 | 95% interval | recall@10 | recall@100 | MRR@10 |",
        "|---|---|---|---|---|---|",
    ]
    for name in SYSTEMS:
        low, high = bootstrap_ci(list(per_query[name].values()), resamples, seed)
        row = scores[name]
        lines.append(
            f"| {name} | {row['ndcg@10']:.3f} | {low:.3f} to {high:.3f} | "
            f"{row['recall@10']:.3f} | {row['recall@100']:.3f} | {row['mrr@10']:.3f} |"
        )
    lines += [
        "",
        "The interval says how far each average could move with a different sample of 300 questions.",
        "",
        "## Paired comparisons (nDCG@10, same queries, difference = system minus baseline)",
        "",
        "| system vs baseline | difference | 95% interval | better / worse / equal queries | p (Holm) | verdict |",
        "|---|---|---|---|---|---|",
    ]
    results = [compare(per_query[base], per_query[system], resamples, seed) for system, base in COMPARISONS]
    adjusted = holm([r.p_value for r in results])
    for (system, base), result, p_adjusted in zip(COMPARISONS, results, adjusted):
        lines.append(
            f"| {system} vs {base} | {result.difference:+.3f} | {result.ci_low:+.3f} to {result.ci_high:+.3f} | "
            f"{result.better} / {result.worse} / {result.equal} | {format_p(p_adjusted)} | "
            f"{verdict(result, p_adjusted)} |"
        )
    lines += [
        "",
        f"Paired bootstrap with {resamples:,} resamples and a sign-flip randomisation test with {resamples:,} flips "
        f"(seed {seed}); p-values corrected for the {len(COMPARISONS)} comparisons with Holm. "
        f"A gap is called clear only if its interval excludes 0 and the corrected p is below {ALPHA}.",
        "",
        "## Published reference points (different protocols; a sanity check, not a contest)",
        "",
        f"- Plain BM25: published {PUBLISHED_BM25:.3f} (BEIR paper); ours {scores['BM25 (plain)']['ndcg@10']:.3f}.",
        f"- bge-small-en-v1.5 dense: published {PUBLISHED_BGE_SMALL:.3f} (model card, MTEB); "
        f"ours {scores['dense']['ndcg@10']:.3f} with no query instruction.",
        "",
        "## Setups",
        "",
        "- BM25: own implementation, own tokenizer and Porter stemmer, k1=1.2, b=0.75.",
        "- dense: BAAI/bge-small-en-v1.5 (ONNX, pinned revision), exact cosine search, no query instruction.",
        f"- hybrid: reciprocal rank fusion, k={HYBRID_K}, BM25 weight {HYBRID_BM25_WEIGHT}, "
        f"dense weight {HYBRID_DENSE_WEIGHT}, each engine contributes its top {RESULT_DEPTH}.",
        "- Choices were made on the train split (cross-validated for the fusion settings).",
        "",
        "## Data credit",
        "",
        "SciFact: Wadden et al., \"Fact or Fiction: Verifying Scientific Claims\", EMNLP 2020, "
        "in BEIR format (Thakur et al., 2021). Licensed CC BY-NC 2.0, non-commercial use only; "
        "the data is not included in this repository.",
    ]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Final SciFact results table with significance tests.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where the document embeddings are kept")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="where to write the markdown results")
    args = parser.parse_args(argv)
    try:
        split = load_split(args.dir, "test")
        embedder = Embedder.from_directory(args.model_dir)
        runs = build_runs(split, embedder, args.cache_dir)
        lines = report_lines(split, runs)
    except (DatasetError, ModelNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    text = "\n".join(lines) + "\n"
    output = Path(args.output)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    except OSError as e:
        print(f"ERROR: could not write {output}: {e}", file=sys.stderr)
        return 1
    print(text)
    print(f"written to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""Tune the hybrid's two RRF settings on the TRAIN queries, and ask: is hybrid worth it at all?

Run from the project root (after download_model and embed_corpus):
    python -m paper_search.tune_fusion

The two settings:
  k             how much the very top ranks matter (small k: rank 1 counts much more than rank 5)
  dense weight  how much the dense engine's vote counts compared with BM25's (BM25 is fixed at 1;
                only the ratio matters, so one number is enough)

The question that really matters is not "which hybrid setting is best?" but "does the best
hybrid beat plain dense search?". Dense search alone is simpler (one engine, no fusion), so
hybrid has to earn its place. The fixed rule, set before seeing any result:

  * Pick the best (k, weight) pair inside 5-fold cross-validation: choose it on 4/5 of the train
    queries, score it on the 1/5 it has never seen, repeat so every query is held out once.
  * Compare that honest score with dense search alone on the same queries.
  * Use hybrid only if the honest gain is at least MIN_GAIN (0.005). Otherwise: dense alone.

Only the train split is read. The test split is not touched here; it is used once afterwards
(python -m paper_search.evaluate_hybrid --final --split test ...), after this decision is made.
"""
import argparse
import sys
from pathlib import Path

from paper_search.data import DatasetError, load_split
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR
from paper_search.embedder import Embedder, ModelNotFoundError
from paper_search.evaluate_hybrid import engine_runs
from paper_search.hybrid import DEFAULT_K, fuse_runs
from paper_search.metrics import evaluate_per_query
from paper_search.tune_bm25 import FOLDS, MIN_GAIN, best_setting, mean_score

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
GRID_K = (5, 10, 20, 40, 60, 100)
GRID_DENSE_WEIGHT = (0.5, 0.75, 1, 1.5, 2, 3, 5)
TEXTBOOK = (DEFAULT_K, 1)  # k=60, equal weights


def ndcg_by_query(run, qrels):
    """nDCG@10 of every query: {query_id: value}."""
    per_query = evaluate_per_query(run, qrels, recall_ks=(10,))
    return {query_id: values["ndcg@10"] for query_id, values in per_query.items()}


def grid_search(bm25_run, dense_run, qrels, k_values=GRID_K, weight_values=GRID_DENSE_WEIGHT, progress=None):
    """Score every (k, dense weight) pair: {(k, weight): {query_id: nDCG@10}}.

    The two engines were run once; only the cheap fusion is repeated for each pair.
    """
    table = {}
    total = len(k_values) * len(weight_values)
    for k in k_values:
        for weight in weight_values:
            fused = fuse_runs([bm25_run, dense_run], [1, weight], k, top_k=10)
            table[(k, weight)] = ndcg_by_query(fused, qrels)
            if progress:
                progress(len(table), total)
    return table


def cross_validate(table, baseline, folds=FOLDS):
    """Return (tuned_score, baseline_score, settings_chosen_per_fold).

    Each query is held out exactly once. The setting used to score a held-out query was
    chosen without looking at that query. baseline is {query_id: score} of the thing to beat.
    """
    query_ids = sorted(next(iter(table.values())))
    if set(baseline) != set(query_ids):
        raise ValueError("the baseline does not cover the same queries as the table")
    if len(query_ids) < folds:
        raise ValueError(f"need at least {folds} queries for {folds}-fold cross-validation, got {len(query_ids)}")
    held_out_total = 0.0
    chosen = []
    for fold in range(folds):
        held_out = [q for position, q in enumerate(query_ids) if position % folds == fold]
        training = [q for position, q in enumerate(query_ids) if position % folds != fold]
        setting = best_setting(table, training)
        chosen.append(setting)
        held_out_total += sum(table[setting][q] for q in held_out)
    return held_out_total / len(query_ids), mean_score(baseline, query_ids), chosen


def decide(cv_gain, best_on_all):
    """The fixed rule: hybrid with best_on_all only for an honest gain of MIN_GAIN or more, else None (dense alone)."""
    return best_on_all if cv_gain >= MIN_GAIN else None


def format_table(table, query_ids, k_values=GRID_K, weight_values=GRID_DENSE_WEIGHT):
    """Mean nDCG@10 per setting (rows k, columns dense weight). The best cell is marked with *."""
    best = best_setting(table, query_ids)
    lines = ["           " + "".join(f"w={w:<7g}" for w in weight_values)]
    for k in k_values:
        row = f"k={k:<7g} "
        for w in weight_values:
            mark = "*" if (k, w) == best else " "
            row += f"{mean_score(table[(k, w)], query_ids):.3f}{mark}   "
        lines.append(row.rstrip())
    return lines


def report(table, dense_scores, bm25_scores, split_name, query_count):
    query_ids = sorted(next(iter(table.values())))
    k_values = sorted({k for k, _ in table})
    weight_values = sorted({w for _, w in table})
    best = best_setting(table, query_ids)
    best_all = mean_score(table[best], query_ids)
    dense_all = mean_score(dense_scores, query_ids)
    bm25_all = mean_score(bm25_scores, query_ids)
    tuned_cv, dense_cv, chosen = cross_validate(table, dense_scores)
    gain = tuned_cv - dense_cv
    final = decide(gain, best)
    lines = [
        f"Tuning the hybrid on the {split_name.upper()} split ({query_count} queries)",
        "nDCG@10 for each setting (k down, dense weight across; BM25 weight is 1; best marked *):",
        "",
        *format_table(table, query_ids, k_values, weight_values),
        "",
        f"BM25 alone (stemmed)         {bm25_all:.3f}",
        f"dense alone                  {dense_all:.3f}",
        f"textbook RRF (k=60, w=1)     {mean_score(table[TEXTBOOK], query_ids):.3f}" if TEXTBOOK in table else "textbook RRF (k=60, w=1)     (not in this grid)",
        f"best hybrid on all queries   {best_all:.3f}  at k={best[0]:g}, dense weight={best[1]:g}"
        f"  ({best_all - dense_all:+.3f} vs dense alone, flattered by these same queries)",
        "",
        f"{FOLDS}-fold cross-validation (settings scored on queries they were not chosen on):",
        f"  tuned hybrid {tuned_cv:.3f} vs dense alone {dense_cv:.3f}  ->  honest gain {gain:+.3f}",
        "  settings picked in each fold: " + ", ".join(f"(k={k:g}, w={w:g})" for k, w in chosen),
        "",
        f"rule: use the hybrid only if the honest gain over dense alone is at least {MIN_GAIN}",
    ]
    if final is None:
        lines.append("RESULT: the hybrid does not clearly beat dense alone. Use dense alone.")
    else:
        lines.append(f"RESULT: use the hybrid with k={final[0]:g}, dense weight={final[1]:g}.")
    lines.append(f"for the final test report, run the setting shown above as 'best hybrid': k={best[0]:g}, dense weight={best[1]:g}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tune the RRF settings on the SciFact train split.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where the document embeddings are kept")
    args = parser.parse_args(argv)
    try:
        split = load_split(args.dir, "train")
        embedder = Embedder.from_directory(args.model_dir)
        print("running BM25 and dense search once on the train queries...", flush=True)
        bm25_run, dense_run = engine_runs(split, embedder, args.cache_dir)
        total = len(GRID_K) * len(GRID_DENSE_WEIGHT)
        print(f"fusing with {total} settings...", flush=True)
        table = grid_search(bm25_run, dense_run, split.qrels)
        lines = report(
            table, ndcg_by_query(dense_run, split.qrels), ndcg_by_query(bm25_run, split.qrels),
            split.name, len(split.queries),
        )
    except (DatasetError, ModelNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print()
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
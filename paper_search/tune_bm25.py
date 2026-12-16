"""Tune BM25's two settings, k1 and b, using the TRAIN queries only.

Run from the project root:
    python -m paper_search.tune_bm25

What the settings do:
  k1  how quickly repeating a word stops helping (higher = repeats matter longer)
  b   how strongly long documents are penalised (0 = not at all, 1 = fully)

How this avoids fooling ourselves:
  * Only the train split is read. The test split is never touched here.
  * The best setting on the train queries is, by construction, a little
    flattered by them. So we also run a 5-fold cross-validation: pick the best
    setting using 4/5 of the train queries, score it on the other 1/5 it has
    never seen, and repeat so every query is held out once. That number is an
    honest estimate of what tuning really buys.
  * Fixed rule, decided before looking at any result: the defaults are replaced
    only if the cross-validated score beats the default's score by at least
    MIN_GAIN. Otherwise the standard defaults stay.
"""
import argparse
import sys
from pathlib import Path

from paper_search.bm25 import BM25, DEFAULT_B, DEFAULT_K1
from paper_search.data import DatasetError, load_split
from paper_search.index import InvertedIndex
from paper_search.metrics import evaluate_per_query
from paper_search.tokenizer import tokenize, tokenize_stemmed

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
GRID_K1 = (0.6, 0.9, 1.2, 1.5, 1.8, 2.1)
GRID_B = (0.3, 0.5, 0.6, 0.75, 0.9, 1.0)
FOLDS = 5
MIN_GAIN = 0.005


def per_query_ndcg(engine, queries, qrels):
    """nDCG@10 of every query: {query_id: value}."""
    run = engine.run(queries, top_k=10)
    per_query = evaluate_per_query(run, qrels, recall_ks=(10,))
    return {query_id: values["ndcg@10"] for query_id, values in per_query.items()}


def grid_search(index, queries, qrels, k1_values=GRID_K1, b_values=GRID_B, progress=None):
    """Score every (k1, b) pair: {(k1, b): {query_id: nDCG@10}}.

    progress, if given, is called as progress(done, total) after each pair.
    """
    table = {}
    total = len(k1_values) * len(b_values)
    for k1 in k1_values:
        for b in b_values:
            table[(k1, b)] = per_query_ndcg(BM25(index, k1=k1, b=b), queries, qrels)
            if progress:
                progress(len(table), total)
    return table


def mean_score(scores, query_ids):
    if not query_ids:
        raise ValueError("no queries to average over")
    return sum(scores[query_id] for query_id in query_ids) / len(query_ids)


def best_setting(table, query_ids):
    """The (k1, b) with the highest mean nDCG@10 over query_ids. Ties go to smaller k1, then smaller b."""
    return min(table, key=lambda setting: (-mean_score(table[setting], query_ids), setting))


def cross_validate(table, folds=FOLDS, default=(DEFAULT_K1, DEFAULT_B)):
    """Return (tuned_score, default_score, settings_chosen_per_fold).

    Each query is held out exactly once. The setting used to score a held-out
    query was chosen without looking at that query.
    """
    if default not in table:
        raise ValueError(f"the default setting {default} is not in the grid")
    query_ids = sorted(next(iter(table.values())))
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
    tuned = held_out_total / len(query_ids)
    return tuned, mean_score(table[default], query_ids), chosen


def decide(cv_gain, best_on_all, default=(DEFAULT_K1, DEFAULT_B)):
    """Apply the fixed rule: change the defaults only for a cross-validated gain of MIN_GAIN or more."""
    return best_on_all if cv_gain >= MIN_GAIN else default


def format_table(table, query_ids, k1_values=GRID_K1, b_values=GRID_B):
    """A grid of mean nDCG@10 (rows k1, columns b). The best cell is marked with *."""
    best = best_setting(table, query_ids)
    lines = ["          " + "".join(f"b={b:<6}" for b in b_values)]
    for k1 in k1_values:
        row = f"k1={k1:<5} "
        for b in b_values:
            mark = "*" if (k1, b) == best else " "
            row += f"{mean_score(table[(k1, b)], query_ids):.3f}{mark}  "
        lines.append(row.rstrip())
    return lines


def report(table, split_name, query_count, stem, default=(DEFAULT_K1, DEFAULT_B)):
    query_ids = sorted(next(iter(table.values())))
    best = best_setting(table, query_ids)
    default_all = mean_score(table[default], query_ids)
    best_all = mean_score(table[best], query_ids)
    tuned_cv, default_cv, chosen = cross_validate(table, default=default)
    gain = tuned_cv - default_cv
    final = decide(gain, best, default)
    lines = [
        f"Tuning BM25 on the {split_name.upper()} split ({query_count} queries), "
        f"{'Porter stemming' if stem else 'no stemming'}",
        "nDCG@10 for each setting (the best one is marked *):",
        "",
        *format_table(table, query_ids),
        "",
        f"default      k1={default[0]}, b={default[1]}: {default_all:.3f}",
        f"best on all  k1={best[0]}, b={best[1]}: {best_all:.3f}  ({best_all - default_all:+.3f} vs default, flattered by these same queries)",
        "",
        f"{FOLDS}-fold cross-validation (settings scored on queries they were not chosen on):",
        f"  tuned {tuned_cv:.3f} vs default {default_cv:.3f}  ->  honest gain {gain:+.3f}",
        "  settings picked in each fold: " + ", ".join(f"({k1}, {b})" for k1, b in chosen),
        "",
        f"rule: change the defaults only if the honest gain is at least {MIN_GAIN}",
    ]
    if final == default:
        lines.append(f"RESULT: keep the defaults (k1={default[0]}, b={default[1]}).")
    else:
        lines.append(f"RESULT: use k1={final[0]}, b={final[1]}.")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tune BM25 k1 and b on the SciFact train split.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--no-stem", action="store_true", help="tune without the Porter stemmer")
    args = parser.parse_args(argv)
    try:
        split = load_split(args.dir, "train")
        tokenizer = tokenize if args.no_stem else tokenize_stemmed
        index = InvertedIndex.build(split.corpus, tokenizer=tokenizer)
        print(f"Scoring {len(GRID_K1) * len(GRID_B)} settings on {len(split.queries)} queries. "
              "This takes a minute or two...", flush=True)
        table = grid_search(
            index, split.queries, split.qrels,
            progress=lambda done, total: print(f"  {done} of {total} settings scored", flush=True),
        )
        print()
        lines = report(table, split.name, len(split.queries), not args.no_stem)
    except (DatasetError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
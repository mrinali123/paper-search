"""Step 24: does our C++ HNSW index lose search quality inside the real SciFact pipeline?

Run from the project root (after download_model, embed_corpus and build_native):
    python -m paper_search.evaluate_hnsw_search            1) TRAIN split: choose ef, write results/scifact_hnsw_train.json
    python -m paper_search.evaluate_hnsw_search --final    2) TEST split: ONE report with the ef chosen in 1)

What it compares (dense search and hybrid search, each with exact search and with HNSW):
    exact search    the dense engine of step 10: the query is compared with every document
    HNSW search     the same document vectors in our C++ index; only a few hundred comparisons per query
Everything else is identical: same embeddings, same BM25 run, same fusion (RRF k=20, BM25 weight 1,
dense weight 2, from results.py). So any difference in nDCG@10 is caused by the approximation alone.

The one choice, ef (how wide the index searches), is made on TRAIN with a rule that is fixed here, before any
result is seen:
    ef = the smallest value in EF_GRID whose mean recall@100 against exact search is at least 0.99
Recall@100 is the right measure because the hybrid takes the top 100 of every engine. Recall is "tie-aware":
a returned document counts if it is at least as close to the query as the exact 100th document, so two
documents at the same distance never make the index look wrong. If no value in the grid reaches 0.99 the
program says so and stops: the rule is not loosened after seeing the numbers.

The test split is locked behind --final, and --final cannot choose anything: it reads ef from the train file and
refuses if that file is missing or does not match the settings fixed in this file. m=16, ef_construction=200
and seed=0 are the project defaults and are not tuned.

Honest framing: SciFact has only 5,183 documents, so exact search already takes a few milliseconds and HNSW
cannot show a big speed-up here. This step shows that approximate search costs (almost) no search quality in
the real pipeline. The speed story is the SIFT 1M benchmark (steps 21-23). Time numbers below are for one
machine and one run.

Known limitation (also in hnsw.hpp): many exactly equal vectors can make later copies unreachable. If SciFact has
duplicate texts, the recall figures show it.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from paper_search.bm25 import BM25
from paper_search.data import DatasetError, load_split
from paper_search.dense import QUERY_CHUNK, DenseSearcher, top_documents
from paper_search.dense_hnsw import HnswDenseSearcher
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR, embed_corpus
from paper_search.embedder import Embedder, ModelNotFoundError
from paper_search.evaluate_ann import TIE_TOLERANCE, exact_reference, kth_distances, query_recall
from paper_search.evaluate_bm25 import RESULT_DEPTH
from paper_search.hybrid import fuse_runs
from paper_search.index import InvertedIndex
from paper_search.metrics import evaluate
from paper_search.native import NativeLibraryError
from paper_search.results import (
    HYBRID_BM25_WEIGHT,
    HYBRID_DENSE_WEIGHT,
    HYBRID_K,
    format_p,
    ndcg_by_query,
    verdict,
)
from paper_search.significance import DEFAULT_RESAMPLES, DEFAULT_SEED, bootstrap_ci, compare, holm
from paper_search.tokenizer import tokenize_stemmed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = PROJECT_ROOT / "data" / "scifact"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
TRAIN_FILE = "scifact_hnsw_train.json"
TRAIN_TABLE_FILE = "scifact_hnsw_train.md"
TEST_FILE = "scifact_hnsw_test.md"

# Fixed settings: the index defaults of the project, never tuned. Only ef is chosen (on train).
M = 16
EF_CONSTRUCTION = 200
SEED = 0
EF_GRID = (100, 150, 200, 300, 500, 1000)
TARGET_RECALL = 0.99
DEPTH = RESULT_DEPTH          # results kept per query (the hybrid uses the top 100 of each engine)
RESAMPLES = DEFAULT_RESAMPLES
RULE = "smallest ef in the grid whose mean tie-aware recall@100 against exact search is at least 0.99"


class ChoiceError(ValueError):
    """The train file is missing or does not describe the settings fixed in this program."""


def embed_query_vectors(embedder, queries):
    """(query_ids, vectors) with the same chunking DenseSearcher.run uses, so the numbers are identical."""
    query_ids = list(queries)
    if not query_ids:
        raise ValueError("there are no queries")
    texts = [queries[query_id] for query_id in query_ids]
    chunks = [embedder.embed_queries(texts[start : start + QUERY_CHUNK]) for start in range(0, len(texts), QUERY_CHUNK)]
    return query_ids, np.concatenate(chunks)


def time_exact(matrix, doc_ids, vectors, depth=DEPTH, clock=time.perf_counter):
    """Milliseconds per query of exact search, one query at a time (what search() does)."""
    started = clock()
    for vector in vectors:
        top_documents(matrix @ vector, doc_ids, depth)
    return 1000.0 * (clock() - started) / len(vectors)


def run_hnsw(searcher, vectors, query_ids, ef, depth=DEPTH, clock=time.perf_counter):
    """Search every query one at a time. Returns (run, distance computations per query, milliseconds per query)."""
    before = searcher.distance_count
    started = clock()
    answers = [searcher.search_vectors(vectors[i : i + 1], depth, ef)[0] for i in range(len(vectors))]
    elapsed = clock() - started
    run = {query_id: [doc_id for doc_id, _ in answer] for query_id, answer in zip(query_ids, answers)}
    return run, (searcher.distance_count - before) / len(vectors), 1000.0 * elapsed / len(vectors)


def chunked_reference(vectors, matrix, doc_ids, query_ids, k=DEPTH):
    """evaluate_ann.exact_reference, computed in the same chunks of queries as DenseSearcher.run.

    One big matrix product and several smaller ones can differ in the last digits of a float32 number (the
    computer adds the numbers in a different order), which can swap two documents whose scores are almost equal.
    Using the same chunks as the dense engine avoids that."""
    parts = [exact_reference(vectors[start : start + QUERY_CHUNK], matrix, doc_ids,
                             query_ids[start : start + QUERY_CHUNK], k)
             for start in range(0, len(query_ids), QUERY_CHUNK)]
    run = {}
    for part in parts:
        run.update(part[2])
    return np.vstack([part[0] for part in parts]), np.concatenate([part[1] for part in parts]), run


def runs_disagreement(run_a, run_b, query_ids, distances, row_of, tolerance=TIE_TOLERANCE):
    """None if the two runs are the same ranking up to ties, else a sentence saying how they differ.

    "Up to ties" means: same number of results for every query, and at every place the two documents are
    equally far from the query (within the tolerance), so only documents that are tied may be swapped."""
    bad = []
    for i, query_id in enumerate(query_ids):
        a, b = run_a.get(query_id), run_b.get(query_id)
        if a is None or b is None or len(a) != len(b):
            bad.append(query_id)
        elif any(abs(distances[i][row_of[x]] - distances[i][row_of[y]]) > tolerance for x, y in zip(a, b)):
            bad.append(query_id)
    if not bad:
        return None
    return f"{len(bad)} of {len(query_ids)} queries differ, the first is {bad[0]!r}"


def mean_recalls(run, query_ids, distances, kth10, kth100, row_of):
    """(mean recall@10, mean recall@100) of a run against exact search, tie-aware (see evaluate_ann.query_recall)."""
    r10, r100 = [], []
    for i, query_id in enumerate(query_ids):
        rows = [row_of[doc_id] for doc_id in run[query_id]]
        r10.append(query_recall(rows, distances[i], kth10[i], 10))
        r100.append(query_recall(rows, distances[i], kth100[i], 100))
    return float(np.mean(r10)), float(np.mean(r100))


def choose_ef(rows, target=TARGET_RECALL):
    """The fixed rule: the first row (rows are in grid order, smallest ef first) with recall@100 >= target, else None."""
    for row in rows:
        if row["recall100"] >= target:
            return row["ef"]
    return None


def fuse(bm25_run, dense_run):
    return fuse_runs([bm25_run, dense_run], [HYBRID_BM25_WEIGHT, HYBRID_DENSE_WEIGHT], HYBRID_K, DEPTH)


def measure(split, embedder, cache_dir, ef_values, library=None, clock=time.perf_counter, log=lambda *_: None):
    """Run exact and HNSW search on a split for every ef. Returns everything the reports need."""
    matrix = embed_corpus(split.corpus, embedder, cache_dir, log=lambda *_: None)
    doc_ids = list(split.corpus)
    query_ids, vectors = embed_query_vectors(embedder, split.queries)
    row_of = {doc_id: row for row, doc_id in enumerate(doc_ids)}
    distances, kth100, reference_run = chunked_reference(vectors, matrix, doc_ids, query_ids, k=DEPTH)
    kth10 = kth_distances(distances, 10)

    # The exact side of every comparison is the dense engine's own answer (the same code as results.py). The
    # reference above is only used to measure recall, so check that the two agree (up to ties) before going on.
    exact_dense = DenseSearcher(embedder, doc_ids, matrix).run(split.queries, top_k=DEPTH)
    problem = runs_disagreement(exact_dense, reference_run, query_ids, distances, row_of)
    if problem:
        raise ValueError(f"internal check failed: the exact reference differs from DenseSearcher.run ({problem})")
    bm25_run = BM25(InvertedIndex.build(split.corpus, tokenizer=tokenize_stemmed)).run(split.queries, top_k=DEPTH)

    result = {
        "split": split.name, "query_ids": query_ids, "queries": len(query_ids), "documents": len(doc_ids),
        "bm25_run": bm25_run,
        "exact": {"dense_run": exact_dense, "hybrid_run": fuse(bm25_run, exact_dense), "distances": float(len(doc_ids)),
                  "ms": time_exact(matrix, doc_ids, vectors, clock=clock)},
        "rows": [],
    }
    log(f"building the index over {len(doc_ids)} documents...")
    started = clock()
    searcher = HnswDenseSearcher(embedder, doc_ids, matrix, m=M, ef_construction=EF_CONSTRUCTION, seed=SEED,
                                 library=library)
    result["build_seconds"] = clock() - started
    with searcher:
        result["build_distances"] = searcher.distance_count
        for ef in ef_values:
            run, distance_count, ms = run_hnsw(searcher, vectors, query_ids, ef, clock=clock)
            r10, r100 = mean_recalls(run, query_ids, distances, kth10, kth100, row_of)
            result["rows"].append({"ef": ef, "recall10": r10, "recall100": r100, "distances": distance_count,
                                   "ms": ms, "dense_run": run, "hybrid_run": fuse(bm25_run, run)})
    return result


def machine_line():
    return f"{platform.platform()}, {platform.processor() or platform.machine()}, Python {platform.python_version()}"


def settings_line():
    return f"m={M}, ef_construction={EF_CONSTRUCTION}, seed={SEED}, cosine distance, top {DEPTH} per engine"


def train_lines(split, measured, chosen):
    """The printed (and saved) train report."""
    qrels = split.qrels
    exact = measured["exact"]
    lines = [
        f"HNSW search inside SciFact: {split.name} split, {measured['queries']} queries, {measured['documents']} documents",
        settings_line(),
        f"index build: {measured['build_seconds']:.1f} s, {measured['build_distances']:,} distance computations",
        "",
        "| search | ef | recall@10 | recall@100 | distances/query | % of exact | ms/query | nDCG@10 dense | nDCG@10 hybrid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| exact | - | 1.000 | 1.000 | {exact['distances']:.0f} | 100.0% | {exact['ms']:.2f} | "
        f"{evaluate(exact['dense_run'], qrels)['ndcg@10']:.4f} | {evaluate(exact['hybrid_run'], qrels)['ndcg@10']:.4f} |",
    ]
    for row in measured["rows"]:
        lines.append(
            f"| HNSW | {row['ef']} | {row['recall10']:.3f} | {row['recall100']:.3f} | {row['distances']:.0f} | "
            f"{100.0 * row['distances'] / exact['distances']:.1f}% | {row['ms']:.2f} | "
            f"{evaluate(row['dense_run'], qrels)['ndcg@10']:.4f} | {evaluate(row['hybrid_run'], qrels)['ndcg@10']:.4f} |"
        )
    lines += ["", f"rule (fixed before looking at results): {RULE}"]
    if chosen is None:
        lines.append(f"RESULT: no ef in {list(EF_GRID)} reaches recall@100 {TARGET_RECALL}. Nothing is chosen and --final will refuse. "
                     "Do not loosen the rule after seeing this; report it as it is.")
    else:
        lines.append(f"RESULT: ef = {chosen}")
    lines += ["", f"measured on: {machine_line()}",
              "timing: one query at a time, one thread, through the Python wrapper; one run, so expect some noise"]
    return lines


def train_record(measured, chosen):
    """What is saved in the train file (small, no dataset content)."""
    return {
        "split": "train", "rule": RULE, "target_recall": TARGET_RECALL, "grid": list(EF_GRID),
        "m": M, "ef_construction": EF_CONSTRUCTION, "seed": SEED, "depth": DEPTH,
        "queries": measured["queries"], "documents": measured["documents"], "chosen_ef": chosen,
        "rows": [{"ef": r["ef"], "recall10": r["recall10"], "recall100": r["recall100"],
                  "distances": r["distances"], "ms": r["ms"]} for r in measured["rows"]],
    }


def load_choice(path):
    """The ef chosen on train, read from its file. Refuses anything that does not match this program's fixed settings."""
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ChoiceError(f"{path} does not exist: run `python -m paper_search.evaluate_hnsw_search` (train) first") from None
    except (OSError, ValueError) as e:
        raise ChoiceError(f"cannot read {path}: {e}") from None
    if not isinstance(record, dict):
        raise ChoiceError(f"{path} is not a train result file")
    expected = {"split": "train", "m": M, "ef_construction": EF_CONSTRUCTION, "seed": SEED, "depth": DEPTH,
                "target_recall": TARGET_RECALL, "grid": list(EF_GRID)}
    for key, value in expected.items():
        if record.get(key) != value:
            raise ChoiceError(f"{path} does not match this program ({key} is {record.get(key)!r}, expected {value!r}): "
                              "run the train step again")
    ef = record.get("chosen_ef")
    if ef is None:
        raise ChoiceError(f"{path} says no ef reached recall@100 {TARGET_RECALL} on train, so there is nothing to test")
    if isinstance(ef, bool) or not isinstance(ef, int) or ef not in EF_GRID:
        raise ChoiceError(f"{path} has chosen_ef {ef!r}, which is not a value from the grid {list(EF_GRID)}")
    return ef


def final_lines(split, measured, ef, resamples=RESAMPLES, seed=DEFAULT_SEED):
    """The test report as markdown lines. measured must hold exactly one HNSW row (the chosen ef)."""
    (row,) = measured["rows"]
    if row["ef"] != ef:
        raise ValueError(f"the measured ef {row['ef']} is not the chosen ef {ef}")
    qrels, exact, count = split.qrels, measured["exact"], measured["queries"]
    systems = [
        ("dense, exact", exact["dense_run"]),
        (f"dense, HNSW (ef={ef})", row["dense_run"]),
        ("hybrid, exact", exact["hybrid_run"]),
        (f"hybrid, HNSW (ef={ef})", row["hybrid_run"]),
    ]
    per_query = {name: ndcg_by_query(run, qrels) for name, run in systems}
    lines = [
        f"# HNSW search in SciFact ({split.name} split, {count} queries, {measured['documents']} documents)",
        "",
        f"ef = {ef} was chosen on the train split by a rule fixed beforehand ({RULE}). The test split chose nothing.",
        f"Reproduce with `python -m paper_search.evaluate_hnsw_search` and then `python -m paper_search.evaluate_hnsw_search --final`.",
        "",
        "## Retrieval quality",
        "",
        "| system | nDCG@10 | 95% interval | recall@10 | recall@100 | MRR@10 |",
        "|---|---|---|---|---|---|",
    ]
    for name, run in systems:
        scores = evaluate(run, qrels)
        low, high = bootstrap_ci(list(per_query[name].values()), resamples, seed)
        lines.append(f"| {name} | {scores['ndcg@10']:.3f} | {low:.3f} to {high:.3f} | {scores['recall@10']:.3f} | "
                     f"{scores['recall@100']:.3f} | {scores['mrr@10']:.3f} |")
    lines += [
        "",
        "The exact rows are the dense and hybrid rows of `results/scifact_test.md` (same code path); the HNSW rows differ only by the approximation.",
        "",
        "## Does the approximation change quality? (nDCG@10, same queries, difference = HNSW minus exact)",
        "",
        "| comparison | difference | 95% interval | better / worse / equal queries | p (Holm) | verdict |",
        "|---|---|---|---|---|---|",
    ]
    pairs = [("dense", systems[0][0], systems[1][0]), ("hybrid", systems[2][0], systems[3][0])]
    results = [compare(per_query[a], per_query[b], resamples, seed) for _, a, b in pairs]
    adjusted = holm([r.p_value for r in results])
    for (label, _, _), result, p_adjusted in zip(pairs, results, adjusted):
        lines.append(f"| {label}: HNSW vs exact | {result.difference:+.4f} | {result.ci_low:+.4f} to {result.ci_high:+.4f} | "
                     f"{result.better} / {result.worse} / {result.equal} | {format_p(p_adjusted)} | {verdict(result, p_adjusted)} |")
    lines += [
        "",
        f"Paired bootstrap and sign-flip test with {resamples:,} resamples (seed {seed}), Holm correction for 2 comparisons. "
        "\"not clear\" means a difference of this size cannot be told from chance on these queries; it does not prove the two are identical.",
        "",
        "## How close is HNSW to exact search?",
        "",
    ]
    queries = measured["query_ids"]
    list_differs = sum(1 for q in queries if row["dense_run"][q][:10] != exact["dense_run"][q][:10])
    set_differs = sum(1 for q in queries if set(row["dense_run"][q][:10]) != set(exact["dense_run"][q][:10]))
    lines += [
        f"- Mean recall@10 against exact search: {row['recall10']:.4f}; recall@100: {row['recall100']:.4f} (tie-aware).",
        f"- Queries whose dense top-10 list is not identical to exact: {list_differs} of {count}; "
        f"whose top-10 set differs: {set_differs} of {count}.",
        "",
        "## Cost (this machine, one run)",
        "",
        "| search | distance computations per query | share of exact | ms per query |",
        "|---|---:|---:|---:|",
        f"| exact | {exact['distances']:.0f} | 100.0% | {exact['ms']:.2f} |",
        f"| HNSW (ef={ef}) | {row['distances']:.0f} | {100.0 * row['distances'] / exact['distances']:.1f}% | {row['ms']:.2f} |",
        "",
        f"Index build: {measured['build_seconds']:.1f} s. Settings: {settings_line()}.",
        f"Measured on: {machine_line()}. Timing is one query at a time, one thread, through the Python wrapper, dense search only "
        "(the query embedding is not included in either row).",
        "SciFact has only a few thousand documents, so exact search is already fast and no large speed-up is expected here; "
        "the speed results on one million vectors are in `results/ann_sift_1m.md`.",
        "",
        "## Data credit",
        "",
        "SciFact: Wadden et al., \"Fact or Fiction: Verifying Scientific Claims\", EMNLP 2020, in BEIR format "
        "(Thakur et al., 2021). Licensed CC BY-NC 2.0, non-commercial use only; the data is not included in this repository.",
    ]
    return lines


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv=None, library=None):
    parser = argparse.ArgumentParser(description="HNSW search inside SciFact: choose ef on train, report once on test.",
                                     allow_abbrev=False)
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where the document embeddings are kept")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="where the result files are written")
    parser.add_argument("--final", action="store_true",
                        help="run the TEST split once with the ef chosen on train (cannot choose anything)")
    args = parser.parse_args(argv)
    results_dir = Path(args.results_dir)

    def log(message):
        print(message, file=sys.stderr, flush=True)

    try:
        embedder = Embedder.from_directory(args.model_dir, query_prefix="")
        if args.final:
            ef = load_choice(results_dir / TRAIN_FILE)
            split = load_split(args.dir, "test")
            measured = measure(split, embedder, args.cache_dir, [ef], library=library, log=log)
            text = "\n".join(final_lines(split, measured, ef, resamples=RESAMPLES)) + "\n"
            write_text(results_dir / TEST_FILE, text)
            print(text)
            print(f"written to {results_dir / TEST_FILE}")
            return 0
        split = load_split(args.dir, "train")
        measured = measure(split, embedder, args.cache_dir, EF_GRID, library=library, log=log)
        chosen = choose_ef(measured["rows"])
        text = "\n".join(train_lines(split, measured, chosen)) + "\n"
        write_text(results_dir / TRAIN_FILE, json.dumps(train_record(measured, chosen), indent=2) + "\n")
        write_text(results_dir / TRAIN_TABLE_FILE, text)
        print(text)
        print(f"written to {results_dir / TRAIN_FILE} and {results_dir / TRAIN_TABLE_FILE}")
        return 0 if chosen is not None else 1
    except (DatasetError, ModelNotFoundError, NativeLibraryError, ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
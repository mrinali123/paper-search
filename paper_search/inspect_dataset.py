"""Print a summary of the SciFact test split so you can check the data by eye.

Run from the project root:
    python -m paper_search.inspect_dataset
"""
import argparse
import statistics
import sys
from pathlib import Path

from paper_search.data import DatasetError, load_split

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"

# Documented sizes of SciFact in BEIR: 5,183 documents and 300 test queries.
EXPECTED_DOCS = 5183
EXPECTED_TEST_QUERIES = 300


def summarize(split):
    """Return a list of text lines describing the split."""
    corpus, queries, qrels = split.corpus, split.queries, split.qrels
    lengths = [len(doc.full_text.split()) for doc in corpus.values()]
    relevant_per_query = [len(judged) for judged in qrels.values()]
    judgments = sum(relevant_per_query)
    no_title = sum(1 for doc in corpus.values() if not doc.title)

    first_query_id = next(iter(queries))
    first_doc_id = next(iter(qrels[first_query_id]))

    return [
        f"split:                 {split.name}",
        f"documents:             {len(corpus)}",
        f"queries (judged):      {len(queries)}",
        f"judgments:             {judgments}",
        f"relevant per query:    min {min(relevant_per_query)}, "
        f"mean {statistics.mean(relevant_per_query):.2f}, max {max(relevant_per_query)}",
        f"words per document:    min {min(lengths)}, "
        f"median {int(statistics.median(lengths))}, max {max(lengths)}",
        f"documents w/o title:   {no_title}",
        "",
        f"example query {first_query_id}: {queries[first_query_id]}",
        f"  relevant document {first_doc_id}: {corpus[first_doc_id].title}",
    ]


def check_sizes(split, expected_docs, expected_queries):
    """Return a list of problems (empty if the sizes match the documented ones)."""
    problems = []
    if len(split.corpus) != expected_docs:
        problems.append(f"expected {expected_docs} documents, found {len(split.corpus)}")
    if len(split.queries) != expected_queries:
        problems.append(f"expected {expected_queries} test queries, found {len(split.queries)}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarize the SciFact test split.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    args = parser.parse_args(argv)

    try:
        split = load_split(args.dir, "test")
    except DatasetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print("\n".join(summarize(split)))
    problems = check_sizes(split, EXPECTED_DOCS, EXPECTED_TEST_QUERIES)
    print()
    if problems:
        for problem in problems:
            print(f"CHECK FAILED: {problem}")
        return 1
    print(f"OK: {EXPECTED_DOCS} documents and {EXPECTED_TEST_QUERIES} test queries, as documented.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
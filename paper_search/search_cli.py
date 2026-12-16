"""Type a question, get the best matching papers (BM25 keyword search).

Run from the project root:
    python -m paper_search.search_cli "vitamin D and bone health"
    python -m paper_search.search_cli --top 10 "0-dimensional biomaterials show inductive properties"
"""
import argparse
import sys
from pathlib import Path

from paper_search.bm25 import BM25
from paper_search.data import DatasetError, load_split
from paper_search.index import InvertedIndex
from paper_search.tokenizer import tokenize

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
TITLE_WIDTH = 90


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search the SciFact papers with BM25.")
    parser.add_argument("query", nargs="+", help="your question or keywords")
    parser.add_argument("--top", type=int, default=5, help="how many results to show")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    args = parser.parse_args(argv)
    query = " ".join(args.query)

    if args.top < 1:
        print("ERROR: --top must be at least 1", file=sys.stderr)
        return 1
    if not tokenize(query):
        print("ERROR: the query has no searchable words (only common words or symbols).", file=sys.stderr)
        return 1
    try:
        split = load_split(args.dir, "test")
    except DatasetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    engine = BM25(InvertedIndex.build(split.corpus))
    results = engine.search(query, args.top)
    if not results:
        print("No paper contains any of the words in the query.")
        return 0
    print(f"Top {len(results)} for: {query}\n")
    for rank, (doc_id, score) in enumerate(results, start=1):
        title = split.corpus[doc_id].title or "(no title)"
        if len(title) > TITLE_WIDTH:
            title = title[: TITLE_WIDTH - 3] + "..."
        print(f"{rank:>2}. {score:6.2f}  [{doc_id}] {title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
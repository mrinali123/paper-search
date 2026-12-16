"""Build the index over the real SciFact corpus and show what is inside.

Run from the project root:
    python -m paper_search.inspect_index
    python -m paper_search.inspect_index --term cholesterol
"""
import argparse
import sys
import time
from pathlib import Path

from paper_search.data import DatasetError, load_split
from paper_search.index import InvertedIndex
from paper_search.tokenizer import tokenize

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"


def summarize(index, top=10):
    """Return a list of text lines describing the index."""
    frequencies = sorted(
        ((index.doc_freq(term), term) for term in index.terms()), key=lambda pair: (-pair[0], pair[1])
    )
    postings_total = sum(df for df, _ in frequencies)
    appear_once = sum(1 for df, _ in frequencies if df == 1)
    return [
        f"documents:                 {index.num_docs}",
        f"vocabulary (distinct):     {index.vocabulary_size}",
        f"average document length:   {index.avg_doc_length:.1f} tokens",
        f"postings entries (total):  {postings_total}",
        f"terms in only 1 document:  {appear_once}",
        f"most widespread terms:     {', '.join(f'{term} ({df})' for df, term in frequencies[:top])}",
    ]


def describe_term(index, term, show=5):
    """Return lines describing one term's postings."""
    entries = index.postings(term)
    lines = [f"term '{term}': in {len(entries)} documents"]
    for doc_id, frequency in entries[:show]:
        lines.append(f"  doc {doc_id}: appears {frequency} time(s), document length {index.doc_length(doc_id)}")
    if len(entries) > show:
        lines.append(f"  ... and {len(entries) - show} more")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build and inspect the inverted index.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--term", help="also show the postings of this word")
    args = parser.parse_args(argv)
    try:
        split = load_split(args.dir, "test")
    except DatasetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    started = time.perf_counter()
    index = InvertedIndex.build(split.corpus)
    elapsed = time.perf_counter() - started
    print("\n".join(summarize(index)))
    print(f"build time (this computer): {elapsed:.2f} s")
    if args.term:
        tokens = tokenize(args.term)
        if len(tokens) != 1:
            print(f"ERROR: --term must be one word after tokenizing, got {tokens}", file=sys.stderr)
            return 1
        print()
        print("\n".join(describe_term(index, tokens[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
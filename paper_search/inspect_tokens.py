"""Show what the tokenizer does to the real SciFact corpus, so you can check it by eye.

Run from the project root:
    python -m paper_search.inspect_tokens
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

from paper_search.data import DatasetError, load_split
from paper_search.tokenizer import tokenize

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"


def summarize(split, top=15):
    """Return a list of text lines describing the tokenized corpus."""
    counts = Counter()
    lengths = []
    for doc in split.corpus.values():
        tokens = tokenize(doc.full_text)
        counts.update(tokens)
        lengths.append(len(tokens))
    first_query_id = next(iter(split.queries))
    first_query = split.queries[first_query_id]
    return [
        f"documents:               {len(lengths)}",
        f"total tokens:            {sum(lengths)}",
        f"distinct tokens:         {len(counts)}",
        f"tokens per document:     min {min(lengths)}, mean {sum(lengths) / len(lengths):.1f}, max {max(lengths)}",
        f"tokens seen only once:   {sum(1 for n in counts.values() if n == 1)}",
        f"most common tokens:      {', '.join(f'{t} ({n})' for t, n in counts.most_common(top))}",
        "",
        f"example query:           {first_query}",
        f"  as tokens:             {tokenize(first_query)}",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Show tokenizer statistics for SciFact.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    args = parser.parse_args(argv)
    try:
        split = load_split(args.dir, "test")
    except DatasetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("\n".join(summarize(split)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
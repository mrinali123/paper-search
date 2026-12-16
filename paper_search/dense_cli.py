"""Type a question, get the best matching papers (dense / meaning-based search).

Run from the project root (after download_model and embed_corpus):
    python -m paper_search.dense_cli "vitamin D and bone health"
    python -m paper_search.dense_cli --top 10 "0-dimensional biomaterials show inductive properties"
    python -m paper_search.dense_cli --instruction "aspirin inhibits PGE2"

--instruction puts the bge "Represent this sentence for searching relevant passages:"
text in front of the query. Which setting is better is decided on the TRAIN
queries in step 11, not by looking at a few examples here.
"""
import argparse
import sys
from pathlib import Path

from paper_search.data import DatasetError, load_split
from paper_search.dense import DenseSearcher
from paper_search.download_model import MODEL_DIR
from paper_search.embedder import QUERY_INSTRUCTION, Embedder, ModelNotFoundError

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
TITLE_WIDTH = 90


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search the SciFact papers by meaning.")
    parser.add_argument("query", nargs="+", help="your question or keywords")
    parser.add_argument("--top", type=int, default=5, help="how many results to show")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--instruction", action="store_true", help="add the bge query instruction")
    args = parser.parse_args(argv)
    query = " ".join(args.query)

    if args.top < 1:
        print("ERROR: --top must be at least 1", file=sys.stderr)
        return 1
    try:
        split = load_split(args.dir, "test")
        embedder = Embedder.from_directory(args.model_dir, query_prefix=QUERY_INSTRUCTION if args.instruction else "")
    except (DatasetError, ModelNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    engine = DenseSearcher.from_corpus(split.corpus, embedder)
    results = engine.search(query, args.top)
    print(f"Top {len(results)} for: {query}\n")
    for rank, (doc_id, score) in enumerate(results, start=1):
        title = split.corpus[doc_id].title or "(no title)"
        if len(title) > TITLE_WIDTH:
            title = title[: TITLE_WIDTH - 3] + "..."
        print(f"{rank:>2}. {score:6.3f}  [{doc_id}] {title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
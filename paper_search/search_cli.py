"""Type a question, get the best matching papers.

Run from the project root (the first run of hybrid or dense needs the model and the cached
embeddings: python -m paper_search.download_model, then python -m paper_search.embed_corpus):
    python -m paper_search.search_cli "vitamin D and bone health"
    python -m paper_search.search_cli --top 10 "0-dimensional biomaterials show inductive properties"
    python -m paper_search.search_cli --engine bm25 "aspirin PGE2"

--engine picks the search method:
  hybrid  (default) BM25 and dense search fused with RRF. The best setup on SciFact (see results/).
  dense   meaning-based search with the bge-small embedding model.
  bm25    keyword search with stemming. Needs no model, so it works right after the data download.

The settings used here are the ones chosen on the train split in earlier steps; they are the
same constants results.py reports on, so this tool searches exactly what was measured.
"""
import argparse
import sys
from pathlib import Path

from paper_search.bm25 import BM25
from paper_search.data import DatasetError, load_split
from paper_search.dense import DenseSearcher
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR
from paper_search.embedder import Embedder, ModelNotFoundError
from paper_search.hybrid import HybridSearcher
from paper_search.index import InvertedIndex
from paper_search.results import HYBRID_BM25_WEIGHT, HYBRID_DENSE_WEIGHT, HYBRID_K
from paper_search.tokenizer import tokenize_stemmed

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "scifact"
TITLE_WIDTH = 90
ENGINES = ("hybrid", "dense", "bm25")
DEFAULT_ENGINE = "hybrid"


def build_engine(name, corpus, model_dir, cache_dir):
    """Build the chosen search engine over a corpus. Raises ModelNotFoundError if a model is needed and missing."""
    bm25 = None
    if name in ("bm25", "hybrid"):
        bm25 = BM25(InvertedIndex.build(corpus, tokenizer=tokenize_stemmed))
    if name == "bm25":
        return bm25
    embedder = Embedder.from_directory(model_dir, query_prefix="")
    dense = DenseSearcher.from_corpus(corpus, embedder, cache_dir)
    if name == "dense":
        return dense
    return HybridSearcher(bm25, dense, k=HYBRID_K, bm25_weight=HYBRID_BM25_WEIGHT, dense_weight=HYBRID_DENSE_WEIGHT)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search the SciFact papers.")
    parser.add_argument("query", nargs="+", help="your question or keywords")
    parser.add_argument("--top", type=int, default=5, help="how many results to show")
    parser.add_argument("--engine", choices=ENGINES, default=DEFAULT_ENGINE, help="search method (default: hybrid)")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--model-dir", default=str(MODEL_DIR), help="folder with the model files")
    parser.add_argument("--cache-dir", default=str(CACHE_DIR), help="where the document embeddings are kept")
    args = parser.parse_args(argv)
    query = " ".join(args.query)

    if args.top < 1:
        print("ERROR: --top must be at least 1", file=sys.stderr)
        return 1
    if not query.strip():
        print("ERROR: the query is empty.", file=sys.stderr)
        return 1
    if args.engine == "bm25" and not tokenize_stemmed(query):
        print("ERROR: the query has no searchable words (only common words or symbols).", file=sys.stderr)
        return 1
    try:
        split = load_split(args.dir, "test")
        engine = build_engine(args.engine, split.corpus, args.model_dir, args.cache_dir)
    except (DatasetError, ModelNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    results = engine.search(query, args.top)
    if not results:
        print("No paper contains any of the words in the query.")
        return 0
    print(f"Top {len(results)} ({args.engine}) for: {query}\n")
    for rank, (doc_id, score) in enumerate(results, start=1):
        title = split.corpus[doc_id].title or "(no title)"
        if len(title) > TITLE_WIDTH:
            title = title[: TITLE_WIDTH - 3] + "..."
        print(f"{rank:>2}. {score:7.3f}  [{doc_id}] {title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
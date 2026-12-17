"""Dense search with the C++ HNSW index instead of a full scan: same engine as dense.DenseSearcher, approximate.

    searcher = HnswDenseSearcher(embedder, doc_ids, matrix, ef=200)
    searcher.search("vitamin D and bone health", top_k=10)      # [(doc_id, cosine similarity), ...]
    searcher.run({"q1": "text", ...}, top_k=100)                 # {"q1": [doc_id, ...]}, best first
    searcher.close()                                             # or: with HnswDenseSearcher(...) as searcher:

What changes compared with DenseSearcher: instead of the dot product with EVERY document vector, the index
walks a graph of nearby documents and only compares the query with a few hundred of them. That is much less
work on a big collection, but it can miss a true neighbour (recall below 1), so the choice of `ef` (how many
candidates the search keeps while walking) is a quality/speed trade-off. Step 24 chooses it on the train split.
The index never searches narrower than the number of results asked for (it uses max(ef, top_k)), so asking for
the top 100 with ef=10 behaves like ef=100.

What stays the same: the class IS a DenseSearcher (same checks on the document vectors: float32, finite, length 1),
has the same `search` and `run` methods, and returns the same kind of result, so HybridSearcher can use it
unchanged. Results are ordered best first with ties broken by document id, like everywhere in this project.
(Equal distances inside the returned list are ordered by id; which of several tied documents at the very edge
of the list gets in is up to the index, because it is approximate.)

The index lives in C++ memory: call close() (or use `with`) when done. A forgotten close is cleaned up when the
object is garbage collected.
"""
import numpy as np

from paper_search.dense import QUERY_CHUNK, DenseSearcher, _check_top_k
from paper_search.hnsw_native import NativeHnsw

DEFAULT_M = 16
DEFAULT_EF_CONSTRUCTION = 200
DEFAULT_EF = 200


def check_ef(ef):
    """ef as a plain int; it must be a whole number of at least 1 (a bool or a float is refused)."""
    if not isinstance(ef, (int, np.integer)) or isinstance(ef, (bool, np.bool_)) or ef < 1:
        raise ValueError(f"ef must be a whole number of at least 1, got {ef!r}")
    return int(ef)


class HnswDenseSearcher(DenseSearcher):
    def __init__(self, embedder, doc_ids, matrix, m=DEFAULT_M, ef_construction=DEFAULT_EF_CONSTRUCTION,
                 ef=DEFAULT_EF, seed=0, library=None):
        super().__init__(embedder, doc_ids, matrix)       # all the checks on the documents and their vectors
        self.ef = check_ef(ef)
        self.index = NativeHnsw(self.matrix.shape[1], m=m, ef_construction=ef_construction, metric="cosine",
                                seed=seed, library=library)
        try:
            for row in self.matrix:                      # node number = row number = position in doc_ids
                self.index.add(row)
        except BaseException:
            self.index.close()
            raise

    @classmethod
    def from_corpus(cls, corpus, embedder, cache_dir=None, progress=None, log=lambda *_: None, **settings):
        """Embed a corpus (or load its cached embeddings) and build the index. settings: m, ef_construction, ef, seed."""
        from paper_search.embed_corpus import CACHE_DIR, embed_corpus

        matrix = embed_corpus(corpus, embedder, cache_dir or CACHE_DIR, progress=progress, log=log)
        return cls(embedder, list(corpus), matrix, **settings)

    def search_vectors(self, vectors, top_k=10, ef=None):
        """Search with ready-made query vectors (one row each, length 1). Returns one list of (doc_id, similarity) per row."""
        _check_top_k(top_k)
        ef = self.ef if ef is None else check_ef(ef)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2-dimensional (one query per row), got {vectors.ndim} dimensions")
        answers = []
        for vector in vectors:
            hits = self.index.search(vector, k=top_k, ef=ef)             # (row number, cosine distance), nearest first
            hits.sort(key=lambda hit: (hit[1], self.doc_ids[hit[0]]))    # equal distances: by document id
            answers.append([(self.doc_ids[node], 1.0 - distance) for node, distance in hits])
        return answers

    def search(self, query, top_k=10):
        """Return up to top_k (doc_id, score) pairs, best first. The score is the cosine similarity."""
        _check_top_k(top_k)
        if not isinstance(query, str):
            raise TypeError(f"the query must be a string, got {type(query).__name__}")
        return self.search_vectors(self.embedder.embed_queries([query]), top_k)[0]

    def run(self, queries, top_k=100):
        """Search every query. {query_id: text} -> {query_id: [doc_id, ...]} (best first)."""
        _check_top_k(top_k)
        query_ids = list(queries)
        texts = [queries[query_id] for query_id in query_ids]
        results = {}
        for start in range(0, len(query_ids), QUERY_CHUNK):
            chunk_ids = query_ids[start : start + QUERY_CHUNK]
            vectors = self.embedder.embed_queries(texts[start : start + QUERY_CHUNK])
            for query_id, answer in zip(chunk_ids, self.search_vectors(vectors, top_k)):
                results[query_id] = [doc_id for doc_id, _ in answer]
        return results

    @property
    def distance_count(self):
        """How many distance computations the index has done so far (an exact scan does one per document per query)."""
        return self.index.distance_count

    def close(self):
        self.index.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
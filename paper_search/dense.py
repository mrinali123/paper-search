"""Dense search: find the documents whose embedding is closest to the query's.

    query text --embedder--> vector  --dot product with every document vector--> scores

All vectors have length 1, so the dot product of two vectors IS their cosine
similarity: 1 means "same direction" (same meaning), 0 unrelated. We compute the
score for EVERY document and keep the best ones. That is called brute force or
exact search: it can never miss the true best match. For 5,183 documents it takes
a few milliseconds. (Phase 4 builds HNSW, a faster approximate method for much
bigger collections, and compares it against exactly this.)

Ties (equal scores) are broken by document id, the same rule BM25 uses, so every
search is fully reproducible. The tie handling is exact: when many documents
share the score of the last place, the ones with the smallest ids are kept.

The class has the same two methods as BM25 (search and run), so the evaluation
code can treat both engines alike.
"""
import numpy as np

NORM_TOLERANCE = 1e-3
QUERY_CHUNK = 256


def _check_top_k(top_k):
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError(f"top_k must be a whole number of at least 1, got {top_k!r}")


def top_documents(scores, doc_ids, top_k):
    """The best top_k (doc_id, score) pairs of a score array: highest score first, ties by doc id."""
    count = len(scores)
    if top_k >= count:
        candidates = np.arange(count)
    else:
        # The score of last place. Everything at or above it is a candidate, so ties
        # at the boundary are decided by doc id below, not by chance.
        threshold = np.partition(scores, count - top_k)[count - top_k]
        candidates = np.nonzero(scores >= threshold)[0]
    ranked = sorted(candidates.tolist(), key=lambda i: (-float(scores[i]), doc_ids[i]))
    return [(doc_ids[i], float(scores[i])) for i in ranked[:top_k]]


class DenseSearcher:
    def __init__(self, embedder, doc_ids, matrix):
        doc_ids = list(doc_ids)
        if not doc_ids:
            raise ValueError("there are no documents to search")
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("document ids must be unique")
        matrix = np.asarray(matrix)
        if matrix.ndim != 2 or matrix.shape[0] != len(doc_ids):
            raise ValueError(f"matrix shape {matrix.shape} does not match {len(doc_ids)} documents")
        if matrix.dtype != np.float32:
            raise ValueError(f"matrix must be float32, got {matrix.dtype}")
        if matrix.shape[1] != embedder.dimension:
            raise ValueError(f"matrix has {matrix.shape[1]} numbers per document, the embedder makes {embedder.dimension}")
        if not np.isfinite(matrix).all():
            raise ValueError("matrix contains numbers that are not finite")
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=NORM_TOLERANCE):
            raise ValueError("every document vector must have length 1")
        self.embedder = embedder
        self.doc_ids = doc_ids
        self.matrix = matrix

    @classmethod
    def from_corpus(cls, corpus, embedder, cache_dir=None, progress=None, log=lambda *_: None):
        """Embed a corpus (or load its cached embeddings) and build a searcher over it."""
        from paper_search.embed_corpus import CACHE_DIR, embed_corpus

        matrix = embed_corpus(corpus, embedder, cache_dir or CACHE_DIR, progress=progress, log=log)
        return cls(embedder, list(corpus), matrix)

    def _scores(self, query_vectors):
        return query_vectors @ self.matrix.T

    def search(self, query, top_k=10):
        """Return up to top_k (doc_id, score) pairs, best first. The score is the cosine similarity."""
        _check_top_k(top_k)
        if not isinstance(query, str):
            raise TypeError(f"the query must be a string, got {type(query).__name__}")
        vector = self.embedder.embed_queries([query])
        return top_documents(self._scores(vector)[0], self.doc_ids, top_k)

    def run(self, queries, top_k=100):
        """Search every query. {query_id: text} -> {query_id: [doc_id, ...]} (best first)."""
        _check_top_k(top_k)
        query_ids = list(queries)
        texts = [queries[query_id] for query_id in query_ids]
        results = {}
        for start in range(0, len(query_ids), QUERY_CHUNK):
            chunk_ids = query_ids[start : start + QUERY_CHUNK]
            vectors = self.embedder.embed_queries(texts[start : start + QUERY_CHUNK])
            scores = self._scores(vectors)
            for row, query_id in enumerate(chunk_ids):
                results[query_id] = [doc_id for doc_id, _ in top_documents(scores[row], self.doc_ids, top_k)]
        return results
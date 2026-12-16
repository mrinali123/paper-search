"""Hybrid search: combine BM25 (keywords) and dense search (meaning) with RRF.

Why combine? Step 11 showed they find different things: on the train queries
there were 28 where only BM25 finds a relevant paper in the top 10 and 63 where
only dense does. A good combination can get both.

The two engines give scores on different scales (BM25 scores are like 12.3,
cosine similarities like 0.78), so adding scores directly is meaningless.
Reciprocal Rank Fusion (RRF, Cormack, Clarke and Buettcher, SIGIR 2009) avoids
that by using only the RANKS:

    score(doc) = sum over engines of  weight / (k + rank of doc in that engine)

rank 1 is the best. A document that an engine did not return in its top `depth`
adds nothing from that engine. A document ranked high by BOTH engines wins; a
document ranked very high by only one still does well. k (60 in the paper)
controls how much the very top ranks matter: a small k makes rank 1 count much
more than rank 5, a large k flattens the difference.

Ties are broken by document id, like everywhere else in this project.

The fusion itself (rrf_fuse / fuse_runs) works on plain ranked lists, so Step 13
can run the two engines ONCE and then try many k and weight settings quickly.
"""
DEFAULT_K = 60
DEFAULT_DEPTH = 100


def _check_top_k(top_k):
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError(f"top_k must be a whole number of at least 1, got {top_k!r}")


def _check_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


def check_settings(count, weights, k):
    """Validate and return (weights, k). weights=None means equal weights."""
    _check_number(k, "k")
    if k <= 0:
        raise ValueError(f"k must be above 0, got {k}")
    if weights is None:
        weights = [1.0] * count
    weights = list(weights)
    if len(weights) != count:
        raise ValueError(f"there are {count} rankings but {len(weights)} weights")
    for weight in weights:
        _check_number(weight, "a weight")
        if weight < 0:
            raise ValueError(f"weights cannot be negative, got {weight}")
    if not any(weight > 0 for weight in weights):
        raise ValueError("at least one weight must be above 0")
    return weights, k


def rrf_fuse(rankings, weights=None, k=DEFAULT_K, top_k=DEFAULT_DEPTH):
    """Fuse ranked lists of doc ids. Returns up to top_k (doc_id, score) pairs, best first."""
    _check_top_k(top_k)
    rankings = [list(ranking) for ranking in rankings]
    weights, k = check_settings(len(rankings), weights, k)
    scores = {}
    for ranking, weight in zip(rankings, weights):
        if len(set(ranking)) != len(ranking):
            raise ValueError("a ranking lists the same document twice")
        for position, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + position)
    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[:top_k]


def fuse_runs(runs, weights=None, k=DEFAULT_K, top_k=DEFAULT_DEPTH):
    """Fuse whole runs. runs: list of {query_id: [doc_id, ...]}. Returns {query_id: [doc_id, ...]}."""
    runs = list(runs)
    if not runs:
        raise ValueError("there is nothing to fuse")
    query_ids = list(runs[0])
    for other in runs[1:]:
        if set(other) != set(query_ids):
            raise ValueError("the runs do not cover the same queries")
    check_settings(len(runs), weights, k)
    return {
        query_id: [doc_id for doc_id, _ in rrf_fuse([run[query_id] for run in runs], weights, k, top_k)]
        for query_id in query_ids
    }


class HybridSearcher:
    """BM25 + dense search fused with RRF. Same search / run methods as the other engines."""

    def __init__(self, bm25, dense, k=DEFAULT_K, bm25_weight=1.0, dense_weight=1.0, depth=DEFAULT_DEPTH):
        _check_top_k(depth)
        check_settings(2, [bm25_weight, dense_weight], k)
        self.bm25 = bm25
        self.dense = dense
        self.k = k
        self.weights = [bm25_weight, dense_weight]
        self.depth = depth

    def search(self, query, top_k=10):
        """Return up to top_k (doc_id, score) pairs, best first. The score is the RRF score."""
        _check_top_k(top_k)
        from_bm25 = [doc_id for doc_id, _ in self.bm25.search(query, self.depth)]
        from_dense = [doc_id for doc_id, _ in self.dense.search(query, self.depth)]
        return rrf_fuse([from_bm25, from_dense], self.weights, self.k, top_k)

    def run(self, queries, top_k=100):
        """Search every query. {query_id: text} -> {query_id: [doc_id, ...]} (best first)."""
        _check_top_k(top_k)
        runs = [self.bm25.run(queries, top_k=self.depth), self.dense.run(queries, top_k=self.depth)]
        return fuse_runs(runs, self.weights, self.k, top_k)
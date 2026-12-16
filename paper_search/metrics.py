"""Ranking-quality metrics, written from scratch: nDCG@k, recall@k, MRR@k.

Vocabulary used below:
  ranked    list of document ids, best first (what a search engine returned)
  judgments {doc_id: grade} for ONE query; grade > 0 means relevant
  run       {query_id: ranked} for all queries
  qrels     {query_id: judgments}, exactly what data.load_split() gives

Conventions (the same as the standard trec_eval tool that BEIR uses):
  * A document that has no judgment counts as NOT relevant. The benchmark only
    judged some documents, so a good result that nobody judged is counted as a
    miss. This is a known limit of the benchmark, not a bug here.
  * nDCG uses the linear gain: a document with grade g at rank r (1 = best)
    adds g / log2(r + 1).
  * Mistakes in the input (duplicate ids, a query with no relevant document, a
    run that does not match the queries) raise an error. They are never
    silently treated as zero, because that would give wrong, flattering-or-
    unflattering numbers without anybody noticing.
"""
import math

DEFAULT_K = 10
DEFAULT_RECALL_KS = (10, 100)


def _check_k(k):
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be a whole number of at least 1, got {k!r}")


def _check_ranked(ranked):
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked list contains the same document more than once")


def _relevant_ids(judgments):
    relevant = {doc_id for doc_id, grade in judgments.items() if grade > 0}
    if not relevant:
        raise ValueError("this query has no relevant document, so the metric is undefined")
    return relevant


def _dcg(grades):
    """grades[0] is rank 1."""
    return sum(grade / math.log2(position + 2) for position, grade in enumerate(grades))


def ndcg_at_k(ranked, judgments, k=DEFAULT_K):
    """Normalised discounted cumulative gain at k, between 0 and 1.

    1.0 means the top k is exactly the best possible ordering of the judged
    documents. Relevant documents ranked higher count for more.
    """
    _check_k(k)
    _check_ranked(ranked)
    _relevant_ids(judgments)
    gained = _dcg([judgments.get(doc_id, 0) for doc_id in ranked[:k]])
    best_possible = sorted((g for g in judgments.values() if g > 0), reverse=True)[:k]
    return gained / _dcg(best_possible)


def recall_at_k(ranked, judgments, k):
    """Share of the relevant documents that appear in the top k."""
    _check_k(k)
    _check_ranked(ranked)
    relevant = _relevant_ids(judgments)
    found = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return found / len(relevant)


def reciprocal_rank(ranked, judgments, k=DEFAULT_K):
    """1 / rank of the first relevant document in the top k; 0 if there is none."""
    _check_k(k)
    _check_ranked(ranked)
    relevant = _relevant_ids(judgments)
    for position, doc_id in enumerate(ranked[:k]):
        if doc_id in relevant:
            return 1.0 / (position + 1)
    return 0.0


def metric_names(recall_ks=DEFAULT_RECALL_KS):
    return [f"ndcg@{DEFAULT_K}", *(f"recall@{k}" for k in recall_ks), f"mrr@{DEFAULT_K}"]


def evaluate_per_query(run, qrels, recall_ks=DEFAULT_RECALL_KS):
    """Return {query_id: {metric_name: value}}.

    The run must contain exactly the queries that are in qrels.
    """
    missing = sorted(set(qrels) - set(run))
    extra = sorted(set(run) - set(qrels))
    if missing:
        raise ValueError(f"run has no results for {len(missing)} judged queries, e.g. {missing[:3]}")
    if extra:
        raise ValueError(f"run has {len(extra)} queries that have no judgments, e.g. {extra[:3]}")
    per_query = {}
    for query_id, judgments in qrels.items():
        ranked = run[query_id]
        values = {f"ndcg@{DEFAULT_K}": ndcg_at_k(ranked, judgments, DEFAULT_K)}
        for k in recall_ks:
            values[f"recall@{k}"] = recall_at_k(ranked, judgments, k)
        values[f"mrr@{DEFAULT_K}"] = reciprocal_rank(ranked, judgments, DEFAULT_K)
        per_query[query_id] = values
    return per_query


def evaluate(run, qrels, recall_ks=DEFAULT_RECALL_KS):
    """Average every metric over all queries: {metric_name: mean value}."""
    per_query = evaluate_per_query(run, qrels, recall_ks)
    if not per_query:
        raise ValueError("there are no queries to evaluate")
    return {
        name: sum(values[name] for values in per_query.values()) / len(per_query)
        for name in metric_names(recall_ks)
    }
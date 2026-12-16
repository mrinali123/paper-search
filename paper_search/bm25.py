"""BM25: rank documents by how well they match the words of a query.

The score of a document for a query is the sum, over the query's words, of

    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_length))

where
    tf      how many times the word appears in the document
    length  number of tokens in the document; avg_length is the corpus average
    idf     how rare the word is: ln(1 + (N - df + 0.5) / (df + 0.5)),
            N = number of documents, df = number of documents containing the word

Three ideas are packed in:
  * Rare words matter more (idf). "the" says nothing; "cholesterol" says a lot.
  * Repeating a word helps, but less and less (the tf part levels off, so the
    score can never exceed idf * (k1 + 1) however often the word repeats).
  * Long documents are penalised, because they contain more words by chance.
    b controls how strong that penalty is (0 = none, 1 = full).

This is the classic form of BM25 with the "Lucene" idf (which never goes
negative), and the usual default settings k1 = 1.2 and b = 0.75.

Note: current Lucene (and so Elasticsearch, which the BM25 baseline in BEIR
uses) leaves out the (k1 + 1) factor on top. That multiplies every score by the
same number, so the ranking is identical, and so is every nDCG and recall
value. Only the raw score numbers differ, by exactly a factor of k1 + 1.
This was checked against an independent library on 400 random queries.

Only documents that contain at least one query word get a score. Ties are
broken by document id, so the same query always gives the same order.
A word repeated in the query counts once per repeat.
"""
import heapq
import math
from collections import Counter

DEFAULT_K1 = 1.2
DEFAULT_B = 0.75


class BM25:
    def __init__(self, index, k1=DEFAULT_K1, b=DEFAULT_B):
        if k1 < 0:
            raise ValueError(f"k1 must not be negative, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be between 0 and 1, got {b}")
        self.index = index
        self.k1 = k1
        self.b = b
        # Queries are tokenized exactly like the documents were: the index knows how.
        self.tokenizer = index.tokenizer

    def idf(self, term):
        df = self.index.doc_freq(term)
        return math.log(1 + (self.index.num_docs - df + 0.5) / (df + 0.5))

    def scores(self, query):
        """Return {doc_id: score} for every document that matches at least one query word."""
        scores = {}
        average_length = self.index.avg_doc_length
        for term, repeats in Counter(self.tokenizer(query)).items():
            postings = self.index.postings(term)
            if not postings:
                continue
            weight = self.idf(term) * repeats
            for doc_id, tf in postings:
                length_part = 1 - self.b + self.b * self.index.doc_length(doc_id) / average_length
                score = weight * tf * (self.k1 + 1) / (tf + self.k1 * length_part)
                scores[doc_id] = scores.get(doc_id, 0.0) + score
        return scores

    def search(self, query, top_k=10):
        """Return up to top_k (doc_id, score) pairs, best first."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError(f"top_k must be a whole number of at least 1, got {top_k!r}")
        scored = self.scores(query)
        return heapq.nsmallest(top_k, scored.items(), key=lambda pair: (-pair[1], pair[0]))

    def run(self, queries, top_k=100):
        """Search every query. {query_id: text} -> {query_id: [doc_id, ...]} (best first)."""
        return {
            query_id: [doc_id for doc_id, _ in self.search(text, top_k)]
            for query_id, text in queries.items()
        }
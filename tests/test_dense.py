import unittest

import numpy as np

from paper_search.data import Document
from paper_search.dense import DenseSearcher, top_documents
from tests.test_embed_corpus import CountingEmbedder


class StubEmbedder:
    """Returns chosen vectors for chosen query texts, so rankings can be worked out by hand."""

    def __init__(self, vectors, dimension):
        self.vectors = {text: np.asarray(v, dtype=np.float32) for text, v in vectors.items()}
        self.dimension = dimension

    def embed_queries(self, texts):
        return np.stack([self.vectors[text] for text in texts]) if texts else np.zeros((0, self.dimension), np.float32)


def unit(*values):
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


class TopDocumentsTests(unittest.TestCase):
    def test_orders_by_score_then_doc_id(self):
        scores = np.array([0.5, 0.9, 0.9, 0.1], dtype=np.float32)
        result = top_documents(scores, ["d", "c", "b", "a"], 4)
        self.assertEqual([doc_id for doc_id, _ in result], ["b", "c", "d", "a"])

    def test_ties_at_the_boundary_keep_the_smallest_ids(self):
        ids = [f"d{i:02d}" for i in range(20)]
        scores = np.full(20, 0.5, dtype=np.float32)
        scores[7] = 0.9
        result = top_documents(scores, ids, 4)
        self.assertEqual([doc_id for doc_id, _ in result], ["d07", "d00", "d01", "d02"])

    def test_top_k_larger_than_collection_returns_everything(self):
        scores = np.array([0.2, 0.8], dtype=np.float32)
        self.assertEqual([d for d, _ in top_documents(scores, ["x", "y"], 100)], ["y", "x"])

    def test_scores_are_plain_floats(self):
        result = top_documents(np.array([0.25], dtype=np.float32), ["x"], 1)
        self.assertIs(type(result[0][1]), float)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.ids = ["north", "east", "northeast", "south"]
        self.matrix = np.stack([unit(0, 1), unit(1, 0), unit(1, 1), unit(0, -1)])
        self.embedder = StubEmbedder({"up": unit(0, 1), "right-ish": unit(2, 1), "none": unit(1, -1)}, 2)
        self.engine = DenseSearcher(self.embedder, self.ids, self.matrix)

    def test_ranking_follows_cosine_similarity(self):
        result = self.engine.search("up", 4)
        self.assertEqual([d for d, _ in result], ["north", "northeast", "east", "south"])
        self.assertAlmostEqual(result[0][1], 1.0, places=5)
        self.assertAlmostEqual(result[1][1], np.sqrt(0.5), places=5)
        self.assertAlmostEqual(result[2][1], 0.0, places=5)
        self.assertAlmostEqual(result[3][1], -1.0, places=5)

    def test_top_k_limits_results(self):
        self.assertEqual([d for d, _ in self.engine.search("right-ish", 2)], ["northeast", "east"])

    def test_run_returns_ids_only_per_query(self):
        run = self.engine.run({"q1": "up", "q2": "right-ish"}, top_k=2)
        self.assertEqual(run, {"q1": ["north", "northeast"], "q2": ["northeast", "east"]})

    def test_run_of_no_queries_is_empty(self):
        self.assertEqual(self.engine.run({}, top_k=3), {})

    def test_run_gives_the_same_answers_across_chunks(self):
        import paper_search.dense as module

        queries = {f"q{i}": text for i, text in enumerate(["up", "right-ish", "none"] * 3)}
        whole = self.engine.run(queries, top_k=3)
        original = module.QUERY_CHUNK
        module.QUERY_CHUNK = 2
        try:
            chunked = self.engine.run(queries, top_k=3)
        finally:
            module.QUERY_CHUNK = original
        self.assertEqual(whole, chunked)

    def test_bad_top_k(self):
        for bad in (0, -1, 1.5, True, "3", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.engine.search("up", bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.engine.run({"q": "up"}, bad)

    def test_query_must_be_a_string(self):
        with self.assertRaises(TypeError):
            self.engine.search(5, 3)


class BruteForceAgreementTests(unittest.TestCase):
    def test_matches_a_slow_independent_computation(self):
        rng = np.random.RandomState(1)
        docs = rng.normal(size=(200, 16)).astype(np.float32)
        docs /= np.linalg.norm(docs, axis=1, keepdims=True)
        ids = [f"doc{i:03d}" for i in rng.permutation(200)]
        texts = {f"q{i}": f"text{i}" for i in range(12)}
        queries = rng.normal(size=(12, 16)).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        embedder = StubEmbedder({f"text{i}": queries[i] for i in range(12)}, 16)
        engine = DenseSearcher(embedder, ids, docs)
        for i in range(12):
            slow = sorted(
                ((ids[j], float(np.dot(docs[j].astype(np.float64), queries[i].astype(np.float64)))) for j in range(200)),
                key=lambda pair: (-pair[1], pair[0]),
            )[:10]
            fast = engine.search(f"text{i}", 10)
            self.assertEqual([d for d, _ in fast], [d for d, _ in slow])
            np.testing.assert_allclose([s for _, s in fast], [s for _, s in slow], atol=1e-5)
        run = engine.run(texts, top_k=10)
        self.assertEqual(run["q3"], [d for d, _ in engine.search("text3", 10)])


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.embedder = StubEmbedder({}, 2)
        self.ids = ["a", "b"]
        self.good = np.stack([unit(1, 0), unit(0, 1)])

    def test_good_input_is_accepted(self):
        DenseSearcher(self.embedder, self.ids, self.good)

    def test_no_documents(self):
        with self.assertRaises(ValueError):
            DenseSearcher(self.embedder, [], np.zeros((0, 2), np.float32))

    def test_duplicate_ids(self):
        with self.assertRaises(ValueError):
            DenseSearcher(self.embedder, ["a", "a"], self.good)

    def test_row_count_must_match(self):
        with self.assertRaises(ValueError):
            DenseSearcher(self.embedder, ["a", "b", "c"], self.good)

    def test_must_be_two_dimensional(self):
        with self.assertRaises(ValueError):
            DenseSearcher(self.embedder, self.ids, self.good.reshape(-1))

    def test_must_be_float32(self):
        with self.assertRaises(ValueError):
            DenseSearcher(self.embedder, self.ids, self.good.astype(np.float64))

    def test_dimension_must_match_embedder(self):
        with self.assertRaises(ValueError):
            DenseSearcher(StubEmbedder({}, 3), self.ids, self.good)

    def test_nan_rejected(self):
        bad = self.good.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            DenseSearcher(self.embedder, self.ids, bad)

    def test_rows_must_have_length_one(self):
        with self.assertRaises(ValueError):
            DenseSearcher(self.embedder, self.ids, self.good * 2)


class WithRealEmbedderTests(unittest.TestCase):
    def test_a_document_is_its_own_best_match(self):
        import tempfile
        from pathlib import Path

        corpus = {
            "d1": Document("d1", "", "statins lower cholesterol"),
            "d2": Document("d2", "", "football match won"),
            "d3": Document("d3", "", "a b c"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            engine = DenseSearcher.from_corpus(corpus, CountingEmbedder(), Path(tmp))
        for doc_id, doc in corpus.items():
            best_id, best_score = engine.search(doc.full_text, 1)[0]
            self.assertEqual(best_id, doc_id)
            self.assertAlmostEqual(best_score, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
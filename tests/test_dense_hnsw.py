import tempfile
import unittest
from unittest import mock

import numpy as np

from paper_search import dense_hnsw
from paper_search.build_native import BuildError, build, find_compiler
from paper_search.dense import DenseSearcher
from paper_search.dense_hnsw import HnswDenseSearcher, check_ef
from paper_search.native import load
from tests.test_dense import StubEmbedder
from tests.test_embed_corpus import CountingEmbedder, make_corpus


def compiler_available():
    try:
        find_compiler()
        return True
    except BuildError:
        return False


def random_unit(count, dim, seed):
    values = np.random.RandomState(seed).normal(size=(count, dim)).astype(np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


@unittest.skipUnless(compiler_available(), "no C++ compiler on this computer")
class SearcherCase(unittest.TestCase):
    """Builds the C++ library once for the whole class."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows cannot delete a loaded DLL
        cls.addClassCleanup(cls.folder.cleanup)
        cls.lib = load(build(cls.folder.name))

    def setUp(self):
        self.dim = 16
        self.matrix = random_unit(300, self.dim, 1)
        self.ids = [f"d{i:03d}" for i in range(300)]
        queries = random_unit(7, self.dim, 2)
        self.texts = {f"q{i}": f"q{i}" for i in range(7)}
        self.embedder = StubEmbedder({f"q{i}": queries[i] for i in range(7)}, self.dim)
        self.exact = DenseSearcher(self.embedder, self.ids, self.matrix)

    def make(self, **settings):
        settings.setdefault("library", self.lib)
        searcher = HnswDenseSearcher(self.embedder, self.ids, self.matrix, **settings)
        self.addCleanup(searcher.close)
        return searcher


class CheckEfTests(unittest.TestCase):
    def test_whole_numbers_of_at_least_one_pass(self):
        self.assertEqual(check_ef(1), 1)
        self.assertEqual(check_ef(250), 250)
        self.assertIs(type(check_ef(np.int64(7))), int)

    def test_everything_else_is_refused(self):
        for bad in (0, -3, 1.5, 10.0, True, False, "5", None, np.bool_(True)):
            with self.assertRaises(ValueError, msg=repr(bad)):
                check_ef(bad)


class SameAnswersTests(SearcherCase):
    def test_wide_search_gives_the_exact_answers(self):
        searcher = self.make(ef=300)
        self.assertEqual(searcher.run(self.texts, top_k=10), self.exact.run(self.texts, top_k=10))
        self.assertEqual(searcher.run(self.texts, top_k=100), self.exact.run(self.texts, top_k=100))

    def test_search_scores_are_cosine_similarities(self):
        searcher = self.make(ef=300)
        approximate, exact = searcher.search("q0", 5), self.exact.search("q0", 5)
        self.assertEqual([d for d, _ in approximate], [d for d, _ in exact])
        np.testing.assert_allclose([s for _, s in approximate], [s for _, s in exact], atol=1e-5)
        self.assertTrue(all(type(score) is float for _, score in approximate))

    def test_best_first(self):
        scores = [s for _, s in self.make(ef=300).search("q3", 20)]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_it_is_a_dense_searcher_with_the_same_checks(self):
        self.assertIsInstance(self.make(), DenseSearcher)
        bad = self.matrix.astype(np.float64)
        with self.assertRaises(ValueError):
            HnswDenseSearcher(self.embedder, self.ids, bad, library=self.lib)
        with self.assertRaises(ValueError):
            HnswDenseSearcher(self.embedder, self.ids[:-1] + [self.ids[0]], self.matrix, library=self.lib)
        with self.assertRaises(ValueError):
            HnswDenseSearcher(self.embedder, self.ids, self.matrix * 2, library=self.lib)


class SettingsTests(SearcherCase):
    def test_settings_reach_the_index(self):
        seen = {}
        real = dense_hnsw.NativeHnsw

        def spy(dim, **settings):
            seen.update(settings, dim=dim)
            return real(dim, **settings)

        with mock.patch.object(dense_hnsw, "NativeHnsw", spy):
            self.make(m=8, ef_construction=40, seed=5)
        self.assertEqual(seen, {"dim": self.dim, "m": 8, "ef_construction": 40, "metric": "cosine", "seed": 5,
                                "library": self.lib})

    def test_defaults(self):
        searcher = self.make()
        self.assertEqual((searcher.ef, dense_hnsw.DEFAULT_M, dense_hnsw.DEFAULT_EF_CONSTRUCTION), (200, 16, 200))

    def test_bad_ef_is_refused_when_creating_and_when_searching(self):
        for bad in (0, 2.5, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.make(ef=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.make().search_vectors(self.embedder.embed_queries(["q0"]), 5, ef=bad)

    def test_k_and_ef_are_passed_on_separately_and_a_narrow_ef_still_returns_k_results(self):
        searcher = self.make(ef=10)
        calls = []
        real = searcher.index.search
        searcher.index.search = lambda vector, k=10, ef=64: calls.append((k, ef)) or real(vector, k, ef)
        wide = searcher.search("q0", 50)
        searcher.search_vectors(self.embedder.embed_queries(["q0"]), 5, ef=30)
        self.assertEqual(calls, [(50, 10), (5, 30)])
        self.assertEqual(len(wide), 50)  # the index never searches narrower than the number of results asked for
        self.assertEqual(wide, self.make(ef=50).search("q0", 50))

    def test_the_default_ef_can_be_overridden_per_call(self):
        searcher = self.make(ef=100)
        calls = []
        real = searcher.index.search
        searcher.index.search = lambda vector, k=10, ef=64: calls.append(ef) or real(vector, k, ef)
        searcher.search_vectors(self.embedder.embed_queries(["q0"]), 5)
        searcher.search_vectors(self.embedder.embed_queries(["q0"]), 5, ef=40)
        self.assertEqual(calls, [100, 40])


class OrderingTests(SearcherCase):
    def test_equal_distances_are_ordered_by_document_id_and_scores_are_one_minus_distance(self):
        searcher = self.make()
        fake = [(5, 0.25), (2, 0.25), (9, 0.125), (0, 0.5)]
        searcher.index.search = lambda vector, k=10, ef=64: list(fake)
        answer = searcher.search_vectors(self.embedder.embed_queries(["q0"]), 4)[0]
        self.assertEqual(answer, [("d009", 0.875), ("d002", 0.75), ("d005", 0.75), ("d000", 0.5)])

    def test_one_answer_list_per_query_row(self):
        answers = self.make(ef=100).search_vectors(self.embedder.embed_queries(["q0", "q1", "q2"]), 4)
        self.assertEqual([len(a) for a in answers], [4, 4, 4])
        self.assertEqual(self.make(ef=100).search_vectors(np.zeros((0, self.dim), np.float32), 4), [])

    def test_vectors_must_be_two_dimensional(self):
        for shape in ((self.dim,), (1, 1, self.dim)):
            with self.assertRaisesRegex(ValueError, "2-dimensional", msg=str(shape)):
                self.make().search_vectors(np.zeros(shape, np.float32), 4)


class InputCheckTests(SearcherCase):
    def test_top_k(self):
        searcher = self.make()
        for bad in (0, -1, 2.0, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                searcher.search("q0", bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                searcher.run(self.texts, bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                searcher.search_vectors(self.embedder.embed_queries(["q0"]), bad)

    def test_the_query_must_be_text(self):
        searcher = self.make()
        for bad in (["q0"], 5, None, b"q0"):
            with self.assertRaisesRegex(TypeError, "must be a string", msg=repr(bad)):
                searcher.search(bad, 3)


class RunTests(SearcherCase):
    def test_queries_are_embedded_in_chunks_and_every_query_answered_in_order(self):
        chunks = []
        real = self.embedder.embed_queries
        self.embedder.embed_queries = lambda texts: chunks.append(list(texts)) or real(texts)
        with mock.patch.object(dense_hnsw, "QUERY_CHUNK", 3):
            run = self.make(ef=300).run(self.texts, top_k=5)
        self.assertEqual(chunks, [["q0", "q1", "q2"], ["q3", "q4", "q5"], ["q6"]])
        self.assertEqual(list(run), list(self.texts))
        self.assertEqual(run, self.exact.run(self.texts, top_k=5))

    def test_no_queries(self):
        self.assertEqual(self.make().run({}, top_k=5), {})


class LifecycleTests(SearcherCase):
    def test_distance_count_grows_with_searching(self):
        searcher = self.make(ef=100)
        before = searcher.distance_count
        searcher.search("q0", 10)
        after_one = searcher.distance_count
        searcher.search("q1", 10)
        self.assertGreater(after_one, before)
        self.assertGreater(searcher.distance_count, after_one)

    def test_search_does_fewer_comparisons_than_a_full_scan_on_a_bigger_collection(self):
        matrix = random_unit(3000, self.dim, 3)
        ids = [f"d{i:04d}" for i in range(3000)]
        searcher = HnswDenseSearcher(self.embedder, ids, matrix, ef=50, library=self.lib)
        self.addCleanup(searcher.close)
        before = searcher.distance_count
        searcher.search("q0", 10)
        self.assertLess(searcher.distance_count - before, 3000 / 2)

    def test_with_closes_the_index(self):
        with self.make() as searcher:
            self.assertEqual(len(searcher.search("q0", 3)), 3)
        with self.assertRaisesRegex(ValueError, "closed"):
            searcher.search("q0", 3)

    def test_a_failure_while_building_closes_the_index(self):
        created = []
        real = dense_hnsw.NativeHnsw

        class Failing(real):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created.append(self)
                self.calls = 0

            def add(self, vector, forced_level=-1):
                self.calls += 1
                if self.calls == 4:
                    raise RuntimeError("boom")
                return super().add(vector, forced_level)

        with mock.patch.object(dense_hnsw, "NativeHnsw", Failing):
            with self.assertRaises(RuntimeError):
                HnswDenseSearcher(self.embedder, self.ids, self.matrix, library=self.lib)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].calls, 4)
        with self.assertRaisesRegex(ValueError, "closed"):
            created[0].search(self.matrix[0], 1)

    def test_every_document_is_inserted_in_row_order(self):
        searcher = self.make()
        self.assertEqual(searcher.index.layer_sizes()[0], len(self.ids))
        # a document's own vector finds that document first
        for row in (0, 7, 299):
            self.assertEqual(searcher.index.search(self.matrix[row], 1, 50)[0][0], row)


class FromCorpusTests(unittest.TestCase):
    @unittest.skipUnless(compiler_available(), "no C++ compiler on this computer")
    def test_builds_over_the_embedded_corpus_with_the_settings(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            lib = load(build(folder))
            corpus = make_corpus({"zeta": "statins lower cholesterol", "alpha": "football match won", "mid": "a b c"})
            embedder = CountingEmbedder()
            with HnswDenseSearcher.from_corpus(corpus, embedder, cache_dir=folder + "/cache", ef=7, m=4,
                                               ef_construction=10, seed=3, library=lib) as searcher:
                self.assertEqual(searcher.doc_ids, ["zeta", "alpha", "mid"])  # the corpus order, not sorted
                self.assertEqual(searcher.ef, 7)
                self.assertEqual(searcher.matrix.shape, (3, embedder.dimension))
                best = searcher.search("statins lower cholesterol", 1)[0][0]
                exact = DenseSearcher.from_corpus(corpus, embedder, folder + "/cache").search("statins lower cholesterol", 1)[0][0]
                self.assertEqual((best, exact), ("zeta", "zeta"))
            self.assertEqual(embedder.documents_embedded, 3)  # the second from_corpus used the cache


if __name__ == "__main__":
    unittest.main()
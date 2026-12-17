import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from paper_search import evaluate_ann as module
from paper_search.dense import top_documents
from paper_search.evaluate_ann import (
    build_index,
    exact_reference,
    kth_distances,
    main,
    parse_ef_values,
    query_recall,
    report_lines,
    smallest_ef,
    sweep,
)
from paper_search.hnsw_toy import HNSWIndex
from tests.test_hnsw_toy import unit_vectors
from tests.world_helpers import make_world


class ParseEfTests(unittest.TestCase):
    def test_sorted_and_without_repeats(self):
        self.assertEqual(parse_ef_values("20,10,10,40"), [10, 20, 40])
        self.assertEqual(parse_ef_values("5"), [5])

    def test_bad_values_are_errors(self):
        for bad in ("", "a,b", "10,,20", "0", "-5,10", "1.5"):
            with self.assertRaises(ValueError, msg=bad):
                parse_ef_values(bad)


class KthDistanceTests(unittest.TestCase):
    def test_kth_smallest_per_row(self):
        d = np.array([[0.3, 0.1, 0.2, 0.9], [0.5, 0.4, 0.45, 0.1]])
        np.testing.assert_allclose(kth_distances(d, 2), [0.2, 0.4])
        np.testing.assert_allclose(kth_distances(d, 1), [0.1, 0.1])

    def test_k_larger_than_the_number_of_documents_gives_the_largest(self):
        d = np.array([[0.3, 0.1, 0.2]])
        np.testing.assert_allclose(kth_distances(d, 10), [0.3])


class QueryRecallTests(unittest.TestCase):
    distances = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    def test_all_found_half_found_none_found(self):
        self.assertEqual(query_recall([0, 1], self.distances, 0.2, 2), 1.0)
        self.assertEqual(query_recall([0, 2], self.distances, 0.2, 2), 0.5)
        self.assertEqual(query_recall([2, 3], self.distances, 0.2, 2), 0.0)

    def test_order_of_the_found_rows_does_not_matter(self):
        self.assertEqual(query_recall([1, 0], self.distances, 0.2, 2), 1.0)

    def test_a_tie_at_the_boundary_counts_either_way(self):
        tied = np.array([0.1, 0.2, 0.2, 0.4])
        self.assertEqual(query_recall([0, 1], tied, 0.2, 2), 1.0)
        self.assertEqual(query_recall([0, 2], tied, 0.2, 2), 1.0)

    def test_float_rounding_does_not_cost_recall(self):
        near = np.array([0.1, 0.2 + 1e-7])
        self.assertEqual(query_recall([0, 1], near, 0.2, 2), 1.0)
        far = np.array([0.1, 0.2 + 1e-3])
        self.assertEqual(query_recall([0, 1], far, 0.2, 2), 0.5)

    def test_only_the_first_k_found_rows_count(self):
        self.assertEqual(query_recall([3, 0, 1], self.distances, 0.2, 2), 0.5)

    def test_fewer_found_than_k(self):
        self.assertEqual(query_recall([0], self.distances, 0.2, 2), 0.5)
        self.assertEqual(query_recall([], self.distances, 0.2, 2), 0.0)

    def test_k_larger_than_the_collection_is_out_of_the_collection_size(self):
        self.assertEqual(query_recall([0, 1, 2, 3, 4], self.distances, 0.5, 10), 1.0)
        self.assertEqual(query_recall([0, 1], self.distances, 0.5, 10), 0.4)


class SweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = unit_vectors(800, 16, 30)
        cls.queries = unit_vectors(30, 16, 31)
        cls.index = build_index(cls.data, 8, 60, 1)
        cls.scores = cls.queries @ cls.data.T
        cls.distances = 1.0 - cls.scores
        cls.kth = kth_distances(cls.distances, 10)
        cls.doc_ids = [f"d{i}" for i in range(800)]
        cls.query_ids = [f"q{i}" for i in range(30)]

    def run_sweep(self, ef_values, **kwargs):
        return sweep(self.index, self.queries, self.distances, self.kth, self.doc_ids, self.query_ids, ef_values, **kwargs)

    def test_recall_and_cost_grow_with_ef(self):
        rows = self.run_sweep([10, 40, 160, 800])
        recalls = [r["recall"] for r in rows]
        costs = [r["distances"] for r in rows]
        self.assertEqual(recalls, sorted(recalls))
        self.assertEqual(costs, sorted(costs))
        self.assertLess(recalls[0], recalls[-1])
        self.assertEqual(recalls[-1], 1.0)
        self.assertLess(costs[0], 800 / 2)  # far less work than comparing with everything

    def test_distance_cost_is_counted_per_query(self):
        rows = self.run_sweep([40])
        self.index.distance_count = 0
        for vector in self.queries:
            self.index.search(vector, 10, 40)
        self.assertAlmostEqual(rows[0]["distances"], self.index.distance_count / 30)

    def test_time_is_per_query_in_milliseconds(self):
        ticks = iter([100.0, 100.6])  # start and end: 0.6 s over 30 queries = 20 ms each
        rows = self.run_sweep([40], clock=lambda: next(ticks))
        self.assertAlmostEqual(rows[0]["ms"], 20.0)

    def test_run_maps_rows_to_document_ids_in_order(self):
        row = self.run_sweep([800])[0]
        exact = [d for d, _ in top_documents(self.scores[0], self.doc_ids, 10)]
        self.assertEqual(row["run"]["q0"], exact)
        self.assertEqual(set(row["run"]), set(self.query_ids))
        self.assertTrue(all(len(ids) == 10 for ids in row["run"].values()))


class ExactReferenceTests(unittest.TestCase):
    def test_distances_kth_and_run_on_a_hand_checkable_case(self):
        # documents on the unit circle at 0, 90, 180 and 45 degrees; the query points at 0 degrees
        angles = np.radians([0, 90, 180, 45])
        matrix = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        distances, kth, run = exact_reference(query, matrix, ["w", "x", "y", "z"], ["q"], k=2)
        np.testing.assert_allclose(distances[0], [0.0, 1.0, 2.0, 1 - np.cos(np.pi / 4)], atol=1e-6)
        np.testing.assert_allclose(kth, [1 - np.cos(np.pi / 4)], atol=1e-6)
        self.assertEqual(run, {"q": ["w", "z"]})

    def test_run_has_k_results_per_query_and_ties_go_by_document_id(self):
        matrix = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        _, _, run = exact_reference(queries, matrix, ["b", "a", "c"], ["q1", "q2"], k=2)
        self.assertEqual(run, {"q1": ["a", "b"], "q2": ["c", "a"]})

    def test_default_depth_is_ten(self):
        data = unit_vectors(30, 5, 50)
        _, kth, run = exact_reference(data[:2], data, [f"d{i}" for i in range(30)], ["q0", "q1"])
        self.assertEqual({len(ids) for ids in run.values()}, {10})
        self.assertEqual(kth.shape, (2,))
        d0 = np.sort(1.0 - data[0] @ data.T)
        self.assertAlmostEqual(float(kth[0]), float(d0[9]), places=6)


class BuildTests(unittest.TestCase):
    def test_builds_the_index_with_the_given_settings(self):
        index = build_index(unit_vectors(50, 6, 40), 6, 30, 9)
        self.assertEqual((index.m, index.ef_construction, len(index)), (6, 30, 50))
        index.check_invariants()
        self.assertEqual(index.links, build_index(unit_vectors(50, 6, 40), 6, 30, 9).links)

    def test_progress_is_reported(self):
        seen = []
        with mock.patch.object(module, "PROGRESS_EVERY", 20):
            build_index(unit_vectors(50, 6, 40), 4, 8, 0, progress=lambda done, total: seen.append((done, total)))
        self.assertEqual(seen, [(20, 50), (40, 50)])


class SmallestEfTests(unittest.TestCase):
    rows = [{"ef": 10, "recall": 0.80}, {"ef": 20, "recall": 0.95}, {"ef": 40, "recall": 0.99}]

    def test_first_ef_reaching_the_target(self):
        self.assertEqual(smallest_ef(self.rows, 0.95), 20)
        self.assertEqual(smallest_ef(self.rows, 0.99), 40)
        self.assertEqual(smallest_ef(self.rows, 0.5), 10)

    def test_none_when_never_reached(self):
        self.assertIsNone(smallest_ef(self.rows, 0.999))


class ReportTests(unittest.TestCase):
    def test_report_content(self):
        rows = [
            {"ef": 10, "recall": 0.812, "distances": 300.4, "ms": 1.234},
            {"ef": 80, "recall": 0.991, "distances": 1200.0, "ms": 5.0},
        ]
        text = "\n".join(report_lines("train", 809, 5183, (16, 200, 0), 12.34, 1_234_567, [5183, 330, 20, 2],
                                      rows, 0.752, [0.741, 0.752]))
        self.assertIn("train split, 809 queries, 5183 documents", text)
        self.assertIn("m=16, ef_construction=200, seed=0", text)
        self.assertIn("[5183, 330, 20, 2]", text)
        self.assertIn("build: 12.3 s, 1,234,567 distance computations (238 per document)", text)
        self.assertRegex(text, r"\n\s+10\s+0\.812\s+300\s+5\.8%\s+1\.23\s+0\.741")
        self.assertRegex(text, r"\n\s+80\s+0\.991\s+1200\s+23\.2%\s+5\.00\s+0\.752")
        self.assertRegex(text, r"\n\s+exact\s+1\.000\s+5183\s+100\.0%\s+0\.752")
        self.assertIn("smallest ef with recall@10 >= 0.95: 80", text)
        self.assertIn("smallest ef with recall@10 >= 0.99: 80", text)

    def test_target_not_reached(self):
        rows = [{"ef": 10, "recall": 0.5, "distances": 10.0, "ms": 1.0}]
        text = "\n".join(report_lines("train", 1, 100, (4, 8, 0), 1.0, 10, [100], rows, 0.5, [0.4]))
        self.assertIn("recall@10 >= 0.95: none of the values tried", text)


class CommandTests(unittest.TestCase):
    """End to end on the tiny dataset and tiny model: plumbing, not search quality."""

    def run_cli(self, folder, extra=(), with_model=True):
        data, model = make_world(folder)
        argv = ["--dir", str(data), "--model-dir", str(model if with_model else Path(folder) / "none"),
                "--cache-dir", str(Path(folder) / "cache"), *extra]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_report_on_the_tiny_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, err = self.run_cli(folder, ["--ef", "5,20"])
        self.assertEqual(code, 0, err)
        self.assertIn("train split, 3 queries, 3 documents", out)
        self.assertRegex(out, r"\n\s+5\s+1\.000\s+")
        self.assertRegex(out, r"\n\s+exact\s+1\.000\s+3\s+100\.0%")
        self.assertIn("building the index", err)

    def test_exact_row_matches_dense_search_quality(self):
        from paper_search.dense import DenseSearcher
        from paper_search.embedder import Embedder
        from paper_search.metrics import evaluate
        from tests.world_helpers import make_split

        with tempfile.TemporaryDirectory() as folder:
            code, out, _ = self.run_cli(folder, ["--ef", "5"])
            data, model = Path(folder) / "data", Path(folder) / "model"
            embedder = Embedder.from_directory(model, query_prefix="")
            split = make_split("train")
            dense = DenseSearcher.from_corpus(split.corpus, embedder, Path(folder) / "cache")
            expected = evaluate(dense.run(split.queries, top_k=10), split.qrels)["ndcg@10"]
        self.assertEqual(code, 0)
        self.assertRegex(out, rf"\n\s+exact\s+1\.000\s+3\s+100\.0%\s+{expected:.3f}")

    def test_settings_reach_the_index_and_the_search(self):
        built, searched = {}, []
        real_init, real_search = HNSWIndex.__init__, HNSWIndex.search

        def init_spy(self, **settings):
            built.update(settings)
            real_init(self, **settings)

        def search_spy(self, query, k=10, ef=64):
            searched.append((k, ef))
            return real_search(self, query, k, ef)

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(HNSWIndex, "__init__", init_spy), mock.patch.object(HNSWIndex, "search", search_spy):
            code, _, err = self.run_cli(folder, ["--m", "6", "--ef-construction", "20", "--seed", "7", "--ef", "30,10"])
        self.assertEqual(code, 0, err)
        self.assertEqual(built, {"m": 6, "ef_construction": 20, "metric": "cosine", "seed": 7})
        self.assertEqual(sorted(set(searched)), [(10, 10), (10, 30)])

    def test_the_query_instruction_is_off(self):
        seen = {}
        real = module.Embedder.from_directory

        def spy(model_dir, **options):
            seen.update(options)
            return real(model_dir, **options)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(module.Embedder, "from_directory", spy):
            code, _, err = self.run_cli(folder, ["--ef", "5"])
        self.assertEqual(code, 0, err)
        self.assertEqual(seen, {"query_prefix": ""})

    def test_the_ndcg_column_scores_the_index_results_not_the_exact_ones(self):
        from paper_search.metrics import evaluate
        from tests.world_helpers import make_split

        wrong = {"q1": ["b"], "q2": ["b"], "q3": ["b"]}  # only q2 is right: nDCG@10 = 1/3
        fake_rows = [{"ef": 5, "recall": 0.25, "distances": 2.0, "ms": 1.0, "run": wrong}]
        expected = evaluate(wrong, make_split("train").qrels)["ndcg@10"]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(module, "sweep", lambda *a, **k: fake_rows):
            code, out, err = self.run_cli(folder, ["--ef", "5"])
        self.assertEqual(code, 0, err)
        self.assertAlmostEqual(expected, 1 / 3)
        self.assertRegex(out, r"\n\s+5\s+0\.250\s+2\s+66\.7%\s+1\.00\s+0\.333")
        self.assertNotRegex(out, r"\n\s+exact\s+1\.000\s+3\s+100\.0%\s+0\.333")

    def test_test_split_is_locked_without_final(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, err = self.run_cli(folder, ["--split", "test"])
        self.assertEqual(code, 1)
        self.assertIn("--final", err)
        self.assertEqual(out, "")

    def test_test_split_runs_with_final(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, err = self.run_cli(folder, ["--split", "test", "--final", "--ef", "5"])
        self.assertEqual(code, 0, err)
        self.assertIn("test split", out)

    def test_bad_arguments_are_clean_errors(self):
        for extra in (["--ef", "x"], ["--m", "1"], ["--ef-construction", "2"], ["--split", "nope"]):
            with tempfile.TemporaryDirectory() as folder:
                code, out, err = self.run_cli(folder, extra)
            self.assertEqual(code, 1, extra)
            self.assertIn("ERROR", err)
            self.assertEqual(out, "")

    def test_missing_model_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _, err = self.run_cli(folder, with_model=False)
        self.assertEqual(code, 1)
        self.assertIn("download_model", err)


if __name__ == "__main__":
    unittest.main()
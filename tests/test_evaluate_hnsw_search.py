import contextlib
import io
import itertools
import json
import tempfile
import zlib
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from paper_search import evaluate_hnsw_search as module
from paper_search.build_native import BuildError, build, find_compiler
from paper_search.data import Document, Split
from paper_search.dense import DenseSearcher
from paper_search.embedder import Embedder
from paper_search.evaluate_hnsw_search import (
    EF_GRID,
    ChoiceError,
    choose_ef,
    chunked_reference,
    embed_query_vectors,
    final_lines,
    fuse,
    load_choice,
    main,
    mean_recalls,
    measure,
    run_hnsw,
    runs_disagreement,
    time_exact,
    train_lines,
    train_record,
)
from paper_search.hybrid import fuse_runs
from paper_search.metrics import evaluate
from paper_search.native import NativeLibraryError, load
from tests.test_dense import StubEmbedder
from tests.world_helpers import make_split, make_world


def compiler_available():
    try:
        find_compiler()
        return True
    except BuildError:
        return False


class ChooseEfTests(unittest.TestCase):
    def test_first_value_reaching_the_target(self):
        rows = [{"ef": 100, "recall100": 0.90}, {"ef": 150, "recall100": 0.985}, {"ef": 200, "recall100": 0.995},
                {"ef": 300, "recall100": 0.999}]
        self.assertEqual(choose_ef(rows), 200)

    def test_reaching_the_target_exactly_counts(self):
        self.assertEqual(choose_ef([{"ef": 100, "recall100": 0.98}, {"ef": 150, "recall100": 0.99}]), 150)

    def test_none_when_never_reached(self):
        self.assertIsNone(choose_ef([{"ef": 100, "recall100": 0.5}, {"ef": 150, "recall100": 0.989}]))
        self.assertIsNone(choose_ef([]))

    def test_recall_at_10_is_not_what_decides(self):
        self.assertIsNone(choose_ef([{"ef": 100, "recall10": 1.0, "recall100": 0.5}]))

    def test_the_resampling_default(self):
        self.assertEqual(module.RESAMPLES, 10_000)

    def test_the_fixed_rule_values(self):
        self.assertEqual(EF_GRID, (100, 150, 200, 300, 500, 1000))
        self.assertEqual(module.TARGET_RECALL, 0.99)
        self.assertEqual((module.M, module.EF_CONSTRUCTION, module.SEED, module.DEPTH), (16, 200, 0, 100))
        self.assertEqual(list(EF_GRID), sorted(set(EF_GRID)))
        self.assertGreaterEqual(EF_GRID[0], module.DEPTH)


class MeanRecallTests(unittest.TestCase):
    def test_hand_checked_recalls(self):
        distances = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
        kth = np.array([0.4, 0.4])
        row_of = {"d0": 0, "d1": 1, "d2": 2, "d3": 3}
        run = {"qa": ["d0", "d1"], "qb": ["d0", "d1", "d2", "d3"]}
        # qa: rows 0, 1 are both within 0.4 -> 2 of the 4 documents asked for; qb: all four
        r10, r100 = mean_recalls(run, ["qa", "qb"], distances, kth, kth, row_of)
        self.assertAlmostEqual(r10, (0.5 + 1.0) / 2)
        self.assertAlmostEqual(r100, (0.5 + 1.0) / 2)

    def test_with_more_than_ten_documents_the_ten_and_the_hundred_differ(self):
        distances = np.arange(1, 13, dtype=np.float64).reshape(1, -1) / 10        # 0.1 ... 1.2
        row_of = {f"d{i}": i for i in range(12)}
        run = {"q": [f"d{i}" for i in range(10)]}                                 # exactly the ten nearest
        r10, r100 = mean_recalls(run, ["q"], distances, np.array([1.0]), np.array([1.2]), row_of)
        self.assertAlmostEqual(r10, 1.0)             # 10 of the 10 asked for
        self.assertAlmostEqual(r100, 10 / 12)        # 10 of the 12 documents there are

    def test_ten_and_one_hundred_use_their_own_cutoffs(self):
        distances = np.array([[0.1, 0.2, 0.3, 0.4]])
        row_of = {"d0": 0, "d1": 1, "d2": 2, "d3": 3}
        run = {"q": ["d2", "d3"]}
        # kth10 = 0.2 (docs 2 and 3 are too far) but kth100 = 0.4 (they are fine)
        r10, r100 = mean_recalls(run, ["q"], distances, np.array([0.2]), np.array([0.4]), row_of)
        self.assertEqual((r10, r100), (0.0, 0.5))


class EmbedQueryVectorsTests(unittest.TestCase):
    def setUp(self):
        self.vectors = {f"t{i}": np.eye(4, dtype=np.float32)[i % 4] for i in range(5)}
        self.embedder = StubEmbedder(self.vectors, 4)

    def test_chunks_are_embedded_together_and_rows_follow_query_order(self):
        sizes = []
        real = self.embedder.embed_queries
        self.embedder.embed_queries = lambda texts: sizes.append(len(texts)) or real(texts)
        queries = {f"q{i}": f"t{i}" for i in range(5)}
        with mock.patch.object(module, "QUERY_CHUNK", 2):
            ids, vectors = embed_query_vectors(self.embedder, queries)
        self.assertEqual(sizes, [2, 2, 1])
        self.assertEqual(ids, list(queries))
        np.testing.assert_array_equal(vectors, np.stack([self.vectors[f"t{i}"] for i in range(5)]))

    def test_no_queries_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no queries"):
            embed_query_vectors(self.embedder, {})


class TimingTests(unittest.TestCase):
    def test_exact_search_time_is_per_query_in_milliseconds(self):
        ticks = iter([5.0, 5.04])
        matrix = np.eye(3, dtype=np.float32)
        calls = []
        with mock.patch.object(module, "top_documents", lambda scores, ids, k: calls.append((len(scores), k))):
            ms = time_exact(matrix, ["a", "b", "c"], np.eye(3, dtype=np.float32)[:2], clock=lambda: next(ticks))
        self.assertAlmostEqual(ms, 20.0)
        self.assertEqual(calls, [(3, 100), (3, 100)])

    def test_hnsw_run_counts_and_times_per_query(self):
        class Fake:
            distance_count = 7
            calls = []

            def search_vectors(self, vectors, top_k, ef):
                self.calls.append((vectors.shape, top_k, ef))
                self.distance_count += 5
                return [[("x", 0.9), ("y", 0.5)]]

        ticks = iter([1.0, 1.02])
        fake = Fake()
        run, distances, ms = run_hnsw(fake, np.zeros((2, 3), np.float32), ["q1", "q2"], 150, clock=lambda: next(ticks))
        self.assertEqual(run, {"q1": ["x", "y"], "q2": ["x", "y"]})
        self.assertEqual(distances, 5.0)
        self.assertAlmostEqual(ms, 10.0)
        self.assertEqual(fake.calls, [((1, 3), 100, 150)] * 2)


class FuseTests(unittest.TestCase):
    def test_uses_the_fixed_hybrid_setup(self):
        bm25 = {"q": ["a", "b"]}
        dense = {"q": ["b", "a"]}
        # k=20, bm25 weight 1, dense weight 2: b = 1/22*... check by hand: a = 1/21 + 2/22, b = 1/22 + 2/21
        self.assertEqual(fuse(bm25, dense), {"q": ["b", "a"]})
        self.assertEqual(fuse(dense, bm25), {"q": ["a", "b"]})  # swapping the engines swaps the weights

    def test_matches_the_setup_in_results(self):
        from paper_search import results
        self.assertEqual((results.HYBRID_K, results.HYBRID_BM25_WEIGHT, results.HYBRID_DENSE_WEIGHT), (20, 1, 2))
        self.assertEqual((module.HYBRID_K, module.HYBRID_BM25_WEIGHT, module.HYBRID_DENSE_WEIGHT), (20, 1, 2))


class RunsDisagreementTests(unittest.TestCase):
    def setUp(self):
        self.distances = np.array([[0.1, 0.2, 0.2, 0.4]])
        self.row_of = {"a": 0, "b": 1, "c": 2, "d": 3}

    def check(self, run_a, run_b, **kw):
        return runs_disagreement({"q": run_a}, {"q": run_b}, ["q"], self.distances, self.row_of, **kw)

    def test_identical_runs_agree(self):
        self.assertIsNone(self.check(["a", "b", "c", "d"], ["a", "b", "c", "d"]))

    def test_tied_documents_may_be_swapped(self):
        self.assertIsNone(self.check(["a", "b", "c", "d"], ["a", "c", "b", "d"]))

    def test_documents_that_are_not_tied_may_not_be_swapped(self):
        message = self.check(["a", "b", "c", "d"], ["b", "a", "c", "d"])
        self.assertEqual(message, "1 of 1 queries differ, the first is 'q'")

    def test_a_closer_and_a_farther_replacement_both_count_as_different(self):
        self.assertIsNotNone(self.check(["a"], ["d"]))      # a farther document in place of a close one
        self.assertIsNotNone(self.check(["d"], ["a"]))      # and the other way round

    def test_the_tolerance_decides_what_a_tie_is(self):
        distances = np.array([[0.1, 0.2, 0.2 + 5e-6, 0.4]])
        args = ({"q": ["a", "b", "c", "d"]}, {"q": ["a", "c", "b", "d"]}, ["q"], distances, self.row_of)
        self.assertIsNone(runs_disagreement(*args))
        self.assertIsNotNone(runs_disagreement(*args, tolerance=1e-6))

    def test_different_lengths_or_a_missing_query_disagree(self):
        self.assertIsNotNone(self.check(["a", "b", "c"], ["a", "b", "c", "d"]))
        self.assertIsNotNone(runs_disagreement({"q": ["a"]}, {}, ["q"], self.distances, self.row_of))
        self.assertIsNotNone(runs_disagreement({}, {"q": ["a"]}, ["q"], self.distances, self.row_of))

    def test_counts_every_differing_query(self):
        distances = np.vstack([self.distances, self.distances, self.distances])
        a = {"q1": ["a", "b"], "q2": ["a", "b"], "q3": ["a", "b"]}
        b = {"q1": ["a", "b"], "q2": ["b", "a"], "q3": ["d", "a"]}
        self.assertEqual(runs_disagreement(a, b, ["q1", "q2", "q3"], distances, self.row_of),
                         "2 of 3 queries differ, the first is 'q2'")

    def test_the_default_tolerance_is_the_one_used_for_recall(self):
        from paper_search import evaluate_ann
        self.assertEqual(module.TIE_TOLERANCE, evaluate_ann.TIE_TOLERANCE)


class ChunkedReferenceTests(unittest.TestCase):
    def test_same_answers_as_one_call_and_chunks_of_the_dense_engine(self):
        from paper_search.evaluate_ann import exact_reference

        rng = np.random.RandomState(3)
        matrix = rng.normal(size=(30, 8)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        vectors = rng.normal(size=(7, 8)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        ids = [f"d{i:02d}" for i in range(30)]
        query_ids = [f"q{i}" for i in range(7)]
        sizes = []
        real = module.exact_reference
        with mock.patch.object(module, "QUERY_CHUNK", 3), \
                mock.patch.object(module, "exact_reference", lambda v, *a, **kw: sizes.append(len(v)) or real(v, *a, **kw)):
            distances, kth, run = chunked_reference(vectors, matrix, ids, query_ids, k=5)
        self.assertEqual(sizes, [3, 3, 1])
        whole = exact_reference(vectors, matrix, ids, query_ids, k=5)
        np.testing.assert_allclose(distances, whole[0], atol=1e-6)
        np.testing.assert_allclose(kth, whole[1], atol=1e-6)
        self.assertEqual(run, whole[2])
        self.assertEqual(list(run), query_ids)
        self.assertEqual(distances.shape, (7, 30))
        self.assertEqual(kth.shape, (7,))


def good_record(**changes):
    record = {"split": "train", "rule": module.RULE, "target_recall": 0.99, "grid": list(EF_GRID), "m": 16,
              "ef_construction": 200, "seed": 0, "depth": 100, "queries": 809, "documents": 5183,
              "chosen_ef": 200, "rows": []}
    record.update(changes)
    return record


class LoadChoiceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "train.json"

    def write(self, record):
        self.path.write_text(json.dumps(record), encoding="utf-8")

    def test_a_good_file(self):
        self.write(good_record())
        self.assertEqual(load_choice(self.path), 200)

    def test_every_grid_value_is_accepted(self):
        for ef in EF_GRID:
            self.write(good_record(chosen_ef=ef))
            self.assertEqual(load_choice(self.path), ef)

    def test_missing_file(self):
        with self.assertRaisesRegex(ChoiceError, "does not exist"):
            load_choice(self.path)

    def test_not_json(self):
        self.path.write_text("{oops", encoding="utf-8")
        with self.assertRaisesRegex(ChoiceError, "cannot read"):
            load_choice(self.path)

    def test_not_an_object(self):
        self.write([1, 2])
        with self.assertRaisesRegex(ChoiceError, "not a train result"):
            load_choice(self.path)

    def test_any_changed_fixed_setting_is_refused(self):
        changes = {"split": "test", "m": 8, "ef_construction": 100, "seed": 1, "depth": 10, "target_recall": 0.9,
                   "grid": [100, 200]}
        for key, value in changes.items():
            self.write(good_record(**{key: value}))
            with self.assertRaisesRegex(ChoiceError, key, msg=key):
                load_choice(self.path)

    def test_a_missing_fixed_setting_is_refused(self):
        record = good_record()
        del record["seed"]
        self.write(record)
        with self.assertRaisesRegex(ChoiceError, "seed"):
            load_choice(self.path)

    def test_nothing_chosen(self):
        self.write(good_record(chosen_ef=None))
        with self.assertRaisesRegex(ChoiceError, "nothing to test"):
            load_choice(self.path)

    def test_a_value_outside_the_grid_or_of_the_wrong_type(self):
        for bad in (250, 0, True, 200.0, "200", [200]):
            self.write(good_record(chosen_ef=bad))
            with self.assertRaisesRegex(ChoiceError, "chosen_ef", msg=repr(bad)):
                load_choice(self.path)


def tiny_measured(ef=100):
    exact_dense = {"q1": ["a", "b", "c"], "q2": ["b", "a", "c"], "q3": ["c", "a", "b"]}
    hnsw_dense = {"q1": ["a", "b", "c"], "q2": ["a", "b", "c"], "q3": ["c", "a", "b"]}  # q2: b is second, not first
    exact_hybrid = {"q1": ["a", "b", "c"], "q2": ["b", "a", "c"], "q3": ["a", "c", "b"]}  # q3: c is second
    hnsw_hybrid = {"q1": ["b", "a", "c"], "q2": ["b", "a", "c"], "q3": ["a", "b", "c"]}  # q1 second place, q3 third place
    return {
        "split": "test", "query_ids": ["q1", "q2", "q3"], "queries": 3, "documents": 3, "bm25_run": {},
        "exact": {"dense_run": exact_dense, "hybrid_run": exact_hybrid, "distances": 3.0, "ms": 0.5},
        "rows": [{"ef": ef, "recall10": 0.9, "recall100": 0.95, "distances": 2.0, "ms": 0.25,
                  "dense_run": hnsw_dense, "hybrid_run": hnsw_hybrid}],
        "build_seconds": 0.5, "build_distances": 12,
    }


SECOND = 1 / np.log2(3)   # nDCG@10 of a query whose only relevant document is ranked second


class FinalReportTests(unittest.TestCase):
    def setUp(self):
        self.split = make_split("test")
        self.text = "\n".join(final_lines(self.split, tiny_measured(), 100, resamples=200))

    def test_the_four_systems_and_their_ndcg(self):
        self.assertIn("| dense, exact | 1.000 |", self.text)
        self.assertIn(f"| dense, HNSW (ef=100) | {(2 + SECOND) / 3:.3f} |", self.text)
        self.assertIn(f"| hybrid, exact | {(2 + SECOND) / 3:.3f} |", self.text)
        self.assertIn(f"| hybrid, HNSW (ef=100) | {(SECOND + 1.5) / 3:.3f} |", self.text)

    def test_the_paired_comparison_is_hnsw_minus_exact(self):
        difference = ((2 + SECOND) / 3) - 1.0
        self.assertIn(f"| dense: HNSW vs exact | {difference:+.4f} |", self.text)
        self.assertIn("| 0 / 1 / 2 |", self.text)
        self.assertIn(f"| hybrid: HNSW vs exact | {((SECOND + 1.5) - (2 + SECOND)) / 3:+.4f} |", self.text)
        self.assertIn("| 0 / 2 / 1 |", self.text)
        self.assertIn("not clear", self.text)

    def test_p_values_are_corrected_for_two_comparisons_and_each_goes_with_its_row(self):
        with mock.patch.object(module, "holm", lambda p_values: [0.5, 0.25] if len(p_values) == 2 else None) as spy:
            text = "\n".join(final_lines(self.split, tiny_measured(), 100, resamples=200))
        rows = [line for line in text.splitlines() if "HNSW vs exact" in line]
        self.assertEqual(len(rows), 2)
        self.assertIn("| 0.500 |", rows[0])
        self.assertIn("| 0.250 |", rows[1])

    def test_both_raw_p_values_go_into_the_correction(self):
        seen = []
        real = module.holm
        with mock.patch.object(module, "holm", lambda p_values: seen.append(list(p_values)) or real(p_values)):
            final_lines(self.split, tiny_measured(), 100, resamples=200)
        (p_values,) = seen
        self.assertEqual(len(p_values), 2)
        dense_p = module.compare({"q1": 1, "q2": 1, "q3": 1}, {"q1": 1, "q2": SECOND, "q3": 1}, 200, module.DEFAULT_SEED).p_value
        hybrid_p = module.compare({"q1": 1, "q2": 1, "q3": SECOND}, {"q1": SECOND, "q2": 1, "q3": 0.5}, 200, module.DEFAULT_SEED).p_value
        self.assertNotEqual(dense_p, hybrid_p)
        self.assertEqual(p_values, [dense_p, hybrid_p])

    def test_closeness_and_cost(self):
        self.assertIn("recall@10 against exact search: 0.9000; recall@100: 0.9500", self.text)
        self.assertIn("top-10 list is not identical to exact: 1 of 3; whose top-10 set differs: 0 of 3", self.text)
        self.assertIn("| exact | 3 | 100.0% | 0.50 |", self.text)
        self.assertIn("| HNSW (ef=100) | 2 | 66.7% | 0.25 |", self.text)

    def test_says_who_chose_ef_and_how(self):
        self.assertIn("ef = 100 was chosen on the train split", self.text)
        self.assertIn("The test split chose nothing.", self.text)
        self.assertIn("CC BY-NC 2.0", self.text)
        self.assertIn("Measured on:", self.text)

    def test_the_measured_ef_must_be_the_chosen_ef(self):
        with self.assertRaisesRegex(ValueError, "not the chosen ef"):
            final_lines(self.split, tiny_measured(ef=150), 100, resamples=200)

    def test_exactly_one_hnsw_row_is_required(self):
        measured = tiny_measured()
        measured["rows"] = measured["rows"] * 2
        with self.assertRaisesRegex(ValueError, "too many values"):
            final_lines(self.split, measured, 100, resamples=200)

    def test_the_top_ten_comparison_looks_at_all_ten_places(self):
        ids = [f"d{i:02d}" for i in range(12)]
        corpus = {d: Document(d, "", d) for d in ids}
        split = Split("test", corpus, {"q": "x"}, {"q": {"d00": 1}})
        swapped = ids[:7] + [ids[8], ids[7]] + ids[9:]          # only places 8 and 9 differ
        replaced = ids[:9] + ["d11", "d10"] + []                 # the set changes: d09 is dropped
        measured = tiny_measured()
        measured["query_ids"], measured["queries"], measured["documents"] = ["q"], 1, 12
        measured["exact"].update(dense_run={"q": ids}, hybrid_run={"q": ids})
        measured["rows"][0].update(dense_run={"q": swapped}, hybrid_run={"q": ids})
        text = "\n".join(final_lines(split, measured, 100, resamples=200))
        self.assertIn("is not identical to exact: 1 of 1; whose top-10 set differs: 0 of 1", text)
        measured["rows"][0]["dense_run"] = {"q": replaced}
        text = "\n".join(final_lines(split, measured, 100, resamples=200))
        self.assertIn("is not identical to exact: 1 of 1; whose top-10 set differs: 1 of 1", text)
        measured["rows"][0]["dense_run"] = {"q": ids}
        text = "\n".join(final_lines(split, measured, 100, resamples=200))
        self.assertIn("is not identical to exact: 0 of 1; whose top-10 set differs: 0 of 1", text)

    def test_ascii_only(self):
        self.text.encode("ascii")


class TrainReportTests(unittest.TestCase):
    def measured(self):
        measured = tiny_measured()
        measured["rows"] = [
            {"ef": 100, "recall10": 0.90, "recall100": 0.95, "distances": 2.0, "ms": 0.25,
             "dense_run": tiny_measured()["rows"][0]["dense_run"], "hybrid_run": tiny_measured()["exact"]["hybrid_run"]},
            {"ef": 150, "recall10": 1.0, "recall100": 0.995, "distances": 3.0, "ms": 0.5,
             "dense_run": tiny_measured()["exact"]["dense_run"], "hybrid_run": tiny_measured()["exact"]["hybrid_run"]},
        ]
        return measured

    def test_table_rows(self):
        text = "\n".join(train_lines(make_split("train"), self.measured(), 150))
        hybrid = (2 + SECOND) / 3
        self.assertIn(f"| exact | - | 1.000 | 1.000 | 3 | 100.0% | 0.50 | 1.0000 | {hybrid:.4f} |", text)
        self.assertIn(f"| HNSW | 100 | 0.900 | 0.950 | 2 | 66.7% | 0.25 | {(2 + SECOND) / 3:.4f} | {hybrid:.4f} |", text)
        self.assertIn(f"| HNSW | 150 | 1.000 | 0.995 | 3 | 100.0% | 0.50 | 1.0000 | {hybrid:.4f} |", text)
        self.assertIn("RESULT: ef = 150", text)
        self.assertIn("rule (fixed before looking at results)", text)

    def test_nothing_chosen_is_stated_plainly(self):
        text = "\n".join(train_lines(make_split("train"), self.measured(), None))
        self.assertIn("RESULT: no ef", text)
        self.assertIn("Do not loosen the rule", text)
        self.assertNotIn("RESULT: ef =", text)

    def test_the_saved_record_matches_what_load_choice_accepts(self):
        record = train_record(self.measured(), 150)
        self.assertEqual(record["chosen_ef"], 150)
        self.assertEqual(record["split"], "train")
        self.assertEqual([r["ef"] for r in record["rows"]], [100, 150])
        self.assertEqual([(r["recall10"], r["recall100"], r["distances"], r["ms"]) for r in record["rows"]],
                         [(0.90, 0.95, 2.0, 0.25), (1.0, 0.995, 3.0, 0.5)])
        self.assertEqual((record["queries"], record["documents"]), (3, 3))
        self.assertNotIn("dense_run", json.dumps(record))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(load_choice(path), 150)
        self.assertIsNone(train_record(self.measured(), None)["chosen_ef"])


@unittest.skipUnless(compiler_available(), "no C++ compiler on this computer")
class WorldCase(unittest.TestCase):
    """The tiny dataset and tiny model, with the C++ library built once."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.folder.cleanup)
        cls.lib = load(build(cls.folder.name))

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data, self.model = make_world(self.root)
        self.results = self.root / "results"
        self.cache = self.root / "cache"

    def argv(self, *extra, model=None):
        return ["--dir", str(self.data), "--model-dir", str(model or self.model), "--cache-dir", str(self.cache),
                "--results-dir", str(self.results), *extra]

    def run_cli(self, *extra, model=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(module, "RESAMPLES", 200):
            code = main(self.argv(*extra, model=model), library=self.lib)
        return code, out.getvalue(), err.getvalue()


class MeasureTests(WorldCase):
    def prepare(self):
        embedder = Embedder.from_directory(self.model, query_prefix="")
        return make_split("train"), embedder

    def test_structure_and_exactness(self):
        split, embedder = self.prepare()
        measured = measure(split, embedder, self.cache, [100, 150], library=self.lib)
        self.assertEqual([row["ef"] for row in measured["rows"]], [100, 150])
        self.assertEqual((measured["queries"], measured["documents"]), (3, 3))
        dense = DenseSearcher.from_corpus(split.corpus, embedder, self.cache)
        self.assertEqual(measured["exact"]["dense_run"], dense.run(split.queries, top_k=100))
        self.assertEqual(measured["exact"]["hybrid_run"], fuse(measured["bm25_run"], measured["exact"]["dense_run"]))
        for row in measured["rows"]:
            self.assertEqual(row["hybrid_run"], fuse(measured["bm25_run"], row["dense_run"]))
            self.assertEqual(list(row["dense_run"]), list(split.queries))
            self.assertTrue(0.0 <= row["recall10"] <= 1.0 and 0.0 <= row["recall100"] <= 1.0)
            self.assertGreater(row["distances"], 0)
        self.assertEqual(measured["exact"]["distances"], 3.0)
        self.assertGreater(measured["build_distances"], 0)

    def test_bm25_run_is_the_stemmed_one(self):
        from paper_search.bm25 import BM25
        from paper_search.index import InvertedIndex
        from paper_search.tokenizer import tokenize_stemmed

        split, embedder = self.prepare()
        measured = measure(split, embedder, self.cache, [100], library=self.lib)
        expected = BM25(InvertedIndex.build(split.corpus, tokenizer=tokenize_stemmed)).run(split.queries, top_k=100)
        self.assertEqual(measured["bm25_run"], expected)

    def test_the_fixed_index_settings_are_used_and_the_index_is_closed_afterwards(self):
        split, embedder = self.prepare()
        seen = []
        real = module.HnswDenseSearcher

        def spy(*args, **kwargs):
            searcher = real(*args, **kwargs)
            seen.append((kwargs, searcher))
            return searcher

        with mock.patch.object(module, "HnswDenseSearcher", spy):
            measure(split, embedder, self.cache, [100], library=self.lib)
        (kwargs, searcher), = seen
        self.assertEqual({k: kwargs[k] for k in ("m", "ef_construction", "seed")}, {"m": 16, "ef_construction": 200, "seed": 0})
        self.assertIs(kwargs["library"], self.lib)
        with self.assertRaisesRegex(ValueError, "closed"):
            searcher.search("statins", 1)

    def test_the_search_depth_is_one_hundred(self):
        split, embedder = self.prepare()
        depths = []
        real = module.run_hnsw
        module_run = lambda searcher, vectors, ids, ef, **kw: depths.append(kw.get("depth", module.DEPTH)) or real(searcher, vectors, ids, ef, **kw)
        with mock.patch.object(module, "run_hnsw", module_run):
            measure(split, embedder, self.cache, [100], library=self.lib)
        self.assertEqual(depths, [100])

    def test_an_exact_reference_that_disagrees_with_the_dense_engine_stops_everything(self):
        split, embedder = self.prepare()

        class Wrong(DenseSearcher):
            def run(self, queries, top_k=100):
                return {query_id: [] for query_id in queries}

        with mock.patch.object(module, "DenseSearcher", Wrong):
            with self.assertRaisesRegex(ValueError, "internal check"):
                measure(split, embedder, self.cache, [100], library=self.lib)

    def test_exact_timing_covers_every_query(self):
        split, embedder = self.prepare()
        timed = []
        real = module.time_exact
        with mock.patch.object(module, "time_exact", lambda m, d, v, **kw: timed.append(len(v)) or real(m, d, v, **kw)):
            measure(split, embedder, self.cache, [100], library=self.lib)
        self.assertEqual(timed, [3])


WORDS = ["run", "runs", "running", "cell", "cells", "drug", "drugs", "dose", "doses", "gene", "genes", "protein"]


class HashEmbedder:
    """Deterministic unit vectors from the text (a hash seeds them): enough structure for 40 documents."""

    identity = "hash16"
    dimension = 16

    def _vectors(self, texts):
        rows = []
        for text in texts:
            vector = np.random.RandomState(zlib.crc32(text.encode("utf-8"))).normal(size=self.dimension)
            rows.append(vector / np.linalg.norm(vector))
        return np.array(rows, dtype=np.float32)

    def embed_documents(self, texts, progress=None):
        return self._vectors(texts)

    def embed_queries(self, texts, progress=None):
        return self._vectors(texts)


def synthetic_split(name="train", documents=40, queries=12):
    rng = np.random.RandomState(7)
    ids = [f"d{i:02d}" for i in rng.permutation(documents)]          # not in sorted order on purpose
    corpus = {d: Document(d, "", " ".join(rng.choice(WORDS, 6))) for d in ids}
    texts = {f"q{i:02d}": " ".join(rng.choice(WORDS, 2)) for i in range(queries)}
    qrels = {q: {ids[(i * 3) % documents]: 1, ids[(i * 3 + 1) % documents]: 1} for i, q in enumerate(texts)}
    return Split(name, corpus, texts, qrels)


class SyntheticMeasureTests(WorldCase):
    """40 documents and 12 queries: big enough that depth 10 and depth 100, or k=20 and k=60, really differ."""

    def setUp(self):
        super().setUp()
        self.split = synthetic_split()
        self.embedder = HashEmbedder()
        self.matrix = self.embedder.embed_documents([d.full_text for d in self.split.corpus.values()])
        self.query_ids = list(self.split.queries)
        self.vectors = self.embedder.embed_queries([self.split.queries[q] for q in self.query_ids])
        self.exact = DenseSearcher(self.embedder, list(self.split.corpus), self.matrix).run(self.split.queries, top_k=100)

    def measure(self, efs=(100,), **kw):
        return measure(self.split, self.embedder, self.cache, list(efs), library=self.lib, **kw)

    def stemmed_bm25(self):
        from paper_search.bm25 import BM25
        from paper_search.index import InvertedIndex
        from paper_search.tokenizer import tokenize_stemmed

        return BM25(InvertedIndex.build(self.split.corpus, tokenizer=tokenize_stemmed)).run(self.split.queries, top_k=100)

    def test_the_exact_side_is_the_full_dense_ranking_and_the_fixed_hybrid(self):
        measured = self.measure()
        self.assertEqual(measured["exact"]["dense_run"], self.exact)
        self.assertEqual({len(v) for v in self.exact.values()}, {40})
        expected = fuse_runs([self.stemmed_bm25(), self.exact], [1, 2], 20, 100)
        self.assertEqual(measured["exact"]["hybrid_run"], expected)
        self.assertEqual({len(v) for v in expected.values()}, {40})
        self.assertNotEqual(expected, fuse_runs([self.stemmed_bm25(), self.exact], [1, 2], 60, 100))

    def test_the_bm25_side_is_stemmed(self):
        from paper_search.bm25 import BM25
        from paper_search.index import InvertedIndex

        measured = self.measure()
        plain = BM25(InvertedIndex.build(self.split.corpus)).run(self.split.queries, top_k=100)
        self.assertNotEqual(plain, self.stemmed_bm25())    # the test data really tells the two apart
        self.assertEqual(measured["bm25_run"], self.stemmed_bm25())

    def test_a_wide_search_finds_everything_and_the_hybrid_is_built_from_the_hnsw_run(self):
        measured = self.measure()
        (row,) = measured["rows"]
        self.assertEqual((row["recall10"], row["recall100"]), (1.0, 1.0))
        self.assertEqual(row["dense_run"], self.exact)

    def test_recalls_and_the_hybrid_follow_what_the_index_returned(self):
        degraded = {q: ids[:5] + ids[10:] for q, ids in self.exact.items()}   # ranks 6-10 are missing: 35 documents
        with mock.patch.object(module, "run_hnsw", lambda *a, **kw: (degraded, 12.0, 0.5)):
            measured = self.measure()
        (row,) = measured["rows"]
        distances = 1.0 - self.vectors @ self.matrix.T
        row_of = {d: i for i, d in enumerate(self.split.corpus)}
        kth10 = np.sort(distances, axis=1)[:, 9]
        expected10 = np.mean([sum(distances[i][row_of[d]] <= kth10[i] + 1e-5 for d in degraded[q][:10]) / 10
                              for i, q in enumerate(self.query_ids)])
        self.assertAlmostEqual(expected10, 0.5)
        self.assertAlmostEqual(row["recall10"], expected10)
        self.assertAlmostEqual(row["recall100"], 35 / 40)
        self.assertEqual(row["hybrid_run"], fuse_runs([self.stemmed_bm25(), degraded], [1, 2], 20, 100))
        self.assertEqual((row["distances"], row["ms"]), (12.0, 0.5))

    def test_times_come_from_the_clock_given(self):
        clock = itertools.count().__next__
        measured = self.measure(clock=clock)
        self.assertAlmostEqual(measured["exact"]["ms"], 1000.0 / 12)    # one tick over twelve queries
        self.assertEqual(measured["build_seconds"], 1)                  # start and end of the build: one tick apart

    def test_the_reference_is_computed_in_the_chunks_of_the_dense_engine(self):
        sizes = []
        real = module.exact_reference
        with mock.patch.object(module, "QUERY_CHUNK", 5), \
                mock.patch.object(module, "exact_reference", lambda v, *a, **kw: sizes.append(len(v)) or real(v, *a, **kw)):
            measured = self.measure()
        self.assertEqual(sizes, [5, 5, 2])
        self.assertEqual(measured["exact"]["dense_run"], self.exact)

    def test_the_exact_side_is_the_dense_engines_own_answer_even_if_the_reference_orders_ties_differently(self):
        real = module.chunked_reference

        def tied_and_swapped(vectors, matrix, doc_ids, query_ids, k):
            distances, kth, run = real(vectors, matrix, doc_ids, query_ids, k)
            row_of = {d: i for i, d in enumerate(doc_ids)}
            swapped = {}
            for i, query_id in enumerate(query_ids):
                first, second, *rest = run[query_id]
                distances[i][row_of[second]] = distances[i][row_of[first]]      # make the top two a tie ...
                swapped[query_id] = [second, first, *rest]                       # ... and put them the other way round
            return distances, kth, swapped

        with mock.patch.object(module, "chunked_reference", tied_and_swapped):
            measured = self.measure()
        self.assertEqual(measured["exact"]["dense_run"], self.exact)

    def test_a_reference_that_really_disagrees_stops_everything_and_says_how(self):
        real = module.chunked_reference

        def reversed_reference(vectors, matrix, doc_ids, query_ids, k):
            distances, kth, run = real(vectors, matrix, doc_ids, query_ids, k)
            return distances, kth, {q: ids[::-1] for q, ids in run.items()}

        with mock.patch.object(module, "chunked_reference", reversed_reference):
            with self.assertRaisesRegex(ValueError, r"internal check failed.*12 of 12 queries differ"):
                self.measure()

    def test_ef_values_are_searched_in_the_order_given(self):
        measured = self.measure([200, 100])
        self.assertEqual([row["ef"] for row in measured["rows"]], [200, 100])


class CommandTests(WorldCase):
    def test_train_writes_the_choice_and_the_table(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        self.assertIn("train split, 3 queries, 3 documents", out)
        self.assertIn("RESULT: ef = 100", out)
        record = json.loads((self.results / "scifact_hnsw_train.json").read_text(encoding="utf-8"))
        self.assertEqual(record["chosen_ef"], 100)
        self.assertEqual([r["ef"] for r in record["rows"]], list(EF_GRID))
        self.assertIn("RESULT: ef = 100", (self.results / "scifact_hnsw_train.md").read_text(encoding="utf-8"))
        self.assertIn("building the index", err)
        self.assertFalse((self.results / "scifact_hnsw_test.md").exists())

    def test_train_uses_only_the_train_split(self):
        names = []
        real = module.load_split
        with mock.patch.object(module, "load_split", lambda d, name: names.append(name) or real(d, name)):
            code, _, err = self.run_cli()
        self.assertEqual((code, names), (0, ["train"]), err)

    def test_train_tries_the_whole_grid(self):
        grids = []
        real = module.measure
        with mock.patch.object(module, "measure", lambda s, e, c, efs, **kw: grids.append(list(efs)) or real(s, e, c, efs, **kw)):
            code, _, err = self.run_cli()
        self.assertEqual((code, grids), (0, [list(EF_GRID)]), err)

    def test_the_query_instruction_is_off(self):
        seen = {}
        real = module.Embedder.from_directory

        def spy(model_dir, **options):
            seen.update(options)
            return real(model_dir, **options)

        with mock.patch.object(module.Embedder, "from_directory", spy):
            code, _, err = self.run_cli()
        self.assertEqual((code, seen), (0, {"query_prefix": ""}), err)

    def test_final_reads_the_train_choice_and_writes_the_test_report(self):
        self.assertEqual(self.run_cli()[0], 0)
        code, out, err = self.run_cli("--final")
        self.assertEqual(code, 0, err)
        text = (self.results / "scifact_hnsw_test.md").read_text(encoding="utf-8")
        self.assertIn("test split, 3 queries, 3 documents", text)
        self.assertIn("ef = 100 was chosen on the train split", text)
        self.assertIn("written to", out)
        embedder = Embedder.from_directory(self.model, query_prefix="")
        split = make_split("test")
        expected = evaluate(DenseSearcher.from_corpus(split.corpus, embedder, self.cache).run(split.queries, top_k=100), split.qrels)
        self.assertIn(f"| dense, exact | {expected['ndcg@10']:.3f} |", text)

    def test_final_uses_only_the_test_split_and_only_the_chosen_ef(self):
        self.assertEqual(self.run_cli()[0], 0)
        names, grids = [], []
        real_load, real_measure = module.load_split, module.measure
        with mock.patch.object(module, "load_split", lambda d, name: names.append(name) or real_load(d, name)), \
                mock.patch.object(module, "measure", lambda s, e, c, efs, **kw: grids.append(list(efs)) or real_measure(s, e, c, efs, **kw)):
            code, _, err = self.run_cli("--final")
        self.assertEqual((code, names, grids), (0, ["test"], [[100]]), err)

    def test_final_never_chooses(self):
        self.assertEqual(self.run_cli()[0], 0)
        with mock.patch.object(module, "choose_ef", side_effect=AssertionError("must not choose on test")):
            code, _, err = self.run_cli("--final")
        self.assertEqual(code, 0, err)

    def test_final_without_a_train_file_refuses_and_writes_nothing(self):
        code, out, err = self.run_cli("--final")
        self.assertEqual(code, 1)
        self.assertIn("does not exist", err)
        self.assertEqual(out, "")
        self.assertFalse(self.results.exists() and any(self.results.iterdir()))

    def test_final_checks_the_train_file_before_touching_the_dataset(self):
        out, err = io.StringIO(), io.StringIO()
        argv = ["--dir", str(self.root / "nowhere"), "--model-dir", str(self.model), "--cache-dir", str(self.cache),
                "--results-dir", str(self.results), "--final"]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv, library=self.lib)
        self.assertEqual(code, 1)
        self.assertIn("run `python -m paper_search.evaluate_hnsw_search`", err.getvalue())

    def test_final_refuses_a_train_file_made_with_other_settings(self):
        self.assertEqual(self.run_cli()[0], 0)
        path = self.results / "scifact_hnsw_train.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["m"] = 8
        path.write_text(json.dumps(record), encoding="utf-8")
        code, out, err = self.run_cli("--final")
        self.assertEqual(code, 1)
        self.assertIn("run the train step again", err)
        self.assertFalse((self.results / "scifact_hnsw_test.md").exists())

    def test_there_is_no_way_to_choose_ef_on_the_command_line(self):
        for extra in (["--ef", "100"], ["--split", "test"], ["--m", "8"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit, msg=extra):
                main(self.argv(*extra), library=self.lib)

    def test_when_no_ef_reaches_the_target_it_says_so_and_final_refuses(self):
        real = module.measure

        def weak(split, embedder, cache, efs, **kw):
            measured = real(split, embedder, cache, efs, **kw)
            for row in measured["rows"]:
                row["recall100"] = 0.5
            return measured

        with mock.patch.object(module, "measure", weak):
            code, out, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("RESULT: no ef", out)
        record = json.loads((self.results / "scifact_hnsw_train.json").read_text(encoding="utf-8"))
        self.assertIsNone(record["chosen_ef"])
        code, out, err = self.run_cli("--final")
        self.assertEqual(code, 1)
        self.assertIn("nothing to test", err)
        self.assertFalse((self.results / "scifact_hnsw_test.md").exists())

    def test_clean_errors(self):
        code, out, err = self.run_cli(model=self.root / "none")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR", err)
        with mock.patch.object(module, "HnswDenseSearcher", side_effect=NativeLibraryError("no library")):
            code, out, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("ERROR: no library", err)
        self.assertEqual(out, "")

    def test_bad_dataset_folder_is_a_clean_error(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--dir", str(self.root / "nowhere"), "--model-dir", str(self.model), "--cache-dir", str(self.cache),
                         "--results-dir", str(self.results)], library=self.lib)
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err.getvalue())

    def test_the_default_results_folder_is_inside_the_project(self):
        self.assertEqual(module.DEFAULT_RESULTS_DIR, Path(module.__file__).resolve().parent.parent / "results")


if __name__ == "__main__":
    unittest.main()
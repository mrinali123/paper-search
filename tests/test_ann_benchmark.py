import contextlib
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from paper_search import ann_benchmark as ab
from paper_search.ann_benchmark import (exact_knn, format_table, kth_from_groundtruth, main, measure_search,
                                        parse_efs, recall_at_k, run_benchmark, summarize_timing, system_info,
                                        truth_distances)
from paper_search.build_native import BuildError, build, find_compiler
from paper_search.native import load
from paper_search.vecio import write_fvecs, write_ivecs


def compiler_available():
    try:
        find_compiler()
        return True
    except BuildError:
        return False


def naive_knn(base, queries, k):
    """Obviously correct and slow: sort every row by (distance, row number)."""
    ids, dists = [], []
    for q in queries.astype(np.float64):
        d = ((base.astype(np.float64) - q) ** 2).sum(axis=1)
        order = sorted(range(len(base)), key=lambda i: (d[i], i))[:k]
        ids.append(order)
        dists.append([d[i] for i in order])
    return np.array(ids), np.array(dists)


class ExactKnnTests(unittest.TestCase):
    def test_hand_worked_line(self):
        base = np.arange(10, dtype=np.float32).reshape(-1, 1)          # the points 0, 1, ..., 9
        ids, dists = exact_knn(base, np.array([[4.25]], dtype=np.float32), 3)   # 4.25 is exact in float32
        self.assertEqual(ids.tolist(), [[4, 5, 3]])
        self.assertEqual(dists.tolist(), [[0.0625, 0.5625, 1.5625]])           # 0.25^2, 0.75^2, 1.25^2

    def test_ties_are_ordered_by_row_number(self):
        base = np.array([[0.0], [5.0], [3.0], [5.0], [3.0], [9.0]], dtype=np.float32)
        ids, dists = exact_knn(base, np.array([[4.0]], dtype=np.float32), 4)
        # rows 1, 2, 3, 4 are all at distance 1 (squared); row 0 at 16 and row 5 at 25
        self.assertEqual(ids.tolist(), [[1, 2, 3, 4]])
        self.assertEqual(dists.tolist(), [[1.0] * 4])

    def test_agrees_with_the_obvious_slow_version(self):
        rng = np.random.default_rng(0)
        for dtype, make in ((np.float32, lambda s: rng.normal(size=s)), (np.int32, lambda s: rng.integers(0, 6, size=s))):
            base = make((90, 5)).astype(dtype)
            queries = make((11, 5)).astype(dtype)
            want_ids, want_d = naive_knn(base, queries, 7)
            # small blocks force the merging code (several base blocks, several query blocks)
            for base_block, query_block in ((90, 11), (7, 3), (1, 1), (25, 64)):
                ids, dists = exact_knn(base, queries, 7, base_block=base_block, query_block=query_block)
                label = (dtype, base_block, query_block)
                self.assertTrue(np.allclose(dists, want_d, rtol=1e-9, atol=1e-12), label)
                if dtype == np.float32:
                    self.assertTrue(np.array_equal(ids, want_ids), label)         # no ties: the very same rows
                else:
                    # whole numbers have many ties at the 7th place: any tied row is right, so check validity instead
                    for r in range(len(queries)):
                        self.assertEqual(len(set(ids[r].tolist())), 7, label)
                        direct = ((base[ids[r]].astype(np.float64) - queries[r].astype(np.float64)) ** 2).sum(axis=1)
                        self.assertTrue(np.array_equal(direct, dists[r]), label)    # each id really has the distance given
                        pairs = list(zip(dists[r].tolist(), ids[r].tolist()))
                        self.assertEqual(pairs, sorted(pairs), label)       # nearest first, equal distances by row number

    def test_the_answer_is_sorted_even_when_the_selection_step_is_not(self):
        # np.argpartition promises the k smallest, not their order; make it return them in reverse
        real = np.argpartition

        def reversed_prefix(a, kth, axis=-1):
            out = real(a, kth, axis=axis)
            out[:, :kth + 1] = out[:, :kth + 1][:, ::-1].copy()
            return out

        rng = np.random.default_rng(8)
        base = rng.normal(size=(60, 3)).astype(np.float32)
        queries = rng.normal(size=(6, 3)).astype(np.float32)
        with mock.patch.object(ab.np, "argpartition", reversed_prefix):
            ids, dists = exact_knn(base, queries, 5, base_block=20)
        want_ids, want_d = naive_knn(base, queries, 5)
        self.assertTrue(np.array_equal(ids, want_ids))
        self.assertTrue(np.allclose(dists, want_d))
        self.assertTrue((np.diff(dists, axis=1) >= 0).all())

    def test_whole_numbers_give_exact_distances(self):
        rng = np.random.default_rng(1)
        base = rng.integers(0, 256, size=(200, 128)).astype(np.float32)
        queries = rng.integers(0, 256, size=(5, 128)).astype(np.float32)
        _, dists = exact_knn(base, queries, 10)
        self.assertTrue(np.array_equal(dists, np.round(dists)))   # whole numbers, with no rounding error at all

    def test_k_equal_to_the_number_of_rows(self):
        base = np.array([[0.0], [2.0], [1.0]], dtype=np.float32)
        ids, _ = exact_knn(base, np.array([[0.0]], dtype=np.float32), 3)
        self.assertEqual(ids.tolist(), [[0, 2, 1]])

    def test_bad_arguments(self):
        base = np.zeros((4, 2), dtype=np.float32)
        queries = np.zeros((1, 2), dtype=np.float32)
        for k in (0, -1, 5, True, 1.5, None):
            with self.assertRaises(ValueError, msg=k):
                exact_knn(base, queries, k)
        for bad_base, bad_queries in ((np.zeros(4), queries), (base, np.zeros(2)), (np.zeros((0, 2)), queries),
                                      (base, np.zeros((1, 3))), (np.zeros((4, 0)), np.zeros((1, 0)))):
            with self.assertRaises(ValueError):
                exact_knn(bad_base, bad_queries, 1)
        with self.assertRaises(ValueError) as caught:
            exact_knn(base, np.zeros((1, 3)), 1)
        self.assertIn("length-2 vectors but queries have length 3", str(caught.exception))
        with self.assertRaises(ValueError):
            exact_knn(base, np.zeros((0, 2)), 1)                      # no queries at all

    def test_every_answer_is_sorted_nearest_first(self):
        rng = np.random.default_rng(7)
        base = rng.normal(size=(400, 4)).astype(np.float32)
        queries = rng.normal(size=(120, 4)).astype(np.float32)
        for base_block in (400, 33):
            ids, dists = exact_knn(base, queries, 9, base_block=base_block)
            self.assertTrue((np.diff(dists, axis=1) >= 0).all())
            self.assertTrue(np.array_equal(dists, naive_knn(base, queries, 9)[1]))


class RecallTests(unittest.TestCase):
    base = np.arange(10, dtype=np.float32).reshape(-1, 1)

    def recall(self, query, found, k, kth):
        mean, per = recall_at_k(self.base, np.array([[query]], dtype=np.float32), [found], [kth], k)
        self.assertEqual(mean, per[0])
        return mean

    def test_hand_worked_cases(self):
        # query 4.25 (exact in float32), k = 3: the true neighbours are rows 4, 5, 3 and the 3rd-nearest
        # squared distance is 1.25 * 1.25 = 1.5625
        kth = 1.5625
        self.assertEqual(self.recall(4.25, [4, 5, 3], 3, kth), 1.0)
        self.assertEqual(self.recall(4.25, [3, 4, 5], 3, kth), 1.0)                # order does not matter
        self.assertAlmostEqual(self.recall(4.25, [4, 5, 6], 3, kth), 2 / 3)        # row 6 is 1.75 away: too far
        self.assertAlmostEqual(self.recall(4.25, [4, 9, 8], 3, kth), 1 / 3)
        self.assertEqual(self.recall(4.25, [9, 8, 0], 3, kth), 0.0)
        self.assertEqual(self.recall(4.25, [], 3, kth), 0.0)
        self.assertAlmostEqual(self.recall(4.25, [4, 5], 3, kth), 2 / 3)           # fewer than k returned: the rest are missing

    def test_repeats_count_once(self):
        self.assertAlmostEqual(self.recall(4.25, [4, 4, 4], 3, 1.5625), 1 / 3)

    def test_ties_make_either_answer_correct(self):
        # query 4.0: row 4 is at distance 0, rows 3 and 5 are both at squared distance 1
        self.assertEqual(self.recall(4.0, [4, 5], 2, 1.0), 1.0)
        self.assertEqual(self.recall(4.0, [4, 3], 2, 1.0), 1.0)
        self.assertEqual(self.recall(4.0, [3, 5], 2, 1.0), 0.0 + 1.0)   # 3 and 5 are tied for 2nd; 4 is missing, but both fit the limit
        self.assertEqual(self.recall(4.0, [4, 6], 2, 1.0), 0.5)          # row 6 is at squared distance 4: too far

    def test_more_than_k_returned_cannot_exceed_one(self):
        self.assertEqual(self.recall(4.25, [4, 5, 3, 6, 2], 3, 1.5625), 1.0)
        # three rows (4, 3, 5) fit within the limit but only k = 2 count: 3/2 is capped at 1
        self.assertEqual(self.recall(4.0, [4, 3, 5], 2, 1.0), 1.0)

    def test_the_tolerance_is_tiny(self):
        # a distance a hair above the limit still counts (float rounding), one clearly above does not
        self.assertEqual(self.recall(4.25, [3], 1, 1.5625 * (1 - 1e-12)), 1.0)
        self.assertEqual(self.recall(4.25, [3], 1, 1.5625 * (1 - 1e-6)), 0.0)

    def test_per_query_and_mean(self):
        queries = np.array([[4.25], [4.25]], dtype=np.float32)
        mean, per = recall_at_k(self.base, queries, [[4, 5, 3], [9, 8, 0]], [1.5625, 1.5625], 3)
        self.assertEqual(per.tolist(), [1.0, 0.0])
        self.assertEqual(mean, 0.5)

    def test_bad_arguments(self):
        queries = np.array([[4.25]], dtype=np.float32)
        with self.assertRaises(ValueError):
            recall_at_k(self.base, queries, [[10]], [1.0], 1)       # row 10 does not exist
        with self.assertRaises(ValueError):
            recall_at_k(self.base, queries, [[-1]], [1.0], 1)
        with self.assertRaises(ValueError):
            recall_at_k(self.base, queries, [[1], [2]], [1.0], 1)   # two answers for one query
        with self.assertRaises(ValueError):
            recall_at_k(self.base, queries, [[1]], [1.0, 2.0], 1)
        with self.assertRaises(ValueError):
            recall_at_k(self.base, queries, [[1]], [1.0], 0)
        with self.assertRaises(ValueError):
            recall_at_k(self.base, np.zeros((0, 1), dtype=np.float32), [], [], 1)     # no queries: no mean to take
        with self.assertRaises(ValueError):
            recall_at_k(np.zeros((0, 1), dtype=np.float32), queries, [[0]], [1.0], 1)


class GroundTruthTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.base = rng.integers(0, 50, size=(120, 6)).astype(np.float32)
        self.queries = rng.integers(0, 50, size=(60, 6)).astype(np.float32)
        self.ids, self.dists = exact_knn(self.base, self.queries, 10)

    def test_kth_from_the_file(self):
        got = kth_from_groundtruth(self.base, self.queries, self.ids.astype(np.int32), 4)
        self.assertTrue(np.array_equal(got, self.dists[:, 3]))
        got = kth_from_groundtruth(self.base, self.queries, self.ids.astype(np.int32), 10)
        self.assertTrue(np.array_equal(got, self.dists[:, 9]))

    def test_problems_with_the_file(self):
        gt = self.ids.astype(np.int32)
        with self.assertRaises(ValueError) as caught:
            kth_from_groundtruth(self.base, self.queries, gt[:5], 3)             # wrong number of queries
        self.assertIn("5 rows for 60 queries", str(caught.exception))
        edge = gt.copy()
        edge[7, 4] = len(self.base)                                              # one past the last row
        with self.assertRaises(ValueError):
            kth_from_groundtruth(self.base, self.queries, edge, 5)
        edge[7, 4] = len(self.base) - 1                                          # the last row is fine
        kth_from_groundtruth(self.base, self.queries, edge, 5)
        with self.assertRaises(ValueError):
            kth_from_groundtruth(self.base, self.queries, gt[:, :5], 6)          # lists too few neighbours
        kth_from_groundtruth(self.base, self.queries, gt[:, :5], 5)              # exactly enough is fine
        with self.assertRaises(ValueError):
            kth_from_groundtruth(self.base[:50], self.queries, gt, 10)           # names rows a smaller base lacks
        bad = gt.copy()
        bad[3, 4] = -1
        with self.assertRaises(ValueError):
            kth_from_groundtruth(self.base, self.queries, bad, 5)

    def test_truth_distances(self):
        gt = self.ids.astype(np.int32)
        self.assertTrue(np.array_equal(truth_distances(self.base, self.queries, 10, gt), self.dists[:, 9]))
        self.assertTrue(np.array_equal(truth_distances(self.base, self.queries, 10), self.dists[:, 9]))   # computed
        self.assertTrue(np.array_equal(truth_distances(self.base, self.queries, 3, gt), self.dists[:, 2]))

    def test_a_ground_truth_that_does_not_belong_is_caught(self):
        shuffled = self.ids.astype(np.int32)[::-1].copy()       # real answers, but for other queries
        with self.assertRaises(ValueError) as caught:
            truth_distances(self.base, self.queries, 10, shuffled)
        self.assertIn("does not belong", str(caught.exception))
        # an error hidden after the checked queries is outside what is verified (documented: 50 are checked)
        broken_late = self.ids.astype(np.int32).copy()
        broken_late[55:] = broken_late[55:][::-1]
        truth_distances(self.base, self.queries, 10, broken_late, verify=50)
        with self.assertRaises(ValueError):
            truth_distances(self.base, self.queries, 10, broken_late, verify=60)


class FakeIndex:
    """Stands in for NativeHnsw: records calls, returns fixed answers, counts distances."""

    def __init__(self):
        self.calls = []
        self.distance_count = 1000

    def search(self, query, k, ef):
        self.calls.append((float(query[0]), k, ef))
        self.distance_count += 7
        return [(int(query[0]), 0.0), (int(query[0]) + 1, 1.0)]


class TimingTests(unittest.TestCase):
    def test_measure_search_with_a_fake_clock(self):
        index = FakeIndex()
        queries = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
        ticks = iter([0, 1_000_000, 10_000_000, 13_000_000, 20_000_000, 22_000_000, 30_000_000, 34_000_000])
        found, seconds, distances = measure_search(index, queries, k=2, ef=9, clock=lambda: next(ticks), warmup=2)
        self.assertEqual(found, [[0, 1], [1, 2], [2, 3], [3, 4]])
        self.assertEqual(seconds.tolist(), [0.001, 0.003, 0.002, 0.004])
        self.assertEqual(distances, 4 * 7)                    # only the timed queries, not the 2 warm-up ones
        self.assertEqual(len(index.calls), 2 + 4)             # 2 warm-up searches then 4 timed ones
        self.assertEqual(index.calls[:2], [(0.0, 2, 9), (1.0, 2, 9)])
        self.assertTrue(all(call[1:] == (2, 9) for call in index.calls))

    def test_warmup_is_capped_by_the_number_of_queries(self):
        index = FakeIndex()
        queries = np.zeros((3, 1), dtype=np.float32)
        ticks = iter(range(0, 6_000_000, 1_000_000))
        measure_search(index, queries, k=1, ef=1, clock=lambda: next(ticks), warmup=200)
        self.assertEqual(len(index.calls), 3 + 3)

    def test_summary_numbers(self):
        seconds = np.arange(1, 101) / 1000.0                  # 1 ms, 2 ms, ..., 100 ms
        summary = summarize_timing(seconds, 500)
        self.assertAlmostEqual(summary["qps"], 100 / 5.05)    # 100 queries in 5.05 s
        self.assertAlmostEqual(summary["mean_ms"], 50.5)
        self.assertAlmostEqual(summary["p50_ms"], 50.5)
        self.assertAlmostEqual(summary["p99_ms"], 99.01)
        self.assertEqual(summary["distances_per_query"], 5.0)

    def test_a_timer_that_does_not_advance_is_refused(self):
        with self.assertRaises(ValueError):
            summarize_timing(np.zeros(5), 10)
        with self.assertRaises(ValueError):
            summarize_timing(np.zeros(0), 0)
        summarize_timing(np.array([1e-9]), 1)                 # the tiniest real time is fine


@unittest.skipUnless(compiler_available(), "no C++ compiler on this computer")
class NativeBenchmarkCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.folder.cleanup)
        cls.lib = load(build(cls.folder.name))

    @staticmethod
    def data(n=300, nq=20, dim=8, seed=3):
        rng = np.random.default_rng(seed)
        return (rng.integers(0, 256, size=(n, dim)).astype(np.float32),
                rng.integers(0, 256, size=(nq, dim)).astype(np.float32))


class RunBenchmarkTests(NativeBenchmarkCase):
    def test_a_small_run(self):
        base, queries = self.data()
        kth = exact_knn(base, queries, 10)[1][:, 9]
        lines = []
        report = run_benchmark(base, queries, kth, 10, 8, 40, [300, 10, 40, 10], seed=1, progress=lines.append,
                               library=self.lib)
        self.assertEqual(report["data"], {"base_vectors": 300, "queries": 20, "dim": 8})
        self.assertEqual(report["settings"]["k"], 10)
        self.assertEqual((report["settings"]["m"], report["settings"]["ef_construction"], report["settings"]["seed"]), (8, 40, 1))
        self.assertEqual([p["ef"] for p in report["points"]], [10, 40, 300])        # sorted, no repeats
        self.assertGreater(report["build"]["seconds"], 0)
        self.assertGreater(report["build"]["distance_computations"], 300)
        self.assertEqual(report["build"]["layer_sizes"][0], 300)
        for p in report["points"]:
            self.assertTrue(0.0 <= p["recall"] <= 1.0)
            self.assertGreater(p["qps"], 0)
            self.assertGreater(p["distances_per_query"], 0)
            self.assertLessEqual(p["p50_ms"], p["p99_ms"])
        # asking for all 300 candidates on 300 vectors finds the true neighbours
        self.assertEqual(report["points"][-1]["recall"], 1.0)
        # more candidates means more work
        work = [p["distances_per_query"] for p in report["points"]]
        self.assertEqual(work, sorted(work))
        self.assertEqual(len(lines), 3)                      # one progress line per ef (no 50,000-vector lines here)
        json.dumps(report)                                   # plain numbers only: it must be savable as JSON

    def test_recall_has_a_hand_known_value(self):
        base = np.arange(100, dtype=np.float32).reshape(-1, 1)         # the points 0 ... 99
        queries = np.array([[50.0]], dtype=np.float32)                 # true neighbours: 50, then 49 and 51, then 48 and 52
        for kth, want in ((0.0, 0.2), (1.0, 0.6), (4.0, 1.0)):
            report = run_benchmark(base, queries, [kth], 5, 8, 40, [100], library=self.lib)
            self.assertEqual(report["points"][0]["recall"], want, msg=kth)

    def test_settings_reach_the_index_and_the_timer(self):
        base, queries = self.data(n=40, nq=3)
        kth = exact_knn(base, queries, 2)[1][:, 1]
        seen = {}
        real_init, real_measure = ab.NativeHnsw.__init__, ab.measure_search

        def init_spy(self, *args, **kwargs):
            seen["init"] = (args, kwargs)
            real_init(self, *args, **kwargs)

        def measure_spy(index, queries, k, ef, **kwargs):
            seen.setdefault("measure", []).append((k, ef, kwargs))
            return real_measure(index, queries, k, ef, **kwargs)

        ticks = itertools.count(0, 1000)
        clock = lambda: next(ticks)  # noqa: E731
        with mock.patch.object(ab.NativeHnsw, "__init__", init_spy), mock.patch.object(ab, "measure_search", measure_spy):
            run_benchmark(base, queries, kth, 2, 6, 17, [5, 9], seed=11, clock=clock, warmup=1, library=self.lib)
        args, kwargs = seen["init"]
        self.assertEqual(args, (8,))
        self.assertEqual((kwargs["m"], kwargs["ef_construction"], kwargs["metric"], kwargs["seed"]), (6, 17, "l2", 11))
        self.assertIs(kwargs["library"], self.lib)
        self.assertEqual([(k, ef) for k, ef, _ in seen["measure"]], [(2, 5), (2, 9)])
        for _, _, extra in seen["measure"]:
            self.assertIs(extra["clock"], clock)
            self.assertEqual(extra["warmup"], 1)

    def test_building_without_a_progress_function(self):
        base, queries = self.data(n=25, nq=3)
        kth = exact_knn(base, queries, 2)[1][:, 1]
        with mock.patch.object(ab, "PROGRESS_EVERY", 10):
            report = run_benchmark(base, queries, kth, 2, 4, 8, [4], library=self.lib)        # no progress=: must not crash
        self.assertEqual(report["data"]["base_vectors"], 25)

    def test_recall_is_computed_against_the_truth_it_is_given(self):
        base, queries = self.data(seed=4)
        impossible = np.full(len(queries), -1.0)             # no distance can be <= this, so recall must be 0
        report = run_benchmark(base, queries, impossible, 10, 8, 40, [50], library=self.lib)
        self.assertEqual(report["points"][0]["recall"], 0.0)

    def test_progress_lines_while_building(self):
        base, queries = self.data(n=25, nq=3)
        kth = exact_knn(base, queries, 2)[1][:, 1]
        lines = []
        with mock.patch.object(ab, "PROGRESS_EVERY", 10):
            run_benchmark(base, queries, kth, 2, 4, 8, [4], progress=lines.append, library=self.lib)
        built = [line for line in lines if "built" in line]
        self.assertEqual(len(built), 2)
        self.assertIn("built 10 of 25", built[0])
        self.assertIn("built 20 of 25", built[1])

    def test_bad_arguments(self):
        base, queries = self.data(n=20, nq=2)
        kth = np.zeros(2)
        for efs in ([], [0], [-5], [True], [1.5], ["3"]):
            with self.assertRaises(ValueError, msg=efs):
                run_benchmark(base, queries, kth, 3, 4, 8, efs, library=self.lib)
        with self.assertRaises(ValueError):
            run_benchmark(base[:3], queries, kth, 3, 4, 8, [4], library=self.lib)     # not more vectors than k
        for k in (0, True, 1.5):
            with self.assertRaises(ValueError):
                run_benchmark(base, queries, kth, k, 4, 8, [4], library=self.lib)

    def test_the_index_is_freed_afterwards(self):
        base, queries = self.data(n=30, nq=2)
        kth = exact_knn(base, queries, 2)[1][:, 1]
        created = []
        real_init = ab.NativeHnsw.__init__

        def spy(self, *args, **kwargs):
            real_init(self, *args, **kwargs)
            created.append(self)

        with mock.patch.object(ab.NativeHnsw, "__init__", spy):
            run_benchmark(base, queries, kth, 2, 4, 8, [4], library=self.lib)
        self.assertEqual(len(created), 1)
        self.assertIsNone(created[0]._handle)


class ReportTests(NativeBenchmarkCase):
    def test_system_info(self):
        info = system_info(self.lib)
        self.assertEqual(info["native_abi_version"], 2)
        for key in ("platform", "machine", "processor", "cpu_count", "python", "numpy", "git_commit", "timing"):
            self.assertIn(key, info)
        self.assertGreaterEqual(info["cpu_count"], 1)
        json.dumps(info)

    def test_system_info_works_without_git(self):
        with mock.patch("subprocess.run", side_effect=FileNotFoundError):
            self.assertIsNone(system_info(self.lib)["git_commit"])
        with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=128, stdout="")):
            self.assertIsNone(system_info(self.lib)["git_commit"])
        with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=1, stdout="not a commit")):
            self.assertIsNone(system_info(self.lib)["git_commit"])
        with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="abc123\n")):
            self.assertEqual(system_info(self.lib)["git_commit"], "abc123")

    def test_table_text(self):
        report = {
            "data": {"base_vectors": 100000, "queries": 1000, "dim": 128},
            "settings": {"k": 10, "m": 16, "ef_construction": 200, "seed": 0, "metric": "l2 (squared Euclidean)"},
            "build": {"seconds": 12.34, "distance_computations": 5_000_000, "layer_sizes": [100000, 6000]},
            "points": [
                {"ef": 10, "recall": 0.87654, "qps": 12345.6, "mean_ms": 0.0811, "p50_ms": 0.07, "p99_ms": 0.2, "distances_per_query": 275.4},
                {"ef": 80, "recall": 1.0, "qps": 900.4, "mean_ms": 1.111, "p50_ms": 1.0, "p99_ms": 2.5, "distances_per_query": 1234.5},
            ],
            "system": {"platform": "TestOS", "processor": "TestCPU", "machine": "x", "cpu_count": 4, "python": "3.12.0",
                       "timing": "one query at a time"},
        }
        want = "\n".join([
            "HNSW on 100,000 vectors of length 128, 1,000 queries",
            "m=16, ef_construction=200, seed=0, k=10, distance: l2 (squared Euclidean)",
            "build: 12.3 s, 5,000,000 distance computations",
            "",
            "| ef | recall@10 | queries/s | mean ms | p50 ms | p99 ms | distances/query |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            "| 10 | 0.8765 | 12346 | 0.081 | 0.070 | 0.200 | 275 |",
            "| 80 | 1.0000 | 900 | 1.111 | 1.000 | 2.500 | 1234 |",
            "",
            "measured on: TestOS, TestCPU, 4 logical CPUs, Python 3.12.0",
            "timing: one query at a time",
        ])
        self.assertEqual(format_table(report), want)
        del report["system"]
        self.assertEqual(format_table(report), want.split("\n\nmeasured on")[0])

    def test_parse_efs(self):
        self.assertEqual(parse_efs("10,20, 40"), [10, 20, 40])
        self.assertEqual(parse_efs("5"), [5])
        import argparse
        for bad in ("", ",", "a,b", "0", "10,-1", "1.5"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=bad):
                parse_efs(bad)


class CommandLineTests(NativeBenchmarkCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.base, self.queries = self.data(n=400, nq=30, seed=5)
        write_fvecs(self.dir / "sift_base.fvecs", self.base)
        write_fvecs(self.dir / "sift_query.fvecs", self.queries)
        patches = [mock.patch("paper_search.ann_benchmark.load", return_value=self.lib),
                   mock.patch("paper_search.hnsw_native.load", return_value=self.lib)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def run_cli(self, *args):
        out = io.StringIO()
        code = main(["--data", str(self.dir), "--out", str(self.dir / "out" / "r.json"), "--ef", "10,200",
                     "--m", "8", "--ef-construction", "40", *args], out=out)
        return code, out.getvalue()

    def test_a_full_run_without_a_ground_truth_file(self):
        code, text = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("400 base vectors, 30 queries, length 8; computing exact neighbours", text)
        report = json.loads((self.dir / "out" / "r.json").read_text(encoding="utf-8"))
        self.assertEqual([p["ef"] for p in report["points"]], [10, 200])
        self.assertEqual(report["points"][-1]["recall"], 1.0)
        self.assertEqual(report["system"]["native_abi_version"], 2)
        self.assertEqual((self.dir / "out" / "r.md").read_text(encoding="utf-8").strip(), format_table(report))
        self.assertIn(format_table(report), text)

    def test_a_ground_truth_file_is_used_and_checked(self):
        ids, _ = exact_knn(self.base, self.queries, 10)
        write_ivecs(self.dir / "sift_groundtruth.ivecs", ids)
        code, text = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("using the ground-truth file (checked against an exact search)", text)
        # a ground truth for other queries is refused, and nothing is written
        write_ivecs(self.dir / "sift_groundtruth.ivecs", ids[::-1])
        (self.dir / "out" / "r.json").unlink()
        with self.assertRaises(ValueError) as caught:
            self.run_cli()
        self.assertIn("does not belong", str(caught.exception))
        self.assertFalse((self.dir / "out" / "r.json").exists())

    def test_a_subset_computes_its_own_truth_even_if_a_file_exists(self):
        ids, _ = exact_knn(self.base, self.queries, 10)
        write_ivecs(self.dir / "sift_groundtruth.ivecs", ids)        # fits the full base only
        code, text = self.run_cli("--n", "150", "--queries", "10")
        self.assertEqual(code, 0)
        self.assertIn("150 base vectors, 10 queries", text)
        self.assertIn("computing exact neighbours", text)
        report = json.loads((self.dir / "out" / "r.json").read_text(encoding="utf-8"))
        self.assertEqual(report["data"], {"base_vectors": 150, "queries": 10, "dim": 8})

    def test_seed_and_a_shorter_query_list_than_the_ground_truth(self):
        ids, _ = exact_knn(self.base, self.queries, 10)
        write_ivecs(self.dir / "sift_groundtruth.ivecs", ids)            # 30 rows of ground truth
        code, text = self.run_cli("--queries", "10", "--seed", "5")      # only 10 queries used: the first 10 rows
        self.assertEqual(code, 0)
        self.assertIn("using the ground-truth file", text)
        report = json.loads((self.dir / "out" / "r.json").read_text(encoding="utf-8"))
        self.assertEqual(report["settings"]["seed"], 5)
        self.assertEqual(report["data"]["queries"], 10)
        self.assertEqual((report["settings"]["m"], report["settings"]["ef_construction"]), (8, 40))

    def test_missing_files_and_bad_options(self):
        with contextlib.redirect_stderr(io.StringIO()) as errors:       # argparse prints its usage message here
            (self.dir / "sift_query.fvecs").unlink()
            with self.assertRaises(SystemExit):
                self.run_cli()
            self.assertIn("sift_query.fvecs was not found", errors.getvalue())
            write_fvecs(self.dir / "sift_query.fvecs", np.zeros((3, 5), dtype=np.float32))   # a different vector length
            with self.assertRaises(SystemExit):
                self.run_cli()
            self.assertIn("different vector lengths", errors.getvalue())
            write_fvecs(self.dir / "sift_query.fvecs", self.queries)
            with self.assertRaises(SystemExit):
                self.run_cli("--ef", "0")
        with self.assertRaises(ValueError):
            self.run_cli("--k", "0")


if __name__ == "__main__":
    unittest.main()
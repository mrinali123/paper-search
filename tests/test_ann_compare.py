import argparse
import contextlib
import importlib.metadata
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from paper_search import ann_compare as ac
from paper_search.ann_benchmark import exact_knn
from paper_search.ann_compare import (FaissAdapter, HnswlibAdapter, LIBRARY_NAMES, NOTES, OursAdapter, format_comparison,
                                      main, matched_recall, parse_libs, run_comparison, run_library)
from paper_search.build_native import BuildError, build, find_compiler
from paper_search.native import load
from paper_search.vecio import write_fvecs, write_ivecs


def installed(module):
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def compiler_available():
    try:
        find_compiler()
        return True
    except BuildError:
        return False


class FakeAdapter:
    """Stands in for a library: records what it is asked, answers with row 0 only, counts 5 distances per search."""

    def __init__(self, key="fake", counts=True, build_error=None):
        self.key = key
        self.counts_distances = counts
        self.build_error = build_error
        self.built_with = None
        self.calls = []
        self.closed = 0
        self.distance_count = 100

    def version(self):
        return "9.9"

    def build(self, base, m, ef_construction, seed, progress=None):
        self.built_with = (len(base), m, ef_construction, seed, progress)
        if self.build_error:
            raise self.build_error

    def search(self, query, k, ef):
        self.calls.append((float(query[0]), k, ef))
        self.distance_count += 5
        return [(0, 0.0)]

    def build_distance_computations(self):
        return 123

    def close(self):
        self.closed += 1


def point(ef, recall, qps):
    return {"ef": ef, "recall": recall, "qps": qps, "mean_ms": 1000.0 / qps}


class MatchedRecallTests(unittest.TestCase):
    def test_hand_worked(self):
        libraries = {
            "a": {"points": [point(10, 0.80, 100.0), point(20, 0.95, 50.0), point(40, 0.99, 25.0)]},
            "b": {"points": [point(40, 0.99, 10.0), point(10, 0.96, 80.0)]},          # given out of order on purpose
            "c": {"points": [point(10, 0.5, 5.0)]},
        }
        got = matched_recall(libraries)
        self.assertEqual(list(got), ["0.90", "0.95", "0.99"])
        self.assertEqual(got["0.90"]["a"], {"ef": 20, "recall": 0.95, "qps": 50.0, "mean_ms": 20.0})
        self.assertEqual(got["0.95"]["a"]["ef"], 20)         # a recall exactly at the target counts
        self.assertEqual(got["0.99"]["a"]["ef"], 40)         # and so does 0.99 at 0.99
        self.assertEqual(got["0.90"]["b"]["ef"], 10)         # the SMALLEST ef that reaches it, whatever the order given
        self.assertEqual(got["0.95"]["b"]["ef"], 10)
        self.assertEqual(got["0.99"]["b"]["ef"], 40)
        self.assertEqual(got["0.99"]["b"]["qps"], 10.0)
        for target in got:
            self.assertIsNone(got[target]["c"])              # never reaches any target

    def test_custom_targets_and_a_just_missed_target(self):
        libraries = {"a": {"points": [point(10, 0.8999, 1.0)]}}
        self.assertIsNone(matched_recall(libraries, targets=(0.90,))["0.90"]["a"])
        self.assertEqual(matched_recall(libraries, targets=(0.89,))["0.89"]["a"]["ef"], 10)

    def test_the_targets_are_the_documented_ones(self):
        self.assertEqual(ac.RECALL_TARGETS, (0.90, 0.95, 0.99))


class FormatTests(unittest.TestCase):
    @staticmethod
    def report():
        ours = [{"ef": 10, "recall": 0.9123, "qps": 2000.4, "mean_ms": 0.5, "p50_ms": 0.4, "p99_ms": 1.25,
                 "distances_per_query": 300.4},
                {"ef": 20, "recall": 0.9601, "qps": 1500.6, "mean_ms": 0.667, "p50_ms": 0.6, "p99_ms": 1.5,
                 "distances_per_query": 512.6}]
        faiss = [{"ef": 10, "recall": 0.9551, "qps": 4000.0, "mean_ms": 0.25, "p50_ms": 0.2, "p99_ms": 0.7,
                  "distances_per_query": None}]
        libraries = {"ours": {"version": None, "build": {"seconds": 12.34, "distance_computations": 5_000_000}, "points": ours},
                     "faiss": {"version": "1.2.3", "build": {"seconds": 3.0, "distance_computations": None}, "points": faiss}}
        return {
            "data": {"base_vectors": 1000, "queries": 50, "dim": 8},
            "settings": {"k": 10, "m": 16, "ef_construction": 200, "seed": 0, "metric": "l2 (squared Euclidean)"},
            "libraries": libraries,
            "matched_recall": matched_recall(libraries),
            "notes": ["first note", "second note"],
            "skipped": {"hnswlib": "not installed; pip install hnswlib"},
            "system": {"platform": "TestOS", "processor": "TestCPU", "machine": "x", "cpu_count": 4, "python": "3.12.0"},
        }

    def test_exact_text(self):
        want = "\n".join([
            "HNSW comparison on 1,000 vectors of length 8, 50 queries",
            "m=16, ef_construction=200, k=10, distance: l2 (squared Euclidean), one thread",
            "",
            "Speed at matched recall (smallest ef in the sweep that reaches the target; queries per second, higher is better)",
            "",
            "| recall >= | ours | faiss |",
            "|---:|---:|---:|",
            "| 0.90 | 2000 (ef=10) | 4000 (ef=10) |",
            "| 0.95 | 1501 (ef=20) | 4000 (ef=10) |",
            "| 0.99 | not reached | not reached |",
            "",
            "Build",
            "",
            "| library | version | build seconds | build distance computations |",
            "|---|---|---:|---:|",
            "| ours | - | 12.3 | 5,000,000 |",
            "| faiss | 1.2.3 | 3.0 | n/a |",
            "",
            "ours, full sweep",
            "",
            "| ef | recall@10 | queries/s | mean ms | p50 ms | p99 ms | distances/query |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            "| 10 | 0.9123 | 2000 | 0.500 | 0.400 | 1.250 | 300 |",
            "| 20 | 0.9601 | 1501 | 0.667 | 0.600 | 1.500 | 513 |",
            "",
            "faiss, full sweep",
            "",
            "| ef | recall@10 | queries/s | mean ms | p50 ms | p99 ms | distances/query |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            "| 10 | 0.9551 | 4000 | 0.250 | 0.200 | 0.700 | n/a |",
            "",
            "not compared: hnswlib (not installed; pip install hnswlib)",
            "",
            "note: first note",
            "note: second note",
            "",
            "measured on: TestOS, TestCPU, 4 logical CPUs, Python 3.12.0",
        ])
        self.assertEqual(format_comparison(self.report()), want)

    def test_without_the_optional_parts(self):
        report = self.report()
        del report["skipped"], report["system"]
        text = format_comparison(report)
        self.assertNotIn("not compared", text)
        self.assertNotIn("measured on", text)
        self.assertTrue(text.endswith("note: second note"))
        report["system"] = {"platform": "P", "processor": "", "machine": "arm64", "cpu_count": 2, "python": "3.12.1"}
        self.assertIn("measured on: P, arm64, 2 logical CPUs, Python 3.12.1", format_comparison(report))   # no processor name: machine instead

    def test_the_text_is_plain_ascii(self):
        # the Windows console cannot print every symbol; the report must not need one
        format_comparison(self.report()).encode("ascii")
        "\n".join(NOTES).encode("ascii")


class RunLibraryTests(unittest.TestCase):
    base = np.arange(5, dtype=np.float32).reshape(-1, 1)
    queries = np.zeros((3, 1), dtype=np.float32)

    def run_one(self, adapter, **kwargs):
        ticks = iter(range(0, 10_000_000, 1000))
        return run_library(adapter, self.base, self.queries, [1.0] * 3, 2, 6, 17, [10, 20], seed=4,
                           clock=lambda: next(ticks), warmup=1, **kwargs)

    def test_a_run_with_a_fake_library(self):
        adapter = FakeAdapter()
        with mock.patch.object(ac, "_now", side_effect=[10.0, 12.5]):
            result = self.run_one(adapter)
        self.assertEqual(adapter.built_with, (5, 6, 17, 4, None))          # data size, m, ef_construction, seed
        self.assertEqual(result["build"], {"seconds": 2.5, "distance_computations": 123})
        self.assertEqual(result["version"], "9.9")
        self.assertEqual([p["ef"] for p in result["points"]], [10, 20])
        # the fake answers row 0, at squared distance 0 <= 1.0 = the 2nd-nearest distance: 1 of the 2 neighbours found
        self.assertEqual([p["recall"] for p in result["points"]], [0.5, 0.5])
        self.assertEqual([p["distances_per_query"] for p in result["points"]], [5.0, 5.0])
        self.assertEqual(len(adapter.calls), 2 * (1 + 3))                   # one warm-up and three timed per ef
        self.assertEqual({call[1:] for call in adapter.calls}, {(2, 10), (2, 20)})
        self.assertEqual(adapter.closed, 1)
        json.dumps(result)

    def test_a_library_that_cannot_count_distances(self):
        result = self.run_one(FakeAdapter(counts=False))
        self.assertEqual([p["distances_per_query"] for p in result["points"]], [None, None])
        self.assertGreater(result["points"][0]["qps"], 0)

    def test_progress_lines(self):
        lines = []
        adapter = FakeAdapter(key="lib")
        self.run_one(adapter, progress=lines.append)
        self.assertEqual(adapter.built_with[4], lines.append)               # the progress function reaches the build
        self.assertEqual(len(lines), 2)                                      # the fake build prints none: one line per ef
        self.assertTrue(lines[0].startswith("    lib: ef=10 recall@2 0.5000, "), lines[0])
        self.assertTrue(lines[1].startswith("    lib: ef=20 recall@2 0.5000, "), lines[1])
        self.assertTrue(all(line.endswith(" queries/s") for line in lines))

    def test_the_library_is_closed_even_when_the_build_fails(self):
        adapter = FakeAdapter(build_error=RuntimeError("boom"))
        with self.assertRaises(RuntimeError):
            self.run_one(adapter)
        self.assertEqual(adapter.closed, 1)
        self.assertEqual(adapter.calls, [])


class RunComparisonTests(unittest.TestCase):
    base = np.arange(5, dtype=np.float32).reshape(-1, 1)
    queries = np.zeros((3, 1), dtype=np.float32)

    def compare(self, adapters, efs=(10, 20), k=2, **kwargs):
        ticks = iter(range(0, 100_000_000, 1000))
        return run_comparison(self.base, self.queries, [1.0] * 3, k, 6, 17, list(efs), adapters, clock=lambda: next(ticks),
                              warmup=1, **kwargs)

    def test_two_libraries_in_order(self):
        lines = []
        first, second = FakeAdapter("one"), FakeAdapter("two", counts=False)
        report = self.compare([first, second], efs=(20, 10, 20), progress=lines.append)
        self.assertEqual(list(report["libraries"]), ["one", "two"])
        self.assertEqual(report["data"], {"base_vectors": 5, "queries": 3, "dim": 1})
        self.assertEqual(report["settings"]["recall_targets"], [0.9, 0.95, 0.99])
        self.assertEqual((report["settings"]["k"], report["settings"]["m"], report["settings"]["ef_construction"],
                          report["settings"]["seed"]), (2, 6, 17, 0))
        self.assertEqual([p["ef"] for p in report["libraries"]["one"]["points"]], [10, 20])       # sorted, no repeats
        self.assertEqual(report["matched_recall"], matched_recall(report["libraries"]))
        self.assertEqual(report["notes"], NOTES)
        self.assertIn("  one: building and measuring", lines)
        self.assertIn("  two: building and measuring", lines)
        self.assertEqual((first.closed, second.closed), (1, 1))
        json.dumps(report)

    def test_the_seed_reaches_every_library(self):
        first, second = FakeAdapter("one"), FakeAdapter("two")
        self.compare([first, second], seed=9)
        self.assertEqual(first.built_with[3], 9)
        self.assertEqual(second.built_with[3], 9)

    def test_bad_arguments(self):
        for efs in ((), (9,), (10, 1)):                     # none; below k = 10; one of them below k
            with self.assertRaises(ValueError, msg=efs):
                self.compare([FakeAdapter()], efs=efs, k=10 if efs else 2)
        with self.assertRaises(ValueError) as caught:
            self.compare([FakeAdapter()], efs=(1,), k=2)
        self.assertIn("at least k = 2", str(caught.exception))
        self.compare([FakeAdapter()], efs=(2,), k=2)         # ef equal to k is allowed
        with self.assertRaises(ValueError):
            self.compare([])
        for k in (0, True, 1.5):
            with self.assertRaises(ValueError, msg=k):
                self.compare([FakeAdapter()], k=k)
        with self.assertRaises(ValueError):
            run_comparison(self.base[:2], self.queries, [1.0] * 3, 2, 6, 17, [10], [FakeAdapter()])   # not more vectors than k

    def test_a_failure_closes_every_library_that_was_started(self):
        first, second, third = FakeAdapter("one"), FakeAdapter("two", build_error=RuntimeError("x")), FakeAdapter("three")
        with self.assertRaises(RuntimeError):
            self.compare([first, second, third])
        self.assertEqual((first.closed, second.closed, third.closed), (1, 1, 0))
        self.assertEqual(third.built_with, None)             # the run stopped there


class ParseLibsTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_libs("ours"), ["ours"])
        self.assertEqual(parse_libs("ours, faiss"), ["ours", "faiss"])
        self.assertEqual(parse_libs("hnswlib,ours,faiss"), ["hnswlib", "ours", "faiss"])
        for bad in ("", ",", "faiss", "ours,ours", "ours,nmslib", "hnswlib,faiss"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=bad):
                parse_libs(bad)


class FakeHnswlibIndex:
    def __init__(self, space, dim):
        self.log = {"space": space, "dim": dim}
        self.ef_calls = []

    def init_index(self, **kwargs):
        self.log["init"] = kwargs

    def set_num_threads(self, n):
        self.log["threads"] = n

    def add_items(self, data, ids):
        self.log["add"] = (data.shape, data.dtype, data.flags["C_CONTIGUOUS"], ids.tolist())

    def set_ef(self, ef):
        self.ef_calls.append(ef)

    def knn_query(self, query, k):
        self.log["query"] = (query.shape, query.dtype, k)
        return np.array([[3, 1]], dtype=np.uint64), np.array([[0.5, 2.0]], dtype=np.float32)


class FakeHnsw:
    def __init__(self):
        object.__setattr__(self, "ef_sets", [])

    def __setattr__(self, name, value):
        if name == "efSearch":
            self.ef_sets.append(value)
        object.__setattr__(self, name, value)


class FakeFaissIndex:
    def __init__(self, dim, m):
        self.dim, self.m, self.hnsw, self.added, self.queries = dim, m, FakeHnsw(), None, []

    def add(self, data):
        self.added = (data.shape, data.dtype, data.flags["C_CONTIGUOUS"])

    def search(self, query, k):
        self.queries.append((query.shape, query.dtype, k))
        return np.array([[0.5, 2.0, 0.0]], dtype=np.float32), np.array([[3, 1, -1]])


class FakeFaiss:
    def __init__(self):
        self.threads, self.indexes = [], []
        self.cvar = SimpleNamespace(hnsw_stats=SimpleNamespace(ndis=7))

    def omp_set_num_threads(self, n):
        self.threads.append(n)

    def IndexHNSWFlat(self, dim, m):
        self.indexes.append(FakeFaissIndex(dim, m))
        return self.indexes[-1]


class WiringTests(unittest.TestCase):
    """What each adapter asks of its library, checked with stand-in libraries (no real FAISS or hnswlib needed)."""
    awkward = np.random.default_rng(2).normal(size=(4, 6))[:, ::2]       # float64, not contiguous, shape (4, 3)

    def test_hnswlib_gets_every_setting(self):
        made = []
        fake = SimpleNamespace(Index=lambda space, dim: made.append(FakeHnswlibIndex(space, dim)) or made[-1])
        adapter = HnswlibAdapter.__new__(HnswlibAdapter)
        adapter._hnswlib, adapter._index, adapter._ef = fake, None, None
        adapter.build(self.awkward, 7, 33, 5)
        log = made[0].log
        self.assertEqual((log["space"], log["dim"]), ("l2", 3))
        self.assertEqual(log["init"], {"max_elements": 4, "ef_construction": 33, "M": 7, "random_seed": 5})
        self.assertEqual(log["threads"], 1)
        self.assertEqual(log["add"], ((4, 3), np.float32, True, [0, 1, 2, 3]))
        query = np.array([1, 2, 3], dtype=np.float64)
        self.assertEqual(adapter.search(query, 3, 20), [(3, 0.5), (1, 2.0)])
        self.assertEqual(log["query"], ((1, 3), np.float32, 3))
        adapter.search(query, 3, 20)
        self.assertEqual(made[0].ef_calls, [20])               # the effort is set once, not before every query
        adapter.search(query, 3, 30)
        self.assertEqual(made[0].ef_calls, [20, 30])
        adapter.close()
        adapter.build(self.awkward, 7, 33, 5)                  # a new index starts without any effort set
        adapter.search(query, 3, 30)
        self.assertEqual(made[1].ef_calls, [30])
        self.assertTrue(all(isinstance(i, int) and isinstance(d, float) for i, d in adapter.search(query, 3, 30)))

    def test_faiss_gets_every_setting(self):
        fake = FakeFaiss()
        adapter = FaissAdapter.__new__(FaissAdapter)
        adapter._faiss, adapter._index, adapter._ef = fake, None, None
        adapter.build(self.awkward, 7, 33, 5)
        self.assertEqual(fake.threads, [1])
        index = fake.indexes[0]
        self.assertEqual((index.dim, index.m, index.hnsw.efConstruction), (3, 7, 33))
        self.assertEqual(index.added, ((4, 3), np.float32, True))
        query = np.array([1, 2, 3], dtype=np.float64)
        self.assertEqual(adapter.search(query, 3, 20), [(3, 0.5), (1, 2.0)])          # the -1 padding is dropped
        self.assertEqual(index.queries[0], ((1, 3), np.float32, 3))
        adapter.search(query, 3, 20)
        self.assertEqual(index.hnsw.ef_sets, [20])
        adapter.search(query, 3, 30)
        self.assertEqual(index.hnsw.ef_sets, [20, 30])
        self.assertEqual(adapter.distance_count, 7)
        fake.cvar.hnsw_stats.ndis = 19
        self.assertEqual(adapter.distance_count, 19)
        self.assertIsNone(adapter.build_distance_computations())
        adapter.close()
        adapter.build(self.awkward, 7, 33, 5)
        adapter.search(query, 3, 30)
        self.assertEqual(fake.indexes[1].hnsw.ef_sets, [30])
        self.assertEqual(fake.threads, [1, 1])

    def test_missing_libraries_raise_import_error_when_the_adapter_is_made(self):
        for adapter_class, module in ((FaissAdapter, "faiss"), (HnswlibAdapter, "hnswlib")):
            with mock.patch.dict("sys.modules", {module: None}):
                with self.assertRaises(ImportError, msg=module):
                    adapter_class()

    def test_progress_messages_of_the_libraries_that_cannot_report_progress(self):
        lines = []
        fake_faiss = FakeFaiss()
        faiss_adapter = FaissAdapter.__new__(FaissAdapter)
        faiss_adapter._faiss, faiss_adapter._index, faiss_adapter._ef = fake_faiss, None, None
        faiss_adapter.build(self.awkward, 7, 33, 5, progress=lines.append)
        fake_hnswlib = SimpleNamespace(Index=FakeHnswlibIndex)
        hnswlib_adapter = HnswlibAdapter.__new__(HnswlibAdapter)
        hnswlib_adapter._hnswlib, hnswlib_adapter._index, hnswlib_adapter._ef = fake_hnswlib, None, None
        hnswlib_adapter.build(self.awkward, 7, 33, 5, progress=lines.append)
        self.assertEqual(lines, ["    faiss: building (this library prints no progress)",
                                 "    hnswlib: building (this library prints no progress)"])


@unittest.skipUnless(compiler_available(), "no C++ compiler on this computer")
class RealLibraryCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.folder.cleanup)
        cls.lib = load(build(cls.folder.name))


def real_adapters(lib):
    """The adapters whose libraries are installed on this computer."""
    found = [("ours", lambda: OursAdapter(library=lib))]
    if installed("faiss"):
        found.append(("faiss", FaissAdapter))
    if installed("hnswlib"):
        found.append(("hnswlib", HnswlibAdapter))
    return found


class AdapterTests(RealLibraryCase):
    def setUp(self):
        rng = np.random.default_rng(6)
        self.base = rng.normal(size=(200, 6)).astype(np.float32)
        self.queries = rng.normal(size=(5, 6)).astype(np.float32)
        self.ids, self.dists = exact_knn(self.base, self.queries, 5)

    def test_every_library_finds_the_exact_neighbours_when_ef_is_large(self):
        for name, make in real_adapters(self.lib):
            adapter = make()
            try:
                adapter.build(self.base, 8, 40, 1)
                for r, query in enumerate(self.queries):
                    result = adapter.search(query, 5, 200)
                    self.assertEqual([i for i, _ in result], self.ids[r].tolist(), msg=name)       # same rows, nearest first
                    self.assertTrue(np.allclose([d for _, d in result], self.dists[r], rtol=1e-4), msg=name)
                    self.assertTrue(all(isinstance(i, int) and isinstance(d, float) for i, d in result), msg=name)
            finally:
                adapter.close()

    def test_the_first_row_can_be_an_answer(self):
        # row number 0 is a real answer, not a "nothing here" marker
        for name, make in real_adapters(self.lib):
            adapter = make()
            try:
                adapter.build(self.base, 8, 40, 1)
                self.assertEqual(adapter.search(self.base[0], 3, 100)[0], (0, 0.0), msg=name)
            finally:
                adapter.close()

    def test_other_kinds_of_input_array(self):
        wide = np.random.default_rng(1).normal(size=(200, 12)).astype(np.float64)
        awkward = wide[:, ::2]                                 # float64 and not contiguous
        want_ids, _ = exact_knn(awkward.astype(np.float32), awkward[:2].astype(np.float32), 3)
        for name, make in real_adapters(self.lib):
            adapter = make()
            try:
                adapter.build(awkward, 8, 40, 1)
                self.assertEqual([i for i, _ in adapter.search(awkward[0], 3, 100)], want_ids[0].tolist(), msg=name)
            finally:
                adapter.close()

    def test_distance_counters(self):
        for name, make in real_adapters(self.lib):
            adapter = make()
            try:
                adapter.build(self.base, 8, 40, 1)
                before = adapter.distance_count
                adapter.search(self.queries[0], 5, 50)
                after = adapter.distance_count
                if adapter.counts_distances:
                    self.assertGreater(after, before, msg=name)
                else:
                    self.assertEqual((before, after), (0, 0), msg=name)
                self.assertEqual(name == "hnswlib", not adapter.counts_distances)
            finally:
                adapter.close()

    def test_build_distance_computations(self):
        for name, make in real_adapters(self.lib):
            adapter = make()
            try:
                adapter.build(self.base, 8, 40, 1)
                count = adapter.build_distance_computations()
                if name == "ours":
                    self.assertGreater(count, len(self.base))
                else:
                    self.assertIsNone(count, msg=name)       # neither FAISS nor hnswlib can say
            finally:
                adapter.close()

    def test_the_search_effort_is_really_set(self):
        if installed("faiss"):
            adapter = FaissAdapter()
            adapter.build(self.base, 8, 40, 1)
            for ef in (30, 77):
                adapter.search(self.queries[0], 5, ef)
                self.assertEqual(adapter._index.hnsw.efSearch, ef)
            self.assertEqual(adapter._index.hnsw.efConstruction, 40)
            adapter.close()
            adapter.build(self.base, 8, 40, 1)                 # a new index must get the same ef set again
            adapter.search(self.queries[0], 5, 77)
            self.assertEqual(adapter._index.hnsw.efSearch, 77)
            adapter.close()
        if installed("hnswlib"):
            adapter = HnswlibAdapter()
            adapter.build(self.base, 8, 40, 1)
            for ef in (30, 77):
                adapter.search(self.queries[0], 5, ef)
                self.assertEqual(adapter._index.ef, ef)
            adapter.close()
            adapter.build(self.base, 8, 40, 1)
            adapter.search(self.queries[0], 5, 77)
            self.assertEqual(adapter._index.ef, 77)
            adapter.close()

    @unittest.skipUnless(installed("faiss"), "faiss-cpu is not installed")
    def test_faiss_runs_on_one_thread_and_with_our_m(self):
        import faiss
        adapter = FaissAdapter()
        adapter.build(self.base, 8, 40, 1)
        self.assertEqual(faiss.omp_get_max_threads(), 1)
        self.assertEqual(adapter._index.hnsw.nb_neighbors(1), 8)           # m neighbours above the bottom layer
        self.assertEqual(adapter._index.hnsw.nb_neighbors(0), 16)          # 2*m at the bottom, as in our index
        self.assertEqual(adapter._index.ntotal, 200)
        adapter.close()

    @unittest.skipUnless(installed("hnswlib"), "hnswlib is not installed")
    def test_hnswlib_runs_on_one_thread_and_with_our_settings(self):
        adapter = HnswlibAdapter()
        adapter.build(self.base, 8, 40, 1)
        index = adapter._index
        self.assertEqual(index.num_threads, 1)
        self.assertEqual((index.M, index.ef_construction, index.element_count), (8, 40, 200))
        adapter.close()

    @unittest.skipUnless(installed("faiss"), "faiss-cpu is not installed")
    def test_faiss_pads_short_answers_with_minus_one_and_we_drop_them(self):
        adapter = FaissAdapter()
        adapter.build(self.base[:3], 4, 20, 0)
        result = adapter.search(self.queries[0], 5, 10)       # only 3 vectors exist, 5 were asked for
        self.assertEqual(len(result), 3)
        self.assertTrue(all(i >= 0 for i, _ in result))
        adapter.close()

    def test_closing_twice_and_building_again(self):
        for name, make in real_adapters(self.lib):
            adapter = make()
            adapter.build(self.base, 8, 40, 1)
            adapter.close()
            adapter.close()                                       # a second close does nothing
            adapter.build(self.base, 8, 40, 1)                    # and the adapter can be used again
            self.assertEqual(len(adapter.search(self.queries[0], 5, 20)), 5, msg=name)
            adapter.close()

    def test_our_build_works_without_a_progress_function(self):
        adapter = OursAdapter(library=self.lib)
        with mock.patch.object(ac, "PROGRESS_EVERY", 80):
            adapter.build(self.base, 8, 40, 1)               # progress=None must not be called
        self.assertEqual(len(adapter.search(self.queries[0], 5, 20)), 5)
        adapter.close()

    def test_our_search_passes_k_and_ef_separately(self):
        class Spy:
            calls = []

            def search(self, query, k, ef):
                self.calls.append((query, k, ef))
                return "answer"

        adapter = OursAdapter()
        adapter._index = Spy()
        self.assertEqual(adapter.search("the query", 7, 33), "answer")
        self.assertEqual(Spy.calls, [("the query", 7, 33)])

    def test_our_build_reports_progress(self):
        lines = []
        adapter = OursAdapter(library=self.lib)
        with mock.patch.object(ac, "PROGRESS_EVERY", 80):
            adapter.build(self.base, 8, 40, 1, progress=lines.append)
        adapter.close()
        self.assertEqual(len(lines), 2)
        self.assertIn("ours: built 80 of 200 vectors", lines[0])
        self.assertIn("ours: built 160 of 200 vectors", lines[1])

    def test_versions(self):
        self.assertIsNone(OursAdapter(library=self.lib).version())
        if installed("faiss"):
            self.assertEqual(FaissAdapter().version(), importlib.metadata.version("faiss-cpu"))
        if installed("hnswlib"):
            self.assertEqual(HnswlibAdapter().version(), importlib.metadata.version("hnswlib"))


class CommandLineTests(RealLibraryCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        rng = np.random.default_rng(5)
        self.base = rng.integers(0, 256, size=(400, 8)).astype(np.float32)
        self.queries = rng.integers(0, 256, size=(30, 8)).astype(np.float32)
        write_fvecs(self.dir / "sift_base.fvecs", self.base)
        write_fvecs(self.dir / "sift_query.fvecs", self.queries)
        for target in ("paper_search.ann_compare.load", "paper_search.hnsw_native.load"):
            patcher = mock.patch(target, return_value=self.lib)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_cli(self, *args):
        out = io.StringIO()
        code = main(["--data", str(self.dir), "--out", str(self.dir / "out" / "r.json"), "--ef", "10,400",
                     "--m", "8", "--ef-construction", "40", *args], out=out)
        return code, out.getvalue()

    def report(self):
        return json.loads((self.dir / "out" / "r.json").read_text(encoding="utf-8"))

    def test_a_full_run_with_every_installed_library(self):
        code, text = self.run_cli()
        self.assertEqual(code, 0)
        report = self.report()
        expected = [name for name in ("ours", "faiss", "hnswlib") if name == "ours" or installed(name)]   # the documented order
        self.assertEqual(list(report["libraries"]), expected)
        self.assertIn("400 base vectors, 30 queries, length 8; computing exact neighbours", text)
        for name, result in report["libraries"].items():
            self.assertEqual([p["ef"] for p in result["points"]], [10, 400], msg=name)
            self.assertGreaterEqual(result["points"][-1]["recall"], 0.99, msg=name)       # ef = 400 vectors: nearly exact
            self.assertGreater(result["build"]["seconds"], 0, msg=name)
        self.assertEqual(report["system"]["native_abi_version"], 2)
        self.assertEqual(set(report["system"]["libraries"]), set(expected))
        self.assertEqual((self.dir / "out" / "r.md").read_text(encoding="utf-8").strip(), format_comparison(report))
        self.assertIn(format_comparison(report), text)
        missing = {name for name in ("faiss", "hnswlib") if not installed(name)}          # skipped, and said so
        self.assertEqual(set(report.get("skipped", {})), missing)
        self.assertEqual("skipped" in report, bool(missing))                                # no empty entry when nothing is skipped
        for name in missing:
            self.assertIn(f"skipping {name}: not installed", text)

    def test_only_ours(self):
        code, _ = self.run_cli("--libs", "ours", "--seed", "3")
        self.assertEqual(code, 0)
        report = self.report()
        self.assertEqual(list(report["libraries"]), ["ours"])
        self.assertEqual(report["settings"]["seed"], 3)
        self.assertEqual((report["settings"]["m"], report["settings"]["ef_construction"]), (8, 40))

    def test_a_library_that_is_not_installed_is_skipped_and_said_so(self):
        with mock.patch.dict("sys.modules", {"faiss": None}):                 # makes `import faiss` fail
            code, text = self.run_cli()
        self.assertEqual(code, 0)
        report = self.report()
        self.assertNotIn("faiss", report["libraries"])
        self.assertEqual(report["skipped"]["faiss"], "not installed; pip install faiss-cpu")
        self.assertIn("skipping faiss: not installed (pip install faiss-cpu)", text)
        self.assertIn("not compared: faiss (not installed; pip install faiss-cpu)",
                      (self.dir / "out" / "r.md").read_text(encoding="utf-8"))

    def test_asking_for_a_missing_library_is_an_error(self):
        with mock.patch.dict("sys.modules", {"faiss": None}), contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit):
                self.run_cli("--libs", "ours,faiss")
        self.assertIn("faiss is not installed (pip install faiss-cpu)", errors.getvalue())
        self.assertFalse((self.dir / "out" / "r.json").exists())
        with mock.patch.dict("sys.modules", {"hnswlib": None}), contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit):
                self.run_cli("--libs", "ours,hnswlib")
        self.assertIn("hnswlib is not installed (pip install hnswlib)", errors.getvalue())

    def test_ours_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit):
                self.run_cli("--libs", "faiss")
        self.assertIn("include 'ours'", errors.getvalue())

    def test_a_ground_truth_file_is_used_and_checked(self):
        ids, _ = exact_knn(self.base, self.queries, 10)
        write_ivecs(self.dir / "sift_groundtruth.ivecs", ids)
        code, text = self.run_cli("--libs", "ours")
        self.assertEqual(code, 0)
        self.assertIn("using the ground-truth file (checked against an exact search)", text)
        write_ivecs(self.dir / "sift_groundtruth.ivecs", ids[::-1])           # answers for other queries
        (self.dir / "out" / "r.json").unlink()
        with self.assertRaises(ValueError) as caught:
            self.run_cli("--libs", "ours")
        self.assertIn("does not belong", str(caught.exception))
        self.assertFalse((self.dir / "out" / "r.json").exists())

    def test_a_subset_ignores_the_ground_truth_file(self):
        ids, _ = exact_knn(self.base, self.queries, 10)
        write_ivecs(self.dir / "sift_groundtruth.ivecs", ids)
        code, text = self.run_cli("--libs", "ours", "--n", "150", "--queries", "10")
        self.assertEqual(code, 0)
        self.assertIn("150 base vectors, 10 queries", text)
        self.assertIn("computing exact neighbours", text)
        self.assertEqual(self.report()["data"], {"base_vectors": 150, "queries": 10, "dim": 8})

    def test_ef_below_k_is_refused_before_building(self):
        with self.assertRaises(ValueError) as caught:
            self.run_cli("--libs", "ours", "--ef", "5,50")
        self.assertIn("at least k = 10", str(caught.exception))
        self.assertFalse((self.dir / "out" / "r.json").exists())

    def test_missing_files(self):
        (self.dir / "sift_query.fvecs").unlink()
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit):
                self.run_cli()
        self.assertIn("sift_query.fvecs was not found", errors.getvalue())
        write_fvecs(self.dir / "sift_query.fvecs", np.zeros((3, 5), dtype=np.float32))
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit):
                self.run_cli()
        self.assertIn("different vector lengths", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
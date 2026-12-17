import ctypes
import itertools
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from paper_search.build_native import BuildError, build, find_compiler
from paper_search.hnsw_native import NativeHnsw, NativeIndexError
from paper_search.hnsw_toy import HNSWIndex
from paper_search.native import NativeLibraryError, load


def compiler_available():
    try:
        find_compiler()
        return True
    except BuildError:
        return False


@unittest.skipUnless(compiler_available(), "no C++ compiler on this computer")
class NativeCase(unittest.TestCase):
    """Builds the C++ library once for the whole class."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows cannot delete a loaded DLL
        cls.addClassCleanup(cls.folder.cleanup)
        cls.lib = load(build(cls.folder.name))

    def make(self, dim=2, **settings):
        index = NativeHnsw(dim, library=self.lib, **settings)
        self.addCleanup(index.close)
        return index


class BasicsTests(NativeCase):
    def test_hand_checked_line_graph(self):
        # the same four points, settings and expectations as buildLine() in hnsw_tests.cpp, worked out by hand
        index = self.make(1, m=2, ef_construction=4, metric="l2")
        for x in (0.0, 1.0, 2.0, 3.0):
            self.assertEqual(index.add([x], forced_level=0), int(x))
        self.assertEqual([index.neighbours(i, 0) for i in range(4)], [[1, 2], [0, 2, 3], [1, 0, 3], [2, 1]])
        self.assertEqual(len(index), 4)
        self.assertEqual((index.entry, index.max_level, index.distance_count), (0, 0, 9))
        self.assertEqual(index.layer_sizes(), [4])
        before = index.distance_count
        self.assertEqual(index.search([2.5], k=2, ef=4), [(2, 0.25), (3, 0.25)])
        self.assertEqual(index.distance_count - before, 4)
        self.assertIsNone(index.check_invariants())

    def test_hand_checked_layers(self):
        index = self.make(1, m=2, ef_construction=4, metric="l2")
        for x, level in ((0, 1), (10, 0), (5, 1), (20, 2)):
            index.add([x], forced_level=level)
        self.assertEqual((index.entry, index.max_level), (3, 2))
        self.assertEqual(index.layer_sizes(), [4, 3, 1])
        self.assertEqual([index.level_of(i) for i in range(4)], [1, 0, 1, 2])
        self.assertEqual(index.neighbours(0, 1), [2, 3])
        self.assertEqual(index.neighbours(3, 2), [])
        before = index.distance_count
        self.assertEqual(index.search([8], k=2, ef=4), [(1, 4.0), (2, 9.0)])
        self.assertEqual(index.distance_count - before, 8)

    def test_empty_index(self):
        index = self.make(3, metric="l2")
        self.assertEqual(len(index), 0)
        self.assertIsNone(index.entry)
        self.assertEqual(index.max_level, -1)
        self.assertEqual(index.layer_sizes(), [])
        self.assertEqual(index.search([1, 2, 3]), [])
        self.assertEqual(index.distance_count, 0)
        self.assertIsNone(index.check_invariants())
        with self.assertRaises(ValueError):
            index.search([1, float("nan"), 3])  # a bad query is still reported on an empty index

    def test_k_larger_than_the_index_returns_everything(self):
        index = self.make(1, m=2, ef_construction=4, metric="l2")
        for x in (0.0, 1.0, 2.0):
            index.add([x], forced_level=0)
        result = index.search([0.0], k=1000, ef=1)
        self.assertEqual([n for n, _ in result], [0, 1, 2])
        self.assertEqual(len(index.search([0.0], k=2, ef=1)), 2)

    def test_search_results_are_python_numbers(self):
        index = self.make(2, metric="l2")
        index.add([1, 2])
        (node, distance), = index.search([0, 0], k=1)
        self.assertIs(type(node), int)
        self.assertIs(type(distance), float)
        self.assertEqual((node, distance), (0, 5.0))

    def test_build_from_a_matrix_and_input_types(self):
        matrix = np.random.default_rng(0).integers(0, 9, size=(40, 4)).astype(np.float32)
        with NativeHnsw.build(matrix, m=4, ef_construction=16, metric="l2", library=self.lib) as index:
            self.assertEqual((len(index), index.dim), (40, 4))
            first = index.search(matrix[3], k=5, ef=20)
            self.assertEqual(first[0], (3, 0.0))
            # lists, float64 arrays and non-contiguous views all give the same answer
            self.assertEqual(index.search(matrix[3].tolist(), k=5, ef=20), first)
            self.assertEqual(index.search(matrix[3].astype(np.float64), k=5, ef=20), first)
            wide = np.zeros(8, dtype=np.float32)
            wide[::2] = matrix[3]
            self.assertFalse(wide[::2].flags["C_CONTIGUOUS"])
            self.assertEqual(index.search(wide[::2], k=5, ef=20), first)
            self.assertEqual(index.search(matrix[3], k=5, ef=np.int64(20)), first)
        with self.assertRaises(ValueError):
            NativeHnsw.build(np.zeros(5), library=self.lib)
        with self.assertRaises(ValueError):
            NativeHnsw.build(np.zeros((3, 0)), library=self.lib)

    def test_build_that_fails_part_way_frees_the_index(self):
        matrix = np.ones((3, 2), dtype=np.float32)  # not unit length, so a cosine build fails on the first row
        created = []
        real_init = NativeHnsw.__init__

        def spy(self, *args, **kwargs):
            real_init(self, *args, **kwargs)
            created.append(self)

        with mock.patch.object(NativeHnsw, "__init__", spy):
            with self.assertRaises(ValueError):
                NativeHnsw.build(matrix, metric="cosine", library=self.lib)
        self.assertEqual(len(created), 1)
        self.assertIsNone(created[0]._handle)  # closed

    def test_same_seed_same_graph(self):
        matrix = np.random.default_rng(1).integers(0, 6, size=(80, 3)).astype(np.float32)
        a = NativeHnsw.build(matrix, m=4, ef_construction=12, metric="l2", seed=5, library=self.lib)
        b = NativeHnsw.build(matrix, m=4, ef_construction=12, metric="l2", seed=5, library=self.lib)
        c = NativeHnsw.build(matrix, m=4, ef_construction=12, metric="l2", seed=6, library=self.lib)
        for index in (a, b, c):
            self.addCleanup(index.close)
        graph = lambda i: [[i.neighbours(n, layer) for layer in range(i.level_of(n) + 1)] for n in range(len(i))]  # noqa: E731
        self.assertEqual(graph(a), graph(b))
        self.assertEqual(a.distance_count, b.distance_count)
        self.assertNotEqual(graph(a), graph(c))

    def test_random_layers_and_invariants(self):
        matrix = np.random.default_rng(2).normal(size=(300, 8)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        with NativeHnsw.build(matrix, m=6, ef_construction=30, metric="cosine", library=self.lib) as index:
            index.check_invariants()
            sizes = index.layer_sizes()
            self.assertEqual(sizes[0], 300)
            self.assertEqual(sizes, sorted(sizes, reverse=True))
            self.assertEqual(index.level_of(index.entry), index.max_level)
            self.assertEqual(index.search(matrix[7], k=1, ef=50)[0][0], 7)

    def test_recall_against_brute_force(self):
        rng = np.random.default_rng(3)
        matrix = rng.normal(size=(1500, 16)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        queries = rng.normal(size=(60, 16)).astype(np.float32)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        with NativeHnsw.build(matrix, m=16, ef_construction=100, metric="cosine", library=self.lib) as index:
            good = 0
            for q in queries:
                found = {n for n, _ in index.search(q, k=10, ef=80)}
                good += len(found & set(np.argsort(1.0 - matrix @ q)[:10].tolist()))
            self.assertGreaterEqual(good / (10 * len(queries)), 0.97)


class ValidationTests(NativeCase):
    def test_settings(self):
        bad_settings = [
            dict(dim=0), dict(dim=-1), dict(dim=2.0), dict(dim=True), dict(dim="3"), dict(dim=2**31),
            dict(dim=2, m=1), dict(dim=2, m=True), dict(dim=2, m=2**31), dict(dim=2, m=1.5),
            dict(dim=2, ef_construction=0), dict(dim=2, ef_construction=2**31),
            dict(dim=2, metric="dot"), dict(dim=2, metric=1), dict(dim=2, metric=None),
            dict(dim=2, seed=-1), dict(dim=2, seed=2**64), dict(dim=2, seed=1.0), dict(dim=2, seed=True),
            dict(dim=2, m=16, ef_construction=15),  # ef_construction below m: refused by C++
        ]
        for settings in bad_settings:
            with self.assertRaises(ValueError, msg=settings):
                NativeHnsw(library=self.lib, **settings)
        # the extremes that are allowed
        for settings in (dict(dim=1, m=2, ef_construction=2), dict(dim=2, seed=2**64 - 1), dict(dim=2, seed=np.uint64(5))):
            self.make(**settings)

    def test_python_range_messages_name_the_allowed_range(self):
        # C++ refuses these too, but the Python check comes first and says what the range is
        for settings, expected in ((dict(dim=0), "from 1 to"), (dict(dim=2, m=1), "from 2 to"),
                                   (dict(dim=2, ef_construction=0), "from 1 to")):
            with self.assertRaises(ValueError) as caught:
                NativeHnsw(library=self.lib, **settings)
            self.assertIn(expected, str(caught.exception), msg=settings)

    def test_the_largest_32_bit_numbers_are_accepted(self):
        index = self.make(1, m=2, ef_construction=4, metric="l2")
        for x in (0.0, 1.0, 2.0):
            index.add([x], forced_level=0)
        big = 2**31 - 1
        # a huge k must not make Python allocate a huge result buffer: it is capped at the number of nodes
        self.assertEqual([n for n, _ in index.search([0.0], k=big, ef=4)], [0, 1, 2])
        self.assertEqual(len(index.search([0.0], k=2, ef=big)), 2)

    def test_cxx_messages_reach_python(self):
        with self.assertRaises(ValueError) as caught:
            NativeHnsw(2, m=16, ef_construction=15, library=self.lib)
        self.assertIn("ef_construction must be at least m", str(caught.exception))

    def test_vectors(self):
        index = self.make(3, metric="l2")
        for bad in ([1, 2], [1, 2, 3, 4], [[1, 2, 3]], [], 5.0, [1, 2, "x"]):
            with self.assertRaises((ValueError, TypeError), msg=bad):
                index.add(bad)
        with self.assertRaises(ValueError) as caught:
            index.add([])
        self.assertIn("non-empty", str(caught.exception))
        for bad in ([1, float("nan"), 3], [float("inf"), 1, 1], [1, 1, -float("inf")]):
            with self.assertRaises(ValueError) as caught:
                index.add(bad)
            self.assertIn("NaN or infinity", str(caught.exception))
            with self.assertRaises(ValueError):
                index.search(bad)
        self.assertEqual(len(index), 0)  # nothing was added by the failed calls
        cosine = self.make(2, metric="cosine")
        with self.assertRaises(ValueError) as caught:
            cosine.add([1.0, 1.0])
        self.assertIn("length 1", str(caught.exception))
        with self.assertRaises(ValueError):
            cosine.add([0.0, 0.0])
        cosine.add([0.6, 0.8])
        with self.assertRaises(ValueError):
            cosine.search([1.0, 1.0])
        self.assertEqual(len(cosine), 1)

    def test_k_ef_and_forced_level(self):
        index = self.make(2, metric="l2")
        index.add([1, 2])
        for k in (0, -1, True, 1.5, "2", 2**31, None):
            with self.assertRaises(ValueError, msg=k):
                index.search([0, 0], k=k)
        for ef in (0, -1, True, 1.5, 2**31, None):
            with self.assertRaises(ValueError, msg=ef):
                index.search([0, 0], ef=ef)
        for level in (-2, 65, 2**40, 1.0, True, "0", None):
            with self.assertRaises(ValueError, msg=level):
                index.add([1, 2], forced_level=level)
        self.assertEqual(len(index), 1)
        index.add([1, 2], forced_level=64)
        self.assertEqual(index.max_level, 64)
        self.assertEqual(len(index.layer_sizes()), 65)

    def test_node_and_layer_arguments(self):
        index = self.make(1, m=2, ef_construction=4, metric="l2")
        index.add([0.0], forced_level=0)
        for node in (-1, 1, 2**31):
            with self.assertRaises(ValueError):
                index.level_of(node)
            with self.assertRaises(ValueError):
                index.neighbours(node, 0)
        for layer in (-1, 1, 2**31):
            with self.assertRaises(ValueError):
                index.neighbours(0, layer)
        for bad in (1.5, 0.0, True, "0", None):
            with self.assertRaises(ValueError, msg=bad):
                index.level_of(bad)
            with self.assertRaises(ValueError, msg=bad):
                index.neighbours(bad, 0)
            with self.assertRaises(ValueError, msg=bad):
                index.neighbours(0, bad)
        self.assertEqual(index.level_of(np.int64(0)), 0)
        self.assertEqual(index.neighbours(np.int32(0), np.int32(0)), [])


class LifetimeAndErrorTests(NativeCase):
    def test_closed_index_refuses_everything(self):
        index = NativeHnsw(2, metric="l2", library=self.lib)
        index.add([1, 2])
        index.close()
        index.close()  # twice is fine
        calls = [lambda: index.add([1, 2]), lambda: index.search([1, 2]), lambda: len(index), lambda: index.entry,
                 lambda: index.max_level, lambda: index.distance_count, lambda: index.level_of(0),
                 lambda: index.neighbours(0, 0), lambda: index.layer_sizes(), lambda: index.check_invariants()]
        for call in calls:
            with self.assertRaises(ValueError) as caught:
                call()
            self.assertIn("closed", str(caught.exception))

    def test_destroy_is_called_exactly_once(self):
        index = NativeHnsw(2, metric="l2", library=self.lib)
        real = index._fn_destroy
        calls = []
        index._fn_destroy = lambda handle: (calls.append(handle), real(handle))
        index.close()
        index.close()
        del index
        self.assertEqual(len(calls), 1)

    def test_garbage_collection_frees_the_index(self):
        index = NativeHnsw(2, metric="l2", library=self.lib)
        real = index._fn_destroy
        calls = []
        index._fn_destroy = lambda handle: (calls.append(handle), real(handle))
        del index
        import gc
        gc.collect()
        self.assertEqual(len(calls), 1)

    def test_context_manager_closes(self):
        with NativeHnsw(2, metric="l2", library=self.lib) as index:
            index.add([1, 2])
        with self.assertRaises(ValueError):
            len(index)

    def test_failed_construction_leaves_nothing_to_free(self):
        for settings in (dict(dim=0), dict(dim=2, metric="nope"), dict(dim=2, m=16, ef_construction=15)):
            with self.assertRaises(ValueError):
                NativeHnsw(library=self.lib, **settings)
        import gc
        gc.collect()  # __del__ of the half-built objects must not raise

    def test_every_function_is_declared_to_ctypes(self):
        # undeclared arguments would be passed as 32-bit ints and cut a 64-bit pointer in half
        index = self.make(2, metric="l2")
        raw = index._fn_create  # all of them share the same loaded library object
        for name in ("create", "add", "search", "stats", "level_of", "neighbours", "layer_sizes", "check", "destroy"):
            function = getattr(index, f"_fn_{name}")
            self.assertIsNotNone(function.argtypes, name)
            self.assertGreater(len(function.argtypes), 0, name)
            self.assertIs(function.restype, None if name == "destroy" else ctypes.c_int, name)
            if name != "create":
                self.assertIs(function.argtypes[0], ctypes.c_void_p, name)
        self.assertIs(raw.argtypes[5]._type_, ctypes.c_void_p)  # create(..., void** out_handle, ...)

    def test_success_without_an_index_is_refused(self):
        fake_library = SimpleNamespace(_library=SimpleNamespace(**{
            name: getattr(self.lib._library, name) for name in dir(self.lib._library) if name.startswith("ps_hnsw_")}))
        fake_library._library.ps_hnsw_create = lambda *args: 0  # says OK, hands back no handle
        with self.assertRaises(NativeIndexError) as caught:
            NativeHnsw(2, library=fake_library)
        self.assertIn("no index", str(caught.exception))

    def test_check_invariants_reports_what_cxx_wrote(self):
        index = self.make(1, metric="l2")
        index.add([0.0])

        def broken(handle, message, capacity, code=3):
            message.value = b"layer 0 has a one-way link"
            return code

        index._fn_check = broken
        with self.assertRaises(ValueError) as caught:
            index.check_invariants()
        self.assertEqual(str(caught.exception), "layer 0 has a one-way link")
        index._fn_check = lambda handle, message, capacity: (setattr(message, "value", b"a problem"), 0)[1]
        with self.assertRaises(ValueError) as caught:  # also reported when the code is OK but a message came back
            index.check_invariants()
        self.assertEqual(str(caught.exception), "a problem")
        index._fn_check = lambda handle, message, capacity: 0
        self.assertIsNone(index.check_invariants())

    def test_search_reads_the_size_and_searches_without_letting_an_add_in_between(self):
        index = self.make(1, m=2, ef_construction=4, metric="l2")
        index.add([0.0], forced_level=0)
        real_stats = index._stats
        state = {}

        def spy():
            result = real_stats()  # the size has been read; the search call has not started yet
            if "thread" not in state:
                state["thread"] = threading.Thread(target=lambda: index.add([1.0], forced_level=0))
                state["thread"].start()
                state["thread"].join(0.3)
                state["alive_inside_search"] = state["thread"].is_alive()
            return result

        index._stats = spy
        index.search([0.0], k=5, ef=4)
        state["thread"].join(5)
        self.assertTrue(state["alive_inside_search"], "another thread added a node in the middle of a search")
        index._stats = real_stats
        self.assertEqual(len(index), 2)

    def test_a_library_without_the_hnsw_functions_is_refused(self):
        old_style = SimpleNamespace(_library=SimpleNamespace())
        with self.assertRaises(NativeLibraryError) as caught:
            NativeHnsw(2, library=old_style)
        self.assertIn("build_native", str(caught.exception))
        with self.assertRaises(NativeLibraryError):
            NativeHnsw(2, library=SimpleNamespace())  # not even a library

    def test_a_bad_argument_from_cxx_does_not_break_the_index(self):
        index = self.make(1, metric="l2")
        index.add([0.0])
        index._fn_add = lambda *args: self._fake_failure(index, 3, b"bad value", args)
        with self.assertRaises(ValueError) as caught:
            index.add([1.0])
        self.assertEqual(str(caught.exception), "bad value")
        index.search([0.0])  # still usable

    def test_out_of_memory_while_adding_makes_the_index_unusable(self):
        for code, message in ((4, b"out of memory"), (5, b"unexpected")):
            index = self.make(1, metric="l2")
            index.add([0.0])
            real_add = index._fn_add
            index._fn_add = lambda *args, c=code, m=message: self._fake_failure(index, c, m, args)
            with self.assertRaises(NativeIndexError) as caught:
                index.add([1.0])
            self.assertEqual(str(caught.exception), message.decode())
            for call in (lambda: index.add([2.0]), lambda: index.search([0.0]), lambda: len(index),
                         lambda: index.check_invariants(), lambda: index.layer_sizes()):
                with self.assertRaises(NativeIndexError) as again:
                    call()
                self.assertIn("unusable", str(again.exception))
            index._fn_add = real_add
            index.close()  # closing still works and frees the memory
            with self.assertRaises(ValueError):
                index.search([0.0])

    def test_failure_while_searching_does_not_break_the_index(self):
        index = self.make(1, metric="l2")
        index.add([0.0])
        index._fn_search = lambda *args: self._fake_failure(index, 4, b"out of memory", args)
        with self.assertRaises(NativeIndexError):
            index.search([0.0])
        index._fn_search = self.lib._library.ps_hnsw_search
        self.assertEqual(index.search([0.0])[0][0], 0)  # a failed search changed nothing

    def test_a_failure_without_a_message_still_says_something(self):
        index = self.make(1, metric="l2")
        index.add([0.0])
        index._fn_search = lambda *args: 5
        with self.assertRaises(NativeIndexError) as caught:
            index.search([0.0])
        self.assertIn("code 5", str(caught.exception))

    @staticmethod
    def _fake_failure(index, code, message, args):
        index._error.value = message  # what the C++ side would have written
        return code

    def test_every_call_holds_the_lock(self):
        index = self.make(1, m=2, ef_construction=4, metric="l2")
        index.add([0.0], forced_level=0)
        index.add([1.0], forced_level=0)
        seen = []

        def held_by_us():
            result = []
            thread = threading.Thread(target=lambda: result.append(index._lock.acquire(blocking=False)))
            thread.start()
            thread.join()
            if result[0]:
                index._lock.release()
            return not result[0]

        for name in ("_fn_add", "_fn_search", "_fn_stats", "_fn_level_of", "_fn_neighbours", "_fn_layer_sizes",
                     "_fn_check"):
            real = getattr(index, name)

            def spy(*args, name=name, real=real):
                seen.append((name, held_by_us()))
                return real(*args)

            setattr(index, name, spy)
        index.add([2.0], forced_level=0)
        index.search([0.0])
        len(index)
        index.level_of(0)
        index.neighbours(0, 0)
        index.layer_sizes()
        index.check_invariants()
        self.assertEqual({name for name, _ in seen},
                         {"_fn_add", "_fn_search", "_fn_stats", "_fn_level_of", "_fn_neighbours", "_fn_layer_sizes", "_fn_check"})
        self.assertTrue(all(held for _, held in seen), seen)

    def test_close_waits_for_a_running_call(self):
        index = NativeHnsw(1, metric="l2", library=self.lib)
        index.add([0.0])
        inside, release = threading.Event(), threading.Event()
        real = index._fn_search

        def slow(*args):
            inside.set()
            release.wait(5)
            return real(*args)

        index._fn_search = slow
        results = []
        worker = threading.Thread(target=lambda: results.append(index.search([0.0])))
        worker.start()
        self.assertTrue(inside.wait(5))
        closer = threading.Thread(target=index.close)
        closer.start()
        closer.join(0.2)
        self.assertTrue(closer.is_alive())   # close() is waiting for the search to finish
        release.set()
        worker.join(5)
        closer.join(5)
        self.assertEqual(results, [[(0, 0.0)]])
        self.assertIsNone(index._handle)

    def test_threads_hammering_one_index_get_correct_answers(self):
        matrix = np.random.default_rng(4).integers(0, 10, size=(200, 4)).astype(np.float32)
        with NativeHnsw.build(matrix, m=6, ef_construction=24, metric="l2", library=self.lib) as index:
            queries = matrix[:30]
            expected = [index.search(q, k=5, ef=20) for q in queries]
            problems = []

            def work():
                for _ in range(20):
                    for q, want in zip(queries, expected):
                        if index.search(q, k=5, ef=20) != want:
                            problems.append(q)

            threads = [threading.Thread(target=work) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(problems, [])


# ---- the C++ index against the Python toy -----------------------------------------------------------

def unit_cube_vectors():
    """Unit vectors whose arithmetic is exact in floating point: all (+-0.5)^4 and all +-e_i in 4-D."""
    halves = [list(signs) for signs in itertools.product((0.5, -0.5), repeat=4)]
    axes = []
    for i in range(4):
        for sign in (1.0, -1.0):
            axis = [0.0] * 4
            axis[i] = sign
            axes.append(axis)
    return np.array(halves + axes, dtype=np.float32)


class AgainstTheToyTests(NativeCase):
    """Build the same graph in Python (hnsw_toy) and in C++ and demand that nothing differs.

    The data are small whole numbers (or exact unit vectors), so every distance is computed without
    rounding in both languages and any difference is a difference in the algorithm. Whole-number data has
    many exact ties, which is the hard case: it checks that ties are settled the same way everywhere.
    The toy chooses the layers; the C++ index is told to use the same ones.
    """

    def compare(self, points, m, ef_construction, metric, seed, queries, searches=((5, 10), (10, 3), (1, 1), (7, 64)),
                tamper=None):
        # `tamper`, if given, changes the layers handed to C++ (used to prove the comparison can fail)
        points = np.asarray(points, dtype=np.float32)
        toy = HNSWIndex(m=m, ef_construction=ef_construction, metric=metric, seed=seed)
        for point in points:
            toy.add(point)
        native = self.make(points.shape[1], m=m, ef_construction=ef_construction, metric=metric, seed=seed)
        levels = list(toy.levels)
        if tamper is not None:
            tamper(levels)
        for point, level in zip(points, levels):
            native.add(point, forced_level=level)

        count = len(points)
        self.assertEqual(len(native), len(toy))
        self.assertEqual(native.entry, toy.entry)
        self.assertEqual(native.max_level, toy.max_level)
        self.assertEqual(native.layer_sizes(), toy.layer_sizes())
        for node in range(count):
            self.assertEqual(native.level_of(node), toy.levels[node], msg=f"level of node {node}")
            for layer in range(toy.levels[node] + 1):
                self.assertEqual(native.neighbours(node, layer), toy.links[node][layer], msg=f"links of node {node} on layer {layer}")
        self.assertEqual(native.distance_count, toy.distance_count)  # the same number of distances while building
        native.check_invariants()

        for query in queries:
            for k, ef in tuple(searches) + ((count + 5, 20),):  # also k larger than the index
                toy_before, native_before = toy.distance_count, native.distance_count
                self.assertEqual(native.search(query, k=k, ef=ef), toy.search(query, k=k, ef=ef), msg=(query, k, ef))
                self.assertEqual(native.distance_count - native_before, toy.distance_count - toy_before, msg=(query, k, ef))
        return native

    def test_whole_number_grid_in_2d(self):
        rng = np.random.default_rng(10)
        points = rng.integers(0, 13, size=(120, 2))
        queries = rng.integers(-2, 16, size=(15, 2))
        self.compare(points, m=3, ef_construction=8, metric="l2", seed=0, queries=queries)

    def test_whole_numbers_in_5d(self):
        rng = np.random.default_rng(11)
        points = rng.integers(0, 5, size=(200, 5))
        queries = rng.integers(0, 5, size=(12, 5))
        self.compare(points, m=4, ef_construction=16, metric="l2", seed=3, queries=queries)

    def test_whole_numbers_with_negatives_in_8d(self):
        rng = np.random.default_rng(12)
        points = rng.integers(-3, 4, size=(150, 8))
        queries = rng.integers(-4, 5, size=(10, 8))
        self.compare(points, m=6, ef_construction=20, metric="l2", seed=7, queries=queries)

    def test_the_smallest_settings(self):
        rng = np.random.default_rng(13)
        points = rng.integers(0, 10, size=(100, 3))
        queries = rng.integers(0, 10, size=(8, 3))
        self.compare(points, m=2, ef_construction=2, metric="l2", seed=1, queries=queries)

    def test_default_sized_settings(self):
        rng = np.random.default_rng(14)
        points = rng.integers(0, 7, size=(80, 3))  # fewer points than ef_construction
        queries = rng.integers(0, 7, size=(8, 3))
        self.compare(points, m=16, ef_construction=200, metric="l2", seed=2, queries=queries)

    def test_cosine_on_exact_unit_vectors(self):
        pool = unit_cube_vectors()
        rng = np.random.default_rng(15)
        points = pool[rng.integers(0, len(pool), size=100)]
        queries = pool[rng.integers(0, len(pool), size=12)]
        self.compare(points, m=3, ef_construction=10, metric="cosine", seed=4, queries=queries)
        points = pool[rng.integers(0, len(pool), size=60)]
        self.compare(points, m=8, ef_construction=30, metric="cosine", seed=5, queries=queries)

    def test_many_identical_vectors(self):
        points = np.tile(np.array([[1.0, 2.0, 3.0]]), (50, 1))
        native = self.compare(points, m=4, ef_construction=16, metric="l2", seed=0, queries=[[1, 2, 3], [0, 0, 0]])
        # the known limitation, identical in both: asking for all 50 copies finds only a few of them
        reachable = len(native.search([1, 2, 3], k=50, ef=64))
        self.assertTrue(1 <= reachable < 50, reachable)

    def test_one_dimensional_line(self):
        points = np.arange(60).reshape(-1, 1)
        queries = [[x + 0.5] for x in (0, 10, 30, 58)]
        self.compare(points, m=2, ef_construction=4, metric="l2", seed=9, queries=queries)

    def test_the_comparison_notices_a_difference(self):
        """A guard against a comparison that cannot fail: change one node's layer and it must object."""
        rng = np.random.default_rng(16)
        points = rng.integers(0, 13, size=(60, 2))
        queries = rng.integers(0, 13, size=(3, 2))
        self.compare(points, m=3, ef_construction=8, metric="l2", seed=0, queries=queries)  # untouched: fine
        for node in (0, 5, 30):
            def tamper(levels, node=node):
                levels[node] += 1
            with self.assertRaises(AssertionError, msg=node):
                self.compare(points, m=3, ef_construction=8, metric="l2", seed=0, queries=queries, tamper=tamper)


if __name__ == "__main__":
    unittest.main()
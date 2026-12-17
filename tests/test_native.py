import ctypes
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from paper_search import native as native_module
from paper_search.build_native import BuildError, build, find_compiler, library_filename
from paper_search.native import EXPECTED_ABI_VERSION, NativeLibrary, NativeLibraryError, load


def compiler_available():
    try:
        find_compiler()
        return True
    except BuildError:
        return False


@unittest.skipUnless(compiler_available(), "no C++ compiler on this computer")
class NativeFunctionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # On Windows a loaded DLL cannot be deleted, so cleaning up the temporary folder may fail;
        # that is harmless (the operating system clears the temp folder later), so ignore it.
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = build(cls.folder.name)
        cls.native = load(cls.path)

    def test_abi_version(self):
        self.assertEqual(self.native.abi_version, EXPECTED_ABI_VERSION)

    def test_hand_checked_values(self):
        self.assertEqual(self.native.dot([1, 2, 3], [4, 5, 6]), 32.0)       # 4 + 10 + 18
        self.assertEqual(self.native.l2_squared([0, 0], [3, 4]), 25.0)      # 3^2 + 4^2
        self.assertEqual(self.native.l2_squared([1, 1, 1], [0, 2, 1]), 2.0)
        self.assertEqual(self.native.dot([2.5], [4.0]), 10.0)

    def test_matches_numpy_on_random_vectors_of_several_sizes(self):
        rng = np.random.default_rng(0)
        for dim in (1, 2, 3, 7, 16, 100, 384, 960):
            a = rng.normal(size=dim).astype(np.float32)
            b = rng.normal(size=dim).astype(np.float32)
            self.assertAlmostEqual(self.native.dot(a, b), float(a @ b), delta=1e-4 * max(1.0, abs(float(a @ b))))
            expected = float(((a - b) ** 2).sum())
            self.assertAlmostEqual(self.native.l2_squared(a, b), expected, delta=1e-5 * max(1.0, expected))

    def test_cosine_similarity_of_unit_vectors(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, 384)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        self.assertAlmostEqual(self.native.dot(x[0], x[1]), float(x[0] @ x[1]), places=5)
        self.assertAlmostEqual(self.native.dot(x[0], x[0]), 1.0, places=5)

    def test_distance_properties(self):
        rng = np.random.default_rng(2)
        a, b = rng.normal(size=(2, 50)).astype(np.float32)
        self.assertEqual(self.native.l2_squared(a, a), 0.0)
        self.assertEqual(self.native.l2_squared(a, b), self.native.l2_squared(b, a))
        self.assertGreater(self.native.l2_squared(a, b), 0.0)

    def test_accepts_lists_float64_and_non_contiguous_arrays(self):
        base = np.arange(10, dtype=np.float64)
        self.assertEqual(self.native.dot(base, base), float((base * base).sum()))
        # float32 views that are not contiguous in memory (float64 would be copied by the conversion anyway)
        wide = np.arange(20, dtype=np.float32)
        strided = wide[::2]
        other = np.arange(10, dtype=np.float32)
        self.assertFalse(strided.flags["C_CONTIGUOUS"])
        self.assertEqual(self.native.dot(strided, strided), float((strided * strided).sum()))
        self.assertEqual(self.native.dot(strided, other), float((strided * other).sum()))   # only the first strided
        self.assertEqual(self.native.dot(other, strided), float((strided * other).sum()))   # only the second strided
        self.assertEqual(self.native.l2_squared(strided, other), float(((strided - other) ** 2).sum()))
        self.assertEqual(self.native.l2_squared(other, strided), float(((strided - other) ** 2).sum()))
        self.assertEqual(self.native.l2_squared([1, 2], (1, 2)), 0.0)

    def test_the_callers_arrays_are_not_modified(self):
        a = np.array([1, 2, 3], dtype=np.float32)
        b = np.array([4, 5, 6], dtype=np.float32)
        self.native.dot(a, b)
        self.native.l2_squared(a, b)
        np.testing.assert_array_equal(a, [1, 2, 3])
        np.testing.assert_array_equal(b, [4, 5, 6])

    def test_bad_input_is_rejected_before_reaching_c_plus_plus(self):
        bad_pairs = [
            ([], []),                         # empty
            ([1, 2], [1, 2, 3]),              # different lengths
            ([[1, 2]], [[1, 2]]),             # not 1-dimensional
            ([1, np.nan], [1, 2]),            # NaN
            ([1, 2], [np.inf, 2]),            # infinity
            (3.0, 4.0),                       # a number, not a vector
        ]
        for a, b in bad_pairs:
            for function in (self.native.dot, self.native.l2_squared):
                with self.assertRaises(ValueError, msg=(a, b)):
                    function(a, b)

    def test_the_c_functions_check_for_themselves_too(self):
        # bypass the Python checks and call the C++ directly with bad arguments
        lib = self.native._library
        x = (ctypes.c_float * 2)(1.0, 2.0)
        out = ctypes.c_float()
        for function in (lib.ps_dot, lib.ps_l2_squared):
            self.assertEqual(function(None, x, 2, ctypes.byref(out)), native_module.NULL_POINTER)
            self.assertEqual(function(x, None, 2, ctypes.byref(out)), native_module.NULL_POINTER)
            self.assertEqual(function(x, x, 2, None), native_module.NULL_POINTER)
            self.assertEqual(function(x, x, 0, ctypes.byref(out)), native_module.EMPTY_VECTOR)
            self.assertEqual(function(x, x, 2, ctypes.byref(out)), native_module.OK)

    def test_c_failure_codes_become_python_errors(self):
        broken = SimpleNamespace(ps_abi_version=lambda: EXPECTED_ABI_VERSION, ps_dot=lambda *args: 1, ps_l2_squared=lambda *args: 2)
        library = NativeLibrary(broken)
        with self.assertRaises(RuntimeError) as caught:
            library.dot([1.0], [1.0])
        self.assertIn("code 1", str(caught.exception))
        with self.assertRaises(RuntimeError):
            library.l2_squared([1.0], [1.0])


class LoadErrorTests(unittest.TestCase):
    def test_missing_library_says_how_to_build_it(self):
        with self.assertRaises(NativeLibraryError) as caught:
            load(Path(tempfile.gettempdir()) / "definitely-not-here" / library_filename())
        self.assertIn("was not found", str(caught.exception))
        self.assertIn("python -m paper_search.build_native", str(caught.exception))

    def test_a_file_that_is_not_a_library_says_how_to_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            fake = Path(folder) / library_filename()
            fake.write_text("this is not a shared library")
            with self.assertRaises(NativeLibraryError) as caught:
                load(fake)
        self.assertIn("build_native", str(caught.exception))

    def test_a_library_of_another_version_is_refused(self):
        stale = SimpleNamespace(ps_abi_version=lambda: EXPECTED_ABI_VERSION + 1, ps_dot=lambda *a: 0, ps_l2_squared=lambda *a: 0)
        with self.assertRaises(NativeLibraryError) as caught:
            NativeLibrary(stale)
        self.assertIn("version", str(caught.exception))

    def test_a_library_missing_the_functions_is_refused(self):
        with self.assertRaises(NativeLibraryError) as caught:
            NativeLibrary(SimpleNamespace(ps_abi_version=lambda: EXPECTED_ABI_VERSION))
        self.assertIn("not the paper-search library", str(caught.exception))

    def test_default_path_is_in_the_build_folder(self):
        self.assertEqual(native_module.default_library_path().parent.name, "build")
        self.assertEqual(native_module.default_library_path().name, library_filename())


if __name__ == "__main__":
    unittest.main()
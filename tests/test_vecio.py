import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from paper_search import vecio
from paper_search.vecio import (MAX_DIM, count_vectors, read_fvecs, read_ivecs, write_fvecs, write_ivecs)


class VecsTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def path(self, name="v.fvecs"):
        return self.dir / name

    def raw(self, data, name="v.fvecs"):
        path = self.path(name)
        path.write_bytes(data)
        return path


class LayoutTests(VecsTestCase):
    def test_the_bytes_are_the_documented_layout(self):
        # two vectors of length 2: [length][a][b] [length][c][d], little-endian, no header
        path = self.path()
        write_fvecs(path, [[1.0, 2.0], [-3.5, 0.25]])
        expected = struct.pack("<i2f", 2, 1.0, 2.0) + struct.pack("<i2f", 2, -3.5, 0.25)
        self.assertEqual(path.read_bytes(), expected)
        ints = self.path("v.ivecs")
        write_ivecs(ints, [[7, -8, 9]])
        self.assertEqual(ints.read_bytes(), struct.pack("<i3i", 3, 7, -8, 9))

    def test_reading_hand_made_bytes(self):
        path = self.raw(struct.pack("<i3f", 3, 1.5, 2.5, 3.5) + struct.pack("<i3f", 3, -1.0, 0.0, 8.0))
        got = read_fvecs(path)
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.tolist(), [[1.5, 2.5, 3.5], [-1.0, 0.0, 8.0]])
        self.assertEqual(count_vectors(path), (2, 3))
        ints = self.raw(struct.pack("<i2i", 2, 10, -20) + struct.pack("<i2i", 2, 30, 40), "v.ivecs")
        got = read_ivecs(ints)
        self.assertEqual(got.dtype, np.int32)
        self.assertEqual(got.tolist(), [[10, -20], [30, 40]])

    def test_round_trip_is_exact(self):
        rng = np.random.default_rng(0)
        floats = rng.normal(size=(37, 11)).astype(np.float32)
        write_fvecs(self.path(), floats)
        self.assertTrue(np.array_equal(read_fvecs(self.path()), floats))   # bit-exact, not just close
        ints = rng.integers(-2**31, 2**31, size=(23, 5), dtype=np.int64)
        write_ivecs(self.path("v.ivecs"), ints)
        self.assertTrue(np.array_equal(read_ivecs(self.path("v.ivecs")), ints))
        awkward = np.array([[0.1, -0.0, 1e-38, 3.4e38]], dtype=np.float32)
        write_fvecs(self.path("w.fvecs"), awkward)
        self.assertEqual(read_fvecs(self.path("w.fvecs")).tobytes(), awkward.tobytes())

    def test_several_blocks(self):
        data = np.arange(10 * 4, dtype=np.float32).reshape(10, 4)
        write_fvecs(self.path(), data)
        with mock.patch.object(vecio, "BLOCK_ROWS", 3):   # 10 rows = blocks of 3, 3, 3 and 1
            self.assertTrue(np.array_equal(read_fvecs(self.path()), data))
            self.assertTrue(np.array_equal(read_fvecs(self.path(), max_vectors=7), data[:7]))

    def test_max_vectors(self):
        data = np.arange(5 * 2, dtype=np.float32).reshape(5, 2)
        write_fvecs(self.path(), data)
        self.assertEqual(read_fvecs(self.path(), max_vectors=2).tolist(), data[:2].tolist())
        self.assertEqual(read_fvecs(self.path(), max_vectors=5).shape, (5, 2))
        self.assertEqual(read_fvecs(self.path(), max_vectors=500).shape, (5, 2))    # more than there are: all
        self.assertEqual(read_fvecs(self.path(), max_vectors=np.int64(1)).shape, (1, 2))
        for bad in (0, -1, True, 2.5, "3"):
            with self.assertRaises(ValueError, msg=bad):
                read_fvecs(self.path(), max_vectors=bad)


class MalformedFileTests(VecsTestCase):
    def test_file_problems(self):
        good = struct.pack("<i2f", 2, 1.0, 2.0)
        cases = {
            "empty": (b"", "too short"),
            "three bytes": (b"\x02\x00\x00", "too short"),
            "length zero": (struct.pack("<i", 0) + b"\x00" * 8, "claims length 0"),
            "negative length": (struct.pack("<i2f", -2, 1.0, 2.0), "claims length -2"),
            "huge length": (struct.pack("<i", MAX_DIM + 1) + b"\x00" * 16, f"claims length {MAX_DIM + 1}"),
            "cut short": (good + good[:-1], "not a whole number of vectors"),
            "just the length": (struct.pack("<i", 2), "not a whole number of vectors"),
            "not a vecs file": (b"hello world, this is text", "claims length"),
        }
        for name, (data, message) in cases.items():
            for reader in (read_fvecs, read_ivecs):
                with self.assertRaises(ValueError, msg=name) as caught:
                    reader(self.raw(data))
                self.assertIn(message, str(caught.exception), msg=name)
        with self.assertRaises(ValueError):
            count_vectors(self.raw(good + good[:-1]))

    def test_a_vector_with_the_wrong_length_is_named(self):
        # build a file whose total size still divides evenly, with one row claiming a different length
        rows = [struct.pack("<i2f", 2, float(i), 0.0) for i in range(9)]
        rows[6] = struct.pack("<i2f", 5, 6.0, 0.0)
        path = self.raw(b"".join(rows))
        for block in (100, 3, 1):  # whether the bad row is in the first block or a later one, its number is right
            with mock.patch.object(vecio, "BLOCK_ROWS", block):
                with self.assertRaises(ValueError) as caught:
                    read_fvecs(path)
                self.assertIn("vector 6 has length 5 but the first one has length 2", str(caught.exception))

    def test_nan_and_infinity_in_a_float_file(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            rows = struct.pack("<i2f", 2, 1.0, 2.0) * 3 + struct.pack("<i2f", 2, 0.0, bad) + struct.pack("<i2f", 2, 1.0, 2.0)
            with self.assertRaises(ValueError) as caught:
                read_fvecs(self.raw(rows))
            self.assertIn("vector 3 contains NaN or infinity", str(caught.exception))
        # the same bit patterns are ordinary numbers in an int file
        read_ivecs(self.raw(struct.pack("<i2f", 2, 1.0, float("nan")), "v.ivecs"))

    def test_the_longest_allowed_vector(self):
        self.assertEqual(MAX_DIM, 65536)                       # the documented limit, pinned here on purpose
        data = np.arange(65536, dtype=np.float32).reshape(1, 65536)
        write_fvecs(self.path(), data)
        self.assertEqual(count_vectors(self.path()), (1, 65536))
        self.assertTrue(np.array_equal(read_fvecs(self.path()), data))

    def test_a_file_that_ends_early_while_reading(self):
        path = self.path()
        write_fvecs(path, np.zeros((4, 3), dtype=np.float32))
        short = np.zeros(5, dtype="<i4")                       # fewer numbers than asked for
        with mock.patch("numpy.fromfile", return_value=short):
            with self.assertRaises(ValueError) as caught:
                read_fvecs(path)
        self.assertIn("ended early", str(caught.exception))

    def test_the_file_is_not_read_when_its_size_is_wrong(self):
        # a 100 GB claim must be refused by arithmetic, not by trying to allocate it
        path = self.raw(struct.pack("<i", MAX_DIM) + b"\x00" * 100)
        with mock.patch("numpy.empty", side_effect=AssertionError("allocated before checking the file")):
            with self.assertRaises(ValueError):
                read_fvecs(path)


class WriteTests(VecsTestCase):
    def test_what_may_be_written(self):
        for bad in (np.zeros(3), np.zeros((0, 3)), np.zeros((2, 0)), np.zeros((2, 2, 2)), 5.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                write_fvecs(self.path(), bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                write_ivecs(self.path("v.ivecs"), bad)
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                write_fvecs(self.path(), [[1.0, bad]])
        for bad in (2**31, -2**31 - 1):
            with self.assertRaises(ValueError):
                write_ivecs(self.path("v.ivecs"), np.array([[bad]], dtype=np.int64))
        write_ivecs(self.path("v.ivecs"), np.array([[2**31 - 1, -2**31]], dtype=np.int64))  # the extremes fit
        self.assertEqual(read_ivecs(self.path("v.ivecs")).tolist(), [[2**31 - 1, -2**31]])

    def test_writing_does_not_change_the_array_and_accepts_views(self):
        data = np.arange(12, dtype=np.float32).reshape(3, 4)
        copy = data.copy()
        view = data[:, ::2]                      # not contiguous
        self.assertFalse(view.flags["C_CONTIGUOUS"])
        write_fvecs(self.path(), view)
        self.assertEqual(read_fvecs(self.path()).tolist(), copy[:, ::2].tolist())
        self.assertTrue(np.array_equal(data, copy))


if __name__ == "__main__":
    unittest.main()
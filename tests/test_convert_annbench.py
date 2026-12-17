import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from paper_search import convert_annbench as ca
from paper_search.convert_annbench import OUTPUT_NAMES, convert, main
from paper_search.vecio import MAX_DIM, read_fvecs, read_ivecs

try:
    import h5py
except ImportError:      # the converter is the only code that needs it
    h5py = None


@unittest.skipIf(h5py is None, "h5py is not installed (pip install h5py); only the converter needs it")
class ConvertTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        rng = np.random.default_rng(0)
        self.train = rng.integers(0, 256, size=(40, 6)).astype(np.float32)
        self.test = rng.integers(0, 256, size=(7, 6)).astype(np.float32)
        self.neighbors = rng.integers(0, 40, size=(7, 5)).astype(np.int32)

    def make(self, name="in.hdf5", **overrides):
        data = {"train": self.train, "test": self.test, "neighbors": self.neighbors}
        data.update(overrides)
        path = self.dir / name
        with h5py.File(path, "w") as f:
            for key, value in data.items():
                if value is not None:
                    f.create_dataset(key, data=value)
        return path

    def test_the_three_files_hold_exactly_the_data(self):
        out = self.dir / "out"
        counts = convert(self.make(), out)
        self.assertEqual(counts, (40, 7, 6, 5))
        self.assertTrue(np.array_equal(read_fvecs(out / "sift_base.fvecs"), self.train))
        self.assertTrue(np.array_equal(read_fvecs(out / "sift_query.fvecs"), self.test))
        self.assertTrue(np.array_equal(read_ivecs(out / "sift_groundtruth.ivecs"), self.neighbors))
        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(OUTPUT_NAMES))   # no leftover .part files

    def test_the_output_folder_is_created_with_its_parents(self):
        out = self.dir / "a" / "b" / "out"
        convert(self.make(), out)
        self.assertTrue((out / "sift_base.fvecs").is_file())

    def test_several_blocks(self):
        with mock.patch.object(ca, "BLOCK_ROWS", 3):      # 40 rows = 13 blocks of 3 and 1 of 1
            convert(self.make(), self.dir / "out")
        self.assertTrue(np.array_equal(read_fvecs(self.dir / "out" / "sift_base.fvecs"), self.train))
        self.assertTrue(np.array_equal(read_ivecs(self.dir / "out" / "sift_groundtruth.ivecs"), self.neighbors))

    def test_other_number_types_are_converted(self):
        out = self.dir / "out"
        convert(self.make(train=self.train.astype(np.float64), neighbors=self.neighbors.astype(np.int64)), out)
        self.assertEqual(read_fvecs(out / "sift_base.fvecs").dtype, np.float32)
        self.assertTrue(np.array_equal(read_ivecs(out / "sift_groundtruth.ivecs"), self.neighbors))

    def test_the_result_works_with_the_benchmark_reader(self):
        # the converter's files must satisfy the real consumer: ground truth that matches an exact search
        from paper_search.ann_benchmark import exact_knn, truth_distances
        queries = self.test
        ids, _ = exact_knn(self.train, queries, 5)
        out = self.dir / "out"
        convert(self.make(neighbors=ids.astype(np.int32)), out)
        base = read_fvecs(out / "sift_base.fvecs")
        got = truth_distances(base, read_fvecs(out / "sift_query.fvecs"), 5, read_ivecs(out / "sift_groundtruth.ivecs"))
        self.assertTrue(np.array_equal(got, exact_knn(base, queries, 5)[1][:, 4]))

    def test_a_missing_dataset_is_named(self):
        for key in ("train", "test", "neighbors"):
            with self.assertRaises(ValueError) as caught:
                convert(self.make(**{key: None}), self.dir / "out")
            self.assertIn(f"no dataset named {key!r}", str(caught.exception))
            self.assertFalse((self.dir / "out").exists() and any((self.dir / "out").iterdir()))

    def test_bad_shapes(self):
        cases = {
            "train one-dimensional": {"train": np.zeros(5, dtype=np.float32)},
            "test one-dimensional": {"test": np.zeros(5, dtype=np.float32)},
            "neighbors one-dimensional": {"neighbors": np.zeros(7, dtype=np.int32)},
            "three-dimensional": {"train": np.zeros((4, 2, 2), dtype=np.float32)},
        }
        for name, change in cases.items():
            with self.assertRaises(ValueError, msg=name) as caught:
                convert(self.make(**change), self.dir / "out", overwrite=True)
            self.assertIn("must be 2-dimensional", str(caught.exception), msg=name)
        for shape in ((0, 6), (3, 0)):                 # no rows; no columns
            with self.assertRaises(ValueError, msg=shape) as caught:
                convert(self.make(train=np.zeros(shape, dtype=np.float32), test=np.zeros((3, shape[1]), dtype=np.float32),
                                  neighbors=np.zeros((3, 1), dtype=np.int32)), self.dir / "out", overwrite=True)
            self.assertIn("must be 2-dimensional with at least one row", str(caught.exception), msg=shape)

    def test_the_smallest_and_longest_vectors(self):
        one = np.array([[5.0], [7.0]], dtype=np.float32)                   # vectors of length 1 are fine
        out = self.dir / "one"
        convert(self.make(train=one, test=one[:1], neighbors=np.array([[0, 1]], dtype=np.int32)), out)
        self.assertTrue(np.array_equal(read_fvecs(out / "sift_base.fvecs"), one))
        longest = np.arange(MAX_DIM, dtype=np.float32).reshape(1, MAX_DIM)  # the longest allowed length
        out = self.dir / "long"
        convert(self.make("long.hdf5", train=longest, test=longest, neighbors=np.zeros((1, 1), dtype=np.int32)), out)
        self.assertTrue(np.array_equal(read_fvecs(out / "sift_base.fvecs"), longest))
        too_long = np.zeros((1, MAX_DIM + 1), dtype=np.float32)
        with self.assertRaises(ValueError) as caught:
            convert(self.make("toolong.hdf5", train=too_long, test=too_long, neighbors=np.zeros((1, 1), dtype=np.int32)),
                    self.dir / "toolong")
        self.assertIn("must be 2-dimensional", str(caught.exception))

    def test_mismatched_files(self):
        with self.assertRaises(ValueError) as caught:
            convert(self.make(test=np.zeros((7, 5), dtype=np.float32)), self.dir / "out")
        self.assertIn("train has vectors of length 6 but test has length 5", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            convert(self.make(neighbors=self.neighbors[:3]), self.dir / "out")
        self.assertIn("neighbors has 3 rows for 7 test queries", str(caught.exception))

    def test_neighbours_must_name_real_rows(self):
        for bad in (40, -1):                       # one past the last train row; a negative number
            broken = self.neighbors.copy()
            broken[6, 4] = bad
            with self.assertRaises(ValueError, msg=bad) as caught:
                convert(self.make(neighbors=broken), self.dir / "out", overwrite=True)
            self.assertIn("outside 0 to 39", str(caught.exception))
        broken = self.neighbors.copy()
        broken[6, 4] = 39                          # the last row is fine
        convert(self.make(neighbors=broken), self.dir / "out", overwrite=True)
        for huge in (2**40, -2**40):               # too big for 32 bits (-2**40 would wrap round to row 0 if cast blindly)
            with self.assertRaises(ValueError, msg=huge) as caught:
                convert(self.make(neighbors=np.full((7, 5), huge, dtype=np.int64)), self.dir / "out", overwrite=True)
            self.assertIn("do not fit in 32 bits", str(caught.exception))

    def test_a_late_bad_block_leaves_no_files_behind(self):
        broken = self.train.copy()
        broken[30, 2] = np.nan
        out = self.dir / "out"
        with mock.patch.object(ca, "BLOCK_ROWS", 8):
            with self.assertRaises(ValueError) as caught:
                convert(self.make(train=broken), out)
        self.assertIn("vector 30 contains NaN or infinity", str(caught.exception))
        self.assertEqual(list(out.iterdir()), [])             # not even a half-written .part file

    def test_infinity_is_refused_too(self):
        broken = self.test.copy()
        broken[1, 0] = np.inf
        with self.assertRaises(ValueError):
            convert(self.make(test=broken), self.dir / "out")

    def test_existing_files_are_not_overwritten_unless_asked(self):
        out = self.dir / "out"
        convert(self.make(), out)
        sentinel = out / "sift_query.fvecs"
        sentinel.write_bytes(b"mine")
        with self.assertRaises(ValueError) as caught:
            convert(self.make(), out)
        self.assertIn("already exists", str(caught.exception))
        self.assertEqual(sentinel.read_bytes(), b"mine")      # untouched
        convert(self.make(), out, overwrite=True)
        self.assertTrue(np.array_equal(read_fvecs(sentinel), self.test))

    def test_command_line(self):
        out_dir = self.dir / "cli"
        buffer = io.StringIO()
        self.assertEqual(main([str(self.make()), str(out_dir)], out=buffer), 0)
        self.assertIn("wrote 40 base vectors, 7 queries (length 6) and 5 true neighbours per query", buffer.getvalue())
        self.assertTrue(np.array_equal(read_fvecs(out_dir / "sift_base.fvecs"), self.train))
        with self.assertRaises(ValueError):                    # second run without --overwrite
            main([str(self.make()), str(out_dir)], out=io.StringIO())
        self.assertEqual(main([str(self.make()), str(out_dir), "--overwrite"], out=io.StringIO()), 0)
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit):
                main([str(self.dir / "nothing.hdf5"), str(out_dir)])
        self.assertIn("nothing.hdf5 was not found", errors.getvalue())

    def test_a_file_that_is_not_hdf5(self):
        path = self.dir / "fake.hdf5"
        path.write_bytes(b"this is not an hdf5 file at all")
        with self.assertRaises(OSError):
            convert(path, self.dir / "out")


if __name__ == "__main__":
    unittest.main()
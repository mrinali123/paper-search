"""Turn the ann-benchmarks copy of SIFT1M (one .hdf5 file) into the three files ann_benchmark.py reads.

    python -m paper_search.convert_annbench data/sift-128-euclidean.hdf5 data/sift

Inside the .hdf5 file the datasets used are
    train      the base vectors     (n, d) numbers     -> sift_base.fvecs
    test       the query vectors    (q, d) numbers     -> sift_query.fvecs
    neighbors  the true nearest rows of every query, nearest first (q, 100) -> sift_groundtruth.ivecs
(the file also has a `distances` dataset, which is not needed.)

The file comes from outside, so it is checked before anything is written: all three datasets must exist and
be 2-dimensional, train and test must have the same vector length, there must be one row of neighbours per
query, every neighbour must name a row that exists, and every vector number must be finite. The data is copied
in blocks, so memory stays small. Each output is written under a temporary name and renamed only when it is
complete, so a crash never leaves a half-written file that looks real. Existing outputs are not overwritten
unless asked.

h5py is needed only for this conversion (pip install h5py); the benchmark itself does not use it.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

from paper_search.vecio import MAX_DIM

BLOCK_ROWS = 50_000
OUTPUT_NAMES = ("sift_base.fvecs", "sift_query.fvecs", "sift_groundtruth.ivecs")


def _dataset(h5, name):
    if name not in h5:
        raise ValueError(f"the file has no dataset named {name!r} (found: {sorted(h5.keys())})")
    data = h5[name]
    if not hasattr(data, "shape") or len(data.shape) != 2 or data.shape[0] < 1 or not 1 <= data.shape[1] <= MAX_DIM:
        raise ValueError(f"dataset {name!r} must be 2-dimensional with at least one row and 1 to {MAX_DIM} columns, "
                         f"got shape {getattr(data, 'shape', None)}")
    return data


def _write_vecs(dataset, path, dtype, check):
    """Copy a 2-D dataset into a vecs file block by block. check(block, first_row) raises ValueError on bad data."""
    rows, dim = dataset.shape
    part = Path(str(path) + ".part")
    try:
        with open(part, "wb") as f:
            for start in range(0, rows, BLOCK_ROWS):
                block = np.asarray(dataset[start:start + BLOCK_ROWS])
                if dtype == np.float32:
                    block = block.astype(np.float32)
                    if not np.isfinite(block).all():
                        raise ValueError(f"vector {start + int(np.flatnonzero(~np.isfinite(block).all(axis=1))[0])} "
                                         "contains NaN or infinity")
                else:
                    info = np.iinfo(np.int32)
                    if block.min() < info.min or block.max() > info.max:
                        raise ValueError("neighbour numbers do not fit in 32 bits")
                    block = block.astype(np.int32)
                check(block, start)
                out = np.empty((len(block), dim + 1), dtype="<i4")
                out[:, 0] = dim
                out[:, 1:] = np.ascontiguousarray(block).view("<i4")
                out.tofile(f)
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def convert(hdf5_path, out_dir, overwrite=False):
    """Write the three vecs files into out_dir. Returns (base vectors, queries, vector length, neighbours per query)."""
    import h5py   # only needed here

    out_dir = Path(out_dir)
    targets = [out_dir / name for name in OUTPUT_NAMES]
    if not overwrite:
        for target in targets:
            if target.exists():
                raise ValueError(f"{target} already exists (use --overwrite to replace it)")
    with h5py.File(hdf5_path, "r") as h5:
        train, test, neighbors = _dataset(h5, "train"), _dataset(h5, "test"), _dataset(h5, "neighbors")
        if train.shape[1] != test.shape[1]:
            raise ValueError(f"train has vectors of length {train.shape[1]} but test has length {test.shape[1]}")
        if neighbors.shape[0] != test.shape[0]:
            raise ValueError(f"neighbors has {neighbors.shape[0]} rows for {test.shape[0]} test queries")
        n = train.shape[0]

        def in_range(block, first_row):
            if block.min() < 0 or block.max() >= n:
                raise ValueError(f"neighbors names a train row outside 0 to {n - 1}")

        out_dir.mkdir(parents=True, exist_ok=True)
        _write_vecs(train, targets[0], np.float32, lambda block, first: None)
        _write_vecs(test, targets[1], np.float32, lambda block, first: None)
        _write_vecs(neighbors, targets[2], np.int32, in_range)
        return n, test.shape[0], train.shape[1], neighbors.shape[1]


def main(argv=None, out=sys.stdout):
    parser = argparse.ArgumentParser(description="Convert the ann-benchmarks SIFT1M .hdf5 file to .fvecs/.ivecs files.")
    parser.add_argument("hdf5", type=Path, help="the downloaded sift-128-euclidean.hdf5")
    parser.add_argument("out_dir", type=Path, help="folder to write sift_base.fvecs, sift_query.fvecs, sift_groundtruth.ivecs into")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = parser.parse_args(argv)
    if not args.hdf5.is_file():
        parser.error(f"{args.hdf5} was not found")
    n, q, dim, per_query = convert(args.hdf5, args.out_dir, overwrite=args.overwrite)
    print(f"wrote {n:,} base vectors, {q:,} queries (length {dim}) and {per_query} true neighbours per query "
          f"into {args.out_dir}", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
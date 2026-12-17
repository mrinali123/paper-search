"""Read and write .fvecs and .ivecs files, the format of the SIFT1M (TEXMEX) vector corpus.

Layout of the files: for every vector, one 4-byte integer `d` (the length) followed by d numbers of
4 bytes each (float32 for .fvecs, int32 for .ivecs); all little-endian, no header, vectors back to back.
So a file with n vectors of length d is exactly n * 4 * (d + 1) bytes long.

Files from outside are not trusted. Before anything is allocated the file is checked: the first length
must be sane, the file size must be a whole number of vectors, and every vector must repeat the same
length. The data is read in blocks so the temporary memory stays small however big the file is. float
files must hold only finite numbers. (This code assumes a little-endian computer, which every
Windows, Linux and Mac computer you will meet is.)
"""
import os

import numpy as np

MAX_DIM = 65536
BLOCK_ROWS = 100_000


def _layout(path):
    """(dim, number of vectors) of a vecs file, after checking that the file is well formed."""
    path = os.fspath(path)
    size = os.path.getsize(path)
    if size < 4:
        raise ValueError(f"{path}: too short to be a vecs file ({size} bytes)")
    with open(path, "rb") as f:
        dim = int(np.frombuffer(f.read(4), dtype="<i4")[0])
    if not 1 <= dim <= MAX_DIM:
        raise ValueError(f"{path}: the first vector claims length {dim}, expected 1 to {MAX_DIM}")
    row_bytes = 4 * (dim + 1)
    if size % row_bytes != 0:
        raise ValueError(f"{path}: {size} bytes is not a whole number of vectors of length {dim} "
                         f"({row_bytes} bytes each); the file is cut short or is not a vecs file")
    return dim, size // row_bytes


def count_vectors(path):
    """(number of vectors, length of each) without reading the data."""
    dim, count = _layout(path)
    return count, dim


def _read(path, dtype, max_vectors):
    path = os.fspath(path)
    dim, count = _layout(path)
    if max_vectors is not None:
        if not isinstance(max_vectors, (int, np.integer)) or isinstance(max_vectors, (bool, np.bool_)) or max_vectors < 1:
            raise ValueError(f"max_vectors must be a whole number of at least 1, got {max_vectors!r}")
        count = min(count, int(max_vectors))
    out = np.empty((count, dim), dtype=dtype)
    done = 0
    with open(path, "rb") as f:
        while done < count:
            rows = min(BLOCK_ROWS, count - done)
            block = np.fromfile(f, dtype="<i4", count=rows * (dim + 1))
            if block.size != rows * (dim + 1):
                raise ValueError(f"{path}: the file ended early (it changed while reading?)")
            block = block.reshape(rows, dim + 1)
            wrong = np.flatnonzero(block[:, 0] != dim)
            if wrong.size:
                row = int(wrong[0])
                raise ValueError(f"{path}: vector {done + row} has length {int(block[row, 0])} "
                                 f"but the first one has length {dim}")
            values = np.ascontiguousarray(block[:, 1:])
            out[done:done + rows] = values.view("<f4") if dtype == np.float32 else values
            done += rows
    if dtype == np.float32 and not np.isfinite(out).all():
        bad = int(np.flatnonzero(~np.isfinite(out).all(axis=1))[0])
        raise ValueError(f"{path}: vector {bad} contains NaN or infinity")
    return out


def read_fvecs(path, max_vectors=None):
    """A float32 array of shape (n, d). max_vectors keeps only the first ones."""
    return _read(path, np.float32, max_vectors)


def read_ivecs(path, max_vectors=None):
    """An int32 array of shape (n, d). max_vectors keeps only the first ones."""
    return _read(path, np.int32, max_vectors)


def _write(path, array, dtype):
    array = np.asarray(array)
    if array.ndim != 2 or array.shape[0] < 1 or not 1 <= array.shape[1] <= MAX_DIM:
        raise ValueError(f"expected a 2-dimensional array with at least one row and 1 to {MAX_DIM} columns, "
                         f"got shape {array.shape}")
    if dtype == np.float32:
        array = array.astype(np.float32)
        if not np.isfinite(array).all():
            raise ValueError("the array contains NaN or infinity")
    else:
        info = np.iinfo(np.int32)
        if array.min() < info.min or array.max() > info.max:
            raise ValueError("the array has numbers that do not fit in 32 bits")
        array = array.astype(np.int32)
    rows, dim = array.shape
    block = np.empty((rows, dim + 1), dtype="<i4")
    block[:, 0] = dim
    block[:, 1:] = np.ascontiguousarray(array).view("<i4")
    with open(os.fspath(path), "wb") as f:
        block.tofile(f)


def write_fvecs(path, array):
    """Write a 2-D array as .fvecs (converted to float32; for tests and for saving subsets)."""
    _write(path, array, np.float32)


def write_ivecs(path, array):
    """Write a 2-D array as .ivecs (converted to int32)."""
    _write(path, array, np.int32)
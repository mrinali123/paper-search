"""Call the compiled C++ library from Python.

    from paper_search.native import load
    native = load()                      # needs python -m paper_search.build_native to have been run
    native.dot([1, 2, 3], [4, 5, 6])     # 32.0
    native.l2_squared([0, 0], [3, 4])    # 25.0

How it works: the C++ side exports plain C functions (see native/paper_search_native.cpp) and
ctypes, which ships with Python, calls them. C++ cannot be trusted to check what Python hands it
(a wrong length would read memory it does not own), so everything is checked HERE first: vectors
are converted to contiguous float32, must be 1-dimensional, non-empty, finite and of equal length.
The C++ functions check for null pointers and zero length as a second line of defence.
"""
import ctypes
from pathlib import Path

import numpy as np

from paper_search.build_native import BUILD_DIR, library_filename

EXPECTED_ABI_VERSION = 2  # must match PS_ABI_VERSION in the C++ source
OK = 0
NULL_POINTER = 1
EMPTY_VECTOR = 2

_FLOAT_POINTER = ctypes.POINTER(ctypes.c_float)


class NativeLibraryError(RuntimeError):
    """The C++ library is missing, cannot be loaded, or is not the version this code expects."""


def default_library_path():
    return BUILD_DIR / library_filename()


def load(path=None):
    """Load the compiled library (by default the one build_native puts in build/)."""
    path = Path(path) if path is not None else default_library_path()
    if not path.is_file():
        raise NativeLibraryError(f"the C++ library was not found at {path}. Build it with: python -m paper_search.build_native")
    try:
        library = ctypes.CDLL(str(path))
    except OSError as e:
        raise NativeLibraryError(f"could not load {path} ({e}). Rebuild it with: python -m paper_search.build_native") from e
    return NativeLibrary(library)


def _checked_pair(a, b):
    # np.asarray first: np.ascontiguousarray would silently turn a bare number into a 1-element vector
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("vectors must be 1-dimensional")
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    if a.size == 0 or b.size == 0:
        raise ValueError("vectors must not be empty")
    if a.size != b.size:
        raise ValueError(f"vectors must have the same length, got {a.size} and {b.size}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("vectors must not contain NaN or infinity")
    return a, b


class NativeLibrary:
    def __init__(self, library):
        self._library = library
        try:
            library.ps_abi_version.restype = ctypes.c_int
            library.ps_abi_version.argtypes = []
            version = library.ps_abi_version()
            for name in ("ps_dot", "ps_l2_squared"):
                function = getattr(library, name)
                function.restype = ctypes.c_int
                function.argtypes = [_FLOAT_POINTER, _FLOAT_POINTER, ctypes.c_size_t, _FLOAT_POINTER]
        except AttributeError as e:
            raise NativeLibraryError(f"this is not the paper-search library ({e}). Rebuild it with: python -m paper_search.build_native") from e
        if version != EXPECTED_ABI_VERSION:
            raise NativeLibraryError(
                f"the library is version {version} but this code needs version {EXPECTED_ABI_VERSION}. "
                "Rebuild it with: python -m paper_search.build_native"
            )
        self.abi_version = version

    def _call(self, function, a, b):
        a, b = _checked_pair(a, b)
        out = ctypes.c_float(0.0)
        code = function(
            a.ctypes.data_as(_FLOAT_POINTER), b.ctypes.data_as(_FLOAT_POINTER), a.size, ctypes.byref(out)
        )
        if code != OK:
            raise RuntimeError(f"the C++ function failed with code {code}")
        return float(out.value)

    def dot(self, a, b):
        """Dot product of two vectors (the cosine similarity if both have length 1)."""
        return self._call(self._library.ps_dot, a, b)

    def l2_squared(self, a, b):
        """Squared Euclidean distance between two vectors."""
        return self._call(self._library.ps_l2_squared, a, b)
"""The C++ HNSW index, used from Python: the same idea and the same methods as hnsw_toy.HNSWIndex.

    from paper_search.hnsw_native import NativeHnsw
    index = NativeHnsw.build(matrix, m=16, ef_construction=200, metric="cosine", seed=0)
    index.search(query, k=10, ef=64)        # [(row number, distance), ...] nearest first
    index.close()                           # or use "with NativeHnsw(...) as index:"

Needs the compiled library: python -m paper_search.build_native

What this wrapper is responsible for, because C++ cannot do it:
  * MEMORY SAFETY. C++ is handed raw pointers, so everything that decides how much memory it may touch
    is checked here: vectors must have exactly `dim` numbers, whole numbers must fit in 32 bits (ctypes
    would silently wrap a bigger one), and output buffers are sized before the call.
  * LIFETIME. The index lives in C++ memory; close() (or garbage collection) frees it exactly once, and
    every method after that raises ValueError instead of touching freed memory.
  * THREADS. ctypes lets other Python threads run during a C++ call, and the C++ index is not safe to
    use from two threads at once, so every call holds a lock.
  * ERRORS. The C++ side reports problems as a code plus a message. A bad value becomes ValueError. Running
    out of memory or an unexpected failure while adding leaves the index half-changed, so it becomes
    NativeIndexError and the index refuses all further use except close().
Checks that are about the values themselves (NaN, vector length 1 for cosine, settings ranges) are
done once, in C++, so there is a single source of truth for them.
"""
import ctypes
import threading

import numpy as np

from paper_search.native import NativeLibraryError, load

METRICS = {"cosine": 0, "l2": 1}
DEFAULT_EF_SEARCH = 64
INT32_MAX = 2**31 - 1
UINT64_MAX = 2**64 - 1
MAX_LAYERS = 70            # room for the 65 layers C++ allows (0..64)
ERROR_BUFFER_SIZE = 512

OK = 0
INVALID_ARGUMENT = 3


class NativeIndexError(RuntimeError):
    """The C++ index failed in a way that is not a bad argument (out of memory or an internal error)."""


def _whole_number(name, value, minimum):
    """A Python int (not a bool, not a float) from `minimum` up to the largest 32-bit number."""
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or not minimum <= value <= INT32_MAX:
        raise ValueError(f"{name} must be a whole number from {minimum} to {INT32_MAX}, got {value!r}")
    return int(value)


class NativeHnsw:
    def __init__(self, dim, m=16, ef_construction=200, metric="cosine", seed=0, library=None):
        self._handle = None      # set first, so close() and __del__ are safe if anything below fails
        self._broken = False
        self._lock = threading.RLock()
        self._error = ctypes.create_string_buffer(ERROR_BUFFER_SIZE)
        dim = _whole_number("dim", dim, 1)
        m = _whole_number("m", m, 2)
        ef_construction = _whole_number("ef_construction", ef_construction, 1)
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {tuple(METRICS)}, got {metric!r}")
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or not 0 <= seed <= UINT64_MAX:
            raise ValueError(f"seed must be a whole number from 0 to {UINT64_MAX}, got {seed!r}")
        self.dim = dim
        self.m = m
        self.ef_construction = ef_construction
        self.metric = metric
        self._bind(library if library is not None else load())
        handle = ctypes.c_void_p()
        code = self._fn_create(dim, m, ef_construction, METRICS[metric], int(seed), ctypes.byref(handle),
                               self._error, ERROR_BUFFER_SIZE)
        if code != OK:
            self._raise(code, mutates=False)
        if not handle.value:  # success must come with a real index; never keep a null pointer
            raise NativeIndexError("the C++ library reported success but returned no index")
        self._handle = handle.value

    # ---- setup -------------------------------------------------------------------------------------

    def _bind(self, library):
        raw = getattr(library, "_library", None)
        P = ctypes.POINTER
        text = ctypes.c_char_p
        i32, u64 = ctypes.c_int, ctypes.c_uint64
        signatures = {
            "ps_hnsw_create": [i32, i32, i32, i32, u64, P(ctypes.c_void_p), text, i32],
            "ps_hnsw_add": [ctypes.c_void_p, P(ctypes.c_float), i32, P(i32), text, i32],
            "ps_hnsw_search": [ctypes.c_void_p, P(ctypes.c_float), i32, i32, P(i32), P(ctypes.c_double), i32, P(i32), text, i32],
            "ps_hnsw_stats": [ctypes.c_void_p, P(i32), P(i32), P(i32), P(u64), text, i32],
            "ps_hnsw_level_of": [ctypes.c_void_p, i32, P(i32), text, i32],
            "ps_hnsw_neighbours": [ctypes.c_void_p, i32, i32, P(i32), i32, P(i32), text, i32],
            "ps_hnsw_layer_sizes": [ctypes.c_void_p, P(i32), i32, P(i32), text, i32],
            "ps_hnsw_check_invariants": [ctypes.c_void_p, text, i32],
        }
        try:
            for name, argtypes in signatures.items():
                function = getattr(raw, name)
                function.restype = ctypes.c_int
                function.argtypes = argtypes
            destroy = raw.ps_hnsw_destroy
            destroy.restype = None
            destroy.argtypes = [ctypes.c_void_p]
        except AttributeError as e:
            raise NativeLibraryError(f"the library has no HNSW functions ({e}). Rebuild it with: python -m paper_search.build_native") from e
        self._fn_create = raw.ps_hnsw_create
        self._fn_add = raw.ps_hnsw_add
        self._fn_search = raw.ps_hnsw_search
        self._fn_stats = raw.ps_hnsw_stats
        self._fn_level_of = raw.ps_hnsw_level_of
        self._fn_neighbours = raw.ps_hnsw_neighbours
        self._fn_layer_sizes = raw.ps_hnsw_layer_sizes
        self._fn_check = raw.ps_hnsw_check_invariants
        self._fn_destroy = destroy

    @classmethod
    def build(cls, matrix, **settings):
        """Build an index from a 2-D array, one vector per row. Row numbers become the node ids."""
        matrix = np.asarray(matrix)
        if matrix.ndim != 2:
            raise ValueError("matrix must be 2-dimensional (one vector per row)")
        index = cls(matrix.shape[1], **settings)
        try:
            for row in matrix:
                index.add(row)
        except BaseException:
            index.close()
            raise
        return index

    # ---- lifetime ----------------------------------------------------------------------------------

    def close(self):
        """Free the C++ index. Safe to call more than once."""
        with self._lock:
            handle, self._handle = self._handle, None
            if handle is not None:
                self._fn_destroy(handle)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- calling C++ -------------------------------------------------------------------------------

    def _raise(self, code, mutates):
        message = self._error.value.decode("utf-8", "replace") or f"the C++ library returned code {code}"
        if code == INVALID_ARGUMENT:
            raise ValueError(message)
        if mutates:
            self._broken = True
        raise NativeIndexError(message)

    def _call(self, function, *args, mutates=False):
        """Call a C++ function on this index's handle, under the lock; returns nothing, raises on failure."""
        with self._lock:
            if self._handle is None:
                raise ValueError("the index is closed")
            if self._broken:
                raise NativeIndexError("the index is unusable after an earlier failure while adding; build it again")
            code = function(self._handle, *args, self._error, ERROR_BUFFER_SIZE)
            if code != OK:
                self._raise(code, mutates)

    def _checked_vector(self, vector):
        vector = np.asarray(vector, dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("a vector must be a non-empty 1-dimensional array")
        if vector.size != self.dim:
            raise ValueError(f"expected a vector of {self.dim} numbers, got {vector.size}")
        return np.ascontiguousarray(vector)

    def _stats(self):
        size, entry, max_level = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        distances = ctypes.c_uint64()
        self._call(self._fn_stats, ctypes.byref(size), ctypes.byref(entry), ctypes.byref(max_level), ctypes.byref(distances))
        return size.value, entry.value, max_level.value, distances.value

    # ---- insert and query --------------------------------------------------------------------------

    def add(self, vector, forced_level=-1):
        """Insert one vector. Returns its node id (0 for the first, then 1, 2, ...).

        forced_level >= 0 skips the random layer choice (for tests and for comparing with the toy)."""
        vector = self._checked_vector(vector)
        if not isinstance(forced_level, (int, np.integer)) or isinstance(forced_level, (bool, np.bool_)) \
                or not -INT32_MAX <= forced_level <= INT32_MAX:
            raise ValueError(f"forced_level must be a whole number, got {forced_level!r}")
        node = ctypes.c_int()
        self._call(self._fn_add, vector.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(forced_level),
                   ctypes.byref(node), mutates=True)
        return node.value

    def search(self, query, k=10, ef=DEFAULT_EF_SEARCH):
        """The k nearest nodes to the query: a list of (node id, distance), nearest first.

        ef is how many candidates layer 0 keeps while searching (never less than k). Bigger = slower and
        more accurate. An empty index returns []."""
        k = _whole_number("k", k, 1)
        ef = _whole_number("ef", ef, 1)
        query = self._checked_vector(query)
        with self._lock:
            size = self._stats()[0]
            capacity = min(k, max(size, 1))  # never more results than nodes; the buffers are sized to match
            nodes = (ctypes.c_int * capacity)()
            distances = (ctypes.c_double * capacity)()
            count = ctypes.c_int()
            self._call(self._fn_search, query.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), capacity, ef,
                       nodes, distances, capacity, ctypes.byref(count))
            return [(nodes[i], distances[i]) for i in range(count.value)]

    # ---- inspection (for tests and for learning) ---------------------------------------------------

    def __len__(self):
        return self._stats()[0]

    @property
    def entry(self):
        """The node every search starts from (None for an empty index)."""
        entry = self._stats()[1]
        return None if entry < 0 else entry

    @property
    def max_level(self):
        return self._stats()[2]

    @property
    def distance_count(self):
        """How many distances were computed so far (to compare with brute force)."""
        return self._stats()[3]

    def level_of(self, node):
        _whole_number("node", node, -INT32_MAX)
        level = ctypes.c_int()
        self._call(self._fn_level_of, int(node), ctypes.byref(level))
        return level.value

    def neighbours(self, node, layer):
        """The nodes that `node` points to on `layer`, in link order."""
        _whole_number("node", node, -INT32_MAX)
        _whole_number("layer", layer, -INT32_MAX)
        capacity = 2 * self.m  # layer 0 allows 2*m links, the others m
        out = (ctypes.c_int * capacity)()
        count = ctypes.c_int()
        self._call(self._fn_neighbours, int(node), int(layer), out, capacity, ctypes.byref(count))
        return [out[i] for i in range(count.value)]

    def layer_sizes(self):
        """How many nodes live on each layer, from layer 0 up."""
        out = (ctypes.c_int * MAX_LAYERS)()
        count = ctypes.c_int()
        self._call(self._fn_layer_sizes, out, MAX_LAYERS, ctypes.byref(count))
        return [out[i] for i in range(count.value)]

    def check_invariants(self):
        """Raise ValueError if the graph breaks one of its own rules."""
        message = ctypes.create_string_buffer(ERROR_BUFFER_SIZE)
        with self._lock:
            if self._handle is None:
                raise ValueError("the index is closed")
            if self._broken:
                raise NativeIndexError("the index is unusable after an earlier failure while adding; build it again")
            code = self._fn_check(self._handle, message, ERROR_BUFFER_SIZE)
            if code != OK:
                self._error.value = message.value
                self._raise(code, mutates=False)
        problem = message.value.decode("utf-8", "replace")
        if problem:
            raise ValueError(problem)
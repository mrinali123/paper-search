// The C++ part of paper-search, called from Python through ctypes (see native.py).
//
// Why a plain C interface? Python's ctypes can only call functions with C linkage, and a C
// interface works with every compiler and needs no extra Python packages. The price is that
// nothing here may throw an exception or hand back C++ objects across the boundary: every
// function reports problems through its return value (0 = success) and writes results through
// pointers the caller owns.
//
// This file holds the two distance functions (used for testing the Python <-> C++ boundary) and
// includes the interface to the HNSW index, hnsw_c_api.hpp, which defines the ps_hnsw_* functions.
//
// Build: python -m paper_search.build_native

#include <cstddef>

#if defined(_WIN32)
#define PS_EXPORT extern "C" __declspec(dllexport)
#else
#define PS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#include "hnsw_c_api.hpp"

// Bump this whenever a function signature or meaning changes. native.py refuses to use a library
// whose number differs, so a stale build fails loudly instead of misbehaving.
static const int PS_ABI_VERSION = 2;

// Return codes shared with native.py.
enum {
    PS_OK = 0,
    PS_NULL_POINTER = 1,
    PS_EMPTY_VECTOR = 2,
};

PS_EXPORT int ps_abi_version(void) { return PS_ABI_VERSION; }

// Dot product of two vectors of `dim` floats. For vectors of length 1 this is the cosine similarity
// (the cosine distance used by the search is 1 minus it).
PS_EXPORT int ps_dot(const float* a, const float* b, std::size_t dim, float* out) {
    if (a == nullptr || b == nullptr || out == nullptr) return PS_NULL_POINTER;
    if (dim == 0) return PS_EMPTY_VECTOR;
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) sum += a[i] * b[i];
    *out = sum;
    return PS_OK;
}

// Squared Euclidean distance: the sum of (a[i] - b[i])^2. The square root is skipped on purpose:
// it does not change which vector is nearer, and the search compares many distances.
PS_EXPORT int ps_l2_squared(const float* a, const float* b, std::size_t dim, float* out) {
    if (a == nullptr || b == nullptr || out == nullptr) return PS_NULL_POINTER;
    if (dim == 0) return PS_EMPTY_VECTOR;
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    *out = sum;
    return PS_OK;
}
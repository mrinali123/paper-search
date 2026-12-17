// The plain-C interface to HnswIndex, for Python's ctypes (see paper_search/hnsw_native.py).
//
// Rules every function here follows:
//   * nothing ever throws out of a function: exceptions become a return code plus a message;
//   * the message is written into a buffer the CALLER passes in (err, err_capacity), so there is no
//     shared error state and the functions are safe to call from several threads on different
//     indexes. The buffer is always cleared first, truncated if too small, and always ends with a
//     zero byte. err may be null and err_capacity may be 0, then no message is written;
//   * every pointer is checked for null, and every output buffer comes with its capacity;
//   * return codes: 0 ok, 1 a pointer was null, 3 an argument had a bad value (nothing was changed),
//     4 out of memory, 5 an unexpected internal error. After 4 or 5 from ps_hnsw_add the index must
//     be discarded. (Code 2 is used by ps_dot / ps_l2_squared in paper_search_native.cpp.)
//
// The handle is an opaque pointer made by ps_hnsw_create and freed once by ps_hnsw_destroy. Using a
// handle after it was destroyed, or from two threads at once, is undefined: the Python wrapper
// prevents both.
#ifndef PAPER_SEARCH_HNSW_C_API_HPP
#define PAPER_SEARCH_HNSW_C_API_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "hnsw.hpp"

#ifndef PS_EXPORT
#if defined(_WIN32)
#define PS_EXPORT extern "C" __declspec(dllexport)
#else
#define PS_EXPORT extern "C" __attribute__((visibility("default")))
#endif
#endif

namespace ps_capi {

enum {
    kOk = 0,
    kNullPointer = 1,
    kInvalidArgument = 3,
    kOutOfMemory = 4,
    kInternalError = 5,
};

// Copy `message` into the caller's buffer: truncated to fit, always zero-terminated.
inline void writeMessage(char* buffer, int capacity, const char* message) {
    if (buffer == nullptr || capacity <= 0) return;
    std::size_t length = std::strlen(message);
    const std::size_t room = static_cast<std::size_t>(capacity) - 1;
    if (length > room) length = room;
    std::memcpy(buffer, message, length);
    buffer[length] = '\0';
}

inline int nullPointer(char* err, int err_capacity, const char* what) {
    writeMessage(err, err_capacity, what);
    return kNullPointer;
}

// Run `body` (which returns a code) and turn any exception into a code and a message.
template <typename Body>
int guarded(char* err, int err_capacity, Body body) {
    if (err != nullptr && err_capacity > 0) err[0] = '\0';
    try {
        return body();
    } catch (const std::invalid_argument& e) {
        writeMessage(err, err_capacity, e.what());
        return kInvalidArgument;
    } catch (const std::length_error& e) {
        writeMessage(err, err_capacity, e.what());
        return kInvalidArgument;
    } catch (const std::bad_alloc&) {
        writeMessage(err, err_capacity, "out of memory");
        return kOutOfMemory;
    } catch (const std::exception& e) {
        writeMessage(err, err_capacity, e.what());
        return kInternalError;
    } catch (...) {
        writeMessage(err, err_capacity, "unknown internal error");
        return kInternalError;
    }
}

inline ps::HnswIndex* index(void* handle) { return static_cast<ps::HnswIndex*>(handle); }

}  // namespace ps_capi

// metric: 0 = cosine, 1 = squared Euclidean. On success *out_handle holds the new index.
PS_EXPORT int ps_hnsw_create(int dim, int m, int ef_construction, int metric, std::uint64_t seed, void** out_handle,
                             char* err, int err_capacity) {
    return ps_capi::guarded(err, err_capacity, [&]() -> int {
        if (out_handle == nullptr) return ps_capi::nullPointer(err, err_capacity, "out_handle is null");
        *out_handle = nullptr;
        if (metric != 0 && metric != 1) throw std::invalid_argument("unknown metric");
        *out_handle = new ps::HnswIndex(dim, m, ef_construction, static_cast<ps::Metric>(metric), seed);
        return ps_capi::kOk;
    });
}

PS_EXPORT void ps_hnsw_destroy(void* handle) {
    delete ps_capi::index(handle);  // deleting null is allowed
}

// Insert one vector of `dim` floats. forced_level -1 = choose at random. *node_out gets its node number.
PS_EXPORT int ps_hnsw_add(void* handle, const float* vector, int forced_level, int* node_out, char* err,
                          int err_capacity) {
    return ps_capi::guarded(err, err_capacity, [&]() -> int {
        if (handle == nullptr || vector == nullptr || node_out == nullptr) {
            return ps_capi::nullPointer(err, err_capacity, "a pointer argument is null");
        }
        *node_out = ps_capi::index(handle)->add(vector, forced_level);
        return ps_capi::kOk;
    });
}

// The k nearest nodes, nearest first, into nodes_out / distances_out (each `capacity` long, at least
// k). *count_out gets how many were written.
PS_EXPORT int ps_hnsw_search(void* handle, const float* query, int k, int ef, int* nodes_out, double* distances_out,
                             int capacity, int* count_out, char* err, int err_capacity) {
    return ps_capi::guarded(err, err_capacity, [&]() -> int {
        if (handle == nullptr || query == nullptr || nodes_out == nullptr || distances_out == nullptr ||
            count_out == nullptr) {
            return ps_capi::nullPointer(err, err_capacity, "a pointer argument is null");
        }
        if (k < 1) throw std::invalid_argument("k must be at least 1");
        if (capacity < k) throw std::invalid_argument("the output buffers are smaller than k");
        std::vector<ps::Hit> hits(static_cast<std::size_t>(k));
        const int count = ps_capi::index(handle)->search(query, k, ef, hits.data(), k);
        for (int i = 0; i < count; ++i) {
            nodes_out[i] = hits[static_cast<std::size_t>(i)].node;
            distances_out[i] = hits[static_cast<std::size_t>(i)].distance;
        }
        *count_out = count;
        return ps_capi::kOk;
    });
}

// Number of nodes, entry node (-1 if empty), top layer (-1 if empty), distances computed so far.
PS_EXPORT int ps_hnsw_stats(void* handle, int* size_out, int* entry_out, int* max_level_out,
                            std::uint64_t* distance_count_out, char* err, int err_capacity) {
    return ps_capi::guarded(err, err_capacity, [&]() -> int {
        if (handle == nullptr || size_out == nullptr || entry_out == nullptr || max_level_out == nullptr ||
            distance_count_out == nullptr) {
            return ps_capi::nullPointer(err, err_capacity, "a pointer argument is null");
        }
        const ps::HnswIndex* index = ps_capi::index(handle);
        *size_out = index->size();
        *entry_out = index->entry();
        *max_level_out = index->maxLevel();
        *distance_count_out = index->distanceCount();
        return ps_capi::kOk;
    });
}

PS_EXPORT int ps_hnsw_level_of(void* handle, int node, int* level_out, char* err, int err_capacity) {
    return ps_capi::guarded(err, err_capacity, [&]() -> int {
        if (handle == nullptr || level_out == nullptr) {
            return ps_capi::nullPointer(err, err_capacity, "a pointer argument is null");
        }
        *level_out = ps_capi::index(handle)->levelOf(node);
        return ps_capi::kOk;
    });
}

// The links of `node` on `layer`, in link order, into out (capacity long). *count_out gets how many.
PS_EXPORT int ps_hnsw_neighbours(void* handle, int node, int layer, int* out, int capacity, int* count_out, char* err,
                                 int err_capacity) {
    return ps_capi::guarded(err, err_capacity, [&]() -> int {
        if (handle == nullptr || out == nullptr || count_out == nullptr) {
            return ps_capi::nullPointer(err, err_capacity, "a pointer argument is null");
        }
        const std::vector<int> links = ps_capi::index(handle)->neighbours(node, layer);
        if (capacity < 0 || links.size() > static_cast<std::size_t>(capacity)) {
            throw std::invalid_argument("the output buffer is too small");
        }
        for (std::size_t i = 0; i < links.size(); ++i) out[i] = links[i];
        *count_out = static_cast<int>(links.size());
        return ps_capi::kOk;
    });
}

// How many nodes live on each layer, from layer 0 up, into out (capacity long).
PS_EXPORT int ps_hnsw_layer_sizes(void* handle, int* out, int capacity, int* count_out, char* err, int err_capacity) {
    return ps_capi::guarded(err, err_capacity, [&]() -> int {
        if (handle == nullptr || out == nullptr || count_out == nullptr) {
            return ps_capi::nullPointer(err, err_capacity, "a pointer argument is null");
        }
        const std::vector<int> sizes = ps_capi::index(handle)->layerSizes();
        if (capacity < 0 || sizes.size() > static_cast<std::size_t>(capacity)) {
            throw std::invalid_argument("the output buffer is too small");
        }
        for (std::size_t i = 0; i < sizes.size(); ++i) out[i] = sizes[i];
        *count_out = static_cast<int>(sizes.size());
        return ps_capi::kOk;
    });
}

// Writes into `message` (capacity bytes) the first rule the graph breaks, or an empty string if it
// obeys all of them. The return code is 0 whenever the check itself ran.
PS_EXPORT int ps_hnsw_check_invariants(void* handle, char* message, int capacity) {
    return ps_capi::guarded(message, capacity, [&]() -> int {
        if (handle == nullptr || message == nullptr) return ps_capi::kNullPointer;
        const std::string problem = ps_capi::index(handle)->checkInvariants();
        ps_capi::writeMessage(message, capacity, problem.c_str());
        return ps_capi::kOk;
    });
}

#endif  // PAPER_SEARCH_HNSW_C_API_HPP
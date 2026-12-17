// Tests for hnsw_c_api.hpp, the plain-C interface used from Python. A standalone program, like
// hnsw_tests.cpp, run by tests/test_hnsw_cpp.py (and best run under AddressSanitizer too, which is
// what catches a buffer overrun in this layer).
//
//   g++ -std=c++17 -O2 -o c_api_tests c_api_tests.cpp && ./c_api_tests
//
// The last line printed is  RESULT tests=<n> checks=<n> failures=<n>
#define PS_HNSW_TESTING  // lets this file corrupt a graph by hand (see HnswTestAccess below)
#include "hnsw_c_api.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(condition)                                                                   \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(condition)) {                                                                \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);      \
        }                                                                                  \
    } while (0)

namespace ps {
struct HnswTestAccess {
    static void setLinks(HnswIndex& index, int node, int layer, std::vector<int> links) {
        index.nodes_[static_cast<std::size_t>(node)].links[static_cast<std::size_t>(layer)] = std::move(links);
    }
};
}  // namespace ps

enum { OK = 0, NULL_POINTER = 1, INVALID = 3, NO_MEMORY = 4, INTERNAL = 5 };

// An error buffer with a guard zone after it, so that a write past the end is noticed even without
// a sanitizer.
struct ErrorBuffer {
    static constexpr int kGuard = 16;
    char bytes[512 + kGuard];
    int capacity;
    explicit ErrorBuffer(int cap = 128) : capacity(cap) {
        std::memset(bytes, 'X', sizeof(bytes));  // the whole thing starts as 'X', so "cleared" is visible
    }
    char* data() { return bytes; }
    std::string text() const { return std::string(bytes); }
    bool guardIntact() const {
        for (int i = capacity; i < capacity + kGuard; ++i) {
            if (bytes[i] != 'X') return false;
        }
        return true;
    }
};

struct Index {
    void* handle = nullptr;
    Index(int dim, int m, int efc, int metric, std::uint64_t seed = 0) {
        ErrorBuffer err;
        const int code = ps_hnsw_create(dim, m, efc, metric, seed, &handle, err.data(), err.capacity);
        CHECK(code == OK);
        CHECK(handle != nullptr);
    }
    ~Index() { ps_hnsw_destroy(handle); }
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;

    int add(const float* v, int forced_level = -1) {
        ErrorBuffer err;
        int node = -99;
        const int code = ps_hnsw_add(handle, v, forced_level, &node, err.data(), err.capacity);
        CHECK(code == OK);
        return node;
    }
};

// ---- tests ---------------------------------------------------------------------------------------

void testCreateAndDestroy() {
    Index index(3, 4, 8, 1);
    ErrorBuffer err;
    int size = -1, entry = -1, max_level = -1;
    std::uint64_t distances = 7;
    CHECK(ps_hnsw_stats(index.handle, &size, &entry, &max_level, &distances, err.data(), err.capacity) == OK);
    CHECK(size == 0 && entry == -1 && max_level == -1 && distances == 0);
    ps_hnsw_destroy(nullptr);  // allowed
}

void testCreateRejectsBadArguments() {
    struct Case {
        int dim, m, efc, metric;
        const char* expected;
    };
    const Case cases[] = {
        {0, 16, 200, 0, "dim must be at least 1"},
        {4, 1, 200, 0, "m must be between"},
        {4, 16, 15, 0, "ef_construction must be at least m"},
        {4, 16, 200, 2, "unknown metric"},
        {4, 16, 200, -1, "unknown metric"},
    };
    for (const Case& c : cases) {
        ErrorBuffer err;
        void* handle = reinterpret_cast<void*>(0x1);  // must be reset to null by the call
        CHECK(ps_hnsw_create(c.dim, c.m, c.efc, c.metric, 0, &handle, err.data(), err.capacity) == INVALID);
        CHECK(handle == nullptr);
        CHECK(err.text().find(c.expected) != std::string::npos);
        CHECK(err.guardIntact());
    }
    ErrorBuffer err;
    CHECK(ps_hnsw_create(4, 16, 200, 0, 0, nullptr, err.data(), err.capacity) == NULL_POINTER);
    CHECK(!err.text().empty());
}

void testErrorMessagesAreTruncatedSafely() {
    // "dim must be at least 1" is 22 characters
    const int capacities[] = {1, 2, 5, 22, 23, 24, 100};
    for (int capacity : capacities) {
        ErrorBuffer err(capacity);
        void* handle = nullptr;
        CHECK(ps_hnsw_create(0, 16, 200, 0, 0, &handle, err.data(), capacity) == INVALID);
        const std::string expected = std::string("dim must be at least 1").substr(0, static_cast<std::size_t>(capacity - 1));
        CHECK(err.text() == expected);          // truncated to fit, zero-terminated
        CHECK(err.guardIntact());               // nothing written past the buffer
    }
    // capacity 0 and a null buffer: no message, no crash, same code
    ErrorBuffer err(0);
    void* handle = nullptr;
    CHECK(ps_hnsw_create(0, 16, 200, 0, 0, &handle, err.data(), 0) == INVALID);
    CHECK(err.bytes[0] == 'X');                 // untouched
    CHECK(ps_hnsw_create(0, 16, 200, 0, 0, &handle, nullptr, 128) == INVALID);
    CHECK(ps_hnsw_create(0, 16, 200, 0, 0, &handle, nullptr, 0) == INVALID);
    CHECK(ps_hnsw_create(0, 16, 200, 0, 0, &handle, err.data(), -5) == INVALID);
    CHECK(err.bytes[0] == 'X');
}

void testStaleMessagesAreCleared() {
    Index index(2, 4, 8, 1);
    ErrorBuffer err;
    const float v[2] = {1, 2};
    int node = 0;
    CHECK(ps_hnsw_add(index.handle, v, 999, &node, err.data(), err.capacity) == INVALID);
    CHECK(!err.text().empty());
    CHECK(ps_hnsw_add(index.handle, v, -1, &node, err.data(), err.capacity) == OK);
    CHECK(err.text().empty());  // a successful call leaves an empty message
}

void testNullPointersAreRejectedEverywhere() {
    Index index(2, 4, 8, 1);
    const float v[2] = {1, 2};
    index.add(v, 0);
    ErrorBuffer err;
    int i1 = 0, i2 = 0, i3 = 0, count = 0, nodes[4];
    double dists[4];
    std::uint64_t u = 0;
    char* e = err.data();
    const int c = err.capacity;
    CHECK(ps_hnsw_add(nullptr, v, 0, &i1, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_add(index.handle, nullptr, 0, &i1, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_add(index.handle, v, 0, nullptr, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_search(nullptr, v, 1, 1, nodes, dists, 4, &count, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_search(index.handle, nullptr, 1, 1, nodes, dists, 4, &count, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_search(index.handle, v, 1, 1, nullptr, dists, 4, &count, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_search(index.handle, v, 1, 1, nodes, nullptr, 4, &count, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_search(index.handle, v, 1, 1, nodes, dists, 4, nullptr, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_stats(nullptr, &i1, &i2, &i3, &u, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_stats(index.handle, nullptr, &i2, &i3, &u, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_stats(index.handle, &i1, nullptr, &i3, &u, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_stats(index.handle, &i1, &i2, nullptr, &u, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_stats(index.handle, &i1, &i2, &i3, nullptr, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_level_of(nullptr, 0, &i1, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_level_of(index.handle, 0, nullptr, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_neighbours(nullptr, 0, 0, nodes, 4, &count, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_neighbours(index.handle, 0, 0, nullptr, 4, &count, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_neighbours(index.handle, 0, 0, nodes, 4, nullptr, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_layer_sizes(nullptr, nodes, 4, &count, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_layer_sizes(index.handle, nullptr, 4, &count, e, c) == NULL_POINTER);
    CHECK(ps_hnsw_layer_sizes(index.handle, nodes, 4, nullptr, e, c) == NULL_POINTER);
    char text[16];
    CHECK(ps_hnsw_check_invariants(nullptr, text, 16) == NULL_POINTER);
    CHECK(ps_hnsw_check_invariants(index.handle, nullptr, 16) == NULL_POINTER);
    CHECK(err.guardIntact());
}

void testAddAndSearchRoundTrip() {
    // the four-point line from hnsw_tests.cpp: links 0:[1,2] 1:[0,2,3] 2:[1,0,3] 3:[2,1], 9 distances
    Index index(1, 2, 4, 1);
    for (float x : {0.0f, 1.0f, 2.0f, 3.0f}) CHECK(index.add(&x, 0) == static_cast<int>(x));
    ErrorBuffer err;
    int size = 0, entry = 0, max_level = 0;
    std::uint64_t distances = 0;
    CHECK(ps_hnsw_stats(index.handle, &size, &entry, &max_level, &distances, err.data(), err.capacity) == OK);
    CHECK(size == 4 && entry == 0 && max_level == 0 && distances == 9);

    const std::vector<std::vector<int>> expected = {{1, 2}, {0, 2, 3}, {1, 0, 3}, {2, 1}};
    for (int node = 0; node < 4; ++node) {
        int out[8], count = -1, level = -1;
        CHECK(ps_hnsw_neighbours(index.handle, node, 0, out, 8, &count, err.data(), err.capacity) == OK);
        CHECK(count == static_cast<int>(expected[static_cast<std::size_t>(node)].size()));
        for (int i = 0; i < count; ++i) CHECK(out[i] == expected[static_cast<std::size_t>(node)][static_cast<std::size_t>(i)]);
        CHECK(ps_hnsw_level_of(index.handle, node, &level, err.data(), err.capacity) == OK && level == 0);
    }

    const float query = 2.5f;
    int nodes[2], count = -1;
    double dists[2];
    CHECK(ps_hnsw_search(index.handle, &query, 2, 4, nodes, dists, 2, &count, err.data(), err.capacity) == OK);
    CHECK(count == 2 && nodes[0] == 2 && nodes[1] == 3 && dists[0] == 0.25 && dists[1] == 0.25);
    CHECK(ps_hnsw_stats(index.handle, &size, &entry, &max_level, &distances, err.data(), err.capacity) == OK);
    CHECK(distances == 13);  // 9 + 4

    int sizes[4], n_sizes = -1;
    CHECK(ps_hnsw_layer_sizes(index.handle, sizes, 4, &n_sizes, err.data(), err.capacity) == OK);
    CHECK(n_sizes == 1 && sizes[0] == 4);

    char message[64];
    std::memset(message, 'Y', sizeof(message));
    CHECK(ps_hnsw_check_invariants(index.handle, message, 64) == OK);
    CHECK(message[0] == '\0');  // a healthy graph gives an empty message
}

void testSearchGivesWhatTheClassGives() {
    const int n = 200, dim = 6;
    std::vector<float> data(static_cast<std::size_t>(n) * dim);
    std::uint64_t state = 12345;
    for (float& x : data) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        x = static_cast<float>(static_cast<int>((state >> 40) % 21) - 10);
    }
    Index viaC(dim, 5, 20, 1, 3);
    ps::HnswIndex direct(dim, 5, 20, ps::Metric::kL2, 3);
    for (int i = 0; i < n; ++i) {
        viaC.add(&data[static_cast<std::size_t>(i) * dim]);
        direct.add(&data[static_cast<std::size_t>(i) * dim]);
    }
    ErrorBuffer err;
    // the same seed must give the same graph: same size, entry, top layer, layer sizes and distance count
    int size = 0, entry = 0, max_level = 0;
    std::uint64_t distances = 0;
    CHECK(ps_hnsw_stats(viaC.handle, &size, &entry, &max_level, &distances, err.data(), err.capacity) == OK);
    CHECK(size == direct.size() && entry == direct.entry() && max_level == direct.maxLevel());
    CHECK(distances == direct.distanceCount());
    CHECK(max_level >= 1 && entry != max_level);  // so that swapping entry and top layer would be noticed
    int sizes[70], layer_count = 0;
    CHECK(ps_hnsw_layer_sizes(viaC.handle, sizes, 70, &layer_count, err.data(), err.capacity) == OK);
    const std::vector<int> direct_sizes = direct.layerSizes();
    CHECK(layer_count == static_cast<int>(direct_sizes.size()) && layer_count >= 2);
    for (int i = 0; i < layer_count && i < 70; ++i) CHECK(sizes[i] == direct_sizes[static_cast<std::size_t>(i)]);
    for (int node = 0; node < n; ++node) {
        int level = -1;
        CHECK(ps_hnsw_level_of(viaC.handle, node, &level, err.data(), err.capacity) == OK && level == direct.levelOf(node));
    }
    {
        // a different seed gives a different graph (so the seed really is passed through)
        ps::HnswIndex other(dim, 5, 20, ps::Metric::kL2, 4);
        for (int i = 0; i < n; ++i) other.add(&data[static_cast<std::size_t>(i) * dim]);
        CHECK(other.distanceCount() != direct.distanceCount() || other.layerSizes() != direct.layerSizes());
    }
    for (int q = 0; q < 20; ++q) {
        const float* query = &data[static_cast<std::size_t>(q) * dim];
        int nodes[7], count = 0;
        double dists[7];
        CHECK(ps_hnsw_search(viaC.handle, query, 7, 30, nodes, dists, 7, &count, err.data(), err.capacity) == OK);
        ps::Hit hits[7];
        const int direct_count = direct.search(query, 7, 30, hits, 7);
        CHECK(count == direct_count);
        for (int i = 0; i < count; ++i) CHECK(nodes[i] == hits[i].node && dists[i] == hits[i].distance);
    }
}

void testBadValuesAreReportedAndChangeNothing() {
    Index index(2, 4, 8, 1);
    const float v[2] = {1, 2};
    index.add(v, 0);
    ErrorBuffer err;
    int node = -5;
    const float bad[2] = {1, std::nanf("")};
    CHECK(ps_hnsw_add(index.handle, bad, -1, &node, err.data(), err.capacity) == INVALID);
    CHECK(err.text().find("NaN") != std::string::npos);
    CHECK(ps_hnsw_add(index.handle, v, -2, &node, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_add(index.handle, v, 65, &node, err.data(), err.capacity) == INVALID);

    int nodes[3], count = -1;
    double dists[3];
    CHECK(ps_hnsw_search(index.handle, v, 0, 1, nodes, dists, 3, &count, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_search(index.handle, v, -4, 1, nodes, dists, 3, &count, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_search(index.handle, v, 1, 0, nodes, dists, 3, &count, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_search(index.handle, v, 3, 3, nodes, dists, 2, &count, err.data(), err.capacity) == INVALID);  // capacity < k
    CHECK(err.text().find("smaller than k") != std::string::npos);
    CHECK(ps_hnsw_search(index.handle, bad, 1, 1, nodes, dists, 3, &count, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_search(index.handle, v, 3, 3, nodes, dists, 3, &count, err.data(), err.capacity) == OK && count == 1);

    int level = 0;
    CHECK(ps_hnsw_level_of(index.handle, -1, &level, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_level_of(index.handle, 1, &level, err.data(), err.capacity) == INVALID);
    int out[4];
    CHECK(ps_hnsw_neighbours(index.handle, 0, 5, out, 4, &count, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_neighbours(index.handle, 7, 0, out, 4, &count, err.data(), err.capacity) == INVALID);

    int size = 0, entry = 0, max_level = 0;
    std::uint64_t distances = 0;
    CHECK(ps_hnsw_stats(index.handle, &size, &entry, &max_level, &distances, err.data(), err.capacity) == OK);
    CHECK(size == 1);  // the failed adds changed nothing
    CHECK(err.guardIntact());
}

void testOutputBuffersThatAreTooSmall() {
    // m = 2 and four points on a line: node 1 has three links on layer 0
    Index index(1, 2, 4, 1);
    for (float x : {0.0f, 1.0f, 2.0f, 3.0f}) index.add(&x, 0);
    ErrorBuffer err;
    int out[3] = {-1, -1, -1}, count = -7;
    CHECK(ps_hnsw_neighbours(index.handle, 1, 0, out, 2, &count, err.data(), err.capacity) == INVALID);
    CHECK(out[0] == -1 && out[1] == -1 && out[2] == -1 && count == -7);  // nothing written
    CHECK(ps_hnsw_neighbours(index.handle, 1, 0, out, 0, &count, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_neighbours(index.handle, 1, 0, out, -1, &count, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_neighbours(index.handle, 1, 0, out, 3, &count, err.data(), err.capacity) == OK && count == 3);  // exact fit
    CHECK(ps_hnsw_layer_sizes(index.handle, out, 0, &count, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_layer_sizes(index.handle, out, -2, &count, err.data(), err.capacity) == INVALID);
    CHECK(ps_hnsw_layer_sizes(index.handle, out, 1, &count, err.data(), err.capacity) == OK && count == 1);  // exact fit
}

void testCheckInvariantsThroughTheInterface() {
    Index index(1, 2, 4, 1);
    for (float x : {0.0f, 1.0f, 2.0f, 3.0f}) index.add(&x, 0);
    char message[200];
    std::memset(message, 'Z', sizeof(message));
    CHECK(ps_hnsw_check_invariants(index.handle, message, 200) == OK);
    CHECK(message[0] == '\0');  // a healthy graph gives an empty message

    // now break the graph by hand: node 0 points to a node that does not exist
    ps::HnswIndex* raw = static_cast<ps::HnswIndex*>(index.handle);
    ps::HnswTestAccess::setLinks(*raw, 0, 0, {99});
    const std::string expected = raw->checkInvariants();
    CHECK(!expected.empty());
    std::memset(message, 'Z', sizeof(message));
    CHECK(ps_hnsw_check_invariants(index.handle, message, 200) == OK);   // the check ran, so the code is OK
    CHECK(std::string(message) == expected);                              // and the message says what is wrong
    // too-small buffers: truncated, zero-terminated, nothing written past the end
    for (int capacity : {1, 2, 5, static_cast<int>(expected.size()), static_cast<int>(expected.size()) + 1}) {
        char small[200];
        std::memset(small, 'Z', sizeof(small));
        CHECK(ps_hnsw_check_invariants(index.handle, small, capacity) == OK);
        CHECK(std::string(small) == expected.substr(0, static_cast<std::size_t>(capacity - 1)));
        CHECK(small[capacity] == 'Z');
    }
    // capacity 0 or a null buffer: nothing written, no crash
    char untouched[4] = {'a', 'b', 'c', 'd'};
    CHECK(ps_hnsw_check_invariants(index.handle, untouched, 0) == OK);
    CHECK(untouched[0] == 'a');
    CHECK(ps_hnsw_check_invariants(index.handle, nullptr, 10) == NULL_POINTER);
    CHECK(ps_hnsw_check_invariants(nullptr, message, 200) == NULL_POINTER);
}

void testCheckInvariantsMessageIsTruncatedSafely() {
    // the writer on its own: a long problem text into small buffers
    const char* text = "node 12 has 9 links on layer 0 (limit 8)";
    for (int capacity : {1, 2, 10, 40, 41, 42, 200}) {
        char buffer[300];
        std::memset(buffer, 'Z', sizeof(buffer));
        ps_capi::writeMessage(buffer, capacity, text);
        const std::string expected = std::string(text).substr(0, static_cast<std::size_t>(capacity - 1));
        CHECK(std::string(buffer) == expected);
        CHECK(buffer[capacity] == 'Z');  // nothing written past the capacity
    }
    char untouched[4] = {'a', 'b', 'c', 'd'};
    ps_capi::writeMessage(untouched, 0, text);
    ps_capi::writeMessage(untouched, -3, text);
    ps_capi::writeMessage(nullptr, 10, text);
    CHECK(untouched[0] == 'a' && untouched[3] == 'd');
}

void testExceptionsBecomeCodes() {
    ErrorBuffer err;
    CHECK(ps_capi::guarded(err.data(), err.capacity, []() -> int { throw std::invalid_argument("bad value"); }) == INVALID);
    CHECK(err.text() == "bad value");
    CHECK(ps_capi::guarded(err.data(), err.capacity, []() -> int { throw std::length_error("too long"); }) == INVALID);
    CHECK(err.text() == "too long");
    CHECK(ps_capi::guarded(err.data(), err.capacity, []() -> int { throw std::bad_alloc(); }) == NO_MEMORY);
    CHECK(err.text() == "out of memory");
    CHECK(ps_capi::guarded(err.data(), err.capacity, []() -> int { throw std::runtime_error("odd"); }) == INTERNAL);
    CHECK(err.text() == "odd");
    CHECK(ps_capi::guarded(err.data(), err.capacity, []() -> int { throw 42; }) == INTERNAL);
    CHECK(err.text() == "unknown internal error");
    CHECK(ps_capi::guarded(err.data(), err.capacity, []() -> int { return 0; }) == OK);
    CHECK(err.text().empty());
    // with no buffer at all the code is still returned
    CHECK(ps_capi::guarded(nullptr, 0, []() -> int { throw std::bad_alloc(); }) == NO_MEMORY);
    CHECK(err.guardIntact());
}

void testManyIndexesCanLiveAtOnce() {
    // each handle has its own state: building one does not disturb another
    Index a(1, 2, 4, 1), b(1, 2, 4, 1);
    const float x0 = 0, x1 = 5, x2 = 9;
    a.add(&x0, 0);
    b.add(&x2, 0);
    b.add(&x1, 0);
    a.add(&x1, 0);
    ErrorBuffer err;
    int size_a = 0, size_b = 0, e = 0, m = 0;
    std::uint64_t d = 0;
    ps_hnsw_stats(a.handle, &size_a, &e, &m, &d, err.data(), err.capacity);
    ps_hnsw_stats(b.handle, &size_b, &e, &m, &d, err.data(), err.capacity);
    CHECK(size_a == 2 && size_b == 2);
    int nodes[1], count = 0;
    double dists[1];
    ps_hnsw_search(a.handle, &x2, 1, 4, nodes, dists, 1, &count, err.data(), err.capacity);
    CHECK(nodes[0] == 1 && dists[0] == 16.0);  // in a, the nearest to 9 is the point 5 (node 1)
    ps_hnsw_search(b.handle, &x2, 1, 4, nodes, dists, 1, &count, err.data(), err.capacity);
    CHECK(nodes[0] == 0 && dists[0] == 0.0);   // in b, the nearest to 9 is the point 9 (node 0)
}

// ---- runner --------------------------------------------------------------------------------------

struct TestCase {
    const char* name;
    void (*run)();
};

#define TEST(name) {#name, name}

int main() {
    const TestCase tests[] = {
        TEST(testCreateAndDestroy),
        TEST(testCreateRejectsBadArguments),
        TEST(testErrorMessagesAreTruncatedSafely),
        TEST(testStaleMessagesAreCleared),
        TEST(testNullPointersAreRejectedEverywhere),
        TEST(testAddAndSearchRoundTrip),
        TEST(testSearchGivesWhatTheClassGives),
        TEST(testBadValuesAreReportedAndChangeNothing),
        TEST(testOutputBuffersThatAreTooSmall),
        TEST(testCheckInvariantsThroughTheInterface),
        TEST(testCheckInvariantsMessageIsTruncatedSafely),
        TEST(testExceptionsBecomeCodes),
        TEST(testManyIndexesCanLiveAtOnce),
    };
    int count = 0;
    for (const TestCase& test : tests) {
        ++count;
        const int failures_before = g_failures;
        try {
            test.run();
        } catch (const std::exception& e) {
            ++g_failures;
            std::fprintf(stderr, "FAIL %s: unexpected exception: %s\n", test.name, e.what());
        } catch (...) {
            ++g_failures;
            std::fprintf(stderr, "FAIL %s: unexpected exception\n", test.name);
        }
        if (g_failures != failures_before) std::fprintf(stderr, "  ^ in %s\n", test.name);
    }
    std::printf("RESULT tests=%d checks=%d failures=%d\n", count, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
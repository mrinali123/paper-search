// Tests for hnsw.hpp. A small standalone program: no test library needed.
//
//   g++ -std=c++17 -O2 -o hnsw_tests hnsw_tests.cpp && ./hnsw_tests
//
// tests/test_hnsw_cpp.py compiles and runs this as part of the normal Python test suite; a non-zero
// exit code here makes that test fail. The last line printed is
//   RESULT tests=<n> checks=<n> failures=<n>
//
// Expected values in the "hand" tests were worked out on paper (the working is in the comments),
// not copied from the program's own output.
#define PS_HNSW_TESTING 1
#include "hnsw.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <random>
#include <string>
#include <vector>

using ps::Hit;
using ps::HnswIndex;
using ps::Metric;

// ---- a tiny test framework ---------------------------------------------------------------------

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

#define CHECK_NEAR(a, b, tolerance) CHECK(std::fabs((a) - (b)) <= (tolerance))

// The statement must throw std::invalid_argument (and nothing else).
#define CHECK_THROWS(statement)                                                            \
    do {                                                                                   \
        ++g_checks;                                                                        \
        bool threw = false;                                                                \
        try {                                                                              \
            statement;                                                                     \
        } catch (const std::invalid_argument&) {                                           \
            threw = true;                                                                  \
        } catch (...) {                                                                    \
        }                                                                                  \
        if (!threw) {                                                                      \
            ++g_failures;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: did not throw invalid_argument: %s\n", __FILE__, __LINE__, #statement); \
        }                                                                                  \
    } while (0)

// ---- access to the private parts, for building and corrupting graphs by hand -------------------

namespace ps {
struct HnswTestAccess {
    static void setLinks(HnswIndex& index, int node, int layer, std::vector<int> links) {
        index.nodes_[static_cast<std::size_t>(node)].links[static_cast<std::size_t>(layer)] = std::move(links);
    }
    static void setEpoch(HnswIndex& index, std::uint32_t epoch) { index.epoch_ = epoch; }
    static std::uint32_t epoch(const HnswIndex& index) { return index.epoch_; }
    static void setEntry(HnswIndex& index, int entry) { index.entry_ = entry; }
    static void setNodeLevel(HnswIndex& index, int node, int level) {
        index.nodes_[static_cast<std::size_t>(node)].level = level;
    }
    static void resizeLayers(HnswIndex& index, int node, std::size_t layers) {
        index.nodes_[static_cast<std::size_t>(node)].links.resize(layers);
    }
    static void setMaxLevel(HnswIndex& index, int level) { index.max_level_ = level; }
    static void setAllMarks(HnswIndex& index, std::uint32_t value) {
        std::fill(index.marks_.begin(), index.marks_.end(), value);
    }
};
}  // namespace ps
using ps::HnswTestAccess;

// ---- helpers -----------------------------------------------------------------------------------

// Deterministic random numbers that do not depend on the standard library's distributions, so the
// same data is produced on every compiler.
struct TestRng {
    std::mt19937_64 gen;
    explicit TestRng(std::uint64_t seed) : gen(seed) {}
    double uniform() { return static_cast<double>(gen() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
};

// n vectors of `dim` numbers, row after row. Unit length if `unit`, otherwise uniform in [-1, 1).
std::vector<float> randomVectors(int n, int dim, std::uint64_t seed, bool unit) {
    TestRng rng(seed);
    std::vector<float> data(static_cast<std::size_t>(n) * static_cast<std::size_t>(dim));
    for (int row = 0; row < n; ++row) {
        float* v = &data[static_cast<std::size_t>(row) * static_cast<std::size_t>(dim)];
        double squared = 0.0;
        for (int i = 0; i < dim; ++i) {
            v[i] = static_cast<float>(rng.uniform() * 2.0 - 1.0);
            squared += static_cast<double>(v[i]) * v[i];
        }
        if (unit) {
            const double length = std::sqrt(squared);
            for (int i = 0; i < dim; ++i) v[i] = static_cast<float>(v[i] / length);
        }
    }
    return data;
}

// Independent distance, in double precision.
double referenceDistance(const float* a, const float* b, int dim, Metric metric) {
    double sum = 0.0;
    if (metric == Metric::kCosine) {
        for (int i = 0; i < dim; ++i) sum += static_cast<double>(a[i]) * b[i];
        return 1.0 - sum;
    }
    for (int i = 0; i < dim; ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        sum += d * d;
    }
    return sum;
}

// Brute force: distances of the k nearest rows, sorted.
std::vector<double> exactDistances(const std::vector<float>& data, int n, int dim, const float* query, int k,
                                   Metric metric) {
    std::vector<double> all;
    for (int row = 0; row < n; ++row) {
        all.push_back(referenceDistance(&data[static_cast<std::size_t>(row) * static_cast<std::size_t>(dim)], query, dim, metric));
    }
    std::sort(all.begin(), all.end());
    all.resize(static_cast<std::size_t>(std::min(k, n)));
    return all;
}

HnswIndex buildIndex(const std::vector<float>& data, int n, int dim, int m, int ef_construction, Metric metric,
                     std::uint64_t seed) {
    HnswIndex index(dim, m, ef_construction, metric, seed);
    for (int row = 0; row < n; ++row) index.add(&data[static_cast<std::size_t>(row) * static_cast<std::size_t>(dim)]);
    return index;
}

bool linksAre(const HnswIndex& index, int node, int layer, std::initializer_list<int> expected) {
    return index.neighbours(node, layer) == std::vector<int>(expected);
}

// Fraction of the true k nearest neighbours found, counted by distance so that ties are not penalised.
double averageRecall(const HnswIndex& index, const std::vector<float>& data, int n, int dim,
                     const std::vector<float>& queries, int query_count, int k, int ef) {
    double total = 0.0;
    for (int q = 0; q < query_count; ++q) {
        const float* query = &queries[static_cast<std::size_t>(q) * static_cast<std::size_t>(dim)];
        std::vector<Hit> hits(static_cast<std::size_t>(k));
        const int count = index.search(query, k, ef, hits.data(), k);
        const std::vector<double> exact = exactDistances(data, n, dim, query, k, index.metric());
        const double kth = exact.back();
        int good = 0;
        for (int i = 0; i < count; ++i) {
            if (hits[static_cast<std::size_t>(i)].distance <= kth + 1e-5) ++good;
        }
        total += static_cast<double>(good) / static_cast<double>(exact.size());
    }
    return total / query_count;
}

// Every link of every node, to compare two graphs or to see that a search changed nothing.
std::vector<std::vector<std::vector<int>>> snapshot(const HnswIndex& index) {
    std::vector<std::vector<std::vector<int>>> all;
    for (int node = 0; node < index.size(); ++node) {
        std::vector<std::vector<int>> layers;
        for (int layer = 0; layer <= index.levelOf(node); ++layer) layers.push_back(index.neighbours(node, layer));
        all.push_back(layers);
    }
    return all;
}

// ---- tests -------------------------------------------------------------------------------------

void testLevelFromUniform() {
    const double mult = 1.0 / std::log(16.0);
    CHECK(HnswIndex::levelFromUniform(0.0, mult) == 0);
    CHECK(HnswIndex::levelFromUniform(0.5, mult) == 0);    // -ln(0.5)/ln(16) = 0.25
    CHECK(HnswIndex::levelFromUniform(0.95, mult) == 1);   // 1.08
    CHECK(HnswIndex::levelFromUniform(0.99, mult) == 1);   // 1.66
    CHECK(HnswIndex::levelFromUniform(0.999, mult) == 2);  // 2.49
    CHECK(HnswIndex::levelFromUniform(0.99999, mult) == 4);  // 4.15
    // the largest possible random number still gives a finite level that is within the limit
    const double nearly_one = 1.0 - 1.0 / 9007199254740992.0;
    const int top = HnswIndex::levelFromUniform(nearly_one, 1.0 / std::log(2.0));
    CHECK(top >= 50 && top <= HnswIndex::kMaxLevel);
    CHECK(HnswIndex::levelFromUniform(nearly_one, 1000.0) == HnswIndex::kMaxLevel);  // clamped
    // a bigger m means a smaller multiplier and therefore fewer high layers
    CHECK(HnswIndex::levelFromUniform(0.999, 1.0 / std::log(4.0)) > HnswIndex::levelFromUniform(0.999, 1.0 / std::log(64.0)));
}

void testConstructorValidation() {
    CHECK_THROWS(HnswIndex(0, 16, 200, Metric::kL2, 0));
    CHECK_THROWS(HnswIndex(-3, 16, 200, Metric::kL2, 0));
    CHECK_THROWS(HnswIndex(4, 1, 200, Metric::kL2, 0));
    CHECK_THROWS(HnswIndex(4, 0, 200, Metric::kL2, 0));
    CHECK_THROWS(HnswIndex(4, HnswIndex::kMaxM + 1, 1 << 30, Metric::kL2, 0));
    CHECK_THROWS(HnswIndex(4, 16, 15, Metric::kL2, 0));  // ef_construction below m
    CHECK_THROWS(HnswIndex(4, 16, 200, static_cast<Metric>(7), 0));
    HnswIndex smallest(1, 2, 2, Metric::kCosine, 0);  // the smallest legal settings
    CHECK(smallest.dim() == 1 && smallest.m() == 2 && smallest.efConstruction() == 2);
    HnswIndex boundary(4, 16, 16, Metric::kL2, 0);    // ef_construction == m is allowed
    CHECK(boundary.efConstruction() == 16 && boundary.metric() == Metric::kL2);
    HnswIndex biggest(1, HnswIndex::kMaxM, HnswIndex::kMaxM, Metric::kL2, 0);
    CHECK(biggest.m() == HnswIndex::kMaxM);
}

void testEmptyIndex() {
    HnswIndex index(3, 4, 8, Metric::kL2, 0);
    CHECK(index.size() == 0 && index.entry() == -1 && index.maxLevel() == -1);
    CHECK(index.layerSizes().empty());
    CHECK(index.checkInvariants().empty());
    const float query[3] = {1, 2, 3};
    Hit out[2];
    CHECK(index.search(query, 2, 8, out, 2) == 0);
    CHECK(index.distanceCount() == 0);
    // a bad query is still reported on an empty index
    const float bad[3] = {1, std::nanf(""), 3};
    CHECK_THROWS(index.search(bad, 2, 8, out, 2));
}

void testSingleNode() {
    HnswIndex index(2, 4, 8, Metric::kL2, 0);
    const float v[2] = {3, 4};
    CHECK(index.add(v) == 0);
    CHECK(index.size() == 1 && index.entry() == 0 && index.maxLevel() == index.levelOf(0));
    CHECK(index.checkInvariants().empty());
    Hit out[5];
    const float q[2] = {0, 0};
    CHECK(index.search(q, 5, 8, out, 5) == 1);  // fewer nodes than k: returns what exists
    CHECK(out[0].node == 0 && out[0].distance == 25.0);
}

// Four points on a line, all on layer 0, m = 2 (so layer 0 allows 4 links), ef_construction = 4.
// Worked out by hand, squared distances:
//   add 0:       first node, no links.
//   add 1 (x=1): search from 0 finds {0: d=1}; keeps it.            links 1:[0]            0:[1]
//   add 2 (x=2): search finds {1: 1, 0: 4}. 1 is kept; 0 is not closer to node 2 (4) than to the
//                kept node 1 (d(0,1)=1), so it is held back and fills the spare place.
//                                                                    links 2:[1,0]          1:[0,2]  0:[1,2]
//   add 3 (x=3): search finds {2: 1, 1: 4, 0: 9}; 2 kept, 1 and 0 held back, 1 fills the spare place.
//                                                                    links 3:[2,1]          2:[1,0,3]  1:[0,2,3]
// Distances computed while building: 1 (add 1) + 3 (add 2: 2 in the search, 1 in the choice)
// + 5 (add 3: 3 in the search, 2 in the choice) = 9.
HnswIndex buildLine() {
    HnswIndex index(1, 2, 4, Metric::kL2, 0);
    for (float x : {0.0f, 1.0f, 2.0f, 3.0f}) index.add(&x, 0);
    return index;
}

void testHandBuiltLineGraph() {
    const HnswIndex index = buildLine();
    CHECK(linksAre(index, 0, 0, {1, 2}));
    CHECK(linksAre(index, 1, 0, {0, 2, 3}));
    CHECK(linksAre(index, 2, 0, {1, 0, 3}));
    CHECK(linksAre(index, 3, 0, {2, 1}));
    CHECK(index.entry() == 0 && index.maxLevel() == 0);
    CHECK(index.distanceCount() == 9);
    CHECK(index.checkInvariants().empty());
    CHECK(index.layerSizes() == std::vector<int>({4}));
}

void testSearchOnLineGraph() {
    const HnswIndex index = buildLine();
    const std::uint64_t before = index.distanceCount();
    // Query 2.5 is exactly as far from nodes 2 and 3 (0.25 each): the tie goes to the lower node number.
    // Search from node 0: d(0)=6.25; its links 1 and 2 give 2.25 and 0.25; node 2's link 3 gives 0.25.
    // That is 1 + 2 + 1 = 4 distances, and nothing is left to explore.
    const float query = 2.5f;
    Hit out[2];
    CHECK(index.search(&query, 2, 4, out, 2) == 2);
    CHECK(out[0].node == 2 && out[0].distance == 0.25);
    CHECK(out[1].node == 3 && out[1].distance == 0.25);
    CHECK(index.distanceCount() - before == 4);
    Hit one[1];
    CHECK(index.search(&query, 1, 4, one, 1) == 1 && one[0].node == 2);
    // ef smaller than k is raised to k
    CHECK(index.search(&query, 2, 1, out, 2) == 2 && out[0].node == 2 && out[1].node == 3);
    // asking for more than exist
    Hit many[10];
    CHECK(index.search(&query, 10, 10, many, 10) == 4);
    CHECK(many[0].node == 2 && many[1].node == 3 && many[2].node == 1 && many[3].node == 0);
    CHECK(many[2].distance == 2.25 && many[3].distance == 6.25);
}

// Layers, worked out by hand (x = position, m = 2, ef_construction = 4, squared distances):
//   add x=0  level 1: first node; entry = 0, top layer = 1.
//   add x=10 level 0: layer 0 search from 0 finds {0}. links 1:[0]; 0 gets 1 on layer 0.
//   add x=5  level 1: layer 1: finds {0}; links 2:[0] on layer 1, and 0 gets 2 on layer 1.
//                     layer 0: finds {0 (25), 1 (25)}; both kept (25 < d(0,1)=100). links 2:[0,1].
//                     It is not on a strictly higher layer, so the entry stays 0.
//   add x=20 level 2: new top layer. Layer 1: finds {2 (225), 0 (400)}; 2 kept, 0 fills. links 3:[2,0] on layer 1.
//                     Layer 0 starts from those two and also reaches node 1 (100): finds {1, 2, 0};
//                     1 kept, 2 and 0 held back, 2 fills. links 3:[1,2]. Entry becomes 3.
void testHandBuiltLayers() {
    HnswIndex index(1, 2, 4, Metric::kL2, 0);
    const float x0 = 0, x1 = 10, x2 = 5, x3 = 20;
    index.add(&x0, 1);
    CHECK(index.entry() == 0 && index.maxLevel() == 1);
    index.add(&x1, 0);
    index.add(&x2, 1);
    CHECK(index.entry() == 0 && index.maxLevel() == 1);  // same top layer: entry unchanged
    index.add(&x3, 2);
    CHECK(index.entry() == 3 && index.maxLevel() == 2);
    CHECK(index.layerSizes() == std::vector<int>({4, 3, 1}));
    CHECK(index.levelOf(0) == 1 && index.levelOf(1) == 0 && index.levelOf(2) == 1 && index.levelOf(3) == 2);
    CHECK(linksAre(index, 0, 0, {1, 2}));
    CHECK(linksAre(index, 0, 1, {2, 3}));
    CHECK(linksAre(index, 1, 0, {0, 2, 3}));
    CHECK(linksAre(index, 2, 0, {0, 1, 3}));
    CHECK(linksAre(index, 2, 1, {0, 3}));
    CHECK(linksAre(index, 3, 0, {1, 2}));
    CHECK(linksAre(index, 3, 1, {2, 0}));
    CHECK(linksAre(index, 3, 2, {}));
    CHECK(index.checkInvariants().empty());
    // Search x=8: top layer finds 3; layer 1 walks from 3 to 2 (d=9); layer 0 from 2 reaches 1 (d=4).
    // Distances computed: layer 2 holds only node 3 (1); layer 1 starts at 3 (1), looks at its links
    // 2 and 0 (2); layer 0 starts at 2 (1) and looks at its links 0, 1 and 3 (3): 1 + 3 + 4 = 8.
    const float query = 8;
    Hit out[2];
    const std::uint64_t before = index.distanceCount();
    CHECK(index.search(&query, 2, 4, out, 2) == 2);
    CHECK(out[0].node == 1 && out[0].distance == 4.0);
    CHECK(out[1].node == 2 && out[1].distance == 9.0);
    CHECK(index.distanceCount() - before == 8);
}

void testEntryPointOnlyChangesForStrictlyHigherLayer() {
    HnswIndex index(1, 2, 4, Metric::kL2, 0);
    float x = 0;
    index.add(&x, 2);
    CHECK(index.entry() == 0);
    x = 1;
    index.add(&x, 2);
    CHECK(index.entry() == 0 && index.maxLevel() == 2);  // equal layer: unchanged
    x = 2;
    index.add(&x, 1);
    CHECK(index.entry() == 0);                           // lower layer: unchanged
    x = 3;
    index.add(&x, 3);
    CHECK(index.entry() == 3 && index.maxLevel() == 3);  // strictly higher: changes
    CHECK(index.checkInvariants().empty());
}

// The stop rule: a node that is exactly as far as the worst result held must still be explored.
// Query 0 on a line; ef = 2. Nodes (x): 0:10 (far), 1:-2, 2:2, 3:1. Links: 0-1, 0-2, 2-3.
// From the entry (node 0, d=100) the search finds nodes 1 and 2, both at distance 4, and holds
// {1, 2}. Node 2 (distance 4 = the worst held) must be explored: its link 3 is at distance 1.
// A search that stops when the nearest candidate is merely as bad as the worst held (>=) misses it.
void testStopRuleExploresTies() {
    HnswIndex index(1, 2, 4, Metric::kL2, 0);
    for (float x : {10.0f, -2.0f, 2.0f, 1.0f}) index.add(&x, 0);
    HnswTestAccess::setLinks(index, 0, 0, {1, 2});
    HnswTestAccess::setLinks(index, 1, 0, {0});
    HnswTestAccess::setLinks(index, 2, 0, {0, 3});
    HnswTestAccess::setLinks(index, 3, 0, {2});
    CHECK(index.checkInvariants().empty());
    const float query = 0;
    Hit out[2];
    CHECK(index.search(&query, 1, 2, out, 2) == 1);
    CHECK(out[0].node == 3 && out[0].distance == 1.0);
    CHECK(index.search(&query, 2, 2, out, 2) == 2);
    CHECK(out[0].node == 3 && out[1].node == 1 && out[1].distance == 4.0);  // 4 ties with node 2: lower number wins
}

// A node that is worse than the worst result held must NOT be accepted or explored: node 3 is only
// reachable through node 2, and with ef = 1 node 2 (distance 16) is turned away because node 1
// (distance 1) is already held. A search that keeps even one result too many would let node 2 in.
void testSearchDoesNotWanderThroughWorseNodes() {
    HnswIndex index(1, 2, 4, Metric::kL2, 0);
    for (float x : {5.0f, 1.0f, 4.0f, 0.5f}) index.add(&x, 0);
    // chain: 0 -> 1 (close), 0 -> 2 (further); 2 -> 3 (very close to the query but behind node 2)
    HnswTestAccess::setLinks(index, 0, 0, {1, 2});
    HnswTestAccess::setLinks(index, 1, 0, {0});
    HnswTestAccess::setLinks(index, 2, 0, {0, 3});
    HnswTestAccess::setLinks(index, 3, 0, {2});
    const float query = 0;
    Hit out[1];
    const std::uint64_t before = index.distanceCount();
    CHECK(index.search(&query, 1, 1, out, 1) == 1);
    CHECK(out[0].node == 1);                            // node 3 (0.25) is never reached with ef = 1
    CHECK(index.distanceCount() - before == 3);         // nodes 0, 1 and 2 are measured, 3 never
    CHECK(index.search(&query, 1, 4, out, 1) == 1 && out[0].node == 3);  // a larger ef does reach it
}

// An equally distant node does not push out a result already held (the comparison is "strictly
// closer"), even when its node number is lower. Query 0; nodes 1 (x=2) and 2 (x=-2) are both at
// distance 4. The search meets node 2 first (links 0:[2,1]), so with ef = 1 it keeps node 2.
// This is the behaviour the toy has, and "approximate" search is allowed to differ on exact ties.
void testTieWithTheWorstResultIsNotAdded() {
    HnswIndex index(1, 2, 4, Metric::kL2, 0);
    for (float x : {10.0f, 2.0f, -2.0f}) index.add(&x, 0);
    HnswTestAccess::setLinks(index, 0, 0, {2, 1});
    HnswTestAccess::setLinks(index, 1, 0, {0});
    HnswTestAccess::setLinks(index, 2, 0, {0});
    const float query = 0;
    Hit out[1];
    CHECK(index.search(&query, 1, 1, out, 1) == 1);
    CHECK(out[0].node == 2 && out[0].distance == 4.0);
    // with room for both, both are returned and the lower number comes first
    Hit two[2];
    CHECK(index.search(&query, 2, 2, two, 2) == 2);
    CHECK(two[0].node == 1 && two[1].node == 2);
}

// 80 points on a coarse grid (so many ties and duplicates), layers forced, m = 3, ef_construction = 8.
// The expected numbers were produced by the Python toy (paper_search/hnsw_toy.py), an independent
// implementation, with forced layers: its graph is hashed link by link (FNV-1a over node, layer,
// number of links and the links), and its distance count and search answers are copied here. If the
// C++ made any different choice anywhere in building the graph, the hash would not match.
std::uint64_t graphHash(const HnswIndex& index) {
    std::uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    for (int node = 0; node < index.size(); ++node) {
        for (int layer = 0; layer <= index.levelOf(node); ++layer) {
            const std::vector<int> links = index.neighbours(node, layer);
            mix(static_cast<std::uint64_t>(node));
            mix(static_cast<std::uint64_t>(layer));
            mix(links.size());
            for (int x : links) mix(static_cast<std::uint64_t>(x));
        }
    }
    return h;
}

void testGoldenAgainstThePythonToy() {
    HnswIndex index(2, 3, 8, Metric::kL2, 0);
    for (int i = 0; i < 80; ++i) {
        const float p[2] = {static_cast<float>((i * 7 + (i * i) % 11) % 13), static_cast<float>((i * 5 + (i * i * i) % 7) % 17)};
        index.add(p, i % 4 != 0 ? 0 : (i % 16 != 0 ? 1 : 2));
    }
    CHECK(index.checkInvariants().empty());
    CHECK(graphHash(index) == 5799559007642256234ULL);
    CHECK(index.distanceCount() == 4473);
    CHECK(index.entry() == 0 && index.maxLevel() == 2);
    CHECK(index.layerSizes() == std::vector<int>({80, 20, 5}));

    struct Query {
        float x, y;
        int nodes[5];
        double distances[5];
        std::uint64_t distance_count;
    };
    const Query queries[] = {
        {6, 8, {15, 32, 17, 34, 49}, {0.0, 4.0, 5.0, 5.0, 5.0}, 30},
        {0, 0, {0, 78, 7, 47, 65}, {0.0, 1.0, 5.0, 9.0, 10.0}, 28},
        {12, 16, {19, 30, 5, 64, 16}, {0.0, 2.0, 4.0, 5.0, 10.0}, 29},
        {3, 13, {43, 50, 67, 9, 59}, {1.0, 1.0, 1.0, 2.0, 2.0}, 32},
        {9, 2, {33, 44, 51, 4, 6}, {2.0, 4.0, 5.0, 8.0, 9.0}, 37},
        {6.5f, 8.5f, {15, 55, 63, 49, 32}, {0.5, 2.5, 2.5, 4.5, 6.5}, 37},
    };
    for (const Query& q : queries) {
        const float point[2] = {q.x, q.y};
        Hit out[5];
        const std::uint64_t before = index.distanceCount();
        CHECK(index.search(point, 5, 10, out, 5) == 5);
        for (int i = 0; i < 5; ++i) {
            CHECK(out[i].node == q.nodes[i]);
            CHECK(out[i].distance == q.distances[i]);
        }
        CHECK(index.distanceCount() - before == q.distance_count);
    }
}

void testInputValidation() {
    HnswIndex l2(2, 4, 8, Metric::kL2, 0);
    const float ok[2] = {1, 2};
    CHECK_THROWS(l2.add(nullptr));
    const float nan_vector[2] = {1, std::nanf("")};
    const float inf_vector[2] = {std::numeric_limits<float>::infinity(), 1};
    const float neg_inf_vector[2] = {1, -std::numeric_limits<float>::infinity()};
    CHECK_THROWS(l2.add(nan_vector));
    CHECK_THROWS(l2.add(inf_vector));
    CHECK_THROWS(l2.add(neg_inf_vector));
    CHECK_THROWS(l2.add(ok, -2));
    CHECK_THROWS(l2.add(ok, HnswIndex::kMaxLevel + 1));
    CHECK(l2.size() == 0);  // failed adds change nothing
    CHECK(l2.add(ok, HnswIndex::kMaxLevel) == 0);  // the largest allowed layer
    CHECK(l2.maxLevel() == HnswIndex::kMaxLevel && l2.checkInvariants().empty());
    CHECK(l2.add(ok, 0) == 1);

    Hit out[3];
    CHECK_THROWS(l2.search(nullptr, 1, 1, out, 3));
    CHECK_THROWS(l2.search(ok, 0, 1, out, 3));
    CHECK_THROWS(l2.search(ok, -1, 1, out, 3));
    CHECK_THROWS(l2.search(ok, 1, 0, out, 3));
    CHECK_THROWS(l2.search(ok, 1, -5, out, 3));
    CHECK_THROWS(l2.search(ok, 1, 1, nullptr, 3));
    CHECK_THROWS(l2.search(ok, 3, 3, out, 2));  // buffer smaller than k
    CHECK_THROWS(l2.search(nan_vector, 1, 1, out, 3));
    CHECK(l2.search(ok, 3, 3, out, 3) == 2);    // buffer exactly k is fine

    // cosine needs unit length
    HnswIndex cosine(2, 4, 8, Metric::kCosine, 0);
    const float unit[2] = {0.6f, 0.8f};
    const float too_long[2] = {1.0f, 1.0f};
    const float zero[2] = {0, 0};
    const float slightly_off[2] = {1.0005f, 0};  // within tolerance 1e-3
    const float too_far[2] = {1.002f, 0};        // outside tolerance
    CHECK_THROWS(cosine.add(too_long));
    CHECK_THROWS(cosine.add(zero));
    CHECK_THROWS(cosine.add(too_far));
    CHECK(cosine.add(unit) == 0);
    CHECK(cosine.add(slightly_off) == 1);
    CHECK_THROWS(cosine.search(too_long, 1, 1, out, 3));
    // the failed calls above left the index as it was
    CHECK(cosine.size() == 2 && cosine.checkInvariants().empty());
    // neighbours() and levelOf() check their arguments
    CHECK_THROWS(cosine.levelOf(-1));
    CHECK_THROWS(cosine.levelOf(2));
    CHECK_THROWS(cosine.neighbours(2, 0));
    CHECK_THROWS(cosine.neighbours(0, -1));
    CHECK_THROWS(cosine.neighbours(0, cosine.levelOf(0) + 1));
}

void testCosineByHand() {
    HnswIndex index(2, 4, 8, Metric::kCosine, 0);
    const float a[2] = {1, 0}, b[2] = {0, 1}, c[2] = {-1, 0};
    index.add(a, 0);
    index.add(b, 0);
    index.add(c, 0);
    Hit out[3];
    CHECK(index.search(a, 3, 8, out, 3) == 3);
    CHECK(out[0].node == 0 && out[0].distance == 0.0);   // 1 - 1
    CHECK(out[1].node == 1 && out[1].distance == 1.0);   // 1 - 0
    CHECK(out[2].node == 2 && out[2].distance == 2.0);   // 1 - (-1)
}

void testDuplicateVectors() {
    const float v[3] = {1, 2, 3};
    Hit out[10];
    {
        // up to 2*m identical vectors fit in each other's links, so all are found
        HnswIndex index(3, 4, 16, Metric::kL2, 0);
        for (int i = 0; i < 8; ++i) index.add(v, 0);
        CHECK(index.checkInvariants().empty());
        CHECK(index.search(v, 10, 32, out, 10) == 8);
        for (int i = 0; i < 8; ++i) {
            CHECK(out[i].distance == 0.0);
            CHECK(out[i].node == i);  // equal distances: listed by node number
        }
    }
    {
        // KNOWN LIMITATION of HNSW, shared with the Python toy (same links, same count of distances):
        // when far more than 2*m vectors are identical they all pick the same few neighbours (a
        // candidate is never "closer to the new node than to a kept one" when every distance is 0),
        // so the later copies cannot be reached. Here only the first 9 of 50 copies are found.
        HnswIndex index(3, 4, 16, Metric::kL2, 0);
        for (int i = 0; i < 50; ++i) index.add(v, 0);
        CHECK(index.checkInvariants().empty());
        CHECK(index.search(v, 10, 32, out, 10) == 9);
        CHECK(index.distanceCount() == 3558);  // identical to the toy's count for this input
        for (int i = 0; i < 9; ++i) CHECK(out[i].distance == 0.0 && out[i].node == i);
    }
}

void testSearchLeavesTheIndexAlone() {
    const std::vector<float> data = randomVectors(300, 8, 11, true);
    HnswIndex index = buildIndex(data, 300, 8, 8, 32, Metric::kCosine, 3);
    const auto before = snapshot(index);
    const std::vector<float> queries = randomVectors(20, 8, 12, true);
    Hit out[10];
    for (int q = 0; q < 20; ++q) index.search(&queries[static_cast<std::size_t>(q) * 8], 10, 40, out, 10);
    CHECK(snapshot(index) == before);
    CHECK(index.size() == 300);
}

void testResultsAreWellFormed() {
    const std::vector<float> data = randomVectors(400, 12, 5, false);
    HnswIndex index = buildIndex(data, 400, 12, 8, 32, Metric::kL2, 1);
    const std::vector<float> queries = randomVectors(25, 12, 6, false);
    for (int q = 0; q < 25; ++q) {
        const float* query = &queries[static_cast<std::size_t>(q) * 12];
        std::vector<Hit> out(20);
        const int count = index.search(query, 20, 50, out.data(), 20);
        CHECK(count == 20);
        std::vector<bool> seen(400, false);
        for (int i = 0; i < count; ++i) {
            const Hit& hit = out[static_cast<std::size_t>(i)];
            CHECK(hit.node >= 0 && hit.node < 400);
            CHECK(!seen[static_cast<std::size_t>(hit.node)]);  // no node twice
            seen[static_cast<std::size_t>(hit.node)] = true;
            // the reported distance is the real distance to that node
            const double real = referenceDistance(&data[static_cast<std::size_t>(hit.node) * 12], query, 12, Metric::kL2);
            CHECK_NEAR(hit.distance, real, 1e-4);
            if (i > 0) CHECK(!(hit < out[static_cast<std::size_t>(i) - 1]));  // sorted, nearest first
        }
    }
}

void testRecallCosine() {
    const int n = 1000, dim = 16;
    const std::vector<float> data = randomVectors(n, dim, 21, true);
    HnswIndex index = buildIndex(data, n, dim, 16, 100, Metric::kCosine, 0);
    CHECK(index.checkInvariants().empty());
    const std::vector<float> queries = randomVectors(100, dim, 22, true);
    const double recall = averageRecall(index, data, n, dim, queries, 100, 10, 100);
    std::fprintf(stderr, "  cosine recall@10 (ef=100): %.4f\n", recall);
    CHECK(recall >= 0.99);
    // a tiny ef must do clearly worse than a large one, or ef would not be doing anything
    const double low = averageRecall(index, data, n, dim, queries, 100, 10, 10);
    std::fprintf(stderr, "  cosine recall@10 (ef=10):  %.4f\n", low);
    CHECK(low < recall);
}

void testRecallL2WithManyTrims() {
    // m = 4 means layer 0 holds at most 8 links, so back-links are trimmed constantly
    const int n = 800, dim = 8;
    const std::vector<float> data = randomVectors(n, dim, 31, false);
    HnswIndex index = buildIndex(data, n, dim, 4, 32, Metric::kL2, 7);
    CHECK(index.checkInvariants().empty());
    int max_layer0 = 0, max_upper = 0;
    for (int node = 0; node < n; ++node) {
        for (int layer = 0; layer <= index.levelOf(node); ++layer) {
            const int degree = static_cast<int>(index.neighbours(node, layer).size());
            if (layer == 0) max_layer0 = std::max(max_layer0, degree); else max_upper = std::max(max_upper, degree);
        }
    }
    // layer 0 really uses its larger allowance (2*m = 8), upper layers stop at m = 4
    CHECK(max_layer0 > 4 && max_layer0 <= 8);
    CHECK(max_upper >= 1 && max_upper <= 4);
    const std::vector<float> queries = randomVectors(100, dim, 32, false);
    const double recall = averageRecall(index, data, n, dim, queries, 100, 10, 64);
    std::fprintf(stderr, "  l2 recall@10 (m=4, ef=64): %.4f\n", recall);
    CHECK(recall >= 0.97);
}

void testLargeEfIsExact() {
    const int n = 300, dim = 10;
    const std::vector<float> data = randomVectors(n, dim, 41, false);
    HnswIndex index = buildIndex(data, n, dim, 8, 40, Metric::kL2, 2);
    const std::vector<float> queries = randomVectors(30, dim, 42, false);
    // with ef covering the whole index the search sees everything it can reach, which is everything
    CHECK(averageRecall(index, data, n, dim, queries, 30, 10, n) == 1.0);
}

void testInvariantsHoldAfterManyInserts() {
    for (int metric_choice = 0; metric_choice < 2; ++metric_choice) {
        const Metric metric = metric_choice == 0 ? Metric::kCosine : Metric::kL2;
        const std::vector<float> data = randomVectors(500, 6, 51, metric == Metric::kCosine);
        HnswIndex index(6, 4, 12, metric, 9);
        for (int row = 0; row < 500; ++row) {
            index.add(&data[static_cast<std::size_t>(row) * 6]);
            if (row % 50 == 0) CHECK(index.checkInvariants().empty());
        }
        CHECK(index.checkInvariants().empty());
        const std::vector<int> sizes = index.layerSizes();
        CHECK(sizes[0] == 500);
        for (std::size_t i = 1; i < sizes.size(); ++i) CHECK(sizes[i] <= sizes[i - 1]);
        CHECK(index.levelOf(index.entry()) == index.maxLevel());
    }
}

void testSameSeedSameGraph() {
    const std::vector<float> data = randomVectors(300, 6, 61, false);
    const HnswIndex a = buildIndex(data, 300, 6, 6, 20, Metric::kL2, 17);
    const HnswIndex b = buildIndex(data, 300, 6, 6, 20, Metric::kL2, 17);
    CHECK(snapshot(a) == snapshot(b));
    CHECK(a.entry() == b.entry() && a.maxLevel() == b.maxLevel() && a.distanceCount() == b.distanceCount());
    const HnswIndex c = buildIndex(data, 300, 6, 6, 20, Metric::kL2, 18);
    CHECK(!(snapshot(a) == snapshot(c)));  // another seed picks other layers, so another graph
}

void testLayerSizesShrinkByAboutM() {
    const int n = 3000;
    const std::vector<float> data = randomVectors(n, 2, 71, false);
    const HnswIndex index = buildIndex(data, n, 2, 16, 16, Metric::kL2, 4);
    const std::vector<int> sizes = index.layerSizes();
    CHECK(sizes.size() >= 2);
    CHECK(sizes[0] == n);
    // about n/16 = 187 nodes reach layer 1 (standard deviation about 13)
    CHECK(sizes[1] >= 120 && sizes[1] <= 260);
}

void testDistanceCounterGrows() {
    const std::vector<float> data = randomVectors(200, 6, 81, true);
    HnswIndex index(6, 8, 16, Metric::kCosine, 0);
    std::uint64_t last = 0;
    for (int row = 1; row <= 20; ++row) {
        index.add(&data[static_cast<std::size_t>(row - 1) * 6]);
        if (row >= 2) CHECK(index.distanceCount() > last);  // every insert after the first computes distances
        last = index.distanceCount();
    }
    for (int row = 20; row < 200; ++row) index.add(&data[static_cast<std::size_t>(row) * 6]);
    Hit out[5];
    const std::uint64_t before = index.distanceCount();
    index.search(&data[0], 5, 20, out, 5);
    const std::uint64_t used = index.distanceCount() - before;
    CHECK(used > 0 && used < 200);  // far fewer than comparing with every node
}

void testVisitStampWrapsAround() {
    // Every node on layer 0 only, so each search is exactly one layer search and the first search
    // after the wrap is the one that decides the answer (searches on a taller index would spend the
    // first stamp after the wrap on a top layer with a single node).
    const std::vector<float> data = randomVectors(150, 5, 91, false);
    HnswIndex index(5, 6, 20, Metric::kL2, 5);
    for (int row = 0; row < 150; ++row) index.add(&data[static_cast<std::size_t>(row) * 5], 0);
    CHECK(index.maxLevel() == 0);
    const std::vector<float> queries = randomVectors(10, 5, 92, false);
    std::vector<std::vector<Hit>> expected;
    for (int q = 0; q < 10; ++q) {
        std::vector<Hit> out(5);
        index.search(&queries[static_cast<std::size_t>(q) * 5], 5, 30, out.data(), 5);
        expected.push_back(out);
    }
    // Put the counter at its largest value and leave every node stamped 1, which is the number the
    // counter will have right after it wraps. The wrap must clear those old stamps, or every node
    // would look "already seen" and the searches would find nothing.
    HnswTestAccess::setAllMarks(index, 1u);
    HnswTestAccess::setEpoch(index, 0xFFFFFFFFu);
    {
        std::vector<Hit> first(5);
        index.search(&queries[0], 5, 30, first.data(), 5);
        CHECK(HnswTestAccess::epoch(index) == 1u);  // one layer search: wrapped to 0, restarted at 1
        for (int i = 0; i < 5; ++i) CHECK(first[static_cast<std::size_t>(i)].node == expected[0][static_cast<std::size_t>(i)].node);
    }
    for (int round = 0; round < 3; ++round) {
        for (int q = 0; q < 10; ++q) {
            std::vector<Hit> out(5);
            index.search(&queries[static_cast<std::size_t>(q) * 5], 5, 30, out.data(), 5);
            for (int i = 0; i < 5; ++i) {
                CHECK(out[static_cast<std::size_t>(i)].node == expected[static_cast<std::size_t>(q)][static_cast<std::size_t>(i)].node);
            }
        }
    }
    CHECK(HnswTestAccess::epoch(index) < 100u);  // it did wrap
}

void testCheckInvariantsCatchesEachKindOfDamage() {
    // m = 2, so layer 0 allows 4 links and the upper layers 2. Nodes 0-3 are on layer 0 only,
    // nodes 4-7 reach layer 1; node 4 is the entry point.
    auto fresh = []() {
        HnswIndex index(1, 2, 4, Metric::kL2, 0);
        for (int i = 0; i < 8; ++i) {
            const float x = static_cast<float>(i);
            index.add(&x, i < 4 ? 0 : 1);
        }
        return index;
    };
    CHECK(fresh().checkInvariants().empty());
    {   // five different links on layer 0 (limit 4)
        HnswIndex index = fresh();
        HnswTestAccess::setLinks(index, 0, 0, {1, 2, 3, 4, 5});
        CHECK(index.checkInvariants().find("limit") != std::string::npos);
    }
    {   // exactly at the limit is fine
        HnswIndex index = fresh();
        HnswTestAccess::setLinks(index, 0, 0, {1, 2, 3, 4});
        CHECK(index.checkInvariants().empty());
    }
    {   // three different links on layer 1 (limit 2, not 4)
        HnswIndex index = fresh();
        HnswTestAccess::setLinks(index, 4, 1, {5, 6, 7});
        CHECK(index.checkInvariants().find("limit") != std::string::npos);
    }
    {   // exactly at the upper limit is fine
        HnswIndex index = fresh();
        HnswTestAccess::setLinks(index, 4, 1, {5, 6});
        CHECK(index.checkInvariants().empty());
    }
    {   // the same node twice
        HnswIndex index = fresh();
        HnswTestAccess::setLinks(index, 0, 0, {1, 1});
        CHECK(index.checkInvariants().find("twice") != std::string::npos);
    }
    {   // a node linking to itself
        HnswIndex index = fresh();
        HnswTestAccess::setLinks(index, 1, 0, {1});
        CHECK(index.checkInvariants().find("itself") != std::string::npos);
    }
    {   // a link to a node that does not exist
        HnswIndex index = fresh();
        HnswTestAccess::setLinks(index, 1, 0, {99});
        CHECK(index.checkInvariants().find("not on layer") != std::string::npos);
    }
    {   // a negative link
        HnswIndex index = fresh();
        HnswTestAccess::setLinks(index, 1, 0, {-1});
        CHECK(index.checkInvariants().find("not on layer") != std::string::npos);
    }
    {   // a layer-1 link to a node that is only on layer 0
        HnswIndex index = fresh();
        HnswTestAccess::setLinks(index, 4, 1, {2});
        CHECK(index.checkInvariants().find("not on layer") != std::string::npos);
    }
    {   // the entry point is not on the top layer
        HnswIndex index = fresh();
        HnswTestAccess::setEntry(index, 0);
        CHECK(index.checkInvariants().find("entry point") != std::string::npos);
    }
    {   // the entry point is outside the index
        HnswIndex index = fresh();
        HnswTestAccess::setEntry(index, 50);
        CHECK(index.checkInvariants().find("entry point") != std::string::npos);
    }
    {   // the top layer number does not match the nodes
        HnswIndex index = fresh();
        HnswTestAccess::setMaxLevel(index, 0);
        CHECK(index.checkInvariants().find("entry point") != std::string::npos);
    }
    {   // a node whose number of layers does not match its level
        HnswIndex index = fresh();
        HnswTestAccess::resizeLayers(index, 2, 3);
        CHECK(index.checkInvariants().find("wrong number of layers") != std::string::npos);
    }
    {   // a node on a higher layer than the entry point's layer
        HnswIndex index = fresh();
        HnswTestAccess::setNodeLevel(index, 2, 5);
        HnswTestAccess::resizeLayers(index, 2, 6);
        CHECK(index.checkInvariants().find("entry point") != std::string::npos);
    }
    {   // an empty index with a leftover entry point or top layer
        HnswIndex empty(1, 2, 4, Metric::kL2, 0);
        CHECK(empty.checkInvariants().empty());
        HnswTestAccess::setEntry(empty, 2);
        CHECK(!empty.checkInvariants().empty());
        HnswTestAccess::setEntry(empty, -1);
        HnswTestAccess::setMaxLevel(empty, 3);
        CHECK(!empty.checkInvariants().empty());
    }
}

// ---- runner ------------------------------------------------------------------------------------

struct TestCase {
    const char* name;
    void (*run)();
};

#define TEST(name) {#name, name}

int main() {
    const TestCase tests[] = {
        TEST(testLevelFromUniform),
        TEST(testConstructorValidation),
        TEST(testEmptyIndex),
        TEST(testSingleNode),
        TEST(testHandBuiltLineGraph),
        TEST(testSearchOnLineGraph),
        TEST(testHandBuiltLayers),
        TEST(testEntryPointOnlyChangesForStrictlyHigherLayer),
        TEST(testStopRuleExploresTies),
        TEST(testSearchDoesNotWanderThroughWorseNodes),
        TEST(testTieWithTheWorstResultIsNotAdded),
        TEST(testGoldenAgainstThePythonToy),
        TEST(testInputValidation),
        TEST(testCosineByHand),
        TEST(testDuplicateVectors),
        TEST(testSearchLeavesTheIndexAlone),
        TEST(testResultsAreWellFormed),
        TEST(testRecallCosine),
        TEST(testRecallL2WithManyTrims),
        TEST(testLargeEfIsExact),
        TEST(testInvariantsHoldAfterManyInserts),
        TEST(testSameSeedSameGraph),
        TEST(testLayerSizesShrinkByAboutM),
        TEST(testDistanceCounterGrows),
        TEST(testVisitStampWrapsAround),
        TEST(testCheckInvariantsCatchesEachKindOfDamage),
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